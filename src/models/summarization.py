import functools
import json
import logging
import os
import re
import threading
from typing import Any, NamedTuple

import llama_cpp
from huggingface_hub import hf_hub_download
from llama_cpp import Llama, StoppingCriteriaList
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

from ..config import settings
from ..util.content_cache import ContentCache
from .judge_schema import answer_violations, judge_grammar

logger = logging.getLogger(__name__)

_PERSONA_FIELD = re.compile(r"\{\{|\}\}|\{(language|max_tokens)\}")

# The chat template's own tokens around the two turns, with room to spare.
_TEMPLATE_TOKENS = 64

# Gemma 4 thinks in a channel of its own: its template opens a turn with
# thinking on when `enable_thinking` is set, and the model writes the thought
# between these two marks before the answer.
_THOUGHT_OPEN = "<|channel>thought\n"
_THOUGHT_CLOSE = "<channel|>"


@functools.lru_cache(maxsize=4)
def _chat_formatter(template: str, bos_token: str, eos_token: str):
    return Jinja2ChatFormatter(
        template=template, bos_token=bos_token, eos_token=eos_token
    )


class SummaryInputTooLong(ValueError):
    """The file and its persona leave the summary no room in the context."""


class Judgment(NamedTuple):
    text: str
    answer: Any  # the text read as JSON, or None when it is not JSON
    truncated: bool  # max_tokens ended the answer, not the model
    input_tokens: int
    output_tokens: int  # the thought's tokens included
    valid: bool  # the answer is JSON and meets the whole schema
    violations: list[dict[str, str]]  # where it does not: {"path", "message"}
    reasoning: str | None = None  # the thought before the answer, when asked for
    reasoning_tokens: int = 0  # of output_tokens, the thought's
    reasoning_truncated: bool = False  # its cap ended the thought, not the model


class Summary(NamedTuple):
    text: str
    truncated: bool  # max_tokens ended the summary, not the model
    persona: str = ""  # the persona file used, e.g. "code/developer"


def _get_persona_system_message(
    persona_name: str, persona_type: str, max_tokens: int, language: str
) -> str:
    """Loads a persona system message from a Markdown file."""
    persona_path = _persona_path(persona_name, persona_type)
    return _fill_persona(persona_path, max_tokens, language)


def _persona_path(persona_name: str, persona_type: str) -> str:
    """The persona's file, or its folder's default.md when it has none."""
    # Sanitize inputs to prevent path traversal
    sanitized_persona_name = re.sub(r"[^a-zA-Z0-9_]", "", persona_name.lower())
    sanitized_persona_type = re.sub(r"[^a-zA-Z0-9_]", "", persona_type)

    persona_path = os.path.join(
        "personas", sanitized_persona_type, f"{sanitized_persona_name}.md"
    )
    if not os.path.exists(persona_path):
        logger.info(
            f"Persona file not found for {sanitized_persona_name} in "
            f"{sanitized_persona_type}. Falling back to default persona."
        )
        # Fallback to a default persona if a specific one doesn't exist
        persona_path = os.path.join("personas", sanitized_persona_type, "default.md")
        if not os.path.exists(persona_path):
            raise FileNotFoundError(
                f"No persona file found for {persona_name} or default in {persona_type}"
            )
    logger.info(f"Using persona file: {persona_path}")
    return persona_path


def _fill_persona(persona_path: str, max_tokens: int, language: str) -> str:
    with open(persona_path, "r") as f:
        persona_content = f.read()

    # Fill the two placeholders. Doubled braces stand for one, as in str.format;
    # any other brace (a JSON example, say) is text.
    values = {"language": language, "max_tokens": str(max_tokens)}
    return _PERSONA_FIELD.sub(
        lambda m: values[m.group(1)] if m.group(1) else m.group(0)[0],
        persona_content,
    )


class SummarizationModelWrapper:
    def __init__(self):
        self.model: Llama | None = None
        # One llama.cpp context: concurrent calls would share and corrupt it.
        self._inference_lock = threading.Lock()
        # Summaries by a hash of the prompt that produced them, persona text included.
        self.cache = ContentCache(settings.CACHE_MAX_SIZE)

    def load_model(self):
        """Load the local Gemma model for summarization."""
        model_path = hf_hub_download(
            repo_id=settings.SUMMARY_MODEL_NAME,
            filename=settings.SUMMARY_MODEL_BASENAME,
            revision=settings.SUMMARY_MODEL_REVISION,
        )
        self.model = Llama(
            model_path=model_path,
            n_ctx=settings.SUMMARY_N_CTX,
            n_gpu_layers=-1,
            # Gemma's sliding-window layers only attend to their window; without
            # this llama.cpp sizes their cache to the full context.
            swa_full=False,
            # Otherwise llama.cpp prints the GGUF metadata and chat template on load.
            verbose=False,
        )
        logger.info(f"Summarization model loaded: {settings.SUMMARY_MODEL_NAME}")

    def _prompt(self, messages: list[dict[str, str]], **options) -> list[int]:
        """The model's chat template around `messages`, as tokens.

        The template's own marks are read as control tokens; each message's
        content is read as text, so a `<turn|>` in it cannot end its turn.
        Called under the inference lock."""
        model = self.model
        formatter = _chat_formatter(
            model.metadata["tokenizer.chat_template"],
            model.detokenize([model.token_bos()], special=True).decode(),
            model.detokenize([model.token_eos()], special=True).decode(),
        )
        marks = [f"\ue000{n}\ue001" for n in range(len(messages))]
        rendered = formatter(
            messages=[
                {**message, "content": f" {mark} "}
                for message, mark in zip(messages, marks, strict=True)
            ],
            **options,
        ).prompt
        tokens = []
        for message, mark in zip(messages, marks, strict=True):
            content = message["content"]
            # A template that trims a message's content drops the spaces too.
            if f" {mark} " in rendered:
                before, rendered = rendered.split(f" {mark} ", 1)
            elif mark in rendered:
                before, rendered = rendered.split(mark, 1)
                content = content.strip()
            else:
                raise RuntimeError("The chat template leaves out a message")
            tokens += model.tokenize(
                before.encode("utf-8"), add_bos=False, special=True
            )
            tokens += model.tokenize(content.encode("utf-8"), add_bos=False)
        return tokens + model.tokenize(
            rendered.encode("utf-8"), add_bos=False, special=True
        )

    def _complete(self, prompt: list[int], **options) -> dict:
        """A completion of `prompt` from a cache that holds what it reuses.

        llama-cpp-python keeps the start `prompt` shares with the sequence
        before and reads only the rest. Gemma's sliding-window layers hold
        just their last window of positions (`swa_full=False`), so once a
        sequence has run past it, that start is gone from those layers, and
        every later call sharing it would run without it. Then the cache is
        cleared and the prompt read whole. Called under the inference lock."""
        model = self.model
        kept = 0
        for cached, token in zip(model._input_ids, prompt, strict=False):
            if cached != token:
                break
            kept += 1
        # A prompt held whole is still read again from its last token.
        kept = min(kept, len(prompt) - 1)
        if kept > 0:
            oldest = llama_cpp.llama_memory_seq_pos_min(
                llama_cpp.llama_get_memory(model.ctx), 0
            )
            if oldest > max(0, kept - llama_cpp.llama_model_n_swa(model.model)):
                model.reset()
        return model.create_completion(prompt=prompt, **options)

    def summarize(
        self,
        content: str,
        language: str = "code",
        persona_name: str = "developer",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Summary:
        if self.model is None:
            raise RuntimeError("Summarization model not loaded")

        final_max_tokens = (
            max_tokens if max_tokens is not None else settings.SUMMARY_MAX_TOKEN
        )
        final_temperature = (
            temperature if temperature is not None else settings.SUMMARY_TEMP
        )

        # Read on every call, so an edited persona takes effect at once.
        persona_type = "docs" if language.lower() == "markdown" else "code"
        persona_path = _persona_path(persona_name, persona_type)
        persona = os.path.splitext(os.path.relpath(persona_path, "personas"))[0]
        system_msg = _fill_persona(persona_path, final_max_tokens, language)

        messages = [
            {"role": "system", "content": system_msg},
            {
                "role": "user",
                "content": f"Here is the {language} content:\n\n{content}",
            },
        ]
        key = ContentCache.key(messages, final_max_tokens, final_temperature)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        with self._inference_lock:
            # An identical request may have been answered while this one waited.
            cached = self.cache.get(key)
            if cached is not None:
                return cached
            prompt_tokens = _TEMPLATE_TOKENS + sum(
                len(self.model.tokenize(m["content"].encode("utf-8"), add_bos=False))
                for m in messages
            )
            context = self.model.n_ctx()
            if prompt_tokens + final_max_tokens > context:
                raise SummaryInputTooLong(
                    f"The file and its persona need about {prompt_tokens} tokens and "
                    f"the summary up to {final_max_tokens}; the context holds "
                    f"{context}. Split the file, or raise SUMMARY_N_CTX."
                )
            response = self._complete(
                self._prompt(messages),
                temperature=final_temperature,
                max_tokens=final_max_tokens,
            )
            choice = response["choices"][0]
            summary = Summary(
                choice["text"],
                choice.get("finish_reason") == "length",
                persona,
            )
            self.cache.put(key, summary)
        return summary

    def judge(
        self,
        instructions: str,
        text: str,
        schema: dict,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning: bool = False,
        max_reasoning_tokens: int | None = None,
    ) -> Judgment:
        """One reading of `text` under `instructions`, answered to `schema`.

        No persona and no cache: each call is a new sample. With `reasoning`,
        Gemma thinks first, unconstrained and up to `max_reasoning_tokens`;
        only the answer after the thought is held by the grammar.
        """
        if self.model is None:
            raise RuntimeError("Summarization model not loaded")
        grammar = judge_grammar(schema)
        final_max_tokens = (
            max_tokens if max_tokens is not None else settings.JUDGE_MAX_TOKENS
        )
        final_temperature = (
            temperature if temperature is not None else settings.JUDGE_TEMP
        )
        thinking_tokens = 0
        if reasoning:
            thinking_tokens = (
                max_reasoning_tokens
                if max_reasoning_tokens is not None
                else settings.JUDGE_MAX_REASONING_TOKENS
            )
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": text},
        ]
        thought = None
        with self._inference_lock:
            prompt_tokens = _TEMPLATE_TOKENS + sum(
                len(self.model.tokenize(m["content"].encode("utf-8"), add_bos=False))
                for m in messages
            )
            context = self.model.n_ctx()
            if prompt_tokens + thinking_tokens + final_max_tokens > context:
                thinking = (
                    f", the thought up to {thinking_tokens}" if thinking_tokens else ""
                )
                raise SummaryInputTooLong(
                    f"The instructions and text need about {prompt_tokens} tokens"
                    f"{thinking} and the answer up to {final_max_tokens}; the "
                    f"context holds {context}."
                )
            if reasoning:
                thought, response = self._think_then_answer(
                    messages,
                    grammar,
                    final_max_tokens,
                    thinking_tokens,
                    final_temperature,
                )
            else:
                response = self._complete(
                    self._prompt(messages),
                    temperature=final_temperature,
                    max_tokens=final_max_tokens,
                    grammar=grammar,
                )
        choice = response["choices"][0]
        content = choice["text"] or ""
        try:
            answer = json.loads(content)
        except ValueError:
            answer = None
            violations = [{"path": "", "message": "The answer is not JSON."}]
        else:
            violations = answer_violations(schema, answer)
        usage = response.get("usage") or {}
        # With a thought, the input is the thought's prompt, not the answer's.
        thought_text, thought_tokens, input_tokens, thought_cut = thought or (
            None,
            0,
            int(usage.get("prompt_tokens", 0)),
            False,
        )
        return Judgment(
            content,
            answer,
            choice.get("finish_reason") == "length",
            input_tokens,
            thought_tokens + int(usage.get("completion_tokens", 0)),
            not violations,
            violations,
            thought_text,
            thought_tokens,
            thought_cut,
        )

    def can_reason(self) -> bool:
        """Whether the model can think before it answers: its chat template
        takes `enable_thinking`, and the thought's marks are control tokens."""
        model = self.model
        template = model.metadata.get("tokenizer.chat_template") or ""
        return "enable_thinking" in template and all(
            len(model.tokenize(mark.encode("utf-8"), add_bos=False, special=True)) == 1
            for mark in ("<|channel>", _THOUGHT_CLOSE)
        )

    def _think_then_answer(
        self,
        messages: list[dict[str, str]],
        grammar: Any,
        max_tokens: int,
        max_reasoning_tokens: int,
        temperature: float,
    ) -> tuple[tuple[str, int, int, bool], dict]:
        """The model's own chat template with thinking on: the thought is
        sampled freely until the model closes it or its cap does, then closed,
        and the answer after it is sampled under the grammar.

        Returns (thought, its tokens, the prompt's tokens, whether the cap cut
        it) and the answer's completion. Called under the inference lock."""
        model = self.model
        if not self.can_reason():
            raise RuntimeError("The model's chat template has no thought channel")

        def marks(text: str) -> list[int]:
            return model.tokenize(text.encode("utf-8"), add_bos=False, special=True)

        (close,) = marks(_THOUGHT_CLOSE)
        prompt = self._prompt(messages, enable_thinking=True) + marks(_THOUGHT_OPEN)

        def closed(tokens, logits) -> bool:
            return len(tokens) > 0 and int(tokens[-1]) == close

        thinking = self._complete(
            prompt,
            max_tokens=max_reasoning_tokens,
            temperature=temperature,
            stopping_criteria=StoppingCriteriaList([closed]),
        )
        choice = thinking["choices"][0]
        thought = choice["text"].removesuffix(_THOUGHT_CLOSE).strip()
        usage = thinking.get("usage") or {}
        # The thought goes back as text, as the caller's messages do, and is
        # closed as the template closes one.
        answer = self._complete(
            prompt
            + model.tokenize(thought.encode("utf-8"), add_bos=False)
            + marks(f"\n{_THOUGHT_CLOSE}"),
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=grammar,
        )
        return (
            thought,
            int(usage.get("completion_tokens", 0)),
            int(usage.get("prompt_tokens", 0)),
            choice.get("finish_reason") == "length",
        ), answer
