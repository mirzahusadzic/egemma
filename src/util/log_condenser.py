import re

# A leading timestamp: bracketed ("[2023-01-01 10:00:01] ..."), ISO 8601
# ("2026-01-01T10:00:01.123Z ...", "2026-01-01 10:00:01,123 ..."), glog or klog
# ("I0101 10:00:01.123456   4242 ...", level letter, month and day, time, thread)
# or syslog ("Jan  1 10:00:01 ..."). A bracket counts only if it starts with a
# digit, so "[INFO]" or "[ERROR]" stays part of the line.
_TIMESTAMP = re.compile(
    r"^(?:\[(?P<bracketed>\d[^]]*)\]"
    r"|(?P<iso>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)"
    r"|(?P<glog>[IWEF]\d{4} \d{2}:\d{2}:\d{2}\.\d+ +\d+)"
    r"|(?P<syslog>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) [ \d]\d "
    r"\d{2}:\d{2}:\d{2}))"
)

# Colour and cursor codes a terminal acts on, which carry nothing a reader needs.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\([A-Z0-9]")

# What varies between two runs of the same line and says nothing on its own:
# UUIDs, hex ids and hashes of eight or more digits, "0x" numbers of four or more,
# times of day, durations in seconds ("120ms", "3m21.145s"), decimal fractions,
# and integers of four or more digits (process and thread ids, ports, counters,
# epochs). Integers and "0x" codes of up to three digits stay, so an HTTP 200 is
# never folded into a 503, nor "got 2" into "got 3", nor an exit 0x0 into 0x1;
# so do numbers of two dots or more, such as addresses and versions ("10.0.0.1",
# "1.2.3"). A two-part version reads as a decimal.
_VARYING = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|\b0x[0-9a-fA-F]{4,}\b"
    r"|(?<![0-9A-Za-z])(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{8,}"
    r"(?![0-9A-Za-z])"
    r"|\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b"
    r"|\b(?:\d+h)?(?:\d+m)?\d+(?:\.\d+)?(?:ns|us|µs|ms|s)\b"
    r"|(?<![\d.])\d+\.\d+(?![\d.])"
    r"|(?<![\d.])\d{4,}(?![\d.])"
)


def _shape(text: str) -> str:
    """The line with what varies masked: two lines of one shape say the same."""
    return _VARYING.sub("#", text)


def condense_log(log_content: str, repetition_threshold: int = 5) -> str:
    """
    Condenses a log file by collapsing lines that repeat apart from what varies.

    A line is compared without its leading timestamp (bracketed, ISO 8601,
    glog or klog, or syslog), without colour codes, and with its varying parts
    masked: UUIDs, hex ids, times, durations, decimals and integers of four or
    more digits. Integers and hex codes of up to three digits stay, so status
    codes and small counts keep lines apart, and so do levels, glog's included.
    A line whose shape occurs at least
    `repetition_threshold` times is replaced, where it first occurs, by a summary
    line giving the count and the time range, followed by its first occurrence;
    its later occurrences are dropped, and the summary says when they differed
    from the first in what varies. Every other line keeps its place, so the log
    stays in order. Lines stamped in different styles are counted apart. Colour
    codes are dropped from every line.

    Args:
        log_content: The full content of the log file as a string.
        repetition_threshold: The minimum number of repetitions required for a
                              line to be condensed. Lines occurring fewer times
                              than this threshold are included as-is.

    Returns:
        A condensed version of the log content as a single string, with
        each line separated by a newline character.
    """
    lines: list[tuple[str, tuple[str | None, str]]] = []
    # The timestamps of each line, keyed by the line's shape without its timestamp.
    stamps: dict[tuple[str | None, str], list[str | None]] = {}
    # The distinct texts of each shape, without timestamps, to say whether they differ.
    texts: dict[tuple[str | None, str], set[str]] = {}

    for raw in log_content.splitlines():
        line = _ANSI.sub("", raw)
        if not line.strip():
            continue
        match = _TIMESTAMP.match(line)
        if match:
            kind = match.lastgroup
            rest = line[match.end() :]
            stamp = match.group(kind)
            if kind == "glog":
                # Its level letter leads the stamp, and keeps lines apart as levels do.
                rest = f"{stamp[0]} {rest}"
        else:
            kind, rest, stamp = None, line, None
        key = (kind, _shape(rest))
        lines.append((line, key))
        stamps.setdefault(key, []).append(stamp)
        texts.setdefault(key, set()).add(rest)

    condensed_lines = []
    collapsed = set()
    for line, key in lines:
        occurrences = stamps[key]
        if len(occurrences) < repetition_threshold:
            condensed_lines.append(line)
        elif key not in collapsed:
            collapsed.add(key)
            varying = ", varying in ids and numbers" if len(texts[key]) > 1 else ""
            if occurrences[0] is None:
                condensed_lines.append(f"(Repeated {len(occurrences)} times{varying})")
            else:
                condensed_lines.append(
                    f"(Repeated {len(occurrences)} times{varying} between "
                    f"{occurrences[0]} and {occurrences[-1]})"
                )
            condensed_lines.append(line)

    return "\n".join(condensed_lines)
