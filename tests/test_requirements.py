"""The pinned versions sit past the advisories that reached them."""

from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def pinned(package: str) -> tuple[int, ...]:
    """The version `requirements.txt` pins `package` to, as numbers."""
    for line in REQUIREMENTS.read_text().splitlines():
        name, _, version = line.partition("==")
        if name.strip().lower() == package:
            return tuple(int(part) for part in version.strip().split("."))
    raise AssertionError(f"{package} is not pinned")


def test_transformers_holds_its_serve_pin():
    """Before 5.25.0, `transformers serve` loads any model a client names
    (GHSA-p9cj-vqc4-6qf6)."""
    assert pinned("transformers") >= (5, 25, 0)
