"""Whisper model aliases shared by audio routes and transcription Jobs."""

from collections.abc import Iterable

DEFAULT_WHISPER_MODEL = "large-v3"
TURBO_WHISPER_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
WHISPER_MODEL_SIZES = (
    "tiny.en",
    "tiny",
    "base.en",
    "base",
    "small.en",
    "small",
    "medium.en",
    "medium",
    "large-v1",
    "large-v2",
    "large-v3",
    "large",
    "distil-large-v2",
    "distil-medium.en",
    "distil-small.en",
    "distil-large-v3",
)


def normalize_whisper_model(model: str | None, known_sizes: Iterable[str] | None = None) -> str:
    """Map a Whisper selector, using built-in sizes only when live metadata is unavailable.

    Keep repository identifiers (``org/model``) intact while canonicalizing known
    size names and aliases to the active catalog's casing.
    """
    raw = str(model or "").strip()
    if "/" in raw:
        return raw

    name = raw.lower()
    if not name or name == "whisper-1":
        return DEFAULT_WHISPER_MODEL
    if name in {"whisper-large-v3-turbo", "whisper-large-v3-turbo-ct2", "large-v3-turbo"}:
        return TURBO_WHISPER_MODEL

    sizes = {size.lower(): size for size in known_sizes or ()} or {
        size.lower(): size for size in WHISPER_MODEL_SIZES
    }
    if name in sizes:
        return sizes[name]
    if name.startswith("whisper-"):
        size = name.removeprefix("whisper-").removesuffix("-ct2")
    elif name.startswith("distil-whisper-"):
        size = "distil-" + name.removeprefix("distil-whisper-").removesuffix("-ct2")
    else:
        return DEFAULT_WHISPER_MODEL
    return sizes.get(size, DEFAULT_WHISPER_MODEL)
