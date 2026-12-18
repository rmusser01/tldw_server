"""Heading ancestry shared by chunk publication and Media navigation."""

from typing import Any


def normalize_section_path(value: Any, *, compact_arrow: bool = True) -> list[str]:
    """Read a structured path or a historical delimited path string."""
    if value is None:
        return []
    if isinstance(value, str):
        separators = (" > ", ">", "/") if compact_arrow else (" > ", "/")
        separator = next((sep for sep in separators if sep in value), None)
        parts = value.split(separator) if separator is not None else [value]
    elif isinstance(value, (list, tuple)):
        parts = [str(part) for part in value]
    else:
        parts = [str(value)]
    return [part.strip() for part in parts if part.strip()]


def chunk_section_path(metadata: Any, *, compact_arrow: bool = False) -> list[str]:
    """Prefer explicit heading parts when the chunker also supplies a display path."""
    if not isinstance(metadata, dict):
        return []
    path, ancestry = metadata.get("section_path"), metadata.get("ancestry_titles")
    for value in (path, ancestry):
        if isinstance(value, (list, tuple)) and value:
            return normalize_section_path(value)
    return normalize_section_path(path or ancestry, compact_arrow=compact_arrow)
