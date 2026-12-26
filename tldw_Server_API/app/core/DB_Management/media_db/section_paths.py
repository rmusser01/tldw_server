"""Heading ancestry shared by chunk publication and Media navigation."""

from collections.abc import Iterable, Sequence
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


def section_runs(chunks: Iterable[tuple[Sequence[str], int, int]]) -> list[dict[str, Any]]:
    """Give each heading its own range. A title that returns after another one is a new section."""
    sections: list[dict[str, Any]] = []
    open_sections: list[dict[str, Any]] = []
    for parts, start, end in chunks:
        if not parts:
            continue
        same = 0
        while same < min(len(open_sections), len(parts)) and open_sections[same]["title"] == parts[same]:
            same += 1
        del open_sections[same:]
        for title in parts[same:]:
            section: dict[str, Any] = {
                "title": title, "parts": tuple(parts[: len(open_sections) + 1]), "level": len(open_sections) + 1,
                "parent": open_sections[-1] if open_sections else None,
                "start_char": start, "end_char": end, "order_index": len(sections),
            }
            open_sections.append(section)
            sections.append(section)
        for section in open_sections:
            section["start_char"] = min(start, section["start_char"])
            section["end_char"] = max(end, section["end_char"])
    return sections
