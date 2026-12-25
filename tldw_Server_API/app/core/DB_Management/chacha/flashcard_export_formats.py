"""Encode one bounded page at a time, preserving the existing flashcard interchange formats."""

import json
from collections.abc import Iterable, Iterator
from typing import Any


def _tags(row: dict[str, Any]) -> list:
    raw = row.get("tags_json")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    return raw if isinstance(raw, list) else []


def csv_chunks(
    pages: Iterable[list[dict[str, Any]]],
    delimiter: str,
    include_header: bool,
    extended_header: bool,
) -> Iterator[bytes]:
    """Use the existing delimiter replacement and newline conventions for CSV and TSV."""
    if include_header:
        columns = ["Deck", "Front", "Back", "Tags", "Notes"]
        if extended_header:
            columns.extend(("Extra", "Reverse"))
        yield (delimiter.join(columns) + "\n").encode()

    def escape(value: str) -> str:
        return value.replace("\r", " ").replace("\n", " ").replace("\t", " ").replace(delimiter, " ").strip()

    for page in pages:
        lines = []
        for row in page:
            values = [
                row.get("deck_name"),
                row.get("front"),
                row.get("back"),
                " ".join(str(tag) for tag in _tags(row)),
                row.get("notes"),
            ]
            if extended_header:
                values.extend((row.get("extra"), "true" if row.get("reverse") else "false"))
            lines.append(delimiter.join(escape(value or "") for value in values))
        yield ("\n".join(lines) + "\n").encode()


def json_chunks(pages: Iterable[list[dict[str, Any]]]) -> Iterator[bytes]:
    """Encode the same JSON array for empty, single-page, and multi-page exports."""
    yield b"[\n"
    separator = ""
    for page in pages:
        lines = []
        for item in page:
            row = {
                "front": item.get("front", ""),
                "back": item.get("back", ""),
                "notes": item.get("notes", ""),
                "tags": [str(tag).strip() for tag in _tags(item) if str(tag).strip()],
                "deck": item.get("deck_name", ""),
                "model_type": item.get("model_type", "basic"),
                "extra": item.get("extra", ""),
                "reverse": bool(item.get("reverse")),
                "is_cloze": bool(item.get("is_cloze")),
            }
            lines.append("  " + json.dumps(row, ensure_ascii=False))
        yield (separator + ",\n".join(lines)).encode()
        separator = ",\n"
    yield b"\n]\n"
