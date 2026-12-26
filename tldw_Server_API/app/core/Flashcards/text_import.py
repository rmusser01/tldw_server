"""Bounded parsing and row validation for flashcard text imports."""

import json
import re
from collections.abc import Iterator
from typing import Any

# Match the line boundaries recognized by str.splitlines(), including CRLF.
_LINE_BREAK = re.compile(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_JSON_SPACE = re.compile(r"[ \t\r\n]*")
_NONSPACE = re.compile(r"\S")
_JSON_NEWLINE = re.compile(r"[\r\n]")
_JSON_DECODER = json.JSONDecoder()


def iter_import_lines(text: str, start: int = 0) -> Iterator[str]:
    """Yield physical lines without allocating a list for the whole upload."""
    for match in _LINE_BREAK.finditer(text, start):
        yield text[start:match.start()]
        start = match.end()
    if start < len(text):
        yield text[start:]


def _after_space(text: str, pos: int) -> int:
    whitespace = _JSON_SPACE.match(text, pos)
    return whitespace.end() if whitespace is not None else pos


def _array_items(text: str, start: int, limit: int) -> tuple[list[Any], int | None]:
    """Decode array entries individually. A missing end offset means truncation."""
    pos = _after_space(text, start + 1)
    items: list[Any] = []
    if text[pos:pos + 1] == "]":
        return items, pos + 1
    while True:
        if pos >= len(text) or text[pos] == "]":
            raise ValueError("Expected an array item")
        if len(items) == limit:
            return items, None
        item, pos = _JSON_DECODER.raw_decode(text, pos)
        items.append(item)
        pos = _after_space(text, pos)
        if text[pos:pos + 1] == "]":
            return items, pos + 1
        if text[pos:pos + 1] != ",":
            raise ValueError("Expected a comma between array items")
        pos = _after_space(text, pos + 1)


def _first_json_value(text: str, pos: int, limit: int) -> tuple[Any, int | None]:
    """Read one root value, bounding an array even when wrapped by items."""
    if text[pos] == "[":
        return _array_items(text, pos, limit)
    if text[pos] != "{":
        return _JSON_DECODER.raw_decode(text, pos)
    obj: dict[str, Any] = {}
    pos = _after_space(text, pos + 1)
    if text[pos:pos + 1] == "}":
        return obj, pos + 1
    while True:
        if text[pos:pos + 1] != '"':
            raise ValueError("Expected an object key")
        key, pos = _JSON_DECODER.raw_decode(text, pos)
        pos = _after_space(text, pos)
        if text[pos:pos + 1] != ":":
            raise ValueError("Expected a colon after an object key")
        pos = _after_space(text, pos + 1)
        if key == "items" and text[pos:pos + 1] == "[":
            obj[key], end = _array_items(text, pos, limit)
            if end is None:
                return obj, None
            pos = end
        else:
            obj[key], pos = _JSON_DECODER.raw_decode(text, pos)
        pos = _after_space(text, pos)
        if text[pos:pos + 1] == "}":
            return obj, pos + 1
        if text[pos:pos + 1] != ",":
            raise ValueError("Expected a comma between object members")
        pos = _after_space(text, pos + 1)


def parse_json_import(text: str, limit: int, *, jsonl: bool = False) -> tuple[list[Any], bool]:
    """Collect at most limit records before any writes, preserving JSONL support."""
    start = _after_space(text, 0)
    if start == len(text):
        return [], False
    # A complete object/array line followed by another value cannot be a
    # continued JSON document. A JSONL card may itself contain an "items" key.
    newline = _JSON_NEWLINE.search(text, start)
    following = _NONSPACE.search(text, newline.end()) if newline else None
    line_batch = following is not None and text[following.start()] not in ",}]:"
    if line_batch and newline is not None and text[start] in "[{":
        line_batch = text[start:newline.start()].rstrip().endswith(("}", "]"))
    if not line_batch:
        first, end = _first_json_value(text, start, limit)
        if end is not None and _after_space(text, end) != len(text):
            # splitlines also supports Unicode separators in JSONL.
            if not _LINE_BREAK.match(text, end):
                raise ValueError("Expected one JSON record per line")
        else:
            items = first.get("items") if isinstance(first, dict) else first
            if isinstance(items, list):
                return items, end is None
            if jsonl:
                return [first], False
            raise ValueError("Expected a JSON array or an items object")

    items = []
    pos = start
    while True:
        if len(items) == limit:
            return items, True
        item, end = _JSON_DECODER.raw_decode(text, pos)
        if _JSON_NEWLINE.search(text, pos, end):
            raise ValueError("Expected one JSON record per line")
        items.append(item)
        following = _NONSPACE.search(text, end)
        if following is None:
            return items, False
        pos = following.start()
        if not _LINE_BREAK.search(text, end, pos):
            raise ValueError("Expected one JSON record per line")


def check_import_text(label: str, value: str, limit: int) -> None:
    """Check the UTF-8 encoding and byte budget for a single field."""
    try:
        length = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError(f"Invalid UTF-8 text: {label}") from None
    if length > limit:
        raise ValueError(f"Field too long: {label} (> {limit} bytes)")


def import_model_type(front: str, model: str, reverse: Any, is_cloze: Any) -> str:
    """Resolve the shared TSV/JSON model flags and validate cloze syntax."""
    if model == "cloze" or is_cloze is True:
        if not re.search(r"\{\{c\d+::", front):
            raise ValueError("Invalid cloze: Front must contain one or more {{cN::...}} patterns")
        return "cloze"
    if model in ("basic", "basic_reverse"):
        return model
    return "basic_reverse" if reverse is True else "basic"


def normalize_json_card(obj: Any, limit: int) -> tuple[str, str | None, list[str], dict]:
    """Validate one import record before creating either its deck or its card."""
    if not isinstance(obj, dict):
        raise ValueError("Item must be a JSON object")

    def field(label: str, *keys: str, strip: bool = False) -> str:
        value = ""
        for key in keys:
            raw = obj.get(key)
            if raw is not None and not isinstance(raw, str):
                raise ValueError(f"{label} must be a string")
            if not value and raw:
                value = raw
        if strip:
            value = value.strip()
        check_import_text(label, value, limit)
        return value

    deck = field("Deck", "deck", "deck_name", strip=True)
    if not deck:
        deck = "Default"
        check_import_text("Deck", deck, limit)
    description = field("DeckDescription", "deck_description", "deckdesc", "deckDescription") or None
    front = field("Front", "front", "question", strip=True)
    if not front:
        raise ValueError("Missing required field: Front")
    back = field("Back", "back", "answer", strip=True)
    notes = field("Notes", "notes", "note")
    extra = field("Extra", "extra")
    model = field("ModelType", "model_type", "model", "type").lower()
    model = import_model_type(front, model, obj.get("reverse"), obj.get("is_cloze"))

    tags = obj.get("tags")
    if tags is None:
        tags = []
    elif isinstance(tags, str):
        check_import_text("Tags", tags, limit)
        tags = tags.replace(",", " ").split()
    elif isinstance(tags, list) and all(isinstance(tag, str) for tag in tags):
        check_import_text("Tags", " ".join(tags), limit)
    else:
        raise ValueError("Tags must be a string or a list of strings")

    data = {
        "front": front,
        "back": back,
        "notes": notes,
        "tags_json": json.dumps(tags) if tags else None,
        "model_type": model,
        "reverse": model == "basic_reverse",
    }
    if extra:
        data["extra"] = extra
    if model == "cloze":
        data["is_cloze"] = True
    return deck, description, tags, data
