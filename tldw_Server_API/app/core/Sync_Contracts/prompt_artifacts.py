"""Wire contract for saved prompts and recipes in the native Prompt Library."""

from __future__ import annotations

import json
from hashlib import sha256

FEATURE = "prompt_artifacts_v1"
ROUTE = "/api/v1/sync/prompts"
MAX_BYTES = 8 * 1024 * 1024
_FIELDS = {
    "v",
    "name",
    "author",
    "details",
    "system_prompt",
    "user_prompt",
    "keywords",
    "artifact_type",
    "prompt_format",
    "prompt_schema_version",
    "prompt_definition",
    "deleted",
}
_RUNTIME_FIELDS = {"runtime_values", "resolved_values", "variable_values"}


def _encoded(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def fingerprint(value: object) -> str:
    """Hash the exact field values used for acknowledgements and reviews."""
    return "sha256:" + sha256(_encoded(value)).hexdigest()


def canonical_keywords(values) -> list[str]:
    """Order a native set of stored keyword spellings without changing their text."""
    words = list(values)
    if any(not isinstance(word, str) or not word.strip() for word in words):
        raise ValueError("Invalid prompt keywords")
    if len(words) != len(set(words)):
        raise ValueError("Duplicate prompt keyword")
    return sorted(words, key=lambda word: (word.casefold(), word))


def _check_definition(text: str) -> None:
    # Runs may fill a recipe, but only authored templates belong to a library.
    # Leave malformed historical definition text intact for compatibility display.
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return
    except RecursionError:
        raise ValueError("Prompt definition is too deeply nested") from None
    pending = [value]
    while pending:
        entry = pending.pop()
        if isinstance(entry, dict):
            if not _RUNTIME_FIELDS.isdisjoint(entry):
                raise ValueError("A saved recipe contains runtime inputs")
            pending.extend(entry.values())
        elif isinstance(entry, list):
            pending.extend(entry)


def validate_record(record: dict) -> dict:
    """Validate a complete portable artifact without interpreting a recipe dialect."""
    if not isinstance(record, dict) or record.keys() != _FIELDS:
        raise ValueError("Invalid prompt record fields")
    version, deleted = record["v"], record["deleted"]
    if type(version) is not int or version != 1 or type(deleted) is not bool:
        raise ValueError("Unsupported prompt record version or lifecycle")
    kind, fmt = record["artifact_type"], record["prompt_format"]
    if kind not in ("prompt", "recipe") or fmt not in ("legacy", "structured"):
        raise ValueError("Unsupported prompt kind or format")
    if not isinstance(record["name"], str) or not record["name"].strip():
        raise ValueError("Invalid prompt name")
    for key in (
        "author",
        "details",
        "system_prompt",
        "user_prompt",
        "prompt_definition",
    ):
        if record[key] is not None and not isinstance(record[key], str):
            raise ValueError("Invalid prompt text")
    schema = record["prompt_schema_version"]
    if schema is not None:
        if type(schema) is not int or not -(2**63) <= schema < 2**63:
            raise ValueError("Invalid prompt schema version")
    words = record["keywords"]
    if not isinstance(words, list) or canonical_keywords(words) != words:
        raise ValueError("Invalid prompt keyword membership")
    if len(_encoded(record)) > MAX_BYTES:
        raise ValueError("Prompt exceeds the transfer limit")
    if record["prompt_definition"] is not None:
        _check_definition(record["prompt_definition"])
    return record
