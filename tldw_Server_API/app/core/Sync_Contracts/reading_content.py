"""Wire envelope for Reading List content. Nested query and anchor dialects are versioned separately."""

import json
import re
from typing import TypeGuard
from uuid import UUID

from .reading_bookmarks import _text, _timestamp

FEATURE = "reading_content_v1"
_FIELDS = {
    "highlight": {"bookmark", "quote", "note", "color", "anchor", "state", "created_at"},
    "saved_search": {"name", "query", "created_at"},
    "note_link": {"bookmark", "target", "created_at"},
    "media_source": {"bookmark", "target", "created_at"},
    "kept_copy": {"bookmark", "media_type", "size", "digest"},
}


def portable_id(value):
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("Invalid Reading List identity")
    return value


def _token(value: object, maximum: int) -> TypeGuard[str]:
    return _text(value, maximum) and bool(value) and all(ord(c) >= 32 and ord(c) != 127 for c in value)


def valid_copy_fields(record: dict) -> bool:
    """Check native and wire archive identities using the same field constraints."""
    size, digest, media_type = (record.get(key) for key in ("size", "digest", "media_type"))
    return bool(
        type(size) is int
        and 0 <= size < 2**63
        and _token(digest, 71)
        and re.fullmatch(r"sha256:[a-f0-9]{64}", digest)
        and _token(media_type, 255)
        and re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+/[A-Za-z0-9!#$%&'*+.^_`|~-]+", media_type)
    )


def validate_record(record):
    """Validate sizes and typed cross-product fields while retaining opaque clauses for review."""
    if not isinstance(record, dict) or type(record.get("v")) is not int or record["v"] != 1:
        raise ValueError("Invalid Reading List content version")
    kind = record.get("kind")
    if not isinstance(kind, str) or kind not in _FIELDS or record.keys() != _FIELDS[kind] | {"v", "kind"}:
        raise ValueError("Invalid Reading List content fields")
    if "bookmark" in record:
        portable_id(record["bookmark"])
    if "created_at" in record and not _timestamp(record["created_at"]):
        raise ValueError("Invalid creation date")
    if kind == "highlight":
        valid = (
            _text(record["quote"], 1048576)
            and record["quote"]
            and (record["note"] is None or _text(record["note"], 1048576))
            and (record["color"] is None or _token(record["color"], 256))
            and (record["anchor"] is None or isinstance(record["anchor"], dict))
            and record["state"] in ("active", "detached")
        )
    elif kind == "saved_search":
        valid = _text(record["name"], 4096) and record["name"] and isinstance(record["query"], dict)
    elif kind in ("note_link", "media_source"):
        target = record["target"]
        domain = "notes.note" if kind == "note_link" else "media.item"
        valid = (
            isinstance(target, dict)
            and target.keys() == {"domain", "object"}
            and target["domain"] == domain
            and _token(target["object"], 512)
        )
    else:
        valid = valid_copy_fields(record)
    if not valid:
        raise ValueError("Invalid Reading List content")
    try:
        encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    except (UnicodeError, RecursionError, TypeError):
        raise ValueError("Invalid Reading List JSON") from None
    if len(encoded) > 3 * 1024 * 1024:
        raise ValueError("Reading List content too large")
