"""Portable personal Reading List bookmark fields. No URLs are fetched during exchange."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from typing import TypeGuard
from urllib.parse import urlsplit

from tldw_Server_API.app.core.Utils.keyword_identity import casefold_keyword_spelling

FEATURE = "reading_bookmarks_v1"
READING_ONLY_DATASET = "reading_bookmarks_only_v1"
_FIELDS = {
    "url",
    "canonical_url",
    "title",
    "summary",
    "note",
    "status",
    "favorite",
    "tags",
    "published_at",
    "read_at",
    "created_at",
}


def fingerprint(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _text(value: object, maximum: int) -> TypeGuard[str]:
    return isinstance(value, str) and "\x00" not in value and len(value.encode()) <= maximum


def _url(value: object) -> bool:
    if not _text(value, 8192) or "\\" in value or any(ord(c) <= 32 or ord(c) == 127 for c in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port  # Reject a malformed or out-of-range port.
        return parts.scheme in {"https", "http"} and bool(parts.hostname) and parts.username is None
    except ValueError:
        return False


def _timestamp(value: object) -> bool:
    if not _text(value, 64) or not value:
        return False
    try:
        if len(value) == 10:
            date.fromisoformat(value)
        else:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_record(value: object) -> None:
    """Reject unrepresentable records without including authored fields in errors."""
    if not isinstance(value, dict) or set(value) != _FIELDS:
        raise ValueError("Invalid bookmark fields")
    if not all(_url(value[key]) for key in ("url", "canonical_url")):
        raise ValueError("Invalid bookmark URL")
    for key, cap in (("title", 4096), ("summary", 1048576), ("note", 1048576)):
        if value[key] is not None and not _text(value[key], cap):
            raise ValueError("Invalid bookmark text")
    if type(value["favorite"]) is not bool or value["status"] not in ("saved", "reading", "read", "archived"):
        raise ValueError("Invalid bookmark reading state")
    if not _timestamp(value["created_at"]) or any(
        value[key] is not None and not _timestamp(value[key]) for key in ("published_at", "read_at")
    ):
        raise ValueError("Invalid bookmark timestamp")
    tags = value["tags"]
    if (
        not isinstance(tags, list)
        or len(tags) > 128
        or any(
            not _text(tag, 256) or not tag or tag != tag.strip() or any(ord(c) < 32 or ord(c) == 127 for c in tag)
            for tag in tags
        )
    ):
        raise ValueError("Invalid bookmark tags")
    identities = [casefold_keyword_spelling(tag) for tag in tags]
    if identities != sorted(set(identities)):
        raise ValueError("Invalid bookmark tag order or identity")
