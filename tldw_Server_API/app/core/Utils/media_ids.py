"""Identifier validators shared by schemas, endpoints and workers."""

from __future__ import annotations

from typing import Any


def positive_quick_ingest_media_id(value: Any) -> int | None:
    """Only admit a positive database identifier with a portable integer representation."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    text = str(value)
    if not text.isascii() or not text.isdecimal() or len(text) > 19:
        return None
    value = int(text)
    return value if 0 < value <= 2**63 - 1 else None
