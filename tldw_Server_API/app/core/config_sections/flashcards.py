"""Flashcards import configuration helpers."""

from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve

DEFAULT_FLASHCARDS_IMPORT_MAX_BODY_BYTES = 64 * 1024 * 1024


def flashcards_import_max_body_bytes(env: Mapping[str, str] | None = None) -> int:
    """Return the maximum wire body, including multipart headers and boundaries."""
    raw = resolve(
        ("FLASHCARDS_IMPORT_MAX_BODY_BYTES",),
        env=env,
        default=str(DEFAULT_FLASHCARDS_IMPORT_MAX_BODY_BYTES),
    ).value
    try:
        return max(1, int(raw or ""))
    except (TypeError, ValueError):
        return DEFAULT_FLASHCARDS_IMPORT_MAX_BODY_BYTES


__all__ = [
    "DEFAULT_FLASHCARDS_IMPORT_MAX_BODY_BYTES",
    "flashcards_import_max_body_bytes",
]
