"""Shared fields for legacy Media DB items and output template inputs."""

import json
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlparse

from loguru import logger

from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError


def domain_from_url(url: str | None) -> str:
    """Return a hostname or the empty value used by item responses."""
    if not url:
        return ""
    try:
        return urlparse(url).hostname or ""
    except (ValueError, TypeError, AttributeError):
        return ""


def iter_media_item_fields(db: Any, rows: list[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair projected search rows in result order with their common response fields."""
    if not rows:
        return
    try:
        tags = api.fetch_keywords_for_media_batch(db, [int(row["id"]) for row in rows])
    except (DatabaseError, AttributeError, ValueError, TypeError, KeyError, RuntimeError):
        logger.warning("Legacy item keywords unavailable")
        tags = {}

    for row in rows:
        media_id = int(row["id"])
        metadata = row.get("safe_metadata")
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except ValueError:
                metadata = None
        if not isinstance(metadata, dict):
            metadata = {}
        summary = row.get("analysis_content")
        if not summary:
            content = row.get("content")
            if isinstance(content, str) and content:
                summary = content[:500] + "..." if len(content) > 500 else content

        published_at = next(
            (val for key in ("published_at", "date") if isinstance(val := metadata.get(key), str) and val),
            None,
        )

        yield (
            row,
            {
                "id": media_id,
                "title": row.get("title") or "Untitled",
                "url": row.get("url"),
                "domain": domain_from_url(row.get("url")),
                "summary": summary or None,
                "published_at": published_at,
                "tags": tags.get(media_id, []),
            },
        )
