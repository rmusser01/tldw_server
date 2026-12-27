"""Shared content identities and Redis wire fields for embedding jobs."""

from __future__ import annotations

import json
from typing import Any


def collection_item_payload(item_id: int, content: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep the ContentItem identity independent of any linked Media row."""
    return {
        "item_id": int(item_id),
        "content": content,
        "metadata": metadata,
        "current_stage": "content",
        "request_source": "collections",
    }


def is_collection_item(payload: dict[str, Any]) -> bool:
    """Recognize the Collections producer and historical reading Jobs."""
    metadata = payload.get("metadata")
    return payload.get("request_source") == "collections" or (
        payload.get("item_id") is not None and isinstance(metadata, dict) and metadata.get("origin") == "reading"
    )


def decode_content_payload(fields: dict[str, Any]) -> dict[str, Any]:
    """Restore only object-valued metadata. Text and document IDs are always literals."""
    metadata = fields.get("metadata")
    if metadata is None or isinstance(metadata, dict):
        return fields
    if isinstance(metadata, (str, bytes)):
        try:
            decoded = json.loads(metadata)
        except (ValueError, RecursionError) as exc:
            raise ValueError("Malformed content metadata") from exc
        if isinstance(decoded, dict):
            return dict(fields, metadata=decoded)
    raise ValueError("Content metadata must be a JSON object")
