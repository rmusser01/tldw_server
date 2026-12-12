"""Filter and globally order Chroma records before applying an offset."""

from __future__ import annotations

import heapq
from collections.abc import Iterator
from typing import Any

_SCAN_SIZE = 512


def _rows(data: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Decode the parallel columns returned by Chroma, including ID-only reads."""
    metadata = data.get("metadatas")
    documents = data.get("documents")
    for index, vector_id in enumerate(data["ids"]):
        yield {
            "id": vector_id,
            "metadata": (metadata[index] or {}) if metadata else {},
            "content": (documents[index] or "") if documents else "",
        }


def _sort_key(row: dict[str, Any], field: str | None) -> tuple[int, Any, str]:
    """Sort mixed metadata deterministically, using the ID to break ties."""
    vector_id = row["id"]
    value = row["metadata"].get(field) if field else None
    if value is None:
        return (0, "", vector_id)
    if isinstance(value, (int, float)):
        return (1, value, vector_id)
    return (2, str(value), vector_id)


def list_chroma_page(
    collection: Any,
    limit: int,
    offset: int,
    where: dict[str, Any] | None,
    order_by: str | None,
    order_dir: str,
    *,
    legacy: bool = False,
) -> dict[str, Any]:
    """Scan matching keys in batches. Keep only the best offset + limit candidates."""
    field = order_by.removeprefix("metadata.") if order_by and order_by.startswith("metadata.") else None
    # Older collection-only adapters do not accept an ids argument for hydration.
    include = ["metadatas", "documents"] if legacy else (["metadatas"] if field else [])
    total = 0

    def candidates() -> Iterator[dict[str, Any]]:
        nonlocal total
        while True:
            batch = collection.get(limit=_SCAN_SIZE, offset=total, where=where, include=include)
            count = len(batch["ids"])
            total += count
            yield from _rows(batch)
            if count < _SCAN_SIZE:
                return

    select = heapq.nlargest if order_dir.lower() == "desc" else heapq.nsmallest
    page = select(offset + limit, candidates(), key=lambda row: _sort_key(row, field))[offset:]
    if page and not legacy:
        ids = [row["id"] for row in page]
        result = collection.get(ids=ids, where=where, include=["metadatas", "documents"])
        by_id = {row["id"]: row for row in _rows(result)}
        # Chroma can return the requested IDs in insertion order.
        page = [by_id[key] for key in ids if key in by_id]
    return {"items": page, "total": total}
