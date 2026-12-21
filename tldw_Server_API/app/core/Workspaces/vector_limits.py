"""Shared, fail-closed planning for workspace indexing offers and execution."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

from ..DB_Management.media_db.repositories.chunks_repository import VectorSnapshot

if TYPE_CHECKING:
    from .vector_provider import ApprovedRoute


def _limit(name: str, maximum: int) -> int:
    """Deployment settings may only narrow the release ceiling."""
    try:
        value = int(os.environ.get(f"WORKSPACE_VECTOR_{name}", maximum))
    except ValueError:
        raise ValueError("vector_limit") from None
    if value <= 0:
        raise ValueError("vector_limit")
    return min(maximum, value)


def execution_seconds() -> int:
    """Total execution budget, measured from the first acquisition."""
    return _limit("EXECUTION_SECONDS", 600)


def call_seconds(provider_limit: float) -> float:
    """Maximum duration for one provider request."""
    if type(provider_limit) not in (int, float) or not math.isfinite(provider_limit) or provider_limit <= 0:
        raise ValueError("vector_limit")
    return min(provider_limit, _limit("CALL_SECONDS", 60))


def plan_batches(snapshot: VectorSnapshot, route: ApprovedRoute) -> list[list[str]]:
    """Validate the whole snapshot, preserving exact stored text and order."""
    call_seconds(route.timeout_seconds)
    execution_seconds()
    if (
        not 1 <= len(snapshot.chunks) <= _limit("MAX_CHUNKS", 1024)
        or type(route.space.dimensions) is not int
        or not 1 <= route.space.dimensions <= _limit("MAX_DIMENSIONS", 4096)
        or type(route.max_batch_chunks) is not int or route.max_batch_chunks < 1
        or type(route.max_batch_bytes) is not int or route.max_batch_bytes < 1
    ):
        raise ValueError("vector_limit")

    batch_count = min(route.max_batch_chunks, _limit("MAX_BATCH_CHUNKS", 32))
    batch_bytes = min(route.max_batch_bytes, _limit("MAX_BATCH_BYTES", 128 * 1024))
    chunk_limit = min(batch_bytes, _limit("MAX_CHUNK_BYTES", 32 * 1024))
    remaining = _limit("MAX_BYTES", 4 * 1024 * 1024)
    batches: list[list[str]] = [[]]
    size = 0
    for chunk in snapshot.chunks:
        length = len(chunk.text.encode("utf-8"))
        if not chunk.text.strip() or length > min(chunk_limit, remaining):
            raise ValueError("vector_limit")
        route.validate_text(chunk.text)
        if len(batches[-1]) == batch_count or size + length > batch_bytes:
            batches.append([])
            size = 0
        batches[-1].append(chunk.text)
        size += length
        remaining -= length
    return batches
