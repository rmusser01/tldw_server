"""Shared, fail-closed planning for workspace indexing offers and execution."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, NamedTuple

from ..DB_Management.media_db.errors import InputError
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


class DeploymentLimits(NamedTuple):
    """Effective operator ceilings shared by admission, worker identity and execution."""

    execution_seconds: int
    call_seconds: int
    max_dimensions: int
    max_chunks: int
    max_bytes: int
    max_chunk_bytes: int
    max_batch_chunks: int
    max_batch_bytes: int

    def call_timeout(self, provider_limit: float) -> float:
        """Honor a stricter provider timeout without accepting invalid values."""
        if type(provider_limit) not in (int, float) or not math.isfinite(provider_limit) or provider_limit <= 0:
            raise ValueError("vector_limit")
        return min(provider_limit, self.call_seconds)


def deployment_limits() -> DeploymentLimits:
    """Read a fresh snapshot so budget changes invalidate outstanding approvals."""
    return DeploymentLimits(
        execution_seconds=_limit("EXECUTION_SECONDS", 600),
        call_seconds=_limit("CALL_SECONDS", 60),
        max_dimensions=_limit("MAX_DIMENSIONS", 4096),
        max_chunks=_limit("MAX_CHUNKS", 1024),
        max_bytes=_limit("MAX_BYTES", 4 * 1024 * 1024),
        max_chunk_bytes=_limit("MAX_CHUNK_BYTES", 32 * 1024),
        max_batch_chunks=_limit("MAX_BATCH_CHUNKS", 32),
        max_batch_bytes=_limit("MAX_BATCH_BYTES", 128 * 1024),
    )


def execution_seconds() -> int:
    """Total execution budget, measured from the first acquisition."""
    return deployment_limits().execution_seconds


def call_seconds(provider_limit: float) -> float:
    """Maximum duration for one provider request."""
    return deployment_limits().call_timeout(provider_limit)


def snapshot_refusal(exc: InputError) -> str:
    """Name why the stored chunks cannot be read as one bounded input."""
    if "one chunk" in str(exc):
        return "vector_chunk_too_long"
    return "vector_limit" if "exceeds" in str(exc) else "vector_source_unavailable"


def plan_batches(snapshot: VectorSnapshot, route: ApprovedRoute) -> list[list[str]]:
    """Validate the whole snapshot, preserving exact stored text and order."""
    limits = deployment_limits()
    limits.call_timeout(route.timeout_seconds)
    if (
        not 1 <= len(snapshot.chunks) <= limits.max_chunks
        or type(route.space.dimensions) is not int
        or not 1 <= route.space.dimensions <= limits.max_dimensions
        or type(route.max_batch_chunks) is not int or route.max_batch_chunks < 1
        or type(route.max_batch_bytes) is not int or route.max_batch_bytes < 1
    ):
        raise ValueError("vector_limit")

    batch_count = min(route.max_batch_chunks, limits.max_batch_chunks)
    batch_bytes = min(route.max_batch_bytes, limits.max_batch_bytes)
    chunk_limit = min(batch_bytes, limits.max_chunk_bytes)
    remaining = limits.max_bytes
    batches: list[list[str]] = [[]]
    size = 0
    for chunk in snapshot.chunks:
        length = len(chunk.text.encode("utf-8"))
        if length > chunk_limit:
            raise ValueError("vector_chunk_too_long")
        if not chunk.text.strip() or length > remaining:
            raise ValueError("vector_limit")
        route.validate_text(chunk.text)
        if len(batches[-1]) == batch_count or size + length > batch_bytes:
            batches.append([])
            size = 0
        batches[-1].append(chunk.text)
        size += length
        remaining -= length
    return batches
