"""Dependency-neutral deterministic claim embedding identifiers."""

from __future__ import annotations

import hashlib


def claim_embedding_id(media_id: int, chunk_index: int, claim_text: str) -> str:
    """Return the deterministic claim embedding id used by ingestion."""
    digest = hashlib.sha256(str(claim_text).encode("utf-8")).hexdigest()[:12]
    return f"claim_{int(media_id)}_{int(chunk_index)}_{digest}"


def claim_embedding_ids(media_id: int, chunk_index: int, claim_text: str) -> tuple[str, str]:
    """Return the edited-claim ID and the earlier ingestion ID for this exact chunk/text."""
    digest = hashlib.sha1(str(claim_text).encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    return claim_embedding_id(media_id, chunk_index, claim_text), f"claim_{media_id}_{chunk_index}_{digest}"


__all__ = [
    "claim_embedding_id",
    "claim_embedding_ids",
]
