"""
Helpers for normalizing chunk metadata in Chroma collections.
"""

from math import isfinite
from typing import Any, Optional

from tldw_Server_API.app.core.Chunking import Chunker


def _coerce_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if isfinite(value) else None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit()):
            try:
                return int(stripped)
            except ValueError:
                return None
    return None


def first_chunk_offset(*values: Any) -> Optional[int]:
    """Return the first integer-coercible offset, skipping booleans and invalid values."""
    for value in values:
        offset = _coerce_int(value)
        if offset is not None:
            return offset
    return None


def normalize_chunk_metadata(
    metadata: Optional[dict[str, Any]],
    *,
    fill_offsets: bool = True,
    default_chunk_type: Optional[str] = None,
) -> tuple[dict[str, Any], bool]:
    """Normalize chunk metadata fields, returning (updated, changed)."""
    if not isinstance(metadata, dict):
        metadata = {}

    updated = dict(metadata)
    changed = False

    raw_chunk_type = (
        updated.get("chunk_type")
        or updated.get("paragraph_kind")
        or updated.get("kind")
        or updated.get("type")
    )
    normalized = Chunker.normalize_chunk_type(raw_chunk_type)
    if normalized:
        if updated.get("chunk_type") != normalized:
            updated["chunk_type"] = normalized
            changed = True
    elif default_chunk_type and not updated.get("chunk_type"):
        updated["chunk_type"] = default_chunk_type
        changed = True

    if fill_offsets:
        for side in ("start", "end"):
            canonical = f"{side}_char"
            if updated.get(canonical) is not None:
                continue
            offset = first_chunk_offset(
                updated.get(f"{side}_index"), updated.get(f"{side}_offset"), updated.get(side)
            )
            if offset is not None:
                updated[canonical] = offset
                changed = True

    return updated, changed


__all__ = ["first_chunk_offset", "normalize_chunk_metadata"]
