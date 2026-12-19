"""Shared identity format for pipeline cache lookups and owner invalidation."""

import hashlib
import json
import re
from typing import Any

_PARTITION = re.compile(
    r"owner:([0-9a-f]{20})\|(?:authorization:[0-9a-f]{20}\|)?"
    r"workspace:[0-9a-f]{20}\|retrieval:[0-9a-f]{20}"
)


def cache_identity_digest(value: dict[str, Any]) -> str:
    """Return a deterministic short digest for cache identity components."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def partition_owner(namespace: str | None) -> str | None:
    """Only complete pipeline namespaces carry an owner digest."""
    match = _PARTITION.fullmatch(namespace or "")
    return match[1] if match else None
