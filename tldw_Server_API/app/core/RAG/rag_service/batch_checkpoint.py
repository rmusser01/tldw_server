"""Trusted RAG batch identity, legacy admission and terminal-index reconciliation."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

_SCOPED_ID = re.compile(r"rag_batch_([0-9a-f]{32})_[0-9a-f]{32}")


def owner_key(user_id: int) -> str:
    """A stable directory partition. The stored owner and current claims authorize reads."""
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid checkpoint owner")
    return hashlib.sha256(f"rag_batch:{user_id}".encode()).hexdigest()[:32]


def partition(checkpoint_id: str) -> str | None:
    match = _SCOPED_ID.fullmatch(checkpoint_id)
    return match[1] if match else None


@dataclass(frozen=True)
class BatchAccess:
    """Authenticated actor details, supplied independently of persisted query configuration."""

    user_id: int | None
    administrator: bool
    single_user: bool

    def check_partition(self, checkpoint_id: str) -> None:
        """Reject cross-owner paths before touching storage, even when a run is busy."""
        key = partition(checkpoint_id)
        if key and not self.administrator and (not self.user_id or key != owner_key(self.user_id)):
            raise FileNotFoundError

    def authorize(self, data: dict[str, Any]) -> None:
        """Check identity before consulting progress or opening historical sidecars."""
        if data.get("task_type") != "rag_batch":
            raise FileNotFoundError
        owner = data.get("owner_user_id")
        key = partition(data["checkpoint_id"])
        if key is not None and (owner is None or owner_key(owner) != key):
            raise FileNotFoundError
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise FileNotFoundError
        if "credential_scope" not in metadata:
            # Pre-scope checkpoints cannot prove which user created them in a shared installation.
            if not self.single_user or (owner is not None and owner != self.user_id):
                raise FileNotFoundError
            return
        scope = metadata["credential_scope"]
        saved = scope.get("owner_user_id") if isinstance(scope, dict) else None
        if type(saved) is not int or saved <= 0 or (owner is not None and owner != saved):
            raise FileNotFoundError
        if self.user_id != saved and not self.administrator:
            raise FileNotFoundError


def terminal_results(records: Iterable[Any], count: int) -> list[dict[str, Any]]:
    """Keep the first finished attempt for each original index, in query order."""
    outcomes = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        index = record.get("query_index")
        if isinstance(index, str) and index.isascii() and index.isdecimal() and len(index) <= 10:
            index = int(index)
        if type(index) is not int or not 0 <= index < count or index in outcomes:
            continue
        state = record.get("status", "error" if record.get("errors") else "ok")
        if state in ("ok", "error"):
            outcomes[index] = dict(record, query_index=index, status=state)
    return [outcomes[index] for index in sorted(outcomes)]
