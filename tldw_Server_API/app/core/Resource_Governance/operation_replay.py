"""Common identity rules for memory and Redis resource accounting."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .governor import RGRequest


def _digest(data: object) -> str:
    """Encode fields unambiguously, including IDs that contain separators."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reservation_identity(req: RGRequest, op_id: str) -> tuple[str, str]:
    """Scope the retry ID to the billed principal and policy, then bind the original charge."""
    scope = _digest([req.entity, req.tags.get("policy_id") or "default", op_id])
    # Trace and correlation tags vary from attempt to attempt.
    operation = [req.tags.get(name) for name in ("service", "endpoint", "operation")]
    return f"reserve:v2:{scope}", _digest([operation, req.categories])


class ReplayConflictError(ValueError):
    """Raised when a reservation operation ID is reused with a different request payload."""


def check_replay(original: str, current: str) -> None:
    """Reject conflicting use of a retry token without disclosing the original charge."""
    if original != current:
        raise ReplayConflictError("reservation operation ID already used with a different request")


def callback_key(phase: str, handle_id: str, op_id: str) -> str:
    """A callback can deduplicate only the same lifecycle phase of the same handle."""
    return f"{phase}:v2:{_digest([handle_id, op_id])}"
