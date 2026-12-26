"""Stdlib-only workspace flag normalization helpers shared across layers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def workspace_is_archived(workspace: Mapping[str, Any]) -> bool:
    """Normalize archive flags from both database backends and serialized workspaces."""
    return workspace.get("archived") in (True, 1, "1", "true", "True")
