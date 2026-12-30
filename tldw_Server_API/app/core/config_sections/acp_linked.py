"""Linked ACP capacity limit environment lookups (TASK-13379)."""

from __future__ import annotations

from .precedence import resolve


def resolve_acp_linked_env(env_key: str) -> str | None:
    """Resolve one ACP_LINKED_* env override, preserving explicit blank values as set."""
    return resolve((env_key,), blank_env=True).value
