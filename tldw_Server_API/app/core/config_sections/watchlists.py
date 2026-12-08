"""Watchlists configuration helpers routed through ``config_sections`` (TASK-16076)."""

from __future__ import annotations

from collections.abc import Mapping

from .precedence import resolve


def get_watchlists_starter_lists_file(env: Mapping[str, str] | None = None) -> str | None:
    """Return the configured ``WATCHLISTS_STARTER_LISTS_FILE`` path, or ``None`` when unset or blank."""
    raw = resolve(("WATCHLISTS_STARTER_LISTS_FILE",), env=env, blank_env=True).value
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


__all__ = ["get_watchlists_starter_lists_file"]
