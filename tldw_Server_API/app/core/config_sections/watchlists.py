"""Watchlists configuration helpers routed through ``config_sections`` (TASK-16131, TASK-16132)."""

from __future__ import annotations

from collections.abc import Mapping

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve


def get_watchlists_starter_lists_file(env: Mapping[str, str] | None = None) -> str | None:
    """Return the configured ``WATCHLISTS_STARTER_LISTS_FILE`` path, or ``None`` when unset or blank."""
    raw = resolve(("WATCHLISTS_STARTER_LISTS_FILE",), env=env, blank_env=True).value
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def get_watchlists_forums_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when experimental forum sources are enabled via ``WATCHLIST_FORUMS_ENABLED``."""
    raw = resolve(("WATCHLIST_FORUMS_ENABLED",), env=env, blank_env=True).value
    return is_truthy(raw)


def get_watchlists_forum_default_top_n(env: Mapping[str, str] | None = None) -> int:
    """Return bounded default forum discovery link count from ``WATCHLIST_FORUM_DEFAULT_TOP_N``."""
    raw = resolve(("WATCHLIST_FORUM_DEFAULT_TOP_N",), env=env, blank_env=True).value
    if raw is None or not str(raw).strip():
        return 20
    try:
        parsed = int(str(raw).strip())
    except ValueError:
        return 20
    return 20 if parsed <= 0 else min(parsed, 200)


def _parse_positive_int(key: str, default: int, env: Mapping[str, str] | None = None) -> int:
    raw = resolve((key,), env=env, blank_env=True).value
    if raw is None or not str(raw).strip():
        return default
    try:
        parsed = int(str(raw).strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def get_websub_push_max_bytes(env: Mapping[str, str] | None = None) -> int:
    """Return positive byte ceiling for incoming WebSub push payloads (default 4 MiB)."""
    return _parse_positive_int("WEBSUB_PUSH_MAX_BYTES", 4 * 1024 * 1024, env=env)


def get_websub_push_max_items(env: Mapping[str, str] | None = None) -> int:
    """Return positive entry ceiling for incoming WebSub push payloads (default 1000)."""
    return _parse_positive_int("WEBSUB_PUSH_MAX_ITEMS", 1000, env=env)


__all__ = [
    "get_watchlists_forum_default_top_n",
    "get_watchlists_forums_enabled",
    "get_watchlists_starter_lists_file",
    "get_websub_push_max_bytes",
    "get_websub_push_max_items",
]
