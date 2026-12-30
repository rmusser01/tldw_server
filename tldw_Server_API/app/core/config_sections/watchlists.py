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


def watchlists_opml_max_bytes() -> int:
    """Return bounded OPML upload size limit in bytes from ``WATCHLISTS_OPML_MAX_BYTES``."""
    raw = (resolve(("WATCHLISTS_OPML_MAX_BYTES",)).value or "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return 5 * 1024 * 1024


__all__ = [
    "get_watchlists_forum_default_top_n",
    "get_watchlists_forums_enabled",
    "get_watchlists_starter_lists_file",
    "watchlists_opml_max_bytes",
]
