"""Watchlists configuration helpers routed through ``config_sections`` (TASK-16131, TASK-16132)."""

from __future__ import annotations

from collections.abc import Mapping

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve
from .types import ConfigParserLike


def _parse_int_setting(
    key: str,
    *,
    default: int,
    minimum: int,
    config_parser: ConfigParserLike | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    raw = resolve(
        (key,),
        (("watchlist", key),),
        config_parser=config_parser,
        env=env,
        default=str(default),
    ).value
    if raw is None or not str(raw).strip():
        return default
    try:
        parsed = int(str(raw).strip())
    except ValueError:
        return default
    return max(minimum, parsed)


def get_watchlist_max_concurrency(
    *,
    config_parser: ConfigParserLike | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return bounded server ceiling for Watchlist per-run source worker concurrency."""
    return _parse_int_setting(
        "WATCHLIST_MAX_CONCURRENCY",
        default=8,
        minimum=1,
        config_parser=config_parser,
        env=env,
    )


def get_watchlist_per_host_delay_ms(
    *,
    config_parser: ConfigParserLike | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Return bounded server floor (ms) between Watchlist fetches to the same host."""
    return _parse_int_setting(
        "WATCHLIST_PER_HOST_DELAY_MS",
        default=0,
        minimum=0,
        config_parser=config_parser,
        env=env,
    )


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


__all__ = [
    "get_watchlist_max_concurrency",
    "get_watchlist_per_host_delay_ms",
    "get_watchlists_forum_default_top_n",
    "get_watchlists_forums_enabled",
    "get_watchlists_starter_lists_file",
]
