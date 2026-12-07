"""HTTP-free Watchlists source, settings, and group validation helpers."""

from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import SourceRow, WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.fetchers import validate_selector_rules

_YT_HOST_RE = re.compile(r"(^|\.)youtube\.com$|(^|\.)youtu\.be$", re.IGNORECASE)
_ALLOWED_URL_SCHEMES = {"http", "https"}
DEFAULT_MAX_SETTINGS_BYTES = 16384
_INVALID_YOUTUBE_RSS_URL_DETAIL = (
    "invalid_youtube_rss_url: use canonical feed URLs; "
    "channel → https://www.youtube.com/feeds/videos.xml?channel_id=..., "
    "playlist → https://www.youtube.com/feeds/videos.xml?playlist_id=..."
)


class SourceValidationError(ValueError):
    """Domain validation error raised for invalid source URLs, settings, or group links."""


class ForumSourcesDisabledError(SourceValidationError):
    """Raised when a forum source is requested while WATCHLIST_FORUMS_ENABLED is false."""


def _is_truthy(val: str | None) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def validate_http_url(url: str, *, field_name: str = "url") -> str:
    """Validate that a URL uses an explicit http or https scheme with a non-empty host."""
    cleaned = str(url or "").strip()
    if not cleaned:
        raise SourceValidationError(f"{field_name}_required")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise SourceValidationError(f"invalid_{field_name}: {exc}") from exc
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.netloc or not parsed.hostname:
        raise SourceValidationError(f"invalid_{field_name}_scheme: only http and https URLs are allowed")
    return cleaned


def is_youtube_url(url: str) -> bool:
    """Return True when the URL host belongs to YouTube."""
    try:
        host = (urlparse(url).hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        return bool(_YT_HOST_RE.search(host))
    except (TypeError, ValueError):
        return False


def is_youtube_feed_url(url: str) -> bool:
    """Return True only for canonical YouTube RSS feed URLs."""
    try:
        parsed = urlparse(url)
        if not parsed.path.lower().startswith("/feeds/videos.xml"):
            return False
        qs = {str(k).lower(): v for k, v in parse_qs(parsed.query or "").items()}
        return any(k in qs for k in ("channel_id", "playlist_id", "user"))
    except (TypeError, ValueError):
        return False


def normalize_youtube_feed_url(url: str) -> str | None:
    """Normalize supported YouTube channel, playlist, and user URLs to canonical feed URLs."""
    try:
        parsed = urlparse(url)
        qs = {str(k).lower(): v for k, v in parse_qs(parsed.query or "").items()}
        parts = [p for p in (parsed.path or "").split("/") if p]
        if "list" in qs and qs["list"]:
            return f"https://www.youtube.com/feeds/videos.xml?playlist_id={qs['list'][0]}"
        if len(parts) >= 2 and parts[0].lower() == "channel":
            return f"https://www.youtube.com/feeds/videos.xml?channel_id={parts[1]}"
        if len(parts) >= 2 and parts[0].lower() == "user":
            return f"https://www.youtube.com/feeds/videos.xml?user={parts[1]}"
    except (TypeError, ValueError):
        return None
    return None


def forums_enabled() -> bool:
    """Return True when experimental forum sources are enabled by environment config."""
    return _is_truthy(os.getenv("WATCHLIST_FORUMS_ENABLED", ""))


def forum_default_top_n() -> int:
    """Default number of forum links to probe when no explicit top_n is set."""
    raw = os.getenv("WATCHLIST_FORUM_DEFAULT_TOP_N")
    if raw is None or not str(raw).strip():
        return 20
    try:
        parsed = int(str(raw).strip())
    except ValueError:
        return 20
    return 20 if parsed <= 0 else min(parsed, 200)


def ensure_forum_enabled(source_type: str) -> None:
    """Raise ForumSourcesDisabledError when source_type is forum and forums are disabled."""
    if str(source_type or "").strip().lower() == "forum" and not forums_enabled():
        raise ForumSourcesDisabledError("forum_sources_disabled")


def ensure_youtube_feed_url(url: str, source_type: str) -> None:
    """Raise SourceValidationError if an RSS YouTube URL is not a canonical feed URL."""
    if str(source_type or "").strip().lower() != "rss":
        return
    if is_youtube_url(url) and not is_youtube_feed_url(url):
        raise SourceValidationError(_INVALID_YOUTUBE_RSS_URL_DETAIL)


def normalize_and_validate_source_url(url: str, source_type: str) -> tuple[str, bool]:
    """Validate source_type/URL and normalize supported YouTube RSS URLs."""
    st = str(source_type or "").strip().lower()
    if st not in {"rss", "site", "forum"}:
        raise SourceValidationError("invalid_source_type")
    ensure_forum_enabled(st)
    cleaned = validate_http_url(url, field_name="url")
    if st == "rss" and is_youtube_url(cleaned) and not is_youtube_feed_url(cleaned):
        normalized = normalize_youtube_feed_url(cleaned)
        if normalized:
            return normalized, True
        raise SourceValidationError(_INVALID_YOUTUBE_RSS_URL_DETAIL)
    return cleaned, False


def validate_source_settings(
    settings: dict[str, Any] | None,
    *,
    max_bytes: int = DEFAULT_MAX_SETTINGS_BYTES,
    check_selectors: bool = True,
) -> dict[str, Any]:
    """Validate source settings structure, UTF-8 byte size, list_url scheme, and optional selector rules."""
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise SourceValidationError("settings_must_be_object")
    try:
        encoded = json.dumps(settings, ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("settings_not_json_serializable") from exc
    if len(encoded) > max_bytes:
        raise SourceValidationError(f"settings_too_large: max {max_bytes} bytes")
    scrape_rules = settings.get("scrape_rules")
    if scrape_rules is not None:
        if not isinstance(scrape_rules, dict):
            raise SourceValidationError("scrape_rules_must_be_object")
        list_url = scrape_rules.get("list_url")
        if list_url is not None and str(list_url).strip():
            validate_http_url(str(list_url), field_name="scrape_rules.list_url")
        if check_selectors:
            try:
                validation = validate_selector_rules(scrape_rules)
            except TypeError as exc:
                raise SourceValidationError(f"invalid_scrape_rules: {exc}") from exc
            errors = validation.get("errors") or []
            if errors:
                raise SourceValidationError(f"invalid_scrape_rules: {errors[0]}")
    return settings


def validate_group_parent(
    db: WatchlistsDatabase,
    *,
    group_id: int | None,
    parent_group_id: int | None,
) -> int | None:
    """Validate parent group ownership, self-parenting, and ancestor cycles."""
    if parent_group_id is None:
        return None
    if isinstance(parent_group_id, bool):
        raise SourceValidationError("invalid_parent_group_id")
    try:
        pid = int(parent_group_id)
    except (TypeError, ValueError) as exc:
        raise SourceValidationError("invalid_parent_group_id") from exc
    if pid < 1:
        raise SourceValidationError("invalid_parent_group_id")
    target_id: int | None = None
    if group_id is not None:
        if isinstance(group_id, bool):
            raise SourceValidationError("invalid_group_id")
        target_id = int(group_id)
        if pid == target_id:
            raise SourceValidationError("group_self_parent")
    try:
        current = db.get_group(pid)
    except KeyError:
        raise KeyError("parent_group_not_found") from None

    if target_id is not None:
        seen: set[int] = {pid}
        cursor = current.parent_group_id
        while cursor is not None:
            cid = int(cursor)
            if cid == target_id or cid in seen:
                raise SourceValidationError("group_parent_cycle")
            seen.add(cid)
            try:
                cursor = db.get_group(cid).parent_group_id
            except KeyError:
                break
    return pid


def create_or_attach_source_non_clobbering(
    db: WatchlistsDatabase,
    *,
    name: str,
    url: str,
    source_type: str,
    active: bool = True,
    settings_json: str | None = None,
    tags: list[str] | None = None,
    group_ids: list[int] | None = None,
    watchlist_id: int | None = None,
) -> tuple[SourceRow, bool]:
    """Create a source or merge tags/groups/watchlist attachment on an existing URL."""
    clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
    clean_group_ids = [int(g) for g in (group_ids or [])]
    if watchlist_id is not None:
        db.get_watchlist(int(watchlist_id))

    row = db.create_source(
        name=name,
        url=url,
        source_type=source_type,
        active=active,
        settings_json=settings_json,
        tags=clean_tags,
        group_ids=clean_group_ids,
        watchlist_id=watchlist_id,
    )
    was_created = bool(getattr(row, "was_created", False))
    if not was_created:
        if clean_tags:
            merged_tags = list(dict.fromkeys([*(row.tags or []), *clean_tags]))
            row.tags = db.set_source_tags(row.id, merged_tags)  # type: ignore[attr-defined]
        if clean_group_ids:
            existing_groups = db.get_source_group_ids(row.id)
            merged_groups = list(dict.fromkeys([*existing_groups, *clean_group_ids]))
            db.set_source_groups(row.id, merged_groups)
        if watchlist_id is not None:
            db.add_source_to_watchlist(int(watchlist_id), row.id)
    return db.get_source(row.id), was_created
