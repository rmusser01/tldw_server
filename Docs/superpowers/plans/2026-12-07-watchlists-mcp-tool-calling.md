# Watchlists MCP Tool-Calling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose Watchlists management (22 `watchlists.*` tools across watchlists, sources/feeds, groups, tags, scraped items, and bounded egress-guarded feed preview/autodiscovery) via `MCP_unified` with shared HTTP-free validation and preview helpers.

**Architecture:** Extract non-HTTP source validation, non-clobbering create/attach, and bounded egress-checked preview builders out of the 8,700-line `endpoints/watchlists.py` into `app/core/Watchlists/source_validation.py` and `app/core/Watchlists/source_preview.py`, harden `fetchers.py` (`feed_title` parsing + tenant egress in `fetch_site_top_links`), implement `WatchlistsModule(BaseModule)` in `MCP_unified`, and register it in `mcp_modules.yaml`, `module_surface.py`, and `mcp_tool_categories.yaml`.

**Tech Stack:** Python 3.11+, FastAPI/Pydantic v2, SQLite/PostgreSQL via `WatchlistsDatabase`, `MCP_unified` (`BaseModule`, `ToolExecutor`), `pytest`, `bandit`.

**Spec:** `Docs/superpowers/specs/2026-12-07-watchlists-mcp-tool-calling-design.md` (`TASK-16073`)

## Global Constraints

- **Authenticated numeric user scope:** Every MCP tool requires a numeric `context.user_id`; tool arguments never accept `user_id` or DB path keys (`tool_execution/security.py`).
- **Tenant scope:** `tenant_id` for `watchlists.sources.test` is derived strictly from trusted `context.metadata` (`tenant_id` / `org_id`, fallback `"default"`), never from tool arguments.
- **URL & egress safety (ADR-026):** Only `http://` and `https://` URLs are allowed (including `settings.scrape_rules.list_url`). All preview fetches (`fetch_rss_feed`, `fetch_site_items_with_rules`, `fetch_site_top_links` including `robots.txt` and discovered `Sitemap:` links) enforce `is_url_allowed_for_tenant`.
- **Network kill-switch:** When `allow_network_preview: false`, `watchlists.sources.test` is omitted from `get_tools()` and rejected if called directly.
- **Bounds:** `settings` <= 16 KiB; `create_bulk` <= 25 entries; list limits `<= 100` (`items` `<= 50`); `sources.test` limit `1..max_preview_limit` (hard cap `20`), `preview_timeout_seconds` default `8.0` (hard cap `12.0`), `scrape_rules` preview `max_pages=1`; `items.list` omits `content` and caps plain-text `summary` at `400` chars; `items.get` caps `content` at `max_content_chars` (default `4000`, cap `16000`).
- **Deletion safety:** Reversible soft-delete + restore only for watchlists and sources; hard delete only on `watchlists.groups.delete` (`destructiveHint: True`).
- **Untrusted external content:** Preview and scraped-item snippets strip raw HTML tags to plain text and include `"content_trust": "untrusted_external"`; `watchlists.sources.test` declares `"openWorldHint": True`.
- **Config ordering:** Append `watchlists` at the end of `tldw_Server_API/Config_Files/mcp_modules.yaml` (after `slides`) so existing `notes -> prompts -> skills` adjacency tests stay green.
- **DB lifecycle (ADR-020):** In SQLite mode, honor `context.db_paths["media"]` when present and close the per-call SQLite backend pool in `finally:`; in shared PostgreSQL content-backend mode, use `WatchlistsDatabase.for_user(user_id)` without closing the shared pool.

---

## File Structure Map

- **Create:** `tldw_Server_API/app/core/Watchlists/source_validation.py` — HTTP-free URL validation, YouTube-as-RSS canonicalization, forum flag gating, `settings` size/selector validation, group parent ownership/cycle validation, and `create_or_attach_source_non_clobbering`.
- **Create:** `tldw_Server_API/app/core/Watchlists/source_preview.py` — HTTP-free bounded source preview builder + HTML-to-plain-text sanitizer shared by REST `/sources/test` and MCP `watchlists.sources.test`.
- **Modify:** `tldw_Server_API/app/core/Watchlists/fetchers.py` — parse RSS/Atom `feed_title` in `fetch_rss_feed`; add `tenant_id` + `is_url_allowed_for_tenant` checks to `fetch_site_top_links` (including `robots.txt` and `Sitemap:`).
- **Modify:** `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py` — allow `update_group` to clear `parent_group_id` to `NULL` when `"parent_group_id"` key is explicitly `None`.
- **Modify:** `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py` — add optional `feed_title: str | None = None` to `PreviewResponse`.
- **Modify:** `tldw_Server_API/app/api/v1/endpoints/watchlists.py` — delegate source validation and `_build_source_preview_response` to the extracted core modules.
- **Create:** `tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py` — `WatchlistsModule(BaseModule)` exposing all 22 `watchlists.*` tools.
- **Modify:** `tldw_Server_API/Config_Files/mcp_modules.yaml`, `tldw_Server_API/app/core/MCP_unified/module_surface.py`, `tldw_Server_API/Config_Files/mcp_tool_categories.yaml` — module registration, risk tier, and per-tool rate-limit categories.
- **Create Tests:**
  - `tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py`
  - `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`
  - `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py`

---

### Task 1: Shared Watchlists Source Validation, Group Parent Checks & Non-Clobbering Create Helper

**Files:**
- Create: `tldw_Server_API/app/core/Watchlists/source_validation.py`
- Modify: `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py:2960-2974`
- Modify: `tldw_Server_API/app/api/v1/endpoints/watchlists.py:1806-1900`
- Test: `tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py`

**Interfaces:**
- Consumes: `WatchlistsDatabase` (`create_source`, `get_source`, `set_source_tags`, `set_source_groups`, `get_source_group_ids`, `get_group`, `list_groups`, `add_source_to_watchlist`), `validate_selector_rules` from `tldw_Server_API/app/core/Watchlists/fetchers.py`.
- Produces (from `tldw_Server_API.app.core.Watchlists.source_validation`):
  - `SourceValidationError(ValueError)`
  - `ForumSourcesDisabledError(SourceValidationError)`
  - `validate_http_url(url: str, *, field_name: str = "url") -> str`
  - `is_youtube_url(url: str) -> bool`, `is_youtube_feed_url(url: str) -> bool`, `normalize_youtube_feed_url(url: str) -> str | None`
  - `forums_enabled() -> bool`, `forum_default_top_n() -> int`, `ensure_forum_enabled(source_type: str) -> None`
  - `normalize_and_validate_source_url(url: str, source_type: str) -> tuple[str, bool]`
  - `validate_source_settings(settings: dict[str, Any] | None, *, max_bytes: int = 16384) -> dict[str, Any]`
  - `validate_group_parent(db: WatchlistsDatabase, *, group_id: int | None, parent_group_id: int | None) -> int | None`
  - `create_or_attach_source_non_clobbering(db: WatchlistsDatabase, *, name: str, url: str, source_type: str, active: bool = True, settings_json: str | None = None, tags: list[str] | None = None, group_ids: list[int] | None = None, watchlist_id: int | None = None) -> tuple[SourceRow, bool]`

- [ ] **Step 1: Write the failing unit tests**

Create `tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py`:

```python
from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.Watchlists.source_validation import (
    ForumSourcesDisabledError,
    SourceValidationError,
    create_or_attach_source_non_clobbering,
    normalize_and_validate_source_url,
    validate_group_parent,
    validate_http_url,
    validate_source_settings,
)


def _make_db(tmp_path, user_id: str = "1") -> WatchlistsDatabase:
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / f"u{user_id}.db"))
    )
    return WatchlistsDatabase(user_id=user_id, backend=backend)


@pytest.mark.unit
def test_validate_http_url_rejects_unsafe_schemes() -> None:
    assert validate_http_url("https://example.com/rss.xml") == "https://example.com/rss.xml"
    for bad in ("file:///etc/passwd", "javascript:alert(1)", "ftp://example.com/feed", "not-a-url", "https://"):
        with pytest.raises(SourceValidationError):
            validate_http_url(bad)


@pytest.mark.unit
def test_normalize_and_validate_source_url_youtube_and_forum(monkeypatch: pytest.MonkeyPatch) -> None:
    canonical, normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/channel/UC12345", "rss"
    )
    assert canonical == "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345"
    assert normalized is True

    with pytest.raises(SourceValidationError, match="invalid_youtube_rss_url"):
        normalize_and_validate_source_url("https://www.youtube.com/watch?v=abc", "rss")

    monkeypatch.delenv("WATCHLIST_FORUMS_ENABLED", raising=False)
    with pytest.raises(ForumSourcesDisabledError, match="forum_sources_disabled"):
        normalize_and_validate_source_url("https://forum.example.com", "forum")


@pytest.mark.unit
def test_validate_source_settings_bounds_and_list_url() -> None:
    assert validate_source_settings(None) == {}
    with pytest.raises(SourceValidationError, match="settings_too_large"):
        validate_source_settings({"blob": "x" * 20000}, max_bytes=16384)
    with pytest.raises(SourceValidationError):
        validate_source_settings({"scrape_rules": {"list_url": "file:///etc/hosts"}})


@pytest.mark.unit
def test_validate_group_parent_ownership_cycle_and_clear(tmp_path) -> None:
    db1 = _make_db(tmp_path, "1")
    db2 = _make_db(tmp_path, "2")
    g1 = db1.create_group("Root", None, None)
    g2 = db1.create_group("Child", None, g1.id)
    other = db2.create_group("OtherUser", None, None)

    assert validate_group_parent(db1, group_id=g2.id, parent_group_id=g1.id) == g1.id
    with pytest.raises(SourceValidationError, match="group_self_parent"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g1.id)
    with pytest.raises(SourceValidationError, match="group_parent_cycle"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g2.id)
    with pytest.raises(KeyError, match="parent_group_not_found"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=other.id + 999)

    updated = db1.update_group(g2.id, {"parent_group_id": None})
    assert updated.parent_group_id is None


@pytest.mark.unit
def test_create_or_attach_source_non_clobbering_merges_metadata(tmp_path) -> None:
    db = _make_db(tmp_path, "1")
    wl1 = db.create_watchlist(name="WL 1")
    wl2 = db.create_watchlist(name="WL 2")
    g1 = db.create_group("G1", None, None)
    g2 = db.create_group("G2", None, None)

    row1, created1 = create_or_attach_source_non_clobbering(
        db,
        name="Feed A",
        url="https://example.com/feed.xml",
        source_type="rss",
        tags=["tech"],
        group_ids=[g1.id],
        watchlist_id=wl1.id,
    )
    assert created1 is True
    assert set(row1.tags) == {"tech"}

    row2, created2 = create_or_attach_source_non_clobbering(
        db,
        name="Feed A Duplicate",
        url="https://example.com/feed.xml",
        source_type="rss",
        tags=["ai"],
        group_ids=[g2.id],
        watchlist_id=wl2.id,
    )
    assert created2 is False
    assert row2.id == row1.id
    assert set(row2.tags) == {"tech", "ai"}
    assert set(db.get_source_group_ids(row2.id)) == {g1.id, g2.id}
    assert set(db.list_source_watchlist_ids(row2.id)) == {wl1.id, wl2.id}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_Server_API.app.core.Watchlists.source_validation'`

- [ ] **Step 3: Implement `source_validation.py`, update `WatchlistsDatabase.update_group`, and wire `endpoints/watchlists.py`**

1. Create `tldw_Server_API/app/core/Watchlists/source_validation.py`:

```python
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


class SourceValidationError(ValueError):
    """Domain validation error raised for invalid source URLs, settings, or group links."""


class ForumSourcesDisabledError(SourceValidationError):
    """Raised when a forum source is requested while WATCHLIST_FORUMS_ENABLED is false."""


def _is_truthy(val: str | None) -> bool:
    return str(val or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def validate_http_url(url: str, *, field_name: str = "url") -> str:
    cleaned = str(url or "").strip()
    if not cleaned:
        raise SourceValidationError(f"{field_name}_required")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise SourceValidationError(f"invalid_{field_name}_scheme: only http and https URLs are allowed")
    return cleaned


def is_youtube_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        return bool(_YT_HOST_RE.search(host))
    except (TypeError, ValueError):
        return False


def is_youtube_feed_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if not parsed.path.lower().startswith("/feeds/videos.xml"):
            return False
        qs = {str(k).lower(): v for k, v in parse_qs(parsed.query or "").items()}
        return any(k in qs for k in ("channel_id", "playlist_id", "user"))
    except (TypeError, ValueError):
        return False


def normalize_youtube_feed_url(url: str) -> str | None:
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
    return _is_truthy(os.getenv("WATCHLIST_FORUMS_ENABLED", ""))


def forum_default_top_n() -> int:
    try:
        parsed = int(str(os.getenv("WATCHLIST_FORUM_DEFAULT_TOP_N", "20")).strip())
    except ValueError:
        return 20
    return 20 if parsed <= 0 else min(parsed, 200)


def ensure_forum_enabled(source_type: str) -> None:
    if str(source_type or "").strip().lower() == "forum" and not forums_enabled():
        raise ForumSourcesDisabledError("forum_sources_disabled")


def normalize_and_validate_source_url(url: str, source_type: str) -> tuple[str, bool]:
    st = str(source_type or "").strip().lower()
    if st not in {"rss", "site", "forum"}:
        raise SourceValidationError("invalid_source_type")
    ensure_forum_enabled(st)
    cleaned = validate_http_url(url, field_name="url")
    if st == "rss" and is_youtube_url(cleaned) and not is_youtube_feed_url(cleaned):
        normalized = normalize_youtube_feed_url(cleaned)
        if normalized:
            return normalized, True
        raise SourceValidationError(
            "invalid_youtube_rss_url: use canonical feed URLs; "
            "channel -> https://www.youtube.com/feeds/videos.xml?channel_id=..., "
            "playlist -> https://www.youtube.com/feeds/videos.xml?playlist_id=..."
        )
    return cleaned, False


def validate_source_settings(
    settings: dict[str, Any] | None,
    *,
    max_bytes: int = DEFAULT_MAX_SETTINGS_BYTES,
) -> dict[str, Any]:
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
        validation = validate_selector_rules(scrape_rules)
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
    if parent_group_id is None:
        return None
    pid = int(parent_group_id)
    if pid < 1:
        raise SourceValidationError("invalid_parent_group_id")
    if group_id is not None and pid == int(group_id):
        raise SourceValidationError("group_self_parent")
    try:
        current = db.get_group(pid)
    except KeyError:
        raise KeyError("parent_group_not_found") from None

    if group_id is not None:
        target_id = int(group_id)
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
```

2. Update `WatchlistsDatabase.update_group` in `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py:2960-2974` so explicit `{"parent_group_id": None}` clears `parent_group_id = NULL`:

```python
    def update_group(self, group_id: int, patch: dict[str, Any]) -> GroupRow:
        fields = []
        params: list[Any] = []
        for key in ("name", "description"):
            if key in patch and patch[key] is not None:
                fields.append(f"{key} = ?")
                params.append(patch[key])
        if "parent_group_id" in patch:
            fields.append("parent_group_id = ?")
            params.append(patch["parent_group_id"])
        if fields:
            params.extend([group_id, self.user_id])
            self.backend.execute(
                f"UPDATE groups SET {', '.join(fields)} WHERE id = ? AND user_id = ?",  # nosec B608
                tuple(params),
            )
        return self.get_group(group_id)
```

3. Delegate `_is_youtube_url`, `_is_youtube_feed_url`, `_normalize_youtube_feed_url`, `_forums_enabled`, `_forum_default_top_n`, `_raise_if_forum_disabled`, and `_validate_youtube_feed_or_raise` in `tldw_Server_API/app/api/v1/endpoints/watchlists.py:1806-1900` to `source_validation.py` (mapping `SourceValidationError` -> `HTTPException(status_code=400, detail=str(exc))`).

- [ ] **Step 4: Run tests to verify pass**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py -v`  
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/Watchlists/source_validation.py \
        tldw_Server_API/app/core/DB_Management/Watchlists_DB.py \
        tldw_Server_API/app/api/v1/endpoints/watchlists.py \
        tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py
git commit -m "feat(watchlists): extract shared source validation and non-clobbering create helpers (TASK-16073)"
```

---

### Task 2: Fetcher Hardening (`feed_title` + `fetch_site_top_links` Tenant Egress) & Shared `source_preview.py`

**Files:**
- Create: `tldw_Server_API/app/core/Watchlists/source_preview.py`
- Modify: `tldw_Server_API/app/core/Watchlists/fetchers.py:360-480` and `735-803`
- Modify: `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py:690-698`
- Modify: `tldw_Server_API/app/api/v1/endpoints/watchlists.py:2553-2825`
- Test: `tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py`

**Interfaces:**
- Consumes: `source_validation` (`normalize_and_validate_source_url`, `validate_source_settings`, `forum_default_top_n`), `fetchers` (`fetch_rss_feed`, `fetch_site_items_with_rules`, `fetch_site_top_links`, `validate_selector_rules`).
- Produces:
  - `fetch_rss_feed(...)` returns `"feed_title": str | None` on HTTP 200.
  - `fetch_site_top_links(base_url: str, *, top_n: int = 10, method: str = "frontpage", tenant_id: str = "default") -> list[str]` enforces `is_url_allowed_for_tenant(..., tenant_id)` on `base_url`, `/robots.txt`, and any discovered `Sitemap:` URL.
  - `PreviewResponse.feed_title: str | None = None`.
  - `tldw_Server_API.app.core.Watchlists.source_preview`:
    - `SourcePreviewError(RuntimeError)`
    - `strip_html_to_text(value: str | None, *, max_chars: int = 400) -> str`
    - `build_source_preview(*, source_id: int, source_url: str, source_type: str, settings: dict[str, Any] | None, limit: int, tenant_id: str = "default", etag: str | None = None, last_modified: str | None = None, timeout_seconds: float | None = None, clamp_scrape_pages: bool = False) -> PreviewResponse`

- [ ] **Step 1: Append failing preview, `feed_title`, and tenant-egress tests to `test_source_validation_and_preview.py`**

```python
@pytest.mark.asyncio
@pytest.mark.unit
async def test_fetch_rss_feed_extracts_channel_feed_title(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Watchlists import fetchers

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>Example Tech News</title>
      <item><title>Story 1</title><link>https://example.com/1</link><description>&lt;b&gt;Hi&lt;/b&gt;</description></item>
    </channel></rss>"""

    class _FakeResp:
        status_code = 200
        headers = {}
        text = rss_xml

        async def aclose(self) -> None:
            return None

    async def _fake_afetch(**kwargs):
        return _FakeResp()

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed_for_tenant", lambda url, tenant_id: True)
    monkeypatch.setattr("tldw_Server_API.app.core.http_client.afetch", _fake_afetch)

    res = await fetchers.fetch_rss_feed("https://example.com/rss.xml", tenant_id="tenant-a")
    assert res["status"] == 200
    assert res["feed_title"] == "Example Tech News"
    assert len(res["items"]) == 1


@pytest.mark.asyncio
@pytest.mark.unit
async def test_fetch_site_top_links_enforces_tenant_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Watchlists import fetchers

    checked: list[tuple[str, str]] = []

    def _deny(url: str, tenant_id: str) -> bool:
        checked.append((url, tenant_id))
        return False

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed_for_tenant", _deny)

    urls = await fetchers.fetch_site_top_links("https://blocked.example.com", top_n=5, method="frontpage", tenant_id="tenant-x")
    assert urls == []
    assert ("https://blocked.example.com", "tenant-x") in checked


@pytest.mark.asyncio
@pytest.mark.unit
async def test_build_source_preview_returns_feed_title_discovered_feeds_and_sanitized_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Watchlists import source_preview

    async def _fake_fetch_rss(url: str, **kwargs):
        return {
            "status": 200,
            "feed_title": "Security Brief",
            "items": [{"title": "Alert", "url": "https://sec.example.com/a", "summary": "<p>Hello <b>world</b></p>"}],
            "feed_links": ["https://sec.example.com/atom.xml"],
        }

    monkeypatch.setattr(source_preview, "fetch_rss_feed", _fake_fetch_rss)
    preview = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://sec.example.com/rss.xml",
        source_type="rss",
        settings={},
        limit=5,
        tenant_id="tenant-1",
    )
    assert preview.feed_title == "Security Brief"
    assert preview.diagnostics is not None
    assert preview.diagnostics.suggested_feed_urls == ["https://sec.example.com/atom.xml"]
    assert source_preview.strip_html_to_text("<p>Hello <b>world</b></p>", max_chars=20) == "Hello world"
```

- [ ] **Step 2: Run tests to verify failure**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py -v`  
Expected: FAIL on the 3 new tests (`source_preview` missing, `feed_title` missing, `tenant_id` unexpected kwarg).

- [ ] **Step 3: Implement `fetchers.py` hardening, `PreviewResponse.feed_title`, `source_preview.py`, and rewire `endpoints/watchlists.py`**

1. In `tldw_Server_API/app/core/Watchlists/fetchers.py`:
   - In `fetch_rss_feed` (lines 738–800): parse channel/feed title right before returning:
     ```python
     channel_node = root.find("channel")
     feed_title = (
         _find_text(channel_node, ["title"])
         if channel_node is not None
         else _find_text(root, ["title", atom_title_tag])
     )
     ```
     and include `"feed_title": feed_title` in the `status: 200` dict.
   - In `fetch_site_top_links` (lines 360–480): add `tenant_id: str = "default"` keyword argument, import `is_url_allowed_for_tenant`, and check egress before `base_url`, inside `_fetch_text(url, timeout)`, and before `scraper.scrape_sitemap(sitemap_to_use, ...)` — returning `[]` when `base_url` is denied and `None` from `_detect_sitemap` when a `Sitemap:` line is denied.
2. In `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py:690-698`: add `feed_title: str | None = None` to `PreviewResponse`.
3. Create `tldw_Server_API/app/core/Watchlists/source_preview.py` moving `_build_source_preview_diagnostics`, `_apply_fetch_diagnostic_events`, `_format_fetch_diagnostic_error`, `_infer_source_dedupe_preview_key`, and `build_source_preview(...)` (with `timeout_seconds` wrapped in `asyncio.wait_for`, `clamp_scrape_pages=True` forcing `rules["pagination"] = None` / `max_pages=1`, passing `tenant_id` to `fetch_site_top_links`, propagating `feed_title`, and providing `strip_html_to_text(value, max_chars=400)` using `re.sub(r"<[^>]+>", " ", ...)` + `html.unescape` + whitespace collapse).
4. Update `tldw_Server_API/app/api/v1/endpoints/watchlists.py` `_build_source_preview_response` to delegate directly to `source_preview.build_source_preview(...)`, mapping `SourceValidationError` -> `HTTPException(400, detail=str(exc))`.

- [ ] **Step 4: Run tests to verify pass (including existing REST preview regression tests)**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py -v`  
Expected: All 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/Watchlists/fetchers.py \
        tldw_Server_API/app/core/Watchlists/source_preview.py \
        tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py \
        tldw_Server_API/app/api/v1/endpoints/watchlists.py \
        tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py
git commit -m "feat(watchlists): add feed_title, tenant egress on site preview, and shared source_preview helper (TASK-16073)"
```

---

### Task 3: `WatchlistsModule` Core Scaffold, DB Lifecycle & Watchlists/Groups/Tags Tools (11 Tools)

**Files:**
- Create: `tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py`
- Test: `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`

**Interfaces:**
- Consumes: `BaseModule`, `ModuleConfig`, `create_tool_definition`, `WatchlistsDatabase`, `DatabaseBackendFactory`, `DatabaseConfig`, `BackendType`, `validate_group_parent`.
- Produces: `WatchlistsModule(BaseModule)` implementing:
  - `_require_user_id(context) -> int`, `_resolve_tenant_id(context) -> str`, `_open_db(context) -> tuple[WatchlistsDatabase, bool]`, `_close_db(db, owns_backend)`
  - 6 Watchlists tools: `watchlists.list`, `watchlists.get`, `watchlists.create`, `watchlists.update`, `watchlists.delete`, `watchlists.restore`
  - 5 Groups & Tags tools: `watchlists.groups.list`, `watchlists.groups.create`, `watchlists.groups.update`, `watchlists.groups.delete` (`destructiveHint: True`), `watchlists.tags.list`

- [ ] **Step 1: Write the failing MCP module tests for Watchlists, Groups, Tags, and isolation**

Create `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`:

```python
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module import WatchlistsModule


def _ctx(tmp_path: Path, user_id: str | None = "1", metadata: dict | None = None):
    db_path = str(tmp_path / f"user_{user_id or 'anon'}_media.db")
    return SimpleNamespace(
        user_id=user_id,
        client_id="test_client",
        db_paths={"media": db_path},
        metadata=metadata or {},
    )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_module_requires_authenticated_numeric_user(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    await mod.on_initialize()
    for bad_uid in (None, "", "anonymous", "abc"):
        with pytest.raises(ValueError, match="numeric user_id"):
            await mod.execute_tool("watchlists.list", {}, _ctx(tmp_path, user_id=bad_uid))


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_crud_soft_delete_restore_and_user_isolation(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx1 = _ctx(tmp_path, "1")
    ctx2 = _ctx(tmp_path, "2")

    created = await mod.execute_tool(
        "watchlists.create",
        {"name": "AI News", "domain": "news", "priority": "high", "tags": ["ai", "news"]},
        ctx1,
    )
    wl_id = created["id"]
    assert created["name"] == "AI News"
    assert created["domain"] == "news"

    listed = await mod.execute_tool("watchlists.list", {"include_summary": True}, ctx1)
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == wl_id
    assert "summary" in listed["items"][0]

    # User 2 cannot read or mutate User 1's watchlist
    with pytest.raises(ValueError, match="watchlist_not_found"):
        await mod.execute_tool("watchlists.get", {"watchlist_id": wl_id}, ctx2)

    updated = await mod.execute_tool("watchlists.update", {"watchlist_id": wl_id, "priority": "critical"}, ctx1)
    assert updated["priority"] == "critical"

    deleted = await mod.execute_tool("watchlists.delete", {"watchlist_id": wl_id}, ctx1)
    assert deleted["deleted"] is True
    assert deleted["restore_expires_at"] is not None

    restored = await mod.execute_tool("watchlists.restore", {"watchlist_id": wl_id}, ctx1)
    assert restored["id"] == wl_id
    assert restored["deleted_at"] is None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_watchlists_groups_lifecycle_cycle_check_and_tags_list(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx = _ctx(tmp_path, "1")

    root = await mod.execute_tool("watchlists.groups.create", {"name": "News"}, ctx)
    child = await mod.execute_tool(
        "watchlists.groups.create", {"name": "World", "parent_group_id": root["id"]}, ctx
    )
    assert child["parent_group_id"] == root["id"]

    with pytest.raises(ValueError, match="group_parent_cycle"):
        await mod.execute_tool(
            "watchlists.groups.update",
            {"group_id": root["id"], "parent_group_id": child["id"]},
            ctx,
        )

    unnested = await mod.execute_tool(
        "watchlists.groups.update", {"group_id": child["id"], "parent_group_id": None}, ctx
    )
    assert unnested["parent_group_id"] is None

    deleted = await mod.execute_tool("watchlists.groups.delete", {"group_id": child["id"]}, ctx)
    assert deleted == {"deleted": True, "group_id": child["id"]}

    tags = await mod.execute_tool("watchlists.tags.list", {}, ctx)
    assert tags["items"] == []
    assert tags["total"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module'`

- [ ] **Step 3: Implement `WatchlistsModule` core scaffold and the first 11 tools**

Create `tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py`:
- Implement `_require_user_id(context)` checking `int(str(uid).strip()) >= 1`.
- Implement `_resolve_tenant_id(context)` reading `metadata.get("tenant_id") or metadata.get("org_id")` normalized to non-empty string or `"default"`.
- Implement `_open_db(context)` checking `TLDW_CONTENT_DB_BACKEND` / content settings: if PostgreSQL, return `(WatchlistsDatabase.for_user(uid), False)` (calling `ensure_schema_once()`); if SQLite, open `context.db_paths.get("media") or str(DatabasePaths.get_media_db_path(uid))` via `DatabaseBackendFactory.create_backend(...)` and return `(WatchlistsDatabase(user_id=uid, backend=backend), True)`.
- Implement `_close_db(db, owns_backend)`: when `owns_backend` is `True`, call `db.backend.get_pool().close_all()` inside a suppressed non-critical exception block.
- Implement `get_tools()`, `validate_tool_arguments()`, and `execute_tool()` for all 6 Watchlists tools + 5 Groups/Tags tools (with `watchlists.groups.delete` carrying `"destructiveHint": True`, all list/get tools carrying `"readOnlyHint": True`, and all tools carrying `"auth_required": True`). Map `KeyError` / `SourceValidationError` to clean sanitized `ValueError` messages.

- [ ] **Step 4: Run tests to verify pass**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py -v`  
Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py \
        tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py
git commit -m "feat(mcp): add WatchlistsModule core scaffold with watchlists, groups, and tags tools (TASK-16073)"
```

---

### Task 4: `WatchlistsModule` Sources & Scraped Items Tools (11 Tools, Full 22-Tool Surface)

**Files:**
- Modify: `tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py`
- Test: `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`

**Interfaces:**
- Consumes: `source_validation` (`normalize_and_validate_source_url`, `validate_source_settings`, `create_or_attach_source_non_clobbering`), `source_preview` (`build_source_preview`, `strip_html_to_text`), `Personalization` companion hooks (`record_watchlist_source_created/updated/deleted/restored`, `record_watchlist_item_updated`).
- Produces (additional 11 tools on `WatchlistsModule`, 22 total):
  - Sources (8): `watchlists.sources.list`, `watchlists.sources.get`, `watchlists.sources.create`, `watchlists.sources.create_bulk`, `watchlists.sources.update`, `watchlists.sources.delete`, `watchlists.sources.restore`, `watchlists.sources.test` (omitted & blocked when `allow_network_preview: false`; `"openWorldHint": True`).
  - Scraped Items (3): `watchlists.items.list`, `watchlists.items.get`, `watchlists.items.update`.

- [ ] **Step 1: Append failing tests for Sources (CRUD, bulk, duplicate merge, ADR-116 resume, `allow_network_preview` gating) and Scraped Items**

Append to `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`:

```python
@pytest.mark.asyncio
@pytest.mark.unit
async def test_sources_create_duplicate_merge_bulk_update_delete_restore(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx = _ctx(tmp_path, "1")
    wl = await mod.execute_tool("watchlists.create", {"name": "Tech"}, ctx)

    r1 = await mod.execute_tool(
        "watchlists.sources.create",
        {"name": "Feed 1", "url": "https://example.com/rss.xml", "tags": ["tech"], "watchlist_id": wl["id"]},
        ctx,
    )
    assert r1["created"] is True
    sid = r1["source"]["id"]

    r2 = await mod.execute_tool(
        "watchlists.sources.create",
        {"name": "Feed 1 Again", "url": "https://example.com/rss.xml", "tags": ["ai"], "watchlist_id": wl["id"]},
        ctx,
    )
    assert r2["created"] is False
    assert set(r2["source"]["tags"]) == {"tech", "ai"}

    bulk = await mod.execute_tool(
        "watchlists.sources.create_bulk",
        {
            "watchlist_id": wl["id"],
            "tags": ["batch"],
            "sources": [
                {"name": "Good", "url": "https://good.example.com/rss.xml"},
                {"name": "Bad", "url": "file:///etc/passwd"},
                {"name": "Existing", "url": "https://example.com/rss.xml"},
            ],
        },
        ctx,
    )
    assert bulk["created_count"] == 1
    assert bulk["existing_count"] == 1
    assert bulk["failed_count"] == 1

    # Duplicate URL collision on update returns clean error
    good_id = next(item["source_id"] for item in bulk["results"] if item["created"])
    with pytest.raises(ValueError, match="source_url_already_exists"):
        await mod.execute_tool(
            "watchlists.sources.update",
            {"source_id": good_id, "url": "https://example.com/rss.xml"},
            ctx,
        )

    # Re-activating a paused source resets consec_errors per ADR-116
    await mod.execute_tool("watchlists.sources.update", {"source_id": sid, "active": False}, ctx)
    db, owns = mod._open_db(ctx)
    try:
        db.update_source_scrape_meta(sid, consec_errors=10, status="paused")
    finally:
        mod._close_db(db, owns)
    resumed = await mod.execute_tool("watchlists.sources.update", {"source_id": sid, "active": True}, ctx)
    assert resumed["active"] is True
    assert resumed["consec_errors"] == 0

    deleted = await mod.execute_tool("watchlists.sources.delete", {"source_id": sid}, ctx)
    assert deleted["deleted"] is True
    restored = await mod.execute_tool("watchlists.sources.restore", {"source_id": sid}, ctx)
    assert restored["id"] == sid


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sources_test_respects_allow_network_preview_and_tenant_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disabled_mod = WatchlistsModule(ModuleConfig(name="watchlists", settings={"allow_network_preview": False}))
    tool_names = {t["name"] for t in await disabled_mod.get_tools()}
    assert "watchlists.sources.test" not in tool_names
    with pytest.raises(ValueError, match="network_preview_disabled"):
        await disabled_mod.execute_tool("watchlists.sources.test", {"url": "https://example.com/rss.xml"}, _ctx(tmp_path))

    enabled_mod = WatchlistsModule(ModuleConfig(name="watchlists", settings={"allow_network_preview": True}))
    enabled_tools = {t["name"]: t for t in await enabled_mod.get_tools()}
    assert enabled_tools["watchlists.sources.test"]["metadata"]["openWorldHint"] is True

    captured: dict[str, str] = {}

    async def _fake_preview(**kwargs):
        from tldw_Server_API.app.api.v1.schemas.pagination import OffsetPaginationMeta
        from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (
            PreviewItem,
            PreviewResponse,
            SourcePreviewDiagnostics,
        )

        captured["tenant_id"] = kwargs["tenant_id"]
        return PreviewResponse(
            feed_title="Demo Feed",
            items=[
                PreviewItem(
                    source_id=0,
                    source_type="rss",
                    url="https://example.com/p1",
                    title="Post 1",
                    summary="<b>HTML</b> " + ("x" * 600),
                    published_at="2026-12-07T00:00:00Z",
                    decision="ingest",
                    flagged=False,
                )
            ],
            total=1,
            pagination=OffsetPaginationMeta(limit=10, offset=0, total=1, count=1, has_more=False, next_offset=None),
            ingestable=1,
            filtered=0,
            diagnostics=SourcePreviewDiagnostics(
                fetch_mode="rss",
                fetch_status=200,
                suggested_feed_urls=["https://example.com/rss.xml"],
            ),
        )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module.build_source_preview",
        _fake_preview,
    )
    res = await enabled_mod.execute_tool(
        "watchlists.sources.test",
        {"url": "https://example.com/rss.xml", "limit": 5},
        _ctx(tmp_path, "1", metadata={"tenant_id": "acme-org"}),
    )
    assert captured["tenant_id"] == "acme-org"
    assert res["feed_title"] == "Demo Feed"
    assert res["discovered_feeds"] == ["https://example.com/rss.xml"]
    assert res["content_trust"] == "untrusted_external"
    assert "<b>" not in res["items"][0]["summary"]
    assert len(res["items"][0]["summary"]) <= 400


@pytest.mark.asyncio
@pytest.mark.unit
async def test_scraped_items_list_get_truncation_and_status_enum(tmp_path: Path) -> None:
    mod = WatchlistsModule(ModuleConfig(name="watchlists"))
    ctx = _ctx(tmp_path, "1")
    db, owns = mod._open_db(ctx)
    try:
        wl = db.create_watchlist(name="News")
        src = db.create_source(name="S", url="https://example.com/rss", source_type="rss", watchlist_id=wl.id)
        job = db.create_job(name="J", description=None, scope_json="{}", watchlist_id=wl.id)
        run = db.create_run(job.id, status="succeeded")
        item = db.record_scraped_item(
            run_id=run.id,
            job_id=job.id,
            source_id=src.id,
            url="https://example.com/a1",
            title="Article 1",
            summary="<p>Summary</p>",
            content="A" * 5000,
            status="ingested",
        )
    finally:
        mod._close_db(db, owns)

    listed = await mod.execute_tool("watchlists.items.list", {"watchlist_id": wl.id}, ctx)
    assert listed["content_trust"] == "untrusted_external"
    assert "content" not in listed["items"][0]
    assert listed["items"][0]["has_content"] is True
    assert listed["items"][0]["summary"] == "Summary"

    fetched = await mod.execute_tool(
        "watchlists.items.get", {"item_id": item.id, "max_content_chars": 500}, ctx
    )
    assert fetched["truncated"] is True
    assert len(fetched["content"]) == 500
    assert fetched["content_trust"] == "untrusted_external"

    updated = await mod.execute_tool(
        "watchlists.items.update",
        {"item_id": item.id, "reviewed": True, "status": "reviewed", "queued_for_briefing": True},
        ctx,
    )
    assert updated["reviewed"] is True
    assert updated["status"] == "reviewed"

    with pytest.raises(ValueError, match="status"):
        await mod.execute_tool("watchlists.items.update", {"item_id": item.id, "status": "bogus"}, ctx)
```

- [ ] **Step 2: Run test to verify failure**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py -v`  
Expected: FAIL on the 3 new tests (`Unknown tool: watchlists.sources.create`, etc.).

- [ ] **Step 3: Implement the 8 Sources tools and 3 Scraped Items tools in `watchlists_module.py`**

Add to `WatchlistsModule`:
- Config helpers: `_allow_network_preview() -> bool` (default `True`), `_max_preview_limit() -> int` (clamped `1..20`, default `20`), `_preview_timeout_seconds() -> float` (clamped `1.0..12.0`, default `8.0`), `_max_bulk_create() -> int` (clamped `1..25`, default `25`), `_max_settings_bytes() -> int` (default `16384`).
- `get_tools()` registers all 8 Sources tools (omitting `watchlists.sources.test` when `not self._allow_network_preview()`) and 3 Scraped Items tools.
- `validate_tool_arguments()` validates:
  - `sources.test`: rejects when `not self._allow_network_preview()` (`network_preview_disabled`), requires **exact XOR** of `url` vs `source_id`, clamps `limit` `1..max_preview_limit`.
  - `sources.create_bulk`: requires `1 <= len(sources) <= max_bulk_create`.
  - `items.get`: `max_content_chars` `256..16000` (default `4000`).
  - `items.update`: requires at least one of `reviewed`, `status`, `queued_for_briefing`; validates `status in {"ingested", "filtered", "ignored", "reviewed"}`.
- `execute_tool()` handlers:
  - `sources.create` / `sources.create_bulk` use `normalize_and_validate_source_url`, `validate_source_settings`, `create_or_attach_source_non_clobbering`, and best-effort `record_watchlist_source_created`.
  - `sources.update` pre-checks `db.get_source_by_url(new_url)` to raise `ValueError("source_url_already_exists")` on collision, attaches `watchlist_id` non-destructively, preserves ADR-116 clean resume in `db.update_source(...)`, and calls best-effort `record_watchlist_source_updated`.
  - `sources.delete` / `sources.restore` call `db.delete_source_reversible` / `db.restore_source` and best-effort companion hooks.
  - `sources.test` calls `build_source_preview(..., tenant_id=self._resolve_tenant_id(context), timeout_seconds=self._preview_timeout_seconds(), clamp_scrape_pages=True)` and shapes `{resolved_url, source_type, feed_title, discovered_feeds, items (plain-text sanitized <= 400 chars), diagnostics, content_trust: "untrusted_external"}`.
  - `items.list` omits `content`, sanitizes `summary` to <= 400 chars, includes `has_content: bool`, and sets `content_trust: "untrusted_external"`.
  - `items.get` truncates `content` to `max_content_chars` with `truncated: bool` and `content_trust: "untrusted_external"`.
  - `items.update` updates via `db.update_item_flags(...)` and calls best-effort `record_watchlist_item_updated`.

- [ ] **Step 4: Run tests to verify pass**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py -v`  
Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py \
        tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py
git commit -m "feat(mcp): add sources and scraped items tools to WatchlistsModule (TASK-16073)"
```

---

### Task 5: MCP Registration, Risk Tier, Rate-Limit Categories & Chat `ToolExecutor` Integration

**Files:**
- Modify: `tldw_Server_API/Config_Files/mcp_modules.yaml:249-260`
- Modify: `tldw_Server_API/app/core/MCP_unified/module_surface.py:20-37`
- Modify: `tldw_Server_API/Config_Files/mcp_tool_categories.yaml:13-23`
- Test: `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py`

**Interfaces:**
- Consumes: `WatchlistsModule`, `MODULE_RISK_TIERS`, `describe_module_surface`, `MCPServer`, `ToolExecutor`.
- Produces: Default-enabled `watchlists` module in `MCP_unified` discoverable and executable by both MCP clients and Chat `ToolExecutor`.

- [ ] **Step 1: Write failing registration & `ToolExecutor` integration tests**

Create `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py`:

```python
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tldw_Server_API.app.core.MCP_unified.module_surface import MODULE_RISK_TIERS, describe_module_surface


@pytest.mark.unit
def test_mcp_modules_yaml_declares_watchlists_after_slides() -> None:
    data = yaml.safe_load(Path("tldw_Server_API/Config_Files/mcp_modules.yaml").read_text(encoding="utf-8"))
    ids = [m["id"] for m in data["modules"]]
    modules = {m["id"]: m for m in data["modules"]}

    assert "watchlists" in modules
    assert ids.index("watchlists") > ids.index("slides")
    entry = modules["watchlists"]
    assert entry["enabled"] is True
    assert entry["class"] == "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module:WatchlistsModule"
    assert entry["settings"]["allow_network_preview"] is True
    assert entry["settings"]["max_preview_limit"] == 20
    assert entry["settings"]["preview_timeout_seconds"] == 8.0


@pytest.mark.unit
def test_module_surface_classifies_watchlists_as_write() -> None:
    assert MODULE_RISK_TIERS["watchlists"][0] == "write"
    surface = describe_module_surface({"watchlists": {"enabled": True, "status": "active"}})
    assert any(m["id"] == "watchlists" for m in surface["tiers"]["write"]["modules"])


@pytest.mark.unit
def test_mcp_tool_categories_maps_watchlists_read_and_ingestion() -> None:
    categories = yaml.safe_load(
        Path("tldw_Server_API/Config_Files/mcp_tool_categories.yaml").read_text(encoding="utf-8")
    )
    assert categories["watchlists.list"] == "read"
    assert categories["watchlists.sources.list"] == "read"
    assert categories["watchlists.sources.create"] == "ingestion"
    assert categories["watchlists.sources.test"] == "ingestion"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_tool_executor_discovers_and_executes_watchlists_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module import WatchlistsModule
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer
    from tldw_Server_API.app.core.Tools.tool_executor import ToolExecutor

    server = MCPServer()
    await server.module_registry.register_module("watchlists", WatchlistsModule, ModuleConfig(name="watchlists"))
    monkeypatch.setattr(
        server.protocol,
        "_resolve_user_db_paths",
        lambda user_id: {"media": str(tmp_path / f"u{user_id or '1'}_media.db")},
    )
    executor = ToolExecutor()
    executor.server = server

    listing = await executor.list_tools(user_id="1", client_id="chat_client")
    names = {t["name"] for t in listing.get("tools", [])}
    assert {"watchlists.list", "watchlists.sources.create", "watchlists.sources.test"}.issubset(names)

    created = await executor.execute(
        user_id="1",
        client_id="chat_client",
        tool_name="watchlists.create",
        arguments={"name": "Via ToolExecutor", "domain": "news"},
    )
    assert created is not None
```

- [ ] **Step 2: Run test to verify failure**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py -v`  
Expected: FAIL (`AssertionError: 'watchlists' not in modules`).

- [ ] **Step 3: Register `watchlists` in `mcp_modules.yaml`, `module_surface.py`, and `mcp_tool_categories.yaml`**

1. Append after `slides` in `tldw_Server_API/Config_Files/mcp_modules.yaml`:
   ```yaml
     - id: watchlists
       class: tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module:WatchlistsModule
       enabled: true
       name: Watchlists
       version: "1.0.0"
       department: monitoring
       max_concurrent: 10
       settings:
         allow_network_preview: true
         max_preview_limit: 20
         preview_timeout_seconds: 8.0
         max_bulk_create: 25
         max_settings_bytes: 16384
         default_restore_window_seconds: 604800
         default_source_undo_window_seconds: 86400
   ```
2. Add `"watchlists"` under `"write"` tier in `tldw_Server_API/app/core/MCP_unified/module_surface.py`.
3. Add `watchlists.*` tool categories (`read` for `list`/`get`, `ingestion` for `create`/`create_bulk`/`update`/`delete`/`restore`/`test`) in `tldw_Server_API/Config_Files/mcp_tool_categories.yaml`.

- [ ] **Step 4: Run registration + existing MCP catalog tests to verify pass**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py tldw_Server_API/app/core/MCP_unified/tests/test_dynamic_module_catalog.py tldw_Server_API/app/core/MCP_unified/tests/test_basic_functionality.py -q`  
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/Config_Files/mcp_modules.yaml \
        tldw_Server_API/app/core/MCP_unified/module_surface.py \
        tldw_Server_API/Config_Files/mcp_tool_categories.yaml \
        tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py
git commit -m "feat(mcp): register WatchlistsModule in MCP config, surface, and categories (TASK-16073)"
```

---

### Task 6: End-to-End Regression Verification, Bandit Gate & Backlog Task Update

**Files:**
- Modify: `backlog/tasks/task-16073 - Add-Watchlists-MCP-tool-calling-module.md` (via `backlog-py`)

**Interfaces:**
- Consumes: All modules and tests created/modified in Tasks 1–5.
- Produces: Verified passing test suite, clean Bandit report, and updated `TASK-16073` record.

- [ ] **Step 1: Run Watchlists REST regression + MCP module test suites**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/ tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py -q`  
Expected: All tests PASS with zero regressions.

- [ ] **Step 2: Run Bandit security gate on all touched Python files (ADR-006)**

Run: `source .venv/bin/activate && bandit -ll tldw_Server_API/app/core/Watchlists/source_validation.py tldw_Server_API/app/core/Watchlists/source_preview.py tldw_Server_API/app/core/Watchlists/fetchers.py tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py tldw_Server_API/app/core/MCP_unified/module_surface.py`  
Expected: `No issues identified.`

- [ ] **Step 3: Mark `TASK-16073` Done via `backlog-py` and commit**

```bash
source .venv/bin/activate && PYTHONPATH=tools/backlog-py/src python -m backlog_py --cwd . task edit TASK-16073 -s "Done" --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5 --final-summary "Implemented WatchlistsModule (22 tools) in MCP_unified with shared source_validation and source_preview helpers, feed_title extraction, fetch_site_top_links tenant egress enforcement, and full unit/registration/regression tests."
git add "backlog/tasks/task-16073 - Add-Watchlists-MCP-tool-calling-module.md"
git commit -m "chore(backlog): mark TASK-16073 done"
```
