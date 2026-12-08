# Design Spec: Watchlists MCP Tool-Calling Module

**Date:** 2026-12-07  
**Status:** Implemented  
**Backlog Task:** `TASK-16128` (renumbered from `TASK-16073`)  
**Series:** Part 1 of 3 linked Watchlists specs:
1. **Watchlists MCP Tool Calling** (this spec — foundation for LLM/agent access)
2. **In-Page Watchlists Discovery Chat** (upcoming — uses these tools + web search to find and add feeds)
3. **Curated Starter News / RSS Lists** (upcoming — one-click starter packs for new users)

---

## 1. Summary & Goals

Expose Watchlists management through `MCP_unified` via a new `WatchlistsModule` so that **both** external MCP clients (stdio/HTTP/WS) and internal server-side Chat tool execution (`ToolExecutor` -> `MCP_unified`) can view, create, edit, soft-delete/restore, organize, and test Watchlists resources for an authenticated user.

### In Scope (v1)
- **Watchlists (containers):** list, get, create, update, reversible soft-delete, restore.
- **Sources / Feeds:** list, get, create, bulk create, update, reversible soft-delete, restore, and bounded egress-guarded feed test/preview with RSS/Atom autodiscovery.
- **Groups & Tags:** list, create, update, delete (groups); list (tags).
- **Scraped Items (captured updates/articles):** list, get (bounded content), update triage flags (`reviewed`, `status`, `queued_for_briefing`).
- **Shared Core Extraction:** Extract reusable non-HTTP source validation and preview helpers from `endpoints/watchlists.py` into `app/core/Watchlists/` so REST and MCP share one source of truth.

### Out of Scope (v1)
- Monitor jobs/schedules CRUD, job filter rules, triggering live monitor runs, run logs/streams, output/briefing generation, templates, and content alert rules (can be added in a follow-up increment).
- Hard deletion of watchlists or sources.
- In-page Watchlists chat UI and curated starter feed catalogs (covered in linked specs #2 and #3).

---

## 2. Architecture & Module Boundaries

### 2.1 Shared Watchlists Core Helpers (`tldw_Server_API/app/core/Watchlists/`)

Extract two HTTP-free modules from `tldw_Server_API/app/api/v1/endpoints/watchlists.py` so `MCP_unified` never imports FastAPI router code (preserving standalone stdio MCP operation) and REST/MCP behavior never drifts:

1. **`source_validation.py`**
   - Defines domain exceptions `SourceValidationError(ValueError)` and `ForumSourcesDisabledError(SourceValidationError)`.
   - `validate_http_url(url: str, *, field_name: str = "url") -> str`: requires `http://` or `https://` scheme with a non-empty host; rejects `file://`, `javascript:`, `ftp:`, etc.
   - `normalize_and_validate_source_url(url: str, source_type: str) -> tuple[str, bool]`: enforces `validate_http_url`, checks forum feature flag when `source_type == "forum"`, and applies existing YouTube-as-RSS canonicalization/validation (`is_youtube_url`, `normalize_youtube_feed_url`, `validate_youtube_feed_or_raise`). Returns `(canonical_url, was_youtube_normalized)`.
   - `validate_source_settings(settings: dict[str, Any] | None, *, max_bytes: int = 16384) -> dict[str, Any]`:
     - Ensures `settings` is a JSON-serializable object whose UTF-8 JSON size is `<= max_bytes`.
     - If `settings["scrape_rules"]` is present, validates `scrape_rules` is a dict, runs `validate_selector_rules(scrape_rules)`, rejects fatal selector errors, and validates `scrape_rules.get("list_url")` via `validate_http_url` when set.
   - `validate_group_parent(db: WatchlistsDatabase, *, group_id: int | None, parent_group_id: int | None) -> int | None`:
     - Verifies `parent_group_id` exists and belongs to `db.user_id`.
     - Rejects self-parenting (`group_id == parent_group_id`) and walks ancestor chain to reject cycles.
   - `create_or_attach_source_non_clobbering(db: WatchlistsDatabase, *, name: str, url: str, source_type: str, active: bool, settings_json: str | None, tags: list[str] | None, group_ids: list[int] | None, watchlist_id: int | None) -> tuple[SourceRow, bool]`:
     - Shared idempotent create/attach helper (reused by both MCP `sources.create`/`create_bulk` and spec #1's `POST /starter-lists/{pack_id}/apply`). When `row.was_created` is `False`, merges newly supplied `tags` and `group_ids` with existing ones and attaches `watchlist_id` without overwriting existing metadata.

2. **`source_preview.py`**
   - Defines domain exception `SourcePreviewError(RuntimeError)`.
   - Moves `_build_source_preview_response` + selector/fetch diagnostic builders out of `endpoints/watchlists.py` as `build_source_preview(...)`.
   - Enforces ADR-026 tenant egress across **all** preview paths:
     - `rss`: calls `fetch_rss_feed(..., tenant_id=tenant_id)` (updated to parse and return RSS `<channel>/<title>` or Atom `<feed>/<title>` as `feed_title: str | None`) and surfaces `res.get("feed_links")` (from `discover_feed_links()` when given an HTML webpage) in both `diagnostics.suggested_feed_urls` and top-level `discovered_feeds`. Also adds optional `feed_title: str | None = None` to REST `PreviewResponse` in `watchlists_schemas.py` so both REST `/sources/test` and MCP `watchlists.sources.test` expose feed titles identically.
     - `site` / `forum` with `scrape_rules`: calls `fetch_site_items_with_rules(..., tenant_id=tenant_id)` with `max_pages=1` in preview mode so paginated scrapes cannot stall a tool call.
     - `site` / `forum` without `scrape_rules`: calls `fetch_site_top_links(..., tenant_id=tenant_id)`.
   - **Required hardening in `fetchers.py`:** Add `tenant_id: str = "default"` to `fetch_site_top_links()` and validate `base_url`, `/robots.txt`, and any discovered `Sitemap:` URL with `is_url_allowed_for_tenant(..., tenant_id)` before fetching.
   - Supports an optional `timeout_seconds: float | None` parameter (used by MCP to enforce `preview_timeout_seconds` cleanly inside `asyncio.wait_for`).
   - `endpoints/watchlists.py` delegates `/sources/test` and `/sources/{source_id}/test` to `build_source_preview(...)` and maps `SourceValidationError` / `SourcePreviewError` to existing HTTP responses with zero behavior regression.

### 2.2 `WatchlistsModule(BaseModule)` (`tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py`)

Follows the sibling module architecture (`FlashcardsModule`, `KanbanModule`, `QuizzesModule`):
- Implements `on_initialize()`, `on_shutdown()`, `check_health()`, `get_tools()`, `validate_tool_arguments()`, and `execute_tool()`.
- Runs synchronous `WatchlistsDatabase` operations via `asyncio.to_thread(...)`; runs async `build_source_preview(...)` directly on the event loop.

#### User Isolation, Tenant Scoping & DB Lifecycle
- **User identity:** Every tool requires an authenticated numeric `context.user_id`. Missing or non-numeric `user_id` raises `ValueError("Authenticated numeric user_id is required for Watchlists access")`. Tool arguments never accept `user_id` or DB path keys (also enforced by MCP's forbidden-argument filter in `tool_execution/security.py`).
- **Tenant identity:** `_resolve_tenant_id(context)` extracts `tenant_id` (or fallback `org_id`) strictly from trusted `context.metadata`, normalizing to a non-empty string or `"default"`. Never read from tool arguments.
- **Database opening & cleanup (`_open_db(context)`):**
  - Checks whether shared PostgreSQL content backend mode is active (matching `WatchlistsDatabase._resolve_backend` rules: `TLDW_CONTENT_DB_BACKEND` or `content_settings.backend_type == BackendType.POSTGRESQL`).
  - **PostgreSQL content backend mode:** Opens `WatchlistsDatabase.for_user(user_id)` and calls `ensure_schema_once()`. Returns `(db, owns_backend=False)` so the shared pool is never closed on tool exit.
  - **SQLite mode:** Honors `context.db_paths.get("media")` when provided (enabling full MCP test isolation and custom `database_path_resolver` injection); otherwise falls back to `DatabasePaths.get_media_db_path(int(user_id))`. Constructs a per-call `SQLiteBackend` via `DatabaseBackendFactory.create_backend(...)`, passes it into `WatchlistsDatabase(user_id=user_id, backend=backend)`, and closes the backend's connection pool in a `finally:` block (`owns_backend=True`) so tool calls never leak SQLite handles.

### 2.3 Registration & Configuration

1. **`tldw_Server_API/Config_Files/mcp_modules.yaml`** — append **at the end** (after `slides`, preserving existing `notes -> prompts -> skills` ordering assertions in `test_dynamic_module_catalog.py`):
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
   - `preview_timeout_seconds` is hard-clamped to `<= 12.0` so network previews always complete inside Chat's default 15 s `chat_tool_timeout_ms`.
   - `max_preview_limit` is hard-clamped to `1..20`.
2. **`tldw_Server_API/app/core/MCP_unified/module_surface.py`** — add to `MODULE_RISK_TIERS`:
   ```python
   "watchlists": (
       "write",
       "Manage watchlists, RSS/site sources, groups, scraped item triage flags, and optional egress-guarded feed previews.",
   ),
   ```
3. **`tldw_Server_API/Config_Files/mcp_tool_categories.yaml`** — classify `watchlists.*` tools under `read` (list/get) and `ingestion` (create/create_bulk/update/delete/restore/test) for MCP per-tool rate limits.

---

## 3. Tool Catalog & Contracts (22 Tools)

All list tools return `{items, total, has_more, next_offset}` using typed integer IDs and bounded pagination (ADR-033). All tools declare `auth_required: True` in `metadata`.

### 3.1 Watchlists (6 Tools)

| Tool | Metadata | Arguments | Returns / Semantics |
|---|---|---|---|
| `watchlists.list` | `category: retrieval`, `readOnlyHint: True` | `status` (`active\|paused\|archived`), `include_deleted` (`false`), `include_summary` (`true`), `limit` (`1..100`, default `50`), `offset` (`>= 0`) | List of watchlists with optional `summary` (`unread`, `feeds`, `feed_problems`, `monitors`, `failing_monitors`, `next_run_at`). |
| `watchlists.get` | `category: retrieval`, `readOnlyHint: True` | `watchlist_id` (req, int >= 1), `include_summary` (`true`), `include_deleted` (`false`) | Single watchlist record + optional `summary`. |
| `watchlists.create` | `category: management` | `name` (req, 1..200 chars), `description`, `objective`, `domain` (`general\|news\|cti_osint\|sports\|culture\|creator`, default `general`), `status` (default `active`), `priority` (`low\|medium\|high\|critical`, default `medium`), `tags` (`list[str]`) | Created watchlist record. |
| `watchlists.update` | `category: management` | `watchlist_id` (req) + any subset of `name`, `description`, `objective`, `domain`, `status`, `priority`, `tags` | Updated watchlist record (requires at least one mutable field). |
| `watchlists.delete` | `category: management` | `watchlist_id` (req), `restore_window_seconds` (optional int `60..2592000`, default from config) | **Reversible soft-delete only.** Returns `{deleted: bool, watchlist_id, restore_expires_at}`. |
| `watchlists.restore` | `category: management` | `watchlist_id` (req) | Restored watchlist record; fails cleanly with `watchlist_restore_expired` or `watchlist_not_found`. |

### 3.2 Sources / Feeds (8 Tools)

| Tool | Metadata | Arguments | Returns / Semantics |
|---|---|---|---|
| `watchlists.sources.list` | `category: retrieval`, `readOnlyHint: True` | `watchlist_id`, `q`, `tags` (AND semantics), `group_ids` (OR semantics), `limit` (`1..100`, default `50`), `offset` | Sources with health/status fields (`active`, `status`, `consec_errors`, `defer_until`, `last_scraped_at`, `last_success_at`), `tags`, `group_ids`, and `watchlist_ids`. |
| `watchlists.sources.get` | `category: retrieval`, `readOnlyHint: True` | `source_id` (req) | Single source record with health fields, parsed `settings`, `tags`, `group_ids`, and `watchlist_ids`. |
| `watchlists.sources.create` | `category: management` | `name` (req, 1..200 chars), `url` (req, `http/https`), `source_type` (`rss\|site\|forum`, default `rss`), `watchlist_id` (optional; defaults to default watchlist), `active` (`true`), `tags`, `group_ids`, `settings` (<= 16 KiB) | Returns `{source, created: bool, youtube_normalized: bool}`. **Non-clobbering duplicate semantics:** if `(user_id, url)` already exists (`created: false`), merges any newly supplied `tags`/`group_ids` and attaches `watchlist_id` instead of overwriting existing metadata. |
| `watchlists.sources.create_bulk` | `category: management` | `sources` (req, list of `1..25` source objects using same fields as `create`), optional shared defaults `watchlist_id`, `tags`, `group_ids`, `source_type`, `active` (per-item `watchlist_id`/`source_type`/`active` override defaults; per-item `tags`/`group_ids` union with defaults) | Efficient batch feed creation in a single tool call (also works under lowered `CHAT_MAX_TOOL_CALLS` caps; default bumped to 250 in `TASK-16074`). Processes each entry independently and returns `{created_count, existing_count, failed_count, results: [{index, url, source_id, created, error}]}`. |
| `watchlists.sources.update` | `category: management` | `source_id` (req) + any subset of `name`, `url`, `source_type`, `active`, `tags`, `group_ids`, `settings`, `watchlist_id` (non-destructive attach to watchlist) | Pre-checks duplicate URL collisions (`source_url_already_exists`), validates URL/settings/group IDs/watchlist ID. Re-enabling an auto-paused source resets `consec_errors`, `defer_until`, and `status` per ADR-116. |
| `watchlists.sources.delete` | `category: management` | `source_id` (req), `undo_window_seconds` (optional int `60..2592000`, default from config) | **Reversible soft-delete only** (`delete_source_reversible`). Returns `{deleted: bool, source_id, restore_expires_at}`. |
| `watchlists.sources.restore` | `category: management` | `source_id` (req) | Restores deleted source within its undo window. |
| `watchlists.sources.test` | `category: retrieval`, `readOnlyHint: True`, `openWorldHint: True` | **Omitted from `get_tools()` and blocked at runtime when `allow_network_preview: false`.** Accepts **exactly one** of `url` (+ optional `source_type` default `rss`, `settings`) **or** `source_id` (rejects if both or neither are given), plus `limit` (clamped `1..max_preview_limit`, default `10`) | Side-effect-free bounded preview with ADR-026 tenant egress enforcement and `preview_timeout_seconds`. Returns `{resolved_url, source_type, feed_title, discovered_feeds, items, diagnostics, content_trust: "untrusted_external"}` (`feed_title` is the optional RSS/Atom channel `<title>` when present). Each item contains plain-text sanitized `title`, `url`, `published`, and `summary` (capped at 400 chars). |

### 3.3 Groups & Tags (5 Tools)

| Tool | Metadata | Arguments | Returns / Semantics |
|---|---|---|---|
| `watchlists.groups.list` | `category: retrieval`, `readOnlyHint: True` | `q`, `limit` (`1..100`, default `50`), `offset` | User's source groups (`id`, `name`, `description`, `parent_group_id`). |
| `watchlists.groups.create` | `category: management` | `name` (req, 1..200 chars), `description`, `parent_group_id` | Validates `parent_group_id` belongs to user; idempotent by `(user_id, name)`. |
| `watchlists.groups.update` | `category: management` | `group_id` (req), optional `name`, `description`, `parent_group_id` (explicit `null` clears parent to root; omitted key leaves unchanged via key-presence check in `WatchlistsDatabase.update_group`) | Validates `parent_group_id` ownership and rejects self-parenting or ancestor cycles. |
| `watchlists.groups.delete` | `category: management`, `destructiveHint: True` | `group_id` (req) | Hard-deletes the group record only (unlinks sources without deleting sources). Returns `{deleted: bool, group_id}`. |
| `watchlists.tags.list` | `category: retrieval`, `readOnlyHint: True` | `q`, `limit` (`1..100`, default `50`), `offset` | User's watchlist/source tags. |

### 3.4 Scraped Items (3 Tools)

| Tool | Metadata | Arguments | Returns / Semantics |
|---|---|---|---|
| `watchlists.items.list` | `category: retrieval`, `readOnlyHint: True` | `watchlist_id`, `source_id`, `job_id`, `run_id`, `status`, `reviewed`, `queued_for_briefing`, `search`, `since`, `until`, `sort`, `limit` (`1..50`, default `20`), `offset` | Returns `{items, total, has_more, next_offset, content_trust: "untrusted_external"}`. **Omits `content`**; returns plain-text sanitized `summary` (capped at 400 chars) + `has_content: bool`. |
| `watchlists.items.get` | `category: retrieval`, `readOnlyHint: True` | `item_id` (req), `max_content_chars` (`256..16000`, default `4000`) | Returns item metadata, plain-text sanitized `summary`, bounded `content` (truncated to `max_content_chars`), `truncated: bool`, and `content_trust: "untrusted_external"`. |
| `watchlists.items.update` | `category: management` | `item_id` (req) + at least one of `reviewed: bool`, `status` (`ingested\|filtered\|ignored\|reviewed`), `queued_for_briefing: bool` | Enforces exact `ScrapedItemMutableStatus` enum before calling `db.update_item_flags(...)`. |

---

## 4. Security, Prompt-Injection Hygiene & Error Handling

### 4.1 Security Controls
- **No cross-user access:** All queries scope strictly to `context.user_id`. Foreign IDs (`watchlist_id`, `source_id`, `group_ids`, `parent_group_id`, `item_id`) are verified against `self.user_id` and return `*_not_found` rather than leaking existence.
- **Egress / SSRF enforcement (ADR-026):** `sources.test` routes every outbound fetch (`fetch_rss_feed`, `fetch_site_items_with_rules`, `fetch_site_top_links`, including `robots.txt` and discovered `Sitemap:` links) through tenant-scoped egress policy using `tenant_id` from trusted `context.metadata`.
- **Network kill-switch:** Setting `allow_network_preview: false` removes `watchlists.sources.test` from `get_tools()` and refuses execution if invoked directly.
- **Bounded work & timeouts:** `sources.test` enforces `preview_timeout_seconds` (default `8.0`, cap `12.0`), `max_preview_limit` (cap `20`), and `max_pages=1` for `scrape_rules`. `sources.create_bulk` is capped at 25 items.

### 4.2 Untrusted Content Hygiene
- External feed/article text returned by `watchlists.sources.test`, `watchlists.items.list`, and `watchlists.items.get` is stripped of raw HTML tags into bounded plain text and tagged with `"content_trust": "untrusted_external"`.
- `watchlists.sources.test` carries `"openWorldHint": True` in MCP tool metadata.

### 4.3 Error Handling & Companion Telemetry
- Domain errors (`SourceValidationError`, `ForumSourcesDisabledError`, `SourcePreviewError`, `KeyError`, `ValueError`) are converted to concise, sanitized error strings (ADR-033)—never exposing SQL statements, stack traces, file paths, or credentials.
- Mutations invoke companion activity hooks (`record_watchlist_source_created/updated/deleted/restored`, `record_watchlist_item_updated`) best-effort, catching and debug-logging non-critical telemetry errors so writes never fail due to telemetry.

---

## 5. ADR Assessment

- **ADR required:** `no`
- **Governing ADRs:**
  - `Docs/ADR/020-db-management-per-user-paths-and-content-backend.md` (per-user DB paths & SQLite/PostgreSQL content backend)
  - `Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md` (outbound egress & SSRF policy)
  - `Docs/ADR/033-mcp-unified-stdio-contract-hardening.md` (MCP typed IDs, bounded results, safe errors)
  - `Docs/ADR/116-watchlists-feed-auto-pause.md` (feed auto-pause & clean resume)
- **Reason:** Adds a standard domain module to `MCP_unified` following established module/config patterns (`flashcards`, `kanban`, `docs`) while adopting existing DB, egress, and contract ADRs without changing durable architecture rules.

---

## 6. Verification & Testing Plan

1. **Core validation & preview unit tests** (`tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py`):
   - `http`/`https` enforcement (rejecting `file://`, `javascript:`, `ftp:`), YouTube-as-RSS canonicalization, forum flag gating.
   - `settings` 16 KiB limit, `scrape_rules.list_url` validation, selector validation.
   - `fetch_site_top_links` tenant egress enforcement on `base_url`, `robots.txt`, and `Sitemap:` URLs.
   - Preview timeout handling, `max_pages=1` clamp, HTML-to-plain-text snippet sanitization, and `discovered_feeds` extraction.
2. **MCP module unit & isolation tests** (`tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`):
   - Full CRUD + soft-delete/restore lifecycle for watchlists, sources, groups, tags, and scraped items.
   - Duplicate source URL returns `created: false` and merges tags/groups without clobbering; `sources.update` rejects duplicate URLs cleanly; re-activating paused source clears `consec_errors` and `defer_until` (ADR-116).
   - `sources.create_bulk` handles mixed valid/invalid URLs with per-entry results and enforces the 25-item cap.
   - `groups.create`/`groups.update` reject cross-user `parent_group_id`, self-parenting, and ancestor cycles; un-nesting via `parent_group_id: null` works cleanly.
   - `items.list` omits `content` and caps `summary`; `items.get` truncates `content` and sets `truncated: true`; `items.update` rejects invalid `status` values.
   - Cross-user isolation (User A cannot read or mutate User B's records); missing/non-numeric `user_id` rejected; SQLite pool closed after call; `context.db_paths["media"]` honored.
   - `allow_network_preview: false` omits `watchlists.sources.test` from `get_tools()` and blocks direct execution; `allow_network_preview: true` passes `tenant_id` from `context.metadata`.
3. **Registration, catalog & Chat integration tests:**
   - Verify `mcp_modules.yaml` loads `WatchlistsModule` without breaking `test_dynamic_module_catalog.py` or `test_basic_functionality.py`.
   - Verify `module_surface.py` classifies `watchlists` under `"write"` tier and `mcp_tool_categories.yaml` maps read vs ingestion tools.
   - Verify `ToolExecutor.list_tools()` / `execute()` discovers and runs `watchlists.*` tools end-to-end.
4. **REST regression suite:**
   - Run existing `tldw_Server_API/tests/Watchlists/` tests to confirm zero regressions after extracting `source_validation.py` and `source_preview.py`.
