# Design Spec: Curated Watchlists Starter News & RSS Lists

**Date:** 2026-12-07  
**Status:** Implemented  
**Backlog Task:** `TASK-16131` (renumbered from `TASK-16076`)  
**Series:** Part 3 of 3 linked Watchlists specs:
1. **Watchlists MCP Tool Calling** (`Docs/superpowers/specs/2026-12-07-watchlists-mcp-tool-calling-design.md`, `TASK-16128` — Done)
2. **In-Page Watchlists Discovery Chat** (`Docs/superpowers/specs/2026-12-07-watchlists-discovery-chat-design.md`, `TASK-16130` — Done)
3. **Curated Starter News / RSS Lists** (this spec)

---

## 1. Summary & Goals

Provide new (and returning) Watchlists users with curated, ready-to-subscribe starter packs of reliable public news and research RSS feeds—shipped as an offline-safe YAML catalog in `tldw_Server_API/Config_Files/`, customizable by self-hosted operators, served and applied through dedicated Watchlists REST endpoints, and surfaced directly inside `WatchlistSetupWizard`, the Feeds empty state, the Feeds tab toolbar, and the Command Palette.

### Goals
- Zero-friction first-run onboarding: pick a pack, toggle individual feeds, and either **Create a new Watchlist** (with optional daily monitor) or **Add to current Watchlist** in one atomic backend call.
- Self-hoster extensibility: override or extend the shipped YAML via `WATCHLISTS_STARTER_LISTS_FILE` without rebuilding the frontend.
- Offline & egress safety: `GET /starter-lists` performs zero DNS/HTTP I/O; feeds still pass standard ADR-026 egress policy at test/run time.

---

## 2. Catalog Schema, Curated Packs & Backend Loader

### 2.1 Catalog File & Loader (`tldw_Server_API/app/core/Watchlists/starter_lists.py`)
- **Default path:** `tldw_Server_API/Config_Files/watchlist_starter_lists.yaml` (resolved dynamically per load via `get_project_root()`, never frozen at import time so runtime/test overrides work cleanly).
- **Operator override env var:** `WATCHLISTS_STARTER_LISTS_FILE` (documented in `Docs/Operations/Env_Vars.md` to satisfy `test_env_vars_docs_ratchet.py`).
  - Supports top-level `extends_default: bool = False`:
    - When `false` (default), the override file replaces the shipped catalog.
    - When `true`, custom packs merge onto the shipped catalog (replacing matching `pack.id`s and appending new ones).
- **Validation, bounds & caching:**
  - Enforces file size `<= 1 MiB`, `<= 50` packs, and `<= 100` feeds per pack.
  - Parses with `yaml.safe_load` into strict Pydantic v2 models (`StarterListsCatalog`, `StarterListPack`, `StarterListFeed`), reusing `validate_http_url` from `app/core/Watchlists/source_validation.py`.
  - Rejects duplicate `pack.id`, non-`http`/`https` URLs, or duplicate normalized URLs within a pack.
  - Cached by `(resolved_path, file_mtime_ns)` (plus default path mtime when `extends_default: true`) so edits reload without restarting the server.
  - Never blocks server startup if an operator supplies malformed override YAML; logs a sanitized error and raises `StarterListsUnavailableError` (mapped to `503 starter_lists_unavailable`).

### 2.2 YAML Schema (`schema_version: 1`)
```yaml
schema_version: 1
extends_default: false
packs:
  - id: world-news
    name: World & General News
    description: Major international public news wires and broadcasters.
    domain: news               # Validated WatchlistDomain
    default_objective: Track major world news developments across regions.
    tags: ["news", "world"]
    recommended_schedule: daily  # daily | weekdays | hourly | none
    icon: globe                  # Allowlisted Lucide icon key
    feeds:
      - name: BBC World News
        url: https://feeds.bbci.co.uk/news/world/rss.xml
        source_type: rss         # rss | site
        description: International breaking news and analysis from BBC News.
        region: Global
        language: en
        tags: ["world", "uk"]
        paywall_free: true
        content_mode: summary    # full | summary
        last_verified_at: "2026-12-07"
```

### 2.3 Shipped Default Packs (7 Core News & Research Packs, ~6–8 Feeds Each)
1. **`world-news`** (*World & General News*, `domain: news`) — Broad international free public RSS outlets (BBC World, NPR, The Guardian World, Deutsche Welle, France 24, Al Jazeera, CBC World).
2. **`tech-ai`** (*Tech & AI*, `domain: news`) — Ars Technica, Hacker News, The Verge, Simon Willison's Weblog, Hugging Face Blog, arXiv `cs.AI`, MIT Technology Review (or equivalent verified public feed).
3. **`science-research`** (*Science & Research*, `domain: general`) — Nature News, Quanta Magazine, ScienceDaily, NASA Breaking News, Phys.org, arXiv highlights.
4. **`cybersecurity-osint`** (*Cybersecurity & CTI / OSINT*, `domain: cti_osint`) — CISA Advisories, Krebs on Security, BleepingComputer, Schneier on Security, SANS ISC Diary, Bellingcat.
5. **`business-economics`** (*Business & Economics*, `domain: news`) — BBC Business, NPR Economy, IMF Blog, Federal Reserve Press Releases, Marketplace, Calculated Risk.
6. **`policy-geopolitics`** (*Policy & Geopolitics*, `domain: news`) — UN News, Brookings, Council on Foreign Relations, Lawfare, Chatham House, European Parliament News.
7. **`open-source-engineering`** (*Open Source & Engineering*, `domain: general`) — LWN.net, Lobste.rs, GitHub Blog, Cloudflare Blog, InfoQ, Python/Rust official blogs.

**Shipping quality gate:** Every shipped URL is verified during implementation using Watchlists' actual `fetch_rss_feed()` parser and User-Agent; any feed returning non-200 or 0 parseable items is replaced before committing the YAML.

### 2.4 URL Normalization for Subscription Matching
- `normalize_starter_url(url: str) -> str` strips whitespace, lowercases scheme and host, removes default ports (`:80`/`:443`), and strips trailing slashes from non-root paths so `already_subscribed` and `already_in_watchlist` match reliably against user feeds.

---

## 3. REST Endpoints & MCP/Discovery Synergy

Both routes are registered in [endpoints/watchlists.py](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/tldw_Server_API/app/api/v1/endpoints/watchlists.py) **above** `/{watchlist_id}` to prevent path collisions, guarded by `get_request_user`, `get_watchlists_db_for_user`, `rbac_rate_limit("watchlists.read" | "watchlists.create")`, and existing `watchlists.default` policy in `resource_governor_policies.yaml` (ADR-018).

### 3.1 `GET /api/v1/watchlists/starter-lists` (`watchlists.read`)
- **Query params:**
  - `domain: WatchlistDomain | None` — filter packs by domain.
  - `q: str | None` — case-insensitive substring match against pack name/description/tags and feed name/description/region/tags.
  - `watchlist_id: int | None` — optional watchlist scope for `already_in_watchlist` (`404 watchlist_not_found` if supplied and not owned by user).
- **Behavior:** Zero DNS/HTTP I/O. Uses lightweight `db.list_source_urls(watchlist_id=...)` on `WatchlistsDatabase` (untruncated, avoiding `settings_json`/tag overhead) to annotate each feed with:
  - `already_subscribed: bool` (user tracks normalized URL in *any* watchlist)
  - `already_in_watchlist: bool` (user tracks normalized URL in the requested `watchlist_id`; `false` when `watchlist_id` is omitted)
  - And each pack with `subscribed_count` and `in_watchlist_count`.

### 3.2 `POST /api/v1/watchlists/starter-lists/{pack_id}/apply` (`watchlists.create`)
- **Request (`StarterListApplyRequest`):**
  - `selected_urls: list[str] | None = None` — `None` selects all feeds in `pack_id`; explicit list must be non-empty (`400 no_feeds_selected`) and every normalized URL must exist in `pack_id` (`400 starter_feed_not_in_pack`).
  - `target_watchlist_id: int | None = None` — attach to an existing user-owned watchlist.
  - `watchlist_name: str | None = None` — used when `target_watchlist_id` is omitted (defaults to `pack.name`). Reject if both `target_watchlist_id` and `watchlist_name` are supplied simultaneously (`400 ambiguous_target_watchlist`).
  - `objective: str | None = None`, `priority: WatchlistPriority | None = None` — optional overrides when creating a new watchlist.
  - `reuse_existing_watchlist_by_name: bool = False` — optional idempotency flag when `target_watchlist_id` is omitted: if an active non-deleted watchlist with the exact trimmed name already exists for this user, reuse it instead of creating a duplicate.
  - `create_monitor: bool = False`
  - `schedule_preset: Literal["none", "hourly", "daily", "weekdays"] | None = None` (defaults to `pack.recommended_schedule` when `create_monitor: true`)
  - `timezone: str = "UTC"` — validated via `ZoneInfo(timezone)` when `create_monitor: true` (`400 invalid_timezone`).
- **Pre-mutation validation:** All validations (`pack_id`, `selected_urls`, `target_watchlist_id`, `timezone`, target exclusivity) run **before** any DB mutation so rejected calls leave zero partial rows.
- **Execution semantics:**
  1. Resolve or create the target watchlist (`domain=pack.domain`, `tags=pack.tags`, `objective=objective or pack.default_objective`; when `reuse_existing_watchlist_by_name: true`, look up via `db.find_active_watchlist_by_name(name)`).
  2. Create or attach each selected feed via the shared `create_or_attach_source_non_clobbering(...)` helper in `app/core/Watchlists/source_validation.py` (introduced in `TASK-16073`, merging newly supplied tags and attaching to target watchlist without overwriting existing tags/groups; recording `created: false` for pre-existing sources).
  3. If `create_monitor: true`, create a starter monitor matching [watchlist-setup-model.ts](file:///Users/macbook-dev/Documents/GitHub/tldw_server2/apps/packages/ui/src/components/Option/Watchlists/SetupWizard/watchlist-setup-model.ts#L200-L220) (`name="{watchlist.name} monitor"`, `scope={"sources": applied_source_ids}`, `active=True`, cron mapping: `daily -> "0 8 * * *"`, `weekdays -> "0 8 * * MON-FRI"`, `hourly -> "0 * * * *"`, `none -> None`) and register its `WorkflowSchedule` via an extracted `_register_watchlist_job_schedule(db, row, current_user)` helper shared with `POST /jobs`.
  4. Emit companion activity hooks (`record_watchlist_source_created`) best-effort for newly created sources.
- **Response (`StarterListApplyResponse`):**
  `{watchlist, created_watchlist, sources_created, sources_existing, sources, monitor_job?}`.

### 3.3 Synergy with #3 (MCP) & #2 (Discovery Chat)
- Owned by `TASK-16076` (not `TASK-16073`): expose one read-only MCP tool `watchlists.starter_lists.list` (`readOnlyHint: True`, accepting optional `domain`, `q`, `watchlist_id`) in `WatchlistsModule` backed by `starter_lists.py` and `db.list_source_urls(...)`, classify `watchlists.starter_lists.list: read` in `mcp_tool_categories.yaml`, and update `test_watchlists_module.py` tool-count expectations (`23`/`22`) so external MCP clients and #2's Discovery Chat can recommend starter packs directly in conversation.

---

## 4. Frontend Onboarding UX & Maintenance

### 4.1 Components (`apps/packages/ui/src/components/Option/Watchlists/StarterLists/`)
- **`StarterListsBrowser.tsx`** (reusable core UI — zero nested modals):
  - Domain filter pills + search input (`GET /api/v1/watchlists/starter-lists?watchlist_id=...`).
  - Pack grid displaying icon, name, description, feed count, tags, and *"N already added"* badge.
  - Pack detail & apply view:
    - Per-feed checkboxes: feeds with `already_in_watchlist: true` default unchecked and badged *"In this watchlist"*; feeds with `already_subscribed: true` (in another watchlist) show *"In another watchlist"* and remain selectable to attach.
    - Target mode toggle: **"Create new Watchlist"** (editable name pre-filled from `pack.name`, plus *"Schedule starter monitor"* toggle defaulting to browser timezone `Intl.DateTimeFormat().resolvedOptions().timeZone` and `pack.recommended_schedule`) vs **"Add to current Watchlist"** (available when a watchlist is active).
    - When target mode is **"Add to current Watchlist"** and all feeds are already in this watchlist (`selectedCount === 0`), disable the Apply button with *"All feeds in this pack are already in this watchlist"*. Switching target mode to **"Create new Watchlist"** automatically selects all feeds for the new watchlist.
    - Guard submit with `useAssertCurrentWatchlistsAccount()` (preventing stale updates after account switch) and disable button while pending.
    - On success: call `useInvalidateWatchlists()`, record onboarding telemetry via `trackWatchlistsOnboardingTelemetry({ type: "starter_pack_applied", ... })` (extending `WatchlistsOnboardingTelemetryEvent` cleanly), switch to the newly created watchlist when created, and show a success notification (with an optional **"Discover more with AI"** shortcut wired to `openDiscoveryChat` when `onOpenDiscoveryChat?: () => void` is provided).
- **`StarterListsModal.tsx`** (lazy-loaded thin AntD `Modal` wrapper around `StarterListsBrowser`, restoring focus via `restoreFocusToElement` on close; opened via `starterListsOpen` / `openStarterLists` / `closeStarterLists` in `store/watchlists.tsx` so `WatchlistsPlaygroundPage.tsx` edits stay minimal at ~15 lines of lazy trigger + mount wiring).

### 4.2 Entry Points (Canonical Watchlists Terminology & 18 Locales)
All added `watchlists:starterLists.*`, `watchlists:setupWizard.*`, and `watchlists:commandPalette.commands.browseStarterLists` keys are synchronized across **all 18** `apps/packages/ui/src/assets/locale/*/watchlists.json` files and must satisfy `watchlists-terminology-contract.test.ts`, `watchlists-vocabulary-contract.test.ts`, and `watchlists-translations-contract.test.ts`.

- **`WatchlistSetupWizard.tsx`:** Add a 2-tab switcher at the top of Step 1 (**"Custom Watchlist"** vs **"Start from a Starter Pack"**) rendering `StarterListsBrowser` inline inside the wizard (no nested modals, keeping all existing custom-wizard tests green).
- **Feeds empty state (`SourcesTab.tsx` initial empty state + `WatchlistsEmptyState.tsx`):** Wire **"Browse starter lists"** into `SourcesTab.tsx`'s `unifiedEmptyState` action row alongside *"Add Feed"*, *"Import OPML"*, and *"Discover with AI"*.
- **Feeds tab toolbar (`SourcesTab.tsx`):** **"Starter Lists"** button.
- **Command Palette (`WatchlistsCommandPalette.tsx`):** *"Browse starter feed lists"* action (`openStarterLists`).

### 4.3 Link-Rot Maintenance CLI
- `Helper_Scripts/verify_watchlist_starter_lists.py`: opt-in maintainer CLI that loads `watchlist_starter_lists.yaml`, runs Watchlists' actual `fetch_rss_feed()` across all feeds with bounded concurrency, and outputs status, parsed item count, and redirects. Excluded from offline unit CI; runnable before releases or on a scheduled maintenance check.

---

## 5. ADR Assessment

- **ADR required:** `no`
- **Governing ADRs:**
  - `Docs/ADR/018-resource-governance-endpoint-policy-and-route-map.md` (RBAC + `watchlists.default` route policy)
  - `Docs/ADR/020-db-management-per-user-paths-and-content-backend.md` (per-user Watchlists DB backend)
  - `Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md` (egress enforcement at fetch/run time; zero DNS/HTTP on catalog read)
- **Reason:** Follows the existing YAML catalog pattern (`user_profile_catalog.yaml`), existing Watchlists REST/DB contracts, and existing WebUI onboarding patterns without altering durable architecture rules.

---

## 6. Verification & Testing Plan

1. **Backend catalog tests** (`tldw_Server_API/tests/Watchlists/test_starter_lists_catalog.py`):
   - Validates the shipped `tldw_Server_API/Config_Files/watchlist_starter_lists.yaml` (schema version, unique pack IDs, unique normalized feed URLs per pack, valid `WatchlistDomain`/icon/schedule values, `http/https` URLs, size & count caps).
   - Dynamic `WATCHLISTS_STARTER_LISTS_FILE` override, `extends_default: true` merge/override, mtime cache invalidation, and `StarterListsUnavailableError` (`503`) on malformed YAML.
2. **Backend endpoint tests** (`tldw_Server_API/tests/Watchlists/test_starter_lists_api.py`):
   - `GET /starter-lists`: domain & `q` filtering, `already_subscribed` vs `already_in_watchlist` normalization (case/port/trailing-slash), zero outbound network/DNS calls, and cross-user isolation.
   - `POST /starter-lists/{pack_id}/apply`: create-new vs attach-existing, partial `selected_urls`, non-clobbering duplicate merge, `create_monitor: true` + `WorkflowSchedule` registration, `reuse_existing_watchlist_by_name`, and all 400/404 validation rejections (`starter_pack_not_found`, `no_feeds_selected`, `starter_feed_not_in_pack`, `ambiguous_target_watchlist`, `watchlist_not_found`, `invalid_timezone`) with zero partial DB mutations.
3. **Env-vars ratchet lint:** Document `WATCHLISTS_STARTER_LISTS_FILE` in `Docs/Operations/Env_Vars.md` and run `tldw_Server_API/tests/lint/test_env_vars_docs_ratchet.py`.
4. **Frontend Vitest tests** (`StarterListsBrowser.test.tsx`, `StarterListsModal.test.tsx`, `WatchlistSetupWizard.starter-lists.test.tsx`):
   - Filtering, checkbox defaults (`already_in_watchlist` unchecked), all-already-added disabled state + re-check on switch to Create New, monitor schedule toggle, `useAssertCurrentWatchlistsAccount` guard, query invalidation, onboarding telemetry call, focus restoration, and `watchlists-terminology-contract.test.ts`.
