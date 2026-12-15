# Curated Watchlists Starter News & RSS Lists Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a curated, offline-safe YAML catalog of 7 reliable public news & research RSS starter packs with operator override support (`WATCHLISTS_STARTER_LISTS_FILE`), REST list/apply endpoints (`GET /api/v1/watchlists/starter-lists`, `POST /api/v1/watchlists/starter-lists/{pack_id}/apply`), a read-only MCP tool (`watchlists.starter_lists.list`), a live link-rot maintenance CLI, and polished onboarding UI (`StarterListsBrowser`, `StarterListsModal`, `WatchlistSetupWizard` inline tab, `SourcesTab`, Command Palette, and 18-locale sync).

**Architecture:** Load and validate `tldw_Server_API/Config_Files/watchlist_starter_lists.yaml` via a Pydantic v2, mtime-cached loader (`app/core/Watchlists/starter_lists.py`) reusing `validate_http_url` from `source_validation.py`. Expose untruncated URL matching (`WatchlistsDatabase.list_source_urls`) and atomic non-clobbering apply (`create_or_attach_source_non_clobbering` + shared `_register_watchlist_job_schedule`) via `endpoints/watchlists.py` and `WatchlistsModule`. Surface the catalog in WebUI via a reusable `StarterListsBrowser` component mounted inline in `WatchlistSetupWizard` and inside a lazy-loaded `StarterListsModal` triggered from `useWatchlistsStore`.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic v2, PyYAML, SQLite/PostgreSQL (`WatchlistsDatabase`), `MCP_unified`, `pytest`, `bandit`; TypeScript, React 18, Ant Design, Zustand, React Query, `i18next` (18 locales), `vitest`, `@testing-library/react`.

**Spec:** `Docs/superpowers/specs/2026-12-07-watchlists-starter-lists-design.md` (`TASK-16076`)

## Global Constraints

- **Offline & egress safety (ADR-026):** `GET /api/v1/watchlists/starter-lists` and `watchlists.starter_lists.list` perform **zero** DNS/HTTP I/O. Only `http://` and `https://` URLs are allowed in the catalog (validated via `validate_http_url`).
- **Bounds & operator resilience:** Catalog file size `<= 1 MiB`, `<= 50` packs, `<= 100` feeds per pack; `yaml.safe_load` only; malformed override YAML never crashes server startup and raises `StarterListsUnavailableError` -> HTTP `503 starter_lists_unavailable`.
- **Route ordering & pre-mutation validation:** Register `/starter-lists` and `/starter-lists/{pack_id}/apply` **above** `/{watchlist_id}` in `endpoints/watchlists.py`. Validate `pack_id`, `selected_urls`, `target_watchlist_id`, `watchlist_name` exclusivity, and `ZoneInfo(timezone)` **before** any DB write so rejected calls leave zero partial rows.
- **Env-vars ratchet (`test_env_vars_docs_ratchet.py`):** Document `WATCHLISTS_STARTER_LISTS_FILE` in `Docs/Operations/Env_Vars.md`.
- **MCP consistency (`TASK-16073`):** Register `watchlists.starter_lists.list: read` in `mcp_tool_categories.yaml` and update `test_watchlists_module.py` exact tool count assertions (`23`/`22`).
- **Watchlists locale & terminology contracts:** Every added `watchlists:*` key must exist in **all 18** `apps/packages/ui/src/assets/locale/*/watchlists.json` files with identical `{{placeholders}}`, use canonical Watchlists nouns (**Feeds**, **Monitors**, **Updates**, **Reports**), never contain `reviewed`/`unreviewed` or `ingest*`, and include `_one` plural siblings for plain count strings.
- **Live RSS verification gate:** Verify every shipped feed URL in `watchlist_starter_lists.yaml` using `Helper_Scripts/verify_watchlist_starter_lists.py` (which uses Watchlists' real `fetch_rss_feed()` parser and User-Agent) and replace any feed returning non-200 or 0 items before finalizing.

---

## File Structure Map

- **Create (Backend Catalog & Verifier):**
  - `tldw_Server_API/Config_Files/watchlist_starter_lists.yaml` — 7 curated public news & research RSS packs (~6–8 verified feeds each).
  - `tldw_Server_API/app/core/Watchlists/starter_lists.py` — Pydantic v2 models, `normalize_starter_url`, mtime-cached loader with `WATCHLISTS_STARTER_LISTS_FILE` + `extends_default: true`, filtering, and user-subscription annotation.
  - `Helper_Scripts/verify_watchlist_starter_lists.py` — opt-in maintainer CLI checking all shipped URLs via `fetch_rss_feed()`.
- **Modify (Backend DB, Schemas, Endpoints, MCP & Docs):**
  - `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py` — add `list_source_urls(watchlist_id=None)` and `find_active_watchlist_by_name(name)`.
  - `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py` — add Starter Lists request/response schemas.
  - `tldw_Server_API/app/api/v1/endpoints/watchlists.py` — extract `_register_watchlist_job_schedule`, add `GET /starter-lists` and `POST /starter-lists/{pack_id}/apply` above `/{watchlist_id}`.
  - `tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py` — add read-only `watchlists.starter_lists.list` (23rd tool).
  - `tldw_Server_API/Config_Files/mcp_tool_categories.yaml` — add `watchlists.starter_lists.list: read`.
  - `Docs/Operations/Env_Vars.md` — document `WATCHLISTS_STARTER_LISTS_FILE`.
- **Modify (Frontend Foundations & Entry Points):**
  - `apps/packages/ui/src/types/watchlists.ts` — add Starter Lists TypeScript interfaces.
  - `apps/packages/ui/src/services/watchlists.ts` — add `fetchWatchlistStarterLists` & `applyWatchlistStarterList`.
  - `apps/packages/ui/src/store/watchlists.tsx` — add `starterListsOpen`, `openStarterLists`, `closeStarterLists`.
  - `apps/packages/ui/src/utils/watchlists-onboarding-telemetry.ts` — add `starter_pack_applied` event to `WatchlistsOnboardingTelemetryEvent`.
  - `apps/packages/ui/src/components/Option/Watchlists/SetupWizard/WatchlistSetupWizard.tsx` — add Step 1 **"Custom Watchlist"** vs **"Start from a Starter Pack"** inline switcher.
  - `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx` — add **"Starter Lists"** toolbar button & **"Browse starter lists"** empty-state button.
  - `apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsCommandPalette.tsx` — add optional `openStarterLists` command (*"Browse starter feed lists"*).
  - `apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx` — wire `openStarterLists` into command palette and lazy-mount `StarterListsModal` with `onOpenDiscoveryChat={openDiscoveryChat}`.
  - `apps/packages/ui/src/assets/locale/*/watchlists.json` (all 18 locales) — add Starter Lists copy keys.
- **Create (Frontend StarterLists UI):**
  - `apps/packages/ui/src/components/Option/Watchlists/StarterLists/StarterListsBrowser.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/StarterLists/StarterListsModal.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/StarterLists/index.ts`
- **Create / Update Tests:**
  - `tldw_Server_API/tests/Watchlists/test_starter_lists_catalog.py`
  - `tldw_Server_API/tests/Watchlists/test_starter_lists_api.py`
  - `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py` (update tool counts + test `watchlists.starter_lists.list`)
  - `apps/packages/ui/src/utils/__tests__/watchlists-onboarding-telemetry.test.ts`
  - `apps/packages/ui/src/components/Option/Watchlists/StarterLists/__tests__/StarterListsBrowser.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/StarterLists/__tests__/StarterListsModal.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/SetupWizard/__tests__/WatchlistSetupWizard.starter-lists.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx`

---

### Task 1: Curated YAML Catalog, Backend Loader (`starter_lists.py`), Env Var Docs & Link-Rot Verifier CLI

**Files:**
- Create: `tldw_Server_API/Config_Files/watchlist_starter_lists.yaml`
- Create: `tldw_Server_API/app/core/Watchlists/starter_lists.py`
- Create: `Helper_Scripts/verify_watchlist_starter_lists.py`
- Modify: `Docs/Operations/Env_Vars.md`
- Create: `tldw_Server_API/tests/Watchlists/test_starter_lists_catalog.py`

**Interfaces:**
- Consumes: `get_project_root` from `tldw_Server_API.app.core.Utils.Utils` (or existing project-root helper), `validate_http_url` from `tldw_Server_API.app.core.Watchlists.source_validation`, `fetch_rss_feed` from `tldw_Server_API.app.core.Watchlists.fetchers` (in CLI only).
- Produces (from `tldw_Server_API.app.core.Watchlists.starter_lists`):
  - `StarterListsUnavailableError(RuntimeError)`
  - `ALLOWED_STARTER_ICONS`, `ALLOWED_STARTER_DOMAINS`, `ALLOWED_STARTER_SCHEDULES`
  - `StarterListFeed`, `StarterListPack`, `StarterListsCatalog` (Pydantic v2 strict models)
  - `normalize_starter_url(url: str) -> str` (strips whitespace, lowercases scheme+host, removes default `:80`/`:443`, strips trailing slash on non-root paths, preserves query params)
  - `load_starter_lists_catalog(*, force_reload: bool = False) -> StarterListsCatalog` (dynamic path resolution via `WATCHLISTS_STARTER_LISTS_FILE` or default `Config_Files/watchlist_starter_lists.yaml`, `<= 1 MiB`, `<= 50` packs, `<= 100` feeds/pack, `extends_default: true` merge/override, mtime cache)
  - `filter_and_annotate_starter_packs(catalog, *, domain=None, q=None, all_user_urls=(), watchlist_urls=()) -> list[dict[str, Any]]`
  - `get_starter_pack_by_id(catalog, pack_id: str) -> StarterListPack | None`

- [ ] **Step 1: Write failing catalog loader & shipped YAML tests (`test_starter_lists_catalog.py`)**
  - Test shipped `watchlist_starter_lists.yaml` loads cleanly (`schema_version == 1`, 7 packs covering `world-news`, `tech-ai`, `science-research`, `cybersecurity-osint`, `business-economics`, `policy-geopolitics`, `open-source-engineering`, `>= 5` feeds each, unique pack IDs, unique normalized feed URLs per pack, valid domains/icons/schedules, `http`/`https` URLs only).
  - Test `normalize_starter_url` (uppercase scheme/host, `:80`/`:443` stripping, non-root trailing slash stripping, query parameter preservation).
  - Test `WATCHLISTS_STARTER_LISTS_FILE` replace mode (`extends_default: false`), merge/override mode (`extends_default: true`), mtime cache reload on edit, `> 1 MiB` / `> 50` packs / `> 100` feeds / duplicate pack ID / duplicate feed URL / non-http scheme rejection -> `StarterListsUnavailableError`.
  - Run pytest and confirm RED.

- [ ] **Step 2: Implement `starter_lists.py`, `watchlist_starter_lists.yaml`, `verify_watchlist_starter_lists.py`, and document `WATCHLISTS_STARTER_LISTS_FILE` in `Docs/Operations/Env_Vars.md`**
  - Verify live feeds via `Helper_Scripts/verify_watchlist_starter_lists.py` (replacing any URL that returns non-200 or 0 items) and stamp `last_verified_at: "2026-12-07"`.

- [ ] **Step 3: Run catalog tests + env-vars ratchet lint + Bandit `-ll`**
  - Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_starter_lists_catalog.py -v`
  - Run: `source .venv/bin/activate && bandit -ll tldw_Server_API/app/core/Watchlists/starter_lists.py Helper_Scripts/verify_watchlist_starter_lists.py`
  - Verify `WATCHLISTS_STARTER_LISTS_FILE` is clean against `tldw_Server_API/tests/lint/test_env_vars_docs_ratchet.py`.

- [ ] **Step 4: Commit**
  - Commit strictly Task 1 files with `feat(watchlists): add curated starter lists YAML catalog, loader, and verifier CLI (TASK-16076)`.

---

### Task 2: DB Helpers, REST Endpoints (`/starter-lists`, `/starter-lists/{pack_id}/apply`), & MCP `watchlists.starter_lists.list` Tool

**Files:**
- Modify: `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py`
- Modify: `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py`
- Modify: `tldw_Server_API/app/api/v1/endpoints/watchlists.py`
- Modify: `tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py`
- Modify: `tldw_Server_API/Config_Files/mcp_tool_categories.yaml`
- Create: `tldw_Server_API/tests/Watchlists/test_starter_lists_api.py`
- Modify: `tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py`

**Interfaces:**
- Consumes: `starter_lists.py`, `create_or_attach_source_non_clobbering` (`source_validation.py`), `record_watchlist_source_created` (`companion_activity.py`).
- Produces:
  - `WatchlistsDatabase.list_source_urls(watchlist_id: int | None = None) -> list[str]` & `find_active_watchlist_by_name(name: str) -> WatchlistRow | None`.
  - `_register_watchlist_job_schedule(db, row, current_user) -> JobRow` extracted in `endpoints/watchlists.py` and shared by `POST /jobs` and `POST /starter-lists/{pack_id}/apply`.
  - `GET /api/v1/watchlists/starter-lists` (`watchlists.read`, placed above `/{watchlist_id}`) and `POST /api/v1/watchlists/starter-lists/{pack_id}/apply` (`watchlists.create`, placed above `/{watchlist_id}`).
  - Read-only MCP tool `watchlists.starter_lists.list` (`readOnlyHint: True`, `auth_required: True`, optional `domain`, `q`, `watchlist_id`) + `mcp_tool_categories.yaml` (`read`).

- [ ] **Step 1: Write failing API & MCP tests (`test_starter_lists_api.py` + `test_watchlists_module.py` update)**
  - `test_starter_lists_api.py`:
    - `GET /starter-lists`: domain & `q` filtering, `already_subscribed` vs `already_in_watchlist` normalization (case/port/trailing-slash), `404 watchlist_not_found` for foreign/missing `watchlist_id`, `503 starter_lists_unavailable` on broken override YAML, zero outbound HTTP/DNS calls, cross-user isolation.
    - `POST /starter-lists/{pack_id}/apply`: create-new vs attach-existing, partial `selected_urls`, non-clobbering duplicate merge, `create_monitor: true` + `WorkflowSchedule` registration + `schedule_preset` cron mapping (`daily`/`weekdays`/`hourly`/`none`), `reuse_existing_watchlist_by_name: true`, and all 400/404 validation errors (`starter_pack_not_found`, `no_feeds_selected`, `starter_feed_not_in_pack`, `ambiguous_target_watchlist`, `watchlist_not_found`, `invalid_timezone`) verified to leave **zero** partial DB rows.
  - `test_watchlists_module.py`: update tool counts (`23`/`22`) and add unit test exercising `watchlists.starter_lists.list` (domain/q/watchlist_id filtering + `already_subscribed`/`already_in_watchlist` + cross-user isolation).
  - Run pytest and confirm RED.

- [ ] **Step 2: Implement DB helpers, schemas, REST endpoints, and MCP tool**
  - Ensure `POST /starter-lists/{pack_id}/apply` runs all pre-mutation validations before creating any watchlist, source, or job.

- [ ] **Step 3: Run API, MCP, and Watchlists regression tests + Bandit `-ll`**
  - Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_starter_lists_catalog.py tldw_Server_API/tests/Watchlists/test_starter_lists_api.py tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py tldw_Server_API/tests/Watchlists/test_watchlists_api.py -v`
  - Run: `source .venv/bin/activate && bandit -ll tldw_Server_API/app/core/Watchlists/starter_lists.py tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py`

- [ ] **Step 4: Commit**
  - Commit strictly Task 2 files with `feat(watchlists): add starter lists REST endpoints, DB helpers, and MCP tool (TASK-16076)`.

---

### Task 3: Frontend Types, API Client, Store & Onboarding Telemetry Foundations

**Files:**
- Modify: `apps/packages/ui/src/types/watchlists.ts`
- Modify: `apps/packages/ui/src/services/watchlists.ts`
- Modify: `apps/packages/ui/src/store/watchlists.tsx`
- Modify: `apps/packages/ui/src/utils/watchlists-onboarding-telemetry.ts`
- Modify: `apps/packages/ui/src/utils/__tests__/watchlists-onboarding-telemetry.test.ts`

**Interfaces:**
- Produces:
  - `StarterListSchedulePreset`, `StarterListFeed`, `StarterListPack`, `StarterListsResponse`, `StarterListApplyRequest`, `StarterListApplyResponse` in `@/types/watchlists`.
  - `fetchWatchlistStarterLists(params?, signal?)` and `applyWatchlistStarterList(packId, payload)` in `@/services/watchlists`.
  - `starterListsOpen: boolean`, `openStarterLists: () => void`, `closeStarterLists: () => void` in `useWatchlistsStore` (reset in `resetStore()`).
  - `{ type: "starter_pack_applied"; packId: string; createdWatchlist: boolean; sourcesCreated: number; createMonitor: boolean }` in `WatchlistsOnboardingTelemetryEvent`.

- [ ] **Step 1: Add failing onboarding telemetry unit test in `watchlists-onboarding-telemetry.test.ts`**
  - Assert `trackWatchlistsOnboardingTelemetry({ type: "starter_pack_applied", packId: "world-news", createdWatchlist: true, sourcesCreated: 7, createMonitor: true })` records the event cleanly without errors.
  - Run vitest and confirm RED.

- [ ] **Step 2: Implement Types, API service methods, store state, and telemetry union variant**

- [ ] **Step 3: Run telemetry tests & static type guard**
  - Run: `cd apps/packages/ui && npx vitest run src/utils/__tests__/watchlists-onboarding-telemetry.test.ts && npm run test:watchlists:typecheck`

- [ ] **Step 4: Commit**
  - Commit strictly Task 3 files with `feat(watchlists-ui): add Starter Lists client types, API methods, store state, and telemetry event (TASK-16076)`.

---

### Task 4: `StarterListsBrowser` & `StarterListsModal` UI Components

**Files:**
- Create: `apps/packages/ui/src/components/Option/Watchlists/StarterLists/StarterListsBrowser.tsx`
- Create: `apps/packages/ui/src/components/Option/Watchlists/StarterLists/StarterListsModal.tsx`
- Create: `apps/packages/ui/src/components/Option/Watchlists/StarterLists/index.ts`
- Create: `apps/packages/ui/src/components/Option/Watchlists/StarterLists/__tests__/StarterListsBrowser.test.tsx`
- Create: `apps/packages/ui/src/components/Option/Watchlists/StarterLists/__tests__/StarterListsModal.test.tsx`

**Interfaces:**
- Consumes: `fetchWatchlistStarterLists`, `applyWatchlistStarterList`, `useWatchlistsQuery`, `useInvalidateWatchlists`, `useAssertCurrentWatchlistsAccount`, `trackWatchlistsOnboardingTelemetry`, `restoreFocusToElement`, `getFocusableActiveElement`, `safeExternalUrl`.
- Produces:
  - `StarterListsBrowser({ activeWatchlist, defaultTargetMode?, onApplied?, onOpenDiscoveryChat? })`: domain filter pills + search input; pack grid with allowlisted Lucide icon, description, feed count, tags, *"N already added"* badge; pack detail & apply view with per-feed checkboxes (`already_in_watchlist` unchecked by default + *"In this watchlist"* badge; `already_subscribed` badged *"In another watchlist"*), **"Create new Watchlist"** (editable name + schedule monitor toggle defaulting to browser timezone & `pack.recommended_schedule`) vs **"Add to current Watchlist"** toggle, all-already-added disabled button + auto-select-all on switch to Create New, `useAssertCurrentWatchlistsAccount()` guard, `useInvalidateWatchlists()`, `trackWatchlistsOnboardingTelemetry({ type: "starter_pack_applied", ... })`, and success notification with optional **"Discover more with AI"** shortcut when `onOpenDiscoveryChat` is provided.
  - `StarterListsModal({ open, onClose, activeWatchlist, onApplied?, onOpenDiscoveryChat? })`: AntD `Modal` (`destroyOnHidden`) wrapping `StarterListsBrowser`, restoring focus via `restoreFocusToElement` on close.

- [ ] **Step 1: Write failing component tests (`StarterListsBrowser.test.tsx`, `StarterListsModal.test.tsx`)**
  - Cover domain/search filtering, pack detail checkbox defaults (`already_in_watchlist` unchecked vs `already_subscribed` selectable), all-already-added disabled CTA + re-select all on switch to "Create new Watchlist", monitor schedule toggle + browser timezone default, `useAssertCurrentWatchlistsAccount` abort guard, `useInvalidateWatchlists` + `trackWatchlistsOnboardingTelemetry` calls, optional **"Discover more with AI"** shortcut, and `StarterListsModal` focus restoration on close.
  - Run vitest and confirm RED.

- [ ] **Step 2: Implement `StarterListsBrowser.tsx`, `StarterListsModal.tsx`, and `index.ts`**
  - Obey all Watchlists terminology/vocabulary contracts (no `"Sources"`, `reviewed`/`unreviewed`, `ingest*`; include `_one`/`_other` plural keys for plain counts) and record the complete `watchlists:starterLists.*` i18n key inventory in the task report.

- [ ] **Step 3: Run StarterLists tests & static guard**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/StarterLists/__tests__/ && npm run test:watchlists:typecheck`

- [ ] **Step 4: Commit**
  - Commit strictly Task 4 files with `feat(watchlists-ui): add StarterListsBrowser and StarterListsModal components (TASK-16076)`.

---

### Task 5: Entry Points (`WatchlistSetupWizard`, `SourcesTab`, `WatchlistsCommandPalette`, `WatchlistsPlaygroundPage`) & All-18-Locale Sync

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SetupWizard/WatchlistSetupWizard.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/shared/WatchlistsCommandPalette.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/WatchlistsPlaygroundPage.tsx`
- Modify: all 18 `apps/packages/ui/src/assets/locale/*/watchlists.json` files
- Create: `apps/packages/ui/src/components/Option/Watchlists/SetupWizard/__tests__/WatchlistSetupWizard.starter-lists.test.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx`

**Interfaces:**
- Consumes: `useWatchlistsStore` (`starterListsOpen`, `openStarterLists`, `closeStarterLists`, `openDiscoveryChat`), lazy `StarterListsModal`, inline `StarterListsBrowser`.
- Produces:
  - `WatchlistSetupWizard.tsx`: Step 1 2-tab switcher (**"Custom Watchlist"** vs **"Start from a Starter Pack"**) rendering `StarterListsBrowser` inline (`defaultTargetMode="create"`), hiding the custom-watchlist footer when in starter-pack mode, and calling `onComplete({ destination: response.monitor_job ? "jobs" : "sources", watchlist: response.watchlist, sourceIds: response.sources.map(s => s.id), job: response.monitor_job ?? undefined })` on apply.
  - `SourcesTab.tsx`: **"Starter Lists"** button in toolbar and **"Browse starter lists"** button in `unifiedEmptyState` action row (calling `openStarterLists()`).
  - `WatchlistsCommandPalette.tsx`: optional `openStarterLists?: () => void` command (`action-browse-starter-lists`, *"Browse starter feed lists"*).
  - `WatchlistsPlaygroundPage.tsx`: wire `openStarterLists` into `commandPaletteActions` and lazy-mount `<StarterListsModal>` gated by `hasOpenedStarterLists || starterListsOpen` with `onOpenDiscoveryChat={openDiscoveryChat}` and `onApplied` switching to newly created watchlists.
  - All 18 locale `watchlists.json` files synchronized with every new `watchlists:starterLists.*`, `watchlists:setupWizard.*`, and `watchlists:commandPalette.commands.browseStarterLists` key.

- [ ] **Step 1: Write failing tests (`WatchlistSetupWizard.starter-lists.test.tsx` + `WatchlistsCommandPalette.commands.test.tsx` extension)**
  - Run vitest and confirm RED.

- [ ] **Step 2: Wire all 4 entry points and synchronize all 18 locale files**

- [ ] **Step 3: Run entry-point, wizard, StarterLists, and all 3 locale/terminology/vocabulary contract tests**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/StarterLists/__tests__/ src/components/Option/Watchlists/SetupWizard/__tests__/ src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx src/components/Option/Watchlists/__tests__/watchlists-terminology-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-vocabulary-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts && npm run test:watchlists:typecheck`

- [ ] **Step 4: Commit**
  - Commit strictly Task 5 files with `feat(watchlists-ui): wire Starter Lists entry points and synchronize 18 locales (TASK-16076)`.

---

### Task 6: Full Cross-Stack Verification, Security/Contract Gates & Backlog Closeout

**Files:**
- Modify: `backlog/tasks/task-16076 - Add-curated-Watchlists-starter-news-and-RSS-feed-lists.md` (via `backlog-py`)

- [ ] **Step 1: Run backend tests, Bandit `-ll`, and env-vars docs ratchet check**
  - Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_starter_lists_catalog.py tldw_Server_API/tests/Watchlists/test_starter_lists_api.py tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module.py tldw_Server_API/app/core/MCP_unified/tests/test_watchlists_module_registration.py tldw_Server_API/tests/Watchlists/test_watchlists_api.py -q`
  - Run: `source .venv/bin/activate && bandit -ll tldw_Server_API/app/core/Watchlists/starter_lists.py tldw_Server_API/app/core/MCP_unified/modules/implementations/watchlists_module.py Helper_Scripts/verify_watchlist_starter_lists.py`

- [ ] **Step 2: Run full frontend Starter Lists + Watchlists + contract test suite**
  - Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/StarterLists/ src/components/Option/Watchlists/SetupWizard/ src/components/Option/Watchlists/DiscoveryChat/ src/utils/__tests__/watchlists-onboarding-telemetry.test.ts src/components/Option/Watchlists/__tests__/watchlists-terminology-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-vocabulary-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-translations-contract.test.ts src/components/Option/Watchlists/__tests__/watchlists-static-guard.typecheck.test.ts src/components/Option/Watchlists/shared/__tests__/WatchlistsCommandPalette.commands.test.tsx src/components/Option/Watchlists/__tests__/WatchlistsPlaygroundPage.health.test.tsx src/components/Option/Watchlists/__tests__/WatchlistsPlaygroundPage.first-class.test.tsx`

- [ ] **Step 3: Mark `TASK-16076` `Done` via `backlog-py` and commit**
  - Run `backlog-py task edit TASK-16076 -s "Done" --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 --check-ac 5 --final-summary "..."` and commit strictly the backlog task file.
