# `/watchlists` UX Remediation: Feed Item Deletion, Manual Checks, Briefing Updates & Auto-Scheduled Feeds

- **Date:** 2026-12-28
- **Backlog Task:** `TASK-18573`
- **Status:** Design Spec (awaiting user review)
- **ADR Check:** `ADR required: no` — reuses the existing `watchlists` `deleted_at`/`restore_expires_at` reversible-delete lifecycle pattern, extends `JobScope` and `SourcesCheckNowRequest` additively, and preserves governing boundaries in `ADR-141` (5-tab cadence IA), `ADR-116` (feed auto-pause), `ADR-322` (schedule-generation fencing), and `ADR-069` (`@tldw/api-types` contract).

---

## 1. Problem Statement & Root Causes

Users on `/watchlists` reported confusion across four tightly connected workflows:

1. **Marking items read & deleting old feed items (`Updates` tab):**
   - No backend endpoint or UI control exists to delete or prune `scraped_items` (single, selected, or older than N days).
   - Terminology splits between **"Unread"** (counts, filters, keyboard shortcuts) and **"Mark as reviewed / unreviewed"** (primary buttons).
   - Bulk triage (`Mark page`, `Mark all filtered`) is hidden inside a collapsed `<details>` accordion (`Bulk actions`), and list rows have no inline quick actions.
2. **Updating feeds manually (`Updates`, `Feeds`, and `Briefing` tabs):**
   - The `Refresh` icon in `Updates` and `Feed tools → Refresh` in `Feeds` only re-fetch cached UI state — they do not call `POST /api/v1/watchlists/sources/check-now`.
   - `Check Now` is only available per-row or after checking boxes in `Feeds` (no top-level "Check feeds" / "Check all feeds" action).
3. **Updating briefings (`Briefing` tab):**
   - Generating a fresh briefing is labeled **"Run now"** / **"Run & deliver now"** instead of clearly stating it updates the briefing.
   - `LatestBriefing` has no **"Edit briefing"** action — only **"New briefing monitor"**, which leads users to accidentally spawn duplicate monitors instead of editing their existing schedule, feeds, or format.
4. **Newly added feeds not auto-updating on a schedule:**
   - Adding a feed (`POST /sources`, `/sources/bulk`, OPML import, Discovery Chat, or Starter Packs applied into an existing Watchlist) only writes `sources` + `watchlist_sources` rows and never warns that the feed is unmonitored.
   - `scrape_jobs.scope_json` has no dynamic "all feeds in this Watchlist" option (`sources_for_run` resolves only explicit `sources`, `groups`, or `tags`), and every wizard pins explicit `source_ids` at creation time — so feeds added later are silently skipped by existing monitors.
   - Backend `create_job`/`update_job`/`restore_job` persist `next_run_at` before calling `register_watchlist_schedule` and swallow registration errors; `_reconcile_schedules` only scans `workflow_schedules`, so any `scrape_jobs` row left with `wf_schedule_id IS NULL` shows `next_run_at` forever without firing.

---

## 2. Goals & Non-Goals

### Goals
- Add real, reversible soft-delete, batch/age cleanup (with dry-run preview and queued-item protection), and restore for `scraped_items`, while leaving `seen_items` dedupe history untouched so deleted items are never re-imported.
- Add dynamic `all_watchlist_sources` monitor scope (default in guided creation flows) plus self-healing startup/rescan reconciliation for orphaned `scrape_jobs` (`wf_schedule_id IS NULL`) under `ADR-322` fencing.
- Extend `POST /api/v1/watchlists/sources/check-now` to support Watchlist-wide checks (`all_watchlist_sources: true`) and report `ingested` count.
- Unify `Updates` terminology on **Read / Unread**, promote **Check feeds**, **Mark page read**, and **Clean up ▾** into an always-visible action bar, add inline row quick actions and reader Delete, auto-reveal the Selection Bar when items are checked, and provide stacked Undo notifications.
- Make `Briefing` actions unmistakable (**Update briefing now**, **Edit briefing**, **Check feeds only**) and surface **Check all feeds** + **Not scheduled** badges with one-click attach/schedule in `Feeds`.

### Non-Goals
- Automatic background item retention / auto-prune policy per Watchlist (YAGNI; users trigger cleanup explicitly).
- Changing `ADR-141`'s 5-tab cadence IA or adding global refresh buttons to `WatchlistsHeader`.
- Deleting linked `media_db` library records or rendered report `outputs` when a scraped item is deleted.

---

## 3. Section 1 — Backend: Feed Item Soft-Delete, Batch Cleanup & Restore

### 3.1 Persistence (`tldw_Server_API/app/core/DB_Management/Watchlists_DB.py`)
- Add two nullable columns to `scraped_items` in both PostgreSQL and SQLite schemas and in the idempotent startup `ALTER TABLE` migration block:
  - `deleted_at TEXT`
  - `restore_expires_at TEXT`
  - Index `idx_scraped_items_deleted ON scraped_items(deleted_at, restore_expires_at)`.
- **Dedupe & integrity invariants:**
  - `seen_items` is never deleted when `scraped_items` are deleted, preventing re-import on subsequent feed checks.
  - Because multiple runs may store repeated rows for the same `(source_id, url)` in a Watchlist (hidden by `_repeated_item_clause`), deleting an item also soft-deletes all live sibling rows matching `(source_id, url, COALESCE(watchlist_id, 0), user_id)` so older copies never resurface.
  - When `exclude_queued=True`, an item is protected (skipped) if *either* the row itself *or* any live sibling row for `(source_id, url, COALESCE(watchlist_id, 0), user_id)` has `queued_for_briefing = 1`.
  - **Every** active `scraped_items` read path adds `si.deleted_at IS NULL` (and `other.deleted_at IS NULL` inside `_repeated_item_clause`), specifically:
    - `list_items`
    - `get_item`
    - `get_items_by_ids`
    - `_get_watchlist_items_by_ids`
    - `get_item_smart_counts`
    - `_repeated_item_clause`
    - `_was_read`
    - `get_watchlists_summaries`
    - `get_overview_summary`
    - `report_exclusions`
    - `batch_update_items`
  - **SQLite variable limit safety:** All bulk ID lookups, soft-deletes, and restores bind ID arrays as JSON via `json_each(?)` (SQLite) / `jsonb_array_elements_text(CAST(? AS jsonb))` (PostgreSQL), matching `report_exclusions` and `sources_for_run`, avoiding `SQLITE_MAX_VARIABLE_NUMBER` (999) crashes up to `limit=5000`.
  - **Displayed-date age filter (`older_than_days`):** Add `older_than_days: int | None` support to `list_items`, `batch_update_items`, and `batch_delete_items`, reusing `Watchlists_DB.py`'s existing safe ISO-8601 fallback SQL expression (`CASE WHEN SUBSTR(si.published_at, 1, 1) BETWEEN '0' AND '9' THEN si.published_at ELSE si.created_at END <= cutoff_iso`), so even unparseable legacy `published_at` strings compare accurately against the UTC cutoff.
  - **`include_noise` parity:** Add `include_noise: bool | None = None` to `ScrapedItemBatchScope` (threaded into `list_items` in both `batch_update_items` and `batch_delete_items`), so cleanup `dry_run` counts and actual deletions match the exact visibility shown in `Updates` (rather than silently counting hidden `filtered`/`duplicate` rows when `Show hidden` is off).
  - **Lazy hard purge:** Extend `_purge_expired_deleted_records()` to execute:
    ```sql
    DELETE FROM scraped_items
    WHERE deleted_at IS NOT NULL
      AND restore_expires_at <= ?
      AND job_id IN (SELECT id FROM scrape_jobs WHERE user_id = ?)
    ```
    Historical `watchlist_content_alerts` retain their own `title`/`snippet`/`matched_text` snapshots and `collections_db` report evidence remains unaffected.

### 3.2 API Contracts (`watchlists.py` & `watchlists_schemas.py`)
All routes use `get_request_user` and `get_watchlists_db_for_user` and reuse `WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS`. (No new `Personalization/companion_activity` event types are needed; UI cache invalidation + 30s polling keep tabs synchronized.)

- **`ScrapedItemBatchScope`** (shared by `batch-update` and `batch-delete`):
  - Add optional `older_than_days: int | None = Field(default=None, ge=1, le=3650)` and `include_noise: bool | None = None`.
- **`DELETE /api/v1/watchlists/items/{item_id}`** (`ScrapedItemDeleteResponse`):
  - Soft-deletes the item and any live sibling repeats in the same Watchlist.
  - Returns `{ success: true, item_id, deleted_ids, deleted_count, restore_window_seconds, restore_expires_at }`.
  - Returns `404 item_not_found` if missing or already deleted.
- **`POST /api/v1/watchlists/items/batch-delete`** (`ScrapedItemBatchDeleteRequest` → `ScrapedItemBatchDeleteResponse`):
  - Request: `{ watchlist_id: int, item_ids?: list[int], scope?: ScrapedItemBatchScope, exclude_queued: bool = True, dry_run: bool = False, limit: int = 5000 }` (validator requires exactly one of `item_ids` or `scope`).
  - `exclude_queued` is always caller-controlled (default `True` for safety on `scope`-based cleanups; UI explicitly passes `exclude_queued: false` when deleting user-checked `item_ids` after noting if any checked item is queued).
  - `dry_run=True`: returns `{ dry_run: true, matched, deletable, deleted_count: 0, skipped_queued_count, deleted_ids: [], capped, limit, restore_window_seconds: null, restore_expires_at: null }` without mutating.
  - `dry_run=False`: soft-deletes all deletable targets (plus sibling repeats) in one transaction and returns `{ dry_run: false, matched, deletable, deleted_count, skipped_queued_count, deleted_ids, capped, limit, restore_window_seconds, restore_expires_at }`.
- **`POST /api/v1/watchlists/items/restore`** (`ScrapedItemRestoreRequest` → `ScrapedItemRestoreResponse`):
  - Request: `{ item_ids: list[int] }` (`min_length=1, max_length=5000`).
  - Clears `deleted_at = NULL, restore_expires_at = NULL` for caller-owned rows whose `restore_expires_at > now`.
  - If `restored_count == 0` and at least one ID was expired/missing, returns `410 Gone` (`detail="item_restore_expired"`) when expired (consistent with `restore_source`/`restore_job`) or `404` when unknown; otherwise `200 OK` with `{ restored_count, restored_ids, expired_ids }`.

---

## 4. Section 2 — Backend: Dynamic Watchlist Scope, Orphaned Schedule Reconciliation & Watchlist-Wide Check-Now

### 4.1 Dynamic `all_watchlist_sources` Scope
- Extend `JobScope` (backend `watchlists_schemas.py` and frontend `types/watchlists.ts`) with `all_watchlist_sources: bool = False`.
- `_scope_has_selection(scope)` returns `True` when `bool(scope.get("all_watchlist_sources"))` is true.
- In `create_job` / `update_job`, reject `all_watchlist_sources=True` with `422` when `watchlist_id is None`.
- Extend `WatchlistsDatabase.sources_for_run(..., watchlist_id: int | None = None)` with a priority-3 CTE branch:
  ```sql
  SELECT ws.source_id AS id, 3 AS priority
  FROM watchlist_sources ws
  JOIN watchlists w ON w.id = ws.watchlist_id
  WHERE w.user_id = ? AND w.deleted_at IS NULL AND ws.watchlist_id = ?
  ```
- Thread `watchlist_id=job.watchlist_id` into `_select_sources_for_scope` in both `pipeline.py` (actual runs) and `watchlists.py` (`preview_job`).
- If a Watchlist has 0 active feeds when a dynamic-scope monitor runs, `run_watchlist_job` completes cleanly without error (matching empty group/tag behavior).
- Guided monitor creation (`SetupWizard`, `PipelineWizard`, and `apply_starter_list` in `watchlists.py`) uses `{ "all_watchlist_sources": true }` whenever the user includes all feeds in the Watchlist (falling back to explicit `sources: [...]` only if specific feeds were deselected). Existing explicit-ID monitors are unchanged.

### 4.2 Orphaned Schedule Reconciliation (`tldw_Server_API/app/services/workflows_scheduler.py`)
- Add `_recover_orphaned_watchlist_schedules()` invoked in `_rescan_once()` right alongside `_recover_schedule_retirements()` — **outside** `_scan_lock` and gated by `await self._may_submit_cron()` (leader-only).
- Reuse `_recover_schedule_retirements`'s `still_leader()` worker loop and `WatchlistsDatabase` discovery across both per-user SQLite `watchlists.db` files and shared PostgreSQL, ensuring users without an existing `workflows_scheduler.db` are still reconciled.
- Query `WatchlistsDatabase.list_orphaned_scheduled_jobs()` for `active = 1 AND schedule_expr IS NOT NULL AND TRIM(schedule_expr) <> '' AND (wf_schedule_id IS NULL OR TRIM(wf_schedule_id) = '')`.
- For each orphaned job (while `still_leader()`), call `register_watchlist_schedule(db, job, timezone=..., tenant_id="default", force=True)`. Atomic CAS via `db.set_job_schedule_id(..., expected_job=job)` preserves `ADR-322` fencing against concurrent edits or pauses. `_reconcile_schedules` immediately registers the newly attached schedules on the same rescan tick.
- Fix `tenant_id` normalization in `watchlists.py` (`str(getattr(current_user, "tenant_id", None) or "default")`) so `None` is not persisted as `"None"`.

### 4.3 Watchlist-Wide `POST /api/v1/watchlists/sources/check-now`
- Extend `SourcesCheckNowRequest`:
  - `source_ids: list[int] | None = Field(default=None, min_length=1, max_length=200)`
  - `watchlist_id: int | None = Field(default=None, ge=1)`
  - `all_watchlist_sources: bool = False`
  - Validator requires either non-empty `source_ids` OR (`all_watchlist_sources=True` and `watchlist_id is not None`).
- When `all_watchlist_sources=True`, resolve active sources for `watchlist_id` server-side (up to 200; set `truncated=True` if more exist).
- Add optional backward-compatible fields to `SourcesCheckNowResponse`:
  - `ingested: int = 0` (from `run_result.get("items_ingested")` / `items_found`)
  - `truncated: bool = False`
- **Exclude `[System] Manual Source Refresh` from user monitor counts:** `check_sources_now` lazily creates an inactive internal job named `[System] Manual Source Refresh (Watchlist #N)`. Exclude `name LIKE '[System] Manual Source Refresh%'` from `jobs_total` in `get_overview_summary` and `monitors` in `get_watchlists_summaries` so clicking **Check feeds** in a Watchlist with 0 user monitors never hides the *"create a monitor"* banner or shows *"0 of 1 active"*.
- Regenerate `@tldw/api-types` contract artifacts (`ADR-069`) for all new/updated endpoints.

---

## 5. Section 3 — Frontend: `Updates` Tab (`ItemsTab`) UX

### 5.1 Unified Read / Unread Terminology
- Standardize user-facing copy in `ItemsTab`, `ItemsBulkBar`, `ItemsListRow`, `ItemsReaderPane`, and `watchlists.json` on **Read / Unread** (`Mark as read`, `Mark as unread`, `Mark page read`, `Mark all filtered read`, `Read` filter/badge) while keeping `reviewed` in API payloads.

### 5.2 Always-Visible Action Bar (`ItemsActionBar.tsx`, strict TS)
- Placed at the top of the list pane (`data-testid="watchlists-items-tools"`), replacing the collapsed `<details>` accordion and the cache-only Refresh icon:
  - **Select page** checkbox (`watchlists-items-select-page`).
  - **Check feeds** button (`watchlists-items-check-feeds`):
    - If a single feed is selected in the sidebar, checks that feed (`source_ids: [selectedSourceId]`, label *"Check feed"*).
    - Otherwise checks the Watchlist's active feeds (`all_watchlist_sources: true, watchlist_id`, label *"Check feeds"*), prompting for confirmation when >20 active feeds (reusing `check-now-utils.ts`). When `selectedWatchlistId == null`, falls back to active loaded `source_ids` (up to 200).
    - If all feeds are paused/inactive, shows a clear notice pointing to `Feeds`.
    - On completion, invalidates `items`, `items-counts`, `sources`, `overview`, and shows a toast (*"Checked N feeds · K new updates"* or *"All feeds up to date"*).
    - View-only cache refresh remains available via shortcut `r`.
  - **Mark page read** button (`watchlists-items-mark-page`) + **Mark all filtered read** (`watchlists-items-mark-all-filtered`) + compact age-mark menu (*Mark older than 7d read*, *Mark older than 30d read* via `batchUpdateScrapedItems` with `scope.older_than_days`).
  - **Clean up ▾** dropdown (`watchlists-items-cleanup-menu`, disabled with tooltip *"Select a Watchlist first"* when `selectedWatchlistId == null`):
    - *Delete read items*
    - *Delete items older than 7 days*
    - *Delete items older than 30 days*
    - *Custom cleanup…*

### 5.3 Cleanup Confirmation Modal (`ItemsCleanupModal.tsx`, strict TS)
- Opens with the chosen preset (or custom age + "Read items only" toggle + current Watchlist/feed scope summary).
- Automatically calls `POST /items/batch-delete` with `dry_run: true` to show exact live counts (*"Will delete 42 updates. 3 items queued for a briefing will be kept."*).
- **"Keep items queued for a briefing"** checkbox checked by default (`exclude_queued: true`); toggling it re-runs the dry-run count.
- Confirming runs `POST /items/batch-delete` (`dry_run: false`), clears deleted IDs from selection, advances the open reader item if deleted, invalidates `items`/`items-counts`/`overview`/`containers`, and triggers a stacked Undo notification.

### 5.4 Inline Row Quick Actions, Reader Delete & Auto-Appearing Selection Bar
- **`ItemsListRow.tsx`:** Render compact **Mark read/unread** and **Delete** icon buttons as sibling elements *outside* the row `<button>` (valid HTML, no nested interactive controls). Reveal on `hover`/`focus-within` for fine-pointer devices; keep accessible on touch viewports and in the mobile reader drawer header.
- **`ItemsReaderPane.tsx` & `useItemsKeyboardNav.ts`:**
  - Add **Delete** inside `More actions` (`watchlists-item-delete`).
  - Bind **`Delete`** key (guarded by `isBlockedTarget` and `isDialogOpen()`; do not bind bare `Backspace`) to delete the open update immediately, advance selection to the next row, and show the stacked Undo notification.
- **`ItemsBulkBar.tsx`:** Auto-renders as a sticky Selection Bar whenever `selectedCount > 0`, containing: `N selected`, **Mark read** (`watchlists-items-mark-selected`), **Mark unread** (`watchlists-items-mark-selected-unread`), **Queue for report**, **Delete selected** (`watchlists-items-delete-selected`, danger; sends `exclude_queued: false` for the explicitly checked `item_ids`, showing a confirmation first if `selectedCount >= 10` or any checked item is queued for a briefing), **Report from N**, **Chat**, and **Clear**.
- **Independent Undo:** Use `useUndoNotification` (stacked AntD notifications, `duration: restore_window_seconds`) for single and bulk item deletes so delete Undo never collides with `undoBatch` mark-read state and survives scrolling or tab switching. Clicking **Undo** calls `POST /items/restore` and shows *"Undo window expired"* on `410 Gone`.
- **`AlertsTab` resilience:** If a user opens an alert whose underlying item was deleted, show a clear non-crashing notice (*"This update was deleted"*).

---

## 6. Section 4 — Frontend: `Briefing`, `Feeds`, `Monitors` & `Starter Packs` UX

### 6.1 `Briefing` Tab (`OverviewTab.tsx` & `LatestBriefing.tsx`)
- Rename `Run now` / `Run & deliver now` → **Update briefing now** / **Update & deliver now** (empty state with monitor: **Generate briefing now**).
- Add a direct **Edit briefing** button (`data-testid="watchlists-overview-edit-briefing"`) on `LatestBriefing` whenever `projection?.job_id` or `emptyJobId` is present; clicking calls `openJobForm(jobId)` and switches to `Monitors`.
- Move **New briefing monitor** (`data-testid="watchlists-overview-setup-briefing"`) into `LatestBriefing`'s `...` overflow menu (while keeping it visible in the empty state when no monitor exists).
- Add **Check feeds only** (`data-testid="watchlists-overview-check-feeds"`) inside `LatestBriefing`'s `...` menu (guarded by `checkingFeeds` state mutually exclusive with `startingRun`/`pendingStage`), calling `POST /sources/check-now` with `{ all_watchlist_sources: true, watchlist_id }` and invalidating `overview`, `items`, `items-counts`, `sources`.

### 6.2 `Feeds` Tab (`SourcesTab.tsx`, `source-usage.ts`)
- Add a top-level **Check all feeds** button (`watchlists-sources-check-all`) in the toolbar calling `POST /sources/check-now` with `{ all_watchlist_sources: true, watchlist_id }` (with confirmation when multiple feeds exist, toast showing ingested count + *"View in Updates"* button).
- Clarify `Feed tools → Refresh` → **Reload list**.
- Subscribe to the shared `useWatchlistsQuery("jobs", { watchlist_id: selectedWatchlistId, page: 1, size: 200 })` cache and extend `source-usage.ts` with `findScheduledSourceUsage` (`active && Boolean(schedule_expr)` + `scope.all_watchlist_sources === true`).
- Display a **"Not scheduled"** badge on feeds not covered by any active scheduled monitor, with a contextual quick action:
  - If 1 active scheduled explicit-ID monitor exists → **Include in monitor** (one-click attaches the feed to that monitor);
  - If >1 active scheduled explicit-ID monitors exist → **Include in monitor** opens a compact popover listing those monitors to pick which one to update;
  - Otherwise → **Set up schedule** (opens `PipelineWizard` / `JobFormModal`).
- After adding feeds (single, OPML, Discovery Chat), show a brief non-blocking hint if the newly added feed is not yet covered by a scheduled monitor.

### 6.3 `Monitors` & `Starter Packs` (`ScopeSelector.tsx`, `JobFormModal.tsx`, `job-summaries.ts`, `StarterListsBrowser.tsx`)
- Add **"All feeds in this Watchlist"** mode to `ScopeSelector` (default for new monitors when `watchlistId != null`), update `JobFormModal` validation + preview and `job-summaries.ts` to recognize `all_watchlist_sources: true`.
- When editing an explicit-ID monitor in `JobFormModal` while unmonitored feeds exist in the Watchlist, show a one-click banner to switch to *"All feeds in this Watchlist"*.
- In `StarterListsBrowser.tsx`, when applying a Starter Pack into an existing Watchlist with no scheduled monitor yet, enable the *"Create daily monitor"* option (using `all_watchlist_sources: true`); if a scheduled `all_watchlist_sources` monitor already exists, note that added feeds will auto-update on that schedule.

---

## 7. Testing & Verification Plan

- **Backend (`pytest`):**
  - `Watchlists_DB` + API tests for single delete, sibling-repeat deletion, `exclude_queued` protection across sibling repeats, `older_than_days` against `published_at || created_at`, `dry_run`, >1000-ID JSON binding on SQLite, `restore` success + `410 Gone`, lazy hard-purge, `seen_items` preservation, and `deleted_at IS NULL` across all read/summary/smart-count/exclusion queries.
  - Scope & scheduler tests for `all_watchlist_sources` resolution, `422` without `watchlist_id`, `preview_job`, zero-feed runs, `check-now` with `all_watchlist_sources=True` + `ingested` count, and `_recover_orphaned_watchlist_schedules` (SQLite/Postgres discovery + `ADR-322` CAS fencing + `tenant_id` fix).
- **Frontend (`vitest`):**
  - Unit/component tests for `ItemsActionBar`, `ItemsCleanupModal`, `ItemsListRow` sibling quick actions & a11y, `ItemsBulkBar` auto-selection bar, stacked delete Undo + `410` handling, `useItemsKeyboardNav` `Delete` shortcut, `LatestBriefing` / `OverviewTab` (`Update briefing now`, `Edit briefing`, `Check feeds only`), `SourcesTab` (`Check all feeds`, `Not scheduled` badge/attach), `ScopeSelector` / `JobFormModal` / `job-summaries` / `source-usage` (`all_watchlist_sources`), and `StarterListsBrowser`.
- **Mechanical Gates & Runtime Verification:**
  - `python Helper_Scripts/ci/run_local_ci.py --fast`
  - `python -m bandit -r <touched_python_paths>` (0 new findings)
  - `@tldw/api-types` contract regeneration & check
  - `cd apps/tldw-frontend && node scripts/check-shared-hooks.mjs && bunx tsc --project tsconfig.strict.json && node scripts/check-strict-ts-ratchet.mjs`
  - Live `TestClient` / Playwright verification of delete + undo, cleanup modal preview, manual feed check, and briefing update/edit flows.
