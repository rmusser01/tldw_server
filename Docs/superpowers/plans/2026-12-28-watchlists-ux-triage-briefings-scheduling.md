# `/watchlists` UX Remediation: Feed Item Deletion, Manual Checks, Briefing Updates & Auto-Scheduled Feeds Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate user confusion on `/watchlists` across feed item deletion/read-triage, manual feed checks, briefing updates/editing, and newly added feeds not auto-updating on a schedule.

**Architecture:** Extend `scraped_items` with in-place soft-delete (`deleted_at`, `restore_expires_at`) and SQLite/PostgreSQL JSON-bound batch operations while preserving `seen_items`; add dynamic `all_watchlist_sources` monitor scope plus leader-fenced startup/rescan reconciliation for orphaned `scrape_jobs`; extend `/sources/check-now` for Watchlist-wide checks with `ingested` counts; and ship focused strict-TS frontend components (`ItemsActionBar`, `ItemsCleanupModal`) alongside targeted updates across `Updates`, `Briefing`, `Feeds`, `Monitors`, and `Starter Packs`.

**Tech Stack:** Python 3.11+ / FastAPI / Pydantic v2 / SQLite & PostgreSQL (`WatchlistsDatabase`) / APScheduler (`workflows_scheduler.py`) / Pytest · TypeScript (strict) / React / Ant Design / TanStack Query / Vitest / `@tldw/api-types`.

**Spec:** `Docs/superpowers/specs/2026-12-28-watchlists-ux-triage-briefings-scheduling-design.md` (Backlog: `TASK-18441`).

## Global Constraints

- **Backlog & ADR:** Track all work under `TASK-18441` via `backlog-py`; `ADR required: no` (links `ADR-141`, `ADR-116`, `ADR-322`, `ADR-069`).
- **Dedupe invariant:** Never delete rows from `seen_items` when deleting `scraped_items`.
- **SQLite variable limit:** Never bind bulk item ID lists with `IN (?, ?, ...)` for arbitrary batches; bind JSON via `json_each(?)` (SQLite) / `jsonb_array_elements_text(CAST(? AS jsonb))` (PostgreSQL).
- **Displayed date invariant:** Evaluate `older_than_days` using `_ITEM_PUBLISHED_SQL` (`CASE WHEN SUBSTR(si.published_at, 1, 1) BETWEEN '0' AND '9' THEN si.published_at ELSE si.created_at END <= cutoff_iso`).
- **Terminology:** User-facing copy in `Updates` uses **Read / Unread** (`Mark as read`, `Mark as unread`, `Mark page read`, `Mark all filtered read`), keeping internal API field `reviewed`.
- **Strict TypeScript (`ADR-325`):** All newly created `.ts`/`.tsx` files must pass `tsconfig.strict.json` (`strict: true`) with zero `any`, zero bare `eslint-disable`, and zero bare `# noqa` / `# type: ignore` / `# nosec`.
- **Commit policy:** Never use `--no-verify`; commit cleanly after each task passes tests.

---

## File Structure

### Backend (Create / Modify)
- Modify: `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py` — `scraped_items` soft-delete schema/migration, `deleted_at IS NULL` predicates across all read paths, `older_than_days` & `include_noise` filters, `soft_delete_item`, `batch_delete_items`, `restore_deleted_items`, `_purge_expired_deleted_records`, `sources_for_run(watchlist_id=...)`, `list_orphaned_scheduled_jobs`, and `[System] Manual Source Refresh%` exclusion in summary counts.
- Modify: `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py` — `ScrapedItemBatchScope` (`older_than_days`, `include_noise`), `ScrapedItemDeleteResponse`, `ScrapedItemBatchDeleteRequest/Response`, `ScrapedItemRestoreRequest/Response`, `JobScope` (`all_watchlist_sources`), `SourcesCheckNowRequest/Response` (`all_watchlist_sources`, `ingested`, `truncated`).
- Modify: `tldw_Server_API/app/api/v1/endpoints/watchlists.py` — `DELETE /items/{item_id}`, `POST /items/batch-delete`, `POST /items/restore`, Watchlist-wide `check_sources_now` + `ingested` count, `all_watchlist_sources` validation/preview/starter-list default, and `tenant_id` normalization fix.
- Modify: `tldw_Server_API/app/core/Watchlists/pipeline.py` — thread `watchlist_id` into `_resolve_job_sources` → `_select_sources_for_scope` → `sources_for_run`.
- Modify: `tldw_Server_API/app/services/workflows_scheduler.py` — `_recover_orphaned_watchlist_schedules` invoked in `_rescan_once` outside `_scan_lock` using `_recover_schedule_retirements`'s `still_leader()` + Watchlists DB discovery pattern.
- Create tests:
  - `tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py`
  - `tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py`
  - `tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py`

### Frontend (Create / Modify)
- Regenerate: `apps/packages/api-types/` (via `npm --prefix apps/tldw-frontend run generate:api-types`)
- Modify: `apps/packages/ui/src/types/watchlists.ts` — item delete/restore types, `JobScope.all_watchlist_sources`, `SourcesCheckNowResponse.ingested/truncated`, `ScrapedItemBatchScope.older_than_days/include_noise`.
- Modify: `apps/packages/ui/src/services/watchlists.ts` — `deleteScrapedItem`, `batchDeleteScrapedItems`, `restoreScrapedItems`, `checkWatchlistSourcesNow` overload for `{ all_watchlist_sources: true, watchlist_id }`.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/source-usage.ts` — `findScheduledSourceUsage`, `mapScheduledSourceUsage`, `all_watchlist_sources` support.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/JobsTab/job-summaries.ts` — render `all_watchlist_sources` summary text.
- Create: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsActionBar.tsx` — always-visible list action bar (`Select page`, `Check feeds`, `Mark page read`, `Mark all filtered read`, age mark-read menu, `Clean up ▾`).
- Create: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsCleanupModal.tsx` — live `dry_run` preview cleanup modal with `exclude_queued` checkbox.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsBulkBar.tsx` — auto-appearing sticky Selection Bar with `Delete selected` and unified `Read / Unread` copy.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsListRow.tsx` — sibling hover/focus-visible `Mark read/unread` + `Delete` quick actions (no nested buttons).
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsReaderPane.tsx` — `Delete` in `More actions`, unified `Read / Unread` labels.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/useItemsKeyboardNav.ts` — bind `Delete` key (not `Backspace`).
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsTab.tsx` — wire `ItemsActionBar`, `ItemsCleanupModal`, stacked delete Undo via `useUndoNotification`, manual feed checks, inline & reader delete.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/AlertsTab/AlertsTab.tsx` — graceful notice if an alert's item was deleted.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/OverviewTab/LatestBriefing.tsx` & `OverviewTab.tsx` — `Update briefing now` / `Generate briefing now`, direct `Edit briefing`, move `New briefing monitor` + add `Check feeds only` to `...` menu.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx` — top-level `Check all feeds`, `Reload list`, shared `jobs` cache, `Not scheduled` badges + one-click attach/monitor-picker popover.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/JobsTab/ScopeSelector.tsx` & `JobFormModal.tsx` — `All feeds in this Watchlist` scope mode + explicit-to-dynamic switch hint.
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SetupWizard/watchlist-setup-model.ts`, `OverviewTab/pipeline-contract.ts`, `StarterLists/StarterListsBrowser.tsx` — default to `all_watchlist_sources: true` when all feeds selected; allow monitor creation for Starter Packs on unmonitored Watchlists.
- Modify: `apps/packages/ui/src/assets/locale/en/watchlists.json` & `apps/packages/ui/src/public/_locales/en/watchlists.json` — updated copy keys.
- Create / Update Frontend Tests:
  - `apps/packages/ui/src/services/__tests__/watchlists-items-delete.test.ts`
  - `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/__tests__/source-usage.test.ts`
  - `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsActionBar.test.tsx`
  - `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsCleanupModal.test.tsx`
  - Update existing `ItemsTab.batch-controls.test.tsx`, `ItemsTab.reading-layout.test.tsx`, `ItemsTab.keyboard-shortcuts.test.tsx`, `LatestBriefing.test.tsx`, `OverviewTab.alerts-health.test.tsx`, `SourcesTab.advanced-details.test.tsx`.

---

### Task 1: Backend DB — `scraped_items` Soft-Delete, Batch Cleanup, Restore & Safe Age/Noise Filtering

**Files:**
- Modify: `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py` (schema lines ~1205-1228, ~1578-1601, migration ~1813-1828, `_purge_expired_deleted_records` ~1891, `get_watchlists_summaries` ~2290, `get_overview_summary` ~4755, `_repeated_item_clause` ~5441, `_was_read` ~5458, `get_item` ~5528, `report_exclusions` ~6201, `list_items` ~6237, `get_item_smart_counts` ~6961, `get_items_by_ids` ~7070, `_get_watchlist_items_by_ids` ~7086, `batch_update_items` ~7120)
- Test: `tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py`

**Interfaces:**
- Consumes: Existing `WatchlistsDatabase` (`_ITEM_PUBLISHED_SQL`, `_restore_expires_at`, `_repeated_item_clause`, `seen_items`, `backend.backend_type`).
- Produces:
  - `WatchlistsDatabase.soft_delete_item(item_id: int, *, undo_window_seconds: int) -> dict[str, Any]` (`{ deleted_ids, deleted_count, restore_expires_at }`)
  - `WatchlistsDatabase.batch_delete_items(*, watchlist_id: int, item_ids: list[int] | None = None, scope: dict[str, Any] | None = None, exclude_queued: bool = True, dry_run: bool = False, limit: int = 5000, undo_window_seconds: int = 10) -> dict[str, Any]`
  - `WatchlistsDatabase.restore_deleted_items(item_ids: list[int]) -> dict[str, Any]` (`{ restored_ids, restored_count, expired_ids, unknown_ids }`)
  - `older_than_days: int | None` & `include_noise: bool | None` support on `list_items` and `batch_update_items`.

- [ ] **Step 1: Write failing DB tests for soft-delete, sibling repeats, queued protection, age filter on `_ITEM_PUBLISHED_SQL`, >1000 IDs, restore, expiry purge, and `seen_items` preservation**

Create `tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py`:
```python
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory


def _make_db(tmp_path: Path, user_id: int = 1) -> WatchlistsDatabase:
    cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    backend = DatabaseBackendFactory.create_backend(cfg)
    return WatchlistsDatabase(user_id=user_id, backend=backend)


def _seed_watchlist_with_items(db: WatchlistsDatabase):
    wl = db.create_watchlist(name="Tech")
    src = db.create_source(name="Blog", url="https://example.com/rss", source_type="rss", active=True)
    db.attach_source_to_watchlist(src.id, wl.id)
    job = db.create_job(
        name="Daily",
        description=None,
        scope_json=f'{{"sources": [{src.id}]}}',
        schedule_expr="0 9 * * *",
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json="{}",
        output_prefs_json="{}",
        watchlist_id=wl.id,
    )
    run1 = db.create_run(job.id)
    run2 = db.create_run(job.id)
    return wl, src, job, run1, run2


def test_soft_delete_hides_item_siblings_and_preserves_seen_items(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    wl, src, job, run1, run2 = _seed_watchlist_with_items(db)
    db.mark_seen_item(src.id, "key-1")

    older = db.record_scraped_item(
        run_id=run1.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/p1",
        title="Post 1", summary="s", content="c", published_at="2026-12-01T00:00:00+00:00",
        tags=[], status="ingested",
    )
    newer = db.record_scraped_item(
        run_id=run2.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/p1",
        title="Post 1", summary="s", content="c", published_at="2026-12-01T00:00:00+00:00",
        tags=[], status="ingested",
    )

    res = db.soft_delete_item(newer.id, undo_window_seconds=30)
    assert set(res["deleted_ids"]) == {older.id, newer.id}
    assert db.has_seen_item(src.id, "key-1") is True

    items, total = db.list_items(watchlist_id=wl.id)
    assert total == 0 and items == []
    assert db.get_item_smart_counts(watchlist_id=wl.id)["unread"] == 0
    assert db.get_overview_summary(watchlist_id=wl.id)["items"]["unread"] == 0
    assert db.get_watchlists_summaries([wl.id])[wl.id]["unread"] == 0
    with pytest.raises(KeyError):
        db.get_item(newer.id)

    restored = db.restore_deleted_items(res["deleted_ids"])
    assert restored["restored_count"] == 2
    items_after, total_after = db.list_items(watchlist_id=wl.id)
    assert total_after == 1 and items_after[0].id == newer.id


def test_batch_delete_respects_older_than_days_published_at_and_sibling_queued_protection(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    wl, src, job, run1, run2 = _seed_watchlist_with_items(db)
    old_iso = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    fresh_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()

    # Imported today (created_at = now), but published_at is 45 days ago.
    old_unseen_queued_sibling = db.record_scraped_item(
        run_id=run1.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/queued",
        title="Queued old", summary="s", content="c", published_at=old_iso,
        tags=[], status="ingested",
    )
    db.update_item_flags(old_unseen_queued_sibling.id, queued_for_briefing=True)
    # Newer unqueued copy of the same URL in run2.
    db.record_scraped_item(
        run_id=run2.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/queued",
        title="Queued old", summary="s", content="c", published_at=old_iso,
        tags=[], status="ingested",
    )

    old_deletable = db.record_scraped_item(
        run_id=run2.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/old",
        title="Old post", summary="s", content="c", published_at=old_iso,
        tags=[], status="ingested",
    )
    fresh = db.record_scraped_item(
        run_id=run2.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/fresh",
        title="Fresh post", summary="s", content="c", published_at=fresh_iso,
        tags=[], status="ingested",
    )
    # Hidden filtered noise should not be counted when include_noise=False.
    db.record_scraped_item(
        run_id=run2.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://example.com/noise",
        title="Noise old", summary="s", content="c", published_at=old_iso,
        tags=[], status="filtered",
    )

    preview = db.batch_delete_items(
        watchlist_id=wl.id,
        scope={"older_than_days": 30, "include_noise": False},
        exclude_queued=True,
        dry_run=True,
    )
    assert preview["matched"] == 2
    assert preview["deletable"] == 1
    assert preview["skipped_queued_count"] == 1
    assert preview["deleted_count"] == 0

    executed = db.batch_delete_items(
        watchlist_id=wl.id,
        scope={"older_than_days": 30, "include_noise": False},
        exclude_queued=True,
        dry_run=False,
        undo_window_seconds=30,
    )
    assert executed["deleted_count"] == 1
    assert executed["deleted_ids"] == [old_deletable.id]
    remaining, total = db.list_items(watchlist_id=wl.id, include_noise=False)
    assert total == 2
    assert {item.url for item in remaining} == {"https://example.com/fresh", "https://example.com/queued"}


def test_batch_delete_and_restore_over_1000_ids_on_sqlite_and_expiry_purge(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    wl, src, job, run1, _ = _seed_watchlist_with_items(db)
    ids: list[int] = []
    for idx in range(1050):
        row = db.record_scraped_item(
            run_id=run1.id, job_id=job.id, source_id=src.id,
            media_id=None, media_uuid=None, url=f"https://example.com/bulk-{idx}",
            title=f"Item {idx}", summary="s", content="c", published_at=None,
            tags=[], status="ingested",
        )
        ids.append(row.id)

    deleted = db.batch_delete_items(
        watchlist_id=wl.id,
        item_ids=ids,
        exclude_queued=False,
        dry_run=False,
        limit=2000,
        undo_window_seconds=30,
    )
    assert deleted["deleted_count"] == 1050

    restored = db.restore_deleted_items(ids)
    assert restored["restored_count"] == 1050

    # Delete with expired window and verify lazy hard-purge removes rows.
    expired = db.batch_delete_items(
        watchlist_id=wl.id,
        item_ids=ids[:5],
        exclude_queued=False,
        dry_run=False,
        undo_window_seconds=-5,
    )
    assert expired["deleted_count"] == 5
    restore_expired = db.restore_deleted_items(ids[:5])
    assert restore_expired["restored_count"] == 0
    assert len(restore_expired["expired_ids"]) == 5
    db._purge_expired_deleted_records()
    remaining_raw = int(db.backend.execute("SELECT COUNT(*) FROM scraped_items", ()).scalar or 0)
    assert remaining_raw == 1045
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py -v`
Expected: FAIL (`AttributeError: 'WatchlistsDatabase' object has no attribute 'soft_delete_item'`).

- [ ] **Step 3: Implement `scraped_items` soft-delete schema, migration, predicates, `older_than_days`/`include_noise`, and DB methods in `Watchlists_DB.py`**

In `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py`:
1. Add `deleted_at TEXT` and `restore_expires_at TEXT` to both PostgreSQL (`CREATE TABLE IF NOT EXISTS scraped_items`) and SQLite (`CREATE TABLE IF NOT EXISTS scraped_items`) DDL blocks, plus `CREATE INDEX IF NOT EXISTS idx_scraped_items_deleted ON scraped_items(deleted_at, restore_expires_at);`.
2. In `_ensure_migrations()` (around line 1821), add idempotent `ALTER TABLE` checks:
```python
        for column in ("deleted_at", "restore_expires_at"):
            if not _col_exists("scraped_items", column):
                with contextlib.suppress(*_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                    self.backend.execute(f"ALTER TABLE scraped_items ADD COLUMN {column} TEXT", ())
        with contextlib.suppress(*_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
            self.backend.execute(
                "CREATE INDEX IF NOT EXISTS idx_scraped_items_deleted ON scraped_items(deleted_at, restore_expires_at)",
                (),
            )
```
3. In `_purge_expired_deleted_records()`, add:
```python
        with contextlib.suppress(*_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
            self.backend.execute(
                """
                DELETE FROM scraped_items
                WHERE deleted_at IS NOT NULL
                  AND restore_expires_at IS NOT NULL
                  AND restore_expires_at <= ?
                  AND job_id IN (SELECT id FROM scrape_jobs WHERE user_id = ?)
                """,
                (now, self.user_id),
            )
```
4. Add `si.deleted_at IS NULL` (and `other.deleted_at IS NULL` in `_repeated_item_clause`) to all 11 read/summary/exclusion/update queries:
   - `get_watchlists_summaries` (line ~2293)
   - `get_overview_summary` (line ~4755)
   - `_repeated_item_clause` (line ~5451: `AND other.deleted_at IS NULL`)
   - `_was_read` (line ~5470: `AND si.deleted_at IS NULL`)
   - `get_item` (line ~5535: `AND si.deleted_at IS NULL`)
   - `report_exclusions` (line ~6219: `AND si.deleted_at IS NULL`)
   - `list_items` (line ~6262: `where = ["sj.user_id = ?", "si.deleted_at IS NULL"]`)
   - `get_item_smart_counts` (line ~6981: `where = ["sj.user_id = ?", "si.deleted_at IS NULL"]`)
   - `get_items_by_ids` (line ~7078: `AND si.deleted_at IS NULL`, using JSON ID binding helper `_id_values_sql()`)
   - `_get_watchlist_items_by_ids` (line ~7095: `AND si.deleted_at IS NULL`, using JSON ID binding helper)
   - `update_item_flags` (line ~7240: `AND deleted_at IS NULL`)
5. Add `older_than_days: int | None = None` support to `list_items`, `_normalize_item_filter_payload`, and `batch_update_items` (and `include_noise` pass-through in `_normalize_item_filter_payload` & `batch_update_items`):
```python
        if older_than_days is not None:
            days = int(older_than_days)
            if days < 1 or days > 3650:
                raise ValueError("invalid_older_than_days")
            cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
            where.append(f"{_ITEM_PUBLISHED_SQL} <= ?")
            params.append(cutoff_iso)
```
6. Add helper `_json_id_subquery()` (returns `"SELECT CAST(value AS BIGINT) FROM jsonb_array_elements_text(CAST(? AS jsonb))"` on Postgres and `"SELECT CAST(value AS INTEGER) FROM json_each(?)"` on SQLite) and implement `soft_delete_item`, `_expand_sibling_item_ids`, `batch_delete_items`, and `restore_deleted_items`:
```python
    def _json_id_subquery(self) -> str:
        if self.backend.backend_type == BackendType.POSTGRESQL:
            return "SELECT CAST(value AS BIGINT) FROM jsonb_array_elements_text(CAST(? AS jsonb))"
        return "SELECT CAST(value AS INTEGER) FROM json_each(?)"

    def _expand_sibling_item_ids(
        self,
        item_ids: list[int],
        *,
        exclude_queued: bool,
    ) -> tuple[list[int], int]:
        """Expand target item IDs to sibling (source_id, url, watchlist_id) rows; return (deletable_ids, skipped_queued_count)."""
        if not item_ids:
            return [], 0
        id_subq = self._json_id_subquery()
        # Fetch target rows and all live siblings sharing (source_id, url, watchlist_id)
        target_rows = self.backend.execute(
            f"""
            SELECT si.id, si.source_id, si.url, si.queued_for_briefing, COALESCE(sj.watchlist_id, 0) AS wl_key
            FROM scraped_items si
            JOIN scrape_jobs sj ON sj.id = si.job_id
            WHERE sj.user_id = ? AND si.deleted_at IS NULL AND si.id IN ({id_subq})
            """,  # nosec B608
            (self.user_id, json.dumps(item_ids)),
        ).rows
        if not target_rows:
            return [], 0

        sibling_rows = self.backend.execute(
            f"""
            SELECT other.id, other.source_id, other.url, other.queued_for_briefing, COALESCE(oj.watchlist_id, 0) AS wl_key
            FROM scraped_items other
            JOIN scrape_jobs oj ON oj.id = other.job_id
            WHERE oj.user_id = ? AND other.deleted_at IS NULL
              AND EXISTS (
                  SELECT 1 FROM scraped_items t
                  JOIN scrape_jobs tj ON tj.id = t.job_id
                  WHERE tj.user_id = ? AND t.deleted_at IS NULL
                    AND t.id IN ({id_subq})
                    AND other.source_id = t.source_id
                    AND t.url IS NOT NULL AND other.url = t.url
                    AND SUBSTR(other.url, 1, 500) = SUBSTR(t.url, 1, 500)
                    AND COALESCE(oj.watchlist_id, 0) = COALESCE(tj.watchlist_id, 0)
              )
            """,  # nosec B608
            (self.user_id, self.user_id, json.dumps(item_ids)),
        ).rows

        siblings_by_key: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
        for row in sibling_rows:
            url_val = row.get("url")
            if not url_val:
                continue
            key = (int(row["source_id"]), str(url_val), int(row["wl_key"]))
            siblings_by_key.setdefault(key, []).append(dict(row))

        deletable: dict[int, None] = {}
        skipped_queued = 0
        for row in target_rows:
            url_val = row.get("url")
            group = (
                siblings_by_key.get((int(row["source_id"]), str(url_val), int(row["wl_key"])), [dict(row)])
                if url_val
                else [dict(row)]
            )
            if exclude_queued and any(bool(entry.get("queued_for_briefing")) for entry in group):
                skipped_queued += 1
                continue
            for entry in group:
                deletable[int(entry["id"])] = None
        return list(deletable.keys()), skipped_queued

    def soft_delete_item(self, item_id: int, *, undo_window_seconds: int = 10) -> dict[str, Any]:
        self._purge_expired_deleted_records()
        # Raises KeyError if missing/deleted or not owned.
        self.get_item(int(item_id))
        deletable_ids, _ = self._expand_sibling_item_ids([int(item_id)], exclude_queued=False)
        if not deletable_ids:
            raise KeyError("item_not_found")
        deleted_at = _utcnow_iso()
        expires_at = self._restore_expires_at(undo_window_seconds)
        id_subq = self._json_id_subquery()
        with self.transaction() as conn:
            self.backend.execute(
                f"""
                UPDATE scraped_items
                SET deleted_at = ?, restore_expires_at = ?
                WHERE deleted_at IS NULL AND id IN ({id_subq})
                  AND job_id IN (SELECT id FROM scrape_jobs WHERE user_id = ?)
                """,  # nosec B608
                (deleted_at, expires_at, json.dumps(deletable_ids), self.user_id),
                connection=conn,
            )
        return {
            "item_id": int(item_id),
            "deleted_ids": deletable_ids,
            "deleted_count": len(deletable_ids),
            "restore_window_seconds": int(undo_window_seconds),
            "restore_expires_at": expires_at,
        }

    def batch_delete_items(
        self,
        *,
        watchlist_id: int,
        item_ids: list[int] | None = None,
        scope: dict[str, Any] | None = None,
        exclude_queued: bool = True,
        dry_run: bool = False,
        limit: int = 5000,
        undo_window_seconds: int = 10,
    ) -> dict[str, Any]:
        self._purge_expired_deleted_records()
        self.get_watchlist(int(watchlist_id))
        if not item_ids and scope is None:
            raise ValueError("batch_delete_scope_required")
        if item_ids and scope is not None:
            raise ValueError("batch_delete_scope_ambiguous")
        capped_limit = max(1, min(int(limit), 5000))
        capped = False

        if item_ids is not None:
            unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
            capped = len(unique_ids) > capped_limit
            process_ids = unique_ids[:capped_limit]
            rows = self._get_watchlist_items_by_ids(watchlist_id=int(watchlist_id), item_ids=process_ids)
        else:
            clean_scope = self._normalize_item_filter_payload(
                scope,
                watchlist_id=int(watchlist_id),
                allow_smart_filter=False,
            )
            rows, _ = self.list_items(
                run_id=clean_scope.get("run_id"),
                job_id=clean_scope.get("job_id"),
                source_id=clean_scope.get("source_id"),
                group_id=clean_scope.get("group_id"),
                status=clean_scope.get("status"),
                reviewed=clean_scope.get("reviewed"),
                queued_for_briefing=clean_scope.get("queued_for_briefing"),
                search=clean_scope.get("search") or clean_scope.get("q"),
                since=clean_scope.get("since"),
                until=clean_scope.get("until"),
                older_than_days=clean_scope.get("older_than_days"),
                include_noise=clean_scope.get("include_noise"),
                watchlist_id=int(watchlist_id),
                has_alert=clean_scope.get("has_alert"),
                alert_status=clean_scope.get("alert_status"),
                alert_severity=clean_scope.get("alert_severity"),
                alert_rule_id=clean_scope.get("alert_rule_id"),
                limit=capped_limit + 1,
                offset=0,
            )
            capped = len(rows) > capped_limit
            rows = rows[:capped_limit]

        matched_ids = [int(row.id) for row in rows]
        deletable_ids, skipped_queued = self._expand_sibling_item_ids(
            matched_ids,
            exclude_queued=bool(exclude_queued),
        )
        deletable_logical = max(0, len(matched_ids) - skipped_queued)
        if dry_run or not deletable_ids:
            return {
                "dry_run": bool(dry_run),
                "matched": len(matched_ids),
                "deletable": deletable_logical,
                "deleted_count": 0,
                "skipped_queued_count": skipped_queued,
                "deleted_ids": [],
                "capped": capped,
                "limit": capped_limit,
                "restore_window_seconds": None,
                "restore_expires_at": None,
            }

        deleted_at = _utcnow_iso()
        expires_at = self._restore_expires_at(undo_window_seconds)
        id_subq = self._json_id_subquery()
        with self.transaction() as conn:
            self.backend.execute(
                f"""
                UPDATE scraped_items
                SET deleted_at = ?, restore_expires_at = ?
                WHERE deleted_at IS NULL AND id IN ({id_subq})
                  AND job_id IN (SELECT id FROM scrape_jobs WHERE user_id = ?)
                """,  # nosec B608
                (deleted_at, expires_at, json.dumps(deletable_ids), self.user_id),
                connection=conn,
            )
        return {
            "dry_run": False,
            "matched": len(matched_ids),
            "deletable": deletable_logical,
            "deleted_count": len(deletable_ids),
            "skipped_queued_count": skipped_queued,
            "deleted_ids": deletable_ids,
            "capped": capped,
            "limit": capped_limit,
            "restore_window_seconds": int(undo_window_seconds),
            "restore_expires_at": expires_at,
        }

    def restore_deleted_items(self, item_ids: list[int]) -> dict[str, Any]:
        unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids if int(item_id) > 0))
        if not unique_ids:
            return {"restored_count": 0, "restored_ids": [], "expired_ids": [], "unknown_ids": []}
        now = _utcnow_iso()
        id_subq = self._json_id_subquery()
        rows = self.backend.execute(
            f"""
            SELECT si.id, si.deleted_at, si.restore_expires_at
            FROM scraped_items si
            JOIN scrape_jobs sj ON sj.id = si.job_id
            WHERE sj.user_id = ? AND si.id IN ({id_subq})
            """,  # nosec B608
            (self.user_id, json.dumps(unique_ids)),
        ).rows
        by_id = {int(row["id"]): dict(row) for row in rows}
        restorable_ids: list[int] = []
        expired_ids: list[int] = []
        unknown_ids: list[int] = []
        for item_id in unique_ids:
            row = by_id.get(item_id)
            if row is None or not row.get("deleted_at"):
                unknown_ids.append(item_id)
                continue
            expires = row.get("restore_expires_at")
            if not expires or str(expires) <= now:
                expired_ids.append(item_id)
                continue
            restorable_ids.append(item_id)

        if restorable_ids:
            with self.transaction() as conn:
                self.backend.execute(
                    f"""
                    UPDATE scraped_items
                    SET deleted_at = NULL, restore_expires_at = NULL
                    WHERE deleted_at IS NOT NULL AND id IN ({id_subq})
                      AND job_id IN (SELECT id FROM scrape_jobs WHERE user_id = ?)
                    """,  # nosec B608
                    (json.dumps(restorable_ids), self.user_id),
                    connection=conn,
                )
        return {
            "restored_count": len(restorable_ids),
            "restored_ids": restorable_ids,
            "expired_ids": expired_ids,
            "unknown_ids": unknown_ids,
        }
```

- [ ] **Step 4: Run DB tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py tldw_Server_API/tests/Watchlists/test_first_class_watchlists_db.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/core/DB_Management/Watchlists_DB.py tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py
git commit -m "feat(watchlists): add scraped_items soft-delete, batch cleanup, and restore in DB (TASK-18441)"
```

---

### Task 2: Backend API — Item Delete/Restore Endpoints, Watchlist-Wide `check-now` & System Job Exclusion

**Files:**
- Modify: `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py` (`SourcesCheckNowRequest/Response`, `ScrapedItemBatchScope`, new delete/restore models)
- Modify: `tldw_Server_API/app/api/v1/endpoints/watchlists.py` (`check_sources_now`, `DELETE /items/{item_id}`, `POST /items/batch-delete`, `POST /items/restore`)
- Modify: `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py` (exclude `[System] Manual Source Refresh%` from `get_overview_summary` `jobs_total` and `get_watchlists_summaries` `monitors`)
- Test: `tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py`

**Interfaces:**
- Consumes: Task 1 DB methods (`soft_delete_item`, `batch_delete_items`, `restore_deleted_items`, `older_than_days`/`include_noise`).
- Produces:
  - `DELETE /api/v1/watchlists/items/{item_id}` → `ScrapedItemDeleteResponse`
  - `POST /api/v1/watchlists/items/batch-delete` → `ScrapedItemBatchDeleteResponse`
  - `POST /api/v1/watchlists/items/restore` → `ScrapedItemRestoreResponse` (or `410 Gone` if all expired)
  - `POST /api/v1/watchlists/sources/check-now` accepting `{ watchlist_id, all_watchlist_sources: True }` and returning `{ items, total, success, failed, ingested, truncated }`.

- [ ] **Step 1: Write failing API tests**

Create `tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py`:
```python
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from importlib import import_module
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture()
def client_and_db(monkeypatch, tmp_path):
    async def override_user():
        return User(id=777, username="watchlist-api", email=None, is_active=True)

    base_dir = tmp_path / "watchlist_api_user_dbs"
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES", "false")
    monkeypatch.setenv("TEST_MODE", "1")

    mod = import_module("tldw_Server_API.app.main")
    app = getattr(mod, "app")
    app.dependency_overrides[get_request_user] = override_user
    db = WatchlistsDatabase.for_user(777)
    with TestClient(app) as client:
        yield client, db
    app.dependency_overrides.clear()


def test_item_delete_batch_delete_and_restore_endpoints(client_and_db) -> None:
    client, db = client_and_db
    wl = db.create_watchlist(name="News")
    src = db.create_source(name="Feed", url="https://news.example/rss", source_type="rss", active=True)
    db.attach_source_to_watchlist(src.id, wl.id)
    job = db.create_job(
        name="Morning", description=None, scope_json=f'{{"sources": [{src.id}]}}',
        schedule_expr=None, schedule_timezone="UTC", active=True,
        max_concurrency=None, per_host_delay_ms=None, retry_policy_json="{}",
        output_prefs_json="{}", watchlist_id=wl.id,
    )
    run = db.create_run(job.id)
    old_iso = (datetime.now(timezone.utc) - timedelta(days=40)).isoformat()
    item1 = db.record_scraped_item(
        run_id=run.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://news.example/1",
        title="Old 1", summary="s", content="c", published_at=old_iso,
        tags=[], status="ingested",
    )
    item2 = db.record_scraped_item(
        run_id=run.id, job_id=job.id, source_id=src.id,
        media_id=None, media_uuid=None, url="https://news.example/2",
        title="Old 2", summary="s", content="c", published_at=old_iso,
        tags=[], status="ingested",
    )

    # Single delete + restore
    del_resp = client.delete(f"/api/v1/watchlists/items/{item1.id}")
    assert del_resp.status_code == 200
    body = del_resp.json()
    assert body["success"] is True
    assert body["item_id"] == item1.id
    assert body["deleted_ids"] == [item1.id]

    restore_resp = client.post(
        "/api/v1/watchlists/items/restore",
        json={"item_ids": [item1.id]},
    )
    assert restore_resp.status_code == 200
    assert restore_resp.json()["restored_count"] == 1

    # Batch dry-run + execute
    dry = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={
            "watchlist_id": wl.id,
            "scope": {"older_than_days": 30, "include_noise": False},
            "exclude_queued": True,
            "dry_run": True,
        },
    )
    assert dry.status_code == 200
    assert dry.json()["deletable"] == 2
    assert dry.json()["deleted_count"] == 0

    real = client.post(
        "/api/v1/watchlists/items/batch-delete",
        json={
            "watchlist_id": wl.id,
            "scope": {"older_than_days": 30, "include_noise": False},
            "exclude_queued": True,
            "dry_run": False,
        },
    )
    assert real.status_code == 200
    assert real.json()["deleted_count"] == 2
    assert set(real.json()["deleted_ids"]) == {item1.id, item2.id}


def test_check_sources_now_all_watchlist_sources_and_system_job_excluded_from_overview(client_and_db) -> None:
    client, db = client_and_db
    wl = db.create_watchlist(name="ManualCheck")
    src = db.create_source(name="RSS", url="https://rss.example/feed", source_type="rss", active=True)
    db.attach_source_to_watchlist(src.id, wl.id)

    with patch(
        "tldw_Server_API.app.api.v1.endpoints.watchlists._pipeline.run_watchlist_job",
        new=AsyncMock(return_value={"run_id": 99, "items_found": 5, "items_ingested": 3}),
    ):
        resp = client.post(
            "/api/v1/watchlists/sources/check-now",
            json={"watchlist_id": wl.id, "all_watchlist_sources": True},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 1
    assert data["ingested"] == 3
    assert data["truncated"] is False

    # Internal [System] Manual Source Refresh job must not inflate user monitor counts.
    overview = db.get_overview_summary(watchlist_id=wl.id)
    assert overview["jobs"]["total"] == 0
    assert db.get_watchlists_summaries([wl.id])[wl.id]["monitors"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py -v`
Expected: FAIL (`405 Method Not Allowed` / `422 Unprocessable Entity`).

- [ ] **Step 3: Add schemas in `watchlists_schemas.py`, routes in `watchlists.py`, and system-job exclusion in `Watchlists_DB.py`**

1. In `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py`:
   - Update `SourcesCheckNowRequest`:
```python
class SourcesCheckNowRequest(BaseModel):
    source_ids: list[int] | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="One or more source IDs to manually check now.",
    )
    watchlist_id: int | None = Field(
        default=None,
        ge=1,
        description="Optional Watchlist ID to attribute manual refresh items and runs to.",
    )
    all_watchlist_sources: bool = Field(
        default=False,
        description="When true with watchlist_id, check all active feeds in that Watchlist (up to 200).",
    )

    @model_validator(mode="after")
    def _validate_target(self):
        if self.all_watchlist_sources:
            if self.watchlist_id is None:
                raise ValueError("watchlist_id_required_for_all_watchlist_sources")
            return self
        if not self.source_ids:
            raise ValueError("source_ids_or_all_watchlist_sources_required")
        return self
```
   - Add `ingested: int = 0` and `truncated: bool = False` to `SourcesCheckNowResponse`.
   - Add `older_than_days: int | None = Field(default=None, ge=1, le=3650)` and `include_noise: bool | None = None` to `ScrapedItemBatchScope`.
   - Add `ScrapedItemDeleteResponse`, `ScrapedItemBatchDeleteRequest`, `ScrapedItemBatchDeleteResponse`, `ScrapedItemRestoreRequest`, `ScrapedItemRestoreResponse`:
```python
class ScrapedItemDeleteResponse(BaseModel):
    success: bool = True
    item_id: int
    deleted_ids: list[int] = Field(default_factory=list)
    deleted_count: int = 0
    restore_window_seconds: int
    restore_expires_at: str


class ScrapedItemBatchDeleteRequest(BaseModel):
    watchlist_id: int = Field(..., ge=1)
    item_ids: list[int] | None = Field(default=None, max_length=5000)
    scope: ScrapedItemBatchScope | None = None
    exclude_queued: bool = True
    dry_run: bool = False
    limit: int = Field(default=5000, ge=1, le=5000)

    @model_validator(mode="after")
    def _validate_batch_delete(self):
        has_ids = bool(self.item_ids)
        has_scope = self.scope is not None
        if has_ids == has_scope:
            raise ValueError("provide_exactly_one_item_ids_or_scope")
        if self.item_ids:
            self.item_ids = list(dict.fromkeys(int(item_id) for item_id in self.item_ids))
        return self


class ScrapedItemBatchDeleteResponse(BaseModel):
    dry_run: bool = False
    matched: int = 0
    deletable: int = 0
    deleted_count: int = 0
    skipped_queued_count: int = 0
    deleted_ids: list[int] = Field(default_factory=list)
    capped: bool = False
    limit: int = 5000
    restore_window_seconds: int | None = None
    restore_expires_at: str | None = None


class ScrapedItemRestoreRequest(BaseModel):
    item_ids: list[int] = Field(..., min_length=1, max_length=5000)


class ScrapedItemRestoreResponse(BaseModel):
    restored_count: int = 0
    restored_ids: list[int] = Field(default_factory=list)
    expired_ids: list[int] = Field(default_factory=list)
```
2. In `tldw_Server_API/app/api/v1/endpoints/watchlists.py`:
   - In `check_sources_now`: when `payload.all_watchlist_sources` is `True`, resolve active sources for `requested_watchlist_id` via `db.list_sources(watchlist_id=requested_watchlist_id, limit=201, offset=0)` filtered to `active`, cap at 200 setting `truncated = len(active_rows) > 200`; capture `ingested = int(run_result.get("items_ingested") or 0)` from `run_watchlist_job` and return it on `SourcesCheckNowResponse`.
   - Add `POST /items/batch-delete` and `POST /items/restore` **above** `/items/{item_id}` (avoid path conflict), and `DELETE /items/{item_id}` alongside `PATCH /items/{item_id}`.
   - In `POST /items/restore`, raise `HTTPException(status_code=410, detail="item_restore_expired")` when `restored_count == 0 and expired_ids`, or `404 item_not_found` when `restored_count == 0 and not expired_ids`.
3. In `Watchlists_DB.py`:
   - In `get_overview_summary` (line ~4560) and `get_watchlists_summaries` (line ~2309), add `AND name NOT LIKE '[System] Manual Source Refresh%'` (or `sj.name NOT LIKE ...`) so internal check-now jobs never count as user monitors.

- [ ] **Step 4: Run API tests to verify they pass**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py tldw_Server_API/tests/Watchlists/test_first_class_watchlists_api.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py tldw_Server_API/app/api/v1/endpoints/watchlists.py tldw_Server_API/app/core/DB_Management/Watchlists_DB.py tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py
git commit -m "feat(watchlists): add item delete/restore endpoints and watchlist-wide check-now (TASK-18441)"
```

---

### Task 3: Backend Scope & Scheduler — Dynamic `all_watchlist_sources` Scope & Orphaned Schedule Reconciliation

**Files:**
- Modify: `tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py` (`JobScope.all_watchlist_sources`)
- Modify: `tldw_Server_API/app/core/DB_Management/Watchlists_DB.py` (`sources_for_run(..., watchlist_id=...)`, `list_orphaned_scheduled_jobs`)
- Modify: `tldw_Server_API/app/core/Watchlists/pipeline.py` (`_select_sources_for_scope`, `_resolve_job_sources`, `run_watchlist_job`)
- Modify: `tldw_Server_API/app/api/v1/endpoints/watchlists.py` (`_scope_has_selection`, `create_job`, `update_job`, `preview_job`, `apply_starter_list`, `tenant_id` normalization)
- Modify: `tldw_Server_API/app/services/workflows_scheduler.py` (`_recover_orphaned_watchlist_schedules` in `_rescan_once`)
- Test: `tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py`

**Interfaces:**
- Consumes: `WatchlistsDatabase.sources_for_run`, `register_watchlist_schedule`, `_WFRecurringScheduler._recover_schedule_retirements`.
- Produces:
  - `JobScope.all_watchlist_sources: bool = False`
  - `WatchlistsDatabase.list_orphaned_scheduled_jobs() -> list[JobRow]`
  - `_WFRecurringScheduler._recover_orphaned_watchlist_schedules() -> None`

- [ ] **Step 1: Write failing tests for dynamic scope resolution, 422 without `watchlist_id`, newly added feeds auto-picked up, zero-feed graceful run, and orphaned `wf_schedule_id IS NULL` reconciliation**

Create `tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py`:
```python
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.Watchlists.pipeline import _select_sources_for_scope


def _make_db(tmp_path: Path, user_id: int = 1) -> WatchlistsDatabase:
    cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "watchlists.db"))
    backend = DatabaseBackendFactory.create_backend(cfg)
    return WatchlistsDatabase(user_id=user_id, backend=backend)


def test_dynamic_all_watchlist_sources_picks_up_newly_added_feeds(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    wl1 = db.create_watchlist(name="AI")
    wl2 = db.create_watchlist(name="Sports")
    s1 = db.create_source(name="AI 1", url="https://ai.example/1", source_type="rss", active=True)
    s_other = db.create_source(name="Sports 1", url="https://sp.example/1", source_type="rss", active=True)
    db.attach_source_to_watchlist(s1.id, wl1.id)
    db.attach_source_to_watchlist(s_other.id, wl2.id)

    resolved1 = _select_sources_for_scope(db, {"all_watchlist_sources": True}, watchlist_id=wl1.id)
    assert [s.id for s in resolved1] == [s1.id]

    # Add a second feed later — automatically resolved without editing the monitor.
    s2 = db.create_source(name="AI 2", url="https://ai.example/2", source_type="rss", active=True)
    db.attach_source_to_watchlist(s2.id, wl1.id)
    resolved2 = _select_sources_for_scope(db, {"all_watchlist_sources": True}, watchlist_id=wl1.id)
    assert {s.id for s in resolved2} == {s1.id, s2.id}

    # Empty watchlist resolves cleanly to [] without crashing.
    wl_empty = db.create_watchlist(name="Empty")
    assert _select_sources_for_scope(db, {"all_watchlist_sources": True}, watchlist_id=wl_empty.id) == []


def test_list_orphaned_scheduled_jobs_finds_active_jobs_missing_wf_schedule_id(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    wl = db.create_watchlist(name="OrphanTest")
    orphan = db.create_job(
        name="Orphaned", description=None, scope_json=json.dumps({"all_watchlist_sources": True}),
        schedule_expr="0 8 * * *", schedule_timezone="UTC", active=True,
        max_concurrency=None, per_host_delay_ms=None, retry_policy_json="{}",
        output_prefs_json="{}", watchlist_id=wl.id,
    )
    # Inactive or manual jobs must not be listed as orphaned.
    db.create_job(
        name="Inactive", description=None, scope_json=json.dumps({"all_watchlist_sources": True}),
        schedule_expr="0 8 * * *", schedule_timezone="UTC", active=False,
        max_concurrency=None, per_host_delay_ms=None, retry_policy_json="{}",
        output_prefs_json="{}", watchlist_id=wl.id,
    )
    db.create_job(
        name="Manual", description=None, scope_json=json.dumps({"all_watchlist_sources": True}),
        schedule_expr=None, schedule_timezone="UTC", active=True,
        max_concurrency=None, per_host_delay_ms=None, retry_policy_json="{}",
        output_prefs_json="{}", watchlist_id=wl.id,
    )
    orphans = db.list_orphaned_scheduled_jobs()
    assert [j.id for j in orphans] == [orphan.id]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py -v`
Expected: FAIL (`TypeError: _select_sources_for_scope() got an unexpected keyword argument 'watchlist_id'`).

- [ ] **Step 3: Implement dynamic scope resolution, validation, starter-pack default, `tenant_id` fix, and orphaned schedule reconciliation**

1. `watchlists_schemas.py`: Add `all_watchlist_sources: bool | None = Field(default=None, description="Dynamically include all active feeds in the monitor's Watchlist")` to `JobScope` (or scope model).
2. `Watchlists_DB.py`:
   - Extend `sources_for_run(self, source_ids, tag_names, group_ids, *, watchlist_id: int | None = None, include_paused: bool = False)` to include the `watchlist_sources` CTE branch when `watchlist_id is not None`.
   - Add `list_orphaned_scheduled_jobs(self) -> list[JobRow]`:
```python
    def list_orphaned_scheduled_jobs(self) -> list[JobRow]:
        rows = self.backend.execute(
            """
            SELECT id, user_id, name, description, scope_json, schedule_expr, schedule_timezone,
                   active, max_concurrency, per_host_delay_ms, retry_policy_json, output_prefs_json,
                   job_filters_json, created_at, updated_at, last_run_at, next_run_at, wf_schedule_id,
                   watchlist_id
            FROM scrape_jobs
            WHERE user_id = ?
              AND active = 1
              AND schedule_expr IS NOT NULL
              AND TRIM(schedule_expr) <> ''
              AND (wf_schedule_id IS NULL OR TRIM(wf_schedule_id) = '')
            ORDER BY id ASC
            """,
            (self.user_id,),
        ).rows
        return [JobRow(**dict(row)) for row in rows]
```
3. `pipeline.py`: Update `_select_sources_for_scope(db, scope, *, watchlist_id=None, include_paused=False)` to pass `watchlist_id=watchlist_id if scope.get("all_watchlist_sources") else None` into `db.sources_for_run(...)`; thread `job.watchlist_id` through `_resolve_job_sources` in `run_watchlist_job`.
4. `watchlists.py`:
   - `_scope_has_selection(scope)`: return `True` if `bool(scope.get("all_watchlist_sources"))`.
   - In `create_job` and `update_job`: if `scope.get("all_watchlist_sources")` and resolved `watchlist_id is None`, raise `422` (`detail="all_watchlist_sources_requires_watchlist_id"`).
   - In `preview_job`: pass `watchlist_id=job.watchlist_id` into `_select_sources_for_scope`.
   - In `apply_starter_list` (line ~3542): set `scope_json=json.dumps({"all_watchlist_sources": True})`.
   - Normalize `tenant_id = str(getattr(current_user, "tenant_id", None) or "default")` in `_register_watchlist_job_schedule`, `update_job`, and `restore_job`.
5. `workflows_scheduler.py`:
   - Add `_recover_orphaned_watchlist_schedules(self)` called from `_rescan_once()` right after `await self._recover_schedule_retirements()` (only when `await self._may_submit_cron()`), outside `_scan_lock`.
   - Reuse the per-user SQLite/Postgres Watchlists DB discovery helper from `_retire_pending_schedules` with `still_leader()` checks; for each job in `db.list_orphaned_scheduled_jobs()`, call `register_watchlist_schedule(db, job, timezone=normalize_tz(job.schedule_timezone), tenant_id="default", force=True)`.

- [ ] **Step 4: Run backend scheduler & pipeline tests**

Run: `source .venv/bin/activate && python -m pytest tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py tldw_Server_API/tests/Watchlists/test_full_pipeline_integration.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py tldw_Server_API/app/core/DB_Management/Watchlists_DB.py tldw_Server_API/app/core/Watchlists/pipeline.py tldw_Server_API/app/api/v1/endpoints/watchlists.py tldw_Server_API/app/services/workflows_scheduler.py tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py
git commit -m "feat(watchlists): add all_watchlist_sources dynamic scope and orphaned schedule reconciliation (TASK-18441)"
```

---

### Task 4: Frontend API Contract, Typed Service Methods, `source-usage.ts` & `job-summaries.ts`

**Files:**
- Regenerate: `apps/packages/api-types/` (OpenAPI contract paths)
- Modify: `apps/packages/ui/src/types/watchlists.ts`
- Modify: `apps/packages/ui/src/services/watchlists.ts`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/source-usage.ts`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/JobsTab/job-summaries.ts`
- Test: `apps/packages/ui/src/services/__tests__/watchlists-items-delete.test.ts`
- Test: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/__tests__/source-usage.test.ts`

**Interfaces:**
- Consumes: Task 2 & Task 3 OpenAPI endpoints.
- Produces:
  - `deleteScrapedItem(itemId: number): Promise<ScrapedItemDeleteResponse>`
  - `batchDeleteScrapedItems(payload: ScrapedItemBatchDeleteRequest): Promise<ScrapedItemBatchDeleteResponse>`
  - `restoreScrapedItems(itemIds: number[]): Promise<ScrapedItemRestoreResponse>`
  - `checkWatchlistSourcesNow(sourceIdsOrOptions, options?)` supporting `{ all_watchlist_sources: true, watchlist_id }`
  - `findScheduledSourceUsage(jobs, source): SourceUsage[]` & `mapScheduledSourceUsage(jobs, feeds)`

- [ ] **Step 1: Regenerate `@tldw/api-types` and write failing service + helper tests**

Run OpenAPI generation (check `apps/packages/api-types/scripts/generate-api-types.mjs` for offline/OpenAPI-dump flag if needed):
```bash
npm --prefix apps/tldw-frontend run generate:api-types
```

Create `apps/packages/ui/src/services/__tests__/watchlists-items-delete.test.ts`:
```ts
import { beforeEach, describe, expect, it, vi } from "vitest"
import {
  batchDeleteScrapedItems,
  checkWatchlistSourcesNow,
  deleteScrapedItem,
  restoreScrapedItems
} from "../watchlists"

const bgRequestMock = vi.fn()
vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => bgRequestMock(...args),
  bgUpload: vi.fn()
}))

describe("watchlists item delete/restore and watchlist-wide check-now services", () => {
  beforeEach(() => bgRequestMock.mockReset())

  it("calls DELETE /api/v1/watchlists/items/{id}", async () => {
    bgRequestMock.mockResolvedValueOnce({ success: true, item_id: 7, deleted_ids: [7], deleted_count: 1, restore_window_seconds: 10, restore_expires_at: "2026-12-28T00:00:10Z" })
    const res = await deleteScrapedItem(7)
    expect(bgRequestMock).toHaveBeenCalledWith({ path: "/api/v1/watchlists/items/7", method: "DELETE" })
    expect(res.deleted_count).toBe(1)
  })

  it("calls POST /api/v1/watchlists/items/batch-delete and /restore", async () => {
    bgRequestMock.mockResolvedValueOnce({ dry_run: true, matched: 5, deletable: 4, deleted_count: 0, skipped_queued_count: 1, deleted_ids: [], capped: false, limit: 5000 })
    const preview = await batchDeleteScrapedItems({ watchlist_id: 3, scope: { older_than_days: 30, include_noise: false }, exclude_queued: true, dry_run: true })
    expect(preview.deletable).toBe(4)

    bgRequestMock.mockResolvedValueOnce({ restored_count: 2, restored_ids: [1, 2], expired_ids: [] })
    const restored = await restoreScrapedItems([1, 2])
    expect(bgRequestMock).toHaveBeenLastCalledWith({
      path: "/api/v1/watchlists/items/restore",
      method: "POST",
      body: { item_ids: [1, 2] }
    })
    expect(restored.restored_count).toBe(2)
  })

  it("supports watchlist-wide checkWatchlistSourcesNow", async () => {
    bgRequestMock.mockResolvedValueOnce({ items: [], total: 4, success: 4, failed: 0, ingested: 2, truncated: false })
    const res = await checkWatchlistSourcesNow([], { watchlist_id: 9, all_watchlist_sources: true })
    expect(bgRequestMock).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/sources/check-now",
      method: "POST",
      body: { watchlist_id: 9, all_watchlist_sources: true }
    })
    expect(res.ingested).toBe(2)
  })
})
```

Create `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/__tests__/source-usage.test.ts`:
```ts
import { describe, expect, it } from "vitest"
import { findActiveSourceUsage, findScheduledSourceUsage } from "../source-usage"

describe("source-usage with all_watchlist_sources and schedules", () => {
  it("recognizes all_watchlist_sources and distinguishes scheduled vs manual monitors", () => {
    const jobs = [
      { id: 1, name: "Manual All", active: true, schedule_expr: null, scope: { all_watchlist_sources: true } },
      { id: 2, name: "Daily All", active: true, schedule_expr: "0 9 * * *", scope: { all_watchlist_sources: true } },
      { id: 3, name: "Paused", active: false, schedule_expr: "0 9 * * *", scope: { all_watchlist_sources: true } }
    ]
    expect(findActiveSourceUsage(jobs, { id: 99, group_ids: [], tags: [] }).map((j) => j.id)).toEqual([1, 2])
    expect(findScheduledSourceUsage(jobs, { id: 99, group_ids: [], tags: [] }).map((j) => j.id)).toEqual([2])
  })
})
```

- [ ] **Step 2: Run frontend tests to verify they fail**

Run: `cd apps/packages/ui && npx vitest run src/services/__tests__/watchlists-items-delete.test.ts src/components/Option/Watchlists/SourcesTab/__tests__/source-usage.test.ts`
Expected: FAIL (missing exports).

- [ ] **Step 3: Implement types, service functions, `source-usage.ts`, and `job-summaries.ts`**

1. `apps/packages/ui/src/types/watchlists.ts`:
   - Add `all_watchlist_sources?: boolean` to `JobScope`.
   - Add `older_than_days?: number` and `include_noise?: boolean` to `ScrapedItemBatchScope`.
   - Add `ingested?: number` and `truncated?: boolean` to `SourcesCheckNowResponse`.
   - Add `ScrapedItemDeleteResponse`, `ScrapedItemBatchDeleteRequest`, `ScrapedItemBatchDeleteResponse`, `ScrapedItemRestoreResponse`.
2. `apps/packages/ui/src/services/watchlists.ts`:
   - Add `deleteScrapedItem`, `batchDeleteScrapedItems`, `restoreScrapedItems` using `ClientPathRuntimeWithQuery` / typed paths.
   - Extend `checkWatchlistSourcesNow` options with `all_watchlist_sources?: boolean`: when `options?.all_watchlist_sources && options?.watchlist_id`, send `{ watchlist_id: options.watchlist_id, all_watchlist_sources: true }` without `source_ids`.
3. `source-usage.ts`:
   - Include `Boolean(scope?.all_watchlist_sources)` in `findActiveSourceUsage`.
   - Export `findScheduledSourceUsage(jobs, source)` requiring `active && Boolean(schedule_expr?.trim())` and `mapScheduledSourceUsage(jobs, feeds)`.
4. `job-summaries.ts`:
   - If `scope.all_watchlist_sources` is true, summarize scope as `"All feeds in this Watchlist"`.

- [ ] **Step 4: Run tests & OpenAPI path verification**

Run:
```bash
cd apps/packages/ui && npx vitest run src/services/__tests__/watchlists-items-delete.test.ts src/components/Option/Watchlists/SourcesTab/__tests__/source-usage.test.ts && npm run verify:openapi
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/api-types apps/packages/ui/src/types/watchlists.ts apps/packages/ui/src/services/watchlists.ts apps/packages/ui/src/components/Option/Watchlists/SourcesTab/source-usage.ts apps/packages/ui/src/components/Option/Watchlists/JobsTab/job-summaries.ts apps/packages/ui/src/services/__tests__/watchlists-items-delete.test.ts apps/packages/ui/src/components/Option/Watchlists/SourcesTab/__tests__/source-usage.test.ts
git commit -m "feat(watchlists): add typed item delete/restore services and dynamic scope helpers (TASK-18441)"
```

---

### Task 5: Frontend `Updates` Tab — `ItemsActionBar`, `ItemsCleanupModal` & Always-Visible Triage + Manual Feed Checks

**Files:**
- Create: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsActionBar.tsx` (strict TS)
- Create: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsCleanupModal.tsx` (strict TS)
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsBulkBar.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsTab.tsx`
- Test: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsActionBar.test.tsx`
- Test: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsCleanupModal.test.tsx`
- Update Test: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.batch-controls.test.tsx` & `ItemsTab.reading-layout.test.tsx`

**Interfaces:**
- Consumes: Task 4 `batchDeleteScrapedItems`, `restoreScrapedItems`, `checkWatchlistSourcesNow`, `batchUpdateScrapedItems` (with `older_than_days`).
- Produces:
  - `<ItemsActionBar />` with `watchlists-items-tools`, `watchlists-items-select-page`, `watchlists-items-check-feeds`, `watchlists-items-mark-page`, `watchlists-items-mark-all-filtered`, `watchlists-items-cleanup-menu`.
  - `<ItemsCleanupModal />` calling `dry_run: true` on open/toggle and `dry_run: false` on confirm.
  - Auto-appearing `<ItemsBulkBar />` Selection Bar when `selectedCount > 0`.

- [ ] **Step 1: Write failing component tests for `ItemsActionBar` and `ItemsCleanupModal`**

Create `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsActionBar.test.tsx`:
```tsx
import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ItemsActionBar } from "../ItemsActionBar"

const t = ((_k: string, fallback?: string) => fallback || _k) as any

describe("ItemsActionBar", () => {
  it("renders always-visible Check feeds, Mark page read, Mark all filtered read, and Clean up", () => {
    const onCheckFeeds = vi.fn()
    const onMarkPageRead = vi.fn()
    const onOpenCleanupPreset = vi.fn()
    render(
      <ItemsActionBar
        allPageItemsSelected={false}
        somePageItemsSelected={false}
        onToggleSelectPage={vi.fn()}
        selectedSourceName="All Feeds"
        singleFeedSelected={false}
        checkingFeeds={false}
        canCheckFeeds={true}
        onCheckFeeds={onCheckFeeds}
        pageUnreadCount={4}
        allFilteredUnreadEstimate={12}
        batchBusy={false}
        onMarkPageRead={onMarkPageRead}
        onMarkAllFilteredRead={vi.fn()}
        onMarkOlderThanDaysRead={vi.fn()}
        canCleanup={true}
        onOpenCleanupPreset={onOpenCleanupPreset}
        t={t}
      />
    )
    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))
    expect(onCheckFeeds).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))
    expect(onMarkPageRead).toHaveBeenCalledTimes(1)
    expect(screen.getByTestId("watchlists-items-mark-all-filtered")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-cleanup-menu")).toBeInTheDocument()
  })
})
```

Create `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsCleanupModal.test.tsx`:
```tsx
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ItemsCleanupModal } from "../ItemsCleanupModal"

const t = ((_k: string, fallback?: string, opts?: Record<string, unknown>) =>
  (fallback || _k).replace(/\{\{(\w+)\}\}/g, (_, k) => String(opts?.[k] ?? ""))
) as any

describe("ItemsCleanupModal", () => {
  it("fetches dry-run preview count and protects queued items by default", async () => {
    const onPreview = vi.fn().mockResolvedValue({
      dry_run: true,
      matched: 10,
      deletable: 8,
      deleted_count: 0,
      skipped_queued_count: 2,
      deleted_ids: [],
      capped: false,
      limit: 5000
    })
    const onConfirm = vi.fn().mockResolvedValue(undefined)

    render(
      <ItemsCleanupModal
        open={true}
        preset="older30"
        scopeLabel="All Feeds"
        onPreview={onPreview}
        onConfirm={onConfirm}
        onCancel={vi.fn()}
        t={t}
      />
    )

    await waitFor(() => expect(onPreview).toHaveBeenCalledWith({
      olderThanDays: 30,
      readOnly: false,
      excludeQueued: true
    }))
    expect(await screen.findByText(/8 updates/i)).toBeInTheDocument()
    expect(screen.getByText(/2.*queued/i)).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-confirm"))
    await waitFor(() => expect(onConfirm).toHaveBeenCalledWith({
      olderThanDays: 30,
      readOnly: false,
      excludeQueued: true
    }))
  })
})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/ItemsTab/__tests__/ItemsActionBar.test.tsx src/components/Option/Watchlists/ItemsTab/__tests__/ItemsCleanupModal.test.tsx`
Expected: FAIL (modules do not exist).

- [ ] **Step 3: Implement `ItemsActionBar.tsx`, `ItemsCleanupModal.tsx`, auto-appearing `ItemsBulkBar.tsx`, and wire into `ItemsTab.tsx`**

1. Build `ItemsActionBar.tsx` (strict TS, zero `any`):
   - Always-visible compact toolbar with `data-testid="watchlists-items-tools"` containing:
     - `Checkbox` (`watchlists-items-select-page`)
     - **Check feeds** / **Check feed** button (`watchlists-items-check-feeds`)
     - **Mark page read** button (`watchlists-items-mark-page`)
     - **Mark all filtered read** button (`watchlists-items-mark-all-filtered`)
     - **Clean up ▾** AntD `Popover`/`Dropdown` menu (`watchlists-items-cleanup-menu`) with *Mark older than 7 days read*, *Mark older than 30 days read*, divider, *Delete read items*, *Delete older than 7 days*, *Delete older than 30 days*, *Custom cleanup…*
2. Build `ItemsCleanupModal.tsx` (strict TS):
   - Supports presets `"read" | "older7" | "older30" | "custom"`.
   - Age selector (Any / 7d / 14d / 30d / 90d), `"Read items only"` checkbox, `"Keep items queued for a briefing"` checkbox (`default true`).
   - Runs `onPreview` (calling `batchDeleteScrapedItems(..., dry_run: true)`) on open & option change with AbortController/request-generation guard.
   - Displays exact preview counts (`Will delete {{count}} updates`, `{{skipped}} queued for a briefing will be kept`), disables confirm when `deletable === 0`.
3. Update `ItemsBulkBar.tsx`:
   - Remove the `<details>` accordion; render sticky Selection Bar automatically when `selectedCount > 0 || batchReviewProgress !== null || collectingAllFiltered`.
   - Add **Delete selected** (`watchlists-items-delete-selected`, `danger`) and **Clear** button; unify copy to **Mark read** / **Mark unread**.
4. Wire into `ItemsTab.tsx`:
   - Replace the top-right cache-only Refresh icon with `ItemsActionBar`'s **Check feeds** handler (reusing `check-now-utils.ts` confirmation when checking >20 active feeds; calling `checkWatchlistSourcesNow([], { watchlist_id, all_watchlist_sources: true })` or `[selectedSourceId]`; showing toast with `ingested` count; keeping `r` shortcut for cache reload).
   - Wire `ItemsCleanupModal` and `handleDeleteSelected` (confirming when `selectedCount >= 10` or any checked item is queued, passing `exclude_queued: false` for explicit checked `item_ids`).
   - Update affected assertions in `ItemsTab.batch-controls.test.tsx` & `ItemsTab.reading-layout.test.tsx`.

- [ ] **Step 4: Run `ItemsTab` Vitest suite**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/ItemsTab/__tests__/ItemsActionBar.test.tsx src/components/Option/Watchlists/ItemsTab/__tests__/ItemsCleanupModal.test.tsx src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.batch-controls.test.tsx src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.reading-layout.test.tsx --maxWorkers=1`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/components/Option/Watchlists/ItemsTab/
git commit -m "feat(watchlists): add always-visible Updates action bar, cleanup modal, and manual feed check (TASK-18441)"
```

---

### Task 6: Frontend `Updates` Tab — Inline Row Quick Actions, Reader Delete, `Delete` Shortcut, Stacked Undo & `AlertsTab` Resilience

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsListRow.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsReaderPane.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/useItemsKeyboardNav.ts`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ItemsTab.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/AlertsTab/AlertsTab.tsx`
- Modify: `apps/packages/ui/src/assets/locale/en/watchlists.json` & `apps/packages/ui/src/public/_locales/en/watchlists.json`
- Test: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsListRow.quick-actions.test.tsx`
- Update Test: `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.keyboard-shortcuts.test.tsx`

**Interfaces:**
- Consumes: Task 4 `deleteScrapedItem`, `restoreScrapedItems`, `useUndoNotification`.
- Produces: Sibling row actions (`watchlists-item-quick-toggle-read-${id}`, `watchlists-item-quick-delete-${id}`), reader `watchlists-item-delete`, `Delete` keyboard shortcut, stacked Undo toast handling `410 Gone`.

- [ ] **Step 1: Write failing tests for `ItemsListRow` sibling quick actions and `Delete` shortcut**

Create `apps/packages/ui/src/components/Option/Watchlists/ItemsTab/__tests__/ItemsListRow.quick-actions.test.tsx`:
```tsx
import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ItemsListRow } from "../ItemsListRow"

const t = ((_k: string, fallback?: string, opts?: Record<string, unknown>) =>
  (fallback || _k).replace(/\{\{(\w+)\}\}/g, (_, k) => String(opts?.[k] ?? ""))
) as any

describe("ItemsListRow quick actions", () => {
  it("fires toggle-read and delete without opening the item or nesting buttons", () => {
    const onOpenItem = vi.fn()
    const onQuickToggleRead = vi.fn()
    const onQuickDelete = vi.fn()
    const item = {
      id: 42, run_id: 1, job_id: 1, source_id: 1, title: "Headline",
      summary: "Summary", status: "ingested", reviewed: false,
      queued_for_briefing: false, created_at: "2026-12-28T00:00:00Z", tags: []
    }
    render(
      <ItemsListRow
        item={item}
        rowId="watchlists-item-row-42"
        selected={false}
        checked={false}
        isStoryMember={false}
        isStoryCollapsed={false}
        sourceLabel="Feed"
        timestampLabel="1h ago"
        descriptionRows={2}
        alertSeverity={null}
        alertSummaryLabel={null}
        severityBadgeVariant={() => "secondary"}
        onToggleStoryCollapsed={vi.fn()}
        onMarkStoryRead={vi.fn()}
        onToggleSelected={vi.fn()}
        onOpenItem={onOpenItem}
        onQuickToggleRead={onQuickToggleRead}
        onQuickDelete={onQuickDelete}
        t={t}
      />
    )
    const toggleBtn = screen.getByTestId("watchlists-item-quick-toggle-read-42")
    const deleteBtn = screen.getByTestId("watchlists-item-quick-delete-42")
    // Must not be nested inside another <button>.
    expect(toggleBtn.parentElement?.closest("button")).toBeNull()
    expect(deleteBtn.parentElement?.closest("button")).toBeNull()

    fireEvent.click(toggleBtn)
    fireEvent.click(deleteBtn)
    expect(onQuickToggleRead).toHaveBeenCalledWith(item)
    expect(onQuickDelete).toHaveBeenCalledWith(item)
    expect(onOpenItem).not.toHaveBeenCalled()
  })
})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/ItemsTab/__tests__/ItemsListRow.quick-actions.test.tsx`
Expected: FAIL (quick-action buttons not rendered).

- [ ] **Step 3: Implement sibling quick actions, reader Delete, `Delete` shortcut, stacked delete Undo, `AlertsTab` missing-item fallback, and locale strings**

1. `ItemsListRow.tsx`:
   - Add optional props `onQuickToggleRead?: (item: ScrapedItem) => void` and `onQuickDelete?: (item: ScrapedItem) => void`.
   - Render sibling action cluster inside the row `group` container *after* the `<button onClick={() => onOpenItem(item.id)}>`, visible on `opacity-100 [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100`.
2. `ItemsReaderPane.tsx`:
   - Update `"Mark as reviewed"` / `"Mark as unreviewed"` → `"Mark as read"` / `"Mark as unread"`; `"Reviewed"` badge → `"Read"`.
   - Add `onDeleteItem?: (item: ScrapedItem) => void` and a danger `menuitem` (`watchlists-item-delete`, label `"Delete update"`) inside `More actions`.
3. `useItemsKeyboardNav.ts`:
   - Add `onDeleteItem?: (item: ScrapedItem) => void`; bind `event.key === "Delete"` (NOT `Backspace`) when `selectedItem` is present and not busy.
4. `ItemsTab.tsx`:
   - Wire `useUndoNotification` for single and bulk delete Undo: clicking **Undo** calls `restoreScrapedItems(deletedIds)`, invalidates `items`, `items-counts`, `overview`, `containers`, and handles HTTP `410` with `"Undo window expired"`.
   - Advance selection to the next remaining item when the currently open item is deleted.
   - Add `Delete` button in mobile reader drawer header (`watchlists-items-mobile-reader-delete`) and document `Delete` in shortcuts modal + hint strip.
5. `AlertsTab.tsx`:
   - If jumping to/loading an alert's item returns `404`, show an inline info message (`"This update was deleted"`) instead of a generic error.
6. Update `apps/packages/ui/src/assets/locale/en/watchlists.json` and `apps/packages/ui/src/public/_locales/en/watchlists.json` with the new/unified keys.

- [ ] **Step 4: Run tests**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/ItemsTab/__tests__/ItemsListRow.quick-actions.test.tsx src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.keyboard-shortcuts.test.tsx src/components/Option/Watchlists/ItemsTab/__tests__/ItemsTab.accessibility-baseline.test.tsx --maxWorkers=1`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/components/Option/Watchlists/ItemsTab/ apps/packages/ui/src/components/Option/Watchlists/AlertsTab/AlertsTab.tsx apps/packages/ui/src/assets/locale/en/watchlists.json apps/packages/ui/src/public/_locales/en/watchlists.json
git commit -m "feat(watchlists): add inline row quick actions, reader delete, stacked undo, and Read/Unread copy (TASK-18441)"
```

---

### Task 7: Frontend `Briefing` Tab — `Update briefing now`, Direct `Edit briefing`, & `Check feeds only`

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Watchlists/OverviewTab/LatestBriefing.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/OverviewTab/OverviewTab.tsx`
- Update Test: `apps/packages/ui/src/components/Option/Watchlists/OverviewTab/__tests__/LatestBriefing.test.tsx`
- Update Test: `apps/packages/ui/src/components/Option/Watchlists/OverviewTab/__tests__/OverviewTab.alerts-health.test.tsx`

**Interfaces:**
- Consumes: Task 4 `checkWatchlistSourcesNow`, `openJobForm`.
- Produces: `LatestBriefingProps.onEditBriefing?: (jobId: number) => void`, `LatestBriefingProps.onCheckFeedsOnly?: () => void`, `LatestBriefingProps.checkingFeeds?: boolean`, test IDs `watchlists-overview-edit-briefing` and `watchlists-overview-check-feeds`.

- [ ] **Step 1: Update/add failing tests in `LatestBriefing.test.tsx` and `OverviewTab.alerts-health.test.tsx`**

Add assertions covering:
- `LatestBriefing` with a projection renders **Update briefing now** (or **Update & deliver now** when delivery rows exist) and **Edit briefing** (`watchlists-overview-edit-briefing`), calling `onEditBriefing(projection.job_id)`.
- `LatestBriefing` empty state with `emptyJobId` renders **Generate briefing now** and **Edit briefing** (`watchlists-overview-edit-briefing`).
- `LatestBriefing` `...` menu contains **Check feeds only** (`watchlists-overview-check-feeds`) and **New briefing monitor** (`watchlists-overview-setup-briefing`).
- Clicking **Check feeds only** in `OverviewTab` calls `checkWatchlistSourcesNow([], { watchlist_id, all_watchlist_sources: true })` and disables overlapping briefing run triggers while `checkingFeeds` is active.

- [ ] **Step 2: Run tests to verify new assertions fail**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/OverviewTab/__tests__/LatestBriefing.test.tsx src/components/Option/Watchlists/OverviewTab/__tests__/OverviewTab.alerts-health.test.tsx --maxWorkers=1`
Expected: FAIL.

- [ ] **Step 3: Implement `LatestBriefing.tsx` and `OverviewTab.tsx` updates**

1. `LatestBriefing.tsx`:
   - Rename primary run labels: `Run now` → **Update briefing now**, `Run & deliver now` → **Update & deliver now**, empty-state with `emptyJobId` → **Generate briefing now**.
   - Add direct **Edit briefing** button (`data-testid="watchlists-overview-edit-briefing"`) in both empty-with-job and projection states, calling `onEditBriefing(jobId)`.
   - Move **New briefing monitor** (`data-testid="watchlists-overview-setup-briefing"`) into `secondaryOperatorActions` popover when a briefing exists (keeping it inline in empty state).
   - Add **Check feeds only** (`data-testid="watchlists-overview-check-feeds"`) inside `secondaryOperatorActions`, disabled when `startingRun || !!pendingStage || checkingFeeds`.
2. `OverviewTab.tsx`:
   - Add `checkingFeeds` state + `handleCheckFeedsOnly` handler calling `checkWatchlistSourcesNow([], { watchlist_id: selectedWatchlistId, all_watchlist_sources: true })`, showing toast with `ingested` count, and invalidating `"overview"`, `"items"`, `"items-counts"`, `"sources"`.
   - Guard `handleTestLatest` when `checkingFeeds` is true.
   - Pass `onEditBriefing={handleReviewDeliverySettings}`, `onCheckFeedsOnly`, and `checkingFeeds` into `<LatestBriefing />`.

- [ ] **Step 4: Run `OverviewTab` & `LatestBriefing` tests**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/OverviewTab/__tests__/LatestBriefing.test.tsx src/components/Option/Watchlists/OverviewTab/__tests__/OverviewTab.alerts-health.test.tsx src/components/Option/Watchlists/OverviewTab/__tests__/OverviewTab.quick-setup.test.tsx --maxWorkers=1`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add apps/packages/ui/src/components/Option/Watchlists/OverviewTab/
git commit -m "feat(watchlists): clarify Briefing update, edit, and feed-check actions (TASK-18441)"
```

---

### Task 8: Frontend `Feeds`, `Monitors` & `Starter Packs` + Full Mechanical Verification

**Files:**
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SourcesTab/SourcesTab.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/JobsTab/ScopeSelector.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/JobsTab/JobFormModal.tsx`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/SetupWizard/watchlist-setup-model.ts`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/OverviewTab/pipeline-contract.ts`
- Modify: `apps/packages/ui/src/components/Option/Watchlists/StarterLists/StarterListsBrowser.tsx`
- Create/Update Tests:
  - `apps/packages/ui/src/components/Option/Watchlists/JobsTab/__tests__/ScopeSelector.all-watchlist.test.tsx`
  - Update `SourcesTab.advanced-details.test.tsx`, `StarterListsBrowser` tests, `watchlist-setup-model.test.ts`

**Interfaces:**
- Consumes: Task 4 `checkWatchlistSourcesNow`, `findScheduledSourceUsage`, `JobScope.all_watchlist_sources`, `updateWatchlistJob`.
- Produces: Top-level `watchlists-sources-check-all`, `Not scheduled` badges + `Include in monitor` / `Set up schedule` actions, `ScopeSelector` `all_watchlist_sources` mode, and Starter Pack monitor creation on unmonitored Watchlists.

- [ ] **Step 1: Write failing tests for `ScopeSelector` dynamic mode and `SourcesTab` `Check all feeds` + `Not scheduled` badge**

Create `apps/packages/ui/src/components/Option/Watchlists/JobsTab/__tests__/ScopeSelector.all-watchlist.test.tsx`:
```tsx
import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ScopeSelector } from "../ScopeSelector"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_k: string, f?: string) => f || _k })
}))
vi.mock("../useScopeSources", () => ({
  useScopeSources: () => ({
    sources: [{ id: 1, name: "Feed A", active: true, group_ids: [], tags: [] }],
    loading: false,
    isError: false
  })
}))
vi.mock("@/hooks/useWatchlistsQuery", () => ({
  useWatchlistsQuery: () => ({ data: { items: [] }, isLoading: false, isError: false })
}))

describe("ScopeSelector all_watchlist_sources mode", () => {
  it("selects all_watchlist_sources cleanly", () => {
    const onChange = vi.fn()
    render(<ScopeSelector value={{}} onChange={onChange} watchlistId={5} />)
    fireEvent.click(screen.getByTestId("watchlists-scope-mode-all"))
    expect(onChange).toHaveBeenCalledWith({ all_watchlist_sources: true })
  })
})
```
Also add test cases in `SourcesTab.advanced-details.test.tsx` asserting:
- `watchlists-sources-check-all` calls `checkWatchlistSourcesNow([], { watchlist_id: 42, all_watchlist_sources: true })`.
- A feed not covered by any active scheduled monitor renders a `"Not scheduled"` badge and `Include in monitor` (or `Set up schedule`) button.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd apps/packages/ui && npx vitest run src/components/Option/Watchlists/JobsTab/__tests__/ScopeSelector.all-watchlist.test.tsx src/components/Option/Watchlists/SourcesTab/__tests__/SourcesTab.advanced-details.test.tsx --maxWorkers=1`
Expected: FAIL.

- [ ] **Step 3: Implement `SourcesTab`, `ScopeSelector`, `JobFormModal`, wizards, and `StarterListsBrowser`**

1. `ScopeSelector.tsx`:
   - Add `"all"` mode (`All feeds in this Watchlist`, `data-testid="watchlists-scope-mode-all"`) as the first option whenever `watchlistId != null`, setting `{ all_watchlist_sources: true }` and clearing explicit `sources/groups/tags` when chosen.
   - Update `resolvedScopeSummary` so `all_watchlist_sources: true` counts all loaded feeds in the Watchlist (`activeCount`, `pausedCount`, `hasAnySelection: true`).
2. `JobFormModal.tsx`:
   - Update both scope validation checks (lines ~1286 & ~1603) to accept `Boolean(scope.all_watchlist_sources)`.
   - Default new monitor scope to `{ all_watchlist_sources: true }` when `selectedWatchlistId != null`.
   - When editing an explicit-ID monitor while unmonitored feeds exist in the Watchlist, render a concise alert with a one-click button `"Switch to all feeds in this Watchlist"`.
3. `watchlist-setup-model.ts` & `pipeline-contract.ts`:
   - Emit `{ all_watchlist_sources: true }` when all Watchlist feeds are selected; keep explicit `{ sources: [...] }` when a subset is chosen.
4. `SourcesTab.tsx`:
   - Add top-level **Check all feeds** button (`watchlists-sources-check-all`) in the toolbar calling `checkWatchlistSourcesNow([], { watchlist_id: selectedWatchlistId, all_watchlist_sources: true })` (with confirmation if `serverSourcesTotal > 1`, toast with `ingested` count + *"View in Updates"* action).
   - Rename `Feed tools → Refresh` → **Reload list**.
   - Subscribe to `useWatchlistsQuery("jobs", { watchlist_id: selectedWatchlistId, page: 1, size: 200 })`, compute `scheduledUsageBySourceId = mapScheduledSourceUsage(jobs, sources)`, render a **"Not scheduled"** badge on unmonitored active feeds, and offer:
     - 1 active scheduled explicit-ID monitor → one-click **Include in monitor** (patches `scope.sources` to append `source.id`);
     - >1 active scheduled explicit-ID monitors → **Include in monitor** popover listing those monitors;
     - 0 active scheduled monitors → **Set up schedule** (opens `JobFormModal` / `PipelineWizard`).
   - Show a non-blocking follow-up hint after adding a feed when it isn't covered by a scheduled monitor.
5. `StarterListsBrowser.tsx`:
   - When applying to an existing Watchlist (`effectiveTargetMode === "current"`) that has no scheduled monitor yet, expose the *"Create daily monitor"* toggle (`create_monitor: createMonitor`, `schedule_preset`, `timezone`); if a scheduled `all_watchlist_sources` monitor already exists, display a brief note confirming the added feeds will auto-update.

- [ ] **Step 4: Run all Watchlists frontend & backend suites + mechanical CI gates**

Run:
```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Watchlists/test_items_delete_restore_db.py tldw_Server_API/tests/Watchlists/test_items_delete_and_check_now_api.py tldw_Server_API/tests/Watchlists/test_dynamic_scope_and_schedule_reconcile.py tldw_Server_API/tests/Watchlists/test_first_class_watchlists_db.py tldw_Server_API/tests/Watchlists/test_first_class_watchlists_api.py -v
python Helper_Scripts/ci/run_local_ci.py --fast
python -m bandit -r tldw_Server_API/app/core/DB_Management/Watchlists_DB.py tldw_Server_API/app/api/v1/endpoints/watchlists.py tldw_Server_API/app/api/v1/schemas/watchlists_schemas.py tldw_Server_API/app/core/Watchlists/pipeline.py tldw_Server_API/app/services/workflows_scheduler.py -f json -o /tmp/bandit_task_18441.json
cd apps/packages/ui && npm run test:watchlists:a11y && npm run test:watchlists:scale && npm run test:watchlists:typecheck && npm run verify:openapi
cd ../tldw-frontend && node scripts/check-shared-hooks.mjs && bunx tsc --project tsconfig.strict.json && node scripts/check-strict-ts-ratchet.mjs
```
Expected: All unit/component tests, lint ratchets, strict TS, OpenAPI check, and Bandit report 0 new findings.

- [ ] **Step 5: Update Backlog task `TASK-18441` and commit**

Update `TASK-18441` acceptance criteria, verification results, and final summary via `backlog-py`, then commit all Task 8 changes cleanly.
