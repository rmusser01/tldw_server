from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


def _make_db(tmp_path, *, user_id: int = 123, filename: str | None = None) -> WatchlistsDatabase:
    db_path = tmp_path / (filename or f"watchlists_items_delete_{user_id}.db")
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(db_path))
    )
    return WatchlistsDatabase(user_id=user_id, backend=backend)


def _seed_watchlist_job_source(
    db: WatchlistsDatabase,
    *,
    name: str = "Triage",
    source_url: str | None = None,
):
    watchlist = db.create_watchlist(name=name, domain="news")
    source = db.create_source(
        name=f"{name} Feed",
        url=source_url or f"https://example.com/{name.lower().replace(' ', '-')}/rss.xml",
        source_type="rss",
        active=True,
        tags=["news"],
        watchlist_id=int(watchlist.id),
    )
    job = db.create_job(
        name=f"{name} Monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(source.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=json.dumps({}),
        output_prefs_json=json.dumps({}),
        job_filters_json=None,
        watchlist_id=int(watchlist.id),
    )
    return watchlist, source, job


def _record_item(
    db: WatchlistsDatabase,
    *,
    run_id: int,
    job_id: int,
    source_id: int,
    url: str | None,
    title: str,
    status: str = "ingested",
    published_at: str | None = None,
    reviewed: bool = False,
    queued_for_briefing: bool = False,
):
    item = db.record_scraped_item(
        run_id=int(run_id),
        job_id=int(job_id),
        source_id=int(source_id),
        media_id=None,
        media_uuid=None,
        url=url,
        title=title,
        summary=f"{title} summary",
        content=f"{title} content",
        published_at=published_at,
        tags=["news"],
        status=status,
    )
    if reviewed or queued_for_briefing:
        item = db.update_item_flags(
            int(item.id),
            reviewed=True if reviewed else None,
            queued_for_briefing=True if queued_for_briefing else None,
        )
    return item


def test_soft_delete_hides_item_siblings_and_preserves_seen_items(tmp_path) -> None:
    db = _make_db(tmp_path)
    wl, source, job = _seed_watchlist_job_source(db, name="Primary")
    other_wl = db.create_watchlist(name="Secondary", domain="news")
    db.add_source_to_watchlist(int(other_wl.id), int(source.id))
    other_job = db.create_job(
        name="Secondary Monitor",
        description=None,
        scope_json=json.dumps({"sources": [int(source.id)]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=json.dumps({}),
        output_prefs_json=json.dumps({}),
        job_filters_json=None,
        watchlist_id=int(other_wl.id),
    )

    shared_url = "https://example.com/primary/story-1"
    db.mark_seen_item(int(source.id), shared_url)

    run1 = db.create_run(int(job.id), status="finished")
    older_sibling = _record_item(
        db,
        run_id=int(run1.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url=shared_url,
        title="Story 1 older run",
        status="error",
    )
    null_url_item = _record_item(
        db,
        run_id=int(run1.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url=None,
        title="Null URL item",
        status="ingested",
    )

    run2 = db.create_run(int(job.id), status="finished")
    newer_sibling = _record_item(
        db,
        run_id=int(run2.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url=shared_url,
        title="Story 1 ingested",
        status="ingested",
    )

    other_run = db.create_run(int(other_job.id), status="finished")
    other_wl_item = _record_item(
        db,
        run_id=int(other_run.id),
        job_id=int(other_job.id),
        source_id=int(source.id),
        url=shared_url,
        title="Story 1 in other watchlist",
        status="ingested",
    )

    result = db.soft_delete_item(int(newer_sibling.id), undo_window_seconds=30)

    assert result["item_id"] == int(newer_sibling.id)
    assert result["deleted_ids"] == sorted([int(older_sibling.id), int(newer_sibling.id)])
    assert result["deleted_count"] == 2
    assert result["restore_window_seconds"] == 30
    assert result["restore_expires_at"]

    # Dedupe invariant: source_seen_items row is never deleted.
    assert db.has_seen_item(int(source.id), shared_url) is True

    # Deleted item and its older sibling are hidden from every active read/update path.
    with pytest.raises(KeyError):
        db.get_item(int(newer_sibling.id))
    with pytest.raises(KeyError):
        db.get_item(int(older_sibling.id))
    with pytest.raises(KeyError):
        db.update_item_flags(int(newer_sibling.id), reviewed=True)

    rows, total = db.list_items(watchlist_id=int(wl.id), limit=50, offset=0)
    assert total == 1
    assert [int(r.id) for r in rows] == [int(null_url_item.id)]

    counts = db.get_item_smart_counts(watchlist_id=int(wl.id))
    assert counts["all"] == 1
    assert counts["unread"] == 1

    overview = db.get_overview_summary(watchlist_id=int(wl.id))
    assert overview["items"]["unread"] == 1

    summaries = db.get_watchlist_summaries([int(wl.id), int(other_wl.id)])
    assert summaries[int(wl.id)]["unread"] == 1
    assert summaries[int(other_wl.id)]["unread"] == 1

    # Sibling in another watchlist remains live.
    assert db.get_item(int(other_wl_item.id)).id == int(other_wl_item.id)

    # Restore brings both siblings back cleanly.
    restored = db.restore_deleted_items(result["deleted_ids"])
    assert restored == {
        "restored_count": 2,
        "restored_ids": sorted([int(older_sibling.id), int(newer_sibling.id)]),
        "expired_ids": [],
        "unknown_ids": [],
    }
    assert db.get_item(int(newer_sibling.id)).id == int(newer_sibling.id)
    assert db.get_item(int(older_sibling.id)).id == int(older_sibling.id)

    rows_after, total_after = db.list_items(watchlist_id=int(wl.id), limit=50, offset=0)
    assert total_after == 2
    assert {int(r.id) for r in rows_after} == {int(newer_sibling.id), int(null_url_item.id)}
    assert db.get_item_smart_counts(watchlist_id=int(wl.id))["unread"] == 2
    assert db.get_overview_summary(watchlist_id=int(wl.id))["items"]["unread"] == 2
    assert db.get_watchlist_summaries([int(wl.id)])[int(wl.id)]["unread"] == 2


def test_batch_delete_respects_older_than_days_published_at_and_sibling_queued_protection(tmp_path) -> None:
    db = _make_db(tmp_path)
    wl, source, job = _seed_watchlist_job_source(db, name="Cleanup")
    run1 = db.create_run(int(job.id), status="finished")
    run2 = db.create_run(int(job.id), status="finished")

    now = datetime.now(timezone.utc)
    old_pub = (now - timedelta(days=45)).isoformat()
    fresh_pub = (now - timedelta(days=2)).isoformat()

    # Old published_at (even though created_at is today), eligible for deletion.
    eligible_item = _record_item(
        db,
        run_id=int(run1.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/cleanup/old-eligible",
        title="Old eligible",
        status="ingested",
        published_at=old_pub,
    )
    # Old published_at with hidden filtered noise row — excluded when include_noise=False.
    noise_item = _record_item(
        db,
        run_id=int(run1.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/cleanup/old-noise",
        title="Old filtered noise",
        status="filtered",
        published_at=old_pub,
    )
    # Recent published_at — must NOT match older_than_days=30.
    recent_item = _record_item(
        db,
        run_id=int(run1.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/cleanup/recent",
        title="Recent article",
        status="ingested",
        published_at=fresh_pub,
    )
    # Article whose OLDER sibling is queued_for_briefing=1 while newer listed row is not.
    protected_url = "https://example.com/cleanup/old-queued-sibling"
    queued_sibling = _record_item(
        db,
        run_id=int(run1.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url=protected_url,
        title="Old queued sibling",
        status="error",
        published_at=old_pub,
        queued_for_briefing=True,
    )
    newer_listed_for_protected = _record_item(
        db,
        run_id=int(run2.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url=protected_url,
        title="Newer unqueued row for queued sibling",
        status="ingested",
        published_at=old_pub,
        queued_for_briefing=False,
    )

    with pytest.raises(ValueError, match="invalid_older_than_days"):
        db.list_items(watchlist_id=int(wl.id), older_than_days=0)
    with pytest.raises(ValueError, match="invalid_older_than_days"):
        db.list_items(watchlist_id=int(wl.id), older_than_days=3651)

    dry = db.batch_delete_items(
        watchlist_id=int(wl.id),
        scope={"older_than_days": 30, "include_noise": False},
        exclude_queued=True,
        dry_run=True,
    )
    assert dry == {
        "dry_run": True,
        "matched": 2,
        "deletable": 1,
        "deleted_count": 0,
        "skipped_queued_count": 1,
        "deleted_ids": [],
        "capped": False,
        "limit": 5000,
        "restore_window_seconds": None,
        "restore_expires_at": None,
    }
    # Dry run mutates nothing.
    assert db.get_item(int(eligible_item.id)).id == int(eligible_item.id)

    deleted = db.batch_delete_items(
        watchlist_id=int(wl.id),
        scope={"older_than_days": 30, "include_noise": False},
        exclude_queued=True,
        dry_run=False,
        undo_window_seconds=15,
    )
    assert deleted["dry_run"] is False
    assert deleted["matched"] == 2
    assert deleted["deletable"] == 1
    assert deleted["deleted_count"] == 1
    assert deleted["skipped_queued_count"] == 1
    assert deleted["deleted_ids"] == [int(eligible_item.id)]
    assert deleted["capped"] is False
    assert deleted["limit"] == 5000
    assert deleted["restore_window_seconds"] == 15
    assert deleted["restore_expires_at"]

    with pytest.raises(KeyError):
        db.get_item(int(eligible_item.id))
    assert db.get_item(int(noise_item.id)).id == int(noise_item.id)
    assert db.get_item(int(recent_item.id)).id == int(recent_item.id)
    assert db.get_item(int(queued_sibling.id)).id == int(queued_sibling.id)
    assert db.get_item(int(newer_listed_for_protected.id)).id == int(newer_listed_for_protected.id)


def test_batch_delete_and_restore_over_1000_ids_on_sqlite_and_expiry_purge(tmp_path) -> None:
    db = _make_db(tmp_path, user_id=123, filename="shared_bulk.db")
    other_db = _make_db(tmp_path, user_id=999, filename="shared_bulk.db")
    wl, source, job = _seed_watchlist_job_source(db, name="Bulk")
    other_wl, other_source, other_job = _seed_watchlist_job_source(other_db, name="OtherBulk")
    run = db.create_run(int(job.id), status="finished")
    other_run = other_db.create_run(int(other_job.id), status="finished")

    total_items = 1050
    item_ids: list[int] = []
    for idx in range(total_items):
        item = _record_item(
            db,
            run_id=int(run.id),
            job_id=int(job.id),
            source_id=int(source.id),
            url=f"https://example.com/bulk/story-{idx}",
            title=f"Bulk story {idx}",
            status="ingested",
        )
        item_ids.append(int(item.id))

    other_expired = _record_item(
        other_db,
        run_id=int(other_run.id),
        job_id=int(other_job.id),
        source_id=int(other_source.id),
        url="https://example.com/other/expired",
        title="Other user expired",
    )
    other_db.soft_delete_item(int(other_expired.id), undo_window_seconds=10)
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    other_db.backend.execute(
        "UPDATE scraped_items SET restore_expires_at = ? WHERE id = ?",
        (past_iso, int(other_expired.id)),
    )

    # get_items_by_ids also handles >999 IDs on SQLite via _json_id_subquery.
    assert len(db.get_items_by_ids(item_ids)) == total_items

    deleted = db.batch_delete_items(
        watchlist_id=int(wl.id),
        item_ids=item_ids,
        dry_run=False,
        limit=5000,
        undo_window_seconds=60,
    )
    assert deleted["deleted_count"] == total_items
    assert len(deleted["deleted_ids"]) == total_items
    assert db.list_items(watchlist_id=int(wl.id), limit=50, offset=0)[1] == 0

    # Mark two items expired before restoring all IDs plus one unknown ID.
    expired_ids = [item_ids[0], item_ids[1]]
    db.backend.execute(
        "UPDATE scraped_items SET restore_expires_at = ? WHERE id IN (?, ?)",
        (past_iso, expired_ids[0], expired_ids[1]),
    )
    restored = db.restore_deleted_items(item_ids + [999999999])
    assert restored["restored_count"] == total_items - 2
    assert len(restored["restored_ids"]) == total_items - 2
    assert restored["expired_ids"] == expired_ids
    assert restored["unknown_ids"] == [999999999]

    # Lazy hard purge triggered by a subsequent item delete removes only this user's expired rows.
    sentinel = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/bulk/sentinel",
        title="Bulk purge sentinel",
        status="ingested",
    )
    db.soft_delete_item(int(sentinel.id), undo_window_seconds=60)
    remaining_expired = db.backend.execute(
        "SELECT id FROM scraped_items WHERE id IN (?, ?)",
        (expired_ids[0], expired_ids[1]),
    ).rows
    assert remaining_expired == []
    assert db.list_items(watchlist_id=int(wl.id), limit=50, offset=0)[1] == total_items - 2
    other_still_present = other_db.backend.execute(
        "SELECT id FROM scraped_items WHERE id = ?",
        (int(other_expired.id),),
    ).rows
    assert len(other_still_present) == 1


def test_legacy_scraped_items_migration_adds_deleted_columns_and_index(tmp_path) -> None:
    db_path = tmp_path / "legacy_watchlists.db"
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(db_path))
    )
    backend.execute(
        """
        CREATE TABLE scraped_items (
            id INTEGER PRIMARY KEY,
            run_id INTEGER NOT NULL,
            job_id INTEGER NOT NULL,
            source_id INTEGER NOT NULL,
            media_id INTEGER,
            media_uuid TEXT,
            url TEXT,
            title TEXT,
            summary TEXT,
            content TEXT,
            published_at TEXT,
            tags_json TEXT,
            status TEXT NOT NULL,
            reviewed INTEGER NOT NULL DEFAULT 0,
            queued_for_briefing INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )

    db = WatchlistsDatabase(user_id=123, backend=backend)

    columns = {str(col["name"]) for col in db.backend.get_table_info("scraped_items")}
    assert {"deleted_at", "restore_expires_at"}.issubset(columns)
    index_row = db.backend.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?",
        ("idx_scraped_items_deleted",),
    ).first
    assert index_row is not None
    assert index_row["name"] == "idx_scraped_items_deleted"


def test_batch_delete_lazily_purges_expired_deleted_items(tmp_path) -> None:
    db = _make_db(tmp_path)
    wl, source, job = _seed_watchlist_job_source(db, name="LazyPurge")
    run = db.create_run(int(job.id), status="finished")
    expired = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/lazy/expired",
        title="Expired item",
    )
    victim = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/lazy/victim",
        title="Victim item",
    )
    db.soft_delete_item(int(expired.id), undo_window_seconds=10)
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    db.backend.execute(
        "UPDATE scraped_items SET restore_expires_at = ? WHERE id = ?",
        (past_iso, int(expired.id)),
    )

    db.batch_delete_items(
        watchlist_id=int(wl.id),
        item_ids=[int(victim.id)],
        dry_run=False,
        undo_window_seconds=30,
    )
    remaining = db.backend.execute(
        "SELECT id FROM scraped_items WHERE id = ?",
        (int(expired.id),),
    ).rows
    assert remaining == []


def test_batch_update_supports_older_than_days_and_include_noise(tmp_path) -> None:
    db = _make_db(tmp_path)
    wl, source, job = _seed_watchlist_job_source(db, name="BatchUpdate")
    run = db.create_run(int(job.id), status="finished")

    now = datetime.now(timezone.utc)
    old_pub = (now - timedelta(days=40)).isoformat()
    fresh_pub = (now - timedelta(days=3)).isoformat()

    old_ingested = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/update/old-ingested",
        title="Old ingested",
        status="ingested",
        published_at=old_pub,
    )
    old_noise = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/update/old-noise",
        title="Old noise",
        status="filtered",
        published_at=old_pub,
    )
    fresh_ingested = _record_item(
        db,
        run_id=int(run.id),
        job_id=int(job.id),
        source_id=int(source.id),
        url="https://example.com/update/fresh-ingested",
        title="Fresh ingested",
        status="ingested",
        published_at=fresh_pub,
    )

    result = db.batch_update_items(
        watchlist_id=int(wl.id),
        scope={"older_than_days": 30, "include_noise": False},
        reviewed=True,
    )
    assert result["matched"] == 1
    assert result["changed"] == 1
    assert result["changed_ids"] == [int(old_ingested.id)]
    assert bool(db.get_item(int(old_ingested.id)).reviewed) is True
    assert bool(db.get_item(int(old_noise.id)).reviewed) is False
    assert bool(db.get_item(int(fresh_ingested.id)).reviewed) is False
