"""Regression coverage for durable reader identities and resumable cutover."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Any
from uuid import UUID

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import (
    JobRow,
    ScrapedItemRow,
    SourceRow,
    WatchlistsDatabase,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path: Path) -> WatchlistsDatabase:
    """Use a fresh database, with SQLite's normal rowid reuse enabled."""
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "reader.db"))
    )
    return WatchlistsDatabase(user_id=124, backend=backend)


def _source(db: WatchlistsDatabase, name: str) -> SourceRow:
    """Create a feed in its own Watchlist."""
    return db.create_source(
        name=name,
        url=f"https://example.org/{name}.xml",
        source_type="rss",
        watchlist_id=db.create_watchlist(name=name).id,
    )


def _job(db: WatchlistsDatabase, source: SourceRow) -> JobRow:
    """Create an ordinary monitor."""
    return db.create_job(
        name="monitor",
        description=None,
        scope_json=json.dumps({"sources": [source.id]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=1,
        per_host_delay_ms=0,
        retry_policy_json=None,
        output_prefs_json=None,
        watchlist_id=db.list_source_watchlist_ids(source.id)[0],
    )


def _entry(db: WatchlistsDatabase, source: SourceRow, job: JobRow) -> ScrapedItemRow:
    """Write a successful occurrence using the legacy polling API."""
    return db.record_scraped_item(
        run_id=db.create_run(job.id, status="finished").id,
        job_id=job.id,
        source_id=source.id,
        media_id=None,
        media_uuid=None,
        url="https://example.org/article",
        title="Article",
        summary=None,
        published_at=None,
        tags=[],
        status="ingested",
    )


def _force_legacy_reuse(db: WatchlistsDatabase, resource: str, old_id: int) -> None:
    """Exercise a pre-highwater import that explicitly reuses a deleted integer key."""
    db.backend.execute("UPDATE watchlist_identity_highwater SET highest_id=? WHERE resource=?", (old_id - 1, resource))


@pytest.mark.parametrize("replace_url", [False, True])
def test_recycled_source_does_not_inherit_history(db: WatchlistsDatabase, replace_url: bool) -> None:
    """A new endpoint cannot inherit prior memberships, articles or deduplication."""
    old = _source(db, "old")
    job = _job(db, old)
    old_entry = _entry(db, old, job)
    db.mark_seen_item(old.id, "guid")
    if replace_url:
        replacement = db.update_source(old.id, {"url": "https://example.org/new.xml"})
    else:
        db.delete_source_reversible(old.id, undo_window_seconds=60)
        _force_legacy_reuse(db, "source", old.id)
        replacement = _source(db, "replacement")
    assert replacement.id == old.id
    visible = db.list_items(source_id=replacement.id)[0]
    assert old_entry.id not in {item.id for item in visible}
    visible_ids = [item.uid for item in visible]
    old_grants = db.list_watchlist_sources(job.watchlist_id, limit=10, offset=0)[0]
    assert replacement.uid != old.uid
    assert old_entry.uid not in visible_ids
    assert old_grants == []
    assert not db.has_seen_item(replacement.id, "guid")
    assert json.loads(db.get_job(job.id).scope_json)["sources"] == []
    if not replace_url:
        with pytest.raises(ValueError):
            db.restore_source(old.id)
        assert db.get_source(replacement.id).uid == replacement.uid


def test_recycled_monitor_does_not_inherit_history(db: WatchlistsDatabase) -> None:
    """The monitor's API ID alone cannot prove run ownership."""
    source = _source(db, "feed")
    old = _job(db, source)
    old_entry = _entry(db, source, old)
    db.delete_job_reversible(old.id, undo_window_seconds=60)
    _force_legacy_reuse(db, "job", old.id)
    replacement = _job(db, source)
    assert replacement.id == old.id
    assert db.list_runs_for_job(replacement.id, 10, 0)[1] == 0
    assert db.list_items(job_id=replacement.id)[1] == 0
    assert replacement.uid != old.uid
    with pytest.raises(KeyError):
        db.get_run(old_entry.run_id)
    with pytest.raises(ValueError):
        db.restore_job(old.id)


@pytest.mark.asyncio
async def test_job_restore_conflict_is_409(db: WatchlistsDatabase) -> None:
    """A tombstone cannot overwrite the replacement monitor through the API."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.watchlists import restore_job
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    source = _source(db, "feed")
    old = _job(db, source)
    db.delete_job_reversible(old.id, undo_window_seconds=60)
    _force_legacy_reuse(db, "job", old.id)
    replacement = _job(db, source)
    user = User(id=int(db.user_id), username="reader", email=None, is_active=True)
    with pytest.raises(HTTPException) as conflict:
        await restore_job(job_id=old.id, current_user=user, db=db)
    assert conflict.value.status_code == 409
    assert db.get_job(old.id).uid == replacement.uid


def test_recycled_group_and_verified_restore(db: WatchlistsDatabase) -> None:
    """Undo recovers verified memberships only and retains personal choices."""
    source = _source(db, "feed")
    other = _source(db, "other")
    group = db.create_group("old", None, None)
    for feed in (source, other):
        db.set_source_groups(feed.id, [group.id])
    job = _job(db, source)
    db.create_websub_subscription(
        source_id=source.id,
        hub_url="https://example.org/hub",
        topic_url=source.url,
        callback_token=source.uid,
        secret=job.uid,
    )
    pending = db.create_run(job.id)
    db.set_job_schedule_id(job.id, "obsolete-schedule")
    item = _entry(db, source, job)
    db.update_item_flags(item.id, reviewed=True, queued_for_briefing=True)
    db.delete_job_reversible(job.id, undo_window_seconds=60)
    db.delete_source_reversible(source.id, undo_window_seconds=60)
    db.delete_group(group.id)
    replacement = db.create_group("new", None, None)
    assert replacement.id == group.id
    assert db.list_sources_by_group_ids([replacement.id]) == []
    assert replacement.uid != group.uid
    assert db.restore_source(source.id).uid == source.uid
    assert db.get_source_group_ids(source.id) == []
    assert db.list_source_watchlist_ids(source.id) == [job.watchlist_id]
    restored_job = db.restore_job(job.id)
    assert restored_job.uid == job.uid and restored_job.wf_schedule_id is None
    assert db.get_run(pending.id).status == "cancelled"
    assert db.get_websub_subscription_for_source(source.id) is None
    restored = db.get_item(item.id)
    assert restored.uid == item.uid
    assert restored.reviewed and restored.queued_for_briefing
    retired = db.backend.execute(
        "SELECT target_uid FROM reader_invalidations WHERE user_id = ? AND invalidated_seq > ?",
        (db.user_id, item.arrival_seq),
    ).rows
    assert {row["target_uid"] for row in retired} == {group.uid, job.uid, source.uid}


def test_undo_job_drops_recycled_selectors(db: WatchlistsDatabase) -> None:
    """A deleted job cannot subscribe an unrelated replacement on undo."""
    old = _source(db, "old")
    job = _job(db, old)
    group = db.create_group("old", None, None)
    scope = {"sources": [old.id], "groups": [group.id], "tags": ["keep"]}
    db.update_job(job.id, {"scope_json": json.dumps(scope)})
    db.delete_job_reversible(job.id, undo_window_seconds=60)
    db.delete_group(group.id)
    db.delete_source(old.id)
    _force_legacy_reuse(db, "source", old.id)
    assert _source(db, "replacement").id == old.id
    assert db.create_group("replacement", None, None).id == group.id
    restored = db.restore_job(job.id)
    assert json.loads(restored.scope_json) == {"sources": [], "groups": [], "tags": ["keep"]}


def test_reader_owner_gate_and_nullable_push(db: WatchlistsDatabase) -> None:
    """Readiness is per owner and a push needs no fabricated monitor or run."""
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import ScrapedItem
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import (
        backfill_reader,
        reader_ready,
    )

    other = WatchlistsDatabase("other", backend=db.backend)
    source = _source(db, "push")
    values = {
        "run_id": None,
        "job_id": None,
        "source_id": source.id,
        "media_id": None,
        "media_uuid": None,
        "url": "https://example.org/push",
        "title": "Push",
        "summary": None,
        "published_at": None,
        "tags": [],
        "status": "ingested",
    }
    with pytest.raises(RuntimeError, match="reader_not_ready"):
        db.record_scraped_item(**values)
    assert backfill_reader(db, limit=1) == 0
    assert reader_ready(db) and not reader_ready(other)
    item = db.record_scraped_item(**values)
    assert item.monitor_uid is None and item.source_uid == source.uid
    dto = ScrapedItem.model_validate({**vars(item), "tags": item.tags()})
    assert dto.run_id is None and dto.job_id is None
    assert db.list_items()[0] == [item]
    assert db.update_item_flags(item.id, status="ignored").ingestion_outcome == "ingested"
    assert not other.get_items_by_ids([item.id])
    with pytest.raises(KeyError):
        other.update_item_flags(item.id, reviewed=True)
    assert not db.get_item(item.id).reviewed


def test_legacy_orphan_cannot_attach_to_a_replacement(db: WatchlistsDatabase) -> None:
    """Mismatched owner or source lifetime leaves a retained, unresolved history row."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader

    source = _source(db, "original")
    other = WatchlistsDatabase("other", backend=db.backend)
    foreign = _source(other, "foreign")
    job = _job(db, source)
    run = db.create_run(job.id)
    for entry_source in (source, foreign):
        db.backend.execute(
            """INSERT INTO scraped_items (source_id, run_id, job_id, status, created_at)
               VALUES (?, ?, ?, 'ingested', ?)""",
            (entry_source.id, run.id, job.id, datetime.now(timezone.utc).isoformat()),
        )
    db.update_source(source.id, {"url": "https://example.org/another.xml"})
    assert backfill_reader(other, limit=10) == 0
    assert backfill_reader(db, limit=10) == 2
    assert db.list_items()[1] == other.list_items()[1] == 0
    unresolved = db.backend.execute(
        """SELECT COUNT(*) FROM scraped_items WHERE user_id = ? AND source_uid IS NULL
           AND ingestion_outcome = 'unresolved'""",
        (db.user_id,),
    ).scalar
    assert unresolved == 2


def exercise_cutover(db: WatchlistsDatabase) -> None:
    """Run the same interrupted legacy writer scenario against both backends."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import (
        backfill_reader,
        next_reader_sequence,
        reader_ready,
    )

    source = _source(db, "migrate")
    job = _job(db, source)
    run = db.create_run(job.id, status="finished")

    def legacy_insert() -> int:
        """Use the pre-upgrade SQL shape, as a still running poller would."""
        return int(
            db.backend.execute(
                """INSERT INTO scraped_items
                   (run_id, job_id, source_id, status, reviewed, queued_for_briefing, created_at)
                   VALUES (?, ?, ?, 'ingested', 0, 1, ?) RETURNING id""",
                (run.id, job.id, source.id, datetime.now(timezone.utc).isoformat()),
            ).scalar
        )

    first, second, third = legacy_insert(), legacy_insert(), legacy_insert()
    assert backfill_reader(db, limit=2) == 2
    assert not reader_ready(db)
    with pytest.raises(RuntimeError, match="reader_not_ready"), db.transaction() as conn:
        next_reader_sequence(db, conn)
    before = db.get_item(first)
    db = WatchlistsDatabase(db.user_id, backend=db.backend)
    db.backend.execute(
        "UPDATE scraped_items SET is_read=0, read_version=4, read_origin='manual' WHERE id=?",
        (second,),
    )
    db.backend.execute("UPDATE scraped_items SET reviewed = 1 WHERE id IN (?, ?)", (first, second))
    late = legacy_insert()
    db.update_item_flags(late, reviewed=True)
    assert db.get_item(late).reviewed
    assert backfill_reader(db, limit=1) == 1
    db = WatchlistsDatabase(db.user_id, backend=db.backend)
    for _ in range(5):
        if not backfill_reader(db, limit=2):
            break
    assert reader_ready(db)
    assert backfill_reader(db, limit=1) == 0
    migrated = db.get_item(first)
    assert migrated.uid == before.uid
    assert migrated.arrival_seq == before.arrival_seq
    assert migrated.reviewed and migrated.is_read
    assert migrated.source_uid == source.uid and migrated.monitor_uid == job.uid
    assert migrated.ingestion_outcome == "ingested"
    manual = db.get_item(second)
    assert not manual.is_read and manual.read_version == 4 and manual.reviewed
    assert not db.get_item(third).is_read
    assert db.get_item(late).is_read
    rows, total = db.list_items(source_id=source.id)
    assert total == len({UUID(row.uid) for row in rows}) == 4
    assert len({row.arrival_seq for row in rows}) == 4
    assert all(row.queued_for_briefing for row in rows)
    db.update_item_flags(third, reviewed=True)
    assert backfill_reader(db, limit=1) == 0
    assert not db.get_item(third).is_read
    with db.transaction() as conn:
        assert next_reader_sequence(db, conn) > max(row.arrival_seq for row in rows)


def test_cutover_replays_late_insert_and_legacy_review(db: WatchlistsDatabase) -> None:
    """A write behind the backfill cursor must survive restart and cutover."""
    exercise_cutover(db)


def test_sqlite_rebuild_preserves_existing_rows_and_indexes(tmp_path: Path) -> None:
    """A legacy table with mandatory run and job columns is rebuilt only once."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import (
        backfill_reader,
        ensure_reader_schema,
    )

    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "legacy.db"))
    )
    backend.create_tables("""
        CREATE TABLE sources (id INTEGER PRIMARY KEY, user_id TEXT, url TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE scrape_jobs (id INTEGER PRIMARY KEY, user_id TEXT, created_at TEXT, watchlist_id INTEGER);
        CREATE TABLE scrape_runs (id INTEGER PRIMARY KEY, job_id INTEGER, started_at TEXT, status TEXT);
        INSERT INTO sources VALUES(1, '124', 'https://example.org/legacy', '2019-01-01', '2019-01-01');
        CREATE TABLE groups (id INTEGER PRIMARY KEY, user_id TEXT, name TEXT);
        CREATE TABLE source_groups (source_id INTEGER, group_id INTEGER, UNIQUE (source_id, group_id));
        INSERT INTO groups VALUES(1, '124', 'original');
        INSERT INTO source_groups VALUES(1, 1);
        DELETE FROM groups WHERE id = 1;
        INSERT INTO groups VALUES(1, '124', 'new');
        INSERT INTO scrape_jobs VALUES(3, '124', '2019-01-02', NULL);
        INSERT INTO scrape_runs VALUES(7, 3, '2019-01-03', 'succeeded');
        CREATE TABLE scraped_items (
            id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, job_id INTEGER NOT NULL,
            source_id INTEGER NOT NULL, status TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0,
            queued_for_briefing INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
        );
        CREATE INDEX idx_legacy_custom ON scraped_items(status, reviewed);
        INSERT INTO scraped_items VALUES(17, 7, 3, 1, 'reviewed', 1, 1, '2020-01-01');
        INSERT INTO scraped_items VALUES(18, 7, 3, 1, 'filtered', 1, 0, '2020-01-02');
        ALTER TABLE scraped_items ADD COLUMN media_id INTEGER;
        ALTER TABLE scraped_items ADD COLUMN url TEXT;
        ALTER TABLE scrape_jobs ADD COLUMN scope_json TEXT;
        ALTER TABLE sources ADD COLUMN status TEXT;
        ALTER TABLE sources ADD COLUMN active INTEGER;
        ALTER TABLE sources ADD COLUMN consec_errors INTEGER;
        CREATE TABLE scrape_run_items (run_id INTEGER, media_id INTEGER, source_id INTEGER);
        INSERT INTO scrape_run_items VALUES(7, 71, 1);
        UPDATE scraped_items SET status='ingested', media_id=71 WHERE id=18;
        UPDATE sources SET url='https://example.org/replacement', updated_at='2020-02-01' WHERE id=1;
        """)
    db = WatchlistsDatabase(124, backend=backend)
    assert backfill_reader(db, limit=1) == 1
    db = WatchlistsDatabase(124, backend=backend)
    assert backfill_reader(db, limit=1) == 1
    ensure_reader_schema(backend)
    assert backfill_reader(db, limit=1) == 0
    columns = {col["name"]: col["nullable"] for col in backend.get_table_info("scraped_items")}
    assert columns["run_id"] and columns["job_id"]
    assert backend.execute("SELECT COUNT(*) FROM scraped_items").scalar == 2
    row = backend.execute("SELECT * FROM scraped_items WHERE id=17").first
    assert row["reviewed"] == row["queued_for_briefing"] == 1
    assert row["ingestion_outcome"] == "unresolved" and row["is_read"]
    verified = backend.execute("SELECT * FROM scraped_items WHERE id=18").first
    assert verified["user_id"] == "124" and verified["ingestion_outcome"] == "unresolved"
    assert verified["source_uid"] is None
    assert backend.execute("SELECT COUNT(*) FROM source_groups").scalar == 1
    assert backend.execute("SELECT COUNT(*) FROM reader_source_groups").scalar == 0
    assert backend.execute("SELECT COUNT(*) FROM reader_items").scalar == 0
    assert verified["monitor_uid"] == backend.execute("SELECT uid FROM scrape_jobs WHERE id=3").scalar
    assert verified["is_read"] and not verified["queued_for_briefing"]
    indexes = backend.execute("PRAGMA index_list(scraped_items)").rows
    assert {"idx_legacy_custom", "idx_scraped_items_run"} <= {idx["name"] for idx in indexes}


def test_prior_reader_upgrade_preserves_choices_and_uids(db: WatchlistsDatabase) -> None:
    """The earlier schema marker cannot skip installing the writer fence."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import ensure_reader_schema

    feed = _source(db, "upgrading")
    job = _job(db, feed)
    entry = _entry(db, feed, job)
    db.update_item_flags(entry.id, reviewed=True, queued_for_briefing=True)
    db.backend.execute("UPDATE watchlist_reader_schema SET version=1 WHERE component='watchlists'")
    db.backend.execute("DROP TABLE reader_invalidations")
    ensure_reader_schema(db.backend)
    ensure_reader_schema(db.backend)
    assert db.backend.table_exists("reader_invalidations")
    migrated = db.get_item(entry.id)
    assert migrated.uid == entry.uid and migrated.source_uid == feed.uid
    assert migrated.reviewed and migrated.queued_for_briefing


def test_collections_uid_survives_update_but_not_replacement(db: WatchlistsDatabase) -> None:
    """The Collections upgrade must leave personal fields intact."""
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

    store = CollectionsDatabase.from_backend(db.user_id, db.backend)
    values = {
        "origin": "feed",
        "url": "https://example.org/content",
        "canonical_url": None,
        "domain": None,
        "title": "Entry",
        "summary": None,
        "content_hash": None,
        "word_count": None,
        "published_at": None,
        "read_at": "2026-01-01T00:00:00Z",
        "favorite": True,
        "status": "archived",
    }
    first = store.upsert_content_item(**values)
    reopened = CollectionsDatabase.from_backend(db.user_id, db.backend)
    same = reopened.get_content_item(first.id)
    assert UUID(same.uid) == UUID(first.uid)
    assert same.read_at == first.read_at and same.favorite and same.status == "archived"
    assert reopened.upsert_content_item(**values).uid == first.uid
    reopened.delete_content_item(first.id)
    assert reopened.upsert_content_item(**values).uid != first.uid


def exercise_handoff(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Queue a legacy insert and review behind the actual final cutover lock."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader

    source = _source(db, "fence")
    job = _job(db, source)
    item = _entry(db, source, job)
    backend = db.backend
    execute = backend.execute
    started = [Event(), Event()]
    writes = [
        (
            """INSERT INTO scraped_items (run_id, job_id, source_id, status, created_at)
           VALUES (?, ?, ?, 'ingested', ?)""",
            (item.run_id, job.id, source.id, datetime.now(timezone.utc).isoformat()),
        ),
        ("UPDATE scraped_items SET reviewed=1 WHERE id=?", (item.id,)),
    ]

    def legacy_writer(which: int, lock_connection: Any) -> None:
        """A separate connection starts its write while cutover still holds the lock."""
        with backend.get_pool().connection() as independent:
            assert independent is not lock_connection
            started[which].set()
            with backend.transaction(connection=independent) as conn:
                execute(*writes[which], connection=conn)

    with ThreadPoolExecutor(max_workers=2) as workers:
        blocked = []

        def handoff(query: str, params: Any = None, connection: Any = None) -> Any:
            """Start both writers before publishing readiness."""
            if "UPDATE watchlist_reader_owners SET ready = 1" in query:
                for index in range(2):
                    blocked.append(workers.submit(legacy_writer, index, connection))
                assert all(event.wait(timeout=10) for event in started)
                assert all(not future.done() for future in blocked)
            return execute(query, params, connection=connection)

        with monkeypatch.context() as context:
            context.setattr(backend, "execute", handoff)
            assert backfill_reader(db, limit=10) == 0
        assert len(blocked) == 2
        for future in blocked:
            with pytest.raises(DatabaseError) as failure:
                future.result(timeout=10)
            if backend.backend_type == BackendType.SQLITE:
                # The SQLite backend redacts raw trigger messages.
                from tldw_Server_API.app.core.DB_Management.backends.base import ConstraintViolationError

                assert isinstance(failure.value, ConstraintViolationError)
            else:
                # PostgreSQL redacts the trigger text but preserves the SQLSTATE
                # of the explicit reader_writer_retry RAISE EXCEPTION.
                assert failure.value.sqlstate == "P0001"

    assert db.backend.execute("SELECT COUNT(*) FROM scraped_items WHERE reader_dirty = 1").scalar == 0
    assert not db.get_item(item.id).reviewed
    assert db.update_item_flags(item.id, reviewed=True).reviewed
    assert _entry(db, source, job).uid != item.uid
    assert db.list_items()[1] == 2


def test_cutover_fences_concurrent_legacy_writers(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """The coordinated writer can retry without silently losing an old write."""
    exercise_handoff(db, monkeypatch)


def test_legacy_status_override_cannot_change_outcome(db: WatchlistsDatabase) -> None:
    """Capture the initial result of concurrent old inserts before triage can edit it."""
    from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader

    source = _source(db, "initial")
    job = _job(db, source)
    run_id = db.backend.execute(
        "INSERT INTO scrape_runs(job_id,status,started_at) VALUES (?, 'running', ?) RETURNING id",
        (job.id, datetime.now(timezone.utc).isoformat()),
    ).scalar
    item_id = db.backend.execute(
        """INSERT INTO scraped_items (run_id, job_id, source_id, status, created_at)
           VALUES (?, ?, ?, 'filtered', ?) RETURNING id""",
        (run_id, job.id, source.id, datetime.now(timezone.utc).isoformat()),
    ).scalar
    db.update_item_flags(item_id, status="ingested")
    assert backfill_reader(db, limit=10) == 1
    assert db.get_item(item_id).ingestion_outcome == "filtered"


@pytest.mark.asyncio
async def test_pipeline_returns_persisted_cancellation(db: WatchlistsDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """A user cancelling during fetch owns the terminal state and timestamp."""
    from tldw_Server_API.app.core.Watchlists import pipeline

    job = _job(db, _source(db, "cancel"))
    monkeypatch.setattr(pipeline, "is_test_mode", lambda: False)
    monkeypatch.setattr(pipeline.WatchlistsDatabase, "for_user", lambda user_id: db)
    monkeypatch.setattr(pipeline.CollectionsDatabase, "for_user", lambda user_id: None)
    finished_at = "2026-12-30T01:02:03+00:00"

    async def cancel_during_fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        """Simulate the cancellation endpoint while a feed request is in flight."""
        runs, _ = db.list_runs_for_job(job.id, limit=1, offset=0)
        assert runs[0].status == "running"
        db.update_run(runs[0].id, status="cancelled", finished_at=finished_at, error_msg="cancelled_by_user")
        return {"status": 200, "items": []}

    monkeypatch.setattr(pipeline, "fetch_rss_feed", cancel_during_fetch)
    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", cancel_during_fetch)
    result = await pipeline.run_watchlist_job(int(db.user_id), job.id)
    assert result["status"] == "cancelled"
    saved = db.get_run(result["run_id"])
    assert (saved.status, saved.finished_at, saved.error_msg) == ("cancelled", finished_at, "cancelled_by_user")
    assert db.get_job(job.id).last_run_at == job.last_run_at


@pytest.mark.parametrize("action", ["update", "append", "article", "seen"])
def test_undo_never_reauthorizes_pending_run(db: WatchlistsDatabase, action: str) -> None:
    """A monitor can reclaim historical records without reauthorizing its old worker."""
    source = _source(db, "undo")
    job = _job(db, source)
    run = db.create_run(job.id, status="running")
    db.delete_job_reversible(job.id, undo_window_seconds=60)
    assert db.restore_job(job.id).uid == job.uid
    with pytest.raises(KeyError):
        if action == "update":
            db.update_run(run.id, status="succeeded")
        elif action == "append":
            db.append_run_item(run.id, 101, source.id)
        elif action == "article":
            db.record_scraped_item(
                run_id=run.id,
                job_id=job.id,
                source_id=source.id,
                media_id=None,
                media_uuid=None,
                url=None,
                title=None,
                summary=None,
                published_at=None,
                tags=[],
                status="ingested",
            )
        else:
            db.mark_seen_item(source.id, "late", source_uid=source.uid, run_id=run.id)
    assert db.get_run(run.id).status == "cancelled"
    assert not db.has_seen_item(source.id, "late")
    assert db.list_run_media_ids(run.id) == []


@pytest.mark.parametrize("restore", [False, True])
def test_stale_seen_write_after_source_change(db: WatchlistsDatabase, restore: bool) -> None:
    """A pre-deletion fetch cannot mark a replacement or a restored copy as seen."""
    source = _source(db, "original")
    job = _job(db, source)
    run = db.create_run(job.id, status="running")
    db.delete_source_reversible(source.id, undo_window_seconds=60)
    if not restore:
        _force_legacy_reuse(db, "source", source.id)
    current = db.restore_source(source.id) if restore else _source(db, "replacement")
    assert current.id == source.id
    with pytest.raises(KeyError):
        db.mark_seen_item(source.id, "late", source_uid=source.uid, run_id=run.id)
    with pytest.raises(KeyError):
        db.mark_seen_item(source.id, "late")
    assert not db.has_seen_item(current.id, "late")


def test_same_uid_foreign_monitor_never_mutates_another_run(db: WatchlistsDatabase) -> None:
    """UUID uniqueness is owner-local, so every mutation needs both owner and job."""
    other = WatchlistsDatabase("other", backend=db.backend)
    local = _job(db, _source(db, "mine"))
    foreign = _job(other, _source(other, "foreign"))
    db.backend.execute("UPDATE scrape_jobs SET uid=? WHERE id=?", (local.uid, foreign.id))
    run = other.create_run(foreign.id, status="running")
    with pytest.raises(KeyError):
        db.update_run(run.id, status="succeeded")
    assert other.get_run(run.id).status == "running"
    db.delete_job(local.id)
    assert other.get_run(run.id).status == "running"


def test_recycled_source_cannot_disclose_foreign_groups(db: WatchlistsDatabase) -> None:
    """A recycled ID does not entitle the original account to group membership."""
    old = _source(db, "mine")
    db.delete_source(old.id)
    other = WatchlistsDatabase("other", backend=db.backend)
    _force_legacy_reuse(db, "source", old.id)
    fresh = _source(other, "other")
    group = other.create_group("other", None, None)
    other.set_source_groups(fresh.id, [group.id])
    assert old.id == fresh.id
    with pytest.raises(KeyError):
        db.get_source_group_ids(old.id)
    assert db.get_source_group_ids_batch([old.id]) == {old.id: []}


def test_delivery_checkpoint_required_for_reader_activation(db: WatchlistsDatabase) -> None:
    """A partially replayed WebSub archive cannot acquire a future-only grant."""
    from tldw_Server_API.app.core.DB_Management import watchlist_reader_schema as schema

    schema.backfill_reader(db, limit=1)
    db.backend.execute("INSERT INTO reader_delivery_migration(user_id,complete) VALUES (?,0)", (db.user_id,))
    assert schema.reader_ready(db)
    assert not schema.folder_reader_ready(db)
    db.backend.execute("UPDATE reader_delivery_migration SET complete=1 WHERE user_id=?", (db.user_id,))
    assert schema.folder_reader_ready(db)


def test_alerted_item_id_is_not_reused_after_retention(db: WatchlistsDatabase) -> None:
    """An archived content alert must never be attributed to a new article."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository

    source = _source(db, "feed")
    job = _job(db, source)
    item = _entry(db, source, job)
    db.backend.execute(
        """INSERT INTO watchlist_content_alerts(
            user_id,watchlist_id,rule_id,item_id,run_id,job_id,source_id,severity,status,dedupe_key,created_at)
           VALUES(?,?,1,?,?,?,?,'high','dismissed','old','2020')""",
        (db.user_id, job.watchlist_id, item.id, item.run_id, job.id, source.id),
    )
    db.backend.execute("UPDATE scraped_items SET created_at='2000' WHERE uid=?", (item.uid,))
    with db.transaction() as conn:
        DeliveryRepository(db, conn).expire(source.uid, maximum=0, days=1)
    fresh = _entry(db, source, job)
    assert fresh.id > item.id
    assert db.get_item_alert_summaries([fresh.id]) == {}
    assert db.list_content_alerts(job.watchlist_id, status="dismissed")[1] == 1


def test_overview_unread_count_uses_reader_state(db: WatchlistsDatabase) -> None:
    """Read state and editorial review can disagree without skewing the dashboard."""
    source = _source(db, "feed")
    item = _entry(db, source, _job(db, source))
    db.backend.execute("UPDATE scraped_items SET is_read=? WHERE id=?", (True, item.id))
    assert db.get_overview_summary()["items"]["unread"] == db.list_items(is_read=False)[1] == 0
    wid = db.list_source_watchlist_ids(source.id)[0]
    assert db.get_watchlist_summaries([wid])[wid]["unread"] == 0


@pytest.mark.parametrize("edit_url", [False, True])
def test_linked_collections_feed_updates_and_deletes_its_monitor(db: WatchlistsDatabase, edit_url: bool) -> None:
    """Detaching stale selectors must not race the same transaction's linked job revision."""
    watchlist = db.create_watchlist(name="Imported")
    with db.transaction() as conn:
        source = db.create_collection_feed_source(
            name="Feed",
            url="https://example.org/original",
            source_type="rss",
            active=True,
            tags=["news"],
            watchlist_id=watchlist.id,
            connection=conn,
        )
        job = db.create_job(
            name="Linked",
            description=None,
            scope_json=json.dumps({"sources": [source.id]}),
            schedule_expr=None,
            schedule_timezone="UTC",
            active=True,
            max_concurrency=1,
            per_host_delay_ms=0,
            retry_policy_json=None,
            output_prefs_json=None,
            watchlist_id=watchlist.id,
            collections_feed=source,
            connection=conn,
        )
    assert db.list_source_watchlist_ids(source.id) == [watchlist.id]
    if edit_url:
        old_uid = source.uid
        source, job = db.update_feed_and_job(
            source.id,
            {"url": "https://example.org/changed"},
            tags=None,
            expected_job=job,
            job_patch={"name": "Changed"},
            expected_source=source,
        )
        assert source.uid != old_uid
        assert job.belongs_to_collections_feed(source)
        assert json.loads(job.scope_json)["sources"] == [source.id]
        assert db.list_source_watchlist_ids(source.id) == [watchlist.id]
    db.delete_feed_and_job(source, linked_job_id=job.id, expected_job=job, retire_schedule=False)
    with pytest.raises(KeyError):
        db.get_job(job.id)
    with pytest.raises(KeyError):
        db.get_source(source.id)


def test_verified_restore_keeps_seen_keys(db: WatchlistsDatabase) -> None:
    """An undo restores seen evidence only for the original UID."""
    source = _source(db, "undo")
    db.mark_seen_item(source.id, "article")
    db.delete_source_reversible(source.id, undo_window_seconds=60)
    restored = db.restore_source(source.id)
    assert restored.uid == source.uid and db.has_seen_item(source.id, "article")


def test_expired_undo_drops_seen_keys_even_without_retained_entries(db: WatchlistsDatabase) -> None:
    """The last historical GUID has the same recoverable lifetime as the source."""
    from tldw_Server_API.app.core.DB_Management.watchlist_deliveries import DeliveryRepository

    source = _source(db, "temporary")
    db.mark_seen_item(source.id, "old")
    db.delete_source_reversible(source.id, undo_window_seconds=60)
    db.backend.execute("UPDATE deleted_sources SET expires_at='2000' WHERE source_id=?", (source.id,))
    with db.transaction() as conn:
        repo = DeliveryRepository(db, conn)
        assert repo.retired_sources(10) == [source.uid]
        assert repo.retire(source.uid, 10) == []
        assert not repo.retired_sources(10)
    assert db.backend.execute("SELECT COUNT(*) FROM source_seen_items WHERE source_uid=?", (source.uid,)).scalar == 0


def test_detach_source_preserves_other_verified_memberships(db: WatchlistsDatabase) -> None:
    """The existing detach route must use the UID-checked scope change."""
    source = _source(db, "shared")
    first = db.list_source_watchlist_ids(source.id)[0]
    second = db.create_watchlist(name="Second")
    db.add_source_to_watchlist(second.id, source.id)
    db.detach_source_from_watchlist(first, source.id)
    assert db.list_source_watchlist_ids(source.id) == [second.id]
