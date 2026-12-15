"""Shared audit migration must identify inserts independently of source event time."""

import asyncio
import sqlite3

import pytest

from tldw_Server_API.app.core.Audit import audit_shared_migration as migration


@pytest.fixture
def audit_files(tmp_path):
    source = tmp_path / "users" / "101" / "audit" / "unified_audit.db"
    source.parent.mkdir(parents=True)
    with sqlite3.connect(source) as db:
        db.execute(
            "CREATE TABLE audit_events (event_id TEXT PRIMARY KEY, timestamp TEXT, category TEXT, event_type TEXT, severity TEXT)"
        )
    return source, tmp_path / "shared.db"


def insert_event(db, rowid, event_id, day):
    db.execute(
        "INSERT INTO audit_events (rowid, event_id, timestamp, category, event_type, severity) "
        "VALUES (?, ?, ?, 'api_call', 'api.request', 'info')",
        (rowid, event_id, f"2025-01-{day:02}T00:00:00Z"),
    )


async def migrate(files):
    source, shared = files
    return await migration.migrate_to_shared_audit_db(
        shared_db_path=shared,
        user_db_base_dir=source.parents[2],
        default_db_path=shared.parent / "missing.db",
        chunk_size=1,
    )


def totals(files):
    with sqlite3.connect(files[1]) as db:
        ids = {row[0] for row in db.execute("SELECT event_id FROM audit_events")}
        days = dict(db.execute("SELECT date, total_events FROM audit_daily_stats"))
    return ids, days


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "legacy", ["timestamp_only", "timestamp", "rowid_only", "old_marker", "missing_marker", "retained_marker"]
)
async def test_resume_recovers_backdated_and_tied_events_below_checkpoint(audit_files, legacy):
    source, shared = audit_files
    is_legacy = legacy in {"timestamp_only", "timestamp", "rowid_only", "old_marker"}
    if is_legacy:
        # Initialize only the empty destination. Seed it as an old writer would,
        # without using today's migrator to mark the historical rows delivered.
        assert (await migrate(audit_files)).total_failures == 0
    with sqlite3.connect(source) as db:
        insert_event(db, 2, "changed", 3)
        insert_event(db, 5, "same-anchor", 5)
    if is_legacy:
        with sqlite3.connect(shared) as db:
            for event_id, day in (("changed", "2025-01-03"), ("same-anchor", "2025-01-05")):
                db.execute(
                    "INSERT INTO audit_events (event_id, timestamp, category, event_type, severity, tenant_user_id) "
                    "VALUES (?, ?, 'api_call', 'api.request', 'info', '101')",
                    (event_id, f"{day}T00:00:00Z"),
                )
                db.execute(
                    "INSERT INTO audit_daily_stats (tenant_user_id, date, category, total_events) "
                    "VALUES ('101', ?, 'api_call', 1)",
                    (day,),
                )
            db.execute("DROP TABLE audit_migration_checkpoints")
            db.execute("CREATE TABLE audit_migration_checkpoints (source_path TEXT PRIMARY KEY)")
            db.execute("INSERT INTO audit_migration_checkpoints (source_path) VALUES (?)", (str(source),))
            if legacy != "timestamp_only":
                db.execute("ALTER TABLE audit_migration_checkpoints ADD COLUMN last_rowid INTEGER")
                db.execute(
                    "UPDATE audit_migration_checkpoints SET last_rowid = ?", (0 if legacy == "timestamp" else 5,)
                )
            if legacy != "rowid_only":
                db.execute("ALTER TABLE audit_migration_checkpoints ADD COLUMN last_timestamp TEXT")
                db.execute("UPDATE audit_migration_checkpoints SET last_timestamp = '2025-01-05T00:00:00Z'")
            if legacy in {"timestamp", "old_marker"}:
                db.execute("ALTER TABLE audit_migration_checkpoints ADD COLUMN last_event_id TEXT")
                db.execute("ALTER TABLE audit_migration_checkpoints ADD COLUMN updated_at TEXT")
                db.execute("UPDATE audit_migration_checkpoints SET last_event_id = 'same-anchor'")
    else:
        assert (await migrate(audit_files)).total_events_inserted == 2
    with sqlite3.connect(source) as db:
        db.execute("DELETE FROM audit_events WHERE event_id = 'changed'")
        insert_event(db, 2, "backdated", 1)
        insert_event(db, 3, "a-tie", 5)
        if legacy == "missing_marker":
            db.execute("DELETE FROM audit_events WHERE event_id = 'same-anchor'")
        insert_event(db, 7, "new", 6)

    second = await migrate(audit_files)
    assert second.total_failures == 0 and second.total_events_inserted == second.total_stats_inserted == 3
    expected = (
        {"changed", "same-anchor", "backdated", "a-tie", "new"},
        {"2025-01-01": 1, "2025-01-03": 1, "2025-01-05": 2, "2025-01-06": 1},
    )
    assert totals(audit_files) == expected
    third = await migrate(audit_files)
    assert third.total_failures == third.total_events_inserted == third.total_stats_inserted == 0
    assert totals(audit_files) == expected


@pytest.mark.asyncio
async def test_interruption_during_reconciliation_retries_one_uncommitted_chunk(audit_files, monkeypatch):
    source, _ = audit_files
    with sqlite3.connect(source) as db:
        insert_event(db, 5, "anchor", 5)
    assert (await migrate(audit_files)).total_events_inserted == 1
    with sqlite3.connect(source) as db:
        insert_event(db, 1, "early", 1)
        insert_event(db, 2, "second", 2)

    original = migration._save_checkpoint

    async def interrupt(db, path, last_rowid, *args, **kwargs):
        await original(db, path, last_rowid, *args, **kwargs)
        if last_rowid == 2:
            raise sqlite3.OperationalError("simulated interruption before commit")

    with monkeypatch.context() as patch:
        patch.setattr(migration, "_save_checkpoint", interrupt)
        report = await migrate(audit_files)
    assert report.total_failures == 1 and report.total_events_inserted == 1
    assert totals(audit_files) == ({"anchor", "early"}, {"2025-01-01": 1, "2025-01-05": 1})
    retry = await migrate(audit_files)
    assert retry.total_failures == 0 and retry.total_events_inserted == retry.total_stats_inserted == 1
    assert totals(audit_files) == ({"anchor", "early", "second"}, {"2025-01-01": 1, "2025-01-02": 1, "2025-01-05": 1})


@pytest.mark.asyncio
async def test_v6_integer_primary_key_source_resumes_in_ingestion_order(audit_files):
    source, _ = audit_files
    # The v6 audit schema aliases SQLite's implicit rowid through its "id" column.
    with sqlite3.connect(source) as db:
        db.execute("DROP TABLE audit_events")
        db.execute(
            "CREATE TABLE audit_events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "event_id TEXT UNIQUE NOT NULL, timestamp TIMESTAMP NOT NULL, "
            "event_type TEXT NOT NULL, severity TEXT NOT NULL, action TEXT NOT NULL, outcome TEXT NOT NULL)"
        )
        insert = (
            "INSERT INTO audit_events (event_id, timestamp, event_type, severity, action, outcome) "
            "VALUES (?, ?, 'api.request', 'info', 'read', 'success')"
        )
        db.execute(insert, ("first", "2025-01-05T00:00:00Z"))
    assert (await migrate(audit_files)).total_events_inserted == 1
    with sqlite3.connect(source) as db:
        db.execute(insert, ("late", "2025-01-02T00:00:00Z"))

    report = await migrate(audit_files)
    assert report.total_failures == 0
    assert report.total_events_inserted == report.total_stats_inserted == 1
    assert totals(audit_files) == ({"first", "late"}, {"2025-01-02": 1, "2025-01-05": 1})
    again = await migrate(audit_files)
    assert again.total_failures == again.total_events_inserted == again.total_stats_inserted == 0


@pytest.mark.asyncio
async def test_reconciliation_keeps_expired_shared_events_and_daily_totals_deleted(audit_files):
    source, shared = audit_files
    with sqlite3.connect(source) as db:
        insert_event(db, 1, "expired", 1)
        insert_event(db, 5, "anchor", 5)
    assert (await migrate(audit_files)).total_events_inserted == 2
    with sqlite3.connect(shared) as db:
        db.execute("DELETE FROM audit_events WHERE timestamp < '2025-01-02'")
        db.execute("DELETE FROM audit_daily_stats WHERE date < '2025-01-02'")
    with sqlite3.connect(source) as db:
        insert_event(db, 2, "new-in-gap", 4)

    report = await migrate(audit_files)
    assert report.total_failures == 0
    assert report.total_events_inserted == report.total_stats_inserted == 1
    expected = ({"anchor", "new-in-gap"}, {"2025-01-04": 1, "2025-01-05": 1})
    assert totals(audit_files) == expected
    assert (await migrate(audit_files)).total_events_inserted == 0
    assert totals(audit_files) == expected


@pytest.mark.asyncio
async def test_concurrent_public_migrations_account_for_each_event_once(audit_files):
    source, _ = audit_files
    with sqlite3.connect(source) as db:
        insert_event(db, 100, "anchor", 5)
    assert (await migrate(audit_files)).total_events_inserted == 1
    with sqlite3.connect(source) as db:
        for i in range(1, 21):
            insert_event(db, i, f"event-{i}", 3)

    # Each real invocation owns its own SQLite connections. Chunk size one
    # lets the writers contend across several commits on this same destination.
    reports = await asyncio.gather(migrate(audit_files), migrate(audit_files))
    assert all(report.total_failures == 0 for report in reports)
    assert sum(report.total_events_inserted for report in reports) == 20
    assert sum(report.total_stats_inserted for report in reports) == 20
    expected_ids = {"anchor"} | {f"event-{i}" for i in range(1, 21)}
    assert totals(audit_files) == (expected_ids, {"2025-01-03": 20, "2025-01-05": 1})


@pytest.mark.asyncio
@pytest.mark.parametrize("has_id_column", [False, True], ids=["no-id-column", "null-id"])
async def test_identical_anonymous_observations_survive_source_renumbering(audit_files, has_id_column):
    source, _ = audit_files
    with sqlite3.connect(source) as db:
        db.execute("DROP TABLE audit_events")
        db.execute("CREATE TABLE audit_events (timestamp TEXT, category TEXT, event_type TEXT, severity TEXT)")
        if has_id_column:
            db.execute("ALTER TABLE audit_events ADD COLUMN event_id TEXT")
        insert = (
            "INSERT INTO audit_events (rowid, timestamp, category, event_type, severity) "
            "VALUES (?, '2025-01-03T00:00:00Z', 'api_call', 'api.request', 'info')"
        )
        db.executemany(insert, [(4,), (9,)])
    initial = await migrate(audit_files)
    assert initial.total_events_inserted == initial.total_stats_inserted == 2
    initial_ids, days = totals(audit_files)
    assert len(initial_ids) == 2
    assert days == {"2025-01-03": 2}
    with sqlite3.connect(source) as db:
        db.execute("ALTER TABLE audit_events RENAME TO old_events")
        db.execute("CREATE TABLE audit_events AS SELECT * FROM old_events ORDER BY rowid")
        db.execute("DROP TABLE old_events")
        assert db.execute("SELECT rowid FROM audit_events ORDER BY rowid").fetchall() == [(1,), (2,)]

    replay = await migrate(audit_files)
    assert replay.total_failures == replay.total_events_inserted == replay.total_stats_inserted == 0
    assert totals(audit_files) == (initial_ids, days)
    with sqlite3.connect(source) as db:
        db.execute(insert, (3,))
    added = await migrate(audit_files)
    assert added.total_failures == 0
    assert added.total_events_inserted == added.total_stats_inserted == 1
    final_ids, final_days = totals(audit_files)
    assert initial_ids < final_ids and len(final_ids) == 3
    assert final_days == {"2025-01-03": 3}
