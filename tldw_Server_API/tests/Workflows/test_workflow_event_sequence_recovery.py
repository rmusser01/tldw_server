"""Events continue after the latest stored sequence on both native stores."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path):
    with ExitStack() as stack:
        if request.param == "postgres":
            backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
            db = WorkflowsDatabase(":memory:", backend=backend)
            stack.callback(db.close)
            yield db, lambda: db
        else:
            path = str(tmp_path / "workflow-events.db")
            def reopen():
                db = WorkflowsDatabase(path)
                stack.callback(db.close)
                return db
            yield reopen(), reopen


def seed_history(db, run_id, events, counter=None):
    db.create_run(run_id, tenant_id="tenant", user_id="owner", inputs={})
    transaction = db.backend.transaction() if db.backend is not None else db._conn
    with transaction as conn:
        execute = partial(db._execute_backend, connection=conn) if db.backend is not None else conn.execute
        for seq in events:
            execute(
                "INSERT INTO workflow_events(tenant_id, run_id, event_seq, event_type, payload_json, created_at) "
                "VALUES ('tenant', ?, ?, 'legacy', '{}', '2024-01-01T00:00:00Z')",
                (run_id, seq),
            )
        if counter is not None:
            execute("INSERT INTO workflow_event_counters (run_id, next_seq) VALUES (?, ?)", (run_id, counter))


def test_new_appends_start_after_each_run_historical_maximum(database):
    db, reopen = database
    seed_history(db, "imported", [1, 6, 8])
    seed_history(db, "stale", [2, 9, 20], counter=1)
    seed_history(db, "retired-tail", [1, 3], counter=10)
    seed_history(db, "fresh", [])
    db = reopen()

    assert db.append_event("tenant", "imported", "appended") == 9
    assert db.append_event("tenant", "stale", "appended") == 21
    assert db.append_event("tenant", "retired-tail", "appended") == 11
    assert db.append_event("tenant", "fresh", "appended") == 1
    expected = {"imported": [1, 6, 8, 9], "stale": [2, 9, 20, 21], "retired-tail": [1, 3, 11], "fresh": [1]}
    for run_id, sequences in expected.items():
        assert [row["event_seq"] for row in db.get_events(run_id)] == sequences


@pytest.mark.parametrize("counter", [None, 1, 8], ids=["missing", "stale", "current"])
def test_concurrent_appends_preserve_contiguous_new_events(database, counter):
    db, reopen = database
    seed_history(db, "one", [1, 2, 8], counter=counter)
    writers = [reopen() for _ in range(4)]
    start = Barrier(len(writers))

    def append(writer, number):
        start.wait(timeout=10)
        return writer.append_event("tenant", "one", f"writer_{number}", {"number": number})

    with ThreadPoolExecutor(max_workers=len(writers)) as executor:
        futures = [executor.submit(append, writer, number) for number, writer in enumerate(writers)]
        new_sequences = sorted(result.result(timeout=20) for result in futures)
    assert new_sequences == [9, 10, 11, 12]
    rows = db.get_events("one")
    assert [row["event_seq"] for row in rows] == [1, 2, 8, 9, 10, 11, 12]
    assert sorted(row["payload_json"]["number"] for row in rows[3:]) == list(range(4))


def test_failed_serialization_leaves_event_and_counter_unallocated(database):
    db, _ = database
    seed_history(db, "run", [1, 5])
    with pytest.raises(TypeError):
        db.append_event("tenant", "run", "broken", {"object": object()})
    assert db.append_event("tenant", "run", "retried") == 6
    assert [row["event_seq"] for row in db.get_events("run")] == [1, 5, 6]


def test_sqlite_without_returning_reads_the_same_transaction_counter(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "legacy.db"))
    try:
        seed_history(db, "old", [1, 3, 9], counter=1)
        # Exercise the no-RETURNING path with a native SQLite connection.
        monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 0))
        assert db.append_event("tenant", "old", "next") == 10
        assert db.append_event("tenant", "old", "after") == 11
        assert [row["event_seq"] for row in db.get_events("old")] == [1, 3, 9, 10, 11]
    finally:
        db.close()
