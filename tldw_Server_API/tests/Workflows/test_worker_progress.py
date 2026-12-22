"""Responsiveness and bounded progress of Workflow housekeeping."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import psycopg
import pytest

from tldw_Server_API.app.services import workflows_artifact_gc_service as gc
from tldw_Server_API.app.services import workflows_db_maintenance as maintenance


@pytest.mark.asyncio
async def test_stop_during_checkpoint_prevents_later_statements(monkeypatch):
    """The event loop can signal stop before the database releases its first call."""
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    heartbeat = threading.Event()
    progress = []

    def tick():
        stop.set()
        heartbeat.set()

    def execute(statement):
        loop.call_soon_threadsafe(tick)
        progress.append((statement, heartbeat.wait(2)))

    db = SimpleNamespace(backend=None, _conn=SimpleNamespace(execute=execute), close=Mock())
    monkeypatch.setattr(maintenance, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(maintenance, "create_workflows_database", lambda backend: db)
    monkeypatch.setenv("WORKFLOWS_SQLITE_CHECKPOINT", "PASSIVE")
    monkeypatch.setenv("WORKFLOWS_SQLITE_VACUUM", "true")
    await asyncio.wait_for(maintenance.run_workflows_db_maintenance(stop), 8)
    assert progress == [("PRAGMA wal_checkpoint(PASSIVE);", True)]
    db.close.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["finish", "stop", "error"])
async def test_gc_pages_progress_past_retained_rows(workflows_dual_backend_db, monkeypatch, boundary):
    """A retained row cannot starve later pages or cause evidence to be duplicated."""
    from tldw_Server_API.app.core.DB_Management import Workflows_DB

    _, db = workflows_dual_backend_db
    monkeypatch.setattr(Workflows_DB, "_utcnow_iso", lambda: "2000-01-01T00:00:00+00:00")
    db.create_run(run_id="gc", tenant_id="default", user_id="1", inputs={}, definition_snapshot={})
    for key in "edcba":
        db.add_artifact(
            artifact_id=key,
            run_id="gc",
            tenant_id="default",
            step_run_id=None,
            type="text",
            uri=f"s3://bucket/{key}",
            metadata={},
        )
    monkeypatch.setattr(gc, "_PAGE_SIZE", 2, raising=False)
    monkeypatch.setattr(gc.maintenance, "get_content_backend_instance", lambda: None)
    monkeypatch.setattr(gc.maintenance, "create_workflows_database", lambda backend: db)
    monkeypatch.setattr(db, "close", lambda: None)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    stopped = threading.Event()

    def request_stop():
        stop.set()
        stopped.set()

    main = threading.get_ident()
    pages = []
    attempted = []
    original = db.list_artifacts_older_than
    clean = db.clean_expired_artifact

    def page(cutoff, **kwargs):
        if pages and boundary == "error":
            raise RuntimeError("page unavailable")
        rows = original(cutoff, **kwargs)
        pages.append((len(rows), threading.get_ident() != main))
        return rows

    def remove(key, *args, observed):
        assert observed["artifact_id"] == key
        attempted.append(key)
        if key == "a":
            raise OSError("retry later")
        if key == "b" and boundary == "stop":
            loop.call_soon_threadsafe(request_stop)
            assert stopped.wait(3)
        return clean(key, *args, observed=observed)

    async def finish(waiter, timeout):
        waiter.close()
        stop.set()

    monkeypatch.setattr(db, "list_artifacts_older_than", page)
    monkeypatch.setattr(db, "clean_expired_artifact", remove)
    monkeypatch.setattr(asyncio, "wait_for", finish)
    await gc.run_workflows_artifact_gc_worker(stop)
    expected = "abcde" if boundary == "finish" else "ab"
    assert attempted == list(expected)
    assert pages == ([(2, True), (2, True), (1, True)] if boundary == "finish" else [(2, True)])
    events = db.get_events("gc", types=["artifact_gc"])
    assert [event["payload_json"]["artifact_id"] for event in events] == list(expected[1:])


@pytest.mark.asyncio
async def test_cancelling_sweep_releases_postgres_connection_without_next_vacuum(monkeypatch):
    """An in-flight VACUUM can finish after cancellation, but the next one must not start."""
    loop = asyncio.get_running_loop()
    entered, released = asyncio.Event(), asyncio.Event()
    resume = threading.Event()
    queries = []

    def execute(query):
        queries.append(query)
        loop.call_soon_threadsafe(entered.set)
        resume.wait(3)

    conn = SimpleNamespace(cursor=lambda: SimpleNamespace(execute=execute), autocommit=False, commit=Mock())
    backend = SimpleNamespace(
        connect=lambda: conn, escape_identifier=str, disconnect=lambda _: loop.call_soon_threadsafe(released.set)
    )
    db = SimpleNamespace(backend=backend, backend_type=maintenance.BackendType.POSTGRESQL, close=Mock())
    monkeypatch.setattr(maintenance, "get_content_backend_instance", lambda: backend)
    monkeypatch.setattr(maintenance, "create_workflows_database", lambda backend: db)
    monkeypatch.setenv("WORKFLOWS_POSTGRES_VACUUM", "true")
    task = asyncio.create_task(maintenance.run_workflows_db_maintenance(asyncio.Event()))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        resume.set()
    await asyncio.wait_for(released.wait(), 3)
    assert queries == ["VACUUM ANALYZE workflows"]
    conn.commit.assert_called_once_with()
    assert conn.autocommit is False
    db.close.assert_not_called()


def test_postgres_vacuum_after_session_setup(pg_database_config, tmp_path, monkeypatch):
    """The real PostgreSQL backend runs session setup before returning a connection."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = maintenance.create_workflows_database(db_path=tmp_path / "unused.db", backend=backend)
    disconnect = Mock(wraps=backend.disconnect)
    monkeypatch.setattr(backend, "disconnect", disconnect)
    try:
        maintenance._vacuum_postgres_workflow_tables(db, lambda: False)
        disconnect.assert_called_once()
        assert disconnect.call_args.args[0].closed  # nosec B101 - test the dedicated connection lifetime
    finally:
        backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker", ["vacuum", "gc"])
async def test_postgres_driver_error_waits_for_next_sweep(monkeypatch, worker):
    """A temporary driver failure must neither kill the worker nor prompt a busy retry."""
    stop = asyncio.Event()
    pauses = []
    error = psycopg.OperationalError("connection interrupted")
    backend = SimpleNamespace(connect=Mock(side_effect=error))
    db = SimpleNamespace(backend=backend, backend_type=maintenance.BackendType.POSTGRESQL)
    monkeypatch.setattr(maintenance, "get_content_backend_instance", lambda: backend)
    monkeypatch.setattr(maintenance, "create_workflows_database", lambda backend: db)
    monkeypatch.setenv("WORKFLOWS_POSTGRES_VACUUM", "true")
    monkeypatch.setenv("WORKFLOWS_DB_MAINTENANCE_INTERVAL_SEC", "17")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_GC_INTERVAL_SEC", "17")
    db.list_artifacts_older_than = Mock(side_effect=error)

    async def pause(waiter, timeout):
        waiter.close()
        pauses.append(timeout)
        if len(pauses) == 2:
            stop.set()

    monkeypatch.setattr(asyncio, "wait_for", pause)
    if worker == "vacuum":
        await maintenance.run_workflows_db_maintenance(stop)
        assert backend.connect.call_count == 2  # nosec B101 - test one attempt per sweep
    else:
        await gc.run_workflows_artifact_gc_worker(stop)
        assert db.list_artifacts_older_than.call_count == 2  # nosec B101 - test one attempt per sweep
    assert pauses == [17, 17]  # nosec B101 - test configured backoff
