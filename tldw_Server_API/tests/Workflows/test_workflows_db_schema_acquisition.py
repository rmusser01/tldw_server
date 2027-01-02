"""Migration ownership and read-only checks for Workflow API acquisitions."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import health, workflows
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management import DB_Manager
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase, WorkflowsSchemaError
from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine
from tldw_Server_API.app.services import readiness_service

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def store(tmp_path, request, monkeypatch):
    """Configure an empty backend, tracing statements and physical SQLite handles."""
    path = tmp_path / "workflows.db"
    statements = []
    connections = []
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        execute = backend.execute
        create = backend.create_tables

        def trace_execute(query, *args, **kwargs):
            statements.append(query)
            return execute(query, *args, **kwargs)

        def trace_create(schema, *args, **kwargs):
            statements.append(schema)
            return create(schema, *args, **kwargs)

        monkeypatch.setattr(backend, "execute", trace_execute)
        monkeypatch.setattr(backend, "create_tables", trace_create)
    else:
        connect = sqlite3.connect

        class TracedConnection(sqlite3.Connection):
            closed = False

            def close(self) -> None:
                super().close()
                self.closed = True

        def trace_connect(target, *args, **kwargs):
            if path.name not in str(target):
                return connect(target, *args, **kwargs)
            conn = connect(target, *args, factory=TracedConnection, **kwargs)
            connections.append(conn)
            conn.set_trace_callback(statements.append)
            return conn

        monkeypatch.setattr(sqlite3, "connect", trace_connect)

    monkeypatch.setattr(DB_Manager, "single_user_workflows_path", str(path))
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", lambda: backend)
    monkeypatch.setenv("WORKFLOWS_SQLITE_POOL_SIZE", "2")
    try:
        yield SimpleNamespace(path=path, backend=backend, statements=statements, connections=connections)
    finally:
        if backend:
            backend.get_pool().close_all()
        for conn in connections:
            # A worker-owned probe must close its own thread-bound reader.
            if not conn.closed:
                conn.close()


def assert_read_only(statements):
    sql = [statement.strip().lower() for statement in statements]
    assert sql and all(s.startswith(("select", "pragma", "set ")) for s in sql)  # nosec B101
    assert not any("workflow_step_runs" in s or "advisory_xact_lock" in s for s in sql)  # nosec B101


@pytest.mark.parametrize("legacy", [False, True])
def test_one_migration_across_concurrent_opens_then_read_only_api_acquisition(store, legacy):
    if legacy:
        with closing(workflows._get_db()) as db:
            db.create_run(run_id="r", tenant_id="tenant", user_id="1", inputs={}, definition_snapshot={})
            store_db = store.backend or db._conn
            store_db.execute(
                "INSERT INTO workflow_step_runs(step_run_id,run_id,step_id,tenant_id) VALUES ('s','r','step','')"
            )
            store_db.execute("UPDATE workflow_schema_version SET version=4")
            db._conn.commit()
        store.statements.clear()
    barrier = threading.Barrier(3, timeout=10)

    def acquire(_):
        barrier.wait()
        with closing(workflows._get_db()) as db:
            return db.list_definitions(tenant_id="tenant", owner_id="1")

    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(acquire, range(3))) == [[], [], []]  # nosec B101
    backfills = [
        s for s in store.statements if s.strip().lower().replace('"', "").startswith("update workflow_step_runs")
    ]
    assert len(backfills) == 1  # nosec B101
    if legacy:
        with closing(workflows._get_db()) as db:
            row = db._conn.execute("SELECT tenant_id FROM workflow_step_runs WHERE step_run_id='s'").fetchone()
            assert row[0] == "tenant"  # nosec B101

    store.statements.clear()
    for _ in range(2):
        with closing(workflows._get_db()) as db:
            assert db.list_definitions(tenant_id="tenant", owner_id="1") == []  # nosec B101
            if store.backend is None:
                assert db._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1  # nosec B101
    assert_read_only(store.statements)


@pytest.mark.postgres
@pytest.mark.parametrize("version", [WorkflowsDatabase._CURRENT_SCHEMA_VERSION, 999])
def test_postgres_cold_probe_miss_does_not_replay_migrations(pg_database_config, monkeypatch, version):
    """A waiter can miss the marker lookup even after another opener committed."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        with closing(WorkflowsDatabase(backend=backend)):
            pass
        backend.execute("UPDATE workflow_schema_version SET version = %s", (version,))
        monkeypatch.setattr(WorkflowsDatabase, "_owner_schema_version", classmethod(lambda cls, db, conn: 0))
        create = Mock(wraps=backend.create_tables)
        monkeypatch.setattr(backend, "create_tables", create)
        if version == WorkflowsDatabase._CURRENT_SCHEMA_VERSION:
            with closing(WorkflowsDatabase(backend=backend)):
                pass
        else:
            with pytest.raises(WorkflowsSchemaError, match="newer"):
                WorkflowsDatabase(backend=backend)
        create.assert_not_called()
        assert backend.execute("SELECT version FROM workflow_schema_version").scalar == version  # nosec B101
    finally:
        backend.get_pool().close_all()


def test_future_version_rejection_leaves_no_ddl_or_leaked_handles(store):
    with closing(workflows._get_db()) as db:
        (store.backend or db._conn).execute("UPDATE workflow_schema_version SET version=999")
        db._conn.commit()
    store.statements.clear()
    with pytest.raises(WorkflowsSchemaError, match="newer"):
        workflows._get_db()
    assert not health._check_workflows_db()["ok"]  # nosec B101
    assert_read_only(store.statements)
    for connection in store.connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_readiness_never_bootstraps_and_releases_every_checkout(store, monkeypatch):
    if store.backend:
        pool = store.backend.get_pool()
        borrow, release = pool.get_connection, pool.return_connection
        outstanding = set()

        def checkout(*args, **kwargs):
            conn = borrow(*args, **kwargs)
            outstanding.add(id(conn))
            return conn

        def checkin(conn):
            release(conn)
            outstanding.remove(id(conn))

        monkeypatch.setattr(pool, "get_connection", checkout)
        monkeypatch.setattr(pool, "return_connection", checkin)

    cold = health._check_workflows_db()
    if store.backend:
        assert not cold["ok"]  # nosec B101
    else:
        assert not store.path.exists()  # nosec B101
    with closing(workflows._get_db()):
        pass
    store.statements.clear()
    for _ in range(3):
        assert health._check_workflows_db()["ok"]  # nosec B101
    assert_read_only(store.statements)
    if store.backend:
        assert not outstanding  # nosec B101
        assert not store.backend.get_pool().get_stats()["closed"]  # nosec B101
    else:
        for connection in store.connections:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")


def test_sqlite_failed_upgrade_rolls_back_schema_and_version(tmp_path, monkeypatch):
    path = str(tmp_path / "failed-upgrade.db")
    with closing(WorkflowsDatabase(path)) as db:
        with db._conn:
            db._conn.execute("ALTER TABLE workflow_webhook_dlq DROP COLUMN lease_token")
            db._conn.execute("UPDATE workflow_schema_version SET version=9")

    original = WorkflowsDatabase._set_sqlite_schema_version

    def interrupt(self, version):
        original(self, version)
        if version == 10:
            raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as patch:
        patch.setattr(WorkflowsDatabase, "_set_sqlite_schema_version", interrupt)
        with pytest.raises(sqlite3.OperationalError):
            WorkflowsDatabase(path)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM workflow_schema_version").fetchall() == [(9,)]  # nosec B101
        assert not conn.execute(  # nosec B101
            "SELECT 1 FROM pragma_table_info('workflow_webhook_dlq') WHERE name='lease_token'"
        ).fetchone()
    with closing(WorkflowsDatabase(path)) as db:
        assert db.list_webhook_dlq_due() == []  # nosec B101


def test_api_handle_outlives_request_but_closes_with_last_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(DB_Manager, "single_user_workflows_path", str(tmp_path / "runs.db"))
    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", lambda: None)
    engine = WorkflowEngine(workflows._get_db())
    connection = engine.db._conn
    assert engine.db.list_definitions(tenant_id="tenant", owner_id="1") == []  # nosec B101
    del engine
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


@pytest.mark.asyncio
async def test_slow_workflow_probe_yields_to_liveness_and_releases_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(readiness_service, "_WORKFLOW_PROBE_TIMEOUT", 0.5)
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    released = threading.Event()
    done = asyncio.Event()
    monkeypatch.setattr(DB_Manager, "single_user_workflows_path", str(tmp_path / "workflows.db"))
    monkeypatch.setattr(
        database,
        "get_db_pool",
        AsyncMock(
            return_value=SimpleNamespace(health_check=AsyncMock(return_value={"status": "healthy", "type": "sqlite"}))
        ),
    )

    def blocked_backend():
        loop.call_soon_threadsafe(entered.set)
        released.wait(timeout=3)
        loop.call_soon_threadsafe(done.set)
        return None

    monkeypatch.setattr(DB_Manager, "get_content_backend_instance", blocked_backend)
    task = asyncio.create_task(readiness_service.collect_readiness_snapshot(FastAPI()))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert not task.done()  # nosec B101
        assert await health.api_liveness() == {"status": "alive"}  # nosec B101
        snapshot = await asyncio.wait_for(task, timeout=2.5)
        assert not snapshot.ready  # nosec B101
    finally:
        released.set()
        await task
        await asyncio.wait_for(done.wait(), timeout=2)


def test_owner_initializes_an_empty_version_table(store):
    """A legacy bootstrap interrupted before seeding the version row can resume."""
    ddl = "CREATE TABLE workflow_schema_version (version INTEGER NOT NULL)"
    if store.backend:
        store.backend.execute(ddl)
    else:
        with closing(sqlite3.connect(store.path)) as conn:
            conn.execute(ddl)
    with closing(workflows._get_db()) as db:
        assert db.list_definitions() == []  # nosec B101
        assert db._conn.execute("SELECT count(*) FROM workflow_schema_version").fetchone()[0] == 1  # nosec B101


@pytest.mark.parametrize("consumer", ["acquire", "readiness"])
def test_current_version_requires_complete_store_after_restore(store, monkeypatch, consumer):
    """The marker can outlive a missing table after restoring an incomplete backup."""
    pool = SimpleNamespace(health_check=AsyncMock(return_value={"status": "healthy", "type": "sqlite"}))
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    app = FastAPI()
    app.include_router(health.router, prefix="/api/v1")
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user",
        user_id=1,
        roles=["admin"],
        is_admin=True,
    )
    with closing(workflows._get_db()) as db, TestClient(app) as client:
        owner = store.backend or db._conn
        owner.execute("ALTER TABLE workflow_webhook_dlq RENAME TO workflow_webhook_dlq_offline")
        db._conn.commit()
        store.statements.clear()
        if consumer == "acquire":
            with pytest.raises(WorkflowsSchemaError, match="incomplete"), closing(workflows._get_db()):
                pass
        else:
            for route in ("/api/v1/readyz", "/api/v1/health/ready"):
                response = client.get(route)
                assert response.status_code == 503  # nosec B101 -- verify the HTTP readiness contract.
                assert response.json()["reason"] == "workflows_schema_not_ready"  # nosec B101 -- stable error reason.
        assert_read_only(store.statements)

        owner.execute("ALTER TABLE workflow_webhook_dlq_offline RENAME TO workflow_webhook_dlq")
        db._conn.commit()
        store.statements.clear()
        with closing(workflows._get_db()):
            pass
        assert client.get("/api/v1/health/ready").status_code == 200  # nosec B101 -- restore without process restart.
        assert_read_only(store.statements)


def test_sqlite_catalog_and_version_follow_concurrent_legacy_commit(tmp_path):
    """An owner can finish upgrading an old store between a reader's catalog and marker reads."""
    path = str(tmp_path / "legacy.db")
    with closing(WorkflowsDatabase(path)) as db, db._conn:
        db._conn.execute("DROP TABLE workflow_submission_reservations")
        db._conn.execute("UPDATE workflow_schema_version SET version=10")

    with closing(sqlite3.connect(path)) as reader:
        migrated = threading.Event()

        def upgrade(statement):
            if not migrated.is_set() and statement.startswith("SELECT version FROM workflow_schema_version"):
                with closing(WorkflowsDatabase(path)):
                    migrated.set()

        reader.set_trace_callback(upgrade)
        version = WorkflowsDatabase._read_sqlite_schema_version(reader)
        assert migrated.is_set()  # nosec B101 -- verify the forced interleaving occurred.
        assert version == WorkflowsDatabase._CURRENT_SCHEMA_VERSION  # nosec B101 -- accept the committed version.
