"""Store ownership and bounded readiness through both Sandbox health routes."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import sandbox, workspaces
from tldw_Server_API.app.core.Sandbox import default_service, store
from tldw_Server_API.app.core.Workspaces import service_capabilities

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)


def _use_store(monkeypatch: pytest.MonkeyPatch, active: Any) -> None:
    service = SimpleNamespace(_orch=SimpleNamespace(_store=active))
    monkeypatch.setattr(default_service, "sandbox_service", service)


def test_concurrent_factory_creates_one_store_per_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("SANDBOX_STORE_DB_PATH", str(tmp_path / "one.db"))
    calls = []
    initialize = store.SQLiteStore._init_db
    barrier = threading.Barrier(5, timeout=5)

    def bootstrap(instance: store.SQLiteStore) -> None:
        calls.append(instance.db_path)
        initialize(instance)

    def acquire(_: int) -> store.SandboxStore:
        barrier.wait()
        return store.get_store()

    monkeypatch.setattr(store.SQLiteStore, "_init_db", bootstrap)
    with ThreadPoolExecutor(max_workers=5) as workers:
        results = list(workers.map(acquire, range(5)))
    assert len(calls) == 1
    assert all(item is results[0] for item in results)


def test_store_changes_with_sqlite_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("SANDBOX_STORE_DB_PATH", str(tmp_path / "first.db"))
    first = store.get_store()
    monkeypatch.setenv("SANDBOX_STORE_DB_PATH", str(tmp_path / "second.db"))
    second = store.get_store()
    assert second is not first
    assert Path(second.db_path) == tmp_path / "second.db"


def test_workspace_dependencies_share_memory_volumes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "memory")
    first = workspaces.get_workspace_sandbox_volume_service()
    second = workspaces.get_workspace_sandbox_volume_service()
    saved = first.provision_workspace_volume(
        workspace_id="ready-test", user_id="tester", display_name=None, idempotency_key=None
    )
    assert second.store.get_workspace_volume(saved.id) == saved


def test_workspace_discovery_reuses_configured_service(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = [{"runtime": "docker", "available": True}]
    service = SimpleNamespace(feature_discovery=lambda: expected)
    monkeypatch.setattr(default_service, "sandbox_service", service)
    assert service_capabilities._collect_sandbox_runtimes() == expected


@pytest.mark.asyncio
async def test_live_store_health_is_off_loop_and_never_reopens_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = threading.get_ident()
    workers = []
    release = threading.Event()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    def probe() -> None:
        workers.append(threading.get_ident())
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(2):
            raise TimeoutError("event loop failed to advance")

    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "memory")
    _use_store(monkeypatch, SimpleNamespace(mode="cluster", check_health=probe))
    for route in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        entered.clear()
        release.clear()
        task = asyncio.create_task(route())
        try:
            await asyncio.wait_for(entered.wait(), 1)
        finally:
            release.set()
        result = await task
        assert result["store"] == {"mode": "cluster", "healthy": True}
        assert result["timings"]["store_ms"] >= 0
    assert len(workers) == 2 and main not in workers


@pytest.mark.asyncio
async def test_probe_error_is_unhealthy_and_private(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> None:
        raise OSError("private connection info")

    _use_store(monkeypatch, SimpleNamespace(mode="cluster", check_health=fail))
    for route in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        result = await route()
        assert not result["ok"]
        assert result["store"] == {"mode": "cluster", "healthy": False, "code": "internal_error"}
        assert "private connection info" not in str(result)


@pytest.mark.parametrize("read_only", [False, True])
def test_store_closes_bootstrap_handle_before_return_or_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, read_only: bool
) -> None:
    # Retain a strong reference so refcounting or a GC cycle cannot mask a leak.
    path = tmp_path / "bootstrap.db"
    connection = sqlite3.connect(path)
    monkeypatch.setattr(store.SQLiteStore, "_conn", lambda self: connection)
    try:
        if read_only:
            connection.execute("PRAGMA query_only = ON")
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                store.SQLiteStore(str(path))
        else:
            store.SQLiteStore(str(path))
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")
    finally:
        connection.close()


@pytest.mark.asyncio
async def test_warm_sqlite_checks_schema_without_ddl_or_run_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "sqlite")
    path = tmp_path / "ready.db"
    monkeypatch.setenv("SANDBOX_STORE_DB_PATH", str(path))
    _use_store(monkeypatch, store.get_store())
    statements: list[str] = []
    connect = sqlite3.connect

    def traced(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        db = connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced)
    for route in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        result = await route()
        assert result["store"] == {"mode": "sqlite", "healthy": True}
    assert len(statements) == 2
    assert all("SELECT" in sql.upper() and "LIMIT 0" in sql.upper() for sql in statements)
    path.unlink()
    assert not (await sandbox.sandbox_health_public())["store"]["healthy"]
    assert not path.exists()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_warm_cluster_probes_use_only_live_store(
    isolated_test_environment: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "cluster")
    monkeypatch.setenv("SANDBOX_STORE_PG_DSN", os.environ["TEST_DATABASE_URL"])
    active = store.get_store()
    _use_store(monkeypatch, active)
    calls: list[str] = []
    execute = psycopg.Cursor.execute

    def traced(self: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(str(query).upper())
        return execute(self, query, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", traced)
    assert store.get_store() is active
    for route in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        result = await route()
        assert result["store"] == {"mode": "cluster", "healthy": True}
        assert result["timings"]["store_ms"] >= 0
    assert len([query for query in calls if "SANDBOX_RUNS" in query and "LIMIT 0" in query]) == 2
    assert not any(word in query for query in calls for word in ("COUNT(", "CREATE ", "ALTER ", "DROP "))


@pytest.mark.asyncio
async def test_memory_health_needs_no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_store(monkeypatch, store.InMemoryStore())
    for route in (sandbox.sandbox_health, sandbox.sandbox_health_public):
        result = await route()
        assert result["store"] == {"mode": "memory", "healthy": True}
        assert "store_ms" not in result["timings"]


def test_failed_initialization_can_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SANDBOX_STORE_BACKEND", "sqlite")
    monkeypatch.setenv("SANDBOX_STORE_DB_PATH", str(tmp_path / "retry.db"))
    with monkeypatch.context() as patch:

        def unavailable(instance: store.SQLiteStore) -> None:
            raise sqlite3.OperationalError("busy")

        patch.setattr(store.SQLiteStore, "_init_db", unavailable)
        with pytest.raises(sqlite3.OperationalError, match="busy"):
            store.get_store()
    active = store.get_store()
    assert store.get_store() is active
