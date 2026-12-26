"""Usage pages transfer aggregate rows and reconcile without rereading log payloads."""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest

from tldw_Server_API.app.api.v1.endpoints.sandbox import admin_usage
from tldw_Server_API.app.core.Sandbox import default_service
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunStatus
from tldw_Server_API.app.core.Sandbox.orchestrator import SandboxOrchestrator
from tldw_Server_API.app.core.Sandbox.store import InMemoryStore, PostgresStore, SandboxStore, SQLiteStore

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)


def _seed(store: SandboxStore) -> None:
    """Include overlapping, run-only, and artifact-only owners."""
    for number in range(20):
        store.put_run(f"other-{number}", RunStatus(str(number), RunPhase.completed, resource_usage={"log_bytes": 55}))
    for number, value in enumerate((11, 23, None, "12", 2.5, True)):
        store.put_run("B", RunStatus(f"b-{number}", RunPhase.completed, resource_usage={"log_bytes": value}))
    store.increment_user_artifact_bytes("B", 12)
    store.increment_user_artifact_bytes("A", 9)


def _check_pages(store: SandboxStore) -> None:
    target = {"user_id": "B", "runs_count": 6, "log_bytes": 35, "artifact_bytes": 12}
    artifact_only = {"user_id": "A", "runs_count": 0, "log_bytes": 0, "artifact_bytes": 9}
    assert store.count_usage() == 22
    assert store.count_usage(user_id="B") == 1
    assert store.count_usage(user_id="missing") == 0
    assert store.list_usage(limit=2, sort_desc=False) == [artifact_only, target]
    assert store.list_usage(limit=1, offset=20) == [target]
    assert store.list_usage(user_id="B", limit=1, offset=1) == []
    assert store.list_usage(user_id="B", limit=1) == [target]
    assert store.list_usage(limit=1, offset=22) == []
    assert store.usage_owner_ids() == {"A", "B", *(f"other-{i}" for i in range(20))}


def test_memory_usage_pages_scan_runs_once() -> None:
    store = InMemoryStore()
    _seed(store)
    with patch.object(store, "_runs", wraps=store._runs) as runs:
        page = store.list_usage(limit=2, sort_desc=False)
        assert page[1]["runs_count"] == 6
        assert store.count_usage() == 22
        assert runs.items.call_count == 1
    _check_pages(store)


def _check_transfer(store: SQLiteStore | PostgresStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Count actual driver row conversions, independent of the SQL text."""
    original = store._conn
    returned: list[set[str]] = []

    def tracked() -> Any:
        conn = original()
        if isinstance(conn, sqlite3.Connection):

            def row_factory(cursor, values):
                row = sqlite3.Row(cursor, values)
                returned.append(set(row.keys()))
                return row
        else:
            from psycopg.rows import dict_row

            def row_factory(cursor):
                build = dict_row(cursor)

                def collect(values):
                    row = build(values)
                    returned.append(set(row))
                    return row

                return collect

        conn.row_factory = row_factory
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(store, "_conn", tracked)
        assert len(store.list_usage(user_id="B", limit=1)) == 1
        assert store.count_usage(user_id="B") == 1
        assert len(returned) == 2
        assert all("resource_usage" not in fields for fields in returned)
        returned.clear()
        assert len(store.usage_owner_ids()) == 22
        assert returned == [{"user_id"}] * 22


def test_sqlite_usage_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SQLiteStore(str(tmp_path / "sandbox.db"))
    with store._conn() as connection:
        plan = connection.execute("EXPLAIN QUERY PLAN SELECT id FROM sandbox_runs WHERE user_id = ?", ("B",))
        assert any("idx_sandbox_runs_user_id" in row["detail"] for row in plan)
    _seed(store)
    _check_transfer(store, monkeypatch)
    _check_pages(store)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_postgres_usage_pages(isolated_test_environment: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, db_name = isolated_test_environment
    dsn = os.environ["TEST_DATABASE_URL"]
    assert urlsplit(dsn).path == f"/{db_name}"
    store = PostgresStore(dsn)
    with store._conn() as connection:
        index = connection.execute(
            "SELECT indexdef FROM pg_indexes WHERE tablename = 'sandbox_runs' AND indexname = 'idx_sandbox_runs_user_id'"
        ).fetchone()
        assert index and "(user_id)" in index["indexdef"]
    _seed(store)
    _check_transfer(store, monkeypatch)
    _check_pages(store)


def test_reconciliation_reads_only_owner_ids(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    store = InMemoryStore()
    for index in range(501):
        store.put_run(str(index), RunStatus(str(index), RunPhase.completed))
    store.increment_user_artifact_bytes("ghost", 8)
    monkeypatch.setattr(store, "list_usage", lambda **kwargs: pytest.fail("reconciliation requested log aggregates"))
    orch = SandboxOrchestrator()
    monkeypatch.setattr(orch, "_store", store)
    monkeypatch.setattr(orch, "_artifact_root", lambda: tmp_path)
    summary = orch.reconcile_artifact_usage()
    assert summary["scanned_users"] == 502
    assert store.get_user_artifact_bytes("ghost") == 0


@pytest.mark.asyncio
async def test_usage_endpoint_offloads_page_and_count(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_thread = threading.get_ident()
    store = InMemoryStore()
    _seed(store)

    def tracked(method):
        def execute(**kwargs):
            assert threading.get_ident() != loop_thread
            return method(**kwargs)

        return execute

    monkeypatch.setattr(store, "list_usage", tracked(store.list_usage))
    monkeypatch.setattr(store, "count_usage", tracked(store.count_usage))
    monkeypatch.setattr(default_service.sandbox_service._orch, "_store", store)
    response = await admin_usage(user_id=None, limit=1, offset=1, sort="asc")
    assert (response.total, response.has_more, response.items[0].user_id) == (22, True, "B")


@pytest.mark.parametrize("json1", [True, False])
def test_sqlite_malformed_usage_and_json1_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, json1: bool
) -> None:
    """Malformed payloads count as runs with zero log bytes, even without JSON1."""
    store = SQLiteStore(str(tmp_path / "sandbox.db"))
    _seed(store)
    with store._conn() as connection:
        connection.execute("UPDATE sandbox_runs SET resource_usage = ? WHERE id = ?", ("{", "b-2"))

    class NoJson(sqlite3.Connection):
        def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
            if "json_valid(" in sql:
                raise sqlite3.OperationalError("no such function: json_valid")
            return super().execute(sql, parameters)

    def fallback_connection() -> sqlite3.Connection:
        connection = sqlite3.connect(store.db_path, factory=NoJson)
        connection.row_factory = sqlite3.Row
        return connection

    if not json1:
        monkeypatch.setattr(store, "_conn", fallback_connection)
    _check_transfer(store, monkeypatch)
    _check_pages(store)
