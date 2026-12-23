"""Reconciliation snapshots and late changes through independent Sandbox stores."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

from tldw_Server_API.app.core.Sandbox import service, vz_reconciliation
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RunStatus
from tldw_Server_API.app.core.Sandbox.store import InMemoryStore, PostgresStore, SandboxStore, SQLiteStore

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)
pytestmark = pytest.mark.integration


def _control(store: SandboxStore, session_id: str, vm_id: str | None = None) -> None:
    store.put_vz_session_control(
        session_id=session_id,
        runtime="vz_linux",
        vm_id=vm_id or session_id,
        template_id="bundle",
        workspace_mount=None,
        agent_ready=True,
    )


def _run(store: SandboxStore, session_id: str, phase: RunPhase) -> None:
    store.put_run("user", RunStatus(id=f"{session_id}-{phase.value}", session_id=session_id, phase=phase))


def _trace_statements(store: SQLiteStore | PostgresStore, patch: pytest.MonkeyPatch, statements: list[str]) -> None:
    """Capture every statement on the reader, including repeated reads on one connection."""
    connect = store._conn

    @contextmanager
    def traced_connect():
        with connect() as connection:
            if isinstance(connection, sqlite3.Connection):
                connection.set_trace_callback(statements.append)
            else:
                import psycopg

                class TracedCursor(psycopg.Cursor):
                    def execute(self, query, *args, **kwargs):
                        statements.append(str(query))
                        return super().execute(query, *args, **kwargs)

                connection.cursor_factory = TracedCursor
            yield connection

    patch.setattr(store, "_conn", traced_connect)


def _verify_activity(reader: SandboxStore, writer: SandboxStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise one read-only snapshot and an independently guarded mutating pass."""
    svc = service.SandboxService()
    svc._orch._store = reader
    sessions = ("healthy", "queued", "starting", "running", "completed", "late", "changed", "unhealthy")
    for session_id in sessions:
        _control(writer, session_id)
    for phase in (RunPhase.queued, RunPhase.starting, RunPhase.running, RunPhase.completed):
        _run(writer, phase.value, phase)
    _run(writer, "running", RunPhase.queued)
    _run(writer, "healthy", RunPhase.running)
    _run(writer, "no-vz-control", RunPhase.queued)
    live = SimpleNamespace(
        vms=[
            SimpleNamespace(vm_id="healthy", healthy=True),
            SimpleNamespace(vm_id="starting", healthy=False),
            SimpleNamespace(vm_id="unhealthy", healthy=False),
            SimpleNamespace(vm_id="unknown", healthy=False),
        ]
    )
    monkeypatch.setattr(service, "probe_helper", lambda: {"ready": True})
    monkeypatch.setattr(
        vz_reconciliation, "MacOSVirtualizationHelperClient", lambda: SimpleNamespace(list_vms=lambda: live)
    )
    before = reader.list_vz_session_controls()
    with monkeypatch.context() as trace:
        statements: list[str] = []
        if isinstance(reader, (SQLiteStore, PostgresStore)):
            _trace_statements(reader, trace, statements)
        else:

            def reject_per_session_count(**kwargs):
                pytest.fail("Reconciliation counted one session at a time")

            trace.setattr(reader, "count_runs", reject_per_session_count)

        plan = svc.repair_macos_reconciliation(dry_run=True, terminate_orphaned_vms=True)
        if not isinstance(reader, InMemoryStore):
            assert len(statements) == 1
            assert "GROUP BY" in statements[0].upper()

    counts = {row["id"]: row["active_runs"] for row in reader.list_vz_session_controls_with_activity()}
    assert set(counts) == set(sessions)
    assert counts["running"] == 2
    assert counts["completed"] == 0
    assert reader.list_vz_session_controls() == before
    assert plan["summary"]["skipped_active_sessions"] == 3
    assert plan["summary"]["stale_session_controls"] == 3
    assert plan["summary"]["unhealthy_session_controls"] == 1
    actions = {action["session_id"]: action for action in plan["actions"]}
    assert "healthy" not in actions
    assert actions[None]["termination_eligible"] is False
    assert actions["completed"]["status"] == "planned"
    assert actions["starting"]["status"] == "skipped"
    assert actions["unhealthy"]["status"] == "planned"

    collect = service.collect_vz_reconciliation

    def after_snapshot(*args, **kwargs):
        result = collect(*args, **kwargs)
        _run(writer, "late", RunPhase.queued)
        _control(writer, "changed", "replacement")
        return result

    monkeypatch.setattr(service, "collect_vz_reconciliation", after_snapshot)
    repaired = svc.repair_macos_reconciliation(dry_run=False, terminate_orphaned_vms=True)
    actions = {action["session_id"]: action for action in repaired["actions"]}
    assert actions["late"]["reason"] == "active_session"
    assert actions["late"]["status"] == "skipped"
    assert repaired["summary"]["skipped_active_sessions"] == 4
    assert repaired["summary"]["deleted_session_controls"] == 2
    assert reader.get_vz_session_control("late") is not None
    assert reader.get_vz_session_control("changed")["vm_id"] == "replacement"
    assert reader.get_vz_session_control("unhealthy") is None
    assert reader.get_vz_session_control("completed") is None
    assert reader.get_vz_session_control("running") is not None


def test_memory_vz_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryStore()
    _verify_activity(store, store, monkeypatch)


def test_sqlite_vz_activity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "vz.db")
    _verify_activity(SQLiteStore(path), SQLiteStore(path), monkeypatch)


@pytest.mark.asyncio
async def test_postgres_vz_activity(isolated_test_environment: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _, database = isolated_test_environment
    dsn = os.environ["TEST_DATABASE_URL"]
    assert urlsplit(dsn).path == f"/{database}"
    _verify_activity(PostgresStore(dsn), PostgresStore(dsn), monkeypatch)
