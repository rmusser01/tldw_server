"""Query and ownership regressions for orchestration read models."""

import sqlite3
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp
from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as routes
from tldw_Server_API.app.core.Agent_Orchestration import db_factory
from tldw_Server_API.app.core.Agent_Orchestration.models import TaskStatus
from tldw_Server_API.app.core.DB_Management import ACP_Audit_DB
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB
from tldw_Server_API.app.services import admin_acp_sessions_service as sessions

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _trace_reads(monkeypatch: pytest.MonkeyPatch, store: Any) -> list[tuple[int, str]]:
    """Collect statements on each thread-local connection used by the request."""
    connect = store._get_conn
    calls = []

    def record(sql: str) -> None:
        if sql.lstrip().upper().startswith(("SELECT", "WITH")):
            calls.append((get_ident(), " ".join(sql.lower().split())))

    def traced() -> Any:
        conn = connect()
        conn.set_trace_callback(record)
        return conn

    monkeypatch.setattr(store, "_get_conn", traced)
    return calls


class _CountingAudit(ACP_Audit_DB.ACPAuditDB):
    """Observe flushes without replacing the writer."""

    def __init__(self, path: Path) -> None:
        super().__init__(db_path=str(path), hot_cache_size=3)
        self.flush_threads: list[int] = []

    def flush(self) -> int:
        self.flush_threads.append(get_ident())
        return super().flush()


@pytest.fixture
def project_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> OrchestrationDB:
    """Bind the orchestration routes to a real per-test project store."""
    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    monkeypatch.setattr(db_factory, "get_orchestration_db", lambda _: db)
    return db


async def test_project_page_batches_status_totals(project_db: OrchestrationDB, monkeypatch: pytest.MonkeyPatch) -> None:
    db = project_db
    try:
        projects = [db.create_project(name=f"Project {i}") for i in range(100)]
        db.create_task(projects[0].id, title="Open")
        task = db.create_task(projects[0].id, title="Running")
        db.transition_task(task.id, TaskStatus.IN_PROGRESS)
        db.create_task(projects[-1].id, title="Last")
        expected = {p.id: db.get_project_summary(p.id) for p in projects}
        reads = _trace_reads(monkeypatch, db)
        rows = await routes.list_projects(
            workspace_id=None,
            unbound=False,
            canonical_workspace_id=None,
            canonical_workspace_source="research_workspace",
            user=SimpleNamespace(id=1),
        )
        assert {row.id: row.task_summary for row in rows} == expected
        aggregates = [sql for _, sql in reads if "from tasks" in sql]
        assert len(aggregates) == 1
        assert "count(" in aggregates[0] and "select *" not in aggregates[0]
    finally:
        db.close()


@pytest.mark.parametrize("mode", ["full", "redacted"])
async def test_retained_counts_batch_owned_sessions(
    project_db: OrchestrationDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    db = project_db
    session_db = ACPSessionsDB(str(tmp_path / "sessions.db"))
    store = sessions.ACPSessionStore(db=session_db)
    audit = _CountingAudit(tmp_path / "audit.db")
    monkeypatch.setattr(ACP_Audit_DB, "get_acp_audit_db", lambda: audit)

    async def get_store() -> sessions.ACPSessionStore:
        return store

    monkeypatch.setattr(sessions, "get_acp_session_store", get_store)
    try:
        project = db.create_project(name="History")
        task = db.create_task(project.id, title="Summary")
        ids = [f"session-{n}" for n in range(49)]
        for key in ids:
            session_db.register_session(key, user_id=2 if key == ids[-1] else 1)
        for key in [*ids, ids[0]]:
            run = db.create_run(task.id, session_id=key, agent_type="codex")
            db.complete_run(run.id, result_summary="Done")

        for i in range(5003):
            event = audit.record_event(action="event", session_id=ids[0], user_id=1, metadata={"i": i, "b": 1})
        audit.record_event(action="other", session_id=ids[0], user_id=2)
        audit.record_event(action="other", session_id=ids[-1], user_id=2)
        audit.flush()
        pending = audit.record_event(action="pending", session_id=ids[0], user_id=1)
        expired = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
        # One duplicate with reordered JSON, one new payload, and a memory-only event.
        hot = deque(
            [
                dict(event, metadata={"b": 1, "i": 5002}),
                dict(event, metadata={"i": 0}),
                pending,
                dict(pending, action="memory"),
                dict(pending, action="old", timestamp=expired),
            ]
        )
        monkeypatch.setattr(acp, "_ACP_AUDIT_EVENTS", hot)
        reads = _trace_reads(monkeypatch, audit)
        session_reads = _trace_reads(monkeypatch, session_db)
        audit.flush_threads.clear()
        response = await routes.get_task(task_id=task.id, run_summary_mode=mode, user=SimpleNamespace(id=1))
        assert len(response.runs) == 50
        for row in response.runs:
            assert row["history"]["audit_event_count"] == (5006 if row["session_id"] == ids[0] else 0)
        assert len(audit.flush_threads) == 1 and audit.flush_threads[0] != get_ident()
        assert len(reads) == 1
        assert len(session_reads) == 2
        assert all(thread != get_ident() for thread, _ in reads + session_reads)
    finally:
        audit.close()
        session_db.close()
        db.close()


async def test_failed_flush_counts_pending_events_beyond_hot_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A temporary writer failure cannot drop earlier pending events from the count."""
    audit = _CountingAudit(tmp_path / "pending.db")
    try:
        audit.record_event(action="old", session_id="owned", user_id=1)
        audit.flush()
        with audit._get_conn() as conn:
            conn.execute("UPDATE acp_audit_events SET created_at = 0")
        for n in range(6):
            audit.record_event(action=f"pending-{n}", session_id="owned", user_id=1)
        with monkeypatch.context() as overrides:
            overrides.setattr(audit, "flush", lambda: 0)
            assert audit.count_session_events({"owned"}, 1, []) == {"owned": 6}
        assert audit.count_session_events({"owned"}, 1, []) == {"owned": 6}
    finally:
        audit.close()


async def test_unavailable_audit_storage_keeps_distinct_in_memory_counts(tmp_path: Path) -> None:
    """Retain best-effort history while the database directory is unavailable."""
    parent = tmp_path / "file"
    parent.touch()
    audit = _CountingAudit(parent / "unavailable.db")
    event = audit.record_event(action="pending", session_id="owned", user_id=1)
    memory = [event, dict(event, action="new"), dict(event, action="other", user_id=2)]
    assert audit.count_session_events({"owned"}, 1, memory) == {"owned": 2}


@pytest.mark.parametrize("origin", ["input", "receipt", "hot_cache", "endpoint", "history"])
async def test_audit_counts_ignore_mutations_to_external_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    """A caller editing nested metadata must not manufacture a second retained identity."""
    audit = _CountingAudit(tmp_path / "snapshot.db")
    monkeypatch.setattr(ACP_Audit_DB, "get_acp_audit_db", lambda: audit)
    monkeypatch.setattr(acp, "_ACP_AUDIT_EVENTS", deque(maxlen=100))
    try:
        metadata = {"job": {"steps": [1]}}
        record = acp._acp_record_audit_event if origin in {"endpoint", "history"} else audit.record_event
        receipt = record(action="task", user_id=1, session_id="owned", metadata=metadata)
        if origin == "input":
            metadata["job"]["steps"].append(2)
        elif origin == "hot_cache":
            audit.get_hot_cache(session_id="owned")[0]["metadata"]["job"]["steps"].append(2)
        elif origin == "history":
            acp._acp_list_audit_events(session_id="owned")[0]["metadata"]["job"]["steps"].append(2)
        else:
            receipt["metadata"]["job"]["steps"].append(2)

        assert acp._acp_count_audit_events(session_ids={"owned"}, user_id=1) == {"owned": 1}
        history = acp._acp_list_audit_events(session_id="owned")
        assert [row["metadata"] for row in history] == [{"job": {"steps": [1]}}]
    finally:
        audit.close()


async def test_project_page_with_more_workspaces_than_bind_slots(
    project_db: OrchestrationDB, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workspace hydration must remain bounded just like the task aggregate."""
    db = project_db
    connect = db._get_conn

    def limited_connection() -> sqlite3.Connection:
        conn = connect()
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 8)
        return conn

    try:
        expected = {}
        for index in range(12):
            workspace = db.create_workspace(name=f"Workspace {index}", root_path=str(tmp_path / str(index)))
            project = db.create_project(name=f"Project {index}", workspace_id=workspace.id)
            if index % 2:
                db.create_task(project.id, title="Pending")
            expected[project.id] = (workspace.id, index % 2)
        monkeypatch.setattr(db, "_get_conn", limited_connection)
        reads = _trace_reads(monkeypatch, db)
        rows = await routes.list_projects(
            workspace_id=None,
            unbound=False,
            canonical_workspace_id=None,
            canonical_workspace_source="research_workspace",
            user=SimpleNamespace(id=1),
        )
        assert {r.id: (r.workspace_id, r.task_summary["total_tasks"]) for r in rows} == expected
        assert len([sql for _, sql in reads if "from acp_workspaces" in sql]) == 1
        assert len([sql for _, sql in reads if "from tasks" in sql]) == 1
    finally:
        db.close()
