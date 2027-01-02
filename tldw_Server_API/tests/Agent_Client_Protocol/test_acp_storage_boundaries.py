"""ACP metadata costs and SQLite worker ownership under load."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoints
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient
from tldw_Server_API.app.core.DB_Management import ACP_Audit_DB
from tldw_Server_API.app.core.DB_Management.ACP_Audit_DB import ACPAuditDB
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services import admin_acp_sessions_service
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class TracedSessions(ACPSessionsDB):
    """Trace each thread's actual SELECT statements, including bulk reads."""

    def __init__(self, path):
        super().__init__(str(path))
        self.reads = []
        self.threads = set()

    def _get_conn(self):
        connection = super()._get_conn()
        self.threads.add(threading.get_ident())
        connection.set_trace_callback(self.trace)
        return connection

    def trace(self, statement):
        if statement.lstrip().upper().startswith("SELECT"):
            self.reads.append(statement.lower())


async def test_metadata_read_cost_and_runtime_fingerprint(tmp_path, monkeypatch):
    db = TracedSessions(tmp_path / "sessions.db")
    store = ACPSessionStore(db)
    db.register_session("long", 711, policy_snapshot_fingerprint="current")
    for _ in range(80):
        db.record_prompt("long", [{"content": "question"}], {"content": "reply", "usage": {"total_tokens": 7}})
    db.close()
    db.reads.clear()

    runner = ACPRunnerClient(ACPRunnerConfig(command="unused"))
    monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
    monkeypatch.setattr(ACP_Audit_DB, "_audit_db", ACPAuditDB(str(tmp_path / "audit.db")))
    import time

    snapshot = SimpleNamespace(policy_snapshot_fingerprint="current", user_id=711)
    runner._runtime_policy_snapshots["long"] = snapshot
    runner._policy_deadlines["long"] = time.monotonic() + 60.0
    for _ in range(6):
        await endpoints._enforce_acp_prompt_guards(session_id="long", user_id=711)
        assert await runner._get_runtime_policy_snapshot("long") is snapshot

    assert not any("session_messages" in sql for sql in db.reads)
    assert len([sql for sql in db.reads if "from sessions" in sql]) == 18
    usage = await endpoints.acp_session_usage("long", user=SimpleNamespace(id=711))
    assert (usage.message_count, usage.usage.total_tokens) == (160, 560)
    with pytest.raises(HTTPException) as denied:
        await endpoints.acp_session_usage("long", user=SimpleNamespace(id=712))
    assert denied.value.status_code == 404

    await store.update_policy_snapshot_state(
        "long", policy_snapshot_fingerprint="changed", policy_snapshot_version=None,
        policy_snapshot_refreshed_at=None, policy_summary=None, policy_provenance_summary=None,
        policy_refresh_error=None,
    )

    async def refresh(session_id, *, session_store, session_record):
        return session_record.policy_snapshot_fingerprint

    monkeypatch.setattr(runner, "_refresh_runtime_policy_snapshot", refresh)
    assert await runner._get_runtime_policy_snapshot("long") == "changed"
    assert not any("session_messages" in sql for sql in db.reads)
    assert len((await store.get_session("long")).messages) == 160


async def test_worker_connections_and_rollback(tmp_path):
    db = TracedSessions(tmp_path / "sessions.db")
    store = ACPSessionStore(db)
    await store.register_session("main", user_id=17, agent_type="test")
    with pytest.raises(TypeError):
        await store.record_prompt("main", [{"content": "rollback"}], {"bad": object()})
    await store.record_prompt("main", [{"content": "first"}], {"content": "second"})
    child = await store.fork_session("main", "child", 1, 17)
    assert [m["content"] for m in child.messages] == ["first", "second"]
    assert (await store.list_sessions(user_id=17))[1] == 2
    assert (await store.get_session("child")).message_count == 2
    assert db.threads and threading.get_ident() not in db.threads


@pytest.mark.parametrize("operation", ["record_prompt", "evict_expired_sessions"])
async def test_blocked_operation_allows_heartbeat_and_ordered_cancel(tmp_path, monkeypatch, operation):
    db = TracedSessions(tmp_path / "sessions.db")
    store = ACPSessionStore(db)
    await store.register_session("main", user_id=17, agent_type="test")
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original = getattr(db, operation)

    def blocked(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("loop could not release the SQLite worker")
        return original(*args, **kwargs)

    monkeypatch.setattr(db, operation, blocked)
    if operation == "record_prompt":
        work = store.record_prompt("main", [{"content": "first"}], {"content": "reply"})
    else:
        work = store.run_retention_maintenance(audit_db=ACPAuditDB(str(tmp_path / "audit.db")))
    pending = asyncio.create_task(work)
    try:
        await asyncio.wait_for(entered.wait(), 3)
        assert not pending.done()
        assert (await store.list_sessions(user_id=17))[1] == 1
        if operation == "record_prompt":
            pending.cancel()
            monkeypatch.setattr(db, operation, original)
            following = asyncio.create_task(store.record_prompt("main", [{"content": "next"}], {"content": "end"}))
            await asyncio.sleep(0)
    finally:
        release.set()
    if operation == "record_prompt":
        with pytest.raises(asyncio.CancelledError):
            await pending
        await following
        assert [m["content"] for m in (await store.get_session("main")).messages] == [
            "first", "reply", "next", "end",
        ]
    else:
        assert (await pending)["sessions_evicted"] == 0


async def test_cancellation_during_fork_leaves_no_active_orphan(tmp_path, monkeypatch):
    db = TracedSessions(tmp_path / "sessions.db")
    store = ACPSessionStore(db)
    await store.register_session("main", user_id=17, agent_type="test")
    await store.record_prompt("main", [], {"content": "seed"})
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original = db.get_messages

    def pause_child(session_id):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("fork did not resume")
        return original(session_id)

    monkeypatch.setattr(db, "get_messages", pause_child)
    pending = asyncio.create_task(store.fork_session("main", "child", 0, 17))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        pending.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    child = await store.get_session_metadata("child")
    assert child is None or child.status == "closed"
    active, count = await store.list_sessions(user_id=17, status="active")
    assert (count, [record.session_id for record in active]) == (1, ["main"])


async def test_budget_denial_uses_only_durable_counters(tmp_path, monkeypatch):
    db = TracedSessions(tmp_path / "sessions.db")
    store = ACPSessionStore(db)
    budget = 4
    await store.register_session(
        "limited", user_id=18, agent_type="test", token_budget=budget, auto_terminate_at_budget=True,
    )
    await store.record_prompt("limited", [], {"content": "reply", "usage": {"total_tokens": 5}})
    assert await store.check_and_enforce_budget("limited")

    monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
    db.reads.clear()
    with pytest.raises(HTTPException) as denied:
        await endpoints._enforce_acp_prompt_guards(session_id="limited", user_id=18)
    assert denied.value.status_code == 429
    assert denied.value.detail == {
        "code": "budget_exhausted", "message": "Session token budget has been exhausted",
        "token_budget": budget, "total_tokens": 5,
    }
    assert not any("session_messages" in sql for sql in db.reads)
