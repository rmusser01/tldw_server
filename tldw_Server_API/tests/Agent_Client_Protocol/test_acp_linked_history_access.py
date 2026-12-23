"""Task 8 tests: linked history access guards, expiry enforcement, and generic fork denial."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_endpoints
from tldw_Server_API.app.api.v1.endpoints import agent_orchestration
from tldw_Server_API.app.api.v1.endpoints.admin import admin_acp_agents
from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import ACPSessionForkRequest
from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.sse_consumer import SSEConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import (
    SessionEventBus,
    get_session_event_bus,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind
from tldw_Server_API.app.core.Agent_Client_Protocol.execution_health import summarize_execution_health
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import (
    BranchRef,
    LinkedACPError,
    LinkedCapacityLimits,
    SourceCut,
    compute_source_cut_fingerprint,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    REQUIRED_CHECKS,
    MacroRuntimeProfile,
    build_launch_fingerprint,
)
from tldw_Server_API.app.core.Chat_Macros.acp_branch_runner import ChatMacroACPBranchRunner
from tldw_Server_API.app.core.DB_Management.acp_linked_store import ACPLinkedStore
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.acp_linked_session_service import ACPLinkedSessionService
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.unit


def _limits(**overrides: int) -> LinkedCapacityLimits:
    defaults = {
        "owner_history_bytes": 65536,
        "global_history_bytes": 131072,
        "owner_copies": 8,
        "global_copies": 16,
        "owner_receipts": 32,
        "global_receipts": 64,
        "owner_runtime_slots": 4,
        "global_runtime_slots": 8,
        "receipt_replay_seconds": 3600,
    }
    defaults.update(overrides)
    return LinkedCapacityLimits(**defaults)


def _eligible_profile() -> tuple[MacroRuntimeProfile, str]:
    fp = build_launch_fingerprint(
        profile_key="reviewed-local",
        agent_version="1.2.3",
        runner_version="4.5.6",
        backend="acp_downstream",
        config_fingerprint="cfg-sha256-task8",
    )
    return (
        MacroRuntimeProfile(
            profile_key="reviewed-local",
            agent_version="1.2.3",
            runner_version="4.5.6",
            backend="acp_downstream",
            launch_fingerprint=fp,
            proof_ref="proof-task8",
            verified_checks=REQUIRED_CHECKS,
        ),
        fp,
    )


class _FakeOwnerRuntime:
    def __init__(self) -> None:
        self.created_session_ids: list[str] = []
        self.closed_session_ids: list[str] = []
        self.prompt_session_ids: list[str] = []
        self.commands: list[Any] = []

    async def request(self, command: Any) -> dict[str, Any]:
        self.commands.append(command)
        if command.method == "create":
            self.created_session_ids.append(command.session_id)
            return {
                "created": True,
                "session_id": command.session_id,
                "owner_id": command.owner_id,
                "epoch": command.epoch,
                "cleanup_handle": f"handle-{command.session_id}",
            }
        if command.method == "prompt":
            self.prompt_session_ids.append(command.session_id)
            return {
                "status": "completed",
                "events": [{"epoch": command.epoch, "sequence": 1, "text": "ok"}],
                "barrier_sequence": 1,
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            }
        if command.method == "cancel":
            return {"cancelled": True}
        if command.method == "close":
            self.closed_session_ids.append(command.session_id)
            return {"runtime_stopped": True, "resources_destroyed": True}
        return {"ok": True}


class _FakeRunnerClient:
    def __init__(self, *, allowed_user_id: int = 1) -> None:
        self.allowed_user_id = allowed_user_id
        self.agent_capabilities: dict[str, Any] = {}
        self.create_session_calls: list[dict[str, Any]] = []
        self.pop_updates_calls: list[str] = []
        self.ws_callbacks: dict[str, list[Any]] = {}
        self.closed: list[str] = []

    async def verify_session_access(self, session_id: str, user_id: int) -> bool:
        del session_id
        return int(user_id) == self.allowed_user_id

    async def create_session(self, cwd: str, mcp_servers: list[Any] | None = None, **kwargs: Any) -> str:
        sid = f"forked-{len(self.create_session_calls) + 1}"
        self.create_session_calls.append({"cwd": cwd, "mcp_servers": mcp_servers, **kwargs})
        return sid

    async def close_session(self, session_id: str) -> None:
        self.closed.append(session_id)

    def has_websocket_connections(self, session_id: str) -> bool:
        return bool(self.ws_callbacks.get(session_id))

    def pop_updates(self, session_id: str, limit: int = 100) -> list[dict[str, Any]]:
        del limit
        self.pop_updates_calls.append(session_id)
        return [{"type": "message", "content": "SECRET-UPDATE-BUFFER"}]

    async def register_websocket(self, session_id: str, callback: Any) -> None:
        self.ws_callbacks.setdefault(session_id, []).append(callback)
        return None

    async def unregister_websocket(self, session_id: str, callback: Any) -> None:
        callbacks = self.ws_callbacks.get(session_id, [])
        if callback in callbacks:
            callbacks.remove(callback)

    async def broadcast(self, session_id: str, message: dict[str, Any]) -> None:
        for cb in list(self.ws_callbacks.get(session_id, [])):
            await cb(message)


def _seed_source_messages(
    db: ACPSessionsDB,
    *,
    session_id: str,
    user_id: int,
    messages: list[dict[str, str]],
    stamp: datetime,
    cwd: str = "workspace/src",
) -> SourceCut:
    iso = stamp.isoformat()
    db.register_session(session_id, user_id=user_id, agent_type="custom", name=f"src-{session_id}", cwd=cwd)
    conn = db._get_conn()
    conn.execute(
        "UPDATE sessions SET status = 'closed', created_at = ?, last_activity_at = ?, "
        "linked_conversation_activity_at = ?, message_count = ? WHERE session_id = ?",
        (iso, iso, iso, len(messages), session_id),
    )
    for idx, msg in enumerate(messages):
        conn.execute(
            "INSERT INTO session_messages (session_id, message_index, role, content, timestamp, raw_data) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, idx, msg["role"], msg["content"], iso, json.dumps(msg)),
        )
    conn.commit()
    return SourceCut(
        session_id=session_id,
        message_index=len(messages) - 1,
        fingerprint=compute_source_cut_fingerprint(messages),
    )


def _make_linked_env(
    tmp_path: Path,
    *,
    user_id: int = 1,
    retention_days: int = 7,
    deny_scope: list[bool] | None = None,
) -> dict[str, Any]:
    now_box = [datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)]
    db = ACPSessionsDB(db_path=str(tmp_path / "task8.db"))
    linked_store = ACPLinkedStore(db)
    session_store = ACPSessionStore(db=db)
    session_store.configure_retention(session_retention_days=retention_days)
    session_store._clock = lambda: now_box[0]
    fake_runtime = _FakeOwnerRuntime()
    auth_calls: list[tuple[int, str | None, str]] = []

    async def _authorizer(uid: int, branch: BranchRef, sid: str | None, action: str) -> None:
        del branch
        auth_calls.append((uid, sid, action))
        if deny_scope and deny_scope[0]:
            raise PermissionError("scope revoked secret details")

    service = ACPLinkedSessionService(
        linked_store,
        fake_runtime,
        _authorizer,
        lambda: now_box[0],
        _limits(),
        profile_provider=_eligible_profile,
        retention_days=retention_days,
        max_turn_bytes=4096,
    )
    service.bind_to_session_store(session_store)
    return {
        "db": db,
        "linked_store": linked_store,
        "session_store": session_store,
        "linked_service": service,
        "fake_runtime": fake_runtime,
        "now_box": now_box,
        "auth_calls": auth_calls,
        "user_id": user_id,
    }


async def _open_active_linked(
    env: dict[str, Any],
    *,
    run_id: str = "run-1",
    branch_id: str = "branch-1",
    source_id: str = "src-1",
    marker: str = "MARKER-EXPIRED-PAYLOAD-987",
) -> Any:
    cut = _seed_source_messages(
        env["db"],
        session_id=source_id,
        user_id=env["user_id"],
        messages=[
            {"role": "user", "content": f"Prompt {marker}"},
            {"role": "assistant", "content": f"Reply {marker}"},
        ],
        stamp=env["now_box"][0],
    )
    branch = BranchRef(user_id=env["user_id"], run_id=run_id, branch_id=branch_id)
    claim = env["linked_store"].claim_operation(branch, 0, 0, f"create-{run_id}-{branch_id}", "create", f"fp-{run_id}")
    return await env["linked_service"].create_child(env["user_id"], claim.receipt_id, cut, mode="interactive")


def test_linked_generic_fork_denies_before_allocation(tmp_path: Path) -> None:
    env = _make_linked_env(tmp_path)
    try:
        active_linked_session = asyncio.run(_open_active_linked(env))
        linked_service = env["linked_service"]
        fake_runtime = env["fake_runtime"]
        before = len(fake_runtime.created_session_ids)
        with pytest.raises(LinkedACPError, match="linked_session_fork_unsupported"):
            linked_service.assert_generic_fork_supported(active_linked_session.session_id)
        assert len(fake_runtime.created_session_ids) == before
    finally:
        env["db"].close()


@pytest.mark.asyncio
async def test_api_fork_denies_linked_session_before_allocation_and_preserves_unlinked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_linked_env(tmp_path, user_id=1)
    try:
        created = await _open_active_linked(env, marker="MARKER-FORK")
        linked_sid = created.session_id
        ord_cut = _seed_source_messages(
            env["db"],
            session_id="ordinary-src",
            user_id=1,
            messages=[
                {"role": "user", "content": "Hello ordinary"},
                {"role": "assistant", "content": "Ordinary reply"},
            ],
            stamp=env["now_box"][0],
        )
        assert ord_cut.session_id == "ordinary-src"

        fake_client = _FakeRunnerClient(allowed_user_id=1)
        get_session_calls: list[str] = []
        orig_get_session = env["session_store"].get_session

        async def _spied_get_session(sid: str) -> Any:
            get_session_calls.append(sid)
            return await orig_get_session(sid)

        async def _get_store() -> ACPSessionStore:
            return env["session_store"]

        async def _get_client() -> _FakeRunnerClient:
            return fake_client

        monkeypatch.setattr(acp_endpoints, "get_acp_session_store", _get_store)
        monkeypatch.setattr(acp_endpoints, "get_runner_client", _get_client)
        monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: env["linked_service"])
        monkeypatch.setattr(env["session_store"], "get_session", _spied_get_session)

        user1 = types.SimpleNamespace(id=1)
        user2 = types.SimpleNamespace(id=2)

        # Linked owner gets 409 linked_session_fork_unsupported with zero allocations or transcript reads.
        with pytest.raises(HTTPException) as exc_info:
            await acp_endpoints.acp_session_fork(
                linked_sid,
                ACPSessionForkRequest(message_index=0, name="bad-fork"),
                user=user1,
            )
        assert exc_info.value.status_code == 409
        assert exc_info.value.detail["code"] == "linked_session_fork_unsupported"
        assert fake_client.create_session_calls == []
        assert get_session_calls == []

        # Wrong user gets 404 session_not_found (no cross-user existence oracle).
        with pytest.raises(HTTPException) as other_err:
            await acp_endpoints.acp_session_fork(
                linked_sid,
                ACPSessionForkRequest(message_index=0, name="oracle"),
                user=user2,
            )
        assert other_err.value.status_code == 404
        assert other_err.value.detail == "session_not_found"
        assert fake_client.create_session_calls == []

        # Unwired linked service still fails closed!
        monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: None)
        with pytest.raises(HTTPException) as unwired_err:
            await acp_endpoints.acp_session_fork(
                linked_sid,
                ACPSessionForkRequest(message_index=0, name="unwired-fork"),
                user=user1,
            )
        assert unwired_err.value.status_code == 409
        assert unwired_err.value.detail["code"] == "linked_session_fork_unsupported"
        assert fake_client.create_session_calls == []

        # Defense-in-depth DB transaction check.
        assert env["db"].fork_session(linked_sid, "x-user-fork", 0, user_id=2) is None
        with pytest.raises(LinkedACPError, match="^linked_session_fork_unsupported$"):
            env["db"].fork_session(linked_sid, "same-user-fork", 0, user_id=1)

        # Ordinary unlinked ACP fork still succeeds.
        fork_resp = await acp_endpoints.acp_session_fork(
            "ordinary-src",
            ACPSessionForkRequest(message_index=1, name="ordinary-fork"),
            user=user1,
        )
        assert fork_resp.forked_from == "ordinary-src"
        assert fork_resp.message_count == 2
        assert len(fake_client.create_session_calls) == 1
    finally:
        env["db"].close()


def test_has_macro_origin_direct_lineage_cycle_and_purged_ancestor(tmp_path: Path) -> None:
    db = ACPSessionsDB(db_path=str(tmp_path / "origin.db"))
    try:
        store = ACPLinkedStore(db)
        db.register_session("ordinary", user_id=1)
        assert store.has_macro_origin("ordinary") is False
        assert store.has_macro_origin("missing") is False

        # Direct linked_run_id
        db.register_session("direct-run", user_id=1)
        conn = db._get_conn()
        conn.execute("UPDATE sessions SET linked_run_id = 'r1' WHERE session_id = 'direct-run'")

        # Direct linked_root_session_id without linked_run_id
        db.register_session("direct-root", user_id=1)
        conn.execute("UPDATE sessions SET linked_root_session_id = 'root-0' WHERE session_id = 'direct-root'")

        # Descendant via forked_from -> direct-run
        db.register_session("child-fork", user_id=1, forked_from="direct-run")

        # Descendant via ancestry_chain_json referencing a purged linked ancestor that still has a receipt
        db.register_session("purged-ancestor", user_id=1)
        conn.execute(
            """
            INSERT INTO acp_linked_operation_receipts (
                receipt_id, user_id, run_id, branch_id, generation,
                expected_generation, expected_history_revision, kind,
                idempotency_key, input_fingerprint, state, runtime_state,
                session_id, created_at, updated_at
            ) VALUES ('rcpt-purged', 1, 'r-p', 'b-p', 1, 0, 0, 'create', 'k-p', 'fp-p', 'completed', 'stopped',
                      'purged-ancestor', '2026-09-27T00:00:00+00:00', '2026-09-27T00:00:00+00:00')
            """
        )
        conn.execute("DELETE FROM sessions WHERE session_id = 'purged-ancestor'")
        db.register_session("desc-purged", user_id=1)
        conn.execute(
            "UPDATE sessions SET ancestry_chain_json = ? WHERE session_id = 'desc-purged'",
            (json.dumps(["purged-ancestor"]),),
        )

        # Unlinked cycle must terminate cleanly and return False.
        db.register_session("cyc-a", user_id=1, forked_from="cyc-b")
        db.register_session("cyc-b", user_id=1, forked_from="cyc-a")
        conn.commit()

        assert store.has_macro_origin("direct-run") is True
        assert store.has_macro_origin("direct-root") is True
        assert store.has_macro_origin("child-fork") is True
        assert store.has_macro_origin("desc-purged") is True
        assert store.has_macro_origin("cyc-a") is False
    finally:
        db.close()


@pytest.mark.asyncio
async def test_expired_bootstrap_refused_and_stops_unused_runtime(tmp_path: Path) -> None:
    env = _make_linked_env(tmp_path, user_id=1, retention_days=7)
    try:
        created = await _open_active_linked(env, marker="MARKER-BOOTSTRAP")
        # Advance clock past 7-day retention after Open but before first prompt.
        env["now_box"][0] = env["now_box"][0] + timedelta(days=7)
        with pytest.raises(LinkedACPError, match="^history_expired$"):
            await env["linked_service"].prompt(
                1,
                created.session_id,
                created.generation,
                "first-after-expiry",
                [{"role": "user", "content": "continue"}],
            )
        assert env["fake_runtime"].prompt_session_ids == []
        assert created.session_id in env["fake_runtime"].closed_session_ids
        assert env["linked_store"].is_session_teardown_verified(created.session_id) is True
    finally:
        env["db"].close()


@pytest.mark.asyncio
async def test_expired_linked_rest_reads_redact_detail_and_deny_content_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deny_scope = [False]
    env = _make_linked_env(tmp_path, user_id=1, retention_days=7, deny_scope=deny_scope)
    try:
        marker = "MARKER-EXPIRED-PAYLOAD-987"
        created = await _open_active_linked(env, marker=marker)
        sid = created.session_id
        # Expire pre-purge: raw rows remain in session_messages.
        env["now_box"][0] = env["now_box"][0] + timedelta(days=8)

        fake_client = _FakeRunnerClient(allowed_user_id=1)

        async def _get_store() -> ACPSessionStore:
            return env["session_store"]

        async def _get_client() -> _FakeRunnerClient:
            return fake_client

        monkeypatch.setattr(acp_endpoints, "get_acp_session_store", _get_store)
        monkeypatch.setattr(acp_endpoints, "get_runner_client", _get_client)
        monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: env["linked_service"])

        user1 = types.SimpleNamespace(id=1)
        user2 = types.SimpleNamespace(id=2)

        for service_fn in (lambda: env["linked_service"], lambda: None):
            monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", service_fn)
            detail = await acp_endpoints.acp_session_detail(sid, redacted=False, user=user1)
            detail_json = detail.model_dump_json()
            assert detail.messages == []
            assert detail.linked_history_status == "expired"
            assert detail.session_id == sid
            assert detail.fork_lineage
            assert marker not in detail_json

            detail_redacted = await acp_endpoints.acp_session_detail(sid, redacted=True, user=user1)
            assert detail_redacted.messages == []
            assert detail_redacted.linked_history_status == "expired"
            assert marker not in detail_redacted.model_dump_json()

            # Wrong owner -> 404.
            with pytest.raises(HTTPException) as wrong_user:
                await acp_endpoints.acp_session_detail(sid, redacted=False, user=user2)
            assert wrong_user.value.status_code == 404

            for route_call in (
                lambda: acp_endpoints.acp_session_events(sid, user=user1),
                lambda: acp_endpoints.acp_session_artifacts(sid, user=user1),
                lambda: acp_endpoints.acp_session_diagnostics(sid, user=user1),
                lambda: acp_endpoints.acp_session_updates(sid, user=user1),
            ):
                with pytest.raises(HTTPException) as exc_info:
                    await route_call()
                assert exc_info.value.status_code == 409
                assert exc_info.value.detail["code"] == "history_expired"
                assert marker not in str(exc_info.value.detail)
            assert fake_client.pop_updates_calls == []

        # Revoked scope -> 403 even on detail.
        monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: env["linked_service"])
        deny_scope[0] = True
        with pytest.raises(HTTPException) as scope_err:
            await acp_endpoints.acp_session_detail(sid, redacted=False, user=user1)
        assert scope_err.value.status_code == 403
        assert scope_err.value.detail["code"] == "permission_denied"
    finally:
        env["db"].close()


@pytest.mark.asyncio
async def test_sse_replay_and_midstream_expiry_terminate_with_typed_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_linked_env(tmp_path, user_id=1, retention_days=7)
    try:
        created = await _open_active_linked(env, marker="MARKER-SSE")
        sid = created.session_id
        ord_sid = "ordinary-sse-1"
        await env["session_store"].register_session(ord_sid, user_id=1)

        fake_client = _FakeRunnerClient(allowed_user_id=1)

        async def _get_store() -> ACPSessionStore:
            return env["session_store"]

        async def _get_client() -> _FakeRunnerClient:
            return fake_client

        monkeypatch.setattr(acp_endpoints, "get_acp_session_store", _get_store)
        monkeypatch.setattr(acp_endpoints, "get_runner_client", _get_client)
        monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: env["linked_service"])

        user1 = types.SimpleNamespace(id=1)

        class _FakeReq:
            async def is_disconnected(self) -> bool:
                return False

        # Live stream emits one authorized event, then expires before emitting the second.
        resp = await acp_endpoints.acp_session_events_stream(_FakeReq(), sid, last_event_id=0, user=user1)
        bus = get_session_event_bus(sid)
        assert bus is not None
        await bus.publish(AgentEvent(kind=AgentEventKind.TERMINAL_OUTPUT, session_id=sid, payload={"text": "ok-before"}))
        gen = resp.body_iterator
        first_chunk = await gen.__anext__()
        assert "ok-before" in first_chunk

        env["now_box"][0] = env["now_box"][0] + timedelta(days=8)
        await bus.publish(
            AgentEvent(kind=AgentEventKind.TERMINAL_OUTPUT, session_id=sid, payload={"text": "SECRET-LIVE-SSE-EVENT"})
        )
        second_chunk = await gen.__anext__()
        assert "event: error" in second_chunk
        assert "history_expired" in second_chunk
        assert "SECRET-LIVE-SSE-EVENT" not in second_chunk
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()
        assert env["linked_store"].is_session_teardown_verified(sid) is True

        # Pre-expired replay refuses with 409 before emitting buffered secret.
        with pytest.raises(HTTPException) as replay_err:
            await acp_endpoints.acp_session_events_stream(_FakeReq(), sid, last_event_id=1, user=user1)
        assert replay_err.value.status_code == 409
        assert replay_err.value.detail["code"] == "history_expired"

        # Ordinary unlinked SSE stream remains untouched.
        ord_bus = SessionEventBus(session_id=ord_sid)
        consumer = SSEConsumer(heartbeat_interval=1.0)
        await consumer.start(ord_bus)
        await ord_bus.publish(
            AgentEvent(kind=AgentEventKind.TERMINAL_OUTPUT, session_id=ord_sid, payload={"text": "ord-ok"})
        )
        ord_line = await consumer.iter_sse_lines().__anext__()
        assert "ord-ok" in ord_line
        await consumer.stop()
    finally:
        env["db"].close()


def test_ws_reconnect_replay_and_midstream_expiry_emit_typed_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import FastAPI

    env = _make_linked_env(tmp_path, user_id=1, retention_days=7)
    try:
        created = asyncio.run(_open_active_linked(env, marker="MARKER-WS"))
        sid = created.session_id
        fake_client = _FakeRunnerClient(allowed_user_id=1)

        async def _get_store() -> ACPSessionStore:
            return env["session_store"]

        async def _get_client() -> _FakeRunnerClient:
            return fake_client

        async def _auth_ws(*args: Any, **kwargs: Any) -> int:
            del args, kwargs
            return 1

        monkeypatch.setattr(acp_endpoints, "get_acp_session_store", _get_store)
        monkeypatch.setattr(acp_endpoints, "get_runner_client", _get_client)
        monkeypatch.setattr(acp_endpoints, "get_acp_linked_session_service", lambda: env["linked_service"])
        monkeypatch.setattr(acp_endpoints, "_authenticate_ws", _auth_ws)

        app = FastAPI()
        app.include_router(acp_endpoints.router, prefix="/api/v1")
        client = TestClient(app)

        with client.websocket_connect(f"/api/v1/acp/sessions/{sid}/stream") as ws:
            connected = ws.receive_json()
            assert connected["type"] == "connected"
            ws.portal.call(
                fake_client.broadcast,
                sid,
                {"type": "update", "text": "ws-before-expiry"},
            )
            first = ws.receive_json()
            assert first["text"] == "ws-before-expiry"

            # Advance clock past retention and attempt to deliver live content.
            env["now_box"][0] = env["now_box"][0] + timedelta(days=8)
            ws.portal.call(
                fake_client.broadcast,
                sid,
                {"type": "update", "text": "SECRET-LIVE-WS-EVENT"},
            )
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "history_expired"
            assert "SECRET-LIVE-WS-EVENT" not in json.dumps(err)

        # Pre-expired reconnect replay refuses with typed error and zero buffered secret.
        replay_called = []
        import tldw_Server_API.app.core.Agent_Client_Protocol.consumers.ws_broadcaster as ws_bc

        async def _spy_replay(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            replay_called.append(True)
            raise AssertionError("start_reconnect_replay must not run for expired linked session")

        monkeypatch.setattr(ws_bc, "start_reconnect_replay", _spy_replay)
        with client.websocket_connect(f"/api/v1/acp/sessions/{sid}/stream?last_sequence=1") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "history_expired"
        assert replay_called == []
    finally:
        env["db"].close()


@pytest.mark.asyncio
async def test_metadata_touches_never_advance_linked_anchor_while_real_turns_do(tmp_path: Path) -> None:
    env = _make_linked_env(tmp_path, user_id=1, retention_days=7)
    try:
        db = env["db"]
        linked_store = env["linked_store"]
        created = await _open_active_linked(env, marker="MARKER-ANCHOR")
        sid = created.session_id
        initial_anchor = env["now_box"][0].isoformat()
        await env["session_store"].register_session("ordinary-meta", user_id=1)
        conn = db._get_conn()
        old_stamp = (env["now_box"][0] - timedelta(days=10)).isoformat()
        conn.execute(
            "UPDATE sessions SET created_at = ?, last_activity_at = ?, linked_conversation_activity_at = ? "
            "WHERE session_id = ?",
            (old_stamp, old_stamp, old_stamp, sid),
        )
        conn.execute("UPDATE sessions SET last_activity_at = ? WHERE session_id = 'ordinary-meta'", (old_stamp,))
        conn.commit()

        # Generic metadata/policy/budget/status/close/usage touches must NOT touch linked last_activity_at or anchor.
        db.update_policy_snapshot_state(
            sid,
            policy_snapshot_version="v2",
            policy_snapshot_fingerprint="fp2",
            policy_snapshot_refreshed_at=initial_anchor,
            policy_summary={"a": 1},
            policy_provenance_summary=None,
            policy_refresh_error=None,
        )
        db.update_activity(sid)
        db.clear_needs_bootstrap(sid)
        db.update_token_usage(sid, 1, 2)
        db.update_session_budget(sid, 100, True)
        db.set_session_status(sid, "closed")
        after_meta = db.get_session(sid)
        assert after_meta is not None
        assert after_meta["linked_conversation_activity_at"] == old_stamp
        assert after_meta["last_activity_at"] == old_stamp

        # Manually bumping mutable last_activity_at without anchor must NOT prevent expiry!
        conn.execute(
            "UPDATE sessions SET last_activity_at = ?, linked_conversation_activity_at = NULL, created_at = ? "
            "WHERE session_id = ?",
            (env["now_box"][0].isoformat(), old_stamp, sid),
        )
        conn.commit()
        with pytest.raises(LinkedACPError, match="^history_expired$"):
            linked_store.read_authorized_history(1, sid, env["now_box"][0], 7 * 86400)

        # UDF and branch runner expiry helper also ignore mutable last_activity_at.
        udf_expired = conn.execute(
            "SELECT acp_linked_session_expired(?, NULL, ?, ?, 3600, 86400)",
            (
                (env["now_box"][0] - timedelta(hours=2)).isoformat(),
                env["now_box"][0].isoformat(),
                env["now_box"][0].isoformat(),
            ),
        ).fetchone()[0]
        assert bool(udf_expired) is True
        runner = ChatMacroACPBranchRunner(env["linked_service"])
        expires_at = runner._compute_expires_at(sid)
        assert expires_at is not None
        assert expires_at == (datetime.fromisoformat(old_stamp) + timedelta(days=7)).isoformat()

        # Ordinary session last_activity_at still advances normally.
        db.update_activity("ordinary-meta")
        ord_after = db.get_session("ordinary-meta")
        assert ord_after is not None and ord_after["last_activity_at"] != old_stamp

        # Real captured turn DOES advance linked_conversation_activity_at.
        fresh = await _open_active_linked(env, run_id="run-turn", branch_id="b-turn", source_id="src-turn")
        env["now_box"][0] = env["now_box"][0] + timedelta(days=3)
        await env["linked_service"].prompt(
            1,
            fresh.session_id,
            fresh.generation,
            "turn-advances",
            [{"role": "user", "content": "real turn"}],
        )
        fresh_meta = linked_store.get_linked_session(fresh.session_id)
        assert fresh_meta is not None
        assert fresh_meta["linked_conversation_activity_at"] == env["now_box"][0].isoformat()
    finally:
        env["db"].close()


@pytest.mark.asyncio
async def test_negative_retention_disables_age_expiry_only(tmp_path: Path) -> None:
    env = _make_linked_env(tmp_path, user_id=1, retention_days=-1)
    try:
        created = await _open_active_linked(env, marker="OLD-BUT-KEEP")
        env["now_box"][0] = env["now_box"][0] + timedelta(days=3650)
        msgs = env["linked_store"].read_authorized_history(1, created.session_id, env["now_box"][0], -1)
        assert len(msgs) == 2
        await env["linked_service"].assert_linked_content_access(1, created.session_id)

        # Wrong owner still refused even with negative retention.
        with pytest.raises(LinkedACPError, match="^session_not_found$"):
            env["linked_store"].read_authorized_history(2, created.session_id, env["now_box"][0], -1)

        # Capacity limits still enforced even with negative retention.
        branch = BranchRef(user_id=1, run_id="run-cap", branch_id="b-cap")
        rcpt = env["linked_store"].claim_operation(branch, 0, 0, "cap-k", "create", "fp-cap")
        with pytest.raises(LinkedACPError, match="^retention_capacity_exceeded$"):
            env["linked_store"].reserve_capacity(rcpt.receipt_id, 100, 1, 1, 1, _limits(owner_copies=1))
    finally:
        env["db"].close()


def test_read_authorized_history_serializes_with_purge_and_reclaim(tmp_path: Path) -> None:
    db_path = str(tmp_path / "serialize.db")
    setup_db = ACPSessionsDB(db_path=db_path)
    try:
        setup_store = ACPLinkedStore(setup_db)
        branch = BranchRef(user_id=1, run_id="run-s", branch_id="b-s")
        now = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)
        cut = _seed_source_messages(
            setup_db,
            session_id="src-s",
            user_id=1,
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
            stamp=now,
        )
        rcpt = setup_store.claim_operation(branch, 0, 0, "c-s", "create", "fp-s")
        setup_store.reserve_capacity(rcpt.receipt_id, 100, 1, 1, 1, _limits())
        setup_store.copy_linked_prefix_session(
            source_cut=cut,
            new_session_id="linked-s",
            branch=branch,
            generation=1,
            mode="interactive",
            now=now,
            retention_days=30,
        )
        setup_store.record_runtime(rcpt.receipt_id, "linked-s", "owner-1", 1)
        from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import StopEvidence

        setup_store.mark_stop(
            rcpt.receipt_id,
            StopEvidence(operation_id=rcpt.receipt_id, runtime_stopped=True, resources_destroyed=True, not_created=False),
        )
        setup_store.mark_generation_refs_reconciled(branch, 1)
    finally:
        setup_db.close()

    barrier = threading.Barrier(2)
    outcomes: dict[str, Any] = {}

    def _reader() -> None:
        rdb = ACPSessionsDB(db_path=db_path)
        try:
            rstore = ACPLinkedStore(rdb)
            barrier.wait(timeout=5)
            try:
                outcomes["read"] = rstore.read_authorized_history(1, "linked-s", now, 30 * 86400)
            except LinkedACPError as exc:
                outcomes["read"] = exc.code
        finally:
            rdb.close()

    def _purger() -> None:
        pdb = ACPSessionsDB(db_path=db_path)
        try:
            pstore = ACPLinkedStore(pdb)
            barrier.wait(timeout=5)
            outcomes["purged"] = pstore.purge_temporary_branch_session("linked-s", now=now)
        finally:
            pdb.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_reader)
        f2 = pool.submit(_purger)
        f1.result(timeout=10)
        f2.result(timeout=10)

    assert outcomes["purged"] is True
    assert outcomes["read"] == "session_not_found" or len(outcomes["read"]) == 2


@pytest.mark.asyncio
async def test_mixed_admin_health_orchestration_and_metadata_callers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_linked_env(tmp_path, user_id=1, retention_days=7)
    try:
        marker = "MARKER-ADMIN-BATCH-456"
        expired = await _open_active_linked(env, run_id="r-old", branch_id="b-old", source_id="src-old", marker=marker)
        env["now_box"][0] = env["now_box"][0] + timedelta(days=8)
        fresh = await _open_active_linked(env, run_id="r-new", branch_id="b-new", source_id="src-new", marker="FRESH-OK")
        await env["session_store"].register_session("ord-mix", user_id=1, agent_type="custom", cwd="workspace/ord")
        await env["session_store"].record_prompt(
            "ord-mix",
            [{"role": "user", "content": "ORDINARY-OK"}],
            {"content": "ORDINARY-REPLY", "reason_code": "runner_timeout"},
        )

        # Bump created_at/last_activity_at so expired is inside the lookback query while its anchor is expired.
        old_anchor = (env["now_box"][0] - timedelta(days=10)).isoformat()
        conn = env["db"]._get_conn()
        conn.execute(
            "UPDATE sessions SET linked_conversation_activity_at = ?, last_activity_at = ? WHERE session_id = ?",
            (old_anchor, env["now_box"][0].isoformat(), expired.session_id),
        )
        conn.commit()

        records = await env["session_store"].list_sessions_with_messages_since(
            since=env["now_box"][0] - timedelta(days=30),
        )
        by_id = {r.session_id: r for r in records}
        assert expired.session_id in by_id
        assert by_id[expired.session_id].messages == []
        assert by_id[expired.session_id].linked_history_status == "expired"
        assert marker not in repr(by_id[expired.session_id])
        assert len(by_id[fresh.session_id].messages) == 2
        assert len(by_id["ord-mix"].messages) == 2

        summary = summarize_execution_health(sessions=records, agents=[])
        assert summary["sessions"]["total"] >= 3
        assert marker not in json.dumps(summary)
        assert summary["failure_buckets"]["runner_session_failures"] >= 1

        # build_bootstrap_prompt refuses expired linked session while ordinary still works.
        with pytest.raises(LinkedACPError, match="^history_expired$"):
            await env["session_store"].build_bootstrap_prompt(expired.session_id, [{"role": "user", "content": "hi"}])

        # agent_orchestration._enrich_task_runs exposes zero expired linked raw payloads.
        async def _get_store() -> ACPSessionStore:
            return env["session_store"]

        monkeypatch.setattr(
            "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
            _get_store,
        )
        runs = [
            types.SimpleNamespace(
                session_id=expired.session_id,
                agent_type="custom",
                error=None,
                to_dict=lambda: {"session_id": expired.session_id},
            ),
            types.SimpleNamespace(
                session_id="ord-mix",
                agent_type="custom",
                error=None,
                to_dict=lambda: {"session_id": "ord-mix"},
            ),
        ]
        enriched = await agent_orchestration._enrich_task_runs(runs, [], user_id=1)
        assert marker not in json.dumps(enriched[0])
        assert enriched[0]["history"]["prompt"] is None
        assert enriched[0]["history"]["result"] is None
        assert "ORDINARY-OK" in json.dumps(enriched[1])

        # update_session_budget, admin_acp_session_usage, admin_close_acp_session avoid reading raw messages.
        get_messages_calls: list[str] = []
        orig_get_messages = env["db"].get_messages

        def _spied_get_messages(sid: str, **kwargs: Any) -> list[dict[str, Any]]:
            get_messages_calls.append(sid)
            return orig_get_messages(sid, **kwargs)

        monkeypatch.setattr(env["db"], "get_messages", _spied_get_messages)
        updated_budget = await env["session_store"].update_session_budget(expired.session_id, 500, True)
        assert updated_budget is not None
        assert get_messages_calls == []

        get_session_calls: list[str] = []
        orig_get_session = env["session_store"].get_session

        async def _spied_store_get_session(sid: str) -> Any:
            get_session_calls.append(sid)
            return await orig_get_session(sid)

        monkeypatch.setattr(env["session_store"], "get_session", _spied_store_get_session)
        monkeypatch.setattr(
            admin_acp_agents._admin_acp_sessions_service,
            "get_acp_session_store",
            _get_store,
        )
        usage_resp = await admin_acp_agents.admin_acp_session_usage(expired.session_id)
        assert usage_resp.session_id == expired.session_id
        close_resp = await admin_acp_agents.admin_close_acp_session(expired.session_id)
        assert close_resp["status"] == "ok"
        assert get_session_calls == []
    finally:
        env["db"].close()
