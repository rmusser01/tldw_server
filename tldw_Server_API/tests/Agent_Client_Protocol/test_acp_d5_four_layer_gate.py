"""Horizon 3.1 Hard Gate D5: 4-layer non-blocking ACP transport, observer detach, EventBus, and REST approvals."""
from __future__ import annotations

import asyncio
import json
import subprocess  # nosec B404 - fixed in-repo Go binary build for D5 gate
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoints
from tldw_Server_API.app.api.v1.schemas.agent_client_protocol import (
    ACPPermissionDecisionRequest,
    ACPSessionPromptRequest,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage
from tldw_Server_API.app.core.Agent_Client_Protocol.stream_client import ACPStreamClient
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services import admin_acp_sessions_service
from tldw_Server_API.app.services.acp_runtime_policy_service import ACPRuntimePolicySnapshot
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

REPO_ROOT = Path(__file__).resolve().parents[3]

D5_MULTI_SESSION_DOWNSTREAM = r'''
import json
import os
import sys

session_id = os.environ.get("TLDW_D5_SESSION_ID", "d5-sess")
target_file = sys.argv[1]
pending = {}
next_id = 500

def send(payload):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **payload}) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"id": msg["id"], "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif method == "session/new":
        send({"id": msg["id"], "result": {"sessionId": session_id}})
    elif method == "session/prompt":
        prompt_text = "".join(item.get("text", "") for item in params.get("prompt", []) if isinstance(item, dict))
        send({
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"ACK:{prompt_text}"},
                },
            },
        })
        if prompt_text.startswith("WRITE:"):
            content = prompt_text[len("WRITE:"):]
            next_id += 1
            pending[next_id] = msg["id"]
            send({
                "id": next_id,
                "method": "fs/write_text_file",
                "params": {"sessionId": session_id, "path": target_file, "content": content},
            })
        else:
            send({"id": msg["id"], "result": {"stopReason": "end_turn", "echo": prompt_text}})
    elif method == "session/cancel":
        send({
            "method": "session/update",
            "params": {
                "sessionId": session_id,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": "CANCEL_SEEN"},
                },
            },
        })
    elif method in {"session/close", "_tldw/session/close"}:
        send({"id": msg["id"], "result": {}})
    elif method is None and msg.get("id") in pending:
        prompt_id = pending.pop(msg["id"])
        refused = bool(msg.get("error"))
        send({"id": prompt_id, "result": {"stopReason": "end_turn", "toolRefused": refused}})
'''


@pytest.fixture(scope="module")
def compiled_d5_runner(tmp_path_factory: pytest.TempPathFactory) -> Path:
    binary = tmp_path_factory.mktemp("acp-d5-runner") / "tldw-agent-acp"
    subprocess.run(  # nosec B603 B607 - fixed in-repo Go build for D5 verification
        ["go", "build", "-o", str(binary), "./cmd/tldw-agent-acp"],
        cwd=REPO_ROOT / "tools/tldw-agent",
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return binary


@pytest.mark.asyncio
async def test_acp_stream_client_non_blocking_requests_and_overload() -> None:
    """Layer 2 sandbox ACPStreamClient must never freeze reader loop during permission wait."""
    sent: list[dict] = []

    async def fake_send(raw: bytes) -> None:
        sent.append(json.loads(raw.decode("utf-8")))

    client = ACPStreamClient(send_bytes=fake_send, max_concurrent_requests=1)
    perm_gate = asyncio.Event()
    notifications: list[str] = []

    async def req_handler(msg: ACPMessage) -> ACPMessage:
        await perm_gate.wait()
        return ACPMessage(jsonrpc="2.0", id=msg.id, result={"outcome": {"outcome": "approved"}})

    async def note_handler(msg: ACPMessage) -> None:
        notifications.append(str(msg.method))

    client.set_request_handler(req_handler)
    client.set_notification_handler(note_handler)

    # Feed a blocking permission request followed immediately by an overloaded 2nd request AND a notification.
    batch = (
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "session/request_permission", "params": {"sessionId": "s1"}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 11, "method": "session/request_permission", "params": {"sessionId": "s1"}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1"}}) + "\n"
    ).encode("utf-8")

    await asyncio.wait_for(client.feed_bytes(batch), timeout=1.0)
    await asyncio.sleep(0.02)

    assert notifications == ["session/update"]
    overload_errors = [m for m in sent if m.get("id") == 11 and (m.get("error") or {}).get("code") == -32001]
    assert len(overload_errors) == 1

    perm_gate.set()
    await asyncio.sleep(0.02)
    approved = [m for m in sent if m.get("id") == 10 and (m.get("result") or {}).get("outcome", {}).get("outcome") == "approved"]
    assert len(approved) == 1
    await client.close()


def test_acp_sessions_db_v17_durable_attempts_and_decisions(tmp_path: Path) -> None:
    """ACP_Sessions_DB v17 persists durable attempts with command_id idempotency and pending decisions."""
    db = ACPSessionsDB(db_path=str(tmp_path / "acp_v17.db"))
    try:
        a1 = db.record_session_attempt(
            attempt_id="att-1",
            session_id="sess-1",
            generation=1,
            command_id="cmd-1",
        )
        # Replaying identical command_id returns the original attempt without duplicating.
        a1_replay = db.record_session_attempt(
            attempt_id="att-duplicate",
            session_id="sess-1",
            generation=2,
            command_id="cmd-1",
        )
        assert a1_replay["attempt_id"] == a1["attempt_id"] == "att-1"
        assert db.settle_session_attempt("att-1", status="completed", stop_reason="end_turn") is True

        db.upsert_pending_decision(
            request_id="req-1",
            session_id="sess-1",
            attempt_id="att-1",
            generation=1,
            decision_kind="permission",
            tool_name="fs/write_text_file",
            payload={"path": "/tmp/a"},
        )
        pending = db.list_pending_decisions("sess-1")
        assert len(pending) == 1
        assert pending[0]["payload"]["path"] == "/tmp/a"
        assert db.resolve_pending_decision("req-1", status="approved") is True
        assert db.list_pending_decisions("sess-1") == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_d5_four_layer_real_go_binary_concurrency_0ws_parking_rest_exact_grant_and_event_bus(
    compiled_d5_runner: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real compiled Go binary D5 gate:
    - Session A awaits permission with 0 WS observers while Session B completes concurrently;
    - Live SessionEventBus publishes updates and permission_request;
    - REST decision with scope=session_exact resolves A and auto-approves exact repeat while forcing prompt on changed args;
    - REST prompt busy collision returns 409 prompt_busy (never 502);
    - Stale generation cancel cannot cancel active attempt.
    """
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    target = ws_dir / "file.txt"
    target.write_text("INIT\n", encoding="utf-8")

    downstream_script = tmp_path / "downstream_d5.py"
    downstream_script.write_text(D5_MULTI_SESSION_DOWNSTREAM, encoding="utf-8")

    home_dir = tmp_path / "home"
    cfg_dir = home_dir / ".tldw-agent"
    cfg_dir.mkdir(parents=True)
    cfg_path = cfg_dir / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "security:",
                "  require_approval_for_writes: true",
                "agents:",
                "  default: agent_a",
                "  agents:",
                "    - type: agent_a",
                "      name: Agent A",
                "      entrypoint_strategy: native_acp",
                f"      command: {json.dumps(sys.executable)}",
                f"      args: {json.dumps([str(downstream_script), str(target)])}",
                "      env: ['TLDW_D5_SESSION_ID=sess-d5-A']",
                "    - type: agent_b",
                "      name: Agent B",
                "      entrypoint_strategy: native_acp",
                f"      command: {json.dumps(sys.executable)}",
                f"      args: {json.dumps([str(downstream_script), str(target)])}",
                "      env: ['TLDW_D5_SESSION_ID=sess-d5-B']",
            ]
        ),
        encoding="utf-8",
    )

    from tldw_Server_API.app.core.Agent_Client_Protocol import config as acp_config
    from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client as acp_runner_mod

    store = ACPSessionStore(db=ACPSessionsDB(db_path=str(tmp_path / "sessions.db")))
    monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
    monkeypatch.setattr(acp_config, "load_acp_sandbox_config", lambda: SimpleNamespace(enabled=False))

    runner = ACPRunnerClient(
        ACPRunnerConfig(
            command=str(compiled_d5_runner),
            env={"HOME": str(home_dir)},
            cwd=str(ws_dir),
            allowed_session_cwd_roots=[str(ws_dir)],
            startup_timeout_sec=10.0,
        )
    )
    monkeypatch.setattr(acp_runner_mod, "_runner_client", runner)

    await runner.start()
    try:
        sess_a = await runner.create_session(str(ws_dir), agent_type="agent_a", user_id=1)
        sess_b = await runner.create_session(str(ws_dir), agent_type="agent_b", user_id=1)
        assert sess_a == "sess-d5-A"
        assert sess_b == "sess-d5-B"
        await store.register_session(sess_a, user_id=1, agent_type="agent_a", cwd=str(ws_dir))
        await store.register_session(sess_b, user_id=1, agent_type="agent_b", cwd=str(ws_dir))
        policy_snap = ACPRuntimePolicySnapshot(
            session_id=sess_a,
            user_id=1,
            policy_snapshot_version="1",
            policy_snapshot_fingerprint="fp-d5-a",
            policy_snapshot_refreshed_at="2026-12-05T00:00:00Z",
            resolved_policy_document={
                "allowed_tools": ["fs/write_text_file"],
                "approval_mode": "require_approval",
            },
        )
        runner._runtime_policy_snapshots[sess_a] = policy_snap
        monkeypatch.setattr(
            runner,
            "_get_runtime_policy_snapshot",
            AsyncMock(return_value=policy_snap),
        )

        # 1) Start prompt on Session A with ZERO WebSocket observers attached!
        # Under D5, permission MUST park instead of auto-cancelling.
        prompt_a_task = asyncio.create_task(
            runner.prompt(sess_a, [{"type": "text", "text": "WRITE:EXACT_1\n"}], attempt_id="att-a-1")
        )

        # Wait for parked permission to appear even with 0 WS observers.
        pending = []
        for _ in range(100):
            pending = runner.list_pending_permissions_snapshot(sess_a)
            if pending:
                break
            await asyncio.sleep(0.02)
        assert len(pending) == 1
        req_id = pending[0]["request_id"]
        assert pending[0]["attempt_id"] == "att-a-1"
        assert pending[0]["generation"] == 1

        # 2) While A is parked waiting on permission, Session B completes concurrently through shared reader!
        res_b = await asyncio.wait_for(
            runner.prompt(sess_b, [{"type": "text", "text": "PING_B"}]),
            timeout=5.0,
        )
        assert res_b["echo"] == "PING_B"

        # 3) SessionEventBus received live events from BOTH A and B!
        bus_a = endpoints.get_session_event_bus(sess_a)
        assert bus_a is not None and bus_a.current_sequence >= 2

        # 4) Concurrent REST prompt on busy Session A MUST return HTTP 409 prompt_busy (not 502)!
        with pytest.raises(HTTPException) as busy_exc:
            await endpoints.acp_session_prompt(
                payload=ACPSessionPromptRequest(session_id=sess_a, prompt=[{"type": "text", "text": "BUSY"}]),
                user=SimpleNamespace(id=1, username="tester"),
                runner_factory=acp_runner_mod.get_runner_client,
            )
        assert busy_exc.value.status_code == 409
        assert busy_exc.value.detail["code"] == "prompt_busy"

        # 5) Stale-generation REST decision MUST be rejected with 409 attempt_stale!
        with pytest.raises(HTTPException) as stale_exc:
            await endpoints.acp_session_permission_decision(
                session_id=sess_a,
                request_id=req_id,
                payload=ACPPermissionDecisionRequest(
                    approved=True, scope="session_exact", attempt_id="att-a-1", generation=99
                ),
                user=SimpleNamespace(id=1, username="tester"),
                runner_factory=acp_runner_mod.get_runner_client,
            )
        assert stale_exc.value.status_code == 409
        assert stale_exc.value.detail["code"] == "attempt_stale"

        # 6) Stale-generation cancel MUST NOT cancel active attempt 1!
        assert await runner.cancel(sess_a, attempt_id="att-other", generation=99) is False
        assert runner.list_pending_permissions_snapshot(sess_a)[0]["request_id"] == req_id

        # 7) Matching REST decision with scope="session_exact" resolves A cleanly!
        decision_resp = await endpoints.acp_session_permission_decision(
            session_id=sess_a,
            request_id=req_id,
            payload=ACPPermissionDecisionRequest(
                approved=True, scope="session_exact", attempt_id="att-a-1", generation=1
            ),
            user=SimpleNamespace(id=1, username="tester"),
            runner_factory=acp_runner_mod.get_runner_client,
        )
        assert decision_resp.resolved is True
        res_a = await asyncio.wait_for(prompt_a_task, timeout=5.0)
        assert res_a["toolRefused"] is False
        assert target.read_text(encoding="utf-8") == "EXACT_1\n"

        # 8) Exact-input repeat auto-approves WITHOUT prompting!
        res_a_repeat = await asyncio.wait_for(
            runner.prompt(sess_a, [{"type": "text", "text": "WRITE:EXACT_1\n"}]),
            timeout=5.0,
        )
        assert res_a_repeat["toolRefused"] is False

        # 9) Changing argument forces fresh approval!
        prompt_a_changed = asyncio.create_task(
            runner.prompt(sess_a, [{"type": "text", "text": "WRITE:CHANGED_2\n"}])
        )
        pending2 = []
        for _ in range(100):
            pending2 = runner.list_pending_permissions_snapshot(sess_a)
            if pending2:
                break
            await asyncio.sleep(0.02)
        assert len(pending2) == 1
        assert await runner.respond_to_permission(sess_a, pending2[0]["request_id"], False) is True
        res_a_changed = await asyncio.wait_for(prompt_a_changed, timeout=5.0)
        assert res_a_changed["toolRefused"] is True
        assert target.read_text(encoding="utf-8") == "EXACT_1\n"

        # 10) Revoking session grants clears exact grants cleanly!
        revoked = await endpoints.acp_session_permission_revoke(
            session_id=sess_a,
            user=SimpleNamespace(id=1, username="tester"),
            runner_factory=acp_runner_mod.get_runner_client,
        )
        assert revoked["revoked_exact_grants"] >= 1
    finally:
        await runner.shutdown()
