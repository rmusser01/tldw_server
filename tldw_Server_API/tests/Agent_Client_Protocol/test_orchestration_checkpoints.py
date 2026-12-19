"""Prove ACP checkpoint ownership and rollback against an actual sandbox workspace."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as api
from tldw_Server_API.app.core.Agent_Client_Protocol import sandbox_runner_client as runner
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import get_or_create_session_event_bus
from tldw_Server_API.app.core.config import clear_config_cache, settings
from tldw_Server_API.app.core.Sandbox.models import RunPhase, RuntimeType
from tldw_Server_API.app.core.Sandbox.runtime_capabilities import RuntimePreflightResult
from tldw_Server_API.app.core.Sandbox.service import SandboxService

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
_OWNER = SimpleNamespace(id=71)


@pytest_asyncio.fixture
async def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Use the real sandbox store and run state. Simulate only the external agent."""
    for key, value in {
        "SANDBOX_STORE_BACKEND": "sqlite",
        "SANDBOX_STORE_DB_PATH": str(tmp_path / "sandbox.db"),
        "SANDBOX_ROOT_DIR": str(tmp_path / "workspaces"),
        "SANDBOX_SNAPSHOT_PATH": str(tmp_path / "snapshots"),
        "SANDBOX_ENABLE_EXECUTION": "1",
        "SANDBOX_BACKGROUND_EXECUTION": "1",
        "SANDBOX_SNAPSHOT_MAX_COUNT": "2",
    }.items():
        monkeypatch.setenv(key, value)
        if hasattr(settings, key) and key.endswith(("PATH", "DIR", "BACKEND")):
            monkeypatch.setattr(settings, key, value)
    clear_config_cache()
    sid = f"protocol-{uuid4().hex}"
    frames = asyncio.Queue()
    service = SandboxService()
    manager = runner.ACPSandboxRunnerManager(
        runner.ACPSandboxConfig(enabled=True, agent_command="test-agent", ssh_enabled=False)
    )
    state = SimpleNamespace(manager=manager, service=service, sid=sid, frames=frames)
    preflight = RuntimePreflightResult(
        runtime=RuntimeType.docker,
        available=True,
        reasons=[],
        execution_mode="mocked",
        enforcement_ready={"deny_all": True, "allowlist": False},
    )
    monkeypatch.setattr(service, "_collect_runtime_preflights", lambda **kw: {RuntimeType.docker: preflight})
    monkeypatch.setattr(manager, "_validate_runtime_requirements", lambda runtime: None)
    monkeypatch.setattr(runner._sandbox_default, "sandbox_service", service)
    monkeypatch.setattr(runner, "get_hub", lambda: SimpleNamespace(subscribe_with_buffer=lambda run_id: frames))
    monkeypatch.setattr(
        runner.ACPStreamClient, "call", AsyncMock(return_value=SimpleNamespace(result={"sessionId": sid}))
    )
    monkeypatch.setattr(api, "get_runner_client", AsyncMock(return_value=manager))
    monkeypatch.setattr(api, "_acp_record_audit_event", Mock())
    monkeypatch.setattr(api, "_acp_enforce_control_rate_limit", Mock())
    create = service.create_session

    def create_workspace(**kwargs):
        session = create(**kwargs)
        state.workspace_id = session.id
        state.file = Path(service.get_session_workspace_path(session.id)) / "state.txt"
        state.file.write_text("initial")
        return session

    def start_run(**kwargs):
        state.run = service._orch.enqueue_run(
            kwargs["user_id"], kwargs["spec"], kwargs["spec_version"], None, kwargs["raw_body"]
        )
        state.run.phase = RunPhase.running
        service._orch.update_run(state.run.id, state.run)
        return state.run

    def cancel_run(run_id: str) -> None:
        # The simulated agent exits as soon as cancellation arrives.
        assert run_id == state.run.id
        if state.run.phase == RunPhase.running:
            state.run.phase = RunPhase.killed
            service._orch.update_run(run_id, state.run)

    monkeypatch.setattr(service, "cancel_run", cancel_run)
    monkeypatch.setattr(service, "create_session", create_workspace)
    monkeypatch.setattr(service, "start_run_scaffold", start_run)
    try:
        yield state
    finally:
        await manager.shutdown()
        service.shutdown()
        clear_config_cache()


async def _complete_run(state) -> None:
    """The agent can exit before its owner closes the ACP session."""
    state.run.phase = RunPhase.completed
    state.service._orch.update_run(state.run.id, state.run)
    await state.frames.put({"type": "event", "event": "end"})
    await asyncio.wait_for(state.manager._sessions[state.sid].reader_task, 2)


async def _checkpoints(state) -> dict[int, str]:
    return (await api.acp_session_checkpoints(state.sid, user=_OWNER)).checkpoints


async def _rollback(state, **target):
    return await api.acp_session_rollback(state.sid, api.ACPRollbackRequest(**target), user=_OWNER)


async def _file_change(state, body: str) -> int:
    state.file.write_text(body)
    handle = state.manager._sessions[state.sid]
    await state.manager._handle_notification(
        runner.ACPMessage(
            jsonrpc="2.0",
            method="session/update",
            params={"sessionId": state.sid, "update": {"sessionUpdate": "file_change"}},
        ),
        source_client=handle.client,
    )
    return get_or_create_session_event_bus(state.sid).current_sequence


async def test_workspace_restores_by_id_and_sequence_after_run_end(sandbox) -> None:
    s = sandbox
    assert await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id) == s.sid
    assert s.sid != s.workspace_id
    initial = await _checkpoints(s)
    assert len(initial) == 1
    seq, snapshot_id = next(iter(initial.items()))
    assert seq > 0 and snapshot_id == s.service.list_snapshots(s.workspace_id)[0]["snapshot_id"]
    s.file.write_text("run changed the file")
    with pytest.raises(HTTPException) as busy:
        await _rollback(s, to_snapshot_id=snapshot_id)
    assert busy.value.status_code == 409
    assert s.file.read_text() == "run changed the file"
    await _complete_run(s)
    restored = await _rollback(s, to_sequence=seq)
    assert restored.sequence == seq and restored.snapshot_id == snapshot_id
    assert s.file.read_text() == "initial"
    s.file.write_text("idle change")
    assert (await _rollback(s, to_snapshot_id=snapshot_id)).restored
    assert s.file.read_text() == "initial"
    with pytest.raises(HTTPException) as other:
        await api.acp_session_checkpoints(s.sid, user=SimpleNamespace(id=72))
    assert other.value.status_code == 404
    bus = get_or_create_session_event_bus(s.sid)
    consumer = s.manager._sessions[s.sid].checkpoints
    await s.manager.close_session(s.sid)
    assert consumer.get_checkpoints() == {}
    assert not any(key.startswith("checkpoint_") for key in bus._subscribers)
    with pytest.raises(HTTPException) as closed:
        await _checkpoints(s)
    assert closed.value.status_code == 404


async def test_idle_file_notifications_and_quota_reconcile_with_real_archives(sandbox) -> None:
    s = sandbox
    await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id)
    await _complete_run(s)
    for body in ("one", "two", "three"):
        seq = await _file_change(s, body)
        async with asyncio.timeout(3):
            while seq not in await _checkpoints(s):
                await asyncio.sleep(0.02)
    live = await _checkpoints(s)
    assert len(live) == 2
    assert set(live.values()) == {row["snapshot_id"] for row in s.service.list_snapshots(s.workspace_id)}
    prior = min(live)
    await _rollback(s, to_sequence=prior)
    assert s.file.read_text() == "two"
    assert s.service.delete_snapshot(s.workspace_id, live[prior])
    assert await _checkpoints(s) == {seq: live[seq]}
    for target in ({"to_sequence": prior}, {"to_snapshot_id": live[prior]}):
        with pytest.raises(HTTPException) as missing:
            await _rollback(s, **target)
        assert missing.value.status_code == 404


async def test_failed_checkpoint_never_claims_a_restore(sandbox, monkeypatch) -> None:
    s = sandbox
    capture = Mock(side_effect=OSError("snapshot failure"))
    monkeypatch.setattr(s.service, "create_snapshot", capture)
    await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id)
    capture.assert_called_once_with(s.workspace_id)
    assert await _checkpoints(s) == {}
    with pytest.raises(HTTPException) as missing:
        await _rollback(s, to_sequence=100)
    assert missing.value.status_code == 404


@pytest.mark.parametrize("failure", ["run", "registration"])
async def test_failed_start_leaves_no_checkpoint_or_workspace(sandbox, monkeypatch, failure) -> None:
    s = sandbox
    if failure == "run":
        monkeypatch.setattr(s.service, "start_run_scaffold", Mock(side_effect=RuntimeError("run failure")))
    else:
        monkeypatch.setattr(s.manager, "_store_control_record", Mock(side_effect=RuntimeError("registration failure")))
    with pytest.raises(RuntimeError):
        await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id)
    assert not s.file.exists()
    assert not s.service._snapshots.list_snapshots(s.workspace_id)
    assert s.sid not in s.manager._sessions
    assert not get_or_create_session_event_bus(s.sid)._subscribers


async def test_native_session_has_no_sandbox_operations(monkeypatch) -> None:
    client = SimpleNamespace(verify_session_access=AsyncMock(return_value=True))
    monkeypatch.setattr(api, "get_runner_client", AsyncMock(return_value=client))
    monkeypatch.setattr(api, "_acp_enforce_control_rate_limit", Mock())
    native = SimpleNamespace(sid="native")
    with pytest.raises(HTTPException) as listing:
        await _checkpoints(native)
    with pytest.raises(HTTPException) as restore:
        await _rollback(native, to_snapshot_id="unrelated")
    assert listing.value.status_code == restore.value.status_code == 400


async def test_foreign_workspace_denied_even_with_owned_protocol(sandbox, monkeypatch) -> None:
    s = sandbox
    await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id)
    snapshot_id = next(iter((await _checkpoints(s)).values()))
    monkeypatch.setattr(s.service, "get_session_owner", lambda sid: "72")
    with pytest.raises(HTTPException) as listing:
        await _checkpoints(s)
    with pytest.raises(HTTPException) as restore:
        await _rollback(s, to_snapshot_id=snapshot_id)
    assert listing.value.status_code == restore.value.status_code == 404


async def test_active_run_rejects_file_change_snapshot(sandbox, monkeypatch) -> None:
    s = sandbox
    await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id)
    initial = await _checkpoints(s)
    attempted = asyncio.Event()
    loop = asyncio.get_running_loop()
    create = s.service.create_snapshot

    def capture(session_id):
        try:
            return create(session_id)
        finally:
            loop.call_soon_threadsafe(attempted.set)

    monkeypatch.setattr(s.service, "create_snapshot", capture)
    await _file_change(s, "agent edit")
    await asyncio.wait_for(attempted.wait(), 3)
    assert await _checkpoints(s) == initial
    assert len(s.service.list_snapshots(s.workspace_id)) == 1


async def test_stored_sandbox_control_allows_direct_id_without_fabricated_sequences(sandbox, monkeypatch) -> None:
    """A fresh manager has the persisted binding, but no earlier bus sequence index."""
    s = sandbox
    await s.manager.create_session(cwd="/workspace", user_id=_OWNER.id)
    seq, archive = next(iter((await _checkpoints(s)).items()))
    await _complete_run(s)
    s.file.write_text("changed")
    other_manager = runner.ACPSandboxRunnerManager(s.manager.config)
    monkeypatch.setattr(api, "get_runner_client", AsyncMock(return_value=other_manager))
    assert await _checkpoints(s) == {}
    with pytest.raises(HTTPException) as missing:
        await _rollback(s, to_sequence=seq)
    assert missing.value.status_code == 404
    assert (await _rollback(s, to_snapshot_id=archive)).restored
    assert s.file.read_text() == "initial"
    assert not other_manager._sessions
