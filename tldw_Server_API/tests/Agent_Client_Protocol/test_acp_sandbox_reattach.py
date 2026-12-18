"""ACP recovery against an in-memory transport with a synthetic stdin pump."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import sandbox_runner_client as sandbox
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPSandboxConfig
from tldw_Server_API.app.core.Sandbox.streams import RunStreamHub

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def transport(monkeypatch):
    hub = RunStreamHub()
    manager = sandbox.ACPSandboxRunnerManager(ACPSandboxConfig(enabled=True, agent_command="synthetic-agent", ssh_enabled=False))
    row = {"id": "session", "user_id": 1, "run_id": "run", "sandbox_session_id": "sandbox"}
    monkeypatch.setattr(sandbox, "get_hub", lambda: hub)
    monkeypatch.setattr(manager, "_load_control_record", lambda _: row.copy())
    monkeypatch.setattr(manager, "_store_control_record", lambda _: pytest.fail("Recovered record rewritten"))
    return manager, hub, row


def reply(hub, request_id, name):
    result = {"protocolVersion": 1, "agentCapabilities": {name: True}}
    data = {"jsonrpc": "2.0", "id": request_id, "result": result}
    hub.publish_stdout("run", (json.dumps(data) + "\n").encode())


async def next_request(stdin):
    async with asyncio.timeout(2):
        while stdin.empty():
            await asyncio.sleep(0)
    return json.loads(stdin.get_nowait())


async def test_control_and_buffered_reply_do_not_imply_live_pump(transport):
    manager, hub, _ = transport
    standby = hub.get_stdin_queue("run")
    reply(hub, 1, "old")
    async with asyncio.timeout(1):
        with pytest.raises(sandbox.ACPResponseError, match="Unknown session"):
            await manager._get_session("session")
    assert standby.empty() and not manager._sessions  # nosec B101 - no writes without a pump
    assert not hub._queues.get("run")  # nosec B101 - no abandoned subscription


async def test_concurrent_recovery_uses_one_fresh_reader_and_preserves_order(transport):
    manager, hub, _ = transport
    stdin = hub.register_stdin_consumer("run")
    hub.push_stdin("run", b"earlier")
    # Even output still pending dispatch at the subscription boundary is old.
    hub.publish_event("run", "end-of-prior-turn")
    reply(hub, 1, "replayed")
    first = asyncio.create_task(manager._get_session("session"))
    second = asyncio.create_task(manager._get_session("session"))
    assert stdin.get_nowait() == b"earlier"  # nosec B101 - queued input preserved
    request = await next_request(stdin)
    assert request["method"] == "initialize" and request["id"] != 1  # nosec B101 - new generation
    reply(hub, 1, "delayed")
    reply(hub, request["id"], "fresh")
    async with asyncio.timeout(2):
        a, b = await asyncio.gather(first, second)
    assert a is b and a.agent_capabilities == {"fresh": True}  # nosec B101 - one handshake
    assert stdin.empty() and len(hub._queues["run"]) == 1  # nosec B101 - one subscriber
    await a.client.close()
    assert not manager.has_live_session("session")  # nosec B101 - closed RPC with reader still waiting
    hub.publish_event("run", "end")
    await asyncio.wait_for(a.reader_task, timeout=2)
    assert not hub._queues.get("run")  # nosec B101 - reader retired
    assert await manager._get_session("session", required=False) is None  # nosec B101 - dead reader evicted


@pytest.mark.parametrize("failure", ["timeout", "cancel", "replaced", "disconnected"])
async def test_aborted_attach_releases_reader_and_rejects_old_replies(transport, monkeypatch, failure):
    manager, hub, row = transport
    stdin = hub.register_stdin_consumer("run")
    if failure == "timeout":
        monkeypatch.setattr(sandbox, "_SETUP_TIMEOUT_SECONDS", 0.05)
    attach = asyncio.create_task(manager._get_session("session", required=False))
    request = await next_request(stdin)
    if failure == "cancel":
        attach.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attach
    else:
        if failure == "replaced":
            row["run_id"] = "replacement"
        if failure == "disconnected":
            hub.unregister_stdin_consumer("run", stdin)
        if failure != "timeout":
            reply(hub, request["id"], "old")
        assert await asyncio.wait_for(attach, timeout=2) is None  # nosec B101 - failed handshake
    assert not manager._sessions and not hub._queues.get("run")  # nosec B101 - no leaked readers
    if failure == "cancel":
        retry = asyncio.create_task(manager._get_session("session"))
        fresh = await next_request(stdin)
        assert fresh["id"] != request["id"]  # nosec B101 - no request id reuse on retry
        reply(hub, request["id"], "previous")
        reply(hub, fresh["id"], "current")
        session = await asyncio.wait_for(retry, timeout=2)
        assert session.agent_capabilities == {"current": True}  # nosec B101 - stale reply ignored
        hub.publish_event("run", "end")
        await asyncio.wait_for(session.reader_task, timeout=2)


@pytest.mark.parametrize("failure", ["cancel", "timeout", "write"])
async def test_initial_setup_failure_retires_reader_and_sandbox(transport, monkeypatch, failure):
    manager, hub, _ = transport
    service = Mock()
    service.create_session.return_value.id = "sandbox"
    service.start_run_scaffold.return_value.id = "run"
    monkeypatch.setattr(sandbox._sandbox_default, "sandbox_service", service)
    monkeypatch.setattr(manager, "_validate_runtime_requirements", lambda runtime: None)
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "1")
    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "1")
    stdin = hub.get_stdin_queue("run")
    if failure == "write":
        monkeypatch.setattr(stdin, "put_nowait", Mock(side_effect=OSError("pump closed")))
    if failure == "timeout":
        monkeypatch.setattr(sandbox, "_SETUP_TIMEOUT_SECONDS", 0.05)
    async with asyncio.timeout(2):
        setup = asyncio.create_task(manager.create_session(cwd="/workspace", user_id=1))
        if failure == "cancel":
            await next_request(stdin)
            setup.cancel()
        errors = {"cancel": asyncio.CancelledError, "write": sandbox.ACPResponseError, "timeout": TimeoutError}
        with pytest.raises(errors[failure]):
            await setup
    service.cancel_run.assert_called_once_with("run")
    service.destroy_session.assert_called_once_with("sandbox")
    assert not manager._sessions and not hub._queues.get("run")  # nosec B101 - setup released


async def test_live_subscription_skips_pending_frames_and_fences_replaced_pump(transport):
    _, hub, _ = transport
    original = hub.register_stdin_consumer("run")
    hub.publish_stdout("run", b"buffered")
    await asyncio.sleep(0)
    hub.publish_stdout("run", b"pending")
    q, generation = hub.subscribe_live_stdin("run")
    hub.publish_stdout("run", b"fresh")
    frame = await asyncio.wait_for(q.get(), timeout=2)
    assert frame["data"] == "fresh" and q.empty()  # nosec B101 - replay boundary
    hub.unregister_stdin_consumer("run", original)
    replacement = hub.register_stdin_consumer("run")
    with pytest.raises(ConnectionError):
        hub.push_stdin("run", b"stale", required=True, consumer=generation)
    assert replacement.empty()  # nosec B101 - previous generation cannot send input
    hub.unregister_stdin_consumer("run", original)
    assert hub.is_current_consumer("run", replacement)  # nosec B101 - stale cleanup ignored
    hub.cleanup_run("run")
    assert hub.subscribe_live_stdin("run") is None  # nosec B101 - pump retired


async def test_close_preserves_terminal_delivery_without_reusing_the_stdin_pump(transport):
    _, hub, _ = transport
    old_pump = hub.register_stdin_consumer("run")
    old_frames, _ = hub.subscribe_live_stdin("run")
    hub.close("run")

    # Reuse the ID before the loop can drain the prior pump's final frame.
    hub.register_stdin_consumer("run")
    new_frames, _ = hub.subscribe_live_stdin("run")
    with pytest.raises(ConnectionError):
        hub.push_stdin("run", b"stale", required=True, consumer=old_pump)
    hub.publish_stdout("run", b"fresh")

    assert (await asyncio.wait_for(old_frames.get(), 2))["event"] == "end"  # nosec B101 -- terminal delivery
    assert (await asyncio.wait_for(new_frames.get(), 2))["data"] == "fresh"  # nosec B101 -- live output only
    assert old_frames.empty() and new_frames.empty()  # nosec B101 -- no duplicate or crossed frames
    hub.cleanup_run("run")
