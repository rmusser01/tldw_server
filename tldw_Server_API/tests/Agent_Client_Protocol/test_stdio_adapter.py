"""Unit tests for StdioAdapter wrapping ACPStdioClient."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.adapters import (
    AdapterConfig,
    AdapterFactory,
    PromptOptions,
    StdioAdapter,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage, ACPResponseError, ACPStdioClient
from tldw_Server_API.tests.Agent_Client_Protocol.test_acp_transport_lifecycle import peer as _peer

peer = _peer
pytestmark = pytest.mark.unit


def test_stdio_adapter_protocol_name():
    adapter = StdioAdapter()
    assert adapter.protocol_name == "stdio"


def test_stdio_adapter_not_connected_initially():
    adapter = StdioAdapter()
    assert adapter.is_connected is False


def test_stdio_adapter_supports_streaming():
    adapter = StdioAdapter()
    assert adapter.supports_streaming is True


@pytest.mark.asyncio
async def test_stdio_adapter_connect_sets_connected():
    mock_client = Mock(spec=ACPStdioClient)
    mock_client.is_running = True

    adapter = StdioAdapter()
    config = AdapterConfig(
        event_callback=AsyncMock(),
        session_id="sess-1",
        protocol_config={"client": mock_client},
    )
    await adapter.connect(config)
    assert adapter.is_connected is True
    mock_client.set_notification_handler.assert_called_once()


@pytest.mark.asyncio
async def test_stdio_adapter_connect_rejects_unstarted_client():
    """connect() should raise RuntimeError if the client process is not running."""

    mock_client = Mock(spec=ACPStdioClient)
    mock_client.is_running = False  # process not started

    adapter = StdioAdapter()
    config = AdapterConfig(
        event_callback=AsyncMock(),
        session_id="sess-1",
        protocol_config={"client": mock_client},
    )
    with pytest.raises(RuntimeError, match="not running"):
        await adapter.connect(config)
    assert adapter.is_connected is False


@pytest.mark.asyncio
async def test_stdio_adapter_disconnect():
    """Verify disconnect calls client.close()."""

    mock_client = Mock(spec=ACPStdioClient)
    mock_client.is_running = True

    adapter = StdioAdapter()
    config = AdapterConfig(
        event_callback=AsyncMock(),
        session_id="sess-7",
        protocol_config={"client": mock_client},
    )
    await adapter.connect(config)
    assert adapter.is_connected is True

    await adapter.disconnect()
    mock_client.close.assert_awaited_once()
    assert adapter.is_connected is False


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("rpc_timeout", [5.0, None])
async def test_factory_round_trip_with_project_stub(rpc_timeout: float | None) -> None:
    """The repository's ordinary ACP agent speaks only session methods."""
    from tldw_Server_API.tests.Agent_Client_Protocol.test_acp_e2e_smoke import STUB_AGENT_PATH

    client = ACPStdioClient(sys.executable, [STUB_AGENT_PATH], rpc_timeout_sec=5)
    factory = AdapterFactory()
    factory.register("stdio", StdioAdapter)
    adapter = factory.create("stdio")
    events: asyncio.Queue[AgentEvent] = asyncio.Queue()
    await client.start()
    try:
        await client.call("initialize", {})
        opened = await client.call("session/new", {})
        session = opened.result["sessionId"]
        client.rpc_timeout_sec = rpc_timeout
        await adapter.connect(AdapterConfig(events.put, session, {"client": client}))
        await adapter.send_prompt([{"role": "user", "content": "Hello"}])
        message = await asyncio.wait_for(events.get(), 2)
        assert message.session_id == session
        assert message.kind == AgentEventKind.COMPLETION
        assert message.payload["text"] == "stub-response"
        await adapter.disconnect()
        assert not client.is_running
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
@pytest.mark.parametrize("interrupt", ["stop", "caller"])
async def test_prompt_and_cancel_share_session_and_attempt(peer, interrupt: str) -> None:
    """Observe real JSON frames and hold the prompt reply across a Stop."""
    adapter = StdioAdapter()
    config = AdapterConfig(AsyncMock(), "owner", {"client": peer.client})
    await adapter.connect(config)
    prompt = [{"role": "user", "content": "Hello"}, {"type": "text", "text": "world"}]
    async with asyncio.timeout(3):
        task = asyncio.create_task(adapter.send_prompt(prompt))
        frame = await peer.frames.get()
        assert frame["method"] == "session/prompt"
        params = frame["params"]
        assert params["sessionId"] == "owner"
        assert params["prompt"] == [
            {"type": "text", "text": "Hello", "_meta": {"tldw-server/legacy-message": {"role": "user"}}},
            {"type": "text", "text": "world"},
        ]
        assert params["attemptId"] and params["generation"] > 0
        # Reusing the caller's options cannot retarget an in-flight Stop.
        config.session_id = "other"
        if interrupt == "caller":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await adapter.cancel()
        stop = await peer.frames.get()
        assert stop == {
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": {key: params[key] for key in ("sessionId", "attemptId", "generation")},
        }
        await adapter.cancel()
        with pytest.raises(ACPResponseError, match="active"):
            await adapter.send_prompt(prompt)
        assert peer.frames.empty()
        await peer.send({"id": frame["id"], "result": {"stopReason": "cancelled"}})
        if interrupt == "stop":
            await task


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_matching_updates_only_and_ordered_delivery(peer) -> None:
    """Do not retag other sessions or let notifications replace request handling."""
    events: asyncio.Queue[AgentEvent] = asyncio.Queue()
    adapter = StdioAdapter()
    await adapter.connect(AdapterConfig(events.put, "owner", {"client": peer.client}))

    def update(kind: str, session: str = "owner", **data) -> dict:
        return {
            "method": "session/update",
            "params": {"sessionId": session, "update": {"sessionUpdate": kind, **data}},
        }

    async with asyncio.timeout(3):
        task = asyncio.create_task(adapter.send_prompt([{"type": "text", "text": "start"}]))
        frame = await peer.frames.get()
        await peer.send(
            {"method": "result", "params": {"type": "text", "text": "foreign"}},
            update("agent_message_chunk", "other", content={"type": "text", "text": "foreign"}),
            update("agent_thought_chunk", content={"type": "text", "text": "thinking"}),
            update("tool_call", toolCallId="t1", title="read_file", rawInput={"path": "doc"}),
            update("tool_call_update", toolCallId="t1", rawOutput="done", status="completed"),
            update("agent_message_chunk", content={"type": "text", "text": "Hello!"}),
            {"id": frame["id"], "result": {"stopReason": "end_turn"}},
        )
        await task
        thought, tool, result, text = [await events.get() for _ in range(4)]
        assert thought.kind == AgentEventKind.THINKING and thought.payload["text"] == "thinking"
        assert tool.kind == AgentEventKind.TOOL_CALL and tool.payload["tool_name"] == "read_file"
        assert tool.payload["arguments"] == {"path": "doc"} and "permission_tier" in tool.payload
        assert result.kind == AgentEventKind.TOOL_RESULT and result.payload["tool_id"] == "t1"
        assert result.payload["output"] == "done"
        assert text.kind == AgentEventKind.COMPLETION and text.payload["text"] == "Hello!"


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_unsupported_requests_do_not_dispatch(peer) -> None:
    adapter = StdioAdapter()
    await adapter.connect(AdapterConfig(AsyncMock(), "owner", {"client": peer.client}))
    with pytest.raises(NotImplementedError):
        await adapter.send_tool_result("tool", "value")
    with pytest.raises(NotImplementedError):
        await adapter.send_prompt([{"type": "text", "text": "hello"}], PromptOptions(max_tokens=10))
    with pytest.raises(ACPResponseError):
        await adapter.send_prompt([])
    await adapter.cancel()
    assert peer.frames.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_suspended_consumer_keeps_notification_order_without_blocking_replies(peer) -> None:
    """The adapter must never take over the reader or the existing request handler."""
    events: asyncio.Queue[AgentEvent] = asyncio.Queue()
    release = asyncio.Event()

    async def receive(event: AgentEvent) -> None:
        if event.kind == AgentEventKind.THINKING:
            await release.wait()
        await events.put(event)

    request_handler = AsyncMock(return_value=ACPMessage(jsonrpc="2.0", result={"outcome": "cancelled"}))
    peer.client.set_request_handler(request_handler)
    adapter = StdioAdapter()
    await adapter.connect(AdapterConfig(receive, "owner", {"client": peer.client}))
    async with asyncio.timeout(3):
        task = asyncio.create_task(adapter.send_prompt([{"type": "text", "text": "start"}]))
        frame = await peer.frames.get()
        await peer.send(
            {
                "method": "session/update",
                "params": {
                    "sessionId": "owner",
                    "type": "agent_thought_chunk",
                    "update": {"content": {"type": "text", "text": "thinking"}},
                },
            },
            {"method": "session/update", "params": {"sessionId": "owner", "type": "error", "message": "failed"}},
            {"id": frame["id"], "result": {"stopReason": "end_turn"}},
        )
        await task
        assert events.empty()
        release.set()
        assert (await events.get()).kind == AgentEventKind.THINKING
        assert (await events.get()).kind == AgentEventKind.ERROR
        await peer.send({"id": "request", "method": "fs/read_text_file", "params": {"sessionId": "owner"}})
        assert (await peer.frames.get())["result"] == {"outcome": "cancelled"}
        request_handler.assert_awaited_once()
        # A caller-supplied session ID cannot register an owner for permissions.
        await peer.send({"id": "approval", "method": "session/request_permission", "params": {"sessionId": "owner"}})
        assert (await peer.frames.get())["error"]["code"] == -32600
        request_handler.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_prompt_deadline_keeps_session_busy_until_settlement(peer) -> None:
    adapter = StdioAdapter()
    await adapter.connect(AdapterConfig(AsyncMock(), "owner", {"client": peer.client}))
    blocks = [{"type": "text", "text": "Hello"}]
    async with asyncio.timeout(3):
        with pytest.raises(TimeoutError):
            await adapter.send_prompt(blocks, PromptOptions(timeout_sec=0.05))
        prompt = await peer.frames.get()
        assert (await peer.frames.get())["method"] == "session/cancel"
        with pytest.raises(ACPResponseError, match="active"):
            await adapter.send_prompt(blocks)
        await peer.send({"id": prompt["id"], "result": {"stopReason": "cancelled"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_disconnect_after_timed_out_prompt_settles_active_task_and_allows_reconnect(peer) -> None:
    adapter = StdioAdapter()
    await adapter.connect(AdapterConfig(AsyncMock(), "owner", {"client": peer.client}))
    blocks = [{"type": "text", "text": "Hello"}]
    async with asyncio.timeout(3):
        with pytest.raises(TimeoutError):
            await adapter.send_prompt(blocks, PromptOptions(timeout_sec=0.05))
        _prompt = await peer.frames.get()
        assert (await peer.frames.get())["method"] == "session/cancel"
        assert adapter._active is not None
        active_task = adapter._active.task
        await adapter.disconnect()
        assert active_task is not None and active_task.done()
        assert adapter._active is None
        assert adapter._client is None


@pytest.mark.asyncio
@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_rpc_error_releases_admission_for_next_generation(peer) -> None:
    adapter = StdioAdapter()
    await adapter.connect(AdapterConfig(AsyncMock(), "owner", {"client": peer.client}))
    blocks = [{"type": "text", "text": "Hello"}]
    async with asyncio.timeout(3):
        failed = asyncio.create_task(adapter.send_prompt(blocks))
        first = await peer.frames.get()
        await peer.send({"id": first["id"], "error": {"code": -32602, "message": "invalid prompt"}})
        with pytest.raises(ACPResponseError, match="invalid prompt"):
            await failed
        fresh = asyncio.create_task(adapter.send_prompt(blocks))
        second = await peer.frames.get()
        assert second["params"]["generation"] > first["params"]["generation"]
        assert second["params"]["attemptId"] != first["params"]["attemptId"]
        await peer.send({"id": second["id"], "result": {"stopReason": "end_turn"}})
        await fresh


@pytest.mark.asyncio
async def test_acp_stdio_client_set_stderr_handler_delivers_clears_and_survives_errors():
    """Verify set_stderr_handler receives decoded lines, survives errors, and stops on None."""

    child_script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req['method'] == 'step1':\n"
        "        sys.stderr.buffer.write(b'line-one\\r\\n')\n"
        "        sys.stderr.buffer.write(b'trigger-error\\n')\n"
        "        sys.stderr.buffer.write(b'bad-\\xff-bytes\\n')\n"
        "        sys.stderr.buffer.flush()\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'step': 1}}) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    elif req['method'] == 'step2':\n"
        "        sys.stderr.buffer.write(b'ignored-after-clear\\n')\n"
        "        sys.stderr.buffer.flush()\n"
        "        sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': {'step': 2}}) + '\\n')\n"
        "        sys.stdout.flush()\n"
    )
    client = ACPStdioClient(sys.executable, ["-u", "-c", child_script], rpc_timeout_sec=5.0)
    seen: list[str] = []
    third_seen = asyncio.Event()

    def on_stderr(text: str) -> None:
        seen.append(text)
        if text == "trigger-error":
            raise RuntimeError("boom")
        if text.startswith("bad-"):
            third_seen.set()

    client.set_stderr_handler(on_stderr)
    await client.start()
    try:
        res1 = await client.call("step1", {})
        assert res1.result == {"step": 1}
        await asyncio.wait_for(third_seen.wait(), timeout=2.0)

        client.set_stderr_handler(None)
        res2 = await client.call("step2", {})
        assert res2.result == {"step": 2}
    finally:
        await client.close()

    assert seen == ["line-one", "trigger-error", "bad-\ufffd-bytes"]


@pytest.mark.asyncio
async def test_runner_auxiliary_failures_leave_delivery_intact_and_omit_private_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional persistence and interactive snapshots must not break the main stream."""
    from tldw_Server_API.app.core.Agent_Client_Protocol import interactive_controls, runner_client
    from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig

    runner = runner_client.ACPRunnerClient(ACPRunnerConfig(command="unused"))
    diagnostic = Mock()
    monkeypatch.setattr(runner_client, "logger", diagnostic)
    marker = "private-fixture-content"
    monkeypatch.setattr(runner, "_get_acp_session_store", AsyncMock(side_effect=RuntimeError(marker)))
    monkeypatch.setattr(interactive_controls, "get_acp_interactive_control_hub", Mock(side_effect=RuntimeError(marker)))
    monkeypatch.setattr(runner_client, "_publish_acp_bus_event", AsyncMock(return_value=1))
    broadcast = AsyncMock()
    monkeypatch.setattr(runner, "_broadcast_to_session", broadcast)
    await runner._persist_pending_decision(
        request_id=marker,
        session_id=marker,
        attempt_id=None,
        generation=1,
        decision_kind="permission",
        tool_name=marker,
        payload={"data": marker},
    )
    await runner._resolve_persisted_decision(marker, status="cancelled")
    params = {"sessionId": marker, "update": {"sessionUpdate": "plan", "entries": [marker]}}
    await runner._handle_notification(ACPMessage(jsonrpc="2.0", method="session/update", params=params))
    assert runner.pop_updates(marker) == [params]
    broadcast.assert_awaited_once()
    assert broadcast.await_args_list[0].args[1]["data"] == params
    assert diagnostic.warning.call_count == 3
    assert marker not in str(diagnostic.mock_calls)
