"""Exercise real ACP runner hooks and subscribers with local transport doubles."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException, WebSocketDisconnect

from tldw_Server_API.app.api.v1.endpoints import acp_multiplex as mux
from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as api
from tldw_Server_API.app.core.Agent_Client_Protocol import event_bus, hardening
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig, ACPSandboxConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPProtocolClient
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient
from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import (
    ACPSandboxRunnerManager,
    SandboxSessionHandle,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore


@pytest.fixture(params=["native", "sandbox"])
async def runtime(monkeypatch, tmp_path, request):
    """Use a real native launch or a sandbox transport restoration, without a child process."""
    monkeypatch.setattr(event_bus, "_SESSION_EVENT_BUSES", {})
    monkeypatch.setattr(hardening, "ACP_SESSION_UPDATE_QUEUE_MAXLEN", 2)
    db = ACPSessionsDB(db_path=str(tmp_path / "acp.db"))
    store = ACPSessionStore(db=db)
    if request.param == "native":
        runner = ACPRunnerClient(ACPRunnerConfig(command="local-peer", allowed_session_cwd_roots=[str(tmp_path)]))

        async def start(session_id):
            runner._client.call = AsyncMock(return_value=SimpleNamespace(result={"sessionId": session_id}))
            await runner.create_session(str(tmp_path), user_id=7)

        async def send(msg):
            await runner._handle_notification(msg)
    else:
        runner = ACPSandboxRunnerManager(ACPSandboxConfig(enabled=True, agent_command="local-peer"))
        monkeypatch.setattr(runner, "_store_control_record", Mock())
        monkeypatch.setattr(runner, "_delete_control_record", Mock())

        async def start(session_id):
            client = SimpleNamespace(call=AsyncMock(), close=AsyncMock())
            handle = SandboxSessionHandle(session_id, 7, "", "", client, None)
            monkeypatch.setattr(runner, "_load_control_record", lambda _: {"id": session_id, "user_id": 7})
            monkeypatch.setattr(runner, "_attach_to_existing_session", AsyncMock(return_value=handle))
            await runner._get_session(session_id)

        async def send(msg):
            await runner._handle_notification(msg, source_client=runner._sessions[msg.params["sessionId"]].client)

    monkeypatch.setattr(api, "_acp_enforce_control_rate_limit", Mock())
    monkeypatch.setattr(api, "_acp_record_audit_event", Mock())
    monkeypatch.setattr(api, "get_runner_client", AsyncMock(return_value=runner))
    monkeypatch.setattr(api, "get_acp_session_store", AsyncMock(return_value=store))
    monkeypatch.setattr(mux, "_authenticate_ws", AsyncMock(return_value=7))
    monkeypatch.setattr(mux, "_acp_ws_subprotocol", lambda _: None)
    monkeypatch.setattr(mux, "_resolve_acp_session_persona_id", AsyncMock(return_value=None))
    monkeypatch.setattr(mux, "get_runner_client", AsyncMock(return_value=runner))
    monkeypatch.setattr(mux, "_acp_ws_try_acquire_quota", lambda **kw: ({"id": kw["session_id"]}, None))

    async def update(session_id, index, kind="progress"):
        params = {"sessionId": session_id, "index": index, "update": {"sessionUpdate": kind}}
        await send(ACPMessage(jsonrpc="2.0", method="session/update", params=params))

    try:
        for sid in ("one", "two"):
            await start(sid)
            await store.register_session(sid, user_id=7)
        yield SimpleNamespace(runner=runner, start=start, update=update, db=db, store=store)
    finally:
        await runner.shutdown()
        db.close()


async def stream(user_id=7):
    """Start the SSE endpoint without buffering its infinite response in an ASGI client."""
    request = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    response = await api.acp_session_events_stream(request, "one", 0, SimpleNamespace(id=user_id))
    return response.body_iterator


@pytest.mark.asyncio
async def test_multiplex_before_first_notification_and_sse_share_one_sequence(runtime, monkeypatch):
    release = asyncio.Event()
    monkeypatch.setattr(mux, "_acp_ws_release_quota", lambda _: release.set())
    sent = asyncio.Queue()
    ready, done = asyncio.Event(), asyncio.Event()

    async def receive():
        if not ready.is_set():
            ready.set()
            return mux.MultiplexMessage.stream_open("one").to_json()
        subscribed.set()
        await done.wait()
        raise WebSocketDisconnect()

    subscribed = asyncio.Event()
    ws = SimpleNamespace(accept=AsyncMock(), send_text=sent.put, receive_text=receive)
    task = asyncio.create_task(mux.acp_multiplex_ws(ws))
    try:
        await asyncio.wait_for(subscribed.wait(), 2)
        assert sent.empty(), "multiplex failed to find a live bus before the first notification"
        with pytest.raises(HTTPException):
            await stream(8)
        sse = await stream()
        await runtime.update("two", 99)
        for index, kind in enumerate(("plan", "tool_call")):
            await runtime.update("one", index, kind)
            frame = json.loads(await asyncio.wait_for(sent.get(), 2))
            line = await asyncio.wait_for(sse.__anext__(), 2)
            event = json.loads(line.split("data: ", 1)[1])
            assert frame["payload"] == event
            assert event["sequence"] == index + 1
            assert event["payload"]["data"]["index"] == index
        await runtime.runner.close_session("one")
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(sse.__anext__(), 1)
        await asyncio.wait_for(release.wait(), 1)
        assert event_bus.get_session_event_bus("one") is None
        assert event_bus.get_session_event_bus("two").current_sequence == 1
    finally:
        done.set()
        await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_overflow_reported_once_per_polling_gap_without_disrupting_live_updates(runtime):
    live = asyncio.Queue()
    await runtime.runner.register_websocket("one", live.put)
    for index in range(5):
        await runtime.update("one", index)
        message = await asyncio.wait_for(live.get(), 2)
        assert message["data"]["index"] == index
        assert "dropped_updates" not in message["data"]
    await runtime.update("two", 12)
    assert len(runtime.runner._updates["one"]) == 2
    first = (await api.acp_session_updates("one", 1, SimpleNamespace(id=7))).updates
    assert first[0]["index"] == 3 and first[0]["dropped_updates"] == 3
    remaining = runtime.runner.pop_updates("one")
    assert remaining[0]["index"] == 4 and "dropped_updates" not in remaining[0]
    assert runtime.runner.pop_updates("two")[0]["index"] == 12
    for index in range(3):
        await runtime.update("one", index)
    await runtime.runner.close_session("one")
    await runtime.start("one")
    await runtime.update("one", 42)
    assert runtime.runner.pop_updates("one") == [
        {"sessionId": "one", "index": 42, "update": {"sessionUpdate": "progress"}}
    ]
    assert event_bus.get_session_event_bus("one").current_sequence == 1


@pytest.mark.asyncio
async def test_ttl_eviction_ends_waiting_sse_and_does_not_recreate_stream(runtime):
    sse = await stream()
    pending = asyncio.create_task(sse.__anext__())
    await asyncio.sleep(0)
    runtime.db.configure_quotas(session_ttl_seconds=0, max_session_duration_seconds=0)
    assert await runtime.store._evict_expired_sessions() == 2
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, 1)
    broadcast = runtime.runner._broadcast_to_session = AsyncMock()
    await runtime.update("one", 21)
    await runtime.update("one", 22, "plan")
    broadcast.assert_not_awaited()
    assert runtime.runner.pop_updates("one") == []
    assert event_bus.get_session_event_bus("one") is None
    with pytest.raises(HTTPException):
        await stream()


@pytest.mark.asyncio
async def test_replaced_runner_cannot_publish_into_or_retire_newer_session(runtime, tmp_path):
    replacement = ACPRunnerClient(ACPRunnerConfig(command="local-peer", allowed_session_cwd_roots=[str(tmp_path)]))
    replacement._client.call = AsyncMock(return_value=SimpleNamespace(result={"sessionId": "one"}))
    sse = await stream()
    try:
        await replacement.create_session(str(tmp_path), user_id=8)
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(sse.__anext__(), 1)
        current = event_bus.get_session_event_bus("one")
        await runtime.update("one", 33)
        assert current.current_sequence == 0
        await runtime.runner.close_session("one")
        assert event_bus.get_session_event_bus("one") is current
        await replacement._handle_notification(
            ACPMessage(jsonrpc="2.0", method="session/update", params={"sessionId": "one", "index": 44})
        )
        assert current.current_sequence == 1
    finally:
        await replacement.shutdown()


@pytest.mark.asyncio
async def test_retiring_from_other_thread_wakes_only_its_own_waiter(runtime):
    sse = await stream()
    pending = asyncio.create_task(sse.__anext__())
    await asyncio.sleep(0)
    await asyncio.to_thread(event_bus.retire_session_event_bus, "one")
    done, _ = await asyncio.wait({pending}, timeout=1)
    assert pending in done
    with pytest.raises(StopAsyncIteration):
        await pending
    assert event_bus.get_session_event_bus("two") is not None


@pytest.mark.asyncio
async def test_budget_end_releases_replay(runtime):
    await runtime.update("one", 42)
    bus = event_bus.get_session_event_bus("one")
    runtime.db.update_session_budget("one", 0, True)
    assert await runtime.store.check_and_enforce_budget("one")
    assert event_bus.get_session_event_bus("one") is None
    assert bus.snapshot() == []
    assert runtime.runner.pop_updates("one") == []


@pytest.mark.asyncio
async def test_stream_retirement_cancels_only_the_blocked_multiplex_forwarder(runtime):
    from tldw_Server_API.app.core.Agent_Client_Protocol.multiplex.manager import MultiplexManager

    entered = asyncio.Event()
    released = asyncio.Queue()

    async def blocked(_wire):
        entered.set()
        await asyncio.Event().wait()

    manager = MultiplexManager(
        "test",
        blocked,
        event_bus.get_session_event_bus,
        authorize_stream_fn=AsyncMock(return_value=(True, None, "quota")),
        release_stream_fn=lambda sid, token: released.put_nowait(sid),
    )
    try:
        for sid in ("one", "two"):
            await manager.handle_message(mux.MultiplexMessage.stream_open(sid).to_json())
        await runtime.update("one", 1)
        await asyncio.wait_for(entered.wait(), 1)
        await runtime.runner.close_session("one")
        assert await asyncio.wait_for(released.get(), 1) == "one"
        assert released.empty()
    finally:
        await manager.stop()
    assert released.get_nowait() == "two"


@pytest.fixture(params=["native", "sandbox"])
async def connected_runner(request, monkeypatch, tmp_path):
    """Run the real reader and RPC client with a controlled, in-memory peer."""
    monkeypatch.setattr(event_bus, "_SESSION_EVENT_BUSES", {})
    reader = None
    incoming: asyncio.Queue[dict[str, str]] = asyncio.Queue()
    sent: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    runner: ACPRunnerClient | ACPSandboxRunnerManager
    process = None
    if request.param == "native":
        runner = ACPRunnerClient(ACPRunnerConfig(command="local-peer", allowed_session_cwd_roots=[str(tmp_path)]))
        cwd = str(tmp_path)
        stdout = asyncio.StreamReader()
        client = runner._client
        process = SimpleNamespace(stdout=stdout, returncode=None)
        monkeypatch.setattr(client, "_proc", process)
        monkeypatch.setattr(client, "_send", sent.put)
        reader = client._reader_task = asyncio.create_task(client._read_loop())

        def feed(data):
            stdout.feed_data(data.encode())

        def eof():
            stdout.feed_eof()
    else:
        from tldw_Server_API.app.core.Agent_Client_Protocol import sandbox_runner_client as sandbox

        runner = ACPSandboxRunnerManager(ACPSandboxConfig(enabled=True, agent_command="local-peer", ssh_enabled=False))
        cwd = "/workspace"
        monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "1")
        monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "1")
        monkeypatch.setattr(runner, "_validate_runtime_requirements", Mock())
        monkeypatch.setattr(runner, "_store_control_record", Mock())
        monkeypatch.setattr(runner, "_delete_control_record", Mock())
        service = Mock()
        service.create_session.return_value.id = "sandbox"
        service.start_run_scaffold.return_value.id = "run"
        monkeypatch.setattr(sandbox._sandbox_default, "sandbox_service", service)
        hub = Mock()
        hub.subscribe_with_buffer.return_value = incoming
        hub.push_stdin.side_effect = lambda run, data, **kw: sent.put_nowait(json.loads(data))
        monkeypatch.setattr(sandbox, "get_hub", lambda: hub)

        def feed(data):
            incoming.put_nowait({"type": "stdout", "data": data})

        def eof():
            incoming.put_nowait({"type": "event", "event": "end"})

    async def start(*updates):
        nonlocal reader
        async with asyncio.timeout(2):
            task = asyncio.create_task(runner.create_session(cwd, user_id=7))
            call = await sent.get()
            if call["method"] == "initialize":
                feed(json.dumps({"id": call["id"], "result": {}}) + "\n")
                call = await sent.get()
            assert call["method"] == "session/new"
            frames = [{"id": call["id"], "result": {"sessionId": "fresh"}}]
            frames.extend({"method": "session/update", "params": {"sessionId": "fresh", "index": i}} for i in updates)
            feed("".join(json.dumps(frame) + "\n" for frame in frames))
            assert await task == "fresh"
            transport: ACPProtocolClient
            if isinstance(runner, ACPSandboxRunnerManager):
                reader = runner._sessions["fresh"].reader_task
                transport = runner._sessions["fresh"].client
            else:
                transport = runner._client
            await asyncio.gather(*transport._callback_tasks)

    async def disconnect():
        if reader is None or reader.done():
            return
        eof()
        await asyncio.wait_for(reader, 1)

    try:
        yield runner, start, disconnect
    finally:
        if process is not None:
            process.returncode = 0
        await disconnect()
        await runner.shutdown()


@pytest.mark.asyncio
async def test_session_reply_and_first_updates_in_one_read(connected_runner):
    runner, start, _ = connected_runner
    await start(1, 2)
    bus = event_bus.get_session_event_bus("fresh")
    assert bus is not None
    assert [event.payload["data"]["index"] for event in bus.snapshot()] == [1, 2]
    assert [item["index"] for item in runner.pop_updates("fresh")] == [1, 2]


@pytest.mark.asyncio
async def test_unexpected_reader_eof_retires_waiting_subscription(connected_runner):
    runner, start, disconnect = connected_runner
    await start()
    bus = event_bus.get_session_event_bus("fresh")
    assert bus is not None
    pending = asyncio.create_task(bus.subscribe("waiting").get())
    try:
        await disconnect()
        assert event_bus.get_session_event_bus("fresh") is None
        assert "fresh" not in runner._updates
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 1)
    finally:
        pending.cancel()


@pytest.mark.asyncio
async def test_reconnected_socket_replays_once_then_receives_one_live_update(runtime, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind

    await runtime.update("one", 1)
    bus = event_bus.get_session_event_bus("one")
    assert bus is not None
    messages = []
    delivered = asyncio.Event()

    async def send(message):
        messages.append(message)
        if message.get("sequence") == 3:
            delivered.set()

    async def receive():
        await runtime.update("one", 2)
        await bus.publish(AgentEvent(session_id="one", kind=AgentEventKind.LIFECYCLE, payload={}))
        await delivered.wait()
        raise WebSocketDisconnect()

    socket = SimpleNamespace(accept=AsyncMock(), close=AsyncMock())
    stream = SimpleNamespace(start=AsyncMock(), stop=AsyncMock(), send_json=send, receive_json=receive)
    monkeypatch.setattr(api._streams, "WebSocketStream", lambda *args, **kwargs: stream)
    monkeypatch.setattr(api, "_authenticate_ws", AsyncMock(return_value=7))
    monkeypatch.setattr(api, "_acp_ws_subprotocol", lambda _: None)
    monkeypatch.setattr(api, "_resolve_acp_session_persona_id", AsyncMock(return_value=None))
    monkeypatch.setattr(api, "_acp_ws_try_acquire_quota", lambda **kw: ("quota", None))
    monkeypatch.setattr(api, "_acp_ws_release_quota", Mock())
    await asyncio.wait_for(api.acp_session_stream(socket, "one", 1), 2)
    frames = [message for message in messages if "sequence" in message]
    assert [message["sequence"] for message in frames] == [1, 2, 3]
    assert frames[0]["payload"]["data"]["index"] == 1
    assert frames[1]["type"] == "update" and frames[1]["data"]["index"] == 2
    assert frames[2]["kind"] == "lifecycle"


@pytest.mark.asyncio
async def test_reconnected_socket_delivers_gap_and_dedups_live_runner_broadcast_types(runtime, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind

    await runtime.update("one", 1)
    bus = event_bus.get_session_event_bus("one")
    assert bus is not None
    # Publish a gap event right before register_websocket completes (seq <= live_cutoff)
    orig_register = runtime.runner.register_websocket

    async def register_with_gap(session_id, send_fn):
        await bus.publish(
            AgentEvent(
                session_id="one",
                kind=AgentEventKind.LIFECYCLE,
                payload={"type": "prompt_settled", "stage": "gap"},
            )
        )
        return await orig_register(session_id, send_fn)

    monkeypatch.setattr(runtime.runner, "register_websocket", register_with_gap)
    messages = []
    delivered = asyncio.Event()

    async def send(message):
        messages.append(message)
        if message.get("sequence") == 4:
            delivered.set()

    async def receive():
        # Live runner-broadcast type published after live_cutoff should be suppressed by bus forwarder
        await bus.publish(
            AgentEvent(
                session_id="one",
                kind=AgentEventKind.LIFECYCLE,
                payload={"type": "permission_request", "stage": "live"},
            )
        )
        await bus.publish(AgentEvent(session_id="one", kind=AgentEventKind.LIFECYCLE, payload={"stage": "tail"}))
        await delivered.wait()
        raise WebSocketDisconnect()

    socket = SimpleNamespace(accept=AsyncMock(), close=AsyncMock())
    stream = SimpleNamespace(start=AsyncMock(), stop=AsyncMock(), send_json=send, receive_json=receive)
    monkeypatch.setattr(api._streams, "WebSocketStream", lambda *args, **kwargs: stream)
    monkeypatch.setattr(api, "_authenticate_ws", AsyncMock(return_value=7))
    monkeypatch.setattr(api, "_acp_ws_subprotocol", lambda _: None)
    monkeypatch.setattr(api, "_resolve_acp_session_persona_id", AsyncMock(return_value=None))
    monkeypatch.setattr(api, "_acp_ws_try_acquire_quota", lambda **kw: ("quota", None))
    monkeypatch.setattr(api, "_acp_ws_release_quota", Mock())
    await asyncio.wait_for(api.acp_session_stream(socket, "one", 1), 2)
    frames = [message for message in messages if "sequence" in message]
    assert [message["sequence"] for message in frames] == [1, 2, 4]
    assert frames[1]["payload"]["stage"] == "gap"
    assert frames[2]["payload"]["stage"] == "tail"


@pytest.mark.asyncio
async def test_sandbox_create_session_captures_updates_while_sessions_lock_contended(monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import sandbox_runner_client as sandbox

    monkeypatch.setattr(event_bus, "_SESSION_EVENT_BUSES", {})
    incoming: asyncio.Queue[dict[str, str]] = asyncio.Queue()
    sent: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    runner = ACPSandboxRunnerManager(ACPSandboxConfig(enabled=True, agent_command="local-peer", ssh_enabled=False))
    monkeypatch.setenv("SANDBOX_BACKGROUND_EXECUTION", "1")
    monkeypatch.setenv("SANDBOX_ENABLE_EXECUTION", "1")
    monkeypatch.setattr(runner, "_validate_runtime_requirements", Mock())
    monkeypatch.setattr(runner, "_store_control_record", Mock())
    monkeypatch.setattr(runner, "_delete_control_record", Mock())
    service = Mock()
    service.create_session.return_value.id = "sandbox"
    service.start_run_scaffold.return_value.id = "run"
    monkeypatch.setattr(sandbox._sandbox_default, "sandbox_service", service)
    hub = Mock()
    hub.subscribe_with_buffer.return_value = incoming
    hub.push_stdin.side_effect = lambda run, data, **kw: sent.put_nowait(json.loads(data))
    monkeypatch.setattr(sandbox, "get_hub", lambda: hub)
    try:
        async with asyncio.timeout(2):
            task = asyncio.create_task(runner.create_session("/workspace", user_id=7))
            call = await sent.get()
            if call["method"] == "initialize":
                incoming.put_nowait({"type": "stdout", "data": json.dumps({"id": call["id"], "result": {}}) + "\n"})
                call = await sent.get()
            assert call["method"] == "session/new"
            # Hold _sessions_lock across the session/new reply and immediate update burst
            async with runner._sessions_lock:
                frames = [
                    {"id": call["id"], "result": {"sessionId": "locked"}},
                    {"method": "session/update", "params": {"sessionId": "locked", "index": 99}},
                ]
                incoming.put_nowait({"type": "stdout", "data": "".join(json.dumps(f) + "\n" for f in frames)})
                for _ in range(5):
                    await asyncio.sleep(0)
            assert await task == "locked"
            await asyncio.gather(*runner._sessions["locked"].client._callback_tasks)
            bus = event_bus.get_session_event_bus("locked")
            assert bus is not None
            assert [event.payload["data"]["index"] for event in bus.snapshot()] == [99]
            assert [item["index"] for item in runner.pop_updates("locked")] == [99]
    finally:
        incoming.put_nowait({"type": "event", "event": "end"})
        await runner.shutdown()
