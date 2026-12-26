"""Lifecycle regressions using the real ACP clients and controlled byte streams."""
from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import sandbox_runner_client, stdio_client
from tldw_Server_API.app.core.Agent_Client_Protocol.config import ACPRunnerConfig, ACPSandboxConfig
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient
from tldw_Server_API.app.core.Agent_Client_Protocol.sandbox_runner_client import ACPSandboxRunnerManager
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPMessage, ACPResponseError, ACPStdioClient
from tldw_Server_API.app.core.Agent_Client_Protocol.stream_client import ACPStreamClient


class Peer:
    """Supply stdout bytes and control write completion independently of replies."""

    client: ACPStdioClient | ACPStreamClient

    def __init__(self):
        self.frames = asyncio.Queue()
        self.incoming = asyncio.Queue()
        self.stdout = asyncio.StreamReader()
        self.stderr = asyncio.StreamReader()
        self.release_write = asyncio.Event()
        self.release_write.set()
        self.break_write = False
        self.reader = None

    def write(self, data):
        self.frames.put_nowait(json.loads(data))

    async def drain(self):
        await self.release_write.wait()
        if self.break_write:
            raise BrokenPipeError("controlled write failed")

    async def send_bytes(self, data):
        self.write(data)
        await self.drain()

    async def send(self, *frames):
        data = "".join(json.dumps({"jsonrpc": "2.0", **frame}) + "\n" for frame in frames)
        if self.reader is None:
            self.stdout.feed_data(data.encode())
        else:
            self.incoming.put_nowait({"type": "stdout", "data": data})

    def end_reader(self):
        if self.reader is None:
            self.stdout.set_exception(OSError("controlled reader failure"))
        else:
            self.incoming.put_nowait({"type": "stdout", "data": "[]\n"})


@pytest.fixture(params=["stdio", "stream"])
async def peer(request, monkeypatch):
    peer = Peer()
    if request.param == "stdio":
        async def spawn(*_args, **_kwargs):
            async def wait():
                return 0

            def terminate():
                proc.returncode = 0

            peer.stdout = asyncio.StreamReader()
            proc = SimpleNamespace(stdin=peer, stdout=peer.stdout, stderr=peer.stderr, returncode=None,
                                   terminate=terminate, wait=wait)
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        peer.client = ACPStdioClient("controlled-peer", [], rpc_timeout_sec=0)
    else:
        manager = ACPSandboxRunnerManager(ACPSandboxConfig(enabled=True, agent_command="controlled-peer"))
        peer.client = ACPStreamClient(peer.send_bytes, rpc_timeout_sec=0)
        peer.reader = asyncio.create_task(manager._reader_loop("controlled-run", peer.incoming, peer.client))
    await peer.client.start()
    try:
        yield peer
    finally:
        peer.release_write.set()
        await peer.client.close()
        if peer.reader is not None:
            peer.reader.cancel()
            await asyncio.gather(peer.reader, return_exceptions=True)


@pytest.mark.parametrize("debug_enabled", [True, False])
async def test_stderr_metadata_only_and_rpc_continues(
    peer: Peer, monkeypatch: pytest.MonkeyPatch, debug_enabled: bool
) -> None:
    """No diagnostic content may reach the logger, even before level filtering."""
    marker = "synthetic-private-α"
    encoded = base64.b64encode(marker.encode()).decode()
    messages: list[str] = []
    log_inputs: list[str] = []
    conversions: list[str] = []

    class FrameData(str):
        """Track conversion of sandbox payloads even when debug is disabled."""

        def encode(self, encoding: str = "utf-8", errors: str = "strict") -> bytes:
            conversions.append("encode")
            return super().encode(encoding, errors)

        def __repr__(self) -> str:
            conversions.append("repr")
            return super().__repr__()

        def __format__(self, spec: str) -> str:
            conversions.append("format")
            return super().__format__(spec)

    def debug(template: str, *args: object) -> None:
        log_inputs.extend(map(str, (template, *args)))
        if debug_enabled:
            messages.append(template.format(*args))

    client = peer.client
    module = stdio_client if isinstance(client, ACPStdioClient) else sandbox_runner_client
    monkeypatch.setattr(module, "logger", SimpleNamespace(debug=debug))
    async with asyncio.timeout(2):
        call = asyncio.create_task(client.call("agent/list"))
        request = await peer.frames.get()
        if isinstance(client, ACPStdioClient):
            lengths = [len(marker.encode()) + 1]
            peer.stderr.feed_data(marker.encode() + b"\n")
            peer.stderr.feed_eof()
            assert client._stderr_task is not None
            await client._stderr_task
        else:
            lengths = [len(marker), len(encoded)]
            for _ in range(64):
                peer.incoming.put_nowait({"type": "stderr", "encoding": "utf8", "data": FrameData(marker)})
                peer.incoming.put_nowait({"type": "stderr", "encoding": "base64", "data": FrameData(encoded)})
        await peer.send({"id": request["id"], "result": {"ok": True}})
        assert (await call).result == {"ok": True}
        failed = asyncio.create_task(client.call("unknown"))
        request = await peer.frames.get()
        await peer.send({"id": request["id"], "error": {"code": -32601, "message": "unknown method"}})
        with pytest.raises(ACPResponseError) as exc:
            await failed
        assert exc.value.code == -32601
    assert all("synthetic-private" not in value and encoded not in value for value in log_inputs)
    assert not conversions
    if debug_enabled:
        for length in lengths:
            assert any("stderr" in message and str(length) in message for message in messages)


@pytest.mark.parametrize("peer", ["stdio"], indirect=True)
async def test_oversized_stderr_drains_and_resumes_at_next_complete_line(peer: Peer) -> None:
    """An oversized line must not kill the reader or deliver a partial tail."""
    lines: list[str] = []
    assert isinstance(peer.client, ACPStdioClient) and peer.client._stderr_task is not None
    peer.client.set_stderr_handler(lines.append)
    peer.stderr.feed_data(b"x" * 300_000)
    await asyncio.sleep(0)
    peer.stderr.feed_data(b"tail\r\nnext\nfinal")
    peer.stderr.feed_eof()
    await asyncio.wait_for(peer.client._stderr_task, timeout=2)
    assert peer.stderr.at_eof()
    assert lines == ["next", "final"]


async def test_deadline_includes_waiting_for_write(peer):
    peer.release_write.clear()
    async with asyncio.timeout(1):
        with pytest.raises(ACPResponseError, match="timed out") as exc:
            await peer.client.call("agent/list", timeout_sec=0.02)
    assert exc.value.code == -32000
    assert not peer.client._pending


@pytest.mark.parametrize("failure", ["reader", "write"])
async def test_connection_failure_settles_calls_including_blocked_send(peer, failure):
    first = asyncio.create_task(peer.client.call("first"))
    await peer.frames.get()
    peer.release_write.clear()
    second = asyncio.create_task(peer.client.call("second"))
    await peer.frames.get()
    if failure == "reader":
        peer.end_reader()
    else:
        peer.break_write = True
        peer.release_write.set()
    async with asyncio.timeout(1):
        results = await asyncio.gather(first, second, return_exceptions=True)
    assert all(isinstance(result, (ACPResponseError, BrokenPipeError)) for result in results)
    assert not peer.client._pending
    assert not peer.client.is_running
    with pytest.raises(ACPResponseError):
        await peer.client.call("already closed")


async def test_cancel_late_reply_and_restart(peer):
    seen = []
    first = asyncio.create_task(peer.client.call("first", on_response_received=lambda: seen.append("late")))
    old = await peer.frames.get()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    client = peer.client
    assert not client._pending
    assert not client._response_observers
    await client.close()
    await client.start()
    second = asyncio.create_task(client.call("second", timeout_sec=1))
    fresh = await peer.frames.get()
    await peer.send({"id": old["id"], "result": {}},
                    {"id": fresh["id"], "error": {"message": "test reply", "code": -32602}})
    with pytest.raises(ACPResponseError, match="test reply") as exc:
        await second
    assert exc.value.code == -32602
    assert not seen


@pytest.mark.parametrize("method", ["session/request_permission", "session/update", "other/request"])
async def test_blocked_callback_allows_two_independent_replies_and_is_joined_on_close(peer, method):
    entered = asyncio.Event()
    stopped = asyncio.Event()

    async def callback(msg):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return ACPMessage(jsonrpc="2.0", id=msg.id, result={})

    if isinstance(peer.client, ACPStdioClient):
        peer.client._register_permission_session("owned")
    peer.client.set_notification_handler(callback)
    peer.client.set_request_handler(callback)
    calls = [asyncio.create_task(peer.client.call(method)) for method in ("first", "second")]
    ids = [(await peer.frames.get())["id"] for _ in calls]
    kwargs = {} if method == "session/update" else {"id": 99}
    await peer.send({"method": method, "params": {"sessionId": "owned"}, **kwargs})
    await asyncio.wait_for(entered.wait(), 1)
    await peer.send(*({"id": key, "result": key} for key in ids))
    async with asyncio.timeout(1):
        assert [msg.result for msg in await asyncio.gather(*calls)] == ids
    await peer.client.close()
    assert stopped.is_set()


@pytest.mark.parametrize("backend", ["native", "sandbox"])
async def test_slow_websocket_preserves_fifo_and_other_subscriber_progress(backend):
    manager = (ACPRunnerClient(ACPRunnerConfig(command="controlled-peer", args=[])) if backend == "native"
               else ACPSandboxRunnerManager(ACPSandboxConfig(enabled=True, agent_command="controlled-peer")))
    release = asyncio.Event()
    started = asyncio.Event()
    received = asyncio.Queue()
    fast = asyncio.Queue()

    async def slow(message):
        started.set()
        await release.wait()
        received.put_nowait(message)

    await manager.register_websocket("owned", slow)
    await manager.register_websocket("owned", fast.put)
    try:
        async with asyncio.timeout(1):
            for n in range(3):
                await manager._broadcast_to_session("owned", {"n": n})
            await started.wait()
            assert [await fast.get() for _ in range(3)] == [{"n": n} for n in range(3)]
            release.set()
            assert [await received.get() for _ in range(3)] == [{"n": n} for n in range(3)]
    finally:
        release.set()
        await manager.unregister_websocket("owned", slow)
        await manager.unregister_websocket("owned", fast.put)


async def test_close_retires_blocked_stop_before_restart(peer):
    peer.release_write.clear()
    stop = asyncio.create_task(peer.client.notify("session/cancel", {"sessionId": "owned"}))
    await peer.frames.get()
    await peer.client.close()
    await peer.client.start()
    async with asyncio.timeout(1):
        with pytest.raises(ACPResponseError, match="closed"):
            await stop


async def test_callback_saturation_closes_and_joins_without_dropping_frames(peer, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import rpc_client

    monkeypatch.setattr(rpc_client, "MAX_PENDING_CALLBACKS", 2)
    entered = []
    stopped = asyncio.Event()

    async def blocked(msg):
        entered.append(msg.params["n"])
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    peer.client.set_notification_handler(blocked)
    request = asyncio.create_task(peer.client.call("probe"))
    await peer.frames.get()
    await peer.send(*({"method": "session/update", "params": {"sessionId": "owner", "n": n}} for n in range(3)))
    with pytest.raises(ACPResponseError):
        await asyncio.wait_for(request, 1)
    await asyncio.wait_for(stopped.wait(), 1)
    assert entered == [0]
    assert not peer.client.is_running


@pytest.mark.parametrize("cause", ["disconnect", "overflow", "failed send"])
async def test_last_subscriber_departure_settles_outstanding_decision(cause):
    from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import PendingPermission

    manager = ACPRunnerClient(ACPRunnerConfig(command="controlled-peer", args=[]))
    entered = asyncio.Event()
    stopped = asyncio.Event()

    async def subscriber(message):
        entered.set()
        try:
            if cause == "failed send":
                raise ConnectionError("test subscriber disconnected")
            await asyncio.Event().wait()
        finally:
            stopped.set()

    await manager.register_websocket("owned", subscriber)
    registry = manager._ws_registry["owned"]
    registry.delivery_limit = 1
    decision = asyncio.get_running_loop().create_future()
    registry.pending_permissions["r"] = PendingPermission("r", "owned", "test", {}, 99, future=decision)
    try:
        await manager._broadcast_to_session("owned", {"type": "permission_request"})
        await asyncio.wait_for(entered.wait(), 1)
        if cause == "disconnect":
            await manager.unregister_websocket("owned", subscriber)
        elif cause == "overflow":
            for n in range(2):
                await manager._broadcast_to_session("owned", {"n": n})
        assert await asyncio.wait_for(decision, 1) == {"outcome": "cancelled"}
        await asyncio.wait_for(stopped.wait(), 1)
        assert not registry.pending_permissions
        assert not manager.has_websocket_connections("owned")
    finally:
        await manager.shutdown()


async def test_direct_websocket_response_follows_preceding_broadcasts_and_signals_overflow():
    manager = ACPRunnerClient(ACPRunnerConfig(command="controlled-peer", args=[]))
    release = asyncio.Event()
    started = asyncio.Event()
    received = asyncio.Queue()

    async def socket_send(frame):
        started.set()
        await release.wait()
        received.put_nowait(frame["type"])

    sender = await manager.register_websocket("owned", socket_send)
    try:
        await manager._broadcast_to_session("owned", {"type": "update"})
        await asyncio.wait_for(started.wait(), 1)
        await manager._broadcast_to_session("owned", {"type": "prompt_settled"})
        await sender.send_json({"type": "prompt_complete"})
        release.set()
        async with asyncio.timeout(1):
            assert [await received.get() for _ in range(3)] == ["update", "prompt_settled", "prompt_complete"]
        release.clear()
        manager._ws_registry["owned"].delivery_limit = 1
        for _ in range(3):
            await manager._broadcast_to_session("owned", {"type": "update"})
        await asyncio.wait_for(sender.failed.wait(), 1)
        with pytest.raises(ConnectionError):
            await sender.send_json({"type": "prompt_complete"})
    finally:
        release.set()
        await manager.shutdown()


def test_sandbox_stdin_reports_required_write_failure(monkeypatch):
    from tldw_Server_API.app.core.Sandbox.streams import RunStreamHub

    hub = RunStreamHub()
    queue = hub.get_stdin_queue("owned")

    def broken(_frame):
        raise OSError("controlled runner unavailable")

    monkeypatch.setattr(queue, "put_nowait", broken)
    hub.push_stdin("owned", b"best effort")
    with pytest.raises(ConnectionError, match="stdin"):
        hub.push_stdin("owned", b"RPC request", required=True)


async def test_stdio_restart_waits_until_the_previous_reader_is_retired(monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    spawned = []

    async def spawn(*_args, **_kwargs):
        async def wait():
            entered.set()
            await release.wait()
            return 0

        def terminate():
            proc.returncode = 0

        proc = SimpleNamespace(stdin=None, stdout=asyncio.StreamReader(), stderr=None,
                               returncode=None, wait=wait, terminate=terminate)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    client = ACPStdioClient("controlled-peer", [])
    await client.start()
    closing = asyncio.create_task(client.close())
    await asyncio.wait_for(entered.wait(), 1)
    restart = asyncio.create_task(client.start())
    try:
        done, _ = await asyncio.wait((restart,), timeout=0.02)
        assert not done
    finally:
        release.set()
        await asyncio.gather(closing, restart)
        try:
            assert len(spawned) == 2
            assert client.is_running
        finally:
            await client.close()


async def test_overloaded_socket_receives_retry_close_and_releases_its_subscription(monkeypatch):
    from fastapi import WebSocketDisconnect

    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoint

    session = "controlled-socket"
    manager = ACPRunnerClient(ACPRunnerConfig(command="controlled-peer", args=[]))
    manager._session_owners[session] = 7
    started = asyncio.Event()
    disconnected = asyncio.Event()
    codes = []

    class Socket:
        headers = {}

        async def accept(self, subprotocol=None):
            pass

        async def send_json(self, message):
            started.set()
            await asyncio.Event().wait()

        async def close(self, code):
            codes.append(code)
            disconnected.set()

        async def receive_json(self):
            await disconnected.wait()
            raise WebSocketDisconnect(codes[-1])

    async def authenticate(*_args, **_kwargs):
        return 7

    async def get_runner():
        return manager

    async def no_persona(*_args, **_kwargs):
        return None

    monkeypatch.setattr(endpoint, "_authenticate_ws", authenticate)
    monkeypatch.setattr(endpoint, "get_runner_client", get_runner)
    monkeypatch.setattr(endpoint, "_resolve_acp_session_persona_id", no_persona)
    connection = asyncio.create_task(endpoint.acp_session_stream(Socket(), session, last_sequence=0))
    try:
        await asyncio.wait_for(started.wait(), 1)
        manager._ws_registry[session].delivery_limit = 1
        await manager._broadcast_to_session(session, {"type": "update"})
        await manager._broadcast_to_session(session, {"type": "update"})
        await asyncio.wait_for(connection, 1)
        assert codes == [1013]
        assert not manager.has_websocket_connections(session)
    finally:
        connection.cancel()
        await asyncio.gather(connection, return_exceptions=True)
        await manager.shutdown()


async def test_runner_factory_retires_dead_reader_before_publishing_replacement(monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import config, runner_client

    events = []

    class Runner:
        is_running = False

        def __init__(self, name):
            self.name = name

        async def start(self):
            events.append(("start", self.name))
            if self.name == "broken":
                raise OSError("controlled startup failure")
            self.is_running = True

        async def shutdown(self):
            events.append(("close", self.name))

    monkeypatch.setattr(config, "load_acp_sandbox_config", lambda: SimpleNamespace(enabled=False))
    monkeypatch.setattr(runner_client, "_runner_client", Runner("old"))
    successors = iter((Runner("broken"), Runner("live")))
    monkeypatch.setattr(ACPRunnerClient, "from_config", lambda: next(successors))
    with pytest.raises(OSError, match="startup"):
        await runner_client.get_runner_client()
    runner = await runner_client.get_runner_client()
    assert runner.is_running
    assert events == [("close", "old"), ("start", "broken"), ("close", "broken"), ("start", "live")]


async def test_session_new_reply_does_not_require_a_free_callback_slot(peer, monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import rpc_client

    monkeypatch.setattr(rpc_client, "MAX_PENDING_CALLBACKS", 1)
    occupied = asyncio.Event()

    async def blocked(_msg):
        occupied.set()
        await asyncio.Event().wait()

    peer.client.set_notification_handler(blocked)
    async with asyncio.timeout(1):
        await peer.send({"method": "session/update", "params": {"sessionId": "previous"}})
        await occupied.wait()
        opening = asyncio.create_task(peer.client.call("session/new"))
        call = await peer.frames.get()
        await peer.send({"id": call["id"], "result": {"sessionId": "new"}})
        assert (await opening).result == {"sessionId": "new"}
