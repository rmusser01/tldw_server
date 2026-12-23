"""Admission, cancellation and teardown of the Sandbox run WebSocket."""

from __future__ import annotations

import asyncio
from itertools import count
from types import SimpleNamespace

import pytest
from starlette.websockets import WebSocketDisconnect, WebSocketState

from tldw_Server_API.app.api.v1.endpoints import sandbox
from tldw_Server_API.app.core.Sandbox import default_service, streams
from tldw_Server_API.app.core.Streaming.streams import WebSocketStream

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(10)]
_users = count(82100, 2)


class HandshakeFailure(RuntimeError):
    """An injected setup error which should propagate after cleanup."""


class Socket:
    """A WebSocket peer that can interrupt the handshake or first delivery."""

    def __init__(self, failure: str, *, resume: bool = False) -> None:
        self.failure = failure
        self.headers = {}
        self.query_params = {"from_seq": "2"} if resume else {}
        self.accepting = asyncio.Event()
        self.frames: list[dict] = []
        self.closed: list[int] = []
        self.application_state = WebSocketState.CONNECTING

    async def accept(self, **kwargs) -> None:
        self.accepting.set()
        if self.failure == "accept":
            raise HandshakeFailure()
        if self.failure == "cancel":
            await asyncio.Event().wait()
        self.application_state = WebSocketState.CONNECTED

    async def send_json(self, frame: dict) -> None:
        self.frames.append(frame)
        if self.failure == "send":
            raise OSError("write failed")
        raise WebSocketDisconnect()

    async def receive_json(self) -> None:
        await asyncio.Event().wait()

    async def close(self, code: int = 1000) -> None:
        self.closed.append(code)
        self.application_state = WebSocketState.DISCONNECTED


def _snapshot(hub: streams.RunStreamHub, run: str) -> tuple:
    """Capture all five reservation dimensions and the actual registered queues."""
    return (
        sandbox._SANDBOX_WS_ACTIVE_TOTAL,
        dict(sandbox._SANDBOX_WS_ACTIVE_BY_USER),
        dict(sandbox._SANDBOX_WS_ACTIVE_BY_PERSONA),
        dict(sandbox._SANDBOX_WS_ACTIVE_BY_SESSION),
        dict(sandbox._SANDBOX_WS_ACTIVE_BY_RUN),
        [entry[1] for entry in hub._queues.get(run, ())],
    )


@pytest.fixture
async def admission(monkeypatch: pytest.MonkeyPatch):
    """Keep an independent user and subscriber active throughout every failure."""
    user = next(_users)
    run = f"handshake-{user}"
    status = SimpleNamespace(persona_id=f"persona-{user}", session_id=f"session-{user}")
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", str(user))
    monkeypatch.setenv("SANDBOX_WS_MAX_CONNECTIONS_PER_USER", "1")
    monkeypatch.setenv("SANDBOX_WS_SYNTHETIC_FRAMES_FOR_TESTS", "false")
    service = default_service.sandbox_service
    monkeypatch.setattr(service._orch, "get_run_owner", lambda rid: str(user))
    monkeypatch.setattr(service, "get_run", lambda rid: status)
    hub = streams.RunStreamHub()
    monkeypatch.setattr(streams, "_HUB", hub)
    hub.set_loop(asyncio.get_running_loop())
    hub.publish_event(run, "start")
    hub.publish_stdout(run, b"tail")
    existing = hub.subscribe_with_buffer(run)
    token, _ = sandbox._sandbox_ws_try_acquire_quota(
        user_id=user + 1, run_id=run, persona_id=status.persona_id, session_id=status.session_id
    )
    assert token is not None
    try:
        yield hub, run
    finally:
        sandbox._sandbox_ws_release_quota(token)
        hub.unsubscribe(run, existing)
        hub.cleanup_run(run)


@pytest.mark.parametrize("failure", ["subscribe", "accept", "start", "send", "disconnect"])
@pytest.mark.parametrize("resume", [False, True])
async def test_failure_releases_only_acquired_resources(
    admission, monkeypatch: pytest.MonkeyPatch, failure: str, resume: bool
) -> None:
    hub, run = admission
    before = _snapshot(hub, run)
    socket = Socket(failure, resume=resume)

    def fail_subscribe(*args) -> None:
        raise HandshakeFailure()

    async def fail_start(wrapper: WebSocketStream) -> None:
        raise HandshakeFailure()

    if failure == "subscribe":
        method = "subscribe_with_buffer_from_seq" if resume else "subscribe_with_buffer"
        monkeypatch.setattr(hub, method, fail_subscribe)
    elif failure == "start":
        monkeypatch.setattr(WebSocketStream, "start", fail_start)

    if failure in {"send", "disconnect"}:
        await sandbox.stream_run_logs(socket, run)
        assert [frame["seq"] for frame in socket.frames] == [2 if resume else 1]
    else:
        with pytest.raises(HandshakeFailure):
            await sandbox.stream_run_logs(socket, run)
    assert _snapshot(hub, run) == before
    if failure in {"start", "send", "disconnect"}:
        assert socket.closed == [1000]


async def test_cancelled_accept_releases_single_user_slot_before_reconnect(admission) -> None:
    hub, run = admission
    before = _snapshot(hub, run)
    pending = Socket("cancel")
    task = asyncio.create_task(sandbox.stream_run_logs(pending, run))
    try:
        await asyncio.wait_for(pending.accepting.wait(), 1)
        assert _snapshot(hub, run)[0] == before[0] + 1
        rejected = Socket("disconnect")
        await sandbox.stream_run_logs(rejected, run)
        assert rejected.closed == [4429]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert _snapshot(hub, run) == before

    resumed = Socket("disconnect", resume=True)
    await sandbox.stream_run_logs(resumed, run)
    assert [frame["seq"] for frame in resumed.frames] == [2]
    assert _snapshot(hub, run) == before
