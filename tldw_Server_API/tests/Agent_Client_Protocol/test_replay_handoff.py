"""End-to-end checks for retained ACP events and live subscription handoff."""

from __future__ import annotations

import asyncio
import json
from builtins import anext
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import WebSocketDisconnect

from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.sse_consumer import SSEConsumer
from tldw_Server_API.app.core.Agent_Client_Protocol.consumers.ws_broadcaster import WSBroadcaster
from tldw_Server_API.app.core.Agent_Client_Protocol.event_bus import SessionEventBus
from tldw_Server_API.app.core.Agent_Client_Protocol.events import AgentEvent, AgentEventKind
from tldw_Server_API.app.core.Agent_Client_Protocol.multiplex.manager import MultiplexManager
from tldw_Server_API.app.core.Agent_Client_Protocol.multiplex.protocol import MultiplexMessage
from tldw_Server_API.app.core.Agent_Client_Protocol.runner_client import ACPRunnerClient, ACPRunnerConfig

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
SESSION = "replay-session"


async def publish(bus: SessionEventBus, count: int = 1) -> None:
    """Publish fresh events so their sequences can be checked independently."""
    for _ in range(count):
        await bus.publish(AgentEvent(SESSION, AgentEventKind.HEARTBEAT, {}))


async def test_sse_and_multiplex_replay_across_queue_bound() -> None:
    """A mid-replay publish must come after all 1,500 retained events on both transports."""
    bus = SessionEventBus(SESSION)
    await publish(bus, 1500)
    consumer = SSEConsumer(from_sequence=1)
    mux_sequences: list[int] = []
    paused = asyncio.Event()
    resume = asyncio.Event()
    caught_up = asyncio.Event()

    async def send(raw: str) -> None:
        data = json.loads(raw)["payload"]
        mux_sequences.append(data["sequence"])
        if data["sequence"] == 1:
            paused.set()
            await resume.wait()
        if data["sequence"] == 1501:
            caught_up.set()

    mux = MultiplexManager("client", send, lambda _: bus, ping_interval=0)
    await consumer.start(bus)
    lines = consumer.iter_sse_lines()
    try:
        await mux.handle_message(MultiplexMessage.stream_open(SESSION, last_sequence=1).to_json())
        await asyncio.wait_for(paused.wait(), 2)
        for expected in range(1, 1502):
            line = await asyncio.wait_for(anext(lines), 2)
            assert json.loads(line.split("data: ")[1])["sequence"] == expected
            if expected == 1:
                await publish(bus)
                resume.set()
        await asyncio.wait_for(caught_up.wait(), 2)
        assert mux_sequences == list(range(1, 1502))
    finally:
        await lines.aclose()
        await consumer.stop()
        await mux.stop()
    assert not bus._subscribers


async def test_exactly_full_page_hands_off_to_bounded_live_delivery() -> None:
    """A publish before the first read cannot overflow a full replay page."""
    bus = SessionEventBus(SESSION)
    await publish(bus, 1000)
    replay = bus.subscribe("replay", from_sequence=1)
    live = bus.subscribe("live", from_sequence=0)
    assert replay.maxsize == live.maxsize == 1000
    assert live.empty()
    await publish(bus)
    assert [replay.get_nowait().sequence for _ in range(1001)] == list(range(1, 1002))
    await publish(bus)
    assert replay.get_nowait().sequence == 1002
    assert [live.get_nowait().sequence, live.get_nowait().sequence] == [1001, 1002]


@pytest.mark.parametrize("stale_at_open", [True, False])
async def test_retention_gap_reports_the_next_available_sequence(stale_at_open: bool) -> None:
    """Initial and mid-replay eviction signal the missing range before resuming."""
    bus = SessionEventBus(SESSION, max_buffer=4, subscriber_queue_size=2)
    await publish(bus, 8 if stale_at_open else 4)
    replay = bus.subscribe("replay", from_sequence=1)
    if not stale_at_open:
        await publish(bus, 4)
        assert [replay.get_nowait().sequence, replay.get_nowait().sequence] == [1, 2]
    gap = replay.get_nowait()
    assert gap.kind == AgentEventKind.ERROR
    assert gap.payload == {
        "code": "replay_gap",
        "requested_sequence": 1 if stale_at_open else 3,
        "available_sequence": 5,
    }
    assert [replay.get_nowait().sequence for _ in range(4)] == [5, 6, 7, 8]
    assert replay.empty()


class Observer:
    """Controlled socket that can suspend replay or fail during setup."""

    headers: dict[str, str] = {}
    query_params: dict[str, str] = {}
    cookies: dict[str, str] = {}
    url: Any = type("URL", (), {"path": "/api/v1/acp/sessions/replay-handoff/stream"})()
    state: Any = type("State", (), {})()

    def __init__(self, failure: str = "", pause_at: int = 1) -> None:
        self.failure = failure
        self.pause_at = pause_at
        self.sent: list[dict[str, Any]] = []
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.disconnect = asyncio.Event()
        self.received: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def accept(self, subprotocol: str | None = None) -> None:
        if self.failure == "accept":
            raise RuntimeError("handshake failed")

    async def send_json(self, message: dict[str, Any]) -> None:
        if message.get("sequence") == self.pause_at:
            self.started.set()
            await self.resume.wait()
            if self.failure == "replay":
                raise RuntimeError("replay failed")
        if message.get("type") == "connected" and self.failure == "connected":
            raise RuntimeError("delivery failed")
        self.sent.append(message)
        self.received.put_nowait(message)

    async def receive_json(self) -> None:
        await self.disconnect.wait()
        raise WebSocketDisconnect(code=1000)

    async def close(self, code: int) -> None:
        self.disconnect.set()

    async def wait_for(self, **expected: Any) -> None:
        """Wait for a matching frame without sleeping for a guessed interval."""
        while True:
            frame = await asyncio.wait_for(self.received.get(), 2)
            if expected.items() <= frame.items():
                return

    @property
    def sequences(self) -> list[int]:
        return [frame["sequence"] for frame in self.sent if "sequence" in frame]


@pytest.fixture
async def session(monkeypatch: pytest.MonkeyPatch):
    """Use the real endpoint, callback registry and sender with an authorized local runner."""
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as endpoint
    from tldw_Server_API.app.core.Agent_Client_Protocol import config as acp_config
    from tldw_Server_API.app.core.Agent_Client_Protocol import event_bus as event_bus_mod
    from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client as runner_mod
    from tldw_Server_API.app.core.AuthNZ import websocket_principal as ws_principal_mod

    bus = SessionEventBus(SESSION)
    await publish(bus, 2)
    runner = ACPRunnerClient(ACPRunnerConfig(command="controlled-peer", args=[]))
    runner._session_owners[SESSION] = 7
    monkeypatch.setattr(acp_config, "load_acp_sandbox_config", lambda: None)
    monkeypatch.setattr(runner_mod, "_runner_client", runner)
    monkeypatch.setattr(ACPRunnerClient, "is_running", property(lambda self: True))
    monkeypatch.setitem(event_bus_mod._SESSION_EVENT_BUSES, SESSION, bus)
    monkeypatch.setattr(
        ws_principal_mod,
        "resolve_ws_principal",
        AsyncMock(return_value=SimpleNamespace(user_id=7)),
    )
    try:
        yield endpoint.acp_session_stream, runner, bus
    finally:
        await runner.shutdown()


@pytest.mark.parametrize("first", [0, 1])
async def test_concurrent_reconnect_delivers_once_in_both_disconnect_orders(session, first: int) -> None:
    """The surviving authorized observer keeps its subscription and its ordered channel."""
    stream, runner, bus = session
    observers = [Observer(), Observer()]
    tasks = [asyncio.create_task(stream(ws, SESSION, last_sequence=1)) for ws in observers]
    try:
        for ws in observers:
            await asyncio.wait_for(ws.started.wait(), 2)
        await publish(bus)
        for ws in observers:
            ws.resume.set()
            await ws.wait_for(type="connected")
            await ws.wait_for(sequence=3)
        update = {"type": "update", "session_id": SESSION, "data": {}}
        await bus.publish(AgentEvent(SESSION, AgentEventKind.LIFECYCLE, update.copy()))
        await runner._broadcast_to_session(SESSION, {**update, "sequence": 4})
        await publish(bus)
        for ws in observers:
            await ws.wait_for(sequence=5)
            assert ws.sequences == [1, 2, 3, 4, 5]
            assert any(frame.get("type") == "update" for frame in ws.sent)
        observers[first].disconnect.set()
        await asyncio.wait_for(tasks[first], 2)
        assert len(bus._subscribers) == 1
        await publish(bus)
        await observers[1 - first].wait_for(sequence=6)
        assert observers[first].sequences == [1, 2, 3, 4, 5]
        assert observers[1 - first].sequences == [1, 2, 3, 4, 5, 6]
    finally:
        for ws in observers:
            ws.disconnect.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 2)
    assert not runner.has_websocket_connections(SESSION)
    assert not bus._subscribers


async def test_reconnect_owns_all_tasks_across_disconnects_and_setup_failures(session) -> None:
    """A real send worker and queue reader must both retire on each of 100 cycles."""
    stream, runner, bus = session
    baseline = asyncio.all_tasks()
    for failure in [""] * 100 + ["accept", "replay", "connected"]:
        ws = Observer(failure)
        ws.resume.set()
        task = asyncio.create_task(stream(ws, SESSION, last_sequence=1))
        if not failure:
            await ws.wait_for(type="connected")
            ws.disconnect.set()
        await asyncio.wait_for(task, 2)
        assert not runner.has_websocket_connections(SESSION)
        assert not bus._subscribers
        assert not asyncio.all_tasks().difference(baseline)


async def test_cancelling_during_replay_detaches_the_observer(session) -> None:
    """Cancellation before the route receives a broadcaster handle still releases it."""
    stream, runner, bus = session
    ws = Observer()
    task = asyncio.create_task(stream(ws, SESSION, last_sequence=1))
    await asyncio.wait_for(ws.started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not runner.has_websocket_connections(SESSION)
    assert not bus._subscribers


@pytest.mark.parametrize("cursor", [0, 1])
async def test_permission_and_connected_frames_keep_the_runner_wire_format(session, cursor: int) -> None:
    """Both new and returning observers must receive the actionable permission frame once."""
    stream, runner, bus = session
    ws = Observer()
    ws.resume.set()
    task = asyncio.create_task(stream(ws, SESSION, last_sequence=cursor))
    try:
        await ws.wait_for(type="connected", session_id=SESSION, last_sequence=2)
        card = {"type": "permission_request", "request_id": "approval", "session_id": SESSION}
        await bus.publish(AgentEvent(SESSION, AgentEventKind.PERMISSION_REQUEST, card.copy()))
        await runner._broadcast_to_session(SESSION, {**card, "sequence": 3})
        await ws.wait_for(type="permission_request", request_id="approval", sequence=3)
        if cursor:
            await publish(bus)
            await ws.wait_for(sequence=4)
            assert ws.sequences == [1, 2, 3, 4]
        else:
            assert ws.sequences == [3]
    finally:
        ws.disconnect.set()
        await asyncio.wait_for(task, 2)


async def test_slow_reconnect_catches_up_more_than_one_live_queue(session) -> None:
    """Even a single retained event may block while more than a page arrives."""
    stream, runner, bus = session
    ws = Observer(pause_at=2)
    task = asyncio.create_task(stream(ws, SESSION, last_sequence=2))
    try:
        await asyncio.wait_for(ws.started.wait(), 2)
        await publish(bus, 1500)
        ws.resume.set()
        await ws.wait_for(type="connected")
        await ws.wait_for(sequence=1502)
        await publish(bus)
        await ws.wait_for(sequence=1503)
        assert ws.sequences == list(range(2, 1504))
    finally:
        ws.disconnect.set()
        await asyncio.wait_for(task, 2)
    assert not runner.has_websocket_connections(SESSION)
    assert not bus._subscribers


async def test_shared_broadcaster_waits_for_filtered_replay_before_live_delivery() -> None:
    """A second observer can join while the first is receiving the live event."""
    bus = SessionEventBus(SESSION)
    broadcaster = WSBroadcaster()
    reached_live = asyncio.Event()
    joined = Observer(pause_at=2)

    async def existing(raw: str) -> None:
        if json.loads(raw)["sequence"] == 3:
            reached_live.set()

    async def send(raw: str) -> None:
        await joined.send_json(json.loads(raw))

    await broadcaster.start(bus)
    await broadcaster.add_connection("existing", existing)
    await publish(bus)
    await bus.publish(AgentEvent(SESSION, AgentEventKind.COMPLETION, {}))
    joining = asyncio.create_task(broadcaster.add_connection("joining", send, "summary", from_sequence=1))
    try:
        await asyncio.wait_for(joined.started.wait(), 2)
        await bus.publish(AgentEvent(SESSION, AgentEventKind.COMPLETION, {}))
        await asyncio.wait_for(reached_live.wait(), 2)
        joined.resume.set()
        await asyncio.wait_for(joining, 2)
        await joined.wait_for(sequence=3)
        assert joined.sequences == [2, 3]
    finally:
        joining.cancel()
        await asyncio.gather(joining, return_exceptions=True)
        await broadcaster.stop()


async def test_async_catchup_over_delivery_limit_applies_backpressure_without_1013(session) -> None:
    """Real async yields during >64-event post-replay catch-up must not trip delivery_limit=64."""
    stream, runner, bus = session
    closed_codes: list[int] = []

    class SlowAsyncObserver(Observer):
        async def send_json(self, message: dict[str, Any]) -> None:
            await asyncio.sleep(0)
            await super().send_json(message)

        async def close(self, code: int) -> None:
            closed_codes.append(code)
            await super().close(code)

    ws = SlowAsyncObserver(pause_at=2)
    task = asyncio.create_task(stream(ws, SESSION, last_sequence=2))
    try:
        await asyncio.wait_for(ws.started.wait(), 2)
        await publish(bus, 180)
        ws.resume.set()
        await ws.wait_for(type="connected")
        await ws.wait_for(sequence=182)
        assert not closed_codes
        assert ws.sequences == list(range(2, 183))
    finally:
        ws.disconnect.set()
        await asyncio.wait_for(task, 5)
    assert not runner.has_websocket_connections(SESSION)
    assert not bus._subscribers


async def test_initial_replay_unwraps_mirrored_update_permission_and_ask_user_frames(session) -> None:
    """Retained mirrored events replayed during initial_replay() must use typed wire format."""
    stream, runner, bus = session
    await bus.publish(AgentEvent(SESSION, AgentEventKind.LIFECYCLE, {"type": "update", "session_id": SESSION, "data": {"n": 1}}))
    await bus.publish(
        AgentEvent(SESSION, AgentEventKind.PERMISSION_REQUEST, {"type": "permission_request", "request_id": "p1", "session_id": SESSION})
    )
    await bus.publish(
        AgentEvent(SESSION, AgentEventKind.LIFECYCLE, {"type": "ask_user_request", "request_id": "q1", "session_id": SESSION})
    )
    ws = Observer()
    ws.resume.set()
    task = asyncio.create_task(stream(ws, SESSION, last_sequence=1))
    try:
        await ws.wait_for(type="connected")
        by_seq = {frame["sequence"]: frame for frame in ws.sent if "sequence" in frame}
        assert by_seq[3]["type"] == "update" and "payload" not in by_seq[3]
        assert by_seq[4]["type"] == "permission_request" and by_seq[4]["request_id"] == "p1"
        assert by_seq[5]["type"] == "ask_user_request" and by_seq[5]["request_id"] == "q1"
    finally:
        ws.disconnect.set()
        await asyncio.wait_for(task, 2)


async def test_reconnect_unwraps_plan_update_prompt_settled_and_replay_gap_frames(session) -> None:
    """Dedicated WS reconnect delivers typed plan_update, prompt_settled, and replay_gap without duplicates."""
    stream, runner, bus = session
    plan = {"type": "plan_update", "session_id": SESSION, "tasks": [{"id": "t1", "status": "done"}]}
    settled = {"type": "prompt_settled", "session_id": SESSION}
    await bus.publish(AgentEvent(SESSION, AgentEventKind.LIFECYCLE, plan.copy()))
    await bus.publish(AgentEvent(SESSION, AgentEventKind.LIFECYCLE, settled.copy()))

    ws = Observer()
    ws.resume.set()
    task = asyncio.create_task(stream(ws, SESSION, last_sequence=1))
    try:
        await ws.wait_for(type="connected")
        # Live mirrored plan_update + prompt_settled delivered via both bus and runner broadcast.
        live_plan = {"type": "plan_update", "session_id": SESSION, "tasks": [{"id": "t2", "status": "running"}]}
        await bus.publish(AgentEvent(SESSION, AgentEventKind.LIFECYCLE, live_plan.copy()))
        seq_plan = bus.current_sequence
        await runner._broadcast_to_session(SESSION, {**live_plan, "sequence": seq_plan})
        await bus.publish(AgentEvent(SESSION, AgentEventKind.LIFECYCLE, settled.copy()))
        seq_settled = bus.current_sequence
        await runner._broadcast_to_session(SESSION, settled.copy())
        await ws.wait_for(sequence=seq_settled)

        plan_frames = [f for f in ws.sent if f.get("type") == "plan_update"]
        settled_frames = [f for f in ws.sent if f.get("type") == "prompt_settled"]
        assert [f["sequence"] for f in plan_frames] == [3, seq_plan]
        assert [f["sequence"] for f in settled_frames] == [4, seq_settled]
        assert all("payload" not in f for f in plan_frames + settled_frames)
    finally:
        ws.disconnect.set()
        await asyncio.wait_for(task, 2)

    # Also verify replay_gap emits a typed top-level error frame on /stream.
    small_bus = SessionEventBus(SESSION, max_buffer=3)
    await publish(small_bus, 6)
    from tldw_Server_API.app.core.Agent_Client_Protocol import event_bus as event_bus_mod

    event_bus_mod._SESSION_EVENT_BUSES[SESSION] = small_bus
    ws_gap = Observer()
    ws_gap.resume.set()
    gap_task = asyncio.create_task(stream(ws_gap, SESSION, last_sequence=1))
    try:
        await ws_gap.wait_for(type="connected")
        gap_frames = [f for f in ws_gap.sent if f.get("type") == "error" and f.get("code") == "replay_gap"]
        assert len(gap_frames) == 1
        assert gap_frames[0]["payload"]["requested_sequence"] == 1
        assert gap_frames[0]["payload"]["available_sequence"] == 4
    finally:
        ws_gap.disconnect.set()
        await asyncio.wait_for(gap_task, 2)
