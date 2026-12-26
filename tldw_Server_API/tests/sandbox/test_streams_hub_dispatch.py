"""Sandbox stream replay, scheduling and expiry under controlled interleavings."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Sandbox import streams

pytestmark = [pytest.mark.unit, pytest.mark.timeout(10)]


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> list[threading.Timer]:
    """Capture delayed work without starting polling threads or waiting for expiry."""
    started: list[threading.Timer] = []

    class CapturedTimer(threading.Timer):
        def start(self) -> None:
            started.append(self)

    module = SimpleNamespace(**vars(threading))
    module.Timer = CapturedTimer
    monkeypatch.setattr(streams, "threading", module)
    return started


def _sequences(queue: asyncio.Queue) -> list[int]:
    """Drain an already populated queue."""
    return [queue.get_nowait()["seq"] for _ in range(queue.qsize())]


def _assert_retired(hub: streams.RunStreamHub, run: str) -> None:
    """Cover all per-run maps including stdin, dispatch and expiry bookkeeping."""
    for name, state in vars(hub).items():
        if isinstance(state, (dict, set)):
            assert run not in state, name


def test_unattended_burst_retains_only_numbered_history(timers: list[threading.Timer]) -> None:
    hub = streams.RunStreamHub()
    for index in range(12):
        run = str(index)
        for _ in range(500):
            hub.publish_event(run, "progress")
        hub.publish_heartbeat(run)
        hub.publish_event(run, "last")
        frames = hub.get_buffer_snapshot(run)
        assert [f.get("seq") for f in frames] == [*range(402, 501), 502]
    assert not timers


@pytest.mark.asyncio
async def test_live_cannot_overtake_replay_on_a_different_thread() -> None:
    hub = streams.RunStreamHub()
    hub.set_loop(asyncio.get_running_loop())
    copying = threading.Event()
    release = threading.Event()

    class ReplayGate:
        def __deepcopy__(self, memo: dict) -> ReplayGate:
            copying.set()
            assert release.wait(3)
            return self

    hub.publish_event("r", "start", {"payload": ReplayGate()})
    attaching = asyncio.create_task(asyncio.to_thread(hub.subscribe_with_buffer, "r"))
    try:
        assert await asyncio.to_thread(copying.wait, 2)
        hub.publish_heartbeat("r")
        # Allow both the dispatcher and any enqueued delivery callbacks to run.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    finally:
        release.set()
    queue = await attaching
    hub.publish_event("r", "after")
    got = [await asyncio.wait_for(queue.get(), 1) for _ in range(3)]
    assert [frame["seq"] for frame in got] == [1, 2, 3]
    assert queue.empty()


@pytest.mark.asyncio
async def test_reconnect_boundaries_and_drop_oldest() -> None:
    hub = streams.RunStreamHub()
    hub._max_queue = 5
    for _ in range(105):
        hub.publish_event("r", "progress")
    full = hub.subscribe_with_buffer("r")
    resumed = hub.subscribe_with_buffer_from_seq("r", 104)
    live = hub.subscribe("r")
    hub.publish_heartbeat("r")
    hub.publish_event("r", "next")
    await asyncio.sleep(0)
    assert _sequences(full) == [103, 104, 105, 106, 107]
    assert _sequences(resumed) == [104, 105, 106, 107]
    assert _sequences(live) == [106, 107]


@pytest.mark.asyncio
async def test_busy_subscriber_yields_to_ping_and_other_run() -> None:
    hub = streams.RunStreamHub()
    busy = hub.subscribe("busy")
    quiet = hub.subscribe("quiet")
    for _ in range(1500):
        hub.publish_event("busy", "progress")
    hub.publish_heartbeat("quiet")
    ping: list[int] = []
    asyncio.get_running_loop().call_soon(lambda: ping.append(busy.qsize()))
    await asyncio.sleep(0)
    assert _sequences(quiet) == [1]
    assert 0 < ping[0] <= 64

    while not busy.full():
        await asyncio.sleep(0)
    assert _sequences(busy) == list(range(501, 1501))


@pytest.mark.asyncio
async def test_expiry_retires_local_and_relayed_runs_while_preserving_final_delivery(
    timers: list[threading.Timer], monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0.0
    monkeypatch.setattr(streams, "time", SimpleNamespace(monotonic=lambda: now))
    hub = streams.RunStreamHub()
    queue = hub.subscribe("local")
    hub.configure_stdin("local", interactive=True)
    hub.push_stdin("local", b"input")
    for _ in range(110):
        hub.publish_event("local", "progress")
    hub.publish_stdout("local", b"tail", max_log_bytes=2)
    hub.publish_event("local", "end")
    hub._publish_local("remote", {"type": "event", "event": "end"})
    assert len(timers) == 1
    assert timers[0].interval > 0
    assert hub.has_ended("remote")
    assert _sequences(hub.subscribe_with_buffer("local")) == list(range(14, 114))
    final = hub.subscribe_with_buffer_from_seq("local", 113).get_nowait()
    assert final["event"] == "end"

    now += timers[0].interval
    timers[0].function(*timers[0].args, **timers[0].kwargs)
    _assert_retired(hub, "local")
    _assert_retired(hub, "remote")
    # Expire before the loop has a chance to drain. Old callbacks may finish
    # their own delivery but cannot consume a reused run ID's frames.
    new_queue = hub.subscribe("local")
    hub.publish_event("local", "start")
    got = [await asyncio.wait_for(queue.get(), 1) for _ in range(113)]
    assert got[-1] == final
    assert _sequences(new_queue) == [1]
    hub.cleanup_run("local")
    await asyncio.sleep(0)
    _assert_retired(hub, "local")
    _assert_retired(hub, "remote")


@pytest.mark.asyncio
async def test_close_releases_every_map_and_delivers_end(timers: list[threading.Timer]) -> None:
    hub = streams.RunStreamHub()
    queue = hub.subscribe("r")
    hub.configure_stdin("r", interactive=True)
    hub.push_stdin("r", b"input")
    hub.publish_event("r", "start")
    hub.close("r")
    _assert_retired(hub, "r")
    frames = [await asyncio.wait_for(queue.get(), 1) for _ in range(2)]
    assert [frame["event"] for frame in frames] == ["start", "end"]
    _assert_retired(hub, "r")


@pytest.mark.asyncio
async def test_end_still_allows_late_output_during_reconnect_window(
    timers: list[threading.Timer],
) -> None:
    """Open sockets may continue receiving stdout after the end event."""
    hub = streams.RunStreamHub()
    hub.publish_event("r", "end")
    queue = hub.subscribe_with_buffer("r")
    hub.publish_stdout("r", b"last line")
    assert not hub.publish_heartbeat("r")
    await asyncio.sleep(0)
    assert _sequences(queue) == [1, 2]
    assert len(timers) == 1


@pytest.mark.asyncio
async def test_unsubscribed_or_discarded_run_stops_pending_delivery() -> None:
    hub = streams.RunStreamHub()
    removed = hub.subscribe("r")
    discarded = hub.subscribe("r")
    hub.publish_event("r", "progress")
    hub.unsubscribe("r", removed)
    hub.cleanup_run("r")
    await asyncio.sleep(0)
    assert removed.empty()
    assert discarded.empty()
    _assert_retired(hub, "r")


def test_cancelled_expiry_cannot_remove_reused_run(
    timers: list[threading.Timer], monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0.0
    monkeypatch.setattr(streams, "time", SimpleNamespace(monotonic=lambda: now))
    hub = streams.RunStreamHub()
    hub.publish_event("r", "end")
    first = timers[0]
    hub.cleanup_run("r")
    assert first.finished.is_set()
    now += 1
    hub.publish_event("r", "end")
    now = first.interval
    first.function(*first.args, **first.kwargs)
    assert hub.has_ended("r")
    assert len(timers) == 2
    now += 1
    timers[1].function(*timers[1].args, **timers[1].kwargs)
    _assert_retired(hub, "r")


@pytest.mark.asyncio
async def test_late_loop_attachment_drains_bounded_live_backlog(
    timers: list[threading.Timer],
) -> None:
    hub = streams.RunStreamHub()
    hub._max_queue = 3
    queue = await asyncio.to_thread(hub.subscribe, "r")
    for _ in range(10):
        hub.publish_event("r", "progress")
    assert not timers
    assert queue.empty()

    loop = asyncio.get_running_loop()
    hub.set_loop(loop)
    hub.set_loop(loop)
    await asyncio.sleep(0)
    assert _sequences(queue) == [8, 9, 10]
    hub.publish_heartbeat("r")
    await asyncio.sleep(0)
    assert _sequences(queue) == [11]


def test_subscription_before_loop_start_keeps_its_own_loop() -> None:
    hub = streams.RunStreamHub()
    loop = asyncio.new_event_loop()
    other = asyncio.new_event_loop()

    async def publish_while_running() -> None:
        hub.set_loop(other)
        hub.publish_event("r", "after")
        await asyncio.sleep(0)

    try:
        hub.set_loop(loop)
        queue = hub.subscribe("r")
        hub.publish_event("r", "before")
        loop.run_until_complete(publish_while_running())
        assert _sequences(queue) == [1, 2]
    finally:
        loop.close()
        other.close()


@pytest.mark.asyncio
async def test_single_slot_backlog_schedules_only_one_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = streams.RunStreamHub()
    hub._max_queue = 1
    queue = hub.subscribe("r")
    loop = asyncio.get_running_loop()
    schedule = loop.call_soon_threadsafe
    calls = 0

    def record_schedule(*args, **kwargs) -> asyncio.Handle:
        nonlocal calls
        calls += 1
        return schedule(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(loop, "call_soon_threadsafe", record_schedule)
        for _ in range(200):
            hub.publish_event("r", "progress")
    assert calls == 1
    await asyncio.sleep(0)
    assert _sequences(queue) == [200]
