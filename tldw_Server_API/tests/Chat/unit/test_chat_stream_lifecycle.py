"""Idle deadlines and worker release for the Chat SSE transport."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock

import pytest

from tldw_Server_API.app.core.Chat import streaming_utils as streams
from tldw_Server_API.app.core.LLM_Calls import bounded_daemon

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class _BlockingProvider:
    """A synchronous read that returns only when the transport closes."""

    def __init__(self):
        self.started = threading.Event()
        self.closed = threading.Event()
        self.close_calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.started.set()
        self.closed.wait(timeout=3)
        raise StopIteration

    def close(self):
        self.close_calls += 1
        self.closed.set()


async def _collect(stream):
    return [frame async for frame in stream]


def _assert_timeout(frames, finalize, save):
    errors = [
        json.loads(frame.removeprefix("data: "))["error"] for frame in frames if frame.startswith('data: {"error"')
    ]
    assert [error["code"] for error in errors] == ["provider_unavailable"]
    assert not any("finish_reason" in frame for frame in frames)
    assert sum("event: stream_end" in frame and '"success": false' in frame for frame in frames) == 1
    assert frames.count("data: [DONE]\n\n") == 1
    save.assert_not_awaited()
    finalize.assert_awaited_once_with(success=False, cancelled=False, error=True, stream_usage=ANY)


@pytest.mark.parametrize(
    "source,heartbeat", [("async", 0), ("sync", 0), ("async", 0.01), ("async", 5), ("cancel_as_eof", 0)]
)
async def test_silent_provider_expires_independently_of_heartbeats(source, heartbeat):
    provider = _BlockingProvider()

    async def silent():
        try:
            await asyncio.Future()
            yield "unreachable"
        except asyncio.CancelledError:
            if source == "cancel_as_eof":
                return
            raise
        finally:
            provider.close()

    save, finalize = AsyncMock(), AsyncMock()
    stream = streams.create_streaming_response_with_timeout(
        provider if source == "sync" else silent(),
        "idle",
        "model",
        save_callback=save,
        finalize_callback=finalize,
        idle_timeout=0.08,
        heartbeat_interval=heartbeat,
    )
    start = time.monotonic()
    try:
        frames = await asyncio.wait_for(_collect(stream), timeout=1)
        assert 0.065 <= time.monotonic() - start < 1
        assert provider.close_calls == 1
        _assert_timeout(frames, finalize, save)
    finally:
        provider.closed.set()


@pytest.mark.parametrize("late_chunk", [False, True])
async def test_idle_timeout_keeps_only_interrupted_output(monkeypatch, late_chunk):
    offset = 0.0
    monkeypatch.setattr(streams, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + offset))

    async def provider():
        nonlocal offset
        yield "first"
        if late_chunk:
            # Make a late result and the watchdog runnable in the same loop turn.
            offset = 0.08
            yield "late"
        else:
            await asyncio.Future()

    partial, save, finalize = AsyncMock(return_value="partial-id"), AsyncMock(), AsyncMock()
    stream = streams.create_streaming_response_with_timeout(
        provider(),
        "partial",
        "model",
        save_callback=save,
        partial_save_callback=partial,
        finalize_callback=finalize,
        idle_timeout=0.05,
        heartbeat_interval=0,
        history_persistence_ack=True,
    )
    frames = await asyncio.wait_for(_collect(stream), timeout=1)
    _assert_timeout(frames, finalize, save)
    partial.assert_awaited_once()
    assert partial.await_args.args == ("first",)
    assert partial.await_args.kwargs["generation"]["generation_status"] == "interrupted"
    assert not any("late" in frame for frame in frames)
    assert any("partial-id" in frame for frame in frames)


async def test_full_queue_close_releases_worker_and_keeps_loop_responsive(monkeypatch):
    pool = bounded_daemon.BoundedDaemonPool(1)
    monkeypatch.setattr(bounded_daemon, "STREAM_DAEMON_POOL", pool)
    full = asyncio.Event()
    original_put = asyncio.Queue.put

    async def observe_put(queue, item):
        if queue.full():
            full.set()
        return await original_put(queue, item)

    monkeypatch.setattr(asyncio.Queue, "put", observe_put)

    class Provider(_BlockingProvider):
        def __next__(self):
            return "chunk"

    provider = Provider()
    bridge = streams._async_iter_sync_stream(provider, queue_maxsize=1)
    assert await bridge.__anext__() == "chunk"
    await asyncio.wait_for(full.wait(), timeout=1)
    start = time.monotonic()
    close = asyncio.create_task(bridge.aclose())
    await asyncio.sleep(0)
    assert time.monotonic() - start < 0.25
    await asyncio.wait_for(close, timeout=1)
    assert provider.close_calls == 1
    assert pool.active_count == 0


async def test_repeated_disconnects_release_cooperative_readers(monkeypatch):
    pool = bounded_daemon.BoundedDaemonPool(1)
    monkeypatch.setattr(bounded_daemon, "STREAM_DAEMON_POOL", pool)
    baseline = asyncio.all_tasks()
    for _ in range(3):
        provider = _BlockingProvider()
        bridge = streams._async_iter_sync_stream(provider, queue_maxsize=1)
        reader = asyncio.create_task(bridge.__anext__())
        try:
            assert await asyncio.to_thread(provider.started.wait, 1)
            reader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reader
            assert provider.close_calls == 1
            assert pool.active_count == 0
        finally:
            provider.closed.set()
    assert not asyncio.all_tasks() - baseline


async def test_resistant_reader_does_not_delay_timeout_or_finalize_twice():
    release = asyncio.Event()
    closed = asyncio.Event()

    async def provider():
        try:
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            yield "too late"
        finally:
            closed.set()

    save, finalize = AsyncMock(), AsyncMock()
    stream = streams.create_streaming_response_with_timeout(
        provider(),
        "resistant",
        "model",
        save_callback=save,
        finalize_callback=finalize,
        idle_timeout=0.05,
        heartbeat_interval=0,
    )
    try:
        frames = await asyncio.wait_for(_collect(stream), timeout=1)
        _assert_timeout(frames, finalize, save)
    finally:
        release.set()
    await asyncio.wait_for(closed.wait(), timeout=1)
    await asyncio.sleep(0)
    _assert_timeout(frames, finalize, save)


async def test_closing_response_releases_bridge_before_return(monkeypatch):
    pool = bounded_daemon.BoundedDaemonPool(1)
    monkeypatch.setattr(bounded_daemon, "STREAM_DAEMON_POOL", pool)

    class StartedProvider(_BlockingProvider):
        sent = False

        def __next__(self):
            if not self.sent:
                self.sent = True
                return "output"
            return super().__next__()

    provider = StartedProvider()
    response = streams.create_streaming_response_with_timeout(provider, "closed", "model", heartbeat_interval=0)
    try:
        assert "stream_start" in await response.__anext__()
        assert "output" in await response.__anext__()
        assert await asyncio.to_thread(provider.started.wait, 1)
        await response.aclose()
        assert provider.close_calls == 1
        assert pool.active_count == 0
    finally:
        provider.closed.set()
