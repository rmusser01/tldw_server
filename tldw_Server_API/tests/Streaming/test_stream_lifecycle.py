"""Shared streaming transport regressions for SSE and audio-compatible WebSockets."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from tldw_Server_API.app.core.Streaming import streams
from tldw_Server_API.app.core.Streaming.streams import SSEStream, WebSocketStream

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("component", ["chat", "research"])
async def test_stream_debug_records_contain_only_metadata(component):
    """Inspect formatted messages and structured extras from both SSE helpers."""
    marker = "unpublished-42-stream-content"
    labels = {"component": component, "endpoint": "private_events"}
    stream = SSEStream(heartbeat_interval_s=0.01, heartbeat_mode="comment", labels=labels)
    registry = streams.get_metrics_registry()

    def samples():
        return registry.get_metric_stats("sse_enqueue_to_yield_ms", labels={**labels, "transport": "sse"}).get(
            "count", 0
        )

    before = samples()
    records = []
    sink = logger.add(
        lambda message: records.append(message.record),
        level="DEBUG",
        filter=lambda record: record["name"].endswith((".Streaming.streams", ".LLM_Calls.sse")),
    )
    lines = stream.iter_sse()
    try:
        async with asyncio.timeout(2):
            assert await lines.__anext__() == ":\n\n"
            if component == "chat":
                raw = f'data: {{"choices":[{{"delta":{{"content":"{marker}"}}}}]}}'
                await stream.send_raw_sse_line(f": {marker}\nid: {marker}\n{raw}")
                assert await lines.__anext__() == raw + "\n\n"
            else:
                await stream.send_event("progress", {"text": marker}, event_id=marker)
                assert await lines.__anext__() == f"id: {marker}\n"
                assert await lines.__anext__() == "event: progress\n"
                assert await lines.__anext__() == f'data: {{"text": "{marker}"}}\n\n'
            await stream.send_json({"summary": marker})
            assert await lines.__anext__() == f'data: {{"summary": "{marker}"}}\n\n'
            await stream.done()
            assert [line async for line in lines] == ["data: [DONE]\n\n"]
    finally:
        logger.remove(sink)
        await lines.aclose()
    assert any("heartbeat" in entry["message"] for entry in records)
    assert marker not in repr(records)
    assert samples() >= before + 3


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("reason", ["idle_timeout", "max_duration_exceeded", "provider_error"])
async def test_one_terminal_reason_before_done(monkeypatch, capacity, full, reason):
    """A producer can fill the last slots just as a deadline fires."""
    stream = SSEStream(
        heartbeat_interval_s=0,
        queue_maxsize=capacity,
        idle_timeout_s=0.01 if reason == "idle_timeout" else 0,
        max_duration_s=0.01 if reason == "max_duration_exceeded" else 0,
    )

    async def fill():
        if full:
            for index in range(capacity):
                await stream.send_json({"index": index})

    real_get = stream._queue.get

    async def racing_get():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            # A coarse clock can end this wait early; the next one must see the queue.
            monkeypatch.setattr(stream._queue, "get", real_get)
            await fill()
            raise

    async with asyncio.timeout(2):
        if reason == "provider_error":
            await fill()
            await stream.error(reason, "stopped", data={"count": 42}, force=True)
            await stream.done(force=True)
        elif full:
            monkeypatch.setattr(stream._queue, "get", racing_get)
        lines = [line async for line in stream.iter_sse()]
    assert lines.count("data: [DONE]\n\n") == 1
    assert lines[-1] == "data: [DONE]\n\n"
    payloads = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert payloads[:-1] == [{"index": i} for i in range(capacity if full else 0)]
    assert [item["error"]["code"] for item in payloads if "error" in item] == [reason]
    assert payloads[-1]["error"]["code"] == reason
    if reason == "provider_error":
        assert payloads[-1]["error"]["data"] == {"count": 42}


async def test_disconnect_unblocks_ordinary_and_terminal_writers():
    """Subscriber cleanup must wake writers even if no further slot will drain."""
    stream = SSEStream(heartbeat_interval_s=0, queue_maxsize=1)
    lines = stream.iter_sse()
    await stream.send_text("first")
    assert await lines.__anext__() == "data: first\n\n"
    await stream.send_text("queued")
    blocked = asyncio.create_task(stream.send_text("blocked"))
    finishing = asyncio.create_task(stream.done())
    await asyncio.sleep(0)
    assert not blocked.done() and not finishing.done()
    await lines.aclose()
    await asyncio.wait_for(asyncio.gather(blocked, finishing), timeout=1)
    await asyncio.wait_for(stream.error("late", "ignored", force=True), timeout=1)


async def test_cancelled_done_does_not_prevent_later_termination():
    stream = SSEStream(heartbeat_interval_s=0, queue_maxsize=1)
    await stream.send_text("first")
    finishing = asyncio.create_task(stream.done())
    await asyncio.sleep(0)
    finishing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await finishing
    await stream.error("provider_error", "stopped", force=True)
    async with asyncio.timeout(2):
        lines = [line async for line in stream.iter_sse()]
    assert lines[-1] == "data: [DONE]\n\n"
    assert '"provider_error"' in lines[-2]


@pytest.mark.parametrize("activity", ["none", "pong", "application"])
async def test_only_meaningful_websocket_activity_extends_idle_deadline(monkeypatch, activity):
    """Advance only the stream's clock while the real background tasks run."""
    clock = SimpleNamespace(now=10.0)
    monkeypatch.setattr(streams, "time", SimpleNamespace(monotonic=lambda: clock.now))
    ping = asyncio.Event()
    closed = asyncio.Event()
    sent = []

    async def send(payload):
        sent.append(payload)
        if payload.get("type") == "ping":
            ping.set()

    ws = SimpleNamespace(
        send_json=send,
        close=AsyncMock(side_effect=lambda code: closed.set()),
        receive_json=AsyncMock(return_value={"type": "pong"}),
    )
    labels = {"component": "audio", "endpoint": "audio_unified_ws"}
    stream = WebSocketStream(ws, heartbeat_interval_s=0.005, idle_timeout_s=0.06, compat_error_type=True, labels=labels)
    registry = streams.get_metrics_registry()

    def count(metric):
        return registry.get_metric_stats(metric, labels={**labels, "transport": "ws"}).get("count", 0)

    before = count("ws_pings_total")
    idle_before = count("ws_idle_timeouts_total")
    await stream.start()
    try:
        async with asyncio.timeout(2):
            clock.now += 0.05
            await ping.wait()
            if activity == "pong":
                assert await stream.receive_json() == {"type": "pong"}
            elif activity == "application":
                await stream.send_json({"text": "data"})
            clock.now += 0.02
            if activity != "none":
                await asyncio.sleep(0.14)
                ws.close.assert_not_awaited()
                clock.now += 0.05
            await asyncio.wait_for(closed.wait(), timeout=0.5)
    finally:
        await stream.stop()
    ws.close.assert_awaited_once_with(code=1001)
    assert count("ws_idle_timeouts_total") == idle_before + 1
    assert count("ws_pings_total") == before + sent.count({"type": "ping"})


async def test_forced_error_does_not_borrow_a_pending_event_name():
    """A complete queued payload must still dispatch under its own event name."""
    stream = SSEStream(queue_maxsize=1, heartbeat_interval_s=0)
    lines = stream.iter_sse()
    async with asyncio.timeout(2):
        producer = asyncio.create_task(stream.send_event("progress", {"done": False}))
        assert await lines.__anext__() == "event: progress\n"
        await producer
        await stream.error("provider_error", "stopped", force=True)
        assert [line async for line in lines] == [
            'data: {"done": false}\n\n',
            'data: {"error": {"code": "provider_error", "message": "stopped"}}\n\n',
            "data: [DONE]\n\n",
        ]


async def test_transient_error_policy_still_terminates_at_hard_deadline():
    stream = SSEStream(queue_maxsize=1, heartbeat_interval_s=0, idle_timeout_s=0.01, close_on_error=False)
    await stream.error("retry", "provider unavailable", force=True)
    async with asyncio.timeout(2):
        lines = [line async for line in stream.iter_sse()]
    assert '"retry"' in lines[0]
    assert '"idle_timeout"' in lines[1]
    assert lines[2:] == ["data: [DONE]\n\n"]


async def test_force_wakes_waiting_consumer_once():
    """One forced reason wins over duplicate termination attempts."""
    stream = SSEStream(queue_maxsize=1, heartbeat_interval_s=0)
    lines = stream.iter_sse()
    async with asyncio.timeout(2):
        waiting = asyncio.create_task(lines.__anext__())
        await asyncio.sleep(0)
        assert not waiting.done()
        await stream.error("first", "stopped", force=True)
        await stream.error("second", "late", force=True)
        assert '"first"' in await waiting
        assert [line async for line in lines] == ["data: [DONE]\n\n"]
        assert [line async for line in stream.iter_sse()] == []


@pytest.mark.parametrize("producer", ["named", "provider"])
async def test_control_only_event_is_ended_before_forced_reason(producer):
    """An incomplete event must not turn an idle or producer error into progress."""
    stream = SSEStream(
        queue_maxsize=1,
        heartbeat_interval_s=0,
        idle_timeout_s=0.01,
        provider_control_passthru=True,
    )
    async with asyncio.timeout(2):
        if producer == "named":
            pending = asyncio.create_task(stream.send_event("progress", {"value": 1}))
            await asyncio.sleep(0)
            assert not pending.done()
            await stream.error("provider_error", "stopped", force=True)
            await pending
            reason = "provider_error"
        else:
            await stream.send_raw_sse_line("event: progress")
            reason = "idle_timeout"
        lines = [line async for line in stream.iter_sse()]
    assert lines[:2] == ["event: progress\n", "\n"]
    assert json.loads(lines[2].removeprefix("data: "))["error"]["code"] == reason
    assert lines[3:] == ["data: [DONE]\n\n"]
    assert stream._done_enqueued is True


async def test_forced_terminal_error_marks_done_enqueued_and_preserves_on_cancelled_done():
    stream = SSEStream(queue_maxsize=1, heartbeat_interval_s=0)
    await stream.send_json({"ok": True})
    pending_done = asyncio.create_task(stream.done())
    await asyncio.sleep(0)
    assert not pending_done.done()
    await stream.error("idle_timeout", "timed out", close=True, force=True)
    assert stream._done_enqueued is True
    pending_done.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending_done
    assert stream._done_enqueued is True
    lines = [line async for line in stream.iter_sse()]
    assert lines.count("data: [DONE]\n\n") == 1
