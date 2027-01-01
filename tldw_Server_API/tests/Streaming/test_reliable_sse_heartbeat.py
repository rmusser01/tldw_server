"""Heartbeat races preserve explicitly queued data and complete SSE frames."""

import asyncio

import pytest

from tldw_Server_API.app.core.Streaming.streams import SSEStream


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["comment", "data"])
async def test_heartbeat_deadline_cannot_evict_reliable_payload_from_full_queue(monkeypatch, mode):
    stream = SSEStream(heartbeat_interval_s=0.01, heartbeat_mode=mode, queue_maxsize=1)
    queue_get = stream._queue.get

    async def receive_racing_with_deadline():
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            # The producer commits its last free slot as the heartbeat timer fires.
            monkeypatch.setattr(stream._queue, "get", queue_get)
            await stream.send_json({"sequence": 42})
            raise

    monkeypatch.setattr(stream._queue, "get", receive_racing_with_deadline)
    lines = stream.iter_sse()
    try:
        first = await asyncio.wait_for(lines.__anext__(), 0.5)
        assert '"sequence":42' in first.replace(" ", "")  # nosec B101 -- a heartbeat cannot overwrite data.
    finally:
        await lines.aclose()


@pytest.mark.asyncio
async def test_data_heartbeat_cannot_dispatch_half_a_named_event(monkeypatch):
    stream = SSEStream(heartbeat_interval_s=0.01, heartbeat_mode="data", queue_maxsize=1)
    release = asyncio.Event()
    original = stream._enqueue

    async def pause_between_fields(line, *, force=False):
        if line.startswith("data:") and "sequence" in line:
            await release.wait()
        await original(line, force=force)

    monkeypatch.setattr(stream, "_enqueue", pause_between_fields)
    lines = stream.iter_sse()
    producer = asyncio.create_task(stream.send_event("progress", {"sequence": 7}, event_id="7"))
    try:
        first = await lines.__anext__()
        second = await lines.__anext__()
        asyncio.get_running_loop().call_later(0.04, release.set)
        third = await asyncio.wait_for(lines.__anext__(), 0.5)
        frame = "".join([first, second, third])
        assert frame.startswith("id: 7\nevent: progress\n") and '"sequence":7' in frame.replace(" ", "")  # nosec B101
        assert "heartbeat" not in frame  # nosec B101 -- the event envelope belongs to its payload.
    finally:
        release.set()
        await producer
        await lines.aclose()


@pytest.mark.asyncio
async def test_explicit_force_keeps_its_lossy_queue_policy():
    stream = SSEStream(heartbeat_interval_s=0, queue_maxsize=1)
    await stream.send_json({"sequence": "old"})
    await stream.send_json({"sequence": "new"}, force=True)
    lines = stream.iter_sse()
    try:
        assert '"new"' in await lines.__anext__()  # nosec B101 -- explicit force still replaces an older item.
    finally:
        await lines.aclose()


@pytest.mark.asyncio
async def test_overdue_heartbeat_yields_to_pending_reliable_done():
    stream = SSEStream(heartbeat_interval_s=0.01, queue_maxsize=1, max_duration_s=0.25)
    await stream.send_json({"sequence": 1})
    lines = stream.iter_sse()
    first = await lines.__anext__()
    assert '"sequence":1' in first.replace(" ", "")  # nosec B101
    await stream.send_json({"sequence": 2})
    finishing = asyncio.create_task(stream.done())
    try:
        # The real DONE writer is waiting for the final queue slot as the deadline passes.
        await asyncio.sleep(0.03)
        assert not finishing.done()  # nosec B101
        tail = [line async for line in lines]
        assert len(tail) == 2 and tail[-1] == "data: [DONE]\n\n"  # nosec B101 -- a clean close wins.
        assert '"sequence":2' in tail[0].replace(" ", "")  # nosec B101
    finally:
        await finishing
        await lines.aclose()
