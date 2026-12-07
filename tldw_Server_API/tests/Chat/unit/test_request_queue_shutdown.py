"""Lifecycle of chat admissions and their waiters while a native processor drains."""

import asyncio
import threading

import pytest

from tldw_Server_API.app.core.Chat.request_queue import RateLimitedQueue, RequestQueue

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("queue_type", [RequestQueue, RateLimitedQueue])
async def test_stop_closes_admission_until_the_provider_drains(queue_type):
    """A blocked processor, a semaphore waiter and a queued request all settle on shutdown."""
    queue = queue_type(max_concurrent=1)
    entered = asyncio.Event()
    finished = threading.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def blocked():
        loop.call_soon_threadsafe(entered.set)
        try:
            if not release.wait(timeout=5):
                raise TimeoutError("test did not release the synchronous processor")
        finally:
            finished.set()

    # Enqueue before first start is supported.
    active = await queue.enqueue("active", {}, "owner", processor=blocked)
    await queue.start(num_workers=2)
    await asyncio.wait_for(entered.wait(), timeout=2)
    waiting = await queue.enqueue("waiting", {}, "owner", processor=blocked)

    async def wait_for_worker_to_dequeue():
        while queue.get_queue_status()["queue_size"]:
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_worker_to_dequeue(), timeout=2)
    pending = await queue.enqueue("pending", {}, "owner", processor=blocked)
    waiters = asyncio.gather(active, waiting, pending, return_exceptions=True)
    stopping = asyncio.create_task(queue.stop())
    try:
        done, _ = await asyncio.wait({pending, waiting}, timeout=2)
        assert done == {pending, waiting} and all(future.cancelled() for future in done)
        assert not stopping.done() and not active.done()
        heartbeat = asyncio.Event()
        loop.call_soon(heartbeat.set)
        await asyncio.wait_for(heartbeat.wait(), timeout=1)
        assert not finished.is_set()
        repeat = asyncio.create_task(queue.stop())
        await asyncio.sleep(0)
        assert not repeat.done()
        with pytest.raises(RuntimeError, match="shut|stop"):
            await queue.enqueue("during-stop", {}, "owner")
        with pytest.raises(RuntimeError, match="restart|stop"):
            await queue.start(num_workers=0)
    finally:
        release.set()
        await asyncio.wait_for(stopping, timeout=2)

    await asyncio.wait_for(repeat, timeout=2)
    assert all(isinstance(outcome, asyncio.CancelledError) for outcome in await waiters)
    assert queue.get_queue_status()["processing_count"] == 0
    assert queue.get_queue_status()["queue_size"] == 0
    assert not queue._workers and not queue._active_request_ids
    await queue.stop()
    with pytest.raises(RuntimeError, match="shut|stop"):
        await queue.enqueue("after-stop", {}, "owner")
    with pytest.raises(RuntimeError, match="restart|stop"):
        await queue.start()


async def test_stopped_rate_limited_queue_reports_shutdown_before_rate_or_capacity_rejection():
    queue = RateLimitedQueue(global_rate_limit=0, per_client_rate_limit=0, max_queue_size=0)
    await queue.stop()
    with pytest.raises(RuntimeError, match="shut|stop"):
        await queue.enqueue("after-stop", {}, "owner")
    assert not queue.global_request_times and not queue.client_request_times


async def test_cancelling_one_stop_waiter_keeps_the_others_waiting_for_the_provider():
    queue = RequestQueue(max_concurrent=1)
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def blocked():
        loop.call_soon_threadsafe(entered.set)
        return release.wait(timeout=5)

    await queue.start(num_workers=1)
    active = await queue.enqueue("active", {}, "owner", processor=blocked)
    await asyncio.wait_for(entered.wait(), timeout=2)
    pending = await queue.enqueue("pending", {}, "owner")
    first = asyncio.create_task(queue.stop())
    try:
        done, _ = await asyncio.wait({pending}, timeout=2)
        assert done and pending.cancelled()
        second = asyncio.create_task(queue.stop())
        first.cancel()
        await asyncio.sleep(0)
        assert not second.done() and not active.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, timeout=2)
    await asyncio.wait_for(second, timeout=2)
    assert active.cancelled() and not queue._active_request_ids and not queue._workers


async def test_initialize_after_stop_creates_a_live_queue_without_reviving_the_old_one(monkeypatch):
    from tldw_Server_API.app.core.Chat import request_queue

    monkeypatch.setattr(request_queue, "_request_queue", None)
    old = request_queue.initialize_request_queue(max_concurrent=1)
    await old.start(num_workers=1)
    await old.stop()
    fresh = request_queue.initialize_request_queue(max_concurrent=1)
    try:
        future = await fresh.enqueue("first", {}, "owner", processor=lambda: "ready")
        await fresh.start(num_workers=1)
        assert await asyncio.wait_for(future, timeout=2) == "ready"
        assert request_queue.get_request_queue() is fresh
        with pytest.raises(RuntimeError, match="shut|stop"):
            await old.enqueue("first", {}, "owner")
    finally:
        await fresh.stop()
