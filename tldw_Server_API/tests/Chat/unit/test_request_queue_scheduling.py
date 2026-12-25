"""Chat queue scheduling and rolling admission windows."""

import asyncio
import threading
from configparser import ConfigParser
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Chat import request_queue as queues
from tldw_Server_API.app.core.Chat.request_queue import RateLimitedQueue, RequestPriority, RequestQueue
from tldw_Server_API.app.services import startup_heavy_init

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize(
    ("configured", "capacity", "deferred"), [(6, 6, False), (2, 2, True), (0, 1, True), (-1, 1, False)]
)
async def test_startup_dispatches_exactly_the_configured_capacity(
    monkeypatch: pytest.MonkeyPatch, configured: int, capacity: int, deferred: bool
) -> None:
    parser = ConfigParser()
    parser["Chat-Module"] = {"queued_execution": "yes", "max_concurrent_requests": str(configured)}
    monkeypatch.delenv("CHAT_QUEUED_EXECUTION", raising=False)
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    monkeypatch.setattr(queues, "_request_queue", None)
    queue = await startup_heavy_init._init_request_queue(deferred=deferred)
    assert queue is not None
    starts: asyncio.Queue[int] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    release = threading.Event()

    def hold(index: int) -> int:
        loop.call_soon_threadsafe(starts.put_nowait, index)
        if not release.wait(timeout=10):
            raise TimeoutError("held processor was not released")
        return index

    try:
        assert queue.get_queue_status()["max_concurrent"] == capacity
        results = [
            await queue.enqueue(str(i), {}, "a", processor=hold, processor_args=(i,)) for i in range(capacity + 1)
        ]
        entered = [await asyncio.wait_for(starts.get(), timeout=2) for _ in range(capacity)]
        assert sorted(entered) == list(range(capacity))
        assert queue.get_queue_status()["queue_size"] == 1
        release.set()
        assert await asyncio.wait_for(asyncio.gather(*results), timeout=3) == list(range(capacity + 1))
    finally:
        release.set()
        await queue.stop()


async def test_explicit_worker_count_limits_reported_capacity() -> None:
    queue = RequestQueue(max_concurrent=6)
    await queue.start(num_workers=2)
    try:
        assert queue.get_queue_status()["max_concurrent"] == 2
    finally:
        await queue.stop()


async def test_priority_then_admission_order_at_identical_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(queues, "time", SimpleNamespace(time=lambda: 100.0))
    queue = RequestQueue(max_concurrent=1)
    entered = asyncio.Event()
    release = asyncio.Event()
    order: list[str] = []

    process_request = queue._process_request

    async def process(request: queues.QueuedRequest) -> dict[str, str]:
        if request.request_id == "held":
            entered.set()
            await release.wait()
        order.append(request.request_id)
        return await process_request(request)

    monkeypatch.setattr(queue, "_process_request", process)
    await queue.start(num_workers=1)
    try:
        first = await queue.enqueue("held", {}, "a")
        await asyncio.wait_for(entered.wait(), timeout=2)
        others = [await queue.enqueue(str(i), {}, "a") for i in range(5)]
        high = await queue.enqueue("urgent", {}, "b", priority=RequestPriority.HIGH)
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, high, *others), timeout=2)
        assert results == [
            {"status": "completed", "request_id": request_id}
            for request_id in ("held", "urgent", "0", "1", "2", "3", "4")
        ]
        assert order == ["held", "urgent", "0", "1", "2", "3", "4"]
    finally:
        release.set()
        await queue.stop()


async def test_inactive_clients_expire_at_the_minute_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr(queues, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    queue = RateLimitedQueue(max_queue_size=2000, global_rate_limit=1001, per_client_rate_limit=1)
    try:
        for i in range(1000):
            await queue.enqueue(str(i), {}, str(i))
        now += 1
        await queue.enqueue("recent", {}, "active")
        now += 59
        await queue.enqueue("next", {}, "fresh")
        assert set(queue.client_request_times) == {"active", "fresh"}
        with pytest.raises(ValueError, match="Rate limit"):
            await queue.enqueue("blocked", {}, "active")
        now += 1
        await queue.enqueue("again", {}, "active")
        assert len(queue.global_request_times) == 2
    finally:
        await queue.stop()


async def test_cancelled_admission_rolls_back_only_its_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr(queues, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    queue = RateLimitedQueue(global_rate_limit=2, per_client_rate_limit=1)
    try:
        await queue.enqueue("first", {}, "a")
        async with queue._lock:
            waiting = asyncio.create_task(queue.enqueue("pending", {}, "b"))
            await asyncio.sleep(0)
            assert len(queue.global_request_times) == 2
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        with pytest.raises(ValueError, match="Rate limit"):
            await queue.enqueue("duplicate", {}, "a")
        await queue.enqueue("second", {}, "b")
        with pytest.raises(ValueError, match="Rate limit"):
            await queue.enqueue("third", {}, "c")
        now += 60
        await queue.enqueue("third", {}, "c")
        assert set(queue.client_request_times) == {"c"}
    finally:
        await queue.stop()
