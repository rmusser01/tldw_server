"""Exercise Scheduler waits across buffered submission, persistence and completion."""

import asyncio
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Scheduler import Scheduler, SchedulerConfig
from tldw_Server_API.app.core.Scheduler.base import TaskStatus
from tldw_Server_API.app.core.Scheduler.base.registry import TaskRegistry

pytestmark = pytest.mark.asyncio


def queue(tmp_path: Path, *, interval: float = 60, capacity: int = 8) -> Scheduler:
    """Use an isolated registry and SQLite queue with a real flush timer."""
    scheduler = Scheduler(
        SchedulerConfig(
            database_url=f"sqlite:///{tmp_path / 'queue.db'}",
            base_path=tmp_path,
            min_workers=1,
            max_workers=1,
            write_buffer_size=capacity,
            write_buffer_flush_interval=interval,
        )
    )
    scheduler.registry = TaskRegistry()

    @scheduler.registry.task(name="double")
    async def double(payload: dict[str, int]) -> int:
        return payload["value"] * 2

    return scheduler


async def submit(scheduler: Scheduler, value: int = 7) -> str:
    return await scheduler.submit("double", payload={"value": value}, metadata={"user_id": "fixture"})


async def test_immediate_wait_observes_worker_result_below_threshold(tmp_path: Path) -> None:
    scheduler = queue(tmp_path, interval=0.1)
    await scheduler.start()
    try:
        task_id = await submit(scheduler)
        result = await scheduler.wait_for_task(task_id, timeout=5)
        assert result is not None and result.id == task_id
        assert result.status == TaskStatus.COMPLETED
        assert result.result == 14
    finally:
        await scheduler.stop()


async def test_wait_preserves_batch_and_handles_miss_during_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = queue(tmp_path, capacity=2)
    await scheduler.start(start_workers=False)
    backend = scheduler.backend
    read, resume = asyncio.Event(), asyncio.Event()
    get_task = backend.get_task
    enqueue = backend.bulk_enqueue
    batches = []

    async def read_before_commit(task_id):
        row = await get_task(task_id)
        if not read.is_set():
            read.set()
            await resume.wait()
        return row

    async def record(batch):
        batches.append([item.id for item in batch])
        return await enqueue(batch)

    monkeypatch.setattr(backend, "get_task", read_before_commit)
    monkeypatch.setattr(backend, "bulk_enqueue", record)
    waiter = None
    try:
        first = await submit(scheduler)
        waiter = asyncio.create_task(scheduler.wait_for_task(first, timeout=3))
        await asyncio.wait_for(read.wait(), 1)
        assert batches == []
        second = await submit(scheduler, 9)
        assert batches == [[first, second]]
        assert await scheduler.cancel_task(first)
        resume.set()
        result = await waiter
        assert result is not None and result.status == TaskStatus.CANCELLED
    finally:
        resume.set()
        if waiter is not None:
            await waiter
        await scheduler.stop()


async def test_unknown_id_and_timeout_leave_buffered_work_intact(tmp_path: Path) -> None:
    scheduler = queue(tmp_path)
    await scheduler.start(start_workers=False)
    try:
        task_id = await submit(scheduler)
        assert await asyncio.wait_for(scheduler.wait_for_task("unknown"), 1) is None
        waiter = asyncio.create_task(scheduler.wait_for_task(task_id, timeout=0.15))
        done, _ = await asyncio.wait([waiter], timeout=0.04)
        assert not done
        assert await asyncio.wait_for(waiter, 0.7) is None
        assert await scheduler.backend.get_task(task_id) is None
        assert len(scheduler.write_buffer) == 1
    finally:
        await scheduler.stop()


async def test_timeout_bounds_backend_read_without_swallowing_driver_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = queue(tmp_path)
    await scheduler.start(start_workers=False)

    async def read(task_id):
        if task_id == "slow":
            await asyncio.Event().wait()
        raise TimeoutError("driver timeout")

    monkeypatch.setattr(scheduler.backend, "get_task", read)
    try:
        assert await asyncio.wait_for(scheduler.wait_for_task("slow", timeout=0.05), timeout=0.5) is None
        with pytest.raises(TimeoutError, match="driver timeout"):
            await scheduler.wait_for_task("driver", timeout=1)
    finally:
        await scheduler.stop()


async def test_cancelled_waiter_does_not_cancel_batch_or_peer(tmp_path: Path) -> None:
    scheduler = queue(tmp_path, capacity=2)
    await scheduler.start(start_workers=False)
    try:
        first = await submit(scheduler)
        cancelled = asyncio.create_task(scheduler.wait_for_task(first))
        peer = asyncio.create_task(scheduler.wait_for_task(first, timeout=3))
        await asyncio.wait([cancelled, peer], timeout=0.05)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        await submit(scheduler, 8)
        assert await scheduler.cancel_task(first)
        result = await peer
        assert result is not None and result.status == TaskStatus.CANCELLED
    finally:
        if not peer.done():
            peer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await peer
        await scheduler.stop()


async def test_wait_for_task_wakes_when_write_buffer_abandons_after_failed_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Scheduler.base.exceptions import BufferFlushError, SchedulerError

    scheduler = queue(tmp_path, capacity=4)
    with pytest.raises(SchedulerError, match="not started"):
        await scheduler.wait_for_task("unstarted")

    await scheduler.start(start_workers=False)
    waiter: asyncio.Task | None = None
    try:
        tid = await submit(scheduler)
        waiter = asyncio.create_task(scheduler.wait_for_task(tid, timeout=None))
        await asyncio.sleep(0.02)
        assert not waiter.done()

        async def fail_bulk(_batch):
            raise RuntimeError("disk offline")

        async def fast_sleep(_delay):
            return None

        monkeypatch.setattr(scheduler.backend, "bulk_enqueue", fail_bulk)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Scheduler.core.write_buffer.asyncio.sleep",
            fast_sleep,
        )
        with pytest.raises(BufferFlushError):
            await scheduler.write_buffer.close()

        # In-flight waiter must wake cleanly instead of hanging indefinitely
        assert await asyncio.wait_for(waiter, timeout=1.0) is None
        # Subsequent wait_for_task on the abandoned buffer must also return None immediately
        assert await asyncio.wait_for(scheduler.wait_for_task(tid, timeout=None), timeout=1.0) is None
    finally:
        if waiter is not None and not waiter.done():
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        await scheduler.stop()
