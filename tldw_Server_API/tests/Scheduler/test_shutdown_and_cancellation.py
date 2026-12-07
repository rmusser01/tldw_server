"""Real queue shutdown, replay and terminal-wait behavior."""

import asyncio
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.Scheduler.backends.memory_backend import MemoryBackend
from tldw_Server_API.app.core.Scheduler.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.Scheduler.base import BufferClosedError, BufferFlushError, Task, TaskStatus
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.core.write_buffer import SafeWriteBuffer
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler

pytestmark = pytest.mark.asyncio


def config(tmp_path, interval=60):
    return SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'queue.sqlite'}", base_path=tmp_path,
                           write_buffer_flush_interval=interval, write_buffer_size=8)


async def test_shutdown_waits_for_timer_commit_and_concurrent_stop(tmp_path, monkeypatch):
    cfg = config(tmp_path, interval=0.01)
    scheduler = Scheduler(cfg)
    await scheduler.start(start_workers=False)
    entered, resume = asyncio.Event(), asyncio.Event()
    actual = scheduler.backend.bulk_enqueue

    async def pause(tasks):
        entered.set()
        await resume.wait()
        return await actual(tasks)

    monkeypatch.setattr(scheduler.backend, "bulk_enqueue", pause)

    @scheduler.registry.task(name="fixture.shutdown-drain")
    async def handle(payload):
        return payload

    closing = []
    try:
        ids = [await scheduler.submit("fixture.shutdown-drain", metadata={"user_id": "fixture"}) for _ in range(3)]
        await asyncio.wait_for(entered.wait(), 2)
        closing = [asyncio.create_task(scheduler.stop()) for _ in range(2)]
        done, _ = await asyncio.wait(closing, timeout=0.05)
        assert not done  # nosec B101
    finally:
        resume.set()
        if closing:
            await asyncio.wait_for(asyncio.gather(*closing), 3)
        else:
            await scheduler.stop()
    reopened = SQLiteBackend(cfg)
    await reopened.connect()
    try:
        assert await reopened.get_queue_size("default") == len(ids)  # nosec B101
        for task_id in ids:
            assert await reopened.get_task(task_id) is not None  # nosec B101
    finally:
        await reopened.disconnect()


@pytest.mark.parametrize("backend_type", [SQLiteBackend, MemoryBackend])
@pytest.mark.parametrize("after_commit", [False, True])
@pytest.mark.parametrize("failure", [asyncio.CancelledError, OSError])
async def test_interrupted_flush_replays_each_task_once(tmp_path, monkeypatch, backend_type, after_commit, failure):
    cfg = config(tmp_path)
    backend = backend_type(cfg)
    await backend.connect()
    buffer = SafeWriteBuffer(backend, cfg)
    task = Task(handler="fixture", metadata={"user_id": "fixture"})
    await buffer.add(task)
    actual = backend.bulk_enqueue
    calls = []

    async def interrupted(batch):
        calls.append([item.id for item in batch])
        if len(calls) == 1:
            if after_commit:
                await actual(batch)
            raise failure()
        return await actual(batch)

    monkeypatch.setattr(backend, "bulk_enqueue", interrupted)
    try:
        with pytest.raises(asyncio.CancelledError if failure is asyncio.CancelledError else BufferFlushError):
            await buffer.flush()
        await buffer.close()
        assert await backend.get_queue_size("default") == 1  # nosec B101
        assert await backend.get_task(task.id) is not None  # nosec B101
        assert len(calls) == (1 if after_commit else 2)  # nosec B101
    finally:
        await buffer.close()
        await backend.disconnect()


async def test_wait_returns_cancelled_and_other_terminal_tasks(tmp_path, monkeypatch):
    scheduler = Scheduler(config(tmp_path))
    await scheduler.start(start_workers=False)
    backend = scheduler.backend
    calls = []
    get_task = backend.get_task

    async def counted(task_id):
        calls.append(task_id)
        return await get_task(task_id)

    try:
        task = Task(handler="fixture", metadata={"user_id": "fixture"})
        await backend.enqueue(task)
        assert await scheduler.cancel_task(task.id)  # nosec B101
        monkeypatch.setattr(backend, "get_task", counted)
        for status in (TaskStatus.CANCELLED, TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.DEAD):
            if status != TaskStatus.CANCELLED:
                task.status = status
                task.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)
                await backend.update_task(task)
            calls.clear()
            found = await asyncio.wait_for(scheduler.wait_for_task(task.id), timeout=0.5)
            assert found.status == status and found.completed_at is not None and calls == [task.id]  # nosec B101
        assert await scheduler.wait_for_task("missing") is None  # nosec B101
        pending = Task(handler="fixture", metadata={"user_id": "fixture"})
        await backend.enqueue(pending)
        assert await scheduler.wait_for_task(pending.id, timeout=0.01) is None  # nosec B101
    finally:
        await scheduler.stop()


async def test_running_wait_observes_cancellation_on_next_poll(tmp_path, monkeypatch):
    scheduler = Scheduler(config(tmp_path))
    await scheduler.start(start_workers=False)
    task = Task(handler="fixture", metadata={"user_id": "fixture"})
    await scheduler.backend.enqueue(task)
    first_poll = asyncio.Event()
    get_task = scheduler.backend.get_task

    async def observe(task_id):
        row = await get_task(task_id)
        first_poll.set()
        return row

    monkeypatch.setattr(scheduler.backend, "get_task", observe)
    try:
        waiter = asyncio.create_task(scheduler.wait_for_task(task.id))
        await asyncio.wait_for(first_poll.wait(), 2)
        assert await scheduler.cancel_task(task.id, reason="fixture cancellation")  # nosec B101
        result = await asyncio.wait_for(waiter, timeout=1.8)
        assert result.status == TaskStatus.CANCELLED and result.error == "fixture cancellation"  # nosec B101
    finally:
        await scheduler.stop()


async def test_emergency_backup_recovery_preserves_partially_committed_task(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    backend = SQLiteBackend(cfg)
    await backend.connect()
    buffer = SafeWriteBuffer(backend, cfg)
    first, second = [Task(handler="fixture", metadata={"user_id": "fixture"}) for _ in range(2)]
    for task in (first, second):
        await buffer.add(task)

    actual = backend.bulk_enqueue

    async def partially_committed(batch):
        await actual(batch[:1])
        stored = await backend.get_task(first.id)
        stored.status = TaskStatus.CANCELLED
        await backend.update_task(stored)
        raise OSError("lost acknowledgment")

    async def unavailable(_ids):
        raise OSError("storage temporarily unavailable")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(backend, "bulk_enqueue", partially_committed)
            patch.setattr(backend, "existing_task_ids", unavailable)
            with pytest.raises(BufferFlushError):
                await buffer.close()
        backup, = cfg.emergency_backup_path.parent.glob("buffer_backup_*.json")
    finally:
        await backend.disconnect()
    reopened = SQLiteBackend(cfg)
    await reopened.connect()
    recovered = SafeWriteBuffer(reopened, cfg)
    try:
        assert await recovered.recover_from_backup(backup) == 2  # nosec B101
        assert backup.with_suffix(".processed").exists()  # nosec B101
        assert (await reopened.get_task(first.id)).status == TaskStatus.CANCELLED  # nosec B101
        assert (await reopened.get_task(second.id)).status == TaskStatus.QUEUED  # nosec B101
        assert await reopened.get_queue_size("default") == 1  # nosec B101
    finally:
        await recovered.close()
        await reopened.disconnect()


async def test_cancelled_close_can_retry_and_refuses_waiting_add(tmp_path, monkeypatch):
    cfg = config(tmp_path, interval=0.01)
    backend = SQLiteBackend(cfg)
    await backend.connect()
    buffer = SafeWriteBuffer(backend, cfg)
    original = backend.bulk_enqueue
    entered, resume = asyncio.Event(), asyncio.Event()

    async def pause(batch):
        entered.set()
        await resume.wait()
        return await original(batch)

    monkeypatch.setattr(backend, "bulk_enqueue", pause)
    first = Task(handler="fixture")
    await buffer.add(first)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        queued_add = asyncio.create_task(buffer.add(Task(handler="late")))
        await asyncio.sleep(0)
        closing = asyncio.create_task(buffer.close())
        await asyncio.sleep(0)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
        resume.set()
        with pytest.raises(BufferClosedError):
            await queued_add
        await asyncio.wait_for(buffer.close(), 2)
        assert await backend.get_queue_size("default") == 1  # nosec B101
        assert await backend.get_task(first.id) is not None  # nosec B101
    finally:
        resume.set()
        await buffer.close()
        await backend.disconnect()


@pytest.mark.postgres
@pytest.mark.parametrize("after_commit", [False, True])
async def test_postgres_replays_unkeyed_task_by_durable_id(pg_temp_db, tmp_path, monkeypatch, after_commit):
    """Use the repository's per-test PG database and the native inline bulk writer."""
    import asyncpg

    from tldw_Server_API.app.core.Scheduler.backends.postgresql_backend import PostgreSQLBackend

    cfg = SchedulerConfig(database_url=pg_temp_db["dsn"], base_path=tmp_path, write_buffer_flush_interval=60)
    backend = PostgreSQLBackend(cfg)
    # This regression needs only the submission columns and their two unique
    # constraints. Whole-scheduler PG provisioning is exercised independently.
    async with asyncpg.create_pool(pg_temp_db["dsn"], min_size=1, max_size=2) as pool:
        await pool.execute("""
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY, handler TEXT NOT NULL, payload JSONB, payload_ref TEXT,
                status TEXT NOT NULL, priority INTEGER, queue_name TEXT, scheduled_at TIMESTAMPTZ,
                depends_on TEXT[], idempotency_key TEXT UNIQUE, max_retries INTEGER, retry_delay INTEGER,
                timeout INTEGER, metadata JSONB
            )
        """)
        backend.pool = pool
        buffer = SafeWriteBuffer(backend, cfg)
        task = Task(handler="fixture", metadata={"user_id": "fixture"})
        await buffer.add(task)
        real = backend.bulk_enqueue
        calls = []

        async def interrupt_once(batch):
            calls.append([item.id for item in batch])
            if len(calls) == 1:
                if after_commit:
                    await real(batch)
                    await pool.execute("UPDATE tasks SET status = 'running' WHERE id = $1", task.id)
                raise asyncio.CancelledError()
            return await real(batch)

        monkeypatch.setattr(backend, "bulk_enqueue", interrupt_once)
        try:
            with pytest.raises(asyncio.CancelledError):
                await buffer.flush()
            await buffer.close()
            rows = await pool.fetch("SELECT id, status FROM tasks")
            assert [(r["id"], r["status"]) for r in rows] == [(task.id, "running" if after_commit else "queued")]  # nosec B101
            assert len(calls) == (1 if after_commit else 2)  # nosec B101
        finally:
            await buffer.close()


async def test_retrying_the_same_backup_does_not_duplicate_pending_ids(tmp_path, monkeypatch):
    import json

    cfg = config(tmp_path)
    backend = SQLiteBackend(cfg)
    await backend.connect()
    buf = SafeWriteBuffer(backend, cfg)
    task = Task(handler="fixture")
    backup = tmp_path / "saved.json"
    backup.write_text(json.dumps({"tasks": [task.to_dict()]}))
    write = backend.bulk_enqueue
    attempts = []

    async def fail_once(batch):
        attempts.append([t.id for t in batch])
        if len(attempts) == 1:
            raise OSError("temporary storage failure")
        return await write(batch)

    monkeypatch.setattr(backend, "bulk_enqueue", fail_once)
    try:
        assert await buf.recover_from_backup(backup) == 0  # nosec B101
        assert await buf.recover_from_backup(backup) == 1  # nosec B101
        assert attempts == [[task.id], [task.id]]  # nosec B101
        assert await backend.get_queue_size("default") == 1  # nosec B101
    finally:
        await buf.close()
        await backend.disconnect()


async def test_memory_replay_preserves_already_claimed_task(tmp_path):
    backend = MemoryBackend(config(tmp_path))
    task = Task(handler="fixture")
    replay = Task.from_dict(task.to_dict())
    await backend.connect()
    try:
        await backend.enqueue(task)
        claimed = await backend.dequeue_atomic("default", "fixture-worker")
        assert claimed.id == task.id  # nosec B101
        await backend.bulk_enqueue([replay])
        assert (await backend.get_task(task.id)).status == TaskStatus.RUNNING  # nosec B101
        assert await backend.get_queue_size("default") == 0  # nosec B101
    finally:
        await backend.disconnect()
