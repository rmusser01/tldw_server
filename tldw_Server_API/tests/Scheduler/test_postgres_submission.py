"""Exercise durable Scheduler submission on a fixture-owned PostgreSQL database."""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.Scheduler.backends.factory import create_backend
from tldw_Server_API.app.core.Scheduler.base import Task, TaskStatus
from tldw_Server_API.app.core.Scheduler.base.exceptions import BackendError
from tldw_Server_API.app.core.Scheduler.base.registry import get_registry
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler

pytestmark = [pytest.mark.asyncio, pytest.mark.postgres]


@pytest.fixture
def pg_config(pg_temp_db, tmp_path):
    return SchedulerConfig(database_url=pg_temp_db["dsn"], base_path=tmp_path, payload_threshold_bytes=1024)


async def test_start_restart_and_deliver_notifications(pg_config):
    for _ in range(2):
        scheduler = Scheduler(pg_config)
        await scheduler.start(start_workers=False)
        try:
            backend = scheduler.backend
            await backend.create_schema()
            # Exercise the actual LISTEN connection and its first notification after start.
            waiting = asyncio.create_task(backend.wait_for_queue("notify", timeout=3))
            await asyncio.sleep(0)
            await backend.enqueue(Task(handler="notify", queue_name="notify"))
            assert await waiting  # nosec B101
        finally:
            await scheduler.stop()


async def test_repair_only_unstarted_pending_work_and_preserve_future_slots(pg_config):
    backend = create_backend(pg_config)
    await backend.connect()
    try:
        future = datetime.now(timezone.utc) + timedelta(days=1)
        async with backend.pool.acquire() as conn:
            await conn.executemany(
                "INSERT INTO tasks(id,handler,status,scheduled_at) VALUES ($1,'legacy',$2,$3)",
                [
                    ("ready", "pending", None),
                    ("future", "pending", future),
                    ("active", "running", None),
                    ("done", "completed", None),
                    ("cancelled", "cancelled", None),
                ],
            )
            await conn.execute("DELETE FROM schema_version WHERE version > 1")
        await backend.create_schema()
        assert (await backend.dequeue_atomic("default", "worker")).id == "ready"  # nosec B101
        assert await backend.dequeue_atomic("default", "worker") is None  # nosec B101
        assert (await backend.get_task("future")).status == TaskStatus.QUEUED  # nosec B101
        assert (await backend.get_task("active")).status == TaskStatus.RUNNING  # nosec B101
        assert (await backend.get_task("done")).status == TaskStatus.COMPLETED  # nosec B101
        assert (await backend.get_task("cancelled")).status == TaskStatus.CANCELLED  # nosec B101
    finally:
        await backend.disconnect()


@pytest.mark.parametrize("compress", [False, True])
async def test_inline_external_and_idempotent_submissions(pg_config, compress):
    pg_config.payload_compression = compress
    scheduler = Scheduler(pg_config)
    await scheduler.start(start_workers=False)
    try:

        @get_registry().task(name="pg.transfer")
        async def handle(payload):
            return payload

        backend = scheduler.backend
        small, large = {"text": "small"}, {"text": "large" * 1500}
        owner = {"user_id": "pg-test"}
        buffered = await scheduler.submit(handler="pg.transfer", payload=large, metadata=owner)
        await scheduler.write_buffer.flush()
        batch = await scheduler.submit_batch(
            [
                {"handler": "pg.transfer", "payload": small, "metadata": owner},
                {"handler": "pg.transfer", "payload": large, "metadata": owner},
            ]
        )
        direct = await backend.enqueue(Task(handler="pg.transfer", payload=large, idempotency_key="retry"))
        assert await backend.enqueue(Task(handler="pg.transfer", payload=small, idempotency_key="retry")) == direct  # nosec B101
        assert await backend.bulk_enqueue([Task(handler="pg.transfer", payload=large, idempotency_key="retry")]) == [
            direct
        ]  # nosec B101
        expected = {buffered: large, batch[0]: small, batch[1]: large, direct: large}
        acquired = {}
        while (task := await backend.dequeue_atomic("default", "worker")) is not None:
            acquired[task.id] = task.payload
            assert await backend.ack(task.id, lease_id=task.lease_id)  # nosec B101
        assert acquired == expected  # nosec B101
        replay = await backend.enqueue(Task(handler="pg.transfer", payload=large, idempotency_key="retry"))
        assert replay == direct  # nosec B101
        assert await backend.dequeue_atomic("default", "worker") is None  # nosec B101
        assert await backend.fetchval("SELECT count(*) FROM payloads WHERE compressed=$1", compress) == 3  # nosec B101
        assert await backend.fetchval("SELECT count(*) FROM payloads") == 3  # nosec B101
        assert (await backend.get_task(direct)).status == TaskStatus.COMPLETED  # nosec B101
    finally:
        await scheduler.stop()


@pytest.mark.parametrize("bulk", [False, True])
async def test_payload_write_failure_rolls_back_its_admission(pg_config, monkeypatch, bulk):
    backend = create_backend(pg_config)
    await backend.connect()
    try:
        store = backend._store_external_payload

        async def fail_after_store(*args, **kwargs):
            await store(*args, **kwargs)
            raise RuntimeError("fixture write failure")

        monkeypatch.setattr(backend, "_store_external_payload", fail_after_store)
        task = Task(handler="task", payload={"text": "x" * 5000})
        with pytest.raises((RuntimeError, BackendError), match="fixture write failure"):
            if bulk:
                await backend.bulk_enqueue([Task(handler="first"), task])
            else:
                await backend.enqueue(task)
        assert await backend.fetchval("SELECT count(*) FROM tasks") == 0  # nosec B101
        assert await backend.fetchval("SELECT count(*) FROM payloads") == 0  # nosec B101
    finally:
        await backend.disconnect()


async def test_concurrent_public_submissions_return_the_persisted_id(pg_config, monkeypatch):
    scheduler = Scheduler(pg_config)
    await scheduler.start(start_workers=False)
    try:

        @get_registry().task(name="pg.race")
        async def handle(payload):
            return payload

        # Both callers saw a cache miss before either reservation committed.
        async def miss(_key, _owner):
            return None

        backend = scheduler.backend
        monkeypatch.setattr(backend, "get_task_by_idempotency_key", miss)
        spec = {
            "handler": "pg.race",
            "idempotency_key": "race",
            "metadata": {"user_id": "owner"},
            "payload": {"text": "x" * 5000},
        }
        one, batch = await asyncio.gather(scheduler.submit(**spec), scheduler.submit_batch([spec, spec]))
        assert batch == [one, one]  # nosec B101
        assert await backend.fetchval("SELECT id FROM tasks WHERE idempotency_key = 'race'") == one  # nosec B101
        assert await backend.fetchval("SELECT count(*) FROM payloads") == 1  # nosec B101
    finally:
        await scheduler.stop()


async def test_keyed_task_waits_for_a_buffered_dependency(pg_config):
    pg_config.write_buffer_flush_interval = 60
    scheduler = Scheduler(pg_config)
    await scheduler.start(start_workers=False)
    try:

        @get_registry().task(name="pg.depends")
        async def handle(payload):
            return payload

        spec = {"handler": "pg.depends", "metadata": {"user_id": "owner"}}
        parent = await scheduler.submit(**spec)
        child = await scheduler.submit(**spec, depends_on=[parent], idempotency_key="child")
        backend = scheduler.backend
        acquired = await backend.dequeue_atomic("default", "worker")
        assert acquired.id == parent  # nosec B101
        assert await backend.dequeue_atomic("default", "worker") is None  # nosec B101
        await backend.ack(parent, lease_id=acquired.lease_id)
        assert (await backend.dequeue_atomic("default", "worker")).id == child  # nosec B101
    finally:
        await scheduler.stop()
