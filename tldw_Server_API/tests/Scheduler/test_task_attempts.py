"""A claimed Scheduler attempt is the unit of worker settlement."""

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.Scheduler.backends.factory import create_backend
from tldw_Server_API.app.core.Scheduler.base import Task, TaskStatus
from tldw_Server_API.app.core.Scheduler.base.registry import TaskRegistry
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.core.improved_worker_pool import ImprovedWorker
from tldw_Server_API.app.core.Scheduler.core.worker_pool import Worker
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler

pytestmark = pytest.mark.asyncio
BACKENDS = ["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]


@pytest_asyncio.fixture
async def queue(request, tmp_path):
    if request.param == "postgres":
        asyncpg = pytest.importorskip("asyncpg")
        url = request.getfixturevalue("pg_temp_db")["dsn"]
    elif request.param == "sqlite":
        url = f"sqlite:///{tmp_path / 'tasks.db'}"
    else:
        url = "memory://"
    backend = create_backend(SchedulerConfig(database_url=url, base_path=tmp_path))
    if request.param == "postgres":
        # Exercise the existing deployed tasks schema independently of fresh-install migrations.
        backend.pool = await asyncpg.create_pool(url, min_size=1, max_size=3)
        await backend.pool.execute("""
            CREATE TABLE tasks (
                id TEXT PRIMARY KEY, handler TEXT NOT NULL, payload JSONB, payload_ref TEXT,
                status TEXT NOT NULL, priority INTEGER, queue_name TEXT, scheduled_at TIMESTAMPTZ,
                depends_on TEXT[], idempotency_key TEXT UNIQUE, max_retries INTEGER,
                retry_count INTEGER DEFAULT 0, retry_delay INTEGER, timeout INTEGER,
                created_at TIMESTAMPTZ DEFAULT NOW(), updated_at TIMESTAMPTZ DEFAULT NOW(),
                started_at TIMESTAMPTZ, completed_at TIMESTAMPTZ, worker_id TEXT, lease_id TEXT,
                lease_expires_at TIMESTAMPTZ, error TEXT, result JSONB, metadata JSONB
            )
        """)
    else:
        await backend.connect()
    try:
        yield backend
    finally:
        await backend.disconnect()


async def expire_attempt(backend, task):
    expired = datetime.now(timezone.utc) - timedelta(days=1)
    if backend.config.is_memory:
        stored = await backend.get_task(task.id)
        stored.lease_expires_at = expired.replace(tzinfo=None)
        await backend.update_task(stored)
    elif backend.config.is_sqlite:
        await backend.execute(
            "UPDATE task_leases SET expires_at = ? WHERE lease_id = ?", expired.isoformat(), task.lease_id
        )
    else:
        await backend.pool.execute("UPDATE tasks SET lease_expires_at = $1 WHERE lease_id = $2", expired, task.lease_id)
    assert await backend.reclaim_expired_leases() == 1  # nosec B101


@pytest.mark.parametrize("queue", BACKENDS, indirect=True)
async def test_reacquired_attempt_rejects_stale_and_ambiguous_settlement(queue):
    task_id = await queue.enqueue(Task(handler="record", retry_delay=0, max_retries=10))
    first = await queue.dequeue_atomic("default", "shared-name")
    original_lease = first.lease_id
    await expire_attempt(queue, first)
    second = await queue.dequeue_atomic("default", "shared-name")

    assert first.lease_id == original_lease  # nosec B101
    assert second.lease_id != original_lease  # nosec B101
    initial = (await queue.get_task(task_id)).to_dict()
    for identity in (
        {},
        {"worker_id": "shared-name"},
        {"lease_id": original_lease, "worker_id": "shared-name"},
        {"lease_id": second.lease_id, "worker_id": "wrong-worker"},
    ):
        assert await queue.ack(task_id, result="stale", **identity) is False  # nosec B101
        assert await queue.nack(task_id, "stale retry", retry=True, **identity) is False  # nosec B101
        assert await queue.nack(task_id, "stale failure", retry=False, **identity) is False  # nosec B101
    assert await queue.renew_lease(task_id, original_lease) is False  # nosec B101
    assert (await queue.get_task(task_id)).to_dict() == initial  # nosec B101
    assert await queue.renew_lease(task_id, second.lease_id) is True  # nosec B101
    assert await queue.nack(task_id, "retry this attempt", lease_id=second.lease_id) is True  # nosec B101
    assert (await queue.get_task(task_id)).status == TaskStatus.QUEUED  # nosec B101
    third = await queue.dequeue_atomic("default", "shared-name")
    assert await queue.ack(task_id, result={"winner": 3}, lease_id=third.lease_id) is True  # nosec B101
    assert await queue.nack(task_id, "late failure", lease_id=third.lease_id) is False  # nosec B101
    final = await queue.get_task(task_id)
    assert (final.status, final.result) == (TaskStatus.COMPLETED, {"winner": 3})  # nosec B101


@pytest.mark.parametrize("queue", BACKENDS, indirect=True)
async def test_cancelled_attempt_rejects_late_failure_and_retry(queue):
    task_id = await queue.enqueue(Task(handler="record"))
    claim = await queue.dequeue_atomic("default", "worker")
    token = claim.lease_id
    scheduler = Scheduler(queue.config)
    scheduler.backend = queue
    scheduler._started = True
    assert await scheduler.cancel_task(task_id, "cancelled by operator")  # nosec B101
    before = (await queue.get_task(task_id)).to_dict()
    assert await queue.nack(task_id, "too late", retry=False, lease_id=token) is False  # nosec B101
    assert await queue.nack(task_id, "too late", retry=True, lease_id=token) is False  # nosec B101
    assert (await queue.get_task(task_id)).to_dict() == before  # nosec B101
    assert before["status"] == "cancelled"  # nosec B101


@pytest.mark.parametrize("queue", BACKENDS, indirect=True)
@pytest.mark.parametrize("worker_type", [Worker, ImprovedWorker])
@pytest.mark.parametrize("outcome", ["success", "failure", "shutdown"])
async def test_workers_count_only_accepted_outcomes(queue, worker_type, outcome):
    started, finish = asyncio.Event(), asyncio.Event()
    registry = TaskRegistry()

    async def handler(payload):
        started.set()
        await finish.wait()
        if outcome == "failure":
            raise ValueError("stale handler outcome")
        return "stale result"

    registry.register("barrier", handler)
    task_id = await queue.enqueue(Task(handler="barrier"))
    worker = worker_type("shared-name", queue, registry, queue.config)
    await worker.start()
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        await expire_attempt(queue, worker.current_task)
        replacement = await queue.dequeue_atomic("default", "shared-name")
        if outcome == "shutdown":
            await worker.stop(timeout=0.05)
        else:
            finish.set()
            async with asyncio.timeout(3):
                while worker.current_task is not None:
                    await asyncio.sleep(0.01)
        status = worker.get_status()
        counts = status.get("metrics", status)
        assert (counts["tasks_processed"], counts["tasks_failed"]) == (0, 0)  # nosec B101
        assert (await queue.get_task(task_id)).lease_id == replacement.lease_id  # nosec B101
        assert await queue.ack(task_id, "current", lease_id=replacement.lease_id)  # nosec B101
    finally:
        finish.set()
        await worker.stop(timeout=2)


@pytest.mark.parametrize("queue", ["sqlite"], indirect=True)
@pytest.mark.parametrize("outcome", ["ack", "retry", "fail"])
async def test_sqlite_settlement_rolls_back_if_lease_cleanup_fails(queue, outcome):
    task_id = await queue.enqueue(Task(handler="record"))
    claim = await queue.dequeue_atomic("default", "worker")
    before = (await queue.get_task(task_id)).to_dict()
    await queue.execute("""
        CREATE TRIGGER reject_cleanup BEFORE DELETE ON task_leases
        BEGIN SELECT RAISE(ABORT, 'cleanup interrupted'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="cleanup interrupted"):
        if outcome == "ack":
            await queue.ack(task_id, "pending result", lease_id=claim.lease_id)
        else:
            await queue.nack(task_id, "pending error", retry=outcome == "retry", lease_id=claim.lease_id)
    assert (await queue.get_task(task_id)).to_dict() == before  # nosec B101
    await queue.execute("DROP TRIGGER reject_cleanup")
    assert await queue.ack(task_id, "valid", lease_id=claim.lease_id)  # nosec B101


@pytest.mark.parametrize("queue", ["sqlite"], indirect=True)
async def test_sqlite_superseded_lease_row_cannot_renew_or_reclaim_current_attempt(queue):
    task_id = await queue.enqueue(Task(handler="record"))
    claim = await queue.dequeue_atomic("default", "worker")
    # Historical interrupted cleanup can leave a lease row that disagrees with its task.
    await queue.execute("UPDATE task_leases SET lease_id = 'orphan' WHERE task_id = ?", task_id)
    assert await queue.renew_lease(task_id, "orphan") is False  # nosec B101
    await queue.execute("UPDATE task_leases SET expires_at = '2000-01-01' WHERE lease_id = 'orphan'")
    assert await queue.reclaim_expired_leases() == 0  # nosec B101
    assert (await queue.get_task(task_id)).lease_id == claim.lease_id  # nosec B101
    assert await queue.fetchval("SELECT count(*) FROM task_leases WHERE lease_id = 'orphan'") == 0  # nosec B101


@pytest.mark.parametrize("queue", BACKENDS, indirect=True)
async def test_cancelled_retry_stays_cancelled_during_next_dequeue(queue):
    task_id = await queue.enqueue(Task(handler="record", retry_delay=0))
    claim = await queue.dequeue_atomic("default", "worker")
    assert await queue.nack(task_id, "retry", lease_id=claim.lease_id)  # nosec B101
    scheduler = Scheduler(queue.config)
    scheduler.backend = queue
    scheduler._started = True
    assert await scheduler.cancel_task(task_id, "cancelled during backoff")  # nosec B101
    assert await queue.nack(task_id, "late", lease_id=claim.lease_id) is False  # nosec B101
    assert await queue.dequeue_atomic("default", "replacement") is None  # nosec B101
    assert (await queue.get_task(task_id)).status == TaskStatus.CANCELLED  # nosec B101


@pytest.mark.parametrize("queue", ["sqlite"], indirect=True)
async def test_sqlite_named_lease_from_legacy_create_path_can_finish(queue):
    task_id = await queue.enqueue(Task(handler="record"))
    await queue.execute("UPDATE tasks SET status = 'running' WHERE id = ?", task_id)
    until = datetime.now(timezone.utc) + timedelta(minutes=2)
    assert await queue.create_lease("legacy-lease", task_id, "worker", until)  # nosec B101
    assert await queue.nack(task_id, "unproven", retry=False, worker_id="worker") is False  # nosec B101
    assert await queue.renew_lease(task_id, "legacy-lease")  # nosec B101
    assert await queue.nack(task_id, "terminal", retry=False, lease_id="legacy-lease", worker_id="worker")  # nosec B101
    assert (await queue.get_task(task_id)).status == TaskStatus.FAILED  # nosec B101


@pytest.mark.parametrize("queue", ["sqlite"], indirect=True)
async def test_sqlite_lease_survives_failure_to_publish_outcome(queue):
    task_id = await queue.enqueue(Task(handler="record"))
    claim = await queue.dequeue_atomic("default", "worker")
    await queue.execute("""
        CREATE TRIGGER reject_outcome BEFORE UPDATE OF status ON tasks
        BEGIN SELECT RAISE(ABORT, 'outcome interrupted'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="outcome interrupted"):
        await queue.ack(task_id, "uncommitted", lease_id=claim.lease_id)
    assert await queue.renew_lease(task_id, claim.lease_id)  # nosec B101
    await queue.execute("DROP TRIGGER reject_outcome")
    assert await queue.ack(task_id, "valid", lease_id=claim.lease_id)  # nosec B101
