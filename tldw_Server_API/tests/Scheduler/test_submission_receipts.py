"""Canonical submission receipts on a shared backend, including independent SQL Scheduler instances."""

import asyncio
from contextlib import AsyncExitStack

import pytest

from tldw_Server_API.app.core.Scheduler.authorization import AuthContext
from tldw_Server_API.app.core.Scheduler.base import Task, TaskStatus
from tldw_Server_API.app.core.Scheduler.base.registry import get_registry
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.core.worker_pool import Worker
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler

pytestmark = pytest.mark.asyncio


SQL_BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]


@pytest.fixture
async def schedulers(request, tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'tasks.db'}"
    if request.param == "postgres_owner":
        # The normal startup connection must be able to migrate its own tables without superuser rights.
        cfg = request.getfixturevalue("pg_restricted_backend").config
        monkeypatch.setenv("PGPASSWORD", cfg.pg_password)
        url = f"postgresql://{cfg.pg_user}@{cfg.pg_host}:{cfg.pg_port}/{cfg.pg_database}"
    elif request.param == "memory":
        url = "memory://"
    elif request.param == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
    config = SchedulerConfig(database_url=url, base_path=tmp_path, write_buffer_flush_interval=60)
    async with AsyncExitStack() as stack:
        instances = []
        for _ in range(1 if config.is_memory else 2):
            scheduler = Scheduler(config)
            await scheduler.start(start_workers=False)
            stack.push_async_callback(scheduler.stop)
            instances.append(scheduler)
        yield instances[0], instances[-1]


@pytest.mark.parametrize("schedulers", ["memory", *SQL_BACKENDS], indirect=True)
@pytest.mark.parametrize("modes", [("single", "single"), ("single", "batch"), ("batch", "batch")])
async def test_concurrent_receipts_execute_once_and_resolve_dependents(schedulers, monkeypatch, modes):
    first, second = schedulers
    seen = []

    @get_registry().task(name="receipts.execute")
    async def handle(payload):
        seen.append(payload)
        return payload

    # Release the two real misses together, after both instances observed the key absent.
    missing = asyncio.Event()
    arrivals = 0

    def synchronize_read(read):
        async def lookup(key, *args, **kwargs):
            nonlocal arrivals
            found = await read(key, *args, **kwargs)
            if key == "shared" and found is None:
                arrivals += 1
                if arrivals == 2:
                    missing.set()
                await asyncio.wait_for(missing.wait(), 5)
            return found

        return lookup

    for instance in set(schedulers):
        backend = instance.backend
        monkeypatch.setattr(
            backend, "get_task_by_idempotency_key", synchronize_read(backend.get_task_by_idempotency_key)
        )

    spec = {
        "handler": "receipts.execute",
        "payload": "parent",
        "idempotency_key": "shared",
        "metadata": {"user_id": "a"},
    }

    async def enqueue(scheduler, mode):
        if mode == "single":
            return [await scheduler.submit(**spec)]
        return await scheduler.submit_batch([spec, spec])

    left, right = await asyncio.gather(enqueue(first, modes[0]), enqueue(second, modes[1]))
    [canonical] = set(left + right)
    assert (await second.get_task(canonical)).status == TaskStatus.QUEUED  # nosec B101
    child = await second.submit(**{**spec, "payload": "child", "idempotency_key": "child"}, depends_on=[canonical])
    worker = Worker("receipts-worker", first.backend, first.registry, first.config)
    for expected in (canonical, child):
        claimed = await first.backend.dequeue_atomic("default", worker.worker_id)
        assert claimed.id == expected  # nosec B101
        assert await worker._process_task(claimed)  # nosec B101
    assert seen == ["parent", "child"]  # nosec B101
    assert await first.backend.dequeue_atomic("default", worker.worker_id) is None  # nosec B101


@pytest.mark.parametrize("schedulers", ["memory", *SQL_BACKENDS], indirect=True)
async def test_ordered_mixed_batch_preserves_historical_ids_and_owner(schedulers):
    first, second = schedulers

    @get_registry().task(name="receipts.mixed")
    async def handle(payload):
        return payload

    def spec(key, owner):
        return {"idempotency_key": key, "handler": "receipts.mixed", "metadata": {"user_id": owner}}

    await first.backend.enqueue(Task(id="historical-id", **spec("old", "a")))
    ids = await second.submit_batch(
        [
            spec("old", "a"),
            spec("new", "b"),
            spec(None, "a"),
            spec("new", "a"),
            spec("old", "b"),
            spec("new", "b"),
            spec("old", "a"),
        ]
    )
    assert ids[0] == ids[6] == "historical-id"  # nosec B101
    assert ids[1] == ids[5]  # nosec B101
    assert len(set(ids)) == 5  # nosec B101
    assert [(await first.get_task(i)).metadata["user_id"] for i in ids] == ["a", "b", "a", "a", "b", "b", "a"]  # nosec B101
    for i, key, owner in ((1, "new", "b"), (3, "new", "a"), (4, "old", "b")):
        assert await first.submit(**spec(key, owner), auth_context=AuthContext(user_id=owner)) == ids[i]  # nosec B101
    with pytest.raises(PermissionError):
        await second.submit(**spec("old", "a"), auth_context=AuthContext(user_id="b"))


@pytest.mark.parametrize(
    "schedulers", ["sqlite", pytest.param("postgres_owner", marks=pytest.mark.postgres)], indirect=True
)
async def test_migrate_existing_global_key_without_rewriting_rows(schedulers):
    first, second = schedulers
    backend = first.backend

    # Reconstruct the previous unique constraint before inserting historical IDs and raw keys.
    await backend.execute("DROP INDEX idx_task_owner_key")
    if first.config.is_sqlite:
        await backend.execute("ALTER TABLE tasks DROP COLUMN idempotency_owner")
        await backend.execute(
            "CREATE UNIQUE INDEX idx_idempotency ON tasks(idempotency_key) WHERE idempotency_key IS NOT NULL"
        )
        await backend.execute("DELETE FROM schema_version WHERE version = 2")
    else:
        await backend.execute("ALTER TABLE tasks ADD CONSTRAINT tasks_idempotency_key_key UNIQUE(idempotency_key)")
        await backend.execute("DELETE FROM schema_version WHERE version = 3")

    await backend.execute("""
        INSERT INTO tasks (id, handler, queue_name, idempotency_key, metadata) VALUES
            ('old-owner-id', 'receipts.upgrade', 'default', 'raw-existing', '{"user_id":"a"}'),
            ('old-unowned-id', 'receipts.upgrade', 'default', 'raw-unowned', '{}')
    """)
    await asyncio.gather(first.backend.create_schema(), second.backend.create_schema())

    @get_registry().task(name="receipts.upgrade")
    async def handle(payload):
        return payload

    async def submit(key, owner):
        return await second.submit("receipts.upgrade", idempotency_key=key, metadata={"user_id": owner})

    assert await backend.get_task_by_idempotency_key("raw-existing") == "old-owner-id"  # nosec B101
    assert await submit("raw-existing", "a") == "old-owner-id"  # nosec B101
    other_owner = await submit("raw-existing", "b")
    assert other_owner != "old-owner-id"  # nosec B101
    assert await backend.get_task_by_idempotency_key("raw-existing") is None  # nosec B101
    assert await backend.get_task_by_idempotency_key("raw-existing", "b") == other_owner  # nosec B101
    assert await backend.get_task_by_idempotency_key("raw-unowned", "") == "old-unowned-id"  # nosec B101
    assert await submit("raw-unowned", "a") != "old-unowned-id"  # nosec B101
    assert (await backend.get_task("old-owner-id")).idempotency_key == "raw-existing"  # nosec B101
    assert (await backend.get_task("old-unowned-id")).idempotency_key == "raw-unowned"  # nosec B101


@pytest.mark.parametrize("schedulers", [pytest.param("postgres", marks=pytest.mark.postgres)], indirect=True)
async def test_concurrent_reversed_batches_preserve_both_input_orders(schedulers):
    first, second = schedulers

    @get_registry().task(name="receipts.order")
    async def handle(payload):
        return payload

    def spec(key):
        return {"handler": "receipts.order", "idempotency_key": key, "metadata": {"user_id": "a"}}

    async with first.backend.pool.acquire() as control:
        # Pause transactions after their first insertion. With a common acquisition
        # order the second writer waits on the first writer's unique index entry.
        await control.execute("""
            CREATE FUNCTION pause_receipt_insert() RETURNS TRIGGER AS $$
            BEGIN
                PERFORM pg_advisory_xact_lock_shared(23024);
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql;
            CREATE TRIGGER pause_receipt_insert AFTER INSERT ON tasks
            FOR EACH ROW EXECUTE FUNCTION pause_receipt_insert();
        """)
        await control.execute("SELECT pg_advisory_lock(23024)")
        submissions = asyncio.gather(
            first.submit_batch([spec("b"), spec("a"), spec("b")]),
            second.submit_batch([spec("a"), spec("b")]),
            return_exceptions=True,
        )
        try:
            async with asyncio.timeout(10):
                while (
                    await control.fetchval("""
                    SELECT COUNT(*) FROM pg_stat_activity
                    WHERE datname = current_database() AND wait_event_type = 'Lock'
                      AND query LIKE '%INSERT INTO tasks%'
                """)
                    < 2
                ):
                    await asyncio.sleep(0.01)
        finally:
            await control.execute("SELECT pg_advisory_unlock(23024)")
            left, right = await submissions
    assert isinstance(left, list) and isinstance(right, list), (left, right)  # nosec B101
    assert left == [right[1], right[0], right[1]]  # nosec B101
    assert await first.backend.get_queue_size("default") == 2  # nosec B101
