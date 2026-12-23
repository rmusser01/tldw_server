"""Owner checks across buffered, persisted and batched task submissions."""

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.Scheduler.authorization import AuthContext, TaskAuthorizer
from tldw_Server_API.app.core.Scheduler.base import Task
from tldw_Server_API.app.core.Scheduler.base.registry import TaskRegistry
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler


@pytest_asyncio.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def queue(request, tmp_path):
    """Use a private registry and isolated database without running workers."""
    url = f"sqlite:///{tmp_path / 'tasks.db'}"
    if request.param == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
    scheduler = Scheduler(
        SchedulerConfig(
            database_url=url,
            base_path=tmp_path,
            write_buffer_flush_interval=60,
        )
    )
    scheduler.registry = TaskRegistry()
    scheduler.authorizer = TaskAuthorizer()

    @scheduler.registry.task(name="fixture.owner")
    async def handle(payload):
        return payload

    await scheduler.start(start_workers=False)
    try:
        yield scheduler
    finally:
        await scheduler.stop()


def submission(owner: str) -> dict:
    """Build otherwise identical submissions for two independent owners."""
    return {"handler": "fixture.owner", "metadata": {"user_id": owner}, "idempotency_key": "repeat"}


@pytest.mark.asyncio
async def test_buffer_and_persistence_dedupe_per_owner(queue):
    if queue.config.is_postgresql:
        await queue.backend.create_schema()  # Simulate a second producer starting.
    first = await queue.submit(**submission("a"))
    assert await queue.submit(**submission("a")) == first
    second = await queue.submit(**submission("b"))
    assert first != second
    await queue.write_buffer.flush()
    assert await queue.submit(**submission("a")) == first
    assert await queue.submit(**submission("b")) == second
    with pytest.raises(PermissionError):
        await queue.cancel_task(second, auth_context=AuthContext(user_id="a"))


@pytest.mark.asyncio
async def test_batch_isolates_same_key(queue):
    first, second, retry = await queue.submit_batch([submission(x) for x in ("a", "b", "a")])
    assert first == retry and first != second


@pytest.mark.asyncio
async def test_legacy_key_only_reused_by_owner(queue):
    task = Task(payload={}, **submission("a"))
    await queue.backend.enqueue(task)
    assert await queue.submit(**submission("a")) == task.id
    assert await queue.submit(**submission("b")) != task.id


@pytest.mark.asyncio
async def test_authenticated_batch_cannot_claim_another_owner(queue):
    with pytest.raises(PermissionError):
        await queue.submit_batch([submission("a"), submission("b")], auth_context=AuthContext(user_id="a"))
    assert await queue.backend.get_queue_size("default") == 0


def test_missing_user_is_not_ownership():
    allowed, _ = TaskAuthorizer().can_cancel_task(None, AuthContext(api_key="fixture"))
    assert not allowed


@pytest.mark.asyncio
async def test_blank_key_does_not_create_a_global_unique_value(queue):
    row = submission("a")
    row["idempotency_key"] = ""
    task_id = await queue.submit(**row)
    await queue.write_buffer.flush()
    assert (await queue.get_task(task_id)).idempotency_key is None


@pytest.mark.asyncio
async def test_legacy_buffer_conflict_never_returns_another_owner(queue):
    # Model an old pending task that still holds the same raw key for "b".
    foreign = Task(payload={}, **submission("b"))
    await queue.write_buffer.add(foreign)
    task_id = await queue.submit(**submission("a"))
    assert task_id != foreign.id
    await queue.write_buffer.flush()
    assert await queue.submit(**submission("a")) == task_id
    assert await queue.submit(**submission("b")) == foreign.id
