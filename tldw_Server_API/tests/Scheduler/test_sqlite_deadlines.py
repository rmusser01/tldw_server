"""Exercise Scheduler time predicates with both historical and application-written rows."""

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.Scheduler.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.Scheduler.base import Task
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def queue(tmp_path):
    backend = SQLiteBackend(SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'tasks.db'}", base_path=tmp_path))
    await backend.connect()
    try:
        yield backend
    finally:
        await backend.disconnect()


def historical_times():
    now = datetime.now(timezone.utc)
    past, future = now - timedelta(minutes=2), now + timedelta(minutes=2)
    # At least one of these two local clocks lies on the other side of UTC midnight.
    return (
        (past.replace(tzinfo=None).isoformat(" "), future.replace(tzinfo=None).isoformat(" ")),
        (past.isoformat().replace("+00:00", "Z"), future.isoformat().replace("+00:00", "Z")),
        (
            past.astimezone(timezone(timedelta(hours=14))).isoformat(),
            future.astimezone(timezone(-timedelta(hours=12))).isoformat(),
        ),
    )


async def test_readiness_and_dequeue_compare_persisted_instants(queue):
    ready = set()
    for i, (past, future) in enumerate(historical_times()):
        for name, scheduled, expires in (("due", past, future), ("future", future, None), ("expired", past, past)):
            task_id = await queue.enqueue(Task(id=f"{name}-{i}", handler="record"))
            await queue.execute(
                "UPDATE tasks SET scheduled_at = ?, expires_at = ? WHERE id = ?", scheduled, expires, task_id
            )
            if name == "due":
                ready.add(task_id)
    assert set(await queue.get_ready_tasks("default")) == ready  # nosec B101
    claimed = set()
    while task := await queue.dequeue_atomic("default", "worker"):
        claimed.add(task.id)
    assert claimed == ready  # nosec B101


async def test_inspection_and_recovery_only_select_expired_lease_instants(queue):
    expired = set()
    for i, (past, future) in enumerate(historical_times()):
        for name, deadline in (("expired", past), ("future", future)):
            task_id = await queue.enqueue(Task(id=f"{name}-{i}", handler="record"))
            claim = await queue.dequeue_atomic("default", "worker")
            await queue.execute("UPDATE task_leases SET expires_at = ? WHERE lease_id = ?", deadline, claim.lease_id)
            if name == "expired":
                expired.add(task_id)
    assert {lease["task_id"] for lease in await queue.get_expired_leases()} == expired  # nosec B101
    assert await queue.reclaim_expired_leases() == len(expired)  # nosec B101
    assert set(await queue.get_ready_tasks("default")) == expired  # nosec B101
    assert await queue.reclaim_expired_leases() == 0  # nosec B101


async def test_immediate_retry_uses_application_written_fractional_timestamp(queue):
    task_id = await queue.enqueue(Task(handler="record", retry_delay=0))
    claim = await queue.dequeue_atomic("default", "worker")
    assert await queue.nack(task_id, "try again", lease_id=claim.lease_id)  # nosec B101
    assert await queue.get_ready_tasks() == [task_id]  # nosec B101
    assert (await queue.dequeue_atomic("default", "next")).id == task_id  # nosec B101


async def test_reopen_preserves_legacy_rows_and_indexes_instant_lookups(queue):
    task_id = await queue.enqueue(Task(handler="historical"))
    claim = await queue.dequeue_atomic("default", "original")
    due = (datetime.now(timezone.utc) - timedelta(minutes=3)).isoformat(" ")
    await queue.execute("UPDATE task_leases SET expires_at = ? WHERE lease_id = ?", due, claim.lease_id)
    # Reopen a populated database with only the old text indexes.
    await queue.execute("DROP INDEX IF EXISTS idx_scheduler_lease_expiry_instant")
    await queue.execute("DROP INDEX IF EXISTS idx_scheduler_scheduled_instant")
    await queue.execute("CREATE INDEX IF NOT EXISTS idx_lease_expiry ON task_leases(expires_at)")
    await queue.execute("CREATE INDEX IF NOT EXISTS idx_scheduled ON tasks(scheduled_at) WHERE status = 'queued'")
    await queue.disconnect()
    await queue.connect()
    assert [row["task_id"] for row in await queue.get_expired_leases()] == [task_id]  # nosec B101
    assert await queue.reclaim_expired_leases() == 1  # nosec B101
    assert (await queue.dequeue_atomic("default", "replacement")).id == task_id  # nosec B101
    plans = await queue.fetch(
        """EXPLAIN QUERY PLAN SELECT lease_id FROM task_leases
        WHERE (julianday(expires_at) <= julianday(?1) OR julianday(expires_at) IS NULL)
          AND scheduler_utc(expires_at) <= ?1""",
        due,
    )
    assert any("SEARCH" in step["detail"] and "INDEX" in step["detail"] for step in plans), plans  # nosec B101


@pytest.mark.parametrize("instant", ["2026-07-01T00:00:00.123456+00:00", "2026-06-30T23:59:59.999999+00:00"])
async def test_adjacent_microseconds_remain_ordered_at_the_cutoff(queue, monkeypatch, instant):
    import tldw_Server_API.app.core.Scheduler.backends.sqlite_backend as sqlite_backend

    now = datetime.fromisoformat(instant)

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(sqlite_backend, "datetime", FrozenClock)
    earlier = (now - timedelta(microseconds=1)).astimezone(timezone(timedelta(hours=5, minutes=45)))
    later = (now + timedelta(microseconds=1)).astimezone(timezone(-timedelta(hours=8)))
    for name, deadline in (("past", earlier), ("equal", now), ("future", later)):
        await queue.enqueue(Task(id=f"lease-{name}", handler="test", queue_name="leased"))
        claim = await queue.dequeue_atomic("leased", "crashed")
        await queue.execute(
            "UPDATE task_leases SET expires_at = ? WHERE lease_id = ?", deadline.isoformat(" "), claim.lease_id
        )
        await queue.enqueue(Task(id=f"due-{name}", handler="test", scheduled_at=deadline))
        await queue.enqueue(Task(id=f"expires-{name}", handler="test", expires_at=deadline))
    expected = {"due-past", "due-equal", "expires-future"}
    assert set(await queue.get_ready_tasks("default")) == expected  # nosec B101
    actual = set()
    while claimed := await queue.dequeue_atomic("default", "worker"):
        actual.add(claimed.id)
    assert actual == expected  # nosec B101
    expired = {"lease-past", "lease-equal"}
    assert {r["task_id"] for r in await queue.get_expired_leases()} == expired  # nosec B101
    assert await queue.reclaim_expired_leases() == 2  # nosec B101
    assert set(await queue.get_ready_tasks("leased")) == expired  # nosec B101
    assert await queue.reclaim_expired_leases() == 0  # nosec B101
