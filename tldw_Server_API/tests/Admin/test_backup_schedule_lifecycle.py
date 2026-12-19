"""Exercise real backup schedule startup, worker dispatch and timer reconciliation."""

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import asyncpg
import pytest
from apscheduler.events import EVENT_JOB_ADDED, EVENT_JOB_MODIFIED, EVENT_JOB_REMOVED
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from tldw_Server_API.app.api.v1.endpoints.admin.admin_data_ops import _get_backup_schedules_repo
from tldw_Server_API.app.core.Admin_Backups.backup_schedule_jobs import build_backup_schedule_job_payload
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute
from tldw_Server_API.app.core.AuthNZ.repos.backup_schedules_repo import AuthnzBackupSchedulesRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services.admin_backup_jobs_worker import handle_backup_schedule_job
from tldw_Server_API.app.services.admin_backup_scheduler import _AdminBackupScheduler

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_schema_requires_resolved_sqlite_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unresolved path must never reach the driver as a filename."""
    instance = database.DatabasePool()

    def unexpected_open(*args: object, **kwargs: object) -> None:
        pytest.fail("SQLite was opened before the database path was resolved")

    monkeypatch.setattr(aiosqlite, "connect", unexpected_open)
    with pytest.raises(database.DatabaseError, match="SQLite database path"):
        await instance._create_sqlite_schema()


@pytest.fixture(params=["sqlite", "postgres"])
async def pool(request, tmp_path):
    """Use a private file or the repository-provisioned PostgreSQL database."""
    url = (
        request.getfixturevalue("pg_temp_db")["dsn"]
        if request.param == "postgres"
        else f"sqlite:///{tmp_path / 'backup.sqlite'}"
    )
    instance = database.DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=url))
    try:
        yield instance
    finally:
        await instance.close()


@pytest.fixture
def schema_writes(monkeypatch):
    """Capture DDL and permission writes at the real driver boundary."""
    writes = []

    def instrument(driver):
        original = driver.execute

        def observe(self, sql, *args, **kwargs):
            normalized = " ".join(str(sql).upper().split())
            if normalized.startswith(("CREATE ", "ALTER ", "DROP ", "INSERT INTO PERMISSIONS")):
                writes.append(normalized)
            return original(self, sql, *args, **kwargs)

        monkeypatch.setattr(driver, "execute", observe)

    instrument(aiosqlite.Connection)
    instrument(database._GuardedAsyncpgConnection)
    return writes


async def test_schedule_bootstrap_and_repeated_list_and_worker_use(pool, schema_writes, monkeypatch):
    await asyncio.gather(*(pool.initialize() for _ in range(5)))
    repo = AuthnzBackupSchedulesRepo(pool)
    due = datetime.now(timezone.utc).replace(microsecond=0)
    row = await repo.create_schedule(
        dataset="authnz", target_user_id=None, frequency="daily", time_of_day="02:00", timezone="UTC",
        anchor_day_of_week=None, anchor_day_of_month=None, retention_count=2,
        created_by_user_id=None, updated_by_user_id=None, next_run_at=due.isoformat(),
    )
    run = await repo.claim_run_slot(
        schedule_id=row["id"], scheduled_for=due.isoformat(), run_slot_key="first", enqueued_at=due.isoformat(),
    )
    payload = build_backup_schedule_job_payload(
        schedule_id=row["id"], run_id=run["id"], scheduled_for=due, dataset="authnz",
        target_user_id=None, retention_count=2,
    )
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    await asyncio.gather(*(AuthnzBackupSchedulesRepo(pool).ensure_execution_schema() for _ in range(5)))
    assert sum("CREATE TABLE IF NOT EXISTS BACKUP_SCHEDULE_RUN_STATE " in sql for sql in schema_writes) == 1
    schema_writes.clear()

    async def list_schedules():
        reader = await _get_backup_schedules_repo(pool)
        _, total = await reader.list_schedules(limit=20, offset=0)
        return total

    async def execute():
        result = await handle_backup_schedule_job(
            {"id": "job", "payload": payload},
            create_backup_snapshot_fn=lambda **_: SimpleNamespace(filename="archive.db"),
        )
        return result["backup_id"]

    for _ in range(2):
        results = await asyncio.gather(list_schedules(), execute(), execute(), list_schedules())
        assert results == [1, "archive.db", "archive.db", 1]
    assert not schema_writes


async def test_required_schedule_schema_failure_is_retryable(pool, monkeypatch):
    pg = pool.settings.DATABASE_URL.startswith("postgres")
    driver = database._GuardedAsyncpgConnection if pg else aiosqlite.Connection
    original = driver.execute
    error = asyncpg.PostgresError if pg else sqlite3.OperationalError

    def reject_schedule(self, sql, *args, **kwargs):
        if "backup_schedules" in str(sql).lower():
            raise error("simulated schedule bootstrap failure")
        return original(self, sql, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(driver, "execute", reject_schedule)
        with pytest.raises(database.DatabaseError):
            await pool.initialize()
    await pool.initialize()
    assert await AuthnzBackupSchedulesRepo(pool).list_schedules(limit=1, offset=0) == ([], 0)


async def _seed_timers(pool: database.DatabasePool, due: datetime, indices: range) -> None:
    """Assign known ordered IDs to test changes between page boundaries."""
    stamp = due if pool.pool else due.isoformat()
    async with pool.transaction() as conn:
        sql = (
            "INSERT INTO backup_schedules (id, target_scope_key, created_at, updated_at, next_run_at,"
            " dataset, frequency, time_of_day, timezone, retention_count) "
            "VALUES (?, ?, ?, ?, ?, 'authnz', 'daily', '02:00', 'UTC', 3)"
        )
        for index in indices:
            await execute(conn, bool(pool.pool), sql, (f"s{index:03}", f"target{index}", stamp, stamp, stamp))


async def test_rescan_pages_only_active_timer_fields_and_preserves_unchanged_jobs(pool, monkeypatch):
    await pool.initialize()
    repo = AuthnzBackupSchedulesRepo(pool)
    await repo.ensure_schema()
    due = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=2)
    await _seed_timers(pool, due, range(410))
    aps = AsyncIOScheduler(timezone="UTC")
    scheduler = _AdminBackupScheduler(repo=repo)
    scheduler._aps = aps
    scheduler._started = True
    events = []
    aps.add_listener(events.append, EVENT_JOB_ADDED | EVENT_JOB_REMOVED | EVENT_JOB_MODIFIED)
    aps.start(paused=True)
    try:
        await scheduler._load_all()
        assert len(aps.get_jobs()) == 410
        events.clear()
        queries = []
        fetchall = pool.fetchall

        async def record_query(sql, *args, **kwargs):
            queries.append(sql)
            return await fetchall(sql, *args, **kwargs)

        async def unexpected_count(*args, **kwargs):
            pytest.fail("Rescanning timers should not request a total")

        with monkeypatch.context() as observation:
            observation.setattr(pool, "fetchall", record_query)
            observation.setattr(pool, "fetchval", unexpected_count)
            await scheduler._rescan_once()
        assert events == []
        assert len(queries) == 3
        for query in queries:
            sql = " ".join(query.lower().split())
            assert "offset" not in sql and "select id, next_run_at from backup_schedules" in sql

        await repo.pause_schedule("s002", updated_by_user_id=1)
        await repo.delete_schedule("s202", deleted_at=due.isoformat())
        await repo.update_schedule("s201", next_run_at=(due + timedelta(hours=1)).isoformat())
        await scheduler._rescan_once()
        assert sorted(event.job_id for event in events) == ["s002", "s201", "s202"]
        assert aps.get_job("s201").next_run_time == due + timedelta(hours=1)
    finally:
        aps.shutdown(wait=False)


async def test_failed_receipt_bootstrap_retries_and_pool_reopen_resets_readiness(pool, monkeypatch, schema_writes):
    await pool.initialize()
    driver = database._GuardedAsyncpgConnection if pool.pool else aiosqlite.Connection
    original = driver.execute
    error = asyncpg.PostgresError if pool.pool else sqlite3.OperationalError

    def reject_receipt(self, sql, *args, **kwargs):
        if "CREATE TABLE IF NOT EXISTS backup_schedule_run_state" in str(sql):
            raise error("simulated receipt setup failure")
        return original(self, sql, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(driver, "execute", reject_receipt)
        with pytest.raises(TransactionError):
            await pool.ensure_backup_execution_schema()
    await pool.ensure_backup_execution_schema()
    await pool.close()
    await pool.initialize()
    await pool.ensure_backup_execution_schema()
    assert sum("CREATE TABLE IF NOT EXISTS BACKUP_SCHEDULE_RUN_STATE " in sql for sql in schema_writes) == 2


async def test_interrupted_page_preserves_unvisited_timers_and_concurrent_edits_reconcile(pool, monkeypatch):
    await pool.initialize()
    repo = AuthnzBackupSchedulesRepo(pool)
    due = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=2)
    await _seed_timers(pool, due, range(4))
    scheduler = _AdminBackupScheduler(repo=repo)
    aps = AsyncIOScheduler(timezone="UTC")
    scheduler._aps = aps
    scheduler._started = True
    aps.start(paused=True)
    pages = repo.iter_active_timers
    first_page = asyncio.Event()
    resume = asyncio.Event()

    async def interrupted():
        async for item in pages(page_size=2):
            yield item
            raise RuntimeError("page unavailable")

    async def wait_between_pages():
        async for item in pages(page_size=2):
            yield item
            if item["id"] == "s001":
                first_page.set()
                await resume.wait()

    try:
        await scheduler._load_all()
        with monkeypatch.context() as fault:
            fault.setattr(repo, "iter_active_timers", interrupted)
            with pytest.raises(RuntimeError, match="page unavailable"):
                await scheduler._rescan_once()
        assert {j.id for j in aps.get_jobs()} == {"s000", "s001", "s002", "s003"}
        with monkeypatch.context() as control:
            control.setattr(repo, "iter_active_timers", wait_between_pages)
            scan = asyncio.create_task(scheduler._rescan_once())
            try:
                await asyncio.wait_for(first_page.wait(), timeout=5)
                await repo.pause_schedule("s000", updated_by_user_id=1)
                await repo.delete_schedule("s001", deleted_at=due.isoformat())
                await repo.update_schedule("s002", next_run_at=(due + timedelta(hours=1)).isoformat())
                await _seed_timers(pool, due, range(4, 5))
                pause = asyncio.create_task(scheduler.reconcile_schedule(schedule_id="s000"))
                delete = asyncio.create_task(scheduler.unschedule_schedule(schedule_id="s001"))
            finally:
                resume.set()
                await scan
            await asyncio.gather(pause, delete)
        assert {j.id for j in aps.get_jobs()} == {"s002", "s003", "s004"}
        assert aps.get_job("s002").next_run_time == due + timedelta(hours=1)
        assert aps.get_job("s003").next_run_time == due
    finally:
        aps.shutdown(wait=False)


async def test_independent_starting_pools_can_share_a_new_schedule_database(pool):
    peer = database.DatabasePool(pool.settings)
    try:
        await asyncio.gather(pool.initialize(), peer.initialize())
        await _seed_timers(pool, datetime.now(timezone.utc), range(1))
        reader = AuthnzBackupSchedulesRepo(peer)
        assert [row["id"] async for row in reader.iter_active_timers()] == ["s000"]
    finally:
        await peer.close()
