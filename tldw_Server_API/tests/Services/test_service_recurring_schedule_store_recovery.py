"""Reconcile paused native APS timers against owner-scoped durable schedule stores."""

import asyncio
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.schedulers.base import STATE_PAUSED

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend, SQLiteConnectionPool
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.services import _scheduler_common
from tldw_Server_API.app.services.reminders_scheduler import _RemindersScheduler
from tldw_Server_API.app.services.workflows_scheduler import _WFRecurringScheduler

pytestmark = pytest.mark.asyncio


def outage(*args, **kwargs):
    raise DatabaseError("owner store unavailable")


@pytest.fixture(autouse=True)
def clear_user_enumeration_cache():
    _scheduler_common.reset_enumeration_cache()
    yield
    _scheduler_common.reset_enumeration_cache()


@pytest.fixture
def private_stores(tmp_path, monkeypatch):
    base = tmp_path / "users"
    base.mkdir()
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base))
    monkeypatch.setitem(settings, "USER_DB_BASE_DIR", str(base))
    monkeypatch.setitem(settings, "SINGLE_USER_FIXED_ID", 11)
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", lambda: 11)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_DATABASE_URL", raising=False)
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    return base


@asynccontextmanager
async def paused_timers(scheduler):
    scheduler._aps = AsyncIOScheduler(timezone="UTC")
    scheduler._aps.start(paused=True)
    try:
        yield
    finally:
        scheduler._aps.shutdown(wait=False)


def seed_workflow(store, sid, owner, *, acp=False):
    store.create_schedule(
        id=sid, tenant_id="team", user_id=str(owner), workflow_id=None, name=sid,
        cron="5 * * * *", timezone="UTC", inputs={},
        acp_config_json='{"prompt":"fixture"}' if acp else None,
    )
    return sid


@pytest.mark.parametrize("service", ["workflow", "reminder"])
async def test_store_outage_retains_only_unknown_timers_and_recovery_applies_edits(private_stores, monkeypatch, service):
    workflow = service == "workflow"
    scheduler = _WFRecurringScheduler() if workflow else _RemindersScheduler()
    stores = {owner: scheduler._get_db(owner) for owner in (11, 22)}

    def seed(owner, name):
        if workflow:
            return seed_workflow(stores[owner], name, owner, acp=name == "keep-22")
        return stores[owner].create_reminder_task(title=name, body="fixture", schedule_kind="recurring",
                                                 run_at=None, cron="5 * * * *", timezone="UTC", enabled=True)

    def disable(owner, sid):
        if workflow:
            stores[owner].update_schedule(sid, {"enabled": False})
        else:
            stores[owner].update_reminder_task(sid, {"enabled": False})

    keep = {owner: seed(owner, f"keep-{owner}") for owner in stores}
    remove = {owner: seed(owner, f"remove-{owner}") for owner in stores}
    async with paused_timers(scheduler):
        await scheduler._load_all()
        original = scheduler._aps.get_job(keep[22])
        due_at = original.next_run_time
        assert len(scheduler._aps.get_jobs()) == 4  # nosec B101
        for owner, sid in remove.items():
            disable(owner, sid)
        with monkeypatch.context() as failing:
            if workflow:
                listing = scheduler._list_registered_schedules

                def read(owner):
                    if owner == 22:
                        raise DatabaseError("injected store outage")
                    return listing(owner)

                failing.setattr(scheduler, "_list_registered_schedules", read)
            else:
                failing.setattr(stores[22], "list_reminder_tasks", outage)
            await scheduler._rescan_once()
            assert {job.id for job in scheduler._aps.get_jobs()} == {*keep.values(), remove[22]}  # nosec B101
            assert scheduler._aps.get_job(keep[22]) is original and original.next_run_time == due_at  # nosec B101
        await scheduler._rescan_once()
        assert {job.id for job in scheduler._aps.get_jobs()} == set(keep.values())  # nosec B101
        job = scheduler._aps.get_job(keep[22])
        assert job.args == (keep[22], 22)  # nosec B101
        assert job.func == (scheduler._run_acp_schedule if workflow else scheduler._run_task_schedule)  # nosec B101

        # A fixed owner's successful read is still authoritative if discovering
        # the other directories fails. Normal reconciliation resumes on recovery.
        for owner, sid in keep.items():
            disable(owner, sid)
        iterdir = type(private_stores).iterdir

        def directory_unavailable(path):
            if path == private_stores:
                raise OSError("inventory temporarily unreadable")
            return iterdir(path)

        with monkeypatch.context() as failing:
            _scheduler_common.reset_enumeration_cache()
            failing.setattr(type(private_stores), "iterdir", directory_unavailable)
            await scheduler._rescan_once()
            assert {job.id for job in scheduler._aps.get_jobs()} == {keep[22]}  # nosec B101
        await scheduler._rescan_once()
        assert not scheduler._aps.get_jobs()  # nosec B101


@pytest.mark.parametrize("real_postgres", [False, True], ids=["shared-routing", "postgres"])
async def test_shared_workflow_store_outage_keeps_all_execution_owners(private_stores, monkeypatch, request, real_postgres):
    if real_postgres:
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", request.getfixturevalue("pg_temp_db")["dsn"])
    scheduler = _WFRecurringScheduler()
    shared = scheduler._db
    if not real_postgres:
        # Exercise the shared-store routing branch on a real SQLite store even
        # when the optional PostgreSQL fixture cannot provision its database.
        metadata = SimpleNamespace(config=SimpleNamespace(backend_type=BackendType.POSTGRESQL))
        scheduler._db = SimpleNamespace(backend=metadata, list_all_schedules=shared.list_all_schedules,
                                        set_history=shared.set_history)
    seed_workflow(shared, "wf", 22)
    seed_workflow(shared, "acp", 33, acp=True)
    try:
        async with paused_timers(scheduler):
            await scheduler._rescan_once()
            shared.delete_schedule("wf")
            acp = scheduler._aps.get_job("acp")
            with monkeypatch.context() as failing:
                failing.setattr(scheduler._db, "list_all_schedules", outage)
                await scheduler._rescan_once()
                assert {job.id for job in scheduler._aps.get_jobs()} == {"wf", "acp"}  # nosec B101
                assert scheduler._aps.get_job("acp") is acp  # nosec B101
            await scheduler._rescan_once()
            assert [job.id for job in scheduler._aps.get_jobs()] == ["acp"]  # nosec B101
            assert acp.args == ("acp", 33) and acp.func == scheduler._run_acp_schedule  # nosec B101
    finally:
        if real_postgres:
            shared.backend.get_pool().close_all()


async def test_cold_reminder_registration_continues_past_failed_owner(private_stores, monkeypatch):
    scheduler = _RemindersScheduler()
    broken, healthy = (scheduler._get_db(uid) for uid in (11, 22))
    sid = healthy.create_reminder_task(title="retained", body="fixture", schedule_kind="recurring",
                                       run_at=None, cron="5 * * * *", timezone="UTC", enabled=True)
    monkeypatch.setattr(broken, "list_reminder_tasks", outage)
    async with paused_timers(scheduler):
        await scheduler._load_all()
        assert scheduler._aps.get_job(sid).args == (sid, 22)  # nosec B101


async def test_legacy_workflow_execution_owner_is_not_the_physical_store(private_stores, monkeypatch):
    scheduler = _WFRecurringScheduler()
    store = scheduler._get_db(22)
    sid = seed_workflow(store, "legacy-acp", 11, acp=True)
    async with paused_timers(scheduler):
        await scheduler._load_all()
        job = scheduler._aps.get_job(sid)
        assert job.args == (sid, 11)  # nosec B101
        listing = scheduler._list_registered_schedules

        def list_without_owner_22(owner):
            if owner == 22:
                raise DatabaseError("store unavailable")
            return listing(owner)

        store.delete_schedule(sid)
        with monkeypatch.context() as failing:
            failing.setattr(scheduler, "_list_registered_schedules", list_without_owner_22)
            await scheduler._rescan_once()
            assert scheduler._aps.get_job(sid) is job  # nosec B101
        await scheduler._rescan_once()
        assert scheduler._aps.get_job(sid) is None  # nosec B101


@pytest.fixture
def workflow_timer(private_stores):
    owner = 22
    path = private_stores / str(owner) / DatabasePaths.WORKFLOWS_SUBDIR / DatabasePaths.WORKFLOWS_SCHEDULER_DB_NAME
    timer = SimpleNamespace(id="workflow-22", args=("workflow-22", owner))
    timers = {timer.id: timer}

    scheduler = _WFRecurringScheduler.__new__(_WFRecurringScheduler)
    config = SimpleNamespace(backend_type=BackendType.SQLITE)
    scheduler._db = SimpleNamespace(backend=SimpleNamespace(config=config))
    scheduler._schedule_sources = {timer.id: owner}
    scheduler._aps = SimpleNamespace(
        state=STATE_PAUSED, get_jobs=lambda: list(timers.values()), remove_job=timers.pop,
    )
    return path, timer, timers, scheduler


async def test_workflow_rescan_keeps_timer_for_nonregular_store(workflow_timer):
    path, timer, timers, scheduler = workflow_timer
    path.mkdir(parents=True)
    await scheduler._rescan_once()
    assert timers.get(timer.id) is timer  # nosec B101
    assert path.is_dir()  # nosec B101

    path.rmdir()
    await scheduler._rescan_once()
    assert not timers and not path.exists()  # nosec B101


@pytest.mark.parametrize("disappears", [True, False], ids=["disappeared", "still-present"])
async def test_workflow_rescan_distinguishes_open_failure_from_disappearance(workflow_timer, monkeypatch, disappears):
    path, timer, timers, scheduler = workflow_timer
    path.parent.mkdir(parents=True)
    path.touch()
    get_connection = SQLiteConnectionPool.get_connection
    attempted = []

    def fail_open(pool):
        attempted.append(pool.db_path)
        if disappears:
            path.unlink()
            return get_connection(pool)
        raise sqlite3.OperationalError("fixture open failure")

    monkeypatch.setattr(SQLiteConnectionPool, "get_connection", fail_open)
    await scheduler._rescan_once()

    assert attempted == [path.as_uri() + "?mode=rw"]  # nosec B101
    assert path.exists() is not disappears  # nosec B101
    assert timers == ({} if disappears else {timer.id: timer})  # nosec B101


async def test_workflow_reader_preserves_database_error_from_borrower(workflow_timer, monkeypatch):
    path, timer, _, _ = workflow_timer
    path.parent.mkdir(parents=True)
    path.touch()

    @contextmanager
    def open_store(_config):
        yield SimpleNamespace(table_exists=lambda _table: True)

    monkeypatch.setattr(SQLiteBackend, "open_existing", open_store)
    failure = DatabaseError("fixture error after open")
    with pytest.raises(DatabaseError) as caught, WorkflowsSchedulerDB.open_existing_sqlite(timer.args[1]) as store:
        assert store is not None  # nosec B101
        path.unlink()
        raise failure
    assert caught.value is failure  # nosec B101


async def test_reminder_rescan_and_loop_survive_database_error_on_update(private_stores, monkeypatch):
    scheduler = _RemindersScheduler()
    stores = {owner: scheduler._get_db(owner) for owner in (11, 22)}
    recurring_id = stores[11].create_reminder_task(
        title="recurring", body="fixture", schedule_kind="recurring",
        run_at=None, cron="5 * * * *", timezone="UTC", enabled=True,
    )
    one_time_id = stores[22].create_reminder_task(
        title="one-time", body="fixture", schedule_kind="one_time",
        run_at="2099-01-01T00:00:00+00:00", cron=None, timezone="UTC", enabled=True,
    )

    with monkeypatch.context() as failing:
        failing.setattr(stores[11], "update_reminder_task", outage)
        failing.setattr(stores[22], "update_reminder_task", outage)
        async with paused_timers(scheduler):
            await scheduler._rescan_once()
            assert {job.id for job in scheduler._aps.get_jobs()} == {recurring_id, one_time_id}  # nosec B101
            assert scheduler._aps.get_job(recurring_id).args == (recurring_id, 11)  # nosec B101
            assert scheduler._aps.get_job(one_time_id).args == (one_time_id, 22)  # nosec B101

    loop_scheduler = _RemindersScheduler()
    real_sleep = asyncio.sleep
    survived = asyncio.Event()
    stop_gate = asyncio.Event()
    rescan_calls = 0

    async def fast_rescan_sleep(delay, *args, **kwargs):
        if delay >= 30:
            if rescan_calls >= 2:
                await stop_gate.wait()
            await real_sleep(0)
            return None
        return await real_sleep(delay, *args, **kwargs)

    async def flaky_rescan_once():
        nonlocal rescan_calls
        rescan_calls += 1
        if rescan_calls == 1:
            raise DatabaseError("transient rescan failure")
        survived.set()

    monkeypatch.setattr(asyncio, "sleep", fast_rescan_sleep)
    monkeypatch.setattr(loop_scheduler, "_rescan_once", flaky_rescan_once)
    await loop_scheduler.start()
    try:
        await asyncio.wait_for(survived.wait(), timeout=5.0)
        assert rescan_calls == 2  # nosec B101
        assert loop_scheduler._rescan_task is not None and not loop_scheduler._rescan_task.done()  # nosec B101
    finally:
        stop_gate.set()
        await loop_scheduler.stop()


async def test_user_enumeration_with_status_detects_partial_stat_error_without_caching(private_stores, monkeypatch):
    (private_stores / "11").mkdir()
    blocked_dir = private_stores / "22"
    blocked_dir.mkdir()
    real_stat = Path.stat

    def failing_stat(self, *args, **kwargs):
        if self == blocked_dir:
            raise PermissionError("directory stat unavailable")
        return real_stat(self, *args, **kwargs)

    with monkeypatch.context() as failing:
        failing.setattr(Path, "stat", failing_stat)
        owners, complete = _scheduler_common.enumerate_user_ids_with_status_cached(private_stores)
        assert owners == [11]  # nosec B101
        assert complete is False  # nosec B101
        assert str(private_stores.resolve()) not in _scheduler_common._enumeration_cache  # nosec B101

    owners, complete = _scheduler_common.enumerate_user_ids_with_status_cached(private_stores)
    assert owners == [11, 22]  # nosec B101
    assert complete is True  # nosec B101
    assert str(private_stores.resolve()) in _scheduler_common._enumeration_cache  # nosec B101
