"""Reconcile paused native APS timers against owner-scoped durable schedule stores."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.services.reminders_scheduler import _RemindersScheduler
from tldw_Server_API.app.services.workflows_scheduler import _WFRecurringScheduler

pytestmark = pytest.mark.asyncio


def outage(*args, **kwargs):
    raise DatabaseError("owner store unavailable")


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
