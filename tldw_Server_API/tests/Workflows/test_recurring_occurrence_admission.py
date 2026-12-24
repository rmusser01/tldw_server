"""Recurring schedule delivery through independent native Scheduler queues."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from apscheduler.events import EVENT_JOB_EXECUTED
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from tldw_Server_API.app.core.Scheduler import Scheduler, SchedulerConfig
from tldw_Server_API.app.services import workflows_scheduler as recurring

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=("sqlite", "postgres"))
def queue_url(request, tmp_path):
    if request.param == "postgres":
        return request.getfixturevalue("pg_temp_db")["dsn"]
    return f"sqlite:///{tmp_path}/queue.db"


@pytest.fixture
def sqlite_schedule_store(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    monkeypatch.delenv("WORKFLOWS_SCHEDULER_DATABASE_URL", raising=False)
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "schedules.db"))
    # The regular SQLite factory shares pools for the same path.
    observer = WorkflowsSchedulerDB(backend=SQLiteBackend(WorkflowsSchedulerDB.resolve_config()))
    try:
        yield observer
    finally:
        observer.backend.get_pool().close_all()


@pytest.fixture
def schedule_store(queue_url, request, monkeypatch):
    """Observe committed cursor updates from a handle independent of the dispatchers."""
    from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB

    if not queue_url.startswith("postgres"):
        yield request.getfixturevalue("sqlite_schedule_store")
        return

    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", queue_url)
    observer = WorkflowsSchedulerDB()
    try:
        yield observer
    finally:
        observer.backend.get_pool().close_all()


@pytest_asyncio.fixture
async def dispatch_owners(tmp_path, monkeypatch):
    """Use the real blocked-account snapshot. Park workers before they consume the asserted tasks."""
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Scheduler.core.worker_pool import Worker
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    settings = get_settings().model_copy(
        update={"AUTH_MODE": "multi_user", "DATABASE_URL": f"sqlite:///{tmp_path / 'owners.db'}"}
    )
    pool = DatabasePool(settings)
    try:
        await pool.initialize()
        for owner in (1, 3, 47, 48, 94):
            await create_authnz_test_user(
                pool, user_id=owner, username=f"owner{owner}", email=f"owner{owner}@example.test", is_active=owner != 94
            )
    finally:
        await pool.close()

    async def wait_for_shutdown(worker):
        await worker._stop_event.wait()

    monkeypatch.setattr(Worker, "_run", wait_for_shutdown)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setattr(recurring.blocked_owners, "get_settings", lambda: settings)
    monkeypatch.setattr(recurring.blocked_owners, "_state", recurring.blocked_owners._State())
    assert await recurring.blocked_owners.owner_blocked_async(94)
    assert not await recurring.blocked_owners.owner_blocked_async(47)


@pytest.mark.usefixtures("dispatch_owners")
@pytest.mark.parametrize("kind,queue", [("workflow", "workflows"), ("watchlist", "watchlists"), ("acp", "acp")])
async def test_replica_handoff_persists_one_task_per_owner_and_utc_slot(
    tmp_path,
    monkeypatch,
    queue_url,
    kind,
    queue,
    sqlite_schedule_store,
):
    tenant = "tenant-work"
    slot = datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc)
    services = [recurring._WFRecurringScheduler() for _ in range(2)]
    cores = []
    try:
        for service in services:
            core = Scheduler(SchedulerConfig(database_url=queue_url, base_path=tmp_path, min_workers=0))
            await core.start()
            cores.append(core)
            service._core_scheduler = core
            monkeypatch.setattr(service, "_may_submit_cron", AsyncMock(return_value=True))
        sid = services[0].create(
            tenant_id=tenant,
            user_id="47",
            workflow_id=12,
            name="hourly",
            cron="30 * * * *",
            timezone="America/New_York",
            inputs={"watchlist_job_id": 5} if kind == "watchlist" else {},
            acp_config_json='{"prompt":"Read notes"}' if kind == "acp" else None,
            run_mode="async",
            validation_mode="block",
            enabled=True,
        )
        definition = services[0]._cron_definition(services[0].get(sid))

        async def fire(service, instant):
            execute = service._run_acp_schedule if kind == "acp" else service._run_schedule
            await execute(sid, 1, expected_cron=definition, scheduled_for=instant)

        await asyncio.gather(*(fire(service, slot) for service in services))
        stored = await cores[0].backend.fetch("SELECT * FROM tasks")
        assert len(stored) == 1
        task_id = stored[0]["id"]
        task = await cores[1].backend.get_task(task_id)
        assert task.queue_name == queue
        if kind != "acp":
            assert all(core.worker_pool.get_status()["workers_by_queue"][queue] == 1 for core in cores)
        assert task.metadata["tenant_id"] == tenant and task.metadata["user_id"] == "47"
        assert task.payload["tenant_id"] == tenant and str(task.payload["user_id"]) == "47"
        assert task.metadata["scheduled_for"] == slot.isoformat()
        await fire(services[1], slot)
        await fire(services[1], slot + timedelta(hours=1))
        assert await cores[0].backend.fetchval("SELECT COUNT(*) FROM tasks") == 2
        for service in services:
            execute = service._run_acp_schedule if kind == "acp" else service._run_schedule
            await execute(sid, 47)
            await service._core_scheduler.write_buffer.flush()
        assert await cores[0].backend.fetchval("SELECT COUNT(*) FROM tasks") == 4
        # Imported schedules can reuse IDs. Each stored ownership scope has
        # its own receipt even for the very same UTC occurrence.
        db = services[0]._get_db(47)
        for count, changes in ((5, {"tenant_id": "tenant-two"}), (6, {"user_id": "48"})):
            db.update_schedule(sid, changes)
            await fire(services[1], slot)
            assert await cores[0].backend.fetchval("SELECT COUNT(*) FROM tasks") == count
        db.update_schedule(sid, {"user_id": "94"})
        await fire(services[1], slot + timedelta(hours=2))
        assert sqlite_schedule_store.get_schedule(sid).last_status == "skipped_owner_blocked"
        assert await cores[0].backend.fetchval("SELECT COUNT(*) FROM tasks") == 6
    finally:
        for core in cores:
            await core.stop()


async def saved_cursors(service):
    """The executed event fires before the cursor is saved, which runs in its own tasks."""
    await asyncio.wait_for(asyncio.gather(*service._confirmations), 5)


def freeze_timer(monkeypatch):
    from apscheduler.schedulers import base as aps_base

    current = datetime.now(timezone.utc).replace(second=30, microsecond=0)

    class TimerClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current.astimezone(tz)

    monkeypatch.setattr(aps_base, "datetime", TimerClock)
    monkeypatch.setattr(recurring, "datetime", TimerClock)
    return current


@pytest.mark.parametrize("failure", ["before_commit", "lost_reply"])
@pytest.mark.usefixtures("dispatch_owners")
async def test_restarted_timer_recovers_original_dispatch(tmp_path, monkeypatch, queue_url, schedule_store, failure):
    from tldw_Server_API.app.services.recurring_cron import RecurringCronExecutor

    first, replacement = (recurring._WFRecurringScheduler() for _ in range(2))
    cores = []
    now = freeze_timer(monkeypatch)
    due = now.replace(second=0) - timedelta(minutes=1)
    try:
        sid = first.create(
            tenant_id="tenant-a",
            user_id="47",
            workflow_id=12,
            name="due",
            cron="* * * * *",
            timezone="UTC",
            inputs={},
            run_mode="async",
            validation_mode="block",
            enabled=True,
            coalesce=False,
        )
        next_cursor = (due + timedelta(minutes=2)).isoformat()
        assert first._get_db(47).advance_dispatch_cursor(first.get(sid), None, due.isoformat())
        for index, service in enumerate((first, replacement)):
            core = Scheduler(SchedulerConfig(database_url=queue_url, base_path=tmp_path, min_workers=0))
            await core.start()
            cores.append(core)
            service._core_scheduler = core
            assert await core.leader_election.acquire_leadership(recurring._CRON_LEASE)
            service._cron_executor = RecurringCronExecutor(service._confirm_cron_batch)
            service._aps = AsyncIOScheduler(timezone="UTC", executors={"default": service._cron_executor})
            service._aps.start(paused=True)
            event = asyncio.Event()
            service._aps.add_listener(lambda _event, done=event: done.set(), EVENT_JOB_EXECUTED)
            if index == 0:
                enqueue = core.backend.enqueue_occurrence

                async def interrupt(task, key, admit=enqueue):
                    if failure == "lost_reply":
                        await admit(task, key)
                    raise RuntimeError("Interrupted before timer acknowledgement")

                monkeypatch.setattr(core.backend, "enqueue_occurrence", interrupt)
            service._add_job(service.get(sid), 47)
            service._aps.resume()
            await asyncio.wait_for(event.wait(), 5)
            await saved_cursors(service)
            service._aps.pause()
            assert await core.leader_election.release_leadership(recurring._CRON_LEASE)
            service._aps.shutdown(wait=False)
            await asyncio.sleep(0)
            assert schedule_store.get_schedule(sid).dispatch_cursor == service.get(sid).dispatch_cursor
            if index == 0:
                assert service.get(sid).dispatch_cursor == due.isoformat()
                assert await core.backend.fetchval("SELECT COUNT(*) FROM tasks") == (
                    2 if failure == "lost_reply" else 0
                )
                if failure == "lost_reply":
                    assert await core.backend.clear_queue("workflows") == 2
            else:
                assert service.get(sid).dispatch_cursor == next_cursor
                assert await core.backend.fetchval("SELECT COUNT(*) FROM recurring_task_receipts") == 2
                assert await core.backend.fetchval("SELECT COUNT(*) FROM tasks") == (
                    0 if failure == "lost_reply" else 2
                )
    finally:
        for core in cores:
            await core.stop()
        for service in (first, replacement):
            for db in [service._db, *service._db_cache.values()]:
                db.backend.get_pool().close_all()


async def test_watchlist_jitter_preserves_nominal_cron_across_dst_and_replicas():
    from zoneinfo import ZoneInfo

    from tldw_Server_API.app.services.recurring_cron import RecurringCronTrigger

    zone = ZoneInfo("America/New_York")
    results = []
    for _replica in range(2):
        trigger = RecurringCronTrigger.from_crontab("30 1 * * *", timezone=zone)
        trigger.spread("watchlist-84", 100)
        first = trigger.get_next_fire_time(None, datetime(2026, 11, 1, 0, tzinfo=timezone.utc))
        second = trigger.get_next_fire_time(first, first.astimezone(timezone.utc) + timedelta(microseconds=1))
        results.append([first.astimezone(timezone.utc), second.astimezone(timezone.utc)])
        assert [trigger.nominal_time(x) for x in (first, second)] == [
            datetime(2026, 11, 1, hour, 30, tzinfo=timezone.utc) for hour in (5, 6)
        ]
        assert 0 < trigger.delay.total_seconds() <= 100
    assert results[0] == results[1]


async def test_receipt_rolls_back_when_task_insert_fails(tmp_path, queue_url):
    import sqlite3

    from tldw_Server_API.app.core.Scheduler.base.exceptions import BackendError
    from tldw_Server_API.app.core.Scheduler.base.task import Task

    core = Scheduler(SchedulerConfig(database_url=queue_url, base_path=tmp_path, min_workers=0))
    await core.start()
    try:
        with pytest.raises((BackendError, sqlite3.IntegrityError)):
            await core.backend.enqueue_occurrence(Task(handler=None), "schedule-test-rollback")
        assert await core.backend.fetchval("SELECT COUNT(*) FROM recurring_task_receipts") == 0
        valid = Task(handler="acp_run")
        task_id = await core.backend.enqueue_occurrence(valid, "schedule-test-rollback")
        assert (await core.backend.get_task(task_id)).handler == "acp_run"
    finally:
        await core.stop()


@pytest.mark.usefixtures("dispatch_owners")
async def test_coalesced_handoff_skips_expired_slots_and_keeps_latest_nominal(tmp_path, monkeypatch, queue_url, schedule_store):
    from tldw_Server_API.app.services.recurring_cron import RecurringCronExecutor

    now = freeze_timer(monkeypatch)
    service = recurring._WFRecurringScheduler()
    core = Scheduler(SchedulerConfig(database_url=queue_url, base_path=tmp_path, min_workers=0))
    service._core_scheduler = core
    sid = service.create(
        tenant_id="a",
        user_id="3",
        workflow_id=1,
        name="frequent",
        cron="* * * * *",
        timezone="UTC",
        inputs={},
        run_mode="async",
        validation_mode="block",
        enabled=True,
        coalesce=True,
        misfire_grace_sec=250,
    )
    due = now - timedelta(days=400)
    db = service._get_db(3)
    assert db.backend is not schedule_store.backend
    assert db.advance_dispatch_cursor(service.get(sid), None, due.isoformat())
    db.confirm_dispatch_batch(
        service.get(sid), (due + timedelta(hours=1)).isoformat(), (due + timedelta(hours=2)).isoformat()
    )
    assert db.dispatch_already_confirmed(service.get(sid), (due + timedelta(hours=1)).isoformat())
    service._cron_executor = RecurringCronExecutor(service._confirm_cron_batch)
    service._aps = AsyncIOScheduler(timezone="UTC", executors={"default": service._cron_executor})
    delivered = asyncio.Event()
    service._aps.add_listener(lambda _event: delivered.set(), EVENT_JOB_EXECUTED)
    await core.start()
    try:
        service._aps.start(paused=True)
        assert await core.leader_election.acquire_leadership(recurring._CRON_LEASE)
        service._add_job(service.get(sid), 3)
        assert service._aps.get_job(sid).next_run_time > now - timedelta(seconds=250)
        with db.backend.transaction() as conn:
            rows = db.backend.execute("SELECT first_slot FROM workflow_schedule_confirmed_batches", connection=conn)
            assert not rows.rows
        service._aps.resume()
        await asyncio.wait_for(delivered.wait(), 5)
        await saved_cursors(service)
        rows = await core.backend.fetch("SELECT id FROM tasks")
        assert len(rows) == 1
        task = await core.backend.get_task(rows[0]["id"])
        assert task.metadata["scheduled_for"] == now.replace(second=0).isoformat()
        assert schedule_store.get_schedule(sid).dispatch_cursor == service.get(sid).dispatch_cursor
        assert service.get(sid).dispatch_cursor == (now.replace(second=0) + timedelta(minutes=1)).isoformat()
    finally:
        if service._aps.running:
            service._aps.shutdown(wait=False)
        await core.stop()


@pytest.mark.usefixtures("dispatch_owners")
async def test_cron_lease_handoff_after_positive_preflight_admits_once(tmp_path, monkeypatch, queue_url, schedule_store):
    """An old dispatcher can reach enqueue after the new leader regenerated its timer."""
    now = freeze_timer(monkeypatch)
    due = now.replace(second=0)
    first, second = (recurring._WFRecurringScheduler() for _ in range(2))
    sid = first.create(
        tenant_id="tenant-handoff",
        user_id="47",
        workflow_id=7,
        name="handoff",
        cron="* * * * *",
        timezone="UTC",
        inputs={},
        run_mode="async",
        validation_mode="block",
        enabled=True,
    )
    assert first._get_db(47).advance_dispatch_cursor(first.get(sid), None, due.isoformat())
    cores = [Scheduler(SchedulerConfig(database_url=queue_url, base_path=tmp_path, min_workers=0)) for _ in range(2)]
    for core in cores:
        await core.start()
    ready = asyncio.Event()
    resume = asyncio.Event()
    submitted = [asyncio.Event(), asyncio.Event()]
    claimed = []
    pool = iter(cores)
    monkeypatch.setattr(recurring, "get_global_scheduler", AsyncMock(side_effect=lambda: next(pool)))

    def interleave(index, original):
        async def submit(**kwargs):
            if not claimed:
                claimed.append(index)
                ready.set()
                await resume.wait()
            task_id = await original(**kwargs)
            submitted[index].set()
            return task_id

        return submit

    for i, core in enumerate(cores):
        monkeypatch.setattr(core, "submit", interleave(i, core.submit))
    try:
        await asyncio.gather(first.start(), second.start())
        await asyncio.wait_for(ready.wait(), 5)
        leader_index = claimed[0]
        owner = next(service for service in (first, second) if service._core_scheduler is cores[leader_index])
        follower = second if owner is first else first
        assert schedule_store.get_schedule(sid).dispatch_cursor == due.isoformat()
        assert await owner._core_scheduler.leader_election.release_leadership(recurring._CRON_LEASE)
        assert await follower._refresh_cron_owner()
        await asyncio.wait_for(submitted[1 - leader_index].wait(), 5)
        resume.set()
        await asyncio.wait_for(submitted[leader_index].wait(), 5)
        assert await cores[0].backend.fetchval("SELECT COUNT(*) FROM tasks") == 1
        assert await cores[0].backend.fetchval("SELECT COUNT(*) FROM recurring_task_receipts") == 1
    finally:
        resume.set()
        await first.stop()
        await second.stop()
        for core in cores:
            await core.stop()


async def test_watchlist_jitter_change_restores_same_nominal_slot(tmp_path, monkeypatch):
    from tldw_Server_API.app.services.recurring_cron import RecurringCronTrigger

    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "schedule.db"))
    service = recurring._WFRecurringScheduler()
    service._aps = AsyncIOScheduler(timezone="UTC")
    service._aps.start(paused=True)
    try:
        db = service._get_db(3)
        sid = "watchlist-84"
        db.create_schedule(
            id=sid,
            tenant_id="a",
            user_id="3",
            workflow_id=1,
            name="jitter",
            cron="0 * * * *",
            timezone="UTC",
            inputs={"watchlist_job_id": 1},
        )
        nominal = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        assert db.advance_dispatch_cursor(db.get_schedule(sid), None, nominal.isoformat())
        for jitter in (100, 210):
            monkeypatch.setenv("WATCHLISTS_SCHEDULER_JITTER_SEC", str(jitter))
            service._add_job(db.get_schedule(sid), 3)
            job = service._aps.get_job(sid)
            assert isinstance(job.trigger, RecurringCronTrigger)
            assert job.trigger.nominal_time(job.next_run_time) == nominal
            assert db.get_schedule(sid).dispatch_cursor == nominal.isoformat()
    finally:
        service._aps.shutdown(wait=False)


@pytest.mark.parametrize("mode", ["skip", "queue"])
async def test_early_slot_finishing_last_preserves_later_skip(tmp_path, monkeypatch, queue_url, schedule_store, mode):
    from apscheduler.events import EVENT_JOB_MAX_INSTANCES

    from tldw_Server_API.app.services.recurring_cron import RecurringCronExecutor

    service = recurring._WFRecurringScheduler()
    first = freeze_timer(monkeypatch).replace(second=0)
    second = first + timedelta(minutes=1)
    third = second + timedelta(minutes=1)
    sid = service.create(
        tenant_id="a",
        user_id="47",
        workflow_id=1,
        name="order",
        cron="* * * * *",
        timezone="UTC",
        inputs={},
        run_mode="async",
        validation_mode="block",
        enabled=True,
        concurrency_mode=mode,
        coalesce=False,
        require_online=True,
    )
    db = service._get_db(47)
    assert db.advance_dispatch_cursor(db.get_schedule(sid), None, first.isoformat())
    assert schedule_store.get_schedule(sid).dispatch_cursor == first.isoformat()
    entered = asyncio.Event()
    resume = asyncio.Event()
    submitted = []
    attempts = []
    completed = asyncio.Queue()

    async def attempt(_sid, _owner, *, scheduled_for=None, **_kwargs):
        attempts.append(scheduled_for)
        if scheduled_for == first:
            entered.set()
            await resume.wait()
        elif len(attempts) == 2:
            # The ordinary blocked/offline result is a completed scheduling decision.
            return
        submitted.append(scheduled_for)

    monkeypatch.setattr(service, "_run_schedule", attempt)
    # This manually driven, paused executor represents the elected owner.
    monkeypatch.setattr(service, "_may_submit_cron", AsyncMock(return_value=True))
    service._cron_executor = RecurringCronExecutor(service._confirm_cron_batch)
    service._aps = AsyncIOScheduler(timezone="UTC", executors={"default": service._cron_executor})
    service._aps.start(paused=True)
    service._aps.add_listener(lambda e: completed.put_nowait(e.code), EVENT_JOB_EXECUTED | EVENT_JOB_MAX_INSTANCES)
    try:
        service._add_job(db.get_schedule(sid), 47)
        job = service._aps.get_job(sid)
        service._cron_executor.submit_job(job, [first])
        await asyncio.wait_for(entered.wait(), 3)
        job.modify(next_run_time=second)
        if mode == "skip":
            from apscheduler.executors.base import MaxInstancesReachedError

            with pytest.raises(MaxInstancesReachedError):
                service._cron_executor.submit_job(job, [second])
        else:
            service._cron_executor.submit_job(job, [second])
            assert await asyncio.wait_for(completed.get(), 3) == EVENT_JOB_EXECUTED
        job.modify(next_run_time=third)
        resume.set()
        assert await asyncio.wait_for(completed.get(), 3) == EVENT_JOB_EXECUTED
        await saved_cursors(service)
        assert db.get_schedule(sid).dispatch_cursor == third.isoformat()
        assert schedule_store.get_schedule(sid).dispatch_cursor == third.isoformat()
        assert submitted == [first]
    finally:
        resume.set()
        service._aps.shutdown(wait=False)


@pytest.mark.usefixtures("dispatch_owners")
async def test_live_rescan_retries_only_unfinished_slots_in_one_batch(tmp_path, monkeypatch, sqlite_schedule_store):
    from types import SimpleNamespace

    from tldw_Server_API.app.services.recurring_cron import RecurringCronExecutor

    now = freeze_timer(monkeypatch)
    last = now.replace(second=0)
    first = last - timedelta(minutes=1)
    presence_checks = []

    async def presence(owner, *, strict):
        presence_checks.append((owner, strict))
        return [] if len(presence_checks) == 1 else [1]

    async def sessions():
        return SimpleNamespace(get_active_sessions=presence)

    monkeypatch.setattr(recurring, "get_session_manager", sessions)
    svc = recurring._WFRecurringScheduler()
    sid = svc.create(
        tenant_id="a",
        user_id="1",
        workflow_id=5,
        name="online",
        cron="* * * * *",
        timezone="UTC",
        inputs={},
        run_mode="async",
        validation_mode="block",
        enabled=True,
        require_online=True,
        coalesce=False,
    )
    db = svc._get_db(1)
    assert db.advance_dispatch_cursor(svc.get(sid), None, first.isoformat())
    core = Scheduler(SchedulerConfig(database_url=f"sqlite:///{tmp_path}/tasks.db", base_path=tmp_path, min_workers=0))
    svc._core_scheduler = core
    calls = 0

    async def fail_once(task, key):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("Temporary queue failure")
        return await admit(task, key)

    svc._cron_executor = RecurringCronExecutor(svc._confirm_cron_batch)
    svc._aps = AsyncIOScheduler(timezone="UTC", executors={"default": svc._cron_executor})
    done = asyncio.Event()
    svc._aps.add_listener(lambda _event: done.set(), EVENT_JOB_EXECUTED)
    await core.start()
    try:
        admit = core.backend.enqueue_occurrence
        monkeypatch.setattr(core.backend, "enqueue_occurrence", fail_once)
        svc._aps.start(paused=True)
        assert await core.leader_election.acquire_leadership(recurring._CRON_LEASE)
        svc._add_job(svc.get(sid), 1)
        svc._aps.resume()
        await asyncio.wait_for(done.wait(), 3)
        await saved_cursors(svc)
        assert sqlite_schedule_store.get_schedule(sid).dispatch_cursor == last.isoformat()
        done.clear()
        await svc._rescan_once()
        await asyncio.wait_for(done.wait(), 3)
        await saved_cursors(svc)
        assert presence_checks == [(1, True)] * 3
        ids = await core.backend.fetch("SELECT id FROM tasks")
        assert len(ids) == 1
        task = await core.backend.get_task(ids[0]["id"])
        assert task.metadata["scheduled_for"] == last.isoformat()
        assert db.get_schedule(sid).dispatch_cursor == (last + timedelta(minutes=1)).isoformat()
    finally:
        if svc._aps.running:
            svc._aps.shutdown(wait=False)
        await core.stop()


async def test_simultaneous_upgrade_of_existing_schedule_database(queue_url, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB

    if queue_url.startswith("postgres"):
        monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", queue_url)
    else:
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "schedules.db"))
    db = WorkflowsSchedulerDB()
    db.create_schedule(
        id="v1",
        tenant_id="tenant",
        user_id="5",
        workflow_id=17,
        name="legacy",
        cron="0 * * * *",
        timezone="UTC",
        inputs={},
    )
    with db.backend.transaction() as conn:
        db.backend.execute("DROP TABLE workflow_schedule_confirmed_batches", connection=conn)
        db.backend.execute("ALTER TABLE workflow_schedules DROP COLUMN dispatch_cursor", connection=conn)
    start = Barrier(4)

    def reopen(_index):
        start.wait(timeout=10)
        return WorkflowsSchedulerDB()

    with ThreadPoolExecutor(4) as pool:
        handles = list(pool.map(reopen, range(4)))
    try:
        for handle in handles:
            row = handle.get_schedule("v1")
            assert (row.tenant_id, row.user_id, row.workflow_id, row.dispatch_cursor) == ("tenant", "5", 17, None)
    finally:
        for handle in [db, *handles]:
            handle.backend.get_pool().close_all()
