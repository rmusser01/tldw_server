"""Dispatch fences between feed jobs and versioned academic monitor jobs."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.research_radar import RadarStore
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Scheduler.handlers import watchlists as handlers
from tldw_Server_API.app.core.Watchlists import pipeline
from tldw_Server_API.app.services import workflows_scheduler as scheduler

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def scheduled_job(monkeypatch, tmp_path):
    """Attach a real managed schedule and leave the queue under test control."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "scheduler.db"))
    service = scheduler._WFRecurringScheduler()
    monkeypatch.setattr(scheduler, "get_workflows_scheduler", lambda: service)
    db = WatchlistsDatabase.for_user(17)
    spec = {
        "schedule": {"local_time": "23:45", "timezone": "America/Denver"},
        "watchlist_id": db.ensure_default_watchlist().id,
        "query": {"text": "maize"},
    }
    pending = RadarStore(db).create(spec, "radar-scheduler-test")
    job = db.get_job(pending["job_id"])
    scheduler.register_watchlist_schedule(db, job, timezone=job.schedule_timezone)
    job = db.get_job(job.id)
    assert job.wf_schedule_id  # nosec B101
    return db, job, service


async def test_generic_trigger_cannot_run_an_academic_job_as_a_feed(scheduled_job):
    db, job, _ = scheduled_job
    result = await pipeline.run_watchlist_job(17, job.id, source_ids_override=[41])
    assert result == {"run_id": None, "status": "skipped"}  # nosec B101
    assert db.list_runs_for_job(job.id, 10, 0)[1] == 0  # nosec B101


def _queue(service):
    """Capture dispatch at the worker boundary without running timers or providers."""
    service._core_scheduler = SimpleNamespace(
        submit=AsyncMock(return_value="task-17"), worker_pool=None, scale_workers=AsyncMock(return_value=1)
    )
    service._may_submit_cron = AsyncMock(return_value=True)
    return service._core_scheduler


async def _fire(service, job):
    """Fire after UTC midnight, before midnight in the monitor's timezone."""
    await service._run_schedule(
        job.wf_schedule_id,
        17,
        expected_cron=(job.schedule_expr, job.schedule_timezone, False, "default"),
        scheduled_for=datetime(2026, 12, 20, 6, 45, tzinfo=timezone.utc),
    )


async def test_missing_academic_binding_cannot_queue_a_feed(scheduled_job):
    db, job, service = scheduled_job
    job = db.create_job(
        name="Unbound",
        description=None,
        scope_json='{"academic_monitor_id":"abc"}',
        schedule_expr=job.schedule_expr,
        schedule_timezone=job.schedule_timezone,
        active=True,
        max_concurrency=1,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
    )
    scheduler.register_watchlist_schedule(db, job, timezone=job.schedule_timezone)
    job = db.get_job(job.id)
    core = _queue(service)
    await _fire(service, job)
    core.submit.assert_not_awaited()


@pytest.fixture
def active_monitor(scheduled_job, monkeypatch):
    """Attach the durable monitor side of the test job without doing Discovery I/O."""
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    db, job, _ = scheduled_job
    store = RadarStore(db)
    pending = store.for_job(job.id)
    monkeypatch.setattr(academic_monitor, "enabled", lambda: True)
    return store.activate(pending["id"], pending["revision"], job.wf_schedule_id, "2026-12-20T06:45:00+00:00")


async def test_dispatch_preserves_nominal_local_day_and_checks_generation_at_dequeue(
    scheduled_job,
    active_monitor,
    monkeypatch,
):
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    db, job, service = scheduled_job
    core = _queue(service)
    execute = AsyncMock(return_value={"run_id": 4, "status": "partial"})
    monkeypatch.setattr(academic_monitor, "execute", execute)
    await _fire(service, job)
    submitted = core.submit.await_args.kwargs
    assert submitted["queue_name"] == "watchlists_radar_v1"  # nosec B101
    assert submitted["handler"] == "watchlist_radar_run"  # nosec B101
    payload = submitted["payload"]
    assert (await handlers.watchlist_run(payload))["status"] == "skipped"  # nosec B101
    assert (await handlers.watchlist_radar_run(payload))["status"] == "partial"  # nosec B101
    assert execute.await_args.args[2] == {  # nosec B101
        "slot": "2026-12-19",
        "trigger": "scheduled",
        "generation": job.wf_schedule_id,
        "local_time": "23:45",
        "timezone": "America/Denver",
        "scheduled_for": "2026-12-20T06:45:00+00:00",
        "occurrence_id": f"17/{job.id}/2026-12-19",
    }
    assert db.set_job_schedule_id(job.id, "replaced")  # nosec B101
    assert (await handlers.watchlist_radar_run(payload))["status"] == "skipped"  # nosec B101
    execute.assert_awaited_once()


@pytest.mark.parametrize("problem", ["disabled", "pending", "generation", "corrupt", "mixed", "stripped"])
async def test_invalid_radar_jobs_never_fall_back_to_feeds(scheduled_job, active_monitor, monkeypatch, problem):
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    db, job, service = scheduled_job
    core = _queue(service)
    if problem == "disabled":
        monkeypatch.setattr(academic_monitor, "enabled", lambda: False)
    elif problem == "pending":
        RadarStore(db).change(active_monitor["id"], active_monitor["revision"], active_monitor["spec"], "pending")
    elif problem == "generation":
        db.set_job_schedule_id(job.id, "replacement")
    else:
        scope = {"corrupt": "{", "mixed": '{"academic_monitor_id":"abc","sources":[1]}', "stripped": '{"sources":[1]}'}
        db.update_job(job.id, {"scope_json": scope[problem].replace("abc", active_monitor["id"])})
    await _fire(service, job)
    core.submit.assert_not_awaited()
    assert (await pipeline.run_watchlist_job(17, job.id))["status"] == "skipped"  # nosec B101


async def test_workflow_run_now_rejects_contextless_academic_jobs(scheduled_job, active_monitor):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import scheduler_workflows

    _, job, _ = scheduled_job
    with pytest.raises(HTTPException) as error:
        await scheduler_workflows.run_now(job.wf_schedule_id, SimpleNamespace(id=17))
    assert error.value.status_code == 409  # nosec B101


async def test_catchup_uses_the_same_isolated_queue_and_preserves_trigger(
    scheduled_job,
    active_monitor,
    monkeypatch,
):
    from tldw_Server_API.app.services import research_radar_health as health

    db, job, service = scheduled_job
    core = _queue(service)
    monkeypatch.setattr(health, "get_global_scheduler", AsyncMock(return_value=core))
    assert await health.submit_catchup(db, job, "2026-12-18") == "task-17"  # nosec B101
    submitted = core.submit.await_args.kwargs
    assert submitted["queue_name"] == "watchlists_radar_v1"  # nosec B101
    assert submitted["payload"]["radar_occurrence"] == {  # nosec B101
        "trigger": "catchup",
        "slot": "2026-12-18",
        "generation": job.wf_schedule_id,
        "local_time": "23:45",
        "timezone": "America/Denver",
        "scheduled_for": "2026-12-19T06:45:00+00:00",
        "occurrence_id": f"17/{job.id}/2026-12-18",
    }


async def test_health_checks_isolate_owner_failures_and_skip_blocked_users(monkeypatch, tmp_path):
    import asyncio

    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
    from tldw_Server_API.app.core.Watchlists import academic_monitor
    from tldw_Server_API.app.services import research_radar_health as health

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    visited = []
    stop = asyncio.Event()

    async def owners():
        for uid in (17, 18, 19, 20):
            yield uid, None, ()

    async def visit(db):
        visited.append((db.user_id, get_scope().user_id))
        if db.user_id == "17":
            raise RuntimeError("unavailable")
        stop.set()

    monkeypatch.setattr(academic_monitor, "enabled", lambda: True)
    monkeypatch.setattr(health, "check_health", visit)
    monkeypatch.setattr(health, "_owners", owners)
    monkeypatch.setattr(health, "radar_activity", lambda *_: (True, True))
    monkeypatch.setattr(health.blocked_owners, "owner_blocked_async", AsyncMock(side_effect=[False, True, False]))
    await asyncio.wait_for(health.run_health_worker(stop), timeout=10)
    assert visited == [("17", 17), ("19", 19)]  # nosec B101


@pytest.mark.integration
async def test_legacy_worker_cannot_claim_scheduled_radar_work(scheduled_job, active_monitor, monkeypatch, tmp_path):
    """Exercise queue admission and actual SQLite worker claims, including a repeated fire."""
    from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
    from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler

    _, job, service = scheduled_job
    core = Scheduler(SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'tasks.db'}", base_path=tmp_path))
    service._core_scheduler = core
    service._may_submit_cron = AsyncMock(return_value=True)
    monkeypatch.setattr(scheduler, "ensure_schedule_queue_worker", AsyncMock())
    await core.start(start_workers=False)
    try:
        await _fire(service, job)
        await _fire(service, job)
        assert await core.backend.dequeue_atomic("watchlists", "legacy") is None  # nosec B101
        claimed = await core.backend.dequeue_atomic("watchlists_radar_v1", "capable")
        assert claimed is not None and claimed.handler == "watchlist_radar_run"  # nosec B101
        assert await core.backend.dequeue_atomic("watchlists_radar_v1", "duplicate") is None  # nosec B101
    finally:
        await core.stop()


async def test_health_worker_does_not_load_discovery_when_capability_is_off(monkeypatch):
    from tldw_Server_API.app.core.Watchlists import academic_monitor
    from tldw_Server_API.app.services import research_radar_health as health

    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "0")
    monkeypatch.setattr(academic_monitor, "enabled", lambda: pytest.fail("unnecessary engine check"))
    context = SimpleNamespace(test_mode=False)
    (spec,) = health.provide_radar_health_specs(context)
    assert not spec.enabled(context)  # nosec B101


async def test_radar_queue_refuses_manual_injection_and_corrupt_context():
    for occurrence in (
        {"trigger": "manual", "slot": "2026-12-19", "generation": "s"},
        {"trigger": "scheduled", "slot": "invalid", "generation": "s"},
        {"trigger": "catchup", "slot": "2026-12-19", "generation": "another"},
    ):
        with pytest.raises(ValueError):
            await handlers.watchlist_radar_run(
                {
                    "radar_occurrence": occurrence,
                    "watchlist_schedule_id": "s",
                    "watchlist_schedule_cron": "45 23 * * *",
                    "watchlist_job_revision": "r",
                    "inputs": {"watchlist_job_id": 1},
                    "user_id": 17,
                }
            )


@pytest.mark.parametrize(
    ("cron", "start", "first", "second"),
    [
        ("30 2 * * *", "2026-03-08", "2026-03-08T09:00:00+00:00", "2026-03-09T08:30:00+00:00"),
        ("30 1 * * *", "2026-11-01", "2026-11-01T07:30:00+00:00", "2026-11-02T08:30:00+00:00"),
    ],
)
async def test_radar_daily_triggers_use_one_slot_per_day_across_dst(
    scheduled_job,
    monkeypatch,
    cron,
    start,
    first,
    second,
):
    from unittest.mock import Mock

    db, job, service = scheduled_job
    monkeypatch.setenv("RESEARCH_RADAR_ENABLED", "true")
    job = db.update_job(job.id, {"schedule_expr": cron})
    scheduler.register_watchlist_schedule(db, job, timezone=job.schedule_timezone)
    row = service.get(db.get_job(job.id).wf_schedule_id)
    service._aps = Mock()
    service._register_cron_job = Mock()
    service._add_job(row)
    trigger = service._register_cron_job.call_args.args[3]
    due = trigger.get_next_fire_time(None, datetime.fromisoformat(start).replace(tzinfo=timezone.utc))
    assert trigger.nominal_time(due).isoformat() == first  # nosec B101
    following = trigger.get_next_fire_time(due, due)
    assert trigger.nominal_time(following).isoformat() == second  # nosec B101
