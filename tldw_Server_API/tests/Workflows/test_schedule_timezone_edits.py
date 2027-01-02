"""Mounted schedule edits and their persisted APScheduler fire times on both backends."""

from datetime import UTC, datetime
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import httpx
import pytest
from apscheduler.events import EVENT_JOB_ADDED, EVENT_JOB_MODIFIED, EVENT_JOB_REMOVED
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import acp_schedules, scheduler_workflows
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.services import workflows_scheduler

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", "postgres"])
async def service(request, monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", f"sqlite:///{tmp_path / 'schedules.db'}")
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    svc = workflows_scheduler._WFRecurringScheduler()
    if backend:
        svc._db = WorkflowsSchedulerDB(backend=backend)
    reader = WorkflowsSchedulerDB(backend=backend, user_id=1)
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: svc)
    svc._aps = AsyncIOScheduler(timezone="UTC")
    svc._aps.start(paused=True)
    try:
        yield svc, reader
    finally:
        svc._aps.shutdown(wait=False)


@pytest.fixture(params=["workflow", "acp"])
async def schedule_api(request, service, saved_schedule_target):
    app = FastAPI()
    app.include_router(scheduler_workflows.router)
    app.include_router(acp_schedules.router, prefix="/api/v1")
    user = User(id=1, username="owner", is_active=True)
    app.dependency_overrides[acp_schedules.get_request_user] = lambda: user
    app.dependency_overrides[scheduler_workflows.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=1)
    acp = request.param == "acp"
    url = "/api/v1/acp/schedules" if acp else "/api/v1/scheduler/workflows"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:

        async def create(*, enabled=True):
            body = {"name": "Daily", "cron": "0 9 * * *", "timezone": "UTC", "enabled": enabled}
            if acp:
                body["prompt"] = "Summarize"
            else:
                body["workflow_id"] = saved_schedule_target()
            response = await client.post(url, json=body)
            assert response.is_success, response.text  # nosec B101
            return response.json()["id"]

        async def edit(sid, **values):
            return await client.request("PUT" if acp else "PATCH", f"{url}/{sid}", json=values)

        async def read(sid):
            response = await client.get(url if acp else f"{url}/{sid}")
            assert response.is_success, response.text  # nosec B101
            data = response.json()
            return next(row for row in data if row["id"] == sid) if acp else data

        yield create, edit, read


@pytest.mark.parametrize("schedule_api", ["workflow"], indirect=True)
async def test_reactivation_cannot_enable_a_replacement_after_target_validation(
    service, schedule_api, saved_schedule_target, monkeypatch,
):
    """Importing another owner's schedule during validation must invalidate the edit."""
    svc, reader = service
    create, edit, _ = schedule_api
    sid = await create(enabled=False)
    validate = workflows_scheduler.validate_schedule_target

    async def validate_then_replace(*args, **kwargs):
        await validate(*args, **kwargs)
        reader.delete_schedule(sid)
        reader.create_schedule(
            id=sid, tenant_id="default", user_id="2", workflow_id=saved_schedule_target("2"),
            name="Replacement", cron="0 9 * * *", timezone="UTC", inputs={}, enabled=False,
        )

    monkeypatch.setattr(workflows_scheduler, "validate_schedule_target", validate_then_replace)
    response = await edit(sid, enabled=True)
    assert response.status_code == 200, response.text  # nosec B101 -- Mounted edit response contract.
    assert response.json() == {"ok": False}  # nosec B101 -- A stale write must not report success.
    replacement = reader.get_schedule(sid)
    assert replacement.user_id == "2" and not replacement.enabled  # nosec B101 -- Preserve the new owner's state.
    assert svc._aps.get_job(sid) is None  # nosec B101 -- A refused edit cannot publish a timer.


@pytest.mark.parametrize("enabled", [True, False])
async def test_invalid_timing_keeps_definition_and_pending_job(service, schedule_api, enabled):
    svc, reader = service
    create, edit, _ = schedule_api
    sid = await create(enabled=enabled)
    before = reader.get_schedule(sid)
    job = svc._aps.get_job(sid)
    due = job.next_run_time if job else None
    for changes in (
        {"timezone": "Invalid/Zone"},
        {"timezone": ""},
        {"cron": "bad cron", "timezone": "Europe/Paris", "name": "Rejected", "enabled": not enabled},
    ):
        result = await edit(sid, **changes)
        assert result.status_code == 422, result.text  # nosec B101
        assert reader.get_schedule(sid) == before  # nosec B101
        assert svc._aps.get_job(sid) is job  # nosec B101
        assert job is None or job.next_run_time == due  # nosec B101


async def test_service_rejects_timezone_before_changing_timing_or_other_fields(service, schedule_api):
    svc, reader = service
    create, _, _ = schedule_api
    sid = await create()
    before = reader.get_schedule(sid)
    job = svc._aps.get_job(sid)
    for zone in ("Invalid/Zone", ""):
        with pytest.raises(ValueError):
            svc.update(sid, {"timezone": zone, "name": "Rejected"})
        assert reader.get_schedule(sid) == before and svc._aps.get_job(sid) is job  # nosec B101


async def test_legacy_invalid_cron_must_be_repaired_before_activation(service, schedule_api):
    svc, reader = service
    create, edit, _ = schedule_api
    sid = await create(enabled=False)
    reader.update_schedule(sid, {"cron": "legacy invalid cron"})
    before = reader.get_schedule(sid)
    for changes in ({"timezone": "America/Toronto"}, {"enabled": True}):
        result = await edit(sid, **changes)
        assert result.status_code == 422, result.text  # nosec B101
        assert reader.get_schedule(sid) == before and svc._aps.get_job(sid) is None  # nosec B101
    result = await edit(sid, cron="0 8 * * *", timezone="America/Toronto", enabled=True)
    assert result.status_code == 200 and str(svc._aps.get_job(sid).trigger.timezone) == "America/Toronto"  # nosec B101


@pytest.mark.parametrize("stored_zone", [None, ""])
async def test_legacy_unspecified_zone_uses_the_scheduler_default(service, schedule_api, monkeypatch, stored_zone):
    svc, reader = service
    create, edit, _ = schedule_api
    sid = await create()
    reader.update_schedule(sid, {"timezone": stored_zone})
    before = reader.get_schedule(sid)
    job = svc._aps.get_job(sid)
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_TZ", "Invalid/Default")
    result = await edit(sid, cron="30 10 * * *")
    assert result.status_code == 422, result.text  # nosec B101
    assert reader.get_schedule(sid) == before and svc._aps.get_job(sid) is job  # nosec B101
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_TZ", "America/Chicago")
    result = await edit(sid, cron="30 10 * * *")
    assert result.status_code == 200 and str(svc._aps.get_job(sid).trigger.timezone) == "America/Chicago"  # nosec B101
    assert reader.get_schedule(sid).timezone == stored_zone  # nosec B101


async def test_edited_zone_controls_live_timer_and_saved_due_time(service, schedule_api):
    svc, reader = service
    create, edit, read = schedule_api
    sid = await create()
    for changes, cron, zone, utc_hours, local_hm in (
        ({"timezone": "America/New_York"}, "0 9 * * *", "America/New_York", (14, 13), (9, 0)),
        ({"cron": "15 8 * * *", "timezone": "Asia/Kathmandu"}, "15 8 * * *", "Asia/Kathmandu", (2, 2), (8, 15)),
    ):
        assert (await edit(sid, **changes)).status_code == 200  # nosec B101
        job = svc._aps.get_job(sid)
        saved = reader.get_schedule(sid)
        assert (saved.cron, saved.timezone) == (cron, zone)  # nosec B101
        assert datetime.fromisoformat((await read(sid))["next_run_at"]) == job.next_run_time  # nosec B101
        assert datetime.fromisoformat(saved.next_run_at) == job.next_run_time  # nosec B101
        for month, utc_hour in zip((1, 7), utc_hours, strict=True):
            fire = job.trigger.get_next_fire_time(None, datetime(2030, month, 1, tzinfo=UTC))
            assert (fire.astimezone(ZoneInfo(zone)).hour, fire.astimezone(ZoneInfo(zone)).minute) == local_hm  # nosec B101
            assert fire.astimezone(UTC).hour == utc_hour  # nosec B101


async def test_timer_owner_rescans_another_workers_timezone_edit(service, schedule_api, monkeypatch):
    owner, reader = service
    create, edit, _ = schedule_api
    sid = await create()
    old_job = owner._aps.get_job(sid)
    before = reader.get_schedule(sid)
    api_worker = workflows_scheduler._WFRecurringScheduler()
    api_worker._db = reader
    monkeypatch.setattr(workflows_scheduler, "get_workflows_scheduler", lambda: api_worker)

    assert (await edit(sid, timezone="Invalid/Zone")).status_code == 422  # nosec B101
    await owner._rescan_once()
    assert owner._aps.get_job(sid) is old_job and reader.get_schedule(sid) == before  # nosec B101

    assert (await edit(sid, timezone=before.timezone)).status_code == 200  # nosec B101
    assert reader.get_schedule(sid).next_run_at == before.next_run_at  # nosec B101
    assert (await edit(sid, timezone="Asia/Tokyo")).status_code == 200  # nosec B101
    assert reader.get_schedule(sid).next_run_at is None  # nosec B101
    await owner._rescan_once()
    updated = owner._aps.get_job(sid)
    assert str(updated.trigger.timezone) == "Asia/Tokyo" and updated.next_run_time.astimezone(UTC).hour == 0  # nosec B101
    assert datetime.fromisoformat(reader.get_schedule(sid).next_run_at) == updated.next_run_time  # nosec B101


@pytest.mark.parametrize("initially_enabled", [False, True])
async def test_edited_disabled_schedule_has_no_due_time_until_enabled(service, schedule_api, initially_enabled):
    svc, reader = service
    create, edit, read = schedule_api
    sid = await create(enabled=initially_enabled)
    changes = {"timezone": "Asia/Kathmandu"}
    if initially_enabled:
        changes["enabled"] = False
    assert (await edit(sid, **changes)).status_code == 200  # nosec B101
    disabled = await read(sid)
    assert not disabled["enabled"] and disabled["next_run_at"] is None  # nosec B101
    assert reader.get_schedule(sid).next_run_at is None and svc._aps.get_job(sid) is None  # nosec B101
    assert (await edit(sid, enabled=True)).status_code == 200  # nosec B101
    job = svc._aps.get_job(sid)
    assert str(job.trigger.timezone) == "Asia/Kathmandu"  # nosec B101
    assert datetime.fromisoformat(reader.get_schedule(sid).next_run_at) == job.next_run_time  # nosec B101


def _seed_timer(reader, sid, *, acp=False, watchlist=False):
    reader.create_schedule(
        id=sid, tenant_id="default", user_id="1", name=sid, workflow_id=None, cron="0 9 * * *", timezone="UTC",
        inputs={"watchlist_job_id": 7} if watchlist else {}, acp_config_json='{"prompt": "summarize"}' if acp else None,
    )


async def test_recurring_rescan_preserves_mixed_pending_jobs_and_targets_changes(service, monkeypatch):
    svc, reader = service
    for sid in ("workflow", "acp", "watchlist", "disabled", "deleted"):
        _seed_timer(reader, sid, acp=sid in {"acp", "disabled"}, watchlist=sid == "watchlist")
    await svc._rescan_once()
    jobs = {job.id: (job, job.next_run_time) for job in svc._aps.get_jobs()}
    assert set(jobs) == {"workflow", "acp", "watchlist", "disabled", "deleted"}
    writes = Mock(wraps=svc._get_db(1).update_schedule)
    monkeypatch.setattr(svc._get_db(1), "update_schedule", writes)
    events = []
    svc._aps.add_listener(events.append, EVENT_JOB_ADDED | EVENT_JOB_MODIFIED | EVENT_JOB_REMOVED)
    await svc._rescan_once()
    writes.assert_not_called()
    assert not events
    for sid, (job, due) in jobs.items():
        assert svc._aps.get_job(sid) is job and job.next_run_time == due

    reader.update_schedule("disabled", {"enabled": False})
    reader.delete_schedule("deleted")
    api_worker = workflows_scheduler._WFRecurringScheduler()
    api_worker._db = reader
    assert api_worker.update("workflow", {"cron": "0 15 * * *"})
    reader.update_schedule("acp", {"misfire_grace_sec": 500})
    _seed_timer(reader, "new", acp=True)
    await svc._rescan_once()
    assert sorted(event.job_id for event in events) == ["acp", "deleted", "disabled", "new", "workflow"]
    assert svc._aps.get_job("workflow").next_run_time.hour == 15
    assert svc._aps.get_job("acp").misfire_grace_time == 500
    assert svc._aps.get_job("new").func == svc._run_acp_schedule
    assert svc._aps.get_job("watchlist") is jobs["watchlist"][0]


@pytest.fixture
async def jittered_timers(service, monkeypatch):
    """Register real APScheduler jobs with a reproducible 45-second delay."""
    svc, reader = service
    monkeypatch.setenv("WATCHLISTS_SCHEDULER_JITTER_SEC", "90")
    monkeypatch.setattr("apscheduler.triggers.base.random.uniform", lambda low, high: high / 2)
    _seed_timer(reader, "watchlist", watchlist=True)
    _seed_timer(reader, "workflow")
    await svc._rescan_once()
    job = svc._aps.get_job("watchlist")
    ordinary = svc._aps.get_job("workflow")
    return svc, reader, job, ordinary


async def test_watchlist_trigger_jitters_only_watchlists_until_opt_out(jittered_timers, monkeypatch):
    svc, reader, job, ordinary = jittered_timers
    assert job.trigger.jitter == 90
    assert ordinary.trigger.jitter is None
    assert datetime.fromisoformat(reader.get_schedule("watchlist").next_run_at) == job.next_run_time
    instant = datetime(2030, 1, 1, 8, tzinfo=UTC)
    previous = None
    for day in (1, 2, 3):
        nominal = datetime(2030, 1, day, 9, tzinfo=UTC)
        actual = job.trigger.get_next_fire_time(previous, instant)
        assert 0 < (actual - nominal).total_seconds() <= 90
        assert ordinary.trigger.get_next_fire_time(None, instant) == nominal
        previous = instant = actual

    monkeypatch.setenv("WATCHLISTS_SCHEDULER_JITTER_SEC", "0")
    await svc._rescan_once()
    replacement = svc._aps.get_job("watchlist")
    assert replacement.trigger.jitter is None
    assert replacement.trigger.get_next_fire_time(None, instant) == datetime(2030, 1, 4, 9, tzinfo=UTC)
    assert reader.get_schedule("watchlist").jitter_sec == 0
    assert datetime.fromisoformat(reader.get_schedule("watchlist").next_run_at) == replacement.next_run_time


@pytest.mark.parametrize("status", ["skipped_owner_blocked", "skipped_offline"])
async def test_skipped_watchlist_reports_registered_fire_time(jittered_timers, monkeypatch, status):
    svc, reader, job, _ = jittered_timers
    reader.update_schedule("watchlist", {"require_online": True})

    async def blocked(user_id):
        assert user_id == 1
        return status == "skipped_owner_blocked"

    class OfflineSessions:
        async def get_active_sessions(self, user_id, *, strict):
            assert strict is True
            assert user_id == 1
            return []

    async def offline_sessions():
        assert status == "skipped_offline"
        return OfflineSessions()

    monkeypatch.setattr(workflows_scheduler.blocked_owners, "owner_blocked_async", blocked)
    monkeypatch.setattr(workflows_scheduler, "get_session_manager", offline_sessions)
    await svc._run_schedule("watchlist", 1)
    saved = reader.get_schedule("watchlist")
    assert saved.last_status == status
    assert datetime.fromisoformat(saved.next_run_at) == job.next_run_time


async def test_direct_run_can_estimate_next_fire_without_a_scheduler(service):
    _, reader = service
    _seed_timer(reader, "direct")
    due = datetime.fromisoformat(workflows_scheduler._next_run_iso(reader.get_schedule("direct")))
    assert (due.hour, due.minute, due.second) == (9, 0, 0)
