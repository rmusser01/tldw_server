"""Mounted schedule edits and their persisted APScheduler fire times on both backends."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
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
