"""Exercise the workflow step against durable schedules and the live timer contract."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB
from tldw_Server_API.app.core.Workflows.adapters.utility._config import ScheduleWorkflowConfig
from tldw_Server_API.app.core.Workflows.adapters.utility.misc import run_schedule_workflow_adapter

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", "postgres"])
def store(request, tmp_path, step_scheduler):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    if backend:
        step_scheduler._db = WorkflowsSchedulerDB(backend=backend)
    reader = WorkflowsSchedulerDB(backend=backend, user_id=41)
    db = WorkflowsDatabase(str(tmp_path / "saved.db"))
    target = db.create_definition(
        tenant_id="team",
        owner_id="41",
        name="target",
        version=1,
        visibility="private",
        description=None,
        tags=[],
        definition={"name": "target", "steps": []},
    )
    context = {"user_id": "41", "tenant_id": "team", "get_scheduled_definition": db.get_definition}
    try:
        yield step_scheduler, reader, context, {"workflow_id": str(target), "inputs": {"a": 1}}
    finally:
        db.close()
        if not backend:
            reader.backend.get_pool().close_all()


async def test_delay_survives_restart_and_only_fires_once(store, monkeypatch):
    service, reader, ctx, config = store
    config.update(delay_seconds=75, timezone="Pacific/Auckland")
    before = datetime.now(timezone.utc)
    result = await run_schedule_workflow_adapter(config, ctx)
    row = reader.get_schedule(result["schedule_id"])
    assert (row.user_id, row.tenant_id, row.timezone) == ("41", "team", "Pacific/Auckland")
    assert json.loads(row.inputs_json) == {"a": 1}
    due = datetime.fromisoformat(row.next_run_at)
    assert before + timedelta(seconds=75) <= due <= datetime.now(timezone.utc) + timedelta(seconds=76)
    assert due == datetime.fromisoformat(result["run_at"])
    service._aps = AsyncIOScheduler(timezone="UTC")
    service._aps.start(paused=True)
    try:
        service._add_job(row, 41)
        job = service._aps.get_job(row.id)
        assert job.next_run_time == due
        assert job.trigger.get_next_fire_time(due, due + timedelta(seconds=1)) is None
        service._aps.remove_job(row.id)
        from tldw_Server_API.app.services.recurring_cron import RecurringCronExecutor

        executor = RecurringCronExecutor(service._confirm_cron_batch)
        # A stale scheduler cannot retire the last occurrence. The current
        # lease holder confirms it asynchronously after successful delivery.
        can_submit = AsyncMock(side_effect=[False, True])
        with monkeypatch.context() as lease:
            lease.setattr(service, "_may_submit_cron", can_submit)
            executor._confirm_times(job, due, due)
            await asyncio.gather(*service._confirmations)
            assert reader.get_schedule(row.id).enabled
            executor._confirm_times(job, due, due)
            await asyncio.gather(*service._confirmations)
            assert can_submit.await_count == 2
        done = reader.get_schedule(row.id)
        assert not done.enabled and done.next_run_at is None
        await service._rescan_once()
        assert service._aps.get_job(row.id) is None
    finally:
        service._aps.shutdown(wait=False)


async def test_public_schedule_and_legacy_cron_are_distinct(store):
    _, reader, ctx, config = store
    cron = "0 8 * * *"
    config.update(timezone="America/New_York")
    first, second = await asyncio.gather(
        run_schedule_workflow_adapter({**config, "schedule": cron}, ctx),
        run_schedule_workflow_adapter({**config, "cron": cron, "enabled": False}, ctx),
    )
    assert first["schedule_id"] != second["schedule_id"]
    active, inactive = [reader.get_schedule(r["schedule_id"]) for r in (first, second)]
    assert active.enabled and active.cron == cron
    assert datetime.fromisoformat(active.next_run_at).astimezone(ZoneInfo(active.timezone)).hour == 8
    assert inactive.timezone == active.timezone == config["timezone"]
    assert not inactive.enabled and inactive.next_run_at is None


async def test_schedule_write_failure_is_not_success(store, monkeypatch):
    svc, _, ctx, config = store

    def fail(**kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(svc._get_db(41), "create_schedule", fail)
    result = await run_schedule_workflow_adapter({**config, "delay_seconds": 30}, ctx)
    assert result == {"scheduled": False, "error": "schedule_workflow_error"}


@pytest.mark.parametrize(
    "change", [{"user_id": None, "inputs": {"user_id": "41"}}, {"tenant_id": "different"}, {"user_id": "9"}]
)
async def test_unowned_schedules_refused(store, change):
    _, _, ctx, config = store
    result = await run_schedule_workflow_adapter({**config, "delay_seconds": 60}, {**ctx, **change})
    assert not result["scheduled"] and "schedule_id" not in result


@pytest.mark.parametrize("timing", [{"cron": "0 1 * * *"}, {"delay_seconds": 3}, {"schedule": "0 1 * * *"}])
async def test_schedule_config_accepts_all_timing_forms(timing):
    ScheduleWorkflowConfig.model_validate({"workflow_id": "7", **timing})


async def test_explicit_date_and_cron_window_are_restored(store):
    service, reader, ctx, config = store
    day = (datetime.now(timezone.utc) + timedelta(days=2)).date().isoformat()
    start = f"{day}T08:00:00"
    stop = f"{day}T09:59:00"
    config["timezone"] = "Pacific/Auckland"
    service._aps = AsyncIOScheduler(timezone="UTC")
    service._aps.start(paused=True)
    try:
        for spec in [{"schedule": start}, {"schedule": "0 9 * * *", "start_date": start, "end_date": stop}]:
            output = await run_schedule_workflow_adapter({**config, **spec}, ctx)
            row = reader.get_schedule(output["schedule_id"])
            job = service._aps.get_job(row.id)
            due = job.next_run_time
            expected = datetime.fromisoformat(start).replace(tzinfo=ZoneInfo(config["timezone"]))
            if "start_date" in spec:
                expected += timedelta(hours=1)
            assert due == expected
            assert job.trigger.get_next_fire_time(due, due + timedelta(seconds=1)) is None
    finally:
        service._aps.shutdown(wait=False)


async def test_missing_readback_raises_in_engine(store, monkeypatch):
    from tldw_Server_API.app.core.exceptions import AdapterError

    svc, _, ctx, config = store
    monkeypatch.setattr(svc._get_db(41), "get_schedule", lambda _: None)
    with pytest.raises(AdapterError, match="schedule_workflow_error"):
        await run_schedule_workflow_adapter({**config, "delay_seconds": 60}, {**ctx, "run_id": "parent"})


@pytest.mark.parametrize(
    "fields",
    [
        {"schedule": "unknown"},
        {"schedule": "* * * * *", "delay_seconds": 10},
        {"delay_seconds": 0},
        {"delay_seconds": 60, "timezone": "not/a/zone"},
        {"schedule": "* * * * *", "end_date": "2010-01-01"},
        {"cron": "* * * * *", "inputs": {"watchlist_job_id": 17}},
    ],
)
async def test_invalid_request_never_reaches_writer(step_scheduler, fields, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(step_scheduler, "create", lambda **kwargs: pytest.fail("invalid admission"))
    target = SimpleNamespace(owner_id="41", tenant_id="default", is_active=True, definition_json="{}")
    result = await run_schedule_workflow_adapter(
        {"workflow_id": "7", **fields}, {"user_id": "41", "get_scheduled_definition": lambda _: target}
    )
    assert result == {"scheduled": False, "error": "schedule_workflow_error"}


async def test_missed_once_is_retired_after_grace(store):
    service, reader, _, config = store
    past = (datetime.now(timezone.utc) - timedelta(days=1)).replace(microsecond=0).isoformat()
    sid = service.create(
        user_id="41",
        tenant_id="team",
        name=None,
        workflow_id=int(config["workflow_id"]),
        cron=json.dumps({"once": past}),
        timezone="UTC",
        enabled=True,
        inputs={},
        run_mode="async",
        validation_mode="block",
        next_run_at=past,
    )
    service._aps = AsyncIOScheduler(timezone="UTC")
    service._aps.start(paused=True)
    try:
        service._add_job(reader.get_schedule(sid), 41)
        assert not reader.get_schedule(sid).enabled
        assert service._aps.get_job(sid) is None
    finally:
        service._aps.shutdown(wait=False)


async def test_final_batch_confirmation_waits_for_earlier_admission(store):
    service, reader, ctx, config = store
    result = await run_schedule_workflow_adapter({**config, "schedule": "* * * * *"}, ctx)
    row = reader.get_schedule(result["schedule_id"])
    first = datetime.now(timezone.utc).replace(microsecond=0)
    last = (first + timedelta(minutes=1)).isoformat()
    db = service._get_db(41)
    assert db.advance_dispatch_cursor(row, None, first.isoformat())
    db.confirm_dispatch_batch(row, last, None)
    assert reader.get_schedule(row.id).enabled
    db.confirm_dispatch_batch(row, first.isoformat(), last)
    assert not reader.get_schedule(row.id).enabled


@pytest.mark.parametrize("one_time", [True, False])
async def test_reactivate_stored_step_without_accepting_internal_cron_input(store, one_time):
    """A disabled step keeps its original deadline when its owner enables it through the API."""
    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import scheduler_workflows
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    svc, reader, ctx, config = store
    if one_time:
        config.update(delay_seconds=3600)
    else:
        end = datetime.now(timezone.utc) + timedelta(days=3)
        config.update(schedule="0 9 * * *", end_date=end.isoformat())
    result = await run_schedule_workflow_adapter({**config, "enabled": False}, ctx)
    row = reader.get_schedule(result["schedule_id"])
    assert not row.enabled and row.next_run_at is None
    app = FastAPI()
    app.include_router(scheduler_workflows.router)
    app.dependency_overrides[scheduler_workflows.get_request_user] = lambda: User(
        id=41, username="owner", is_active=True, tenant_id="team"
    )
    app.dependency_overrides[scheduler_workflows.get_auth_principal] = lambda: scheduler_workflows.AuthPrincipal(
        kind="user", user_id=41
    )
    url = f"/api/v1/scheduler/workflows/{row.id}"
    svc._aps = AsyncIOScheduler(timezone="UTC")
    svc._aps.start(paused=True)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for change in ({"cron": row.cron}, {"timezone": "Invalid/Zone"}):
                rejected = await client.patch(url, json={**change, "enabled": True})
                assert rejected.status_code == 422, rejected.text
                assert reader.get_schedule(row.id) == row
                assert svc._aps.get_job(row.id) is None
            response = await client.patch(url, json={"enabled": True})
            assert response.status_code == 200, response.text
            job = svc._aps.get_job(row.id)
            assert datetime.fromisoformat(reader.get_schedule(row.id).next_run_at) == job.next_run_time
            # A separate API process may read the row before the leader records the next fire.
            reader.update_schedule(row.id, {"next_run_at": None})
            assert reader.get_schedule(row.id).next_run_at is None
            fetched = await client.get(url)
            assert fetched.status_code == 200, fetched.text
            assert datetime.fromisoformat(fetched.json()["next_run_at"]) == job.next_run_time
        saved = reader.get_schedule(row.id)
        assert saved.enabled and saved.cron == row.cron
        assert datetime.fromisoformat(saved.next_run_at) == job.next_run_time
        if one_time:
            assert job.next_run_time == datetime.fromisoformat(json.loads(row.cron)["once"])
        else:
            assert job.trigger.end_date == end
    finally:
        svc._aps.shutdown(wait=False)


@pytest.mark.parametrize("one_time", [True, False])
async def test_terminal_finite_schedule_allows_virtual_key_until_owner_disables(store, monkeypatch, one_time):
    """A naturally retired final occurrence can still mint its virtual key, while owner disablement blocks it."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ import blocked_owners
    from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import (
        TERMINAL_DISPATCH_CURSOR,
        WorkflowsSchedulerDB,
    )
    from tldw_Server_API.app.core.Workflows import scheduled_credentials

    service, reader, ctx, config = store
    if one_time:
        config.update(delay_seconds=3600)
    else:
        end = datetime.now(timezone.utc) + timedelta(days=3)
        config.update(schedule="0 9 * * *", end_date=end.isoformat())
    result = await run_schedule_workflow_adapter(config, ctx)
    sid = result["schedule_id"]
    row = reader.get_schedule(sid)
    assert row is not None
    db = service._get_db(41)
    first = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    assert db.advance_dispatch_cursor(row, None, first)
    db.confirm_dispatch_batch(row, first, None)
    retired = reader.get_schedule(sid)
    assert retired is not None
    assert not retired.enabled
    assert retired.dispatch_cursor == TERMINAL_DISPATCH_CURSOR

    monkeypatch.setenv("WORKFLOWS_MINT_VIRTUAL_KEYS", "true")
    monkeypatch.setattr(WorkflowsSchedulerDB, "lookup_for_worker", staticmethod(lambda _uid, _sid: reader.get_schedule(_sid)))

    async def _not_blocked(_owner: int) -> bool:
        return False

    monkeypatch.setattr(blocked_owners, "owner_blocked_async", _not_blocked)
    run = SimpleNamespace(
        user_id="41",
        tenant_id=retired.tenant_id,
        workflow_id=retired.workflow_id,
        validation_mode=retired.validation_mode,
    )
    inputs = json.loads(retired.inputs_json)
    secrets = await scheduled_credentials.scheduled_run_secrets(sid, run, retired.run_mode, inputs)
    assert "jwt" in secrets and secrets["jwt"]

    # Metadata-only rename preserves TERMINAL_DISPATCH_CURSOR and virtual-key authority.
    assert service.update(sid, {"name": "Retired schedule"}, user_id=41)
    renamed = reader.get_schedule(sid)
    assert renamed is not None and renamed.dispatch_cursor == TERMINAL_DISPATCH_CURSOR
    secrets_after_rename = await scheduled_credentials.scheduled_run_secrets(sid, run, retired.run_mode, inputs)
    assert "jwt" in secrets_after_rename and secrets_after_rename["jwt"]

    # Expired post-retirement grace window revokes virtual-key minting even before manual disablement.
    stale_time = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    db.backend.execute(
        "UPDATE workflow_schedules SET updated_at = ? WHERE id = ?",
        (stale_time, sid),
    )
    with pytest.raises(RuntimeError, match="Scheduled workflow credential unavailable"):
        await scheduled_credentials.scheduled_run_secrets(sid, run, retired.run_mode, inputs)
    db.backend.execute(
        "UPDATE workflow_schedules SET updated_at = ? WHERE id = ?",
        (datetime.now(timezone.utc).isoformat(), sid),
    )

    # Owner disablement clears TERMINAL_DISPATCH_CURSOR and blocks credential minting.
    assert service.update(sid, {"enabled": False}, user_id=41)
    disabled = reader.get_schedule(sid)
    assert disabled is not None and disabled.dispatch_cursor is None
    with pytest.raises(RuntimeError, match="Scheduled workflow credential unavailable"):
        await scheduled_credentials.scheduled_run_secrets(sid, run, retired.run_mode, inputs)


async def test_reenabling_expired_finite_schedule_rejected_with_422(store):
    """Re-enabling an expired one-time schedule via API or service fails closed with 422."""
    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints import scheduler_workflows
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
    from tldw_Server_API.app.services.workflows_scheduler import InvalidScheduleTiming

    svc, reader, ctx, config = store
    result = await run_schedule_workflow_adapter({**config, "delay_seconds": 3600, "enabled": False}, ctx)
    sid = result["schedule_id"]
    past_cron = json.dumps({"once": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()})
    svc._get_db(41).backend.execute(
        "UPDATE workflow_schedules SET cron = ? WHERE id = ?",
        (past_cron, sid),
    )

    with pytest.raises(InvalidScheduleTiming, match="no future occurrence"):
        svc.update(sid, {"enabled": True}, user_id=41)

    app = FastAPI()
    app.include_router(scheduler_workflows.router)
    app.dependency_overrides[scheduler_workflows.get_request_user] = lambda: User(
        id=41, username="owner", is_active=True, tenant_id="team"
    )
    app.dependency_overrides[scheduler_workflows.get_auth_principal] = lambda: scheduler_workflows.AuthPrincipal(
        kind="user", user_id=41
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.patch(f"/api/v1/scheduler/workflows/{sid}", json={"enabled": True})
    assert resp.status_code == 422
    assert "future occurrence" in resp.text
    refreshed = reader.get_schedule(sid)
    assert refreshed is not None and not refreshed.enabled
