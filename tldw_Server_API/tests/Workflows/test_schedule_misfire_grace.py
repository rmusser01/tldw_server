"""Round-trip misfire grace and exercise actual APScheduler cron delivery."""

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest
from apscheduler.events import EVENT_JOB_EXECUTED, EVENT_JOB_MISSED
from apscheduler.executors import base as executor_base
from apscheduler.schedulers import base as scheduler_base
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from tldw_Server_API.app.services import recurring_cron, workflows_scheduler

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", "postgres"])
def schedule_store(request, monkeypatch, tmp_path):
    if request.param == "postgres":
        monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", request.getfixturevalue("pg_temp_db")["dsn"])
    else:
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(tmp_path / "timer.db"))
    return workflows_scheduler._WFRecurringScheduler()


def create_timer(service, kind, **kwargs):
    return service.create(
        tenant_id="test", user_id="43", workflow_id=1, name=kind,
        cron="* * * * *", timezone="UTC", inputs={}, run_mode="async",
        validation_mode="block", enabled=True,
        acp_config_json='{"prompt":"read"}' if kind == "acp" else None,
        **kwargs,
    )


@pytest.mark.parametrize("kind", ["workflow", "acp"])
async def test_schedule_grace_round_trip(schedule_store, kind):
    db = schedule_store._get_db(43)
    sid = create_timer(schedule_store, kind)
    assert db.get_schedule(sid).misfire_grace_sec == 300
    for stored, expected in [(0, 0), (63, 63), (None, 300)]:
        assert db.update_schedule(sid, {"misfire_grace_sec": stored})
        assert db.get_schedule(sid).misfire_grace_sec == expected
        assert db.list_schedules(tenant_id="test", user_id="43")[0].misfire_grace_sec == expected
        assert db.list_all_schedules(user_id="43")[0].misfire_grace_sec == expected


@pytest.mark.parametrize("kind", ["workflow", "acp"])
@pytest.mark.parametrize("grace,late_by,expected", [
    (0, timedelta(microseconds=999999), EVENT_JOB_EXECUTED),
    (0, timedelta(seconds=1), EVENT_JOB_MISSED),
    (10, timedelta(seconds=9), EVENT_JOB_EXECUTED),
    (10, timedelta(seconds=11), EVENT_JOB_MISSED),
])
async def test_live_fire_and_restart(schedule_store, monkeypatch, kind, grace, late_by, expected):
    """An expired live slot is acknowledged, and restart observes the same cutoff."""
    due = datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc)
    now = due - timedelta(seconds=2)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    for module in (workflows_scheduler, recurring_cron, scheduler_base, executor_base):
        monkeypatch.setattr(module, "datetime", Clock)
    sid = create_timer(schedule_store, kind, misfire_grace_sec=grace)
    assert schedule_store.get(sid).misfire_grace_sec == grace
    for restart in (False, True):
        service = workflows_scheduler._WFRecurringScheduler()
        # The live scheduler confirms the dispatch cursor only while it owns the cron lease.
        leadership = Mock(is_leader=AsyncMock(return_value=True))
        service._core_scheduler = Mock(leader_election=leadership)
        timer = recurring_cron.RecurringCronExecutor(service._confirm_cron_batch)
        service._cron_executor = timer
        service._aps = AsyncIOScheduler(timezone="UTC", executors={"default": timer})
        service._aps.start(paused=True)
        events = asyncio.Queue()
        service._aps.add_listener(events.put_nowait, EVENT_JOB_MISSED | EVENT_JOB_EXECUTED)
        callback = AsyncMock(return_value=True)
        monkeypatch.setattr(service, "_run_acp_schedule" if kind == "acp" else "_run_schedule", callback)
        register = service._add_acp_job if kind == "acp" else service._add_job
        try:
            if restart:
                # Simulate a different unacknowledged slot recovered after downtime.
                due += timedelta(minutes=1)
                now = due + late_by
            register(service.get(sid), 43)
            job = service._aps.get_job(sid)
            assert job is not None
            if restart and expected == EVENT_JOB_MISSED:
                assert job.next_run_time == due + timedelta(minutes=1)
                assert service.get(sid).dispatch_cursor == job.next_run_time.isoformat()
                callback.assert_not_awaited()
                continue
            assert job.next_run_time == due
            if not restart:
                # A live edit keeps the pending slot but switches the cutoff.
                assert service.update(sid, {"misfire_grace_sec": 12 if grace == 0 else 0})
                assert service.update(sid, {"misfire_grace_sec": grace})
                assert service._aps.get_job(sid).next_run_time == due
            now = due + late_by
            service._aps.resume()
            event = await asyncio.wait_for(events.get(), timeout=5)
            assert event.code == expected
            await asyncio.gather(*service._confirmations)
            leadership.is_leader.assert_awaited_with(workflows_scheduler._CRON_LEASE)
            assert service.get(sid).dispatch_cursor == (due + timedelta(minutes=1)).isoformat()
            if expected == EVENT_JOB_MISSED:
                callback.assert_not_awaited()
            else:
                callback.assert_awaited_once()
                assert callback.await_args.kwargs["scheduled_for"] == due
        finally:
            service._aps.shutdown(wait=False)
            await asyncio.sleep(0)
