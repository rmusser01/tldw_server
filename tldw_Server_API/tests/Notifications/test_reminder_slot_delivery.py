"""Exercise the scheduler, Collections receipts and worker at real commit boundaries."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.exceptions import StorageUnavailableError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Reminders.reminder_jobs import handle_reminder_job
from tldw_Server_API.app.services import reminder_jobs_worker, reminders_scheduler
from tldw_Server_API.app.services.jobs_notifications_service import JobsNotificationsService

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
DUE = datetime(2026, 2, 1, 12, tzinfo=timezone.utc)
NEXT = DUE + timedelta(minutes=1)


@pytest.fixture()
def scheduled(tmp_path, monkeypatch):
    """Enqueue through the real scheduler with a controllable clock and isolated Jobs/Collections."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0")
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(tmp_path), raising=False)
    clock = Mock(wraps=datetime)
    clock.now.side_effect = lambda tz: DUE.astimezone(tz)
    monkeypatch.setattr(reminders_scheduler, "datetime", clock)
    db = CollectionsDatabase.for_user(111)
    scheduler = reminders_scheduler._RemindersScheduler()

    async def enqueue(task_id, *, acquire=True):
        await scheduler._run_task_schedule(task_id, 111)
        if not acquire:
            jobs = scheduler._jobs.list_jobs(domain="notifications", job_type="reminder_due")
            matching = [j for j in jobs if (j.get("payload") or {}).get("task_id") == task_id]
            assert matching
            return matching[-1]
        job = scheduler._jobs.acquire_next_job(
            domain="notifications", queue="default", worker_id="fixture", lease_seconds=120
        )
        assert job is not None
        return job

    yield db, clock, enqueue
    db.close()


def make_task(db, kind="recurring"):
    task_id = db.create_reminder_task(
        title="Call",
        body="at noon",
        schedule_kind=kind,
        run_at="2026-02-01T07:00:00" if kind == "one_time" else None,
        cron="* * * * *" if kind == "recurring" else None,
        timezone="America/New_York",
    )
    db.update_reminder_task(task_id, {"next_run_at": DUE.isoformat()})
    return task_id


@pytest.mark.parametrize("edit", ["move", "disable", "change_cron"])
async def test_queued_job_rechecks_current_slot(scheduled, edit):
    db, clock, enqueue = scheduled
    task_id = make_task(db, "recurring" if edit == "change_cron" else "one_time")
    job = await enqueue(task_id)
    patch = {
        "move": {"run_at": NEXT.isoformat(), "next_run_at": NEXT.isoformat()},
        "disable": {"enabled": False, "next_run_at": None},
        "change_cron": {"cron": "1 * * * *", "next_run_at": NEXT.isoformat()},
    }[edit]
    db.update_reminder_task(task_id, patch)
    result = await handle_reminder_job(job, collections_db=db)
    assert result["status"] == "skipped"
    assert db.list_user_notifications() == []
    task = db.get_reminder_task(task_id)
    assert task.next_run_at == patch["next_run_at"]
    if edit != "disable":
        assert task.enabled
        clock.now.side_effect = lambda tz: NEXT.astimezone(tz)
        replacement = await enqueue(task_id)
        assert (await handle_reminder_job(replacement, collections_db=db))["status"] == "succeeded"


@pytest.mark.parametrize(
    "point", ["INSERT INTO user_notifications", "UPDATE reminder_task_runs", "UPDATE reminder_tasks SET"]
)
async def test_interrupted_slot_rolls_back_then_retries_and_schedules_next(scheduled, monkeypatch, point):
    db, clock, enqueue = scheduled
    task_id = make_task(db)
    job = await enqueue(task_id)
    original = db.backend.execute

    def interrupt(query, *args, **kwargs):
        if query.startswith(point) and point == "UPDATE reminder_tasks SET":
            raise RuntimeError("simulated interruption")
        result = original(query, *args, **kwargs)
        if query.startswith(point):
            raise RuntimeError("simulated interruption")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(db.backend, "execute", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            await handle_reminder_job(job, collections_db=db)
    assert db.list_user_notifications() == []
    assert db.get_reminder_task(task_id).last_status == "queued"
    assert (await handle_reminder_job(job, collections_db=db))["status"] == "succeeded"
    assert (await handle_reminder_job(job, collections_db=db))["deduped"]
    assert len(db.list_user_notifications()) == 1
    assert db.get_reminder_task(task_id).last_status == "succeeded"
    assert db.get_reminder_task_run_by_slot(task_id=task_id, run_slot_key=DUE.isoformat()).status == "succeeded"
    clock.now.side_effect = lambda tz: NEXT.astimezone(tz)
    assert (await enqueue(task_id))["payload"]["scheduled_for"] == NEXT.isoformat()


async def test_already_committed_legacy_run_repairs_only_its_queued_parent(scheduled):
    db, clock, enqueue = scheduled
    task_id = make_task(db)
    job = await enqueue(task_id)
    job["payload"].pop("claimed_at", None)  # Before claim timestamps were attached to Jobs.
    run = db.create_reminder_task_run(
        task_id=task_id,
        job_id=str(job["id"]),
        scheduled_for=DUE.isoformat(),
        run_slot_utc=DUE.isoformat(),
        run_slot_key=DUE.isoformat(),
        status="succeeded",
        completed_at=(DUE + timedelta(seconds=1)).isoformat(),
    )
    db.create_user_notification(
        kind="reminder_due",
        title="Call",
        message="",
        severity="info",
        source_task_run_id=run.id,
        dedupe_key=f"task:{task_id}:{DUE.isoformat()}",
    )
    assert (await handle_reminder_job(job, collections_db=db))["deduped"]
    assert db.get_reminder_task(task_id).last_status == "succeeded"
    clock.now.side_effect = lambda tz: NEXT.astimezone(tz)
    await enqueue(task_id)
    assert (await handle_reminder_job(job, collections_db=db))["deduped"]
    assert db.get_reminder_task(task_id).last_status == "queued"
    assert len(db.list_user_notifications()) == 1


async def test_preference_changes_apply_once_per_slot_and_other_preferences_stay_independent(scheduled):
    db, clock, enqueue = scheduled
    task_id = make_task(db)
    first = await enqueue(task_id)
    db.update_notification_preferences(reminder_enabled=False, job_completed_enabled=False, job_failed_enabled=True)
    assert (await handle_reminder_job(first, collections_db=db))["status"] == "skipped"
    assert db.get_reminder_task(task_id).last_status == "skipped"
    assert db.list_user_notifications() == []
    db.update_notification_preferences(reminder_enabled=True)
    assert (await handle_reminder_job(first, collections_db=db))["status"] == "skipped"
    clock.now.side_effect = lambda tz: NEXT.astimezone(tz)
    second = await enqueue(task_id)
    assert (await handle_reminder_job(second, collections_db=db))["status"] == "succeeded"
    assert (await handle_reminder_job(second, collections_db=db))["deduped"]
    service = JobsNotificationsService(bridge_state_user_id=111, lease_owner_id="test")
    event = {"id": 12, "job_id": 47, "owner_user_id": "111", "domain": "chatbooks", "job_type": "export"}
    assert await service.process_event({**event, "event_type": "job.completed"}) is None
    await service.process_event({**event, "event_type": "job.failed"})
    assert sorted(row.kind for row in db.list_user_notifications()) == ["job_failed", "reminder_due"]


async def test_polling_survives_store_errors_and_releases_failed_task(scheduled, monkeypatch):
    db, clock, enqueue = scheduled
    task_id = make_task(db)
    failed = await enqueue(task_id, acquire=False)
    succeeding = await enqueue(make_task(db, "one_time"), acquire=False)
    stop = asyncio.Event()
    real_jm = JobManager()
    starts, acquires = 0, 0
    orig_acquire = real_jm.acquire_next_job
    orig_complete = real_jm.complete_job

    def open_manager():
        nonlocal starts
        starts += 1
        if starts == 1:
            raise sqlite3.OperationalError("jobs store starting")
        return real_jm

    def flaky_acquire(*args, **kwargs):
        nonlocal acquires
        acquires += 1
        if acquires == 1:
            raise DatabaseError("store busy")
        return orig_acquire(*args, **kwargs)

    def finish_complete(*args, **kwargs):
        res = orig_complete(*args, **kwargs)
        stop.set()
        return res

    real_jm.acquire_next_job = flaky_acquire
    real_jm.complete_job = finish_complete
    original = CollectionsDatabase.create_user_notification

    def insert(self, **kwargs):
        if kwargs.get("source_task_id") == task_id:
            raise ValueError("terminal delivery failure")
        return original(self, **kwargs)

    monkeypatch.setattr(reminder_jobs_worker, "JobManager", open_manager)
    monkeypatch.setattr(CollectionsDatabase, "create_user_notification", insert)
    await asyncio.wait_for(reminder_jobs_worker.run_reminder_jobs_worker(stop), timeout=5)
    assert starts == 2
    assert real_jm.get_job(failed["id"])["status"] == "failed"
    assert real_jm.get_job(succeeding["id"])["status"] == "completed"
    assert db.get_reminder_task(task_id).last_status == "failed"
    assert db.get_reminder_task_run_by_slot(task_id=task_id, run_slot_key=DUE.isoformat()).status == "failed"
    clock.now.side_effect = lambda tz: NEXT.astimezone(tz)
    assert (await enqueue(task_id))["payload"]["scheduled_for"] == NEXT.isoformat()


async def test_legacy_insert_replays_after_preference_change(scheduled):
    db, _, enqueue = scheduled
    task_id = make_task(db)
    job = await enqueue(task_id)
    job["payload"].pop("claimed_at", None)
    run = db.create_reminder_task_run(
        task_id=task_id,
        job_id=str(job["id"]),
        scheduled_for=DUE.isoformat(),
        run_slot_utc=DUE.isoformat(),
        run_slot_key=DUE.isoformat(),
        status="running",
        started_at=DUE.isoformat(),
    )
    original = db.create_user_notification(
        kind="reminder_due",
        title="Call",
        message="",
        severity="info",
        source_task_run_id=run.id,
        dedupe_key=f"task:{task_id}:{DUE.isoformat()}",
    )
    db.update_notification_preferences(reminder_enabled=False)
    result = await handle_reminder_job(job, collections_db=db)
    assert (result["status"], result["notification_id"]) == ("succeeded", original.id)
    assert db.get_reminder_task(task_id).last_status == "succeeded"
    assert [notification.id for notification in db.list_user_notifications()] == [original.id]


async def test_store_retry_and_lost_jobs_acknowledgement_replay_one_inbox_entry(scheduled, monkeypatch):
    db, _, enqueue = scheduled
    task_id = make_task(db, "one_time")
    queued = await enqueue(task_id, acquire=False)
    stop = asyncio.Event()
    real_jm = JobManager()
    orig_complete = real_jm.complete_job
    original = CollectionsDatabase.create_user_notification
    inserts, completes = 0, 0

    def insert(self, **kwargs):
        nonlocal inserts
        inserts += 1
        if inserts == 1:
            raise sqlite3.OperationalError("temporary delivery store fault")
        return original(self, **kwargs)

    def acknowledge(job_id, *args, **kwargs):
        nonlocal completes
        completes += 1
        if completes == 1:
            with sqlite3.connect(real_jm.db_path) as conn:
                conn.execute("UPDATE jobs SET leased_until = '2000-01-01 00:00:00' WHERE id = ?", (job_id,))
                conn.commit()
            raise sqlite3.OperationalError("ack unavailable")
        res = orig_complete(job_id, *args, **kwargs)
        stop.set()
        return res

    real_jm.complete_job = acknowledge
    monkeypatch.setattr(reminder_jobs_worker, "JobManager", lambda: real_jm)
    monkeypatch.setattr(CollectionsDatabase, "create_user_notification", insert)
    await asyncio.wait_for(reminder_jobs_worker.run_reminder_jobs_worker(stop), timeout=5)
    finished = real_jm.get_job(queued["id"])
    assert finished["status"] == "completed"
    assert finished["retry_count"] >= 2
    assert inserts == 2
    assert completes == 2
    assert len(db.list_user_notifications()) == 1
    assert db.get_reminder_task(task_id).last_status == "succeeded"


async def test_worker_retries_storage_unavailable_and_handles_null_retry_fields(scheduled, monkeypatch):
    db, _, enqueue = scheduled
    task_id = make_task(db, "one_time")
    queued = await enqueue(task_id, acquire=False)
    stop = asyncio.Event()
    real_jm = JobManager()
    orig_acquire = real_jm.acquire_next_job
    orig_complete = real_jm.complete_job
    orig_for_user = CollectionsDatabase.for_user
    opens = 0

    def acquire_with_null_retry(*args, **kwargs):
        job = orig_acquire(*args, **kwargs)
        if job is not None and opens == 0:
            job["retry_count"] = None
        return job

    def flaky_for_user(cls, user_id, *args, **kwargs):
        nonlocal opens
        opens += 1
        if opens == 1:
            raise StorageUnavailableError("storage_unavailable")
        return orig_for_user(user_id, *args, **kwargs)

    def finish_complete(*args, **kwargs):
        res = orig_complete(*args, **kwargs)
        stop.set()
        return res

    real_jm.acquire_next_job = acquire_with_null_retry
    real_jm.complete_job = finish_complete
    monkeypatch.setattr(reminder_jobs_worker, "JobManager", lambda: real_jm)
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(flaky_for_user))
    await asyncio.wait_for(reminder_jobs_worker.run_reminder_jobs_worker(stop), timeout=5)
    finished = real_jm.get_job(queued["id"])
    assert opens == 2
    assert finished["status"] == "completed"
    assert finished["retry_count"] == 1
    assert len(db.list_user_notifications()) == 1
    assert db.get_reminder_task(task_id).last_status == "succeeded"


async def test_new_whole_second_slot_survives_an_older_fractional_slot_receipt(scheduled):
    db, _, enqueue = scheduled
    task_id = make_task(db, "one_time")
    old_slot = (DUE + timedelta(microseconds=250_000)).isoformat()
    db.create_reminder_task_run(
        task_id=task_id,
        job_id="42",
        scheduled_for=old_slot,
        run_slot_utc=DUE.isoformat(),
        run_slot_key=DUE.isoformat(),
        status="skipped",
    )
    job = await enqueue(task_id)
    assert (await handle_reminder_job(job, collections_db=db))["status"] == "succeeded"
    assert (await handle_reminder_job(job, collections_db=db))["deduped"]
    assert len(db.list_user_notifications()) == 1


async def test_new_recurring_slot_can_advance_while_an_older_job_awaits_recovery(scheduled):
    db, clock, enqueue = scheduled
    task_id = make_task(db)
    first = await enqueue(task_id)
    clock.now.side_effect = lambda tz: NEXT.astimezone(tz)
    second = await enqueue(task_id)
    assert (await handle_reminder_job(first, collections_db=db))["status"] == "succeeded"
    assert db.get_reminder_task(task_id).last_status == "queued"
    assert (await handle_reminder_job(second, collections_db=db))["status"] == "succeeded"
    assert (await handle_reminder_job(first, collections_db=db))["deduped"]
    assert len(db.list_user_notifications()) == 2
    assert db.get_reminder_task(task_id).last_status == "succeeded"
