"""Publish reminder inbox entries and their completion receipts in the owner's Collections DB."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger

from tldw_Server_API.app.core.config_sections.calendar import reminders_scheduler_timezone
from tldw_Server_API.app.core.DB_Management.Collections_DB import (
    CollectionsDatabase,
    ReminderTaskRow,
    ReminderTaskRunRow,
)
from tldw_Server_API.app.core.Jobs.worker_owner import resolve_worker_owner

REMINDERS_DOMAIN = "notifications"
REMINDER_JOB_TYPE = "reminder_due"


class InvalidReminderJob(ValueError):
    """The job has no valid owner, reminder ID or scheduled slot."""


def _utc_time(value: str, zone: str = "UTC") -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(zone))
    return parsed.astimezone(timezone.utc)


def _resolve_user_id(job: dict[str, Any], payload: dict[str, Any]) -> int:
    return int(resolve_worker_owner(job, payload))


def _matches_slot(task: ReminderTaskRow, slot: datetime) -> bool:
    zone = task.timezone or reminders_scheduler_timezone()
    try:
        if task.schedule_kind == "one_time":
            return bool(task.run_at and _utc_time(task.run_at, zone) == slot)
        trigger = CronTrigger.from_crontab(task.cron or "", timezone=zone)
        fire = trigger.get_next_fire_time(None, slot)
        return fire is not None and fire.astimezone(timezone.utc) == slot
    except (ValueError, KeyError):
        return False


def _open_slot_run(
    db: CollectionsDatabase,
    conn: Any,
    task_id: str,
    job_id: str | None,
    scheduled_for: str,
    slot: datetime,
    legacy: bool,
    now: str,
) -> ReminderTaskRunRow:
    """Reuse the old seconds-only receipt only if it identifies this same instant."""
    key = slot.isoformat()
    if legacy or not slot.microsecond:
        seconds_key = slot.replace(microsecond=0).isoformat()
        try:
            existing = db.get_reminder_task_run_by_slot(task_id=task_id, run_slot_key=seconds_key, connection=conn)
        except KeyError:
            existing = None
        if existing:
            if not existing.scheduled_for or _utc_time(existing.scheduled_for) == slot:
                return existing
            # A legacy fractional slot can already occupy the new timer's whole-second key.
            key = slot.isoformat(timespec="microseconds")
    return db.create_reminder_task_run(
        task_id=task_id,
        scheduled_for=scheduled_for,
        job_id=job_id,
        run_slot_utc=slot.isoformat(),
        run_slot_key=key,
        status="running",
        started_at=now,
        connection=conn,
    )


async def handle_reminder_job(
    job: dict[str, Any],
    *,
    collections_db: CollectionsDatabase | None = None,
    failure: str | None = None,
) -> dict[str, Any]:
    """Commit or replay a slot, including a terminal execution failure, before acknowledging Jobs."""
    payload = job.get("payload") or {}
    try:
        task_id = str(payload["task_id"] or "").strip()
        if not task_id:
            raise ValueError("empty task_id")
        owner = _resolve_user_id(job, payload)
        slot = _utc_time(payload["scheduled_for"])
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise InvalidReminderJob("Invalid reminder task, owner or scheduled slot") from exc

    if collections_db is not None and str(collections_db.user_id) != str(owner):
        raise InvalidReminderJob("reminder store owner mismatch")
    job_id = str(job["id"]) if job.get("id") is not None else None
    claimed_at = payload.get("claimed_at")
    storage = nullcontext(collections_db) if collections_db is not None else CollectionsDatabase.for_user(owner)
    with storage as db, db.reminder_transaction() as conn:
        # SQLite starts BEGIN IMMEDIATE. PostgreSQL locks the task before inspecting
        # the receipt, so edits and competing deliveries have one observable order.
        try:
            task = db.get_reminder_task(task_id, connection=conn, for_update=True)
        except KeyError:
            task = None
        now = datetime.now(timezone.utc).isoformat()
        run = _open_slot_run(db, conn, task_id, job_id, payload["scheduled_for"], slot, claimed_at is None, now)
        result = {"task_id": task_id, "run_id": run.id}
        matches = task is not None and _matches_slot(task, slot)
        owns_claim = task is not None and (claimed_at is None or claimed_at == task.last_run_at)
        legacy_start = run.started_at or run.completed_at
        if task and claimed_at is None and legacy_start and task.last_run_at:
            owns_claim = _utc_time(task.last_run_at) <= _utc_time(legacy_start)
        if run.status in {"succeeded", "skipped", "failed"}:
            # A pre-transaction worker could commit the run and crash with its parent
            # queued. A later scheduler claim must survive a replay of that old job.
            if (
                claimed_at is None
                and task
                and owns_claim
                and task.last_status in {"queued", "running"}
                and task.last_run_at
                and run.completed_at
            ):
                db.finish_reminder_task_slot(
                    task_id,
                    status=run.status,
                    completed_at=run.completed_at,
                    disable=matches and task.schedule_kind == "one_time",
                    connection=conn,
                )
            return {**result, "status": run.status, "deduped": True}

        dedupe_key = f"task:{task_id}:{run.run_slot_key}"
        # Before delivery was atomic, the inbox insert could survive a crash on its own.
        prior = db.get_notification_by_dedupe_key(dedupe_key, connection=conn) if claimed_at is None else None
        if prior is None and claimed_at is None and slot.microsecond:
            seconds_dedupe_key = f"task:{task_id}:{slot.replace(microsecond=0).isoformat()}"
            prior = db.get_notification_by_dedupe_key(seconds_dedupe_key, connection=conn)
        reason = None
        status = "skipped"
        if prior:
            result["notification_id"] = prior.id
            status = "succeeded"
        elif not task:
            reason = "task_missing"
        elif not task.enabled:
            reason = "task_disabled"
        elif not matches or (task.schedule_kind == "one_time" and not owns_claim):
            reason = "schedule_changed"
        elif failure is not None:
            reason = failure
            status = "failed"
        elif not db.get_notification_preferences(connection=conn).reminder_enabled:
            reason = "reminder_notifications_disabled"
        else:
            notification = db.create_user_notification(
                kind="reminder_due",
                title=task.title,
                message=task.body or "",
                severity="info",
                source_task_id=task.id,
                source_task_run_id=run.id,
                source_job_id=job_id,
                source_domain=REMINDERS_DOMAIN,
                source_job_type=REMINDER_JOB_TYPE,
                link_type=task.link_type,
                link_id=task.link_id,
                link_url=task.link_url,
                dedupe_key=dedupe_key,
                connection=conn,
            )
            result["notification_id"] = notification.id
            status = "succeeded"
        if reason is not None:
            result["reason"] = reason

        db.update_reminder_task_run_status(
            run_id=run.id,
            status=status,
            error=reason,
            completed_at=now,
            connection=conn,
        )
        if task and owns_claim:
            db.finish_reminder_task_slot(
                task_id,
                status=status,
                completed_at=now,
                disable=matches and task.schedule_kind == "one_time",
                connection=conn,
            )
        return {**result, "status": status}


__all__ = ["REMINDERS_DOMAIN", "REMINDER_JOB_TYPE", "InvalidReminderJob", "handle_reminder_job"]
