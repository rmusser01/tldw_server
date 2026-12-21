from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Jobs.worker_owner import resolve_worker_owner

REMINDERS_DOMAIN = "notifications"
REMINDER_JOB_TYPE = "reminder_due"


def _payload_as_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    return {}


def _normalize_iso_utc(value: str | None) -> str:
    if not value:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        parsed = datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def _resolve_user_id(job: dict[str, Any], payload: dict[str, Any]) -> int:
    return int(resolve_worker_owner(job, payload))


def _task_run_completion_patch(task: Any, *, now_iso: str, last_status: str) -> dict[str, Any]:
    """Build the task state patch shared by completed and skipped runs."""
    patch: dict[str, Any] = {
        "last_run_at": now_iso,
        "last_status": last_status,
    }
    if task.schedule_kind == "one_time":
        patch["enabled"] = False
        patch["next_run_at"] = None
    return patch


async def handle_reminder_job(
    job: dict[str, Any],
    *,
    collections_db: CollectionsDatabase | None = None,
) -> dict[str, Any]:
    payload = _payload_as_dict(job.get("payload"))
    task_id = str(payload.get("task_id") or "").strip()
    if not task_id:
        raise ValueError("missing task_id")
    user_id = _resolve_user_id(job, payload)
    run_slot_utc = _normalize_iso_utc(payload.get("scheduled_for"))
    run_slot_key = run_slot_utc
    now_iso = datetime.now(timezone.utc).isoformat()

    cdb = collections_db or CollectionsDatabase.for_user(user_id=user_id)
    if str(cdb.user_id) != str(user_id):
        raise ValueError("reminder store owner mismatch")
    job_id = str(job["id"]) if job.get("id") is not None else None
    with cdb.reminder_transaction() as connection:
        run = cdb.create_reminder_task_run(
            task_id=task_id,
            scheduled_for=payload.get("scheduled_for"),
            job_id=job_id,
            run_slot_utc=run_slot_utc,
            run_slot_key=run_slot_key,
            status="running",
            started_at=now_iso,
            connection=connection,
        )
        if run.status in {"succeeded", "skipped"}:
            return {"status": run.status, "task_id": task_id, "run_id": run.id, "deduped": True}

        # A cancellation that wins this lock suppresses even a previously queued job.
        try:
            task = cdb.get_reminder_task(task_id, connection=connection, for_update=True)
        except KeyError:
            task = None

        reason = None
        if task is None:
            reason = "task_missing"
        elif not task.enabled:
            reason = "task_disabled"
        elif not cdb.get_notification_preferences(connection=connection).reminder_enabled:
            reason = "reminder_notifications_disabled"

        result: dict[str, Any] = {"task_id": task_id, "run_id": run.id}
        if reason is not None:
            status = "skipped"
            result["reason"] = reason
        else:
            notification = cdb.create_user_notification(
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
                dedupe_key=f"task:{task_id}:{run_slot_utc}",
                connection=connection,
            )
            result["notification_id"] = notification.id
            status = "succeeded"
        cdb.update_reminder_task_run_status(
            run_id=run.id,
            status=status,
            error=reason,
            completed_at=datetime.now(timezone.utc).isoformat(),
            connection=connection,
        )
        if task is not None:
            cdb.update_reminder_task(
                task_id, _task_run_completion_patch(task, now_iso=now_iso, last_status=status), connection=connection
            )
    logger.info("Reminder job {}: task_id={} run_id={} reason={}", status, task_id, run.id, reason)
    return {"status": status, **result}


__all__ = [
    "REMINDERS_DOMAIN",
    "REMINDER_JOB_TYPE",
    "handle_reminder_job",
]
