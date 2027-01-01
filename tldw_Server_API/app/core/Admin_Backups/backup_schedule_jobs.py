from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.exceptions import ValidationError


BACKUP_SCHEDULE_DOMAIN = "admin_backups"
BACKUP_SCHEDULE_JOB_TYPE = "scheduled_backup"


def backup_schedule_queue() -> str:
    """Return the queue name for scheduled backup jobs."""
    queue = (os.getenv("ADMIN_BACKUP_JOBS_QUEUE") or "default").strip()
    return queue or "default"


def normalize_backup_schedule_slot(value: str | datetime) -> str:
    """Normalize a fire slot value to an ISO8601 UTC timestamp."""
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def build_backup_schedule_run_slot_key(*, schedule_id: str, scheduled_for: str | datetime) -> str:
    """Build the unique DB claim key for one schedule fire slot."""
    return f"{schedule_id}:{normalize_backup_schedule_slot(scheduled_for)}"


def build_backup_schedule_idempotency_key(*, schedule_id: str, scheduled_for: str | datetime) -> str:
    """Build the Jobs idempotency key for one schedule fire slot."""
    return f"backup_schedule:{build_backup_schedule_run_slot_key(schedule_id=schedule_id, scheduled_for=scheduled_for)}"


def build_backup_schedule_job_payload(
    *,
    schedule_id: str,
    run_id: str,
    scheduled_for: str | datetime,
    dataset: str,
    target_user_id: int | None,
    retention_count: int,
) -> dict[str, Any]:
    """Build the queued Jobs payload for a scheduled backup run."""
    return {
        "schedule_id": str(schedule_id),
        "run_id": str(run_id),
        "scheduled_for": normalize_backup_schedule_slot(scheduled_for),
        "dataset": str(dataset),
        "target_user_id": int(target_user_id) if target_user_id is not None else None,
        "retention_count": int(retention_count),
    }


def parse_backup_schedule_job_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a scheduled backup Jobs payload."""
    schedule_id = str(payload.get("schedule_id") or "").strip()
    run_id = str(payload.get("run_id") or "").strip()
    dataset = str(payload.get("dataset") or "").strip().lower()
    if not schedule_id:
        raise ValidationError("missing_schedule_id")
    if not run_id:
        raise ValidationError("missing_run_id")
    if not dataset:
        raise ValidationError("missing_dataset")
    try:
        scheduled_for = normalize_backup_schedule_slot(payload.get("scheduled_for"))
    except (TypeError, ValueError) as exc:
        raise ValidationError("invalid_scheduled_for") from exc
    target_user_id = payload.get("target_user_id")
    if target_user_id is not None:
        try:
            target_user_id = int(target_user_id)
        except (TypeError, ValueError) as exc:
            raise ValidationError("invalid_target_user_id") from exc
    try:
        retention_count = int(payload.get("retention_count") or 0)
    except (TypeError, ValueError) as exc:
        raise ValidationError("invalid_retention_count") from exc
    return {
        "schedule_id": schedule_id,
        "run_id": run_id,
        "scheduled_for": scheduled_for,
        "dataset": dataset,
        "target_user_id": target_user_id,
        "retention_count": retention_count,
    }


def completed_backup_job_result(job: dict[str, Any], *, schedule_id: str, run_id: str) -> dict[str, Any] | None:
    """Return matching terminal Jobs evidence for an archive completed before run receipts existed."""
    result = job.get("result")
    if job.get("status") != "completed" or not isinstance(result, dict):
        return None
    if (result.get("status"), result.get("schedule_id"), result.get("run_id")) != ("succeeded", schedule_id, run_id):
        return None
    if not {"backup_id", "dataset", "user_id"} <= result.keys():
        return None
    payload = job.get("payload") or {}
    if result["dataset"] != payload.get("dataset") or (
        payload.get("target_user_id") is not None and result["user_id"] != payload["target_user_id"]
    ):
        return None
    if result["backup_id"] is not None and not isinstance(result["backup_id"], str):
        return None
    return result


__all__ = [
    "BACKUP_SCHEDULE_DOMAIN",
    "BACKUP_SCHEDULE_JOB_TYPE",
    "backup_schedule_queue",
    "build_backup_schedule_idempotency_key",
    "build_backup_schedule_job_payload",
    "build_backup_schedule_run_slot_key",
    "normalize_backup_schedule_slot",
    "parse_backup_schedule_job_payload",
]
