from __future__ import annotations

import asyncio
import os
import sqlite3
from typing import TypedDict

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.exceptions import StorageUnavailableError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Reminders.reminder_jobs import (
    REMINDER_JOB_TYPE,
    REMINDERS_DOMAIN,
    InvalidReminderJob,
    handle_reminder_job,
)
from tldw_Server_API.app.core.testing import env_flag_enabled

_REMINDER_STORE_UNAVAILABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    DatabaseError,
    StorageUnavailableError,
    sqlite3.Error,
    *_PG_ERRORS,
)

_REMINDER_WORKER_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    *_REMINDER_STORE_UNAVAILABLE_EXCEPTIONS,
)


class _ReminderLease(TypedDict):
    worker_id: str
    lease_id: str
    completion_token: str


def reminder_jobs_queue() -> str:
    queue = (os.getenv("REMINDER_JOBS_QUEUE") or "default").strip()
    return queue or "default"


async def run_reminder_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    jm: JobManager | None = None
    worker_id = "reminder-jobs-worker"
    queue = reminder_jobs_queue()
    poll_sleep = float(os.getenv("JOBS_POLL_INTERVAL_SECONDS", "1.0") or "1.0")
    logger.info("Starting Reminder Jobs worker")
    while True:
        if stop_event and stop_event.is_set():
            logger.info("Stopping Reminder Jobs worker on shutdown signal")
            return
        try:
            if jm is None:
                jm = JobManager()
            lease_seconds = int(os.getenv("JOBS_LEASE_SECONDS", "120") or "120")
            job = await asyncio.to_thread(jm.acquire_next_job,
                domain=REMINDERS_DOMAIN,
                queue=queue,
                lease_seconds=lease_seconds,
                worker_id=worker_id,
            )
            if not job:
                await asyncio.sleep(poll_sleep)
                continue

            lease_id = str(job.get("lease_id"))
            job_id = int(job["id"])
            lease: _ReminderLease = {"worker_id": worker_id, "lease_id": lease_id, "completion_token": lease_id}
            if str(job.get("job_type") or "").lower() != REMINDER_JOB_TYPE:
                jm.fail_job(job_id, error="unsupported reminder job_type", retryable=False, **lease)
                continue

            try:
                result = await handle_reminder_job(job)
            except InvalidReminderJob as exc:
                jm.fail_job(job_id, error=str(exc), retryable=False, **lease)
                continue
            except _REMINDER_WORKER_NONCRITICAL_EXCEPTIONS as exc:
                if (
                    isinstance(exc, _REMINDER_STORE_UNAVAILABLE_EXCEPTIONS)
                    and (job.get("retry_count") or 0) < (job.get("max_retries") or 0)
                ):
                    jm.fail_job(job_id, error="reminder store unavailable", retryable=True, quarantine=False, **lease)
                    continue
                # If the receipt store is down, leave the lease available for recovery.
                # A terminal Jobs acknowledgement must follow its durable domain result.
                result = await handle_reminder_job(job, failure=type(exc).__name__)

            if result["status"] == "failed":
                jm.fail_job(job_id, error=result.get("reason", "reminder delivery failed"), retryable=False, **lease)
            else:
                jm.complete_job(job_id, result=result, **lease)
        except _REMINDER_WORKER_NONCRITICAL_EXCEPTIONS as exc:
            logger.error("Reminder Jobs worker loop error: {}", exc)
            await asyncio.sleep(poll_sleep)


async def start_reminder_jobs_worker(stop_event: asyncio.Event | None = None) -> asyncio.Task | None:
    if not env_flag_enabled("REMINDER_JOBS_WORKER_ENABLED"):
        return None
    managed_stop_event = stop_event or asyncio.Event()
    return asyncio.create_task(
        run_reminder_jobs_worker(managed_stop_event),
        name="reminder_jobs_worker",
    )


__all__ = [
    "reminder_jobs_queue",
    "run_reminder_jobs_worker",
    "start_reminder_jobs_worker",
]
