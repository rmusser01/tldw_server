from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Ingestion_Sources.service import (
    acknowledge_archive_enqueue,
    archive_uploads_for_reconciliation,
    get_source_snapshot_by_id,
    lock_archive_source,
    update_source_snapshot,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import CreateJobCommand, IdempotentOperationCommand

DOMAIN = "ingestion_sources"
JOB_TYPE_SYNC = "sync"
_ARCHIVE_RECONCILE_PAGE_SIZE = 64


def _archive_upload_key(source_id: int, snapshot_id: int) -> str:
    """Use the immutable domain identity for both queue admission and recovery."""
    return f"archive-upload:{source_id}:{snapshot_id}"


def ingestion_sources_queue() -> str:
    queue = (os.getenv("INGESTION_SOURCES_JOBS_QUEUE") or "default").strip()
    return queue or "default"


def enqueue_ingestion_source_job(
    *,
    user_id: int | str,
    source_id: int,
    job_type: str = JOB_TYPE_SYNC,
    idempotency_key: str | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    jm = JobManager()
    owner = str(user_id)
    base_payload = {
        "source_id": int(source_id),
        "user_id": owner,
    }
    if payload:
        base_payload.update(payload)
    with jm.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id=owner):
        return jm.create_job(
            domain=DOMAIN,
            queue=ingestion_sources_queue(),
            job_type=str(job_type or JOB_TYPE_SYNC),
            payload=base_payload,
            owner_user_id=owner,
            idempotency_key=idempotency_key,
            max_retries=0,
        )


def schedule_command(
    *, source_id: int, user_id: int, due_at: int, queue: str, dispatch_until: int,
) -> IdempotentOperationCommand:
    """Give a source slot one owner-scoped Jobs admission across live and archived storage."""
    scope = f"ingestion_source_schedule:{source_id}"
    identity = hashlib.sha256(f"{scope}:{due_at}".encode("ascii")).hexdigest()
    return IdempotentOperationCommand(
        job=CreateJobCommand(
            domain=DOMAIN, queue=queue, job_type="scheduled_sync", owner_user_id=str(user_id),
            payload={"source_id": source_id, "user_id": str(user_id)}, batch_group=scope, priority=5, max_retries=0,
        ),
        key_digest=identity, request_fingerprint=identity, operation_scope=scope,
        # Jobs requires 30 remaining days for new admission. After dispatch_until,
        # even a paused old scanner can only replay an already admitted receipt.
        receipt_expires_at=datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=dispatch_until, days=30),
    )


async def dispatch_archive_upload(pool, *, user_id: int, source_id: int, snapshot_id: int) -> dict[str, Any]:
    """Submit (or recover) exactly the Jobs request for this committed upload."""
    job = await asyncio.to_thread(
        enqueue_ingestion_source_job,
        user_id=user_id, source_id=source_id, payload={"snapshot_id": snapshot_id},
        idempotency_key=_archive_upload_key(source_id, snapshot_id),
    )
    async with pool.transaction() as db:
        await acknowledge_archive_enqueue(db, source_id=source_id, snapshot_id=snapshot_id)
    return job


def _terminal_upload_jobs(uploads: list[dict[str, Any]]) -> list[tuple[dict[str, Any], str]]:
    """Resolve exact live or archived Jobs outside the catalog write transaction."""
    manager = JobManager()
    terminal = []
    for upload in uploads:
        source_id, snapshot_id, owner = upload["source_id"], upload["snapshot_id"], str(upload["user_id"])
        try:
            with manager.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id=owner):
                job = manager.get_job_or_archived_by_idempotency_key(
                    idempotency_key=_archive_upload_key(source_id, snapshot_id),
                    domain=DOMAIN,
                    queue=None,
                    job_type=JOB_TYPE_SYNC,
                    owner_user_id=owner,
                )
        except Exception as exc:  # noqa: BLE001 - ambiguous or unavailable Jobs evidence must protect this input
            logger.warning("Archive Jobs receipt {} unavailable ({})", snapshot_id, type(exc).__name__)
            continue
        if job is None and upload["status"] == "staged":
            # It was queued, so its job existed and was erased since (ADR-374). Nothing will process it.
            terminal.append((upload, "cancelled"))
        elif (
            job
            and job.get("status") in {"cancelled", "failed"}
            and job.get("payload")
            == {
                "user_id": owner,
                "source_id": source_id,
                "snapshot_id": snapshot_id,
            }
        ):
            terminal.append((upload, job["status"]))
    return terminal


async def reconcile_archive_upload_page(pool, before_id: int | None = None) -> int | None:
    """Record cancelled or failed Jobs while letting a committed publication win."""
    async with pool.transaction() as db:
        uploads = await archive_uploads_for_reconciliation(db, before_id=before_id, limit=_ARCHIVE_RECONCILE_PAGE_SIZE)
    if not uploads:
        return None
    try:
        terminal = await asyncio.to_thread(_terminal_upload_jobs, uploads)
    except Exception as exc:  # noqa: BLE001 - ordinary artifact retention remains available when Jobs is down
        logger.warning("Archive queue unavailable during retention ({})", type(exc).__name__)
        terminal = []
    for upload, status in terminal:
        async with pool.transaction() as db:
            source = await lock_archive_source(db, source_id=upload["source_id"], user_id=upload["user_id"])
            if not source:
                continue
            stage = await get_source_snapshot_by_id(db, snapshot_id=upload["snapshot_id"])
            if (
                stage
                and stage["source_id"] == source["id"]
                and stage["snapshot_kind"] == "archive_snapshot"
                and stage["status"] in {"staged", "pending_enqueue"}
                and stage["summary"].get("upload_job")
            ):
                await update_source_snapshot(db, snapshot_id=stage["id"], status=status)
    return uploads[-1]["snapshot_id"] if len(uploads) == _ARCHIVE_RECONCILE_PAGE_SIZE else None
