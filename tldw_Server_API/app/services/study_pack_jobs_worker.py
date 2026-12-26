"""Jobs worker for study-pack generation requests."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_owner
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import users_own_key_credentials
from tldw_Server_API.app.api.v1.schemas.study_packs import StudyPackCreateJobRequest
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.StudyPacks.generation_service import (
    StudyPackGenerationService,
    _resolve_generation_provider_and_model,
)
from tldw_Server_API.app.core.StudyPacks.jobs import (
    STUDY_PACKS_DOMAIN,
    STUDY_PACKS_JOB_TYPE,
    study_pack_jobs_queue,
)


def _close_worker_database(db: Any) -> None:
    if db is None:
        return
    if hasattr(db, "release_context_connection"):
        db.release_context_connection()
        return
    if hasattr(db, "close_connection"):
        db.close_connection()


async def handle_study_pack_job(job: dict[str, Any]) -> dict[str, Any]:
    if str(job.get("job_type") or STUDY_PACKS_JOB_TYPE).strip().lower() != STUDY_PACKS_JOB_TYPE:
        raise ValueError("unsupported_study_pack_job_type")

    owner_user_id = str(job.get("owner_user_id") or "").strip()
    if not owner_user_id:
        raise ValueError("missing_owner_user_id")

    owner_id = int(owner_user_id)
    # Jobs UUIDs distinguish incarnations when a numeric Jobs row ID is reused.
    job_uuid = str(job.get("uuid") or "").strip()
    job_key = f"uuid:{job_uuid}" if job_uuid else f"id:{int(job['id'])}"

    payload = job.get("payload") or {}
    request = StudyPackCreateJobRequest.model_validate(payload)
    regenerate_from_pack_id = payload.get("regenerate_from_pack_id")
    if regenerate_from_pack_id is not None:
        regenerate_from_pack_id = int(regenerate_from_pack_id)
    expected_version = payload.get("expected_version")
    if expected_version is not None:
        expected_version = int(expected_version)

    with scoped_context(user_id=owner_id, is_admin=False), chacha_operation(independent=True):
        note_db = None
        media_db = None
        try:
            note_db = await get_chacha_db_for_user_id(owner_id)
            previous = note_db.flashcard_store.get_study_pack_job_result(str(owner_id), job_key)
            if previous is not None:
                return previous
            media_db = get_media_db_for_owner(owner_id)
            resolved_provider, resolved_model, _ = _resolve_generation_provider_and_model(None, None)
            own_key = await users_own_key_credentials(
                owner_id,
                resolved_provider,
                model=resolved_model,
            )
            service = StudyPackGenerationService(
                note_db=note_db,
                media_db=media_db,
                provider=resolved_provider,
                model=resolved_model,
                provider_credentials=own_key,
            )
            return await service.create_job_result(
                request,
                owner_id=str(owner_id),
                job_key=job_key,
                regenerate_from_pack_id=regenerate_from_pack_id,
                expected_regenerate_version=expected_version,
            )
        finally:
            for db in (media_db, note_db):
                try:
                    _close_worker_database(db)
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                    logger.debug("Study-pack worker cleanup skipped for {}.", type(db).__name__ if db is not None else "None")


async def _should_cancel(
    job: dict[str, Any],
    *,
    job_manager: JobManager | None = None,
) -> bool:
    jm = job_manager or JobManager()
    job_id = int(job["id"])
    current = jm.get_job(job_id)
    if not current:
        return False
    status = str(current.get("status") or "").strip().lower()
    if status == "cancelled":
        return True
    return bool(current.get("cancel_requested_at"))


async def run_study_pack_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    worker_id = (os.getenv("STUDY_PACK_JOBS_WORKER_ID") or f"study-pack-worker-{os.getpid()}").strip()
    cfg = WorkerConfig(
        domain=STUDY_PACKS_DOMAIN,
        queue=study_pack_jobs_queue(),
        worker_id=worker_id,
        lease_seconds=int(os.getenv("STUDY_PACK_JOBS_LEASE_SECONDS", os.getenv("JOBS_LEASE_SECONDS", "120")) or "120"),
        renew_threshold_seconds=int(os.getenv("STUDY_PACK_JOBS_RENEW_THRESHOLD_SECONDS", "10") or "10"),
        renew_jitter_seconds=int(os.getenv("STUDY_PACK_JOBS_RENEW_JITTER_SECONDS", "0") or "0"),
    )
    jm = JobManager()
    sdk = WorkerSDK(jm, cfg)

    stop_waiter = None
    if stop_event is not None:
        async def _watch_stop() -> None:
            await stop_event.wait()
            sdk.stop()

        stop_waiter = asyncio.create_task(_watch_stop(), name="study_pack_jobs_worker_stop_waiter")

    logger.info(
        "Study-pack Jobs worker starting: queue={} worker_id={}",
        cfg.queue,
        worker_id,
    )
    try:
        await sdk.run(
            offload_acquire=True,
            handler=handle_study_pack_job,
            cancel_check=lambda job_row: _should_cancel(job_row, job_manager=jm),
        )
    finally:
        if stop_waiter is not None:
            stop_waiter.cancel()


__all__ = [
    "_should_cancel",
    "handle_study_pack_job",
    "run_study_pack_jobs_worker",
]
