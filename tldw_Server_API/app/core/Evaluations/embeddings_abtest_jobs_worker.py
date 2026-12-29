"""
Embeddings A/B test Jobs worker (Phase 2):

- Consumes core Jobs entries for embeddings A/B tests.
- Executes the A/B test pipeline via embeddings_abtest_service.
- Updates Jobs status/result via the core JobManager.

Job contract (domain/queue/job_type):
- domain = "evaluations"
- queue = os.getenv("EVALUATIONS_JOBS_QUEUE", "default")
- job_type = "embeddings_abtest_run" | "embeddings_abtest_cleanup"

Payload fields:
- test_id: str (required)
- config: dict (optional; falls back to stored config_json)
- user_id: optional metadata. Only the queue owner_user_id selects an account.
- request_id, trace_id (optional)

Usage:
  python -m tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs_worker
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import resolve_user_id_value
from tldw_Server_API.app.core.DB_Management.DB_Manager import get_content_backend_instance
from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
    get_user_media_db_path,
)
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import (
    EmbeddingsABTestConfig,
)
from tldw_Server_API.app.core.DB_Management.media_db.api import create_media_database
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs import (
    ABTEST_JOBS_CLEANUP_TYPE,
    ABTEST_JOBS_DOMAIN,
    ABTEST_JOBS_JOB_TYPE,
    abtest_jobs_manager,
    abtest_jobs_queue,
)
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_service import (
    EmbeddingsABTestPolicyError,
    EmbeddingsABTestRunError,
    abtest_result_prefix,
    cleanup_abtest_resources,
    run_abtest_full,
)
from tldw_Server_API.app.core.Evaluations.identity import canonical_evaluations_user_scope
from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import (
    get_unified_evaluation_service_for_user,
)
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int as _coerce_int


class EmbeddingsABTestJobError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


def _normalize_user_id(value: Any) -> str:
    if value is None or str(value).strip() == "":
        # Fail rather than silently substituting user 1. resolve_user_id_value
        # still falls back to the fixed id in single-user mode, where that is
        # correct; in multi-user mode a job with no owner raises instead of
        # reading another account's evaluations.
        value = resolve_user_id_value(None, allow_none=False)
    return canonical_evaluations_user_scope(
        value,
        fallback=DatabasePaths.get_single_user_id(),
    )


def _normalize_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _build_media_db(user_id: str) -> Any:
    backend = get_content_backend_instance()
    db_path = get_user_media_db_path(user_id)
    return create_media_database(
        client_id=f"emb_abtest_jobs_worker:{user_id}",
        db_path=db_path,
        backend=backend,
    )


async def handle_abtest_job(job: dict[str, Any]) -> dict[str, Any]:
    job_type = str(job.get("job_type") or "").strip().lower()
    if job_type not in {ABTEST_JOBS_JOB_TYPE, ABTEST_JOBS_CLEANUP_TYPE}:
        raise EmbeddingsABTestJobError(
            f"Unsupported embeddings A/B job type: {job.get('job_type')}",
            retryable=False,
        )

    payload = _normalize_payload(job.get("payload"))
    test_id = payload.get("test_id") or payload.get("abtest_id")
    if not test_id:
        raise EmbeddingsABTestJobError("Missing test_id in job payload", retryable=False)

    job_id = job.get("uuid") or job.get("id")
    try:
        user_id_str = _normalize_user_id(job.get("owner_user_id"))
    except ValueError as exc:
        raise EmbeddingsABTestJobError("Missing A/B job owner", retryable=False) from exc
    job_logger = logger.bind(
        test_id=str(test_id),
        job_id=str(job_id) if job_id is not None else None,
        user_id=user_id_str,
    )
    job_logger.info(f"Embeddings A/B job starting ({job_type})")

    svc = get_unified_evaluation_service_for_user(user_id_str)
    if job_type == ABTEST_JOBS_CLEANUP_TYPE:
        await asyncio.to_thread(
            cleanup_abtest_resources,
            svc.db,
            user_id_str,
            str(test_id),
            delete_db=False,
            delete_idempotency=False,
            created_by=user_id_str,
        )
        job_logger.info("Embeddings A/B cleanup job completed")
        return {"test_id": str(test_id), "cleanup": True}

    row = svc.db.get_abtest(str(test_id), created_by=user_id_str)
    if not row:
        raise EmbeddingsABTestJobError(f"A/B test not found: {test_id}")
    raw = payload.get("config")
    try:
        if isinstance(raw, str):
            raw = json.loads(raw)
        requested = EmbeddingsABTestConfig.model_validate(raw) if raw is not None else None
        config = svc.db.resolve_abtest_run_config(row, requested)
    except ValueError as exc:
        raise EmbeddingsABTestJobError(f"Invalid A/B job definition: {exc}") from exc

    media_db = _build_media_db(user_id_str)
    execution_id = f"job:{job_id}" if job_id is not None else None
    try:
        await run_abtest_full(
            svc.db, config, str(test_id), user_id_str, media_db,
            execution_id=execution_id,
        )
        job_logger.info("Embeddings A/B job completed")
        return {"test_id": str(test_id), "cleanup": False}
    except Exception as exc:
        retryable = bool(getattr(exc, "retryable", True))
        retry_count = _coerce_int(job.get("retry_count"), 0)
        max_retries = _coerce_int(job.get("max_retries"), 0)
        will_retry = retryable and retry_count < max_retries
        error_payload = {"error": str(exc), "retry_count": retry_count, "max_retries": max_retries}
        if isinstance(exc, EmbeddingsABTestPolicyError):
            error_payload.update(
                {
                    "policy": exc.details,
                    "policy_type": exc.policy_type,
                    "status_code": exc.status_code,
                }
            )
        guard = abtest_result_prefix(execution_id) if execution_id else None
        if not will_retry:
            with contextlib.suppress(Exception):
                svc.db.set_abtest_status(
                    str(test_id),
                    "failed",
                    created_by=user_id_str,
                    stats_json=error_payload,
                    score_run=guard, admit_run=True,
                )
        else:
            with contextlib.suppress(Exception):
                svc.db.set_abtest_status(
                    str(test_id),
                    "running",
                    created_by=user_id_str,
                    stats_json={"last_error": str(exc), "retry_count": retry_count + 1, "max_retries": max_retries},
                    score_run=guard, admit_run=True,
                )
        job_logger.warning(f"Embeddings A/B job failed: {exc} (retryable={retryable}, will_retry={will_retry})")
        if isinstance(exc, EmbeddingsABTestRunError):
            raise
        raise EmbeddingsABTestRunError(str(exc), retryable=retryable) from exc


async def run_embeddings_abtest_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    worker_id = (os.getenv("EVALUATIONS_JOBS_WORKER_ID") or f"evals-abtest-jobs-{os.getpid()}").strip()
    queue = abtest_jobs_queue()

    cfg = WorkerConfig(
        domain=ABTEST_JOBS_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=_coerce_int(os.getenv("EVALUATIONS_JOBS_LEASE_SECONDS"), 60),
        renew_jitter_seconds=_coerce_int(os.getenv("EVALUATIONS_JOBS_RENEW_JITTER_SECONDS"), 5),
        renew_threshold_seconds=_coerce_int(os.getenv("EVALUATIONS_JOBS_RENEW_THRESHOLD_SECONDS"), 10),
        backoff_base_seconds=_coerce_int(os.getenv("EVALUATIONS_JOBS_BACKOFF_BASE_SECONDS"), 2),
        backoff_max_seconds=_coerce_int(os.getenv("EVALUATIONS_JOBS_BACKOFF_MAX_SECONDS"), 30),
        retry_on_exception=True,
        retry_backoff_seconds=_coerce_int(os.getenv("EVALUATIONS_JOBS_RETRY_BACKOFF_SECONDS"), 10),
    )

    jm = abtest_jobs_manager()
    sdk = WorkerSDK(jm, cfg)
    logger.info(f"Embeddings A/B Jobs worker starting (queue={queue}, worker_id={worker_id})")
    watcher = None
    if stop_event is not None:
        async def _watch_stop() -> None:
            await stop_event.wait()
            sdk.stop()
        watcher = asyncio.create_task(_watch_stop())
    try:
        await sdk.run(
            handler=handle_abtest_job,
            job_types=(ABTEST_JOBS_JOB_TYPE, ABTEST_JOBS_CLEANUP_TYPE),
        )
    finally:
        if watcher is not None:
            with contextlib.suppress(Exception):
                watcher.cancel()


async def main() -> None:
    """Load the provider-override store, then take jobs: every LLM call refuses until it is loaded (TASK-15581)."""
    from tldw_Server_API.app.core.Moderation.gateway_hooks import register_moderation_gateway_hooks
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides

    await asyncio.to_thread(register_moderation_gateway_hooks, worker=True)
    async with standalone_llm_provider_overrides():
        await run_embeddings_abtest_jobs_worker()


if __name__ == "__main__":
    asyncio.run(main())
