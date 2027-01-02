from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.media_processing_deps import (
    media_analysis_credentials,
    media_analysis_provider,
    media_analysis_requested,
)
from tldw_Server_API.app.api.v1.schemas.media_request_models import AddMediaForm
from tldw_Server_API.app.core.Chunking.templates import TemplateClassifier
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.DB_Manager import mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    create_media_database,
    get_active_document_version_uuid,
    get_media_by_id,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import DownloadError, LLMQuotaExceededError, NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.Ingestion_Media_Processing.chunking_options import (
    apply_chunking_template_if_any,
    async_resolve_chunking_options_and_plan,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.chunking_options import (
    prepare_chunking_options_dict as prepare_chunking_options_dict,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.job_progress import (
    PDF_SAVE_PROGRESS_PERCENT,
    pdf_job_progress,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.persistence import (
    DUPLICATE_ANALYSIS_WARNING,
    SAVED_TEXT_DB_MESSAGE_ENDINGS,
    PreparedMediaBatch,
    _enforce_and_record_media_bytes,
    find_duplicate_document_before_analysis,
    is_retryable_ingest_failure,
    process_batch_media,
    process_document_like_item,
    store_original_files,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.staged_upload import (
    bound_upload_source,
    cleanup_cancelled_upload,
    cleanup_worker_staging,
    hold_staged_upload,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK
from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int as _coerce_int
from tldw_Server_API.app.core.Usage.llm_call_context import (
    FRESH_ROOT,
    bind_provider_credentials,
    current_llm_user_id,
    llm_call_context,
    mark_llm_quota_prechecked,
)
from tldw_Server_API.app.core.Usage.llm_quota_gate import check_user_async, user_to_check
from tldw_Server_API.app.core.Usage.llm_roots import ensure_llm_state_executor
from tldw_Server_API.app.core.Utils.media_ids import positive_quick_ingest_media_id
from tldw_Server_API.app.core.Workspaces.status_projection import derive_workspace_source_media_status

_MEDIA_DOMAIN = "media_ingest"
_MEDIA_JOB_TYPE = "media_ingest_item"
_WORKSPACE_SOURCE_JOB_TYPE = "workspace_source_ingest"
_SECRET_QUERY_RE = re.compile(r"(?i)([?&](?:token|apikey|api_key|access_key|signature|sig|password|key)=)[^&\s,;]+")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b((?:bearer|token|api[_-]?key|access[_-]?key|password|secret)\s*[:=]\s*)[^\s,;]+"
)
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_POSIX_PATH_RE = re.compile(r"(?<!\w)/(?:Users|private|tmp|var|Volumes|home|opt|etc|mnt)/[^\s,;]+")
_WINDOWS_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s,;]+")
_MARK_PROCESSED_CONFLICT_RETRIES = 3
_MARK_PROCESSED_CONFLICT_BACKOFF_SECONDS = 0.05


@dataclass
class _ProgressState:
    percent: float | None = None
    message: str | None = None


class _MediaIngestStopped(Exception):
    """The job was cancelled or reassigned before the next step."""


class MediaIngestJobError(RuntimeError):
    """Domain error that lets WorkerSDK persist structured media-ingest failures."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        backoff_seconds: int | None = None,
        failure_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.failure_code = str(failure_code or "").strip() or None
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


async def _mark_embeddings_complete_with_retry(*, db: Any, media_id: int, context: str) -> bool:
    for attempt in range(1, _MARK_PROCESSED_CONFLICT_RETRIES + 1):
        try:
            mark_media_as_processed(db_instance=db, media_id=media_id)
            return True
        except ConflictError as exc:
            if attempt >= _MARK_PROCESSED_CONFLICT_RETRIES:
                logger.warning(
                    "Embeddings completed for media {} but the ready-state update still conflicted after {} attempts in {}: {}",
                    media_id,
                    attempt,
                    context,
                    exc,
                )
                return False
            await asyncio.sleep(_MARK_PROCESSED_CONFLICT_BACKOFF_SECONDS * attempt)
    return False


def _jobs_manager() -> JobManager:
    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    if not db_url:
        return JobManager(enforce_leases=True)
    backend = "postgres" if db_url.startswith("postgres") else None
    return JobManager(backend=backend, db_url=db_url, enforce_leases=True)


def _build_worker_config(*, worker_id: str, queue: str) -> WorkerConfig:
    lease_seconds = _coerce_int(os.getenv("MEDIA_INGEST_JOBS_LEASE_SECONDS"), 120)
    renew_jitter_seconds = _coerce_int(os.getenv("MEDIA_INGEST_JOBS_RENEW_JITTER_SECONDS"), 5)
    renew_threshold_seconds = _coerce_int(os.getenv("MEDIA_INGEST_JOBS_RENEW_THRESHOLD_SECONDS"), 15)

    return WorkerConfig(
        domain=_MEDIA_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=lease_seconds,
        renew_jitter_seconds=renew_jitter_seconds,
        renew_threshold_seconds=renew_threshold_seconds,
        backoff_base_seconds=_coerce_int(os.getenv("MEDIA_INGEST_JOBS_BACKOFF_BASE_SECONDS"), 2),
        backoff_max_seconds=_coerce_int(os.getenv("MEDIA_INGEST_JOBS_BACKOFF_MAX_SECONDS"), 2),
        retry_on_exception=True,
        retry_backoff_seconds=_coerce_int(os.getenv("MEDIA_INGEST_JOBS_RETRY_BACKOFF_SECONDS"), 10),
    )


def _resolve_worker_queue(explicit_queue: str | None = None) -> str:
    if explicit_queue and str(explicit_queue).strip():
        return str(explicit_queue).strip()
    return (
        (os.getenv("MEDIA_INGEST_JOBS_QUEUE") or "").strip()
        or (os.getenv("MEDIA_INGEST_JOBS_DEFAULT_QUEUE") or "").strip()
        or "default"
    )


def _normalize_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _coerce_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _planned_collection_item_id(payload: dict[str, Any]) -> int | None:
    return _coerce_positive_int(payload.get("planned_item_id") or payload.get("media_collection_item_id"))


def _workspace_source_job_fields(payload: dict[str, Any]) -> tuple[str, str, int]:
    workspace_id = str(payload.get("workspace_id") or "").strip()
    source_id = str(payload.get("workspace_source_id") or payload.get("source_id") or "").strip()
    media_id = _coerce_positive_int(payload.get("media_id"))
    if not workspace_id or not source_id or media_id is None:
        raise MediaIngestJobError(
            "workspace source job missing required identifiers",
            retryable=False,
            failure_code="workspace_source_invalid_payload",
        )
    return workspace_id, source_id, media_id


def _workspace_result_status(state: str) -> str:
    if state == "queryable":
        return "ready"
    if state == "partially_queryable":
        return "partial"
    return "processing"


def _truncate_collection_error(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    text = _SECRET_QUERY_RE.sub(r"\1[redacted]", text)
    text = _SECRET_ASSIGNMENT_RE.sub(r"\1[redacted]", text)
    text = _LONG_HEX_RE.sub("[redacted-hex]", text)
    text = _POSIX_PATH_RE.sub("[redacted-path]", text)
    text = _WINDOWS_PATH_RE.sub("[redacted-path]", text)
    text = " ".join(text.split())
    return text[:1000]


def _with_collections_db(user_id: str, callback) -> None:
    collections_db = None
    try:
        collections_db = CollectionsDatabase.for_user(user_id=user_id)
        callback(collections_db)
    except Exception as exc:
        logger.warning("Media collection item sync failed for user {}: {}", user_id, exc)
    finally:
        if collections_db is not None:
            with contextlib.suppress(Exception):
                collections_db.close()


def _mark_collection_item_status(
    *,
    user_id: str,
    item_id: int | None,
    status: str,
    latest_job_id: str,
    error_summary: str | None = None,
) -> None:
    if item_id is None:
        return

    def _update(collections_db):
        kwargs: dict[str, Any] = {
            "status": status,
            "latest_job_id": latest_job_id,
        }
        if error_summary is not None:
            kwargs["error_summary"] = _truncate_collection_error(error_summary)
        collections_db.update_media_collection_item_status(item_id, **kwargs)

    _with_collections_db(user_id, _update)


def _is_skipped_existing_result(result_item: dict[str, Any]) -> bool:
    status = str(result_item.get("status") or "").strip().lower()
    if status in {"skipped", "duplicate", "skipped_existing"}:
        return True
    message = str(result_item.get("db_message") or result_item.get("message") or "")
    if message.endswith(SAVED_TEXT_DB_MESSAGE_ENDINGS):
        return False  # The title in the message may hold the words below.
    message = message.lower()
    return "already exists" in message or "duplicate" in message


def _saved_by_earlier_attempt(job: dict[str, Any], db: Any, media_id: int, form_data: AddMediaForm) -> bool:
    """Recognize the item that this job saved before it was interrupted."""
    return (
        bool(job.get("uuid"))
        and str(form_data.media_type) not in {"audio", "video"}  # These do not record the job.
        and get_active_document_version_uuid(db, media_id, 1) == str(job["uuid"])
    )


def _report_as_own_save(result_item: dict[str, Any]) -> None:
    """Replace the duplicate notice on an item that this job saved itself."""
    result_item["db_message"] = "Media saved by an earlier attempt of this job."
    result_item["warnings"] = [
        warning for warning in result_item.get("warnings") or [] if warning != DUPLICATE_ANALYSIS_WARNING
    ] or None
    if str(result_item.get("status")).lower() == "skipped":
        result_item["status"] = "Warning" if result_item.get("original_file_stored") is False else "Success"


def _is_failed_result(result_item: dict[str, Any]) -> bool:
    status = str(result_item.get("status") or "").strip().lower()
    if status in {"error", "failed", "failure", "quarantined", "timeout", "cancelled", "canceled"}:
        return True
    return bool(str(result_item.get("error") or "").strip())


def _saved_child_media_ids(result: dict[str, Any]) -> tuple[int, ...]:
    """Read the ordered persistence receipts of a parentless email archive."""
    children = result.get("child_db_results")
    if not isinstance(children, list) or not children:
        return ()
    ids = []
    for child in children:
        if not isinstance(child, dict) or _is_failed_result(child):
            return ()
        media_id = positive_quick_ingest_media_id(child.get("db_id"))
        if media_id is None:
            return ()
        ids.append(media_id)
    return tuple(ids)


def _require_saved_media(result: Any, *, email_archive: bool) -> int | None:
    """Confirm a saved parent or archive children before a Jobs completion."""
    if not isinstance(result, dict) or not result:
        raise MediaIngestJobError("No result produced", failure_code="media_ingest_no_result")
    raw_id = result.get("db_id") if result.get("db_id") is not None else result.get("media_id")
    media_id = positive_quick_ingest_media_id(raw_id)
    if _is_failed_result(result) or (media_id is None and result.get("retryable") is True):
        detail = result.get("error") or result.get("db_message") or result.get("message")
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("detail")
        retryable = result.get("retryable")
        if not isinstance(retryable, bool):
            retryable = str(result.get("status") or "").lower() == "timeout"
        raise MediaIngestJobError(
            _truncate_collection_error(detail) or "Media ingest failed",
            retryable=retryable,
            failure_code="media_ingest_processing_failed",
        )
    if raw_id is None and email_archive and _saved_child_media_ids(result):
        return None
    if media_id is None:
        raise MediaIngestJobError("No media id returned", failure_code="media_ingest_missing_media_id")
    return media_id


async def _sync_settled_media_job(
    job: dict[str, Any], outcome: dict[str, Any] | Exception, *, cancelled: bool = False,
) -> None:
    """Project only an acknowledged Jobs disposition, and release its bound input."""
    if job.get("job_type") != _MEDIA_JOB_TYPE:
        return
    payload = _normalize_payload(job.get("payload"))
    source = bound_upload_source(job, payload)
    try:
        item_id = _planned_collection_item_id(payload)
        if item_id is None:
            return
        user_id = _resolve_user_id(job)
        with scoped_context(user_id=int(user_id), is_admin=False):
            def settle(db):
                if cancelled or isinstance(outcome, Exception):
                    db.update_media_collection_item_status(
                        item_id, status="cancelled" if cancelled else "failed", latest_job_id=str(job["id"]), acknowledged_job=True,
                        error_summary="Job cancelled" if cancelled else _truncate_collection_error(outcome) or "Media ingest failed",
                    )
                elif outcome["media_id"] is None:
                    db.update_media_collection_item_status(
                        item_id, status="completed", latest_job_id=str(job["id"]), acknowledged_job=True,
                        child_media_ids=_saved_child_media_ids(outcome),
                    )
                else:
                    status = "skipped_existing" if _is_skipped_existing_result(outcome) else "completed"
                    db.resolve_media_collection_item(
                        item_id, media_id=outcome["media_id"], status=status, latest_job_id=str(job["id"]),
                    )

            await asyncio.to_thread(_with_collections_db, user_id, settle)
    finally:
        if source is not None:
            cleanup_worker_staging(job, payload, str(source.parent), _cleanup_temp_dir)


def _resolve_user_id(job: dict[str, Any]) -> str:
    owner = job.get("owner_user_id")
    if (
        isinstance(owner, bool)
        or not isinstance(owner, (str, int))
        or not re.fullmatch(r"[0-9]+", str(owner))
        or int(owner) <= 0
    ):
        raise MediaIngestJobError(
            "missing or invalid owner_user_id",
            retryable=False,
            failure_code="media_ingest_missing_owner",
        )
    return str(int(owner))


def _should_cancel(jm: JobManager, job_id: int) -> bool:
    try:
        cur = jm.get_job(int(job_id)) or {}
        status_val = str(cur.get("status") or "").lower()
        return status_val == "cancelled"
    except Exception:
        return False


def _finalize_owned_cancelled(
    jm: JobManager,
    job: dict[str, Any],
    *,
    reason: str,
) -> bool:
    """Cancel only the acquired job incarnation represented by ``job``."""

    return jm.finalize_cancelled(
        int(job["id"]),
        reason=reason,
        expected_uuid=str(job.get("uuid") or ""),
        worker_id=str(job.get("worker_id") or ""),
        lease_id=str(job.get("lease_id") or ""),
    )


def _cleanup_temp_dir(temp_dir: str | None) -> None:
    if not temp_dir:
        return
    with contextlib.suppress(Exception):
        shutil.rmtree(temp_dir, ignore_errors=True)


def _build_form_data(payload: dict[str, Any]) -> AddMediaForm:
    options = payload.get("options") or {}
    if not isinstance(options, dict):
        options = {}
    if not options.get("media_type"):
        options["media_type"] = payload.get("media_type")
    options.setdefault("urls", None)
    return AddMediaForm(**options)


async def _admit_or_refuse_analysis(form_data: AddMediaForm) -> LLMQuotaExceededError | None:
    """Check the owner's LLM quota once, before any work, when the job asks for analysis (TASK-13864).

    Admitted, the rest of the job runs as an admitted request does (LLM usage accounting
    spec §4a), so no refusal lands part-way through an item. Refused, the refusal is
    returned and the job runs without analysis. The analysis runs on the owner's own key
    when they stored one (TASK-15426); an over-limit owner whose analysis runs on it, and
    who turned on no other LLM stage, is admitted without the mark, so each call is
    checked where its key is known.
    """
    if not media_analysis_requested(form_data):
        return None
    handle = await media_analysis_credentials(current_llm_user_id(), form_data)
    user_id = user_to_check()
    if user_id is not None:
        try:
            await check_user_async(user_id)
        except LLMQuotaExceededError as refusal:
            if handle is None or media_analysis_provider(form_data) is None:
                return refusal  # the server's key, or another LLM stage: refused as before, no key bound
        else:
            mark_llm_quota_prechecked()
    bind_provider_credentials(handle)
    return None


def _record_analysis_refusal(job_result: dict[str, Any], refusal: LLMQuotaExceededError) -> None:
    """Say in the job's result why the stored item has no analysis (TASK-13638 Decision 3)."""
    message = f"Analysis skipped: LLM quota exceeded ({refusal.category})."
    job_result["warnings"] = [*(job_result.get("warnings") or []), message]
    job_result["analysis_error"] = {"code": refusal.failure_code, "message": message}
    if job_result.get("status") == "Success":
        job_result["status"] = "Warning"


def _create_db(user_id: str):
    db_path = DatabasePaths.get_media_db_path(user_id)
    # Media writes derive ownership from the same user identity as API writes.
    return create_media_database(client_id=str(user_id), db_path=str(db_path))


async def _schedule_embeddings(
    *,
    media_id: int,
    user_id: str,
    db,
    form_data: AddMediaForm,
    on_batch: Callable[[int, int], None] | None = None,
) -> bool:
    """Report whether storage and the media readiness update both succeeded."""
    try:
        from tldw_Server_API.app.core.Embeddings.media_embeddings import (
            generate_embeddings_for_media,
            get_media_content,
        )

        media_content = await get_media_content(media_id, db)
        embedding_settings = settings.get("EMBEDDING_CONFIG", {}) or {}
        embedding_model = (
            form_data.embedding_model
            or embedding_settings.get("embedding_model")
            or "sentence-transformers/all-MiniLM-L6-v2"
        )
        embedding_provider = (
            form_data.embedding_provider or embedding_settings.get("embedding_provider") or "huggingface"
        )

        result = await generate_embeddings_for_media(
            media_id=media_id,
            media_content=media_content,
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
            chunk_size=form_data.chunk_size or 1000,
            chunk_overlap=getattr(form_data, "overlap", None) or 200,
            user_id=user_id,
            on_batch=on_batch,
        )
        allow_zero = bool(result.get("allow_zero_embeddings"))
        if result.get("status") == "success" or allow_zero:
            return await _mark_embeddings_complete_with_retry(
                db=db,
                media_id=media_id,
                context="media_ingest_jobs_worker",
            )
        else:
            db.mark_embeddings_error(
                media_id,
                str(result.get("error") or result.get("message") or "Embedding generation failed"),
            )
    except Exception as exc:
        with contextlib.suppress(Exception):
            db.mark_embeddings_error(media_id, str(exc) or "Embedding generation failed")
        logger.warning("Embedding generation failed for media {}: {}", media_id, exc)
    return False


async def _handle_workspace_source_job(job: dict[str, Any], jm: JobManager, progress: _ProgressState) -> dict[str, Any]:
    job_id = int(job.get("id"))
    payload = _normalize_payload(job.get("payload"))
    user_id = _resolve_user_id(job)
    workspace_id, source_id, media_id = _workspace_source_job_fields(payload)

    db = None
    try:
        if _should_cancel(jm, job_id):
            _finalize_owned_cancelled(jm, job, reason="cancel requested before start")
            return {}

        progress.percent = 10.0
        progress.message = "validate source"
        jm.update_job_progress(job_id, progress_percent=progress.percent, progress_message=progress.message)

        db = _create_db(user_id)

        progress.percent = 35.0
        progress.message = "inspect media"
        jm.update_job_progress(job_id, progress_percent=progress.percent, progress_message=progress.message)

        media = get_media_by_id(db, media_id)
        if media is None:
            raise MediaIngestJobError(
                "workspace source media item not found",
                retryable=False,
                failure_code="workspace_source_media_not_found",
            )

        progress.percent = 55.0
        progress.message = "check extraction"
        jm.update_job_progress(job_id, progress_percent=progress.percent, progress_message=progress.message)

        progress.percent = 70.0
        progress.message = "check chunking"
        jm.update_job_progress(job_id, progress_percent=progress.percent, progress_message=progress.message)

        progress.percent = 90.0
        progress.message = "check indexing"
        jm.update_job_progress(job_id, progress_percent=progress.percent, progress_message=progress.message)

        source_status = derive_workspace_source_media_status(media, media_db=db, media_id=media_id)
        state = str(source_status["state"])
        readiness = dict(source_status["readiness"])

        progress.percent = 100.0
        progress.message = "completed"
        jm.update_job_progress(job_id, progress_percent=progress.percent, progress_message=progress.message)

        return {
            "status": _workspace_result_status(state),
            "workspace_id": workspace_id,
            "workspace_source_id": source_id,
            "media_id": media_id,
            "state": state,
            "readiness": readiness,
        }
    finally:
        if db is not None:
            with contextlib.suppress(Exception):
                db.close_connection()


async def _handle_job(job: dict[str, Any], jm: JobManager, progress: _ProgressState) -> dict[str, Any]:
    """Authorize content work from the persisted owner, independent of dispatcher scope."""
    if str(job.get("job_type") or "").lower() not in {_MEDIA_JOB_TYPE, _WORKSPACE_SOURCE_JOB_TYPE}:
        return await _handle_job_in_scope(job, jm, progress)
    user_id = _resolve_user_id(job)
    # The job's executor hops carry its call state (owner, admission, own-key handle) whoever calls the handler.
    ensure_llm_state_executor()
    # llm_call_context(): an admission the job marks (TASK-13864) ends with the job, whoever calls the handler.
    with scoped_context(user_id=int(user_id), is_admin=False), llm_call_context():
        return await _handle_job_in_scope(job, jm, progress)


async def _handle_job_in_scope(job: dict[str, Any], jm: JobManager, progress: _ProgressState) -> dict[str, Any]:
    job_id = int(job.get("id"))
    latest_job_id = str(job_id)
    payload = _normalize_payload(job.get("payload"))
    job_type = str(job.get("job_type") or "").lower()
    if job_type == _WORKSPACE_SOURCE_JOB_TYPE:
        return await _handle_workspace_source_job(job, jm, progress)
    if job_type != _MEDIA_JOB_TYPE:
        raise MediaIngestJobError(
            "unsupported job_type",
            retryable=False,
            failure_code="media_ingest_unsupported_job_type",
        )

    user_id = _resolve_user_id(job)
    planned_item_id = _planned_collection_item_id(payload)
    source = payload.get("source")
    if not source:
        raise MediaIngestJobError(
            "missing source",
            retryable=False,
            failure_code="media_ingest_missing_source",
        )

    source_kind = str(payload.get("source_kind") or "").lower() or "url"
    input_ref = payload.get("input_ref") or payload.get("original_filename") or source

    form_data = _build_form_data(payload)
    is_pdf = str(form_data.media_type) == "pdf"
    lease_id = str(job.get("lease_id") or "") if is_pdf else None

    def cancel_check() -> bool:
        if not is_pdf:
            return _should_cancel(jm, job_id)
        return not jm.owns_live_lease(job_id, lease_id or "")

    def publish_progress(percent: float, message: str) -> bool:
        updated = jm.update_job_progress(
            job_id, progress_percent=percent, progress_message=message, lease_id=lease_id,
            preserve_progress_at=PDF_SAVE_PROGRESS_PERCENT if is_pdf else None,
        )
        if updated:
            progress.percent = percent
            progress.message = message
        return updated

    temp_dir = payload.get("temp_dir")
    bound_upload = bound_upload_source(job, payload)
    # Bound inputs live through an SDK attempt until its durable disposition.
    cleanup_temp_dir = bool(payload.get("cleanup_temp_dir")) and bound_upload is None
    if not temp_dir:
        temp_dir = tempfile.mkdtemp(prefix="media_ingest_job_")
        cleanup_temp_dir = True

    db = None
    upload_handles = contextlib.ExitStack()
    try:
        # Keep the staged input alive even if Jobs recovers this parser's lease.
        upload_handles.enter_context(hold_staged_upload(job, payload))
        if not publish_progress(5, "prepare") and is_pdf:
            raise _MediaIngestStopped()


        if _should_cancel(jm, job_id):
            _mark_collection_item_status(
                user_id=user_id,
                item_id=planned_item_id,
                status="cancelled",
                latest_job_id=latest_job_id,
                error_summary="cancel requested before start",
            )
            _finalize_owned_cancelled(jm, job, reason="cancel requested before start")
            cleanup_temp_dir = cleanup_temp_dir or bound_upload is not None
            return {}

        _mark_collection_item_status(
            user_id=user_id,
            item_id=planned_item_id,
            status="processing",
            latest_job_id=latest_job_id,
        )

        if source_kind == "file":
            job_uuid = str(job.get("uuid") or "").strip()
            if not job_uuid:
                raise MediaIngestJobError("Missing upload job identity", failure_code="media_ingest_missing_identity")
            try:
                await _enforce_and_record_media_bytes(
                    user_id, Path(str(source)).stat().st_size,
                    op_id=f"media-ingestion-job:{user_id}:{job_uuid}",
                )
            except HTTPException as exc:
                if exc.status_code == 429:
                    raise MediaIngestJobError(
                        str(exc.detail), failure_code="media_ingest_daily_quota_exceeded",
                    ) from exc
                raise

        db = _create_db(user_id)
        db_path = getattr(db, "db_path_str", None) or getattr(db, "db_path", None) or ""
        client_id = getattr(db, "client_id", None) or str(user_id)
        loop = asyncio.get_running_loop()

        result_item = await find_duplicate_document_before_analysis(
            input_ref=str(input_ref),
            processing_source=str(source),
            is_url=(source_kind == "url"),
            form_data=form_data,
            temp_dir=Path(temp_dir),
            db=db,
        )
        analysis_refusal = None
        chunking_plan = None

        async def prepare_new_item() -> PreparedMediaBatch:
            nonlocal form_data, analysis_refusal, chunking_plan
            analysis_refusal = await _admit_or_refuse_analysis(form_data)
            if analysis_refusal is not None:
                form_data = form_data.model_copy(update={"perform_analysis": False})

            chunk_options, chunking_plan = await async_resolve_chunking_options_and_plan(
                form_data,
                media_type=str(form_data.media_type) if form_data.media_type else None,
                source_name=str(input_ref or source),
            )
            if chunk_options is not None and chunking_plan is None:
                try:
                    first_url = source if source_kind == "url" else None
                    first_filename = payload.get("original_filename")
                    chunk_options = apply_chunking_template_if_any(
                        form_data=form_data,
                        db=db,
                        chunking_options_dict=chunk_options,
                        owner_user_id=str(user_id),
                        TemplateClassifier=TemplateClassifier,
                        first_url=first_url,
                        first_filename=first_filename,
                    )
                except Exception as exc:
                    logger.debug("Chunking template auto-apply failed: {}", exc)

            return form_data, chunk_options, analysis_refusal

        if result_item is None:
            if is_pdf:
                if cancel_check():
                    raise _MediaIngestStopped()
            else:
                publish_progress(20, "process")

            if str(form_data.media_type) in {"video", "audio"}:
                urls = [source] if source_kind == "url" else []
                uploaded_paths = [source] if source_kind == "file" else []
                source_to_ref_map = {str(source): input_ref}

                results = await process_batch_media(
                    media_type=str(form_data.media_type),
                    urls=urls,
                    uploaded_file_paths=uploaded_paths,
                    source_to_ref_map=source_to_ref_map,
                    form_data=form_data,
                    chunk_options=None,
                    loop=loop,
                    db_path=str(db_path),
                    client_id=str(client_id),
                    temp_dir=Path(temp_dir),
                    user_id=int(user_id) if user_id.isdigit() else None,
                    cancel_check=cancel_check,
                    prepare_new_items=prepare_new_item,
                )
            else:
                form_data, chunk_options, _ = await prepare_new_item()
                progress_scope = pdf_job_progress(cancel_check, publish_progress) if is_pdf else contextlib.nullcontext()
                with progress_scope:
                    result = await process_document_like_item(
                        item_input_ref=str(input_ref),
                        processing_source=str(source),
                        media_type=form_data.media_type,
                        is_url=(source_kind == "url"),
                        form_data=form_data,
                        chunk_options=chunk_options,
                        temp_dir=temp_dir,
                        loop=loop,
                        db_path=str(db_path),
                        client_id=str(client_id),
                        user_id=int(user_id) if user_id.isdigit() else None,
                        cancel_check=cancel_check,
                        # Lets a later attempt of this job recognize what this one saved.
                        initial_version_uuid=str(job.get("uuid") or "").strip() or None,
                    )
                results = [result]

            result_item = results[0] if results else {}

        await store_original_files(
            results=[result_item], form_data=form_data, db=db, user_id=user_id,
            temp_dir=temp_dir, url_list=[str(input_ref)] if source_kind == "url" else [],
            saved_files_info=[{"path": source, "original_filename": input_ref}] if source_kind == "file" else [],
        )

        if cancel_check():
            raise _MediaIngestStopped()

        media_id = _require_saved_media(
            result_item, email_archive=form_data.media_type == "email" and (
                form_data.accept_archives or form_data.accept_mbox or form_data.accept_pst
            ),
        )
        if not publish_progress(90, "finalize") and is_pdf:
            raise _MediaIngestStopped()
        skipped = _is_skipped_existing_result(result_item)
        needs_index = not skipped
        if skipped and media_id is not None and _saved_by_earlier_attempt(job, db, int(media_id), form_data):
            skipped = False
            needs_index = (get_media_by_id(db, int(media_id)) or {}).get("vector_processing") != 1
            _report_as_own_save(result_item)

        if media_id is not None and needs_index and form_data.generate_embeddings:
            # PDF links are pinned to a media version. Publishing before the
            # readiness write lets that write immediately stale the outline.
            if is_pdf and not publish_progress(95, "embedding"):
                raise _MediaIngestStopped()

            def index_progress(done: int, total: int) -> None:
                # Reserve the last point for vector publication and the readiness write.
                # A provider fallback can restart the batch counter.
                percent = 95.0 + 4.0 * done / total
                if percent <= (progress.percent or 0):
                    return
                stage = "Saving search index" if done == total else "Indexing for search"
                try:
                    publish_progress(percent, f"{stage}: {done} of {total} passages")
                except Exception:
                    logger.warning("Cannot publish PDF indexing progress for job {}", job_id)

            with llm_call_context(**FRESH_ROOT):
                indexing = _schedule_embeddings(
                    media_id=int(media_id), user_id=user_id, db=db, form_data=form_data,
                    **({"on_batch": index_progress} if is_pdf else {}),
                )
                if not is_pdf:
                    asyncio.create_task(indexing)
                elif not await indexing:
                    result_item["status"] = "Warning"
                    result_item["warnings"] = [
                        *(result_item.get("warnings") or []),
                        "PDF saved. Semantic search is not ready. Use text search or retry indexing in My Media.",
                    ]

        if not publish_progress(100, "completed") and is_pdf:
            raise _MediaIngestStopped()

        final_chunking_plan = chunking_plan
        result_metadata = result_item.get("metadata")
        if isinstance(result_metadata, dict) and isinstance(
            result_metadata.get("chunking_plan"),
            dict,
        ):
            final_chunking_plan = result_metadata["chunking_plan"]
        job_result = {
            "status": result_item.get("status"),
            "media_id": media_id,
            "media_uuid": result_item.get("media_uuid"),
            "error": result_item.get("error"),
            "warnings": result_item.get("warnings"),
            "db_message": result_item.get("db_message") or (result_item.get("message") if skipped else None),
        }
        if "original_file_stored" in result_item:
            job_result["original_file_stored"] = result_item["original_file_stored"]
        if isinstance(result_metadata, dict):
            page_metadata = {
                key: result_metadata[key] for key in ("page_count", "page_map", "page_map_content_hash")
                if key in result_metadata
            }
            if page_metadata:
                job_result["metadata"] = page_metadata
        if media_id is None:
            job_result["child_db_results"] = result_item["child_db_results"]
        if final_chunking_plan is not None:
            job_result["chunking_plan"] = final_chunking_plan
        if analysis_refusal is not None and not skipped:
            _record_analysis_refusal(job_result, analysis_refusal)
        return job_result

    except (httpx.HTTPError, NetworkError, RetryExhaustedError, DownloadError) as exc:
        # Transport exceptions may render the entire request URL, including its credentials.
        status_code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else getattr(exc, "status_code", None)
        detail = f"Media source returned HTTP {status_code}" if isinstance(status_code, int) else "Media source download failed"
        raise MediaIngestJobError(
            detail, retryable=is_retryable_ingest_failure(exc), failure_code="media_ingest_processing_failed",
        ) from exc

    except _MediaIngestStopped:
        current = jm.get_job(job_id) or {}
        if current.get("uuid") == job.get("uuid") and current.get("status") == "cancelled":
            _mark_collection_item_status(
                user_id=user_id,
                item_id=planned_item_id,
                status="cancelled",
                latest_job_id=latest_job_id,
                error_summary="cancel requested during processing",
            )
            _finalize_owned_cancelled(jm, job, reason="cancel requested during processing")
            cleanup_temp_dir = cleanup_temp_dir or bound_upload is not None
        elif is_pdf:
            # Let Jobs spend the expiry retry budget once, even if this worker
            # notices the deadline before the next acquisition or recovery sweep.
            recovered = jm.recover_expired_lease(job_id, lease_id or "")
            current = jm.get_job(job_id) or {}
            if recovered and current.get("uuid") == job.get("uuid") and current.get("status") == "failed":
                cleanup_temp_dir = cleanup_temp_dir or bound_upload is not None
                _mark_collection_item_status(
                    user_id=user_id, item_id=planned_item_id, status="failed", latest_job_id=latest_job_id,
                    error_summary=current.get("error_message"),
                )
            if payload.get("temp_dir") and current.get("status") not in {
                "completed", "cancelled", "failed", "quarantined",
            }:
                cleanup_temp_dir = False
            raise WorkerLeaseLost() from None
        return {}

    finally:
        if db is not None:
            with contextlib.suppress(Exception):
                db.close_connection()
        upload_handles.close()
        if cleanup_temp_dir:
            cleanup_worker_staging(job, payload, temp_dir, _cleanup_temp_dir)


async def run_media_ingest_jobs_worker(
    stop_event: asyncio.Event | None = None,
    *,
    queue: str | None = None,
    worker_id: str | None = None,
) -> None:
    if stop_event is not None and stop_event.is_set():
        return
    if JobManager._ACQUIRE_GATE_ENABLED:
        logger.warning("Media Ingest Jobs worker starting with acquire gate enabled; clearing stale gate state")
    JobManager.set_acquire_gate(False)

    jm = _jobs_manager()
    queue_name = _resolve_worker_queue(queue)
    resolved_worker_id = (
        str(worker_id).strip() if worker_id and str(worker_id).strip() else f"media-ingest-worker-{queue_name}"
    )
    cfg = _build_worker_config(worker_id=resolved_worker_id, queue=queue_name)
    sdk = WorkerSDK(jm, cfg)
    progress_state = _ProgressState()

    async def _cancel_check(job: dict[str, Any]) -> bool:
        current = jm.get_job(int(job["id"])) or {}
        if current.get("status") != "cancelled":
            return False
        # No attempt can consume this upload without publishing prepare, then
        # observing a non-cancelled row. This also covers an expired original lease.
        if (
            job.get("uuid") == current.get("uuid")
            and current.get("progress_percent", True) is None
            and current.get("progress_message", True) is None
        ):
            cleanup_cancelled_upload(job, _normalize_payload(job.get("payload")))
        return True

    async def _handler(job: dict[str, Any]) -> dict[str, Any]:
        return await _handle_job(job, jm, progress_state)

    async def _settlement_rejected(job: dict[str, Any], outcome: dict[str, Any] | Exception) -> None:
        if job.get("job_type") != _MEDIA_JOB_TYPE:
            return
        # An unrelated incarnation or an active successor still owns its projection and input.
        stored = jm.get_job_or_archived_by_uuid(
            str(job["uuid"]), domain=_MEDIA_DOMAIN, owner_user_id=str(job["owner_user_id"]),
        )
        if stored and stored.get("status") == "cancelled" and stored.get("uuid") == job["uuid"]:
            await _sync_settled_media_job(job, outcome, cancelled=True)

    async def _watch_stop() -> None:
        if stop_event is None:
            return
        try:
            await stop_event.wait()
            sdk.stop()
        except Exception:
            sdk.stop()

    logger.info("Starting Media Ingest Jobs worker (queue={}, worker={})", queue_name, resolved_worker_id)
    watcher = asyncio.create_task(_watch_stop())
    try:
        # The trusted dispatcher crosses Job owners; content work still uses each persisted owner.
        with JobManager.scoped_rls_context(is_admin=True, domain_allowlist=_MEDIA_DOMAIN, owner_user_id=None):
            await sdk.run(
                handler=_handler, cancel_check=_cancel_check,
                on_completed=_sync_settled_media_job, on_failed=_sync_settled_media_job,
                on_completion_rejected=_settlement_rejected, on_failure_rejected=_settlement_rejected,
            )
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


async def run_media_ingest_heavy_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    heavy_queue = (os.getenv("MEDIA_INGEST_JOBS_HEAVY_QUEUE") or "").strip() or "low"
    concurrency = max(1, min(4, _coerce_int(os.getenv("MEDIA_INGEST_HEAVY_JOBS_CONCURRENCY"), 2)))
    worker_prefix = f"media-ingest-worker-{heavy_queue}"
    if concurrency == 1:
        await run_media_ingest_jobs_worker(stop_event, queue=heavy_queue, worker_id=worker_prefix)
        return

    pool_id = uuid4().hex
    async with asyncio.TaskGroup() as pool:
        for slot in range(1, concurrency + 1):
            worker_id = f"{worker_prefix}-{pool_id}-{slot}"
            pool.create_task(
                run_media_ingest_jobs_worker(stop_event, queue=heavy_queue, worker_id=worker_id),
                name=worker_id,
            )


async def main(heavy: bool = False) -> None:
    """Load the provider-override store, then take jobs: every LLM call refuses until it is loaded (TASK-15581)."""
    from tldw_Server_API.app.core.Moderation.gateway_hooks import register_moderation_gateway_hooks
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import standalone_llm_provider_overrides
    from tldw_Server_API.app.services.shutdown_post_worker_services import shutdown_owned_ocr

    await asyncio.to_thread(register_moderation_gateway_hooks, worker=True)
    try:
        async with standalone_llm_provider_overrides():
            await (run_media_ingest_heavy_jobs_worker() if heavy else run_media_ingest_jobs_worker())
    finally:
        # Embedded workers share the app's registry. Only the standalone pool owns this drain.
        await shutdown_owned_ocr()


async def _run_cli(heavy: bool) -> None:
    """Let a POSIX supervisor's SIGTERM unwind the standalone worker's cleanup."""
    import signal

    if os.name != "posix":
        await main(heavy=heavy)
        return
    loop = asyncio.get_running_loop()
    worker = asyncio.create_task(main(heavy=heavy))
    loop.add_signal_handler(signal.SIGTERM, worker.cancel)
    try:
        await worker
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a media ingest Jobs worker")
    parser.add_argument("--heavy", action="store_true", help="Run the heavy ingest worker pool")
    with contextlib.suppress(KeyboardInterrupt, asyncio.CancelledError):
        asyncio.run(_run_cli(heavy=parser.parse_args().heavy))
