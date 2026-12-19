from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import threading
from collections.abc import AsyncIterator
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from cachetools import LRUCache
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field, UUID4
from starlette.responses import JSONResponse
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import try_get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    check_rate_limit,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
    RequirePermission,
    User,
)
from tldw_Server_API.app.api.v1.API_Deps.billing_deps import require_within_limit
from tldw_Server_API.app.api.v1.API_Deps.storage_quota_guard import guard_storage_quota
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
from tldw_Server_API.app.api.v1.API_Deps.media_add_deps import get_add_media_form
from tldw_Server_API.app.api.v1.API_Deps.media_processing_deps import media_analysis_requested
from tldw_Server_API.app.api.v1.API_Deps.validations_deps import file_validator_instance
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.api.v1.schemas.media_request_models import AddMediaForm
from tldw_Server_API.app.api.v1.schemas.pagination import OffsetPaginationMeta
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_CREATE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log
from tldw_Server_API.app.core.Ingestion_Media_Processing.staged_upload import (
    bound_upload_source,
    cleanup_cancelled_upload,
    upload_staging_directory,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.job_progress import PDF_SAVE_PROGRESS_PERCENT
from tldw_Server_API.app.core.Jobs import queue_stats
from tldw_Server_API.app.core.Jobs.manager import JobCancellationTooLate, JobManager, MediaUploadConflict
from tldw_Server_API.app.core.Utils.jobs_operation_contracts import IdempotentOperationUnavailableError
from tldw_Server_API.app.core.Logging.log_context import ensure_request_id, ensure_traceparent
from tldw_Server_API.app.core.Streaming.streams import SSEStream
from tldw_Server_API.app.core.exceptions import BadRequestError
from tldw_Server_API.app.core.testing import env_flag_enabled, is_test_mode
from tldw_Server_API.app.services.worker_startup_policy import media_ingest_heavy_worker_available
from tldw_Server_API.app.services.app_lifecycle import assert_may_start_work
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS
import tldw_Server_API.app.core.Ingestion_Media_Processing.input_sourcing as _input_sourcing

router = APIRouter()

MAX_CACHED_JOB_MANAGER_INSTANCES = 4
MAX_MEDIA_INGEST_JOBS_OFFSET = 10_000
_job_manager_cache: LRUCache = LRUCache(maxsize=MAX_CACHED_JOB_MANAGER_INSTANCES)
_job_manager_lock = threading.Lock()
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py
_TERMINAL_MEDIA_INGEST_JOB_STATUSES = frozenset({"completed", "failed", "cancelled", "quarantined"})


def get_job_manager() -> JobManager:
    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    db_path = (os.getenv("JOBS_DB_PATH") or "").strip()
    cache_key = f"url:{db_url}" if db_url else f"path:{db_path or 'default'}"
    with _job_manager_lock:
        cached = _job_manager_cache.get(cache_key)
        if cached is not None:
            return cached

        if not db_url:
            job_manager = JobManager(db_path=Path(db_path)) if db_path else JobManager()
        else:
            backend = "postgres" if db_url.startswith("postgres") else None
            job_manager = JobManager(backend=backend, db_url=db_url)

        _job_manager_cache[cache_key] = job_manager
        return job_manager


class MediaIngestJobItem(BaseModel):
    id: int
    uuid: str | None
    source: str
    source_kind: str
    status: str
    collection_id: str | None = None
    planned_item_id: str | None = None
    idempotency_key: str | None = None


class UnpublishedUploadValidationResponse(JSONResponse):
    """A single upload was rejected while staging, before Jobs admission was attempted."""


class SubmitMediaIngestJobsResponse(BaseModel):
    batch_id: str
    jobs: list[MediaIngestJobItem]
    errors: list[str] = Field(default_factory=list)


class MediaIngestJobStatus(BaseModel):
    id: int
    uuid: str | None
    status: str
    job_type: str
    owner_user_id: str | None
    created_at: str | None
    started_at: str | None
    completed_at: str | None
    cancelled_at: str | None
    cancellation_reason: str | None
    progress_percent: float | None
    progress_message: str | None
    result: dict[str, Any] | None
    error_message: str | None
    media_type: str | None = None
    source: str | None = None
    source_kind: str | None = None
    batch_id: str | None = None
    collection_id: str | None = None
    planned_item_id: str | None = None
    idempotency_key: str | None = None


class CancelMediaIngestJobResponse(BaseModel):
    success: bool
    job_id: int
    status: str
    message: str | None = None


class CancelMediaIngestBatchResponse(BaseModel):
    success: bool
    batch_id: str
    requested: int
    cancelled: int
    already_terminal: int
    failed: int = 0
    message: str | None = None


class MediaIngestJobListResponse(BaseModel):
    batch_id: str
    jobs: list[MediaIngestJobStatus]
    limit: int
    offset: int
    has_more: bool
    next_offset: int | None
    pagination: OffsetPaginationMeta


def _cleanup_dir(path_str: str) -> None:
    try:
        shutil.rmtree(path_str, ignore_errors=True)
    except Exception:
        logger.debug("Failed to cleanup media ingest temp dir")


def _validate_submit_inputs(
    media_type: Any,
    urls: list[str] | None,
    files: list[UploadFile] | None,
) -> None:
    if urls or files:
        return

    logger.warning("No URLs or files provided in media ingest job submit request")
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            "No valid media sources supplied. At least one 'url' in the "
            "'urls' list or one 'file' in the 'files' list must be provided."
        ),
    )


def _coerce_form_string_list(value: Any) -> list[str]:
    """Return trimmed form values from repeated fields, JSON strings, or scalar input."""
    if value is None:
        return []
    raw_values = value if isinstance(value, list) else [value]
    out: list[str] = []
    for raw in raw_values:
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            out.extend(_coerce_form_string_list(list(raw)))
            continue
        text = str(raw).strip()
        if not text:
            continue
        if text.startswith("[") or text.startswith('"'):
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError, json.JSONDecodeError):
                parsed = None
            if isinstance(parsed, list):
                out.extend(str(item).strip() for item in parsed if str(item).strip())
                continue
            if isinstance(parsed, str) and parsed.strip():
                out.append(parsed.strip())
                continue
        out.append(text)
    return out


def _coerce_form_string(value: Any) -> str | None:
    """Return the first normalized form string value, if one is present."""
    values = _coerce_form_string_list(value)
    return values[0] if values else None


def _coerce_positive_int(value: Any) -> int | None:
    """Parse a positive integer identifier from form data, ignoring invalid values."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _validate_per_url_binding_list(
    *,
    name: str,
    values: list[str],
    url_count: int,
) -> None:
    """Ensure optional per-URL binding arrays line up with the submitted URL count."""
    if not values:
        return
    if len(values) == url_count:
        return
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=f"{name} must match the number of URL items.",
    )


def _resolve_submit_bindings(
    *,
    url_count: int,
    single_upload: bool,
    media_collection_id: Any,
    collection_id: Any,
    media_collection_item_id: Any,
    planned_item_ids: Any,
    idempotency_key: Any,
    idempotency_keys: Any,
) -> tuple[str | None, list[str], list[str]]:
    """Bind lists to URLs, or bind singular fields to a single uploaded file."""
    collection_id_value = _coerce_form_string(media_collection_id) or _coerce_form_string(collection_id)
    planned_values = _coerce_form_string_list(planned_item_ids)
    key_values = _coerce_form_string_list(idempotency_keys)
    single_planned = _coerce_form_string(media_collection_item_id)
    single_key = _coerce_form_string(idempotency_key)
    if single_upload and not (planned_values or key_values):
        return collection_id_value, [single_planned] if single_planned else [], [single_key] if single_key else []
    if single_planned and not planned_values:
        planned_values = [single_planned]
    if single_key and not key_values:
        key_values = [single_key]

    _validate_per_url_binding_list(
        name="planned_item_ids",
        values=planned_values,
        url_count=url_count,
    )
    _validate_per_url_binding_list(
        name="idempotency_keys",
        values=key_values,
        url_count=url_count,
    )
    return collection_id_value, planned_values, key_values


def _require_unplanned_job_bindings(
    request: Request, db: CollectionsDatabase | None, items: list[str], keys: list[str],
) -> None:
    """Reserve durable plan identities for the receiving route that consumed the attempt."""
    if not (items or keys) or (request is not None and "plan_key" in request.path_params):
        return
    if db is None:
        raise HTTPException(503, "Cannot verify the collection binding for this submission.")
    if any(db.is_quick_ingest_plan_item(i) for value in items if (i := _coerce_positive_int(value))) or any(
        db.is_quick_ingest_plan_attempt_key(key) for key in keys
    ):
        raise HTTPException(409, "Submit this collection plan source through its plan dispatch route.")


def _apply_collection_binding_to_payload(
    payload: dict[str, Any],
    *,
    collection_id: str | None,
    planned_item_id: str | None,
    idempotency_key: str | None,
) -> None:
    """Attach durable collection binding fields to a job payload when supplied."""
    if collection_id:
        payload["collection_id"] = collection_id
    if planned_item_id:
        payload["planned_item_id"] = planned_item_id
    if idempotency_key:
        payload["idempotency_key"] = idempotency_key


def _submit_failure_message(exc: Exception) -> str:
    """Return a bounded, user-safe message for collection submit-failure tracking."""
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, str):
            return detail.strip() or "Media ingest job submission failed"
        return str(detail).strip() or "Media ingest job submission failed"
    return str(exc).strip() or "Media ingest job submission failed"


def _mark_collection_item_submit_failed(
    *,
    collections_db: CollectionsDatabase | None,
    planned_item_id: Any,
    error_summary: str,
) -> None:
    """Mark a planned collection item as submit_failed using the injected DB handle."""
    item_id = _coerce_positive_int(planned_item_id)
    if item_id is None or collections_db is None:
        return

    try:
        collections_db.update_media_collection_item_status(
            item_id,
            status="submit_failed",
            latest_job_id=None,
            error_summary=error_summary[:1000],
        )
    except Exception as exc:
        logger.warning(
            "Media collection item submit-failure sync failed for item {}: {}",
            item_id,
            exc,
        )


def _normalize_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return dict(payload)
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            logger.debug(
                "Failed to parse payload as JSON (length={}, error={})",
                len(payload),
                exc,
            )
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _parse_job_created_at(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return None
    return None


def _is_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _is_heavy_media_ingest_request(form_data: AddMediaForm) -> bool:
    media_type = str(getattr(form_data, "media_type", "") or "").strip().lower()
    if media_type in {"audio", "video"}:
        return True
    return bool(getattr(form_data, "enable_ocr", False)) or media_analysis_requested(form_data)


def _heavy_media_ingest_worker_available() -> bool:
    return media_ingest_heavy_worker_available(
        sidecar_mode=env_flag_enabled("TLDW_WORKERS_SIDECAR_MODE"),
    )


def _default_media_ingest_queue() -> str:
    """Return the queue served by the primary media worker."""
    return (os.getenv("MEDIA_INGEST_JOBS_DEFAULT_QUEUE") or "default").strip() or "default"


def _resolve_media_ingest_queue(form_data: AddMediaForm) -> str:
    default_queue = _default_media_ingest_queue()
    route_heavy = _is_truthy(os.getenv("MEDIA_INGEST_JOBS_ROUTE_HEAVY", "true"))
    if not route_heavy:
        return default_queue
    if not _is_heavy_media_ingest_request(form_data):
        return default_queue
    if not _heavy_media_ingest_worker_available():
        return default_queue
    # Keep fallback within JobManager standard queue names unless explicitly overridden.
    heavy_queue = (os.getenv("MEDIA_INGEST_JOBS_HEAVY_QUEUE") or "low").strip() or "low"
    return heavy_queue


class _UnconfirmedUpload(RuntimeError):
    """Jobs may own this upload, so neither remove it nor mark its item failed."""


def _recover_upload_admission(
    jm: JobManager, job_uuid: UUID, owner: str, payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Only this request's server-issued UUID can transfer ownership of its new file."""
    try:
        row = jm.get_job_or_archived_by_uuid(str(job_uuid), domain="media_ingest", owner_user_id=owner)
    except Exception as exc:
        raise _UnconfirmedUpload from exc
    if row is None:
        return None
    stored = _normalize_payload(row.get("payload"))
    if (
        row.get("archived")
        or str(row.get("owner_user_id")) != owner
        or stored.get("batch_id") != payload["batch_id"]
        or bound_upload_source(row, stored) != Path(payload["source"])
    ):
        raise _UnconfirmedUpload
    return row


def _create_media_ingest_job(
    *,
    jm: JobManager,
    selected_queue: str,
    payload: dict[str, Any],
    current_user: User,
    batch_id: str,
    request_id: str | None,
    trace_id: str | None,
    job_uuid: UUID | None = None,
) -> dict[str, Any]:
    job_key = payload.get("idempotency_key")
    if payload.get("source_kind") == "file" and job_key:
        # Collection item IDs are local to each owner's database.
        job_key = f"media-upload:{current_user.id}:{job_key}"
        previous = _find_collection_retry_job(jm, str(current_user.id), job_key)
        if previous and previous.get("archived"):
            raise HTTPException(status_code=409, detail="The original upload job was archived.")
        # Keep multipart admission (including cancellation) authoritative on replay.
        selected_queue = str(previous["queue"]) if previous else _default_media_ingest_queue()
    elif payload.get("planned_item_id") and job_key:
        job_key = _collection_url_job_key(str(current_user.id), job_key)
        selected_queue = _default_media_ingest_queue()
    try:
        return jm.create_job(
            domain="media_ingest",
            queue=selected_queue,
            job_type="media_ingest_item",
            payload=payload,
            batch_group=batch_id,
            owner_user_id=str(current_user.id),
            priority=5,
            max_retries=3,
            idempotency_key=job_key,
            request_id=request_id,
            trace_id=trace_id,
            job_uuid=job_uuid,
        )
    except MediaUploadConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except BadRequestError as exc:
        message = str(exc).strip() or "Invalid media ingest job request"
        normalized = message.lower()
        status_code = (
            status.HTTP_429_TOO_MANY_REQUESTS if "concurrent job limit" in normalized else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(status_code=status_code, detail=message) from exc
    except Exception:
        if job_uuid is None:
            raise
        # A commit can succeed before the Jobs facade returns its acknowledgement.
        recovered = _recover_upload_admission(jm, job_uuid, str(current_user.id), payload)
        if recovered is None:
            raise
        return recovered


def _owned_upload_batch_id(user: User, upload_batch_id: UUID4) -> str:
    """Bind the browser nonce to the authenticated owner before admission or cancellation."""
    return str(uuid5(NAMESPACE_URL, f"vadem:quick-ingest:{user.id}:{upload_batch_id}"))


def _principal_has_admin_claims(principal: AuthPrincipal) -> bool:
    roles = {str(role).strip().lower() for role in (principal.roles or []) if str(role).strip()}
    if "admin" in roles:
        return True
    permissions = {
        str(permission).strip().lower() for permission in (principal.permissions or []) if str(permission).strip()
    }
    return bool(permissions & _ADMIN_CLAIM_PERMISSIONS)


async def get_scoped_job_manager(
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    manager: JobManager = Depends(get_job_manager),
) -> AsyncIterator[JobManager]:
    """Keep the authenticated tenant bound through response streaming and cleanup."""
    with JobManager.scoped_rls_context(
        is_admin=_principal_has_admin_claims(principal),
        domain_allowlist="media_ingest",
        owner_user_id=str(current_user.id),
    ):
        yield manager


def _job_to_status(job: dict[str, Any]) -> MediaIngestJobStatus:
    payload = _normalize_payload(job.get("payload"))
    id_value = job.get("id")
    if id_value is None:
        raise ValueError(f"Missing job id in job: {job!r}")
    try:
        job_id = int(id_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid job id {id_value!r} in job: {job!r}") from exc
    timestamps = {}
    for field in ("created_at", "started_at", "completed_at", "cancelled_at"):
        value = job.get(field)
        timestamps[field] = value.isoformat() if isinstance(value, datetime) else value
    return MediaIngestJobStatus(
        **timestamps,
        id=job_id,
        uuid=job.get("uuid"),
        status=job.get("status"),
        job_type=job.get("job_type"),
        owner_user_id=job.get("owner_user_id"),
        cancellation_reason=job.get("cancellation_reason"),
        progress_percent=job.get("progress_percent"),
        progress_message=job.get("progress_message"),
        result=job.get("result"),
        error_message=job.get("error_message"),
        media_type=payload.get("media_type"),
        source=payload.get("source"),
        source_kind=payload.get("source_kind"),
        batch_id=payload.get("batch_id"),
        collection_id=payload.get("collection_id"),
        planned_item_id=payload.get("planned_item_id"),
        idempotency_key=payload.get("idempotency_key"),
    )


def _collect_jobs_for_batch(
    *,
    jm: JobManager,
    batch_id: str,
    owner_filter: str | None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    if not batch_id:
        return []

    matched = jm.list_jobs(
        domain="media_ingest",
        owner_user_id=owner_filter,
        batch_group=batch_id,
        limit=limit,
        sort_by="created_at",
        sort_order="desc",
    )
    if len(matched) >= limit:
        return matched[:limit]

    # Jobs created before the indexed ``batch_group`` column carry their batch
    # only in its payload. They are the only ones the index cannot find, so this
    # scan reads just those rows: one indexed, empty page when there are none.
    page_limit = min(500, max(limit, 100))
    seen_ids = {int(job.get("id")) for job in matched if job.get("id") is not None}
    cursor_created_at: datetime | None = None
    cursor_id: int | None = None
    last_cursor: tuple[datetime, int] | None = None

    while len(matched) < limit:
        jobs = jm.list_jobs(
            domain="media_ingest",
            owner_user_id=owner_filter,
            missing_batch_group=True,
            limit=page_limit,
            created_before=cursor_created_at,
            before_id=cursor_id,
            sort_by="created_at",
            sort_order="desc",
        )
        if not jobs:
            break
        for job in jobs:
            raw_job_id = job.get("id")
            if raw_job_id is not None and int(raw_job_id) in seen_ids:
                continue
            payload = _normalize_payload(job.get("payload"))
            if str(payload.get("batch_id") or "") == batch_id:
                matched.append(job)
                if raw_job_id is not None:
                    seen_ids.add(int(raw_job_id))
                if len(matched) >= limit:
                    return matched[:limit]
        if len(jobs) < page_limit:
            break
        last_job = jobs[-1]
        next_created_at = _parse_job_created_at(last_job.get("created_at"))
        next_id_raw = last_job.get("id")
        if next_created_at is None or next_id_raw is None:
            break
        next_cursor = (next_created_at, int(next_id_raw))
        if last_cursor == next_cursor:
            break
        last_cursor = next_cursor
        cursor_created_at, cursor_id = next_cursor

    return matched[:limit]


def _batch_exists_for_any_owner(
    *,
    jm: JobManager,
    batch_id: str,
) -> bool:
    if not batch_id:
        return False
    jobs = _collect_jobs_for_batch(
        jm=jm,
        batch_id=batch_id,
        owner_filter=None,
        limit=1,
    )
    return bool(jobs)


def _resolve_batch_or_session_id(
    *,
    batch_id: str | None,
    session_id: str | None,
) -> str:
    resolved = str(batch_id or session_id or "").strip()
    if resolved:
        return resolved
    raise HTTPException(status_code=400, detail="Either batch_id or session_id is required")


def _collection_url_job_key(owner: str, key: str) -> str:
    """Scope the Jobs key while preserving the client-facing collection retry key."""
    return f"media-collection-url:{len(owner)}:{owner}:{key}"


def _find_collection_retry_job(jm: JobManager, owner: str, key: str) -> dict[str, Any] | None:
    """Recover prior routing without assuming the heavy worker is still available."""
    try:
        return jm.get_job_or_archived_by_idempotency_key(
            idempotency_key=key, owner_user_id=owner, domain="media_ingest", queue=None, job_type="media_ingest_item",
        )
    except IdempotentOperationUnavailableError as exc:
        raise HTTPException(status_code=409, detail="Could not verify a unique stored job for this retry key.") from exc


def _url_job_item(row: dict[str, Any], payload: dict[str, Any]) -> MediaIngestJobItem:
    """Build the submit receipt from its confirmed URL job and collection binding."""
    return MediaIngestJobItem(
        id=int(row["id"]), uuid=row.get("uuid"), source=payload["source"], source_kind="url",
        status=row["status"], collection_id=payload.get("collection_id"),
        planned_item_id=payload.get("planned_item_id"), idempotency_key=payload.get("idempotency_key"),
    )


def _confirmed_url_job_batch(row: dict[str, Any], payload: dict[str, Any], owner: str) -> str:
    """Verify the persisted owner and source before acknowledging an idempotent URL job."""
    stored = _normalize_payload(row.get("payload"))
    if (row.get("archived") or str(row.get("owner_user_id")) != owner or not stored.get("batch_id")
            or any(stored.get(field) != payload.get(field) for field in
                   ("source", "source_kind", "collection_id", "planned_item_id", "idempotency_key"))):
        raise HTTPException(status_code=409, detail="This retry identity does not match an active job for this source.")
    return str(stored["batch_id"])


def _require_exact_replay_group(jm: JobManager, owner: str, batch_id: str, job_ids: set[int]) -> None:
    """A replay receipt may cancel only its own set of jobs."""
    members = _collect_jobs_for_batch(jm=jm, batch_id=batch_id, owner_filter=owner, limit=len(job_ids) + 1)
    if {int(member["id"]) for member in members} != job_ids:
        raise HTTPException(status_code=409, detail="Retry the original batch together to keep its cancellation scope.")


def _existing_collection_url_batch(
    jm: JobManager, owner: str, urls: list[str], collection_id: str | None,
    planned_ids: list[str], keys: list[str], has_uploads: bool,
) -> SubmitMediaIngestJobsResponse | None:
    """Resolve same-owner current and legacy receipts before admitting any new source."""
    if not urls or not planned_ids or not keys:
        return None
    jobs = []
    groups = set()
    for url, item_id, key in zip(urls, planned_ids, keys, strict=True):
        for candidate in (_collection_url_job_key(owner, key), key):
            row = _find_collection_retry_job(jm, owner, candidate)
            if row is not None:
                payload = {"source": url, "source_kind": "url", "collection_id": collection_id,
                           "planned_item_id": item_id, "idempotency_key": key}
                groups.add(_confirmed_url_job_batch(row, payload, owner))
                jobs.append(_url_job_item(row, payload))
                break
    if not jobs:
        return None
    if has_uploads or len(jobs) != len(urls) or len(groups) != 1:
        raise HTTPException(status_code=409, detail="Submit new sources separately from previously accepted jobs.")
    batch_id = groups.pop()
    _require_exact_replay_group(jm, owner, batch_id, {job.id for job in jobs})
    return SubmitMediaIngestJobsResponse(batch_id=batch_id, jobs=jobs)


@router.post(
    "/ingest/jobs",
    response_model=SubmitMediaIngestJobsResponse,
    summary="Submit async media ingestion jobs (one job per item)",
    tags=["Media Ingestion Jobs"],
    dependencies=[
        Depends(RequirePermission(MEDIA_CREATE)),
        Depends(rbac_rate_limit("media.create")),
        Depends(guard_storage_quota),
        # Pessimistic pre-check: verifies at least 1 MB of storage quota
        # remains.  Actual size is unknown until after ingestion completes,
        # so the real usage is recorded post-ingestion by the job worker.
        Depends(require_within_limit(LimitCategory.STORAGE_MB, 1)),
        Depends(require_within_limit(LimitCategory.API_CALLS_DAY, 1)),
    ],
)
async def submit_media_ingest_jobs(
    request: Request,
    form_data: AddMediaForm = Depends(get_add_media_form),
    files: list[UploadFile] | None = File(None, description="Optional media uploads"),
    upload_batch_id: UUID4 | None = Form(None, description="Cancellation identity for a single-file upload"),
    media_collection_id: str | None = Form(
        None,
        description="Optional durable media collection id for this job batch",
    ),
    collection_id: str | None = Form(
        None,
        description="Alias for media_collection_id",
    ),
    media_collection_item_id: str | None = Form(
        None,
        description="Optional planned collection item id for single-item submits",
    ),
    planned_item_ids: list[str] | None = Form(
        None,
        description="Optional JSON/list of planned collection item ids, one per URL",
    ),
    idempotency_key: str | None = Form(
        None,
        description="Optional idempotency key for single-item submits",
    ),
    idempotency_keys: list[str] | None = Form(
        None,
        description="Optional JSON/list of idempotency keys, one per URL",
    ),
    current_user: User = Depends(get_request_user),
    jm: JobManager = Depends(get_scoped_job_manager),
    collections_db: CollectionsDatabase | None = Depends(try_get_collections_db_for_user),
) -> SubmitMediaIngestJobsResponse | JSONResponse:
    rid = ensure_request_id(request) if request is not None else None
    tp = ensure_traceparent(request) if request is not None else ""

    # Normalize sentinel urls=[''] from some clients.
    if form_data.urls and form_data.urls == [""]:
        form_data.urls = None

    _validate_submit_inputs(form_data.media_type, form_data.urls, files)

    options = form_data.model_dump(mode="json")
    options.pop("urls", None)
    options.pop("keywords", None)
    selected_queue = _resolve_media_ingest_queue(form_data)

    if upload_batch_id is not None and (len(files or []) != 1 or form_data.urls):
        raise HTTPException(status_code=400, detail="Upload cancellation identity requires one file")
    batch_id = _owned_upload_batch_id(current_user, upload_batch_id) if upload_batch_id else str(uuid4())
    jobs: list[MediaIngestJobItem] = []
    errors: list[str] = []
    error_response_type = JSONResponse
    first_url_submit_exception: Exception | None = None
    url_failure_count = 0

    url_list = [str(url).strip() for url in form_data.urls or [] if url and str(url).strip()]
    valid_url_count = len(url_list)
    single_upload = not valid_url_count and len(files or []) == 1
    collection_id_value, planned_item_values, idempotency_key_values = _resolve_submit_bindings(
        url_count=valid_url_count,
        single_upload=single_upload,
        media_collection_id=media_collection_id,
        collection_id=collection_id,
        media_collection_item_id=media_collection_item_id,
        planned_item_ids=planned_item_ids,
        idempotency_key=idempotency_key,
        idempotency_keys=idempotency_keys,
    )
    _require_unplanned_job_bindings(request, collections_db, planned_item_values, idempotency_key_values)
    owner = str(current_user.id)
    replay = _existing_collection_url_batch(
        jm, owner, url_list, collection_id_value, planned_item_values, idempotency_key_values, bool(files),
    )
    if replay is not None:
        return replay

    for url_index, url in enumerate(url_list):
        planned_item_id = planned_item_values[url_index] if planned_item_values else None
        item_idempotency_key = idempotency_key_values[url_index] if idempotency_key_values else None
        payload: dict[str, Any] = {
            "batch_id": batch_id,
            "media_type": str(form_data.media_type),
            "source": str(url).strip(),
            "source_kind": "url",
            "input_ref": str(url).strip(),
            "options": options,
        }
        _apply_collection_binding_to_payload(
            payload,
            collection_id=collection_id_value,
            planned_item_id=planned_item_id,
            idempotency_key=item_idempotency_key,
        )
        try:
            row = _create_media_ingest_job(
                jm=jm,
                selected_queue=selected_queue,
                payload=payload,
                current_user=current_user,
                batch_id=batch_id,
                request_id=rid,
                trace_id=tp or None,
            )
            row_id = row.get("id")
            if row_id is None:
                raise ValueError(f"Job creation returned no id: {row!r}")
            if item_idempotency_key:
                actual_batch = _confirmed_url_job_batch(row, payload, owner)
                if actual_batch != batch_id:
                    if valid_url_count != 1 or files:
                        raise HTTPException(status_code=409, detail="This source was accepted in a concurrent batch.")
                    _require_exact_replay_group(jm, owner, actual_batch, {int(row_id)})
                    return SubmitMediaIngestJobsResponse(batch_id=actual_batch, jobs=[_url_job_item(row, payload)])
        except Exception as exc:
            if isinstance(exc, HTTPException) and exc.status_code == 409:
                if not jobs:
                    raise
                errors.append(f"{url}: {exc.detail}")
                continue
            url_failure_count += 1
            if first_url_submit_exception is None:
                first_url_submit_exception = exc
            error_message = _submit_failure_message(exc)
            _mark_collection_item_submit_failed(
                collections_db=collections_db,
                planned_item_id=planned_item_id,
                error_summary=error_message,
            )
            errors.append(f"{payload['source']}: {error_message}")
            continue
        jobs.append(_url_job_item(row, payload))

    if files:
        for upload in files:
            temp_dir_path = None
            planned_item_id = planned_item_values[0] if single_upload and planned_item_values else None
            try:
                upload_uuid = uuid4()
                temp_dir = upload_staging_directory(upload_uuid)
                temp_dir.mkdir(mode=0o700)
                temp_dir_path = str(temp_dir)
                saved_files, file_errors = await _input_sourcing.save_uploaded_files(
                    [upload],
                    temp_dir=temp_dir,
                    validator=file_validator_instance,
                    expected_media_type_key=str(form_data.media_type),
                )
                if file_errors or not saved_files:
                    if single_upload:
                        error_response_type = UnpublishedUploadValidationResponse
                    errors.extend([err.get("error") or "Failed to stage upload" for err in file_errors] or ["Failed to stage upload"])
                    _mark_collection_item_submit_failed(
                        collections_db=collections_db, planned_item_id=planned_item_id, error_summary=errors[-1],
                    )
                    continue

                saved = saved_files[0]
                source_path = str(saved.get("path"))
                original_filename = saved.get("original_filename")
                input_ref = saved.get("input_ref") or original_filename or source_path

                payload = {
                    "batch_id": batch_id,
                    "media_type": str(form_data.media_type),
                    "source": source_path,
                    "source_kind": "file",
                    "input_ref": input_ref,
                    "original_filename": original_filename,
                    "temp_dir": temp_dir_path,
                    "cleanup_temp_dir": True,
                    "options": options,
                }
                if single_upload:
                    _apply_collection_binding_to_payload(
                        payload,
                        collection_id=collection_id_value,
                        planned_item_id=planned_item_id,
                        idempotency_key=idempotency_key_values[0] if idempotency_key_values else None,
                    )
                if upload_batch_id is not None:
                    payload["upload_batch_id"] = str(upload_batch_id)
                row = _create_media_ingest_job(
                    jm=jm,
                    selected_queue=selected_queue,
                    payload=payload,
                    current_user=current_user,
                    batch_id=batch_id,
                    request_id=rid,
                    trace_id=tp or None,
                    job_uuid=upload_uuid,
                )
                stored_payload = _normalize_payload(row.get("payload"))
                if (not payload.get("idempotency_key") or str(row.get("uuid")) == str(upload_uuid)
                        or stored_payload.get("source") == source_path):
                    # The new job owns these bytes even if building its acknowledgement fails.
                    temp_dir_path = None
                else:
                    # A replay keeps the original job and batch. This request's staging is still ours.
                    if (str(row.get("owner_user_id")) != str(current_user.id)
                            or not stored_payload.get("source") or not stored_payload.get("batch_id")
                            or not all(stored_payload.get(key) == payload.get(key)
                                       for key in ("source_kind", "collection_id", "planned_item_id", "idempotency_key"))):
                        raise HTTPException(status_code=409, detail="Upload identity already in use.")
                    source_path = stored_payload["source"]
                    batch_id = stored_payload["batch_id"]
                row_id = row.get("id")
                if row_id is None:
                    raise ValueError("Job creation returned no id.")
                jobs.append(
                    MediaIngestJobItem(
                        id=int(row_id),
                        uuid=row.get("uuid"),
                        source=source_path,
                        source_kind="file",
                        status=row.get("status"),
                        collection_id=payload.get("collection_id"),
                        planned_item_id=payload.get("planned_item_id"),
                        idempotency_key=payload.get("idempotency_key"),
                    )
                )
            except _UnconfirmedUpload:
                temp_dir_path = None
                logger.warning("Retaining staging for unconfirmed media upload {}", upload_uuid)
                errors.append("Could not confirm upload submission")
            except HTTPException as exc:
                # A conflicting retry may refer to a job that already owns the collection item.
                if exc.status_code != 409:
                    _mark_collection_item_submit_failed(
                        collections_db=collections_db, planned_item_id=planned_item_id, error_summary=_submit_failure_message(exc),
                    )
                raise
            except Exception:
                logger.warning("Failed to stage upload for ingest jobs")
                errors.append("Upload staging failed")
                _mark_collection_item_submit_failed(
                    collections_db=collections_db, planned_item_id=planned_item_id, error_summary=errors[-1],
                )
            finally:
                if temp_dir_path:
                    _cleanup_dir(temp_dir_path)

    if not jobs:
        if first_url_submit_exception is not None and valid_url_count == 1 and url_failure_count == 1 and not files:
            raise first_url_submit_exception
        if errors:
            return error_response_type(
                status_code=status.HTTP_207_MULTI_STATUS,
                content=SubmitMediaIngestJobsResponse(
                    batch_id=batch_id,
                    jobs=[],
                    errors=errors,
                ).model_dump(),
            )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid media sources supplied.",
        )

    return SubmitMediaIngestJobsResponse(batch_id=batch_id, jobs=jobs, errors=errors)


@router.get(
    "/ingest/jobs/{job_id}",
    response_model=MediaIngestJobStatus,
    summary="Get media ingest job status",
    tags=["Media Ingestion Jobs"],
    dependencies=[Depends(check_rate_limit)],
)
async def get_media_ingest_job(
    job_id: int,
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jm: JobManager = Depends(get_scoped_job_manager),
) -> MediaIngestJobStatus:
    job = jm.get_job(int(job_id))
    if not job or str(job.get("domain") or "") != "media_ingest":
        raise HTTPException(status_code=404, detail="Job not found")

    owner = str(job.get("owner_user_id") or "")
    if not (_principal_has_admin_claims(principal) or owner == str(current_user.id)):
        raise HTTPException(status_code=403, detail="Not authorized for this job")

    return _job_to_status(job)


@router.get(
    "/ingest/jobs",
    response_model=MediaIngestJobListResponse,
    summary="List media ingest jobs for a batch",
    tags=["Media Ingestion Jobs"],
)
async def list_media_ingest_jobs(
    batch_id: str = Query(..., min_length=1, description="Batch identifier from submit response"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0, le=MAX_MEDIA_INGEST_JOBS_OFFSET),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    _: None = Depends(check_rate_limit),
    jm: JobManager = Depends(get_scoped_job_manager),
) -> MediaIngestJobListResponse:
    owner_filter = None if _principal_has_admin_claims(principal) else str(current_user.id)
    # Backward compatibility: legacy rows may only have payload.batch_id, so the
    # shared batch collector remains the source of truth for both storage forms.
    window_end = offset + limit
    collected_jobs = _collect_jobs_for_batch(
        jm=jm,
        batch_id=batch_id,
        owner_filter=owner_filter,
        limit=window_end + 1,
    )
    page_jobs = collected_jobs[offset:window_end]
    statuses = [_job_to_status(job) for job in page_jobs]
    has_more = len(collected_jobs) > window_end
    pagination = build_offset_pagination_meta(
        limit=limit,
        offset=offset,
        count=len(statuses),
        has_more=has_more,
    )

    return MediaIngestJobListResponse(
        batch_id=batch_id,
        jobs=statuses,
        limit=limit,
        offset=offset,
        has_more=pagination.has_more,
        next_offset=pagination.next_offset,
        pagination=pagination,
    )


async def _send_ingest_events(
    stream: SSEStream,
    jm: JobManager,
    tracked_jobs: list[dict[str, Any]],
    *,
    batch_id: str | None,
    owner_filter: str | None,
    after_id: int,
    poll_interval: float,
) -> None:
    """Send the snapshot followed by cursor-ordered events until terminal jobs drain."""
    snapshot = [_job_to_status(job).model_dump(mode="json") for job in tracked_jobs]
    tracked_job_ids = {job["id"] for job in snapshot}
    await stream.send_event("snapshot", {"domain": "media_ingest", "batch_id": batch_id, "jobs": snapshot})
    if batch_id is not None and not tracked_job_ids:
        return

    page_size = 500
    while True:
        # Check status first. A job finishing between reads cannot make an earlier
        # empty outbox page appear to include its final committed event.
        terminal = bool(tracked_job_ids) and await asyncio.to_thread(
            queue_stats.all_jobs_in_statuses,
            jm,
            job_ids=tracked_job_ids,
            statuses=_TERMINAL_MEDIA_INGEST_JOB_STATUSES,
            domain="media_ingest",
            owner_user_id=owner_filter,
        )
        rows = await asyncio.to_thread(
            jm.list_job_events_after,
            after_id=after_id,
            limit=page_size,
            domain="media_ingest",
            owner_user_id=owner_filter,
        )
        for row in rows:
            after_id = int(row["id"])
            job_id = int(row["job_id"])
            if tracked_job_ids and job_id not in tracked_job_ids:
                continue
            attrs_raw = row.get("attrs_json")
            try:
                attrs = json.loads(attrs_raw) if isinstance(attrs_raw, str) else (attrs_raw or {})
            except (TypeError, ValueError):
                attrs = {}
            await stream.send_event(
                "job",
                {"event_id": after_id, "job_id": job_id, "event_type": str(row["event_type"]), "attrs": attrs},
                event_id=str(after_id),
            )
        if len(rows) < page_size:
            if terminal:
                return
            await asyncio.sleep(poll_interval)


@router.get(
    "/ingest/jobs/events/stream",
    summary="Stream media ingest job events (SSE)",
    tags=["Media Ingestion Jobs"],
    dependencies=[Depends(check_rate_limit)],
    response_class=StreamingResponse,
    responses={
        status.HTTP_200_OK: {
            "description": "Server-sent events stream of media ingest job updates",
            "content": {"text/event-stream": {}},
        },
    },
)
async def stream_media_ingest_job_events(
    request: Request,
    batch_id: str | None = Query(
        None,
        min_length=1,
        description="Optional batch identifier to scope events to a single submit response",
    ),
    after_id: int = Query(0, ge=0),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jm: JobManager = Depends(get_scoped_job_manager),
) -> StreamingResponse:
    assert_may_start_work(request.app, "media.ingest.jobs.events.stream")
    is_admin = _principal_has_admin_claims(principal)
    owner_filter = None if is_admin else str(current_user.id)

    if batch_id is not None:
        tracked_jobs = await asyncio.to_thread(
            _collect_jobs_for_batch, jm=jm, batch_id=batch_id, owner_filter=owner_filter,
        )
        if not tracked_jobs and not is_admin and await asyncio.to_thread(
            _batch_exists_for_any_owner, jm=jm, batch_id=batch_id,
        ):
            raise HTTPException(status_code=403, detail="Not authorized for this batch")
    else:
        tracked_jobs = await asyncio.to_thread(
            jm.list_jobs,
            domain="media_ingest",
            owner_user_id=owner_filter,
            limit=200,
            sort_by="created_at",
            sort_order="desc",
        )

    poll_interval = float(os.getenv("JOBS_EVENTS_POLL_INTERVAL", "1.0") or "1.0")
    max_duration_s: float | None = None
    try:
        if is_test_mode():
            max_duration_s = float(os.getenv("JOBS_SSE_TEST_MAX_SECONDS", "1.0") or "1.0")
    except (OSError, ValueError, TypeError):
        max_duration_s = 1.0

    stream = SSEStream(
        heartbeat_interval_s=poll_interval,
        heartbeat_mode="data",
        max_duration_s=max_duration_s,
        labels={"component": "jobs", "endpoint": "media_ingest_events_sse"},
    )

    async def _producer() -> None:
        """Pair successful delivery or a sanitized failure with exactly one end marker."""
        try:
            await _send_ingest_events(
                stream,
                jm,
                tracked_jobs,
                batch_id=batch_id,
                owner_filter=owner_filter,
                after_id=after_id,
                poll_interval=poll_interval,
            )
        except Exception as exc:
            logger.warning("Media ingestion stream failed (error_type={})", exception_type_for_log(exc))
            await stream.error("media_ingest_stream_failed", "Unable to stream ingestion events", close=True)
        else:
            await stream.done()

    async def _gen() -> AsyncIterator[str]:
        producer = asyncio.create_task(_producer())
        try:
            async with contextlib.aclosing(stream.iter_sse()) as lines:
                async for line in lines:
                    yield line
        finally:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _cancel_ingest_job(jm: JobManager, job: dict[str, Any], reason: str | None) -> bool:
    """Let the locked transition decide whether the API or a worker owns cleanup."""
    payload = _normalize_payload(job.get("payload"))
    options = _normalize_payload(payload.get("options"))
    media_type = str(options.get("media_type") or payload.get("media_type") or "").lower()
    return jm.cancel_job(
        int(job["id"]), reason=reason, expected_uuid=job.get("uuid"),
        expected_domain="media_ingest", expected_job_type=job.get("job_type"),
        on_queued_cancel=partial(cleanup_cancelled_upload, job, payload),
        cancel_before_progress=PDF_SAVE_PROGRESS_PERCENT if media_type == "pdf" else None,
    )


def _retry_unclaimed_upload_cleanup(job: dict[str, Any]) -> None:
    """Retry an interrupted unlink after a queued cancellation or a recovered lease."""
    unclaimed = job.get("acquired_at", True) is None and job.get("started_at", True) is None
    if job.get("status") == "cancelled" and (unclaimed or (job.get("retry_count") or 0) > 0):
        cleanup_cancelled_upload(job, _normalize_payload(job.get("payload")))


@router.delete(
    "/ingest/jobs/{job_id}",
    response_model=CancelMediaIngestJobResponse,
    summary="Cancel a media ingest job",
    tags=["Media Ingestion Jobs"],
    dependencies=[Depends(check_rate_limit)],
)
async def cancel_media_ingest_job(
    job_id: int,
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jm: JobManager = Depends(get_scoped_job_manager),
    reason: str | None = Query(None, description="Reason for cancellation"),
) -> CancelMediaIngestJobResponse:
    job = jm.get_job(int(job_id))
    if not job or str(job.get("domain") or "") != "media_ingest":
        raise HTTPException(status_code=404, detail="Job not found")

    owner = str(job.get("owner_user_id") or "")
    if not (_principal_has_admin_claims(principal) or owner == str(current_user.id)):
        raise HTTPException(status_code=403, detail="Not authorized for this job")

    status_val = str(job.get("status") or "").lower()
    if status_val in {"completed", "failed", "cancelled", "quarantined"}:
        _retry_unclaimed_upload_cleanup(job)
        raise HTTPException(status_code=400, detail="Cannot cancel terminal job")

    try:
        ok = _cancel_ingest_job(jm, job, reason)
    except JobCancellationTooLate as exc:
        raise HTTPException(status_code=409, detail="This upload is already saving.") from exc
    if not ok:
        refreshed = jm.get_job(int(job_id)) or {}
        if refreshed.get("uuid") == job.get("uuid"):
            _retry_unclaimed_upload_cleanup(refreshed)
        raise HTTPException(status_code=400, detail="Cancellation failed")

    return CancelMediaIngestJobResponse(
        success=True,
        job_id=int(job_id),
        status="cancelled",
        message="Job cancellation requested",
    )


@router.post(
    "/ingest/jobs/cancel",
    response_model=CancelMediaIngestBatchResponse,
    summary="Cancel media ingest jobs by batch/session id",
    tags=["Media Ingestion Jobs"],
    dependencies=[Depends(check_rate_limit)],
)
async def cancel_media_ingest_jobs_batch(
    batch_id: str | None = Query(None, min_length=1, description="Batch identifier to cancel"),
    session_id: str | None = Query(
        None,
        min_length=1,
        description="Session identifier alias for batch-level cancellation",
    ),
    upload_batch_id: UUID4 | None = Query(None, description="Cancellation identity for a single-file upload"),
    reason: str | None = Query(None, description="Reason for cancellation"),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jm: JobManager = Depends(get_scoped_job_manager),
) -> CancelMediaIngestBatchResponse:
    if upload_batch_id is None:
        resolved_batch_id = _resolve_batch_or_session_id(batch_id=batch_id, session_id=session_id)
        is_admin = _principal_has_admin_claims(principal)
        owner_filter = None if is_admin else str(current_user.id)
        matched_jobs = _collect_jobs_for_batch(
            jm=jm,
            batch_id=resolved_batch_id,
            owner_filter=owner_filter,
            limit=5000,
        )
        if not matched_jobs:
            if not is_admin and _batch_exists_for_any_owner(jm=jm, batch_id=resolved_batch_id):
                raise HTTPException(status_code=403, detail="Not authorized for this batch")
            raise HTTPException(status_code=404, detail="Batch not found")
    else:
        if batch_id is not None or session_id is not None:
            raise HTTPException(status_code=400, detail="Choose one cancellation identity")
        owner = str(current_user.id)
        resolved_batch_id = _owned_upload_batch_id(current_user, upload_batch_id)
        candidates = jm.record_media_upload_cancellation(owner_user_id=owner, batch_group=resolved_batch_id)
        if not candidates:
            return CancelMediaIngestBatchResponse(
                success=True, batch_id=resolved_batch_id, requested=0, cancelled=0,
                already_terminal=0, message="Pending upload cancelled",
            )

        matched_jobs = []
        for candidate in candidates:
            job = jm.get_job_or_archived_by_uuid(candidate, domain="media_ingest", owner_user_id=owner)
            if job is None:
                continue
            payload = _normalize_payload(job.get("payload"))
            if payload.get("upload_batch_id") == str(upload_batch_id) and bound_upload_source(job, payload):
                matched_jobs.append(job)
        if len(matched_jobs) != 1:
            raise HTTPException(status_code=409, detail="Could not identify the staged upload")

    requested = len(matched_jobs)
    cancelled = 0
    already_terminal = 0
    failed = 0
    finishing = 0

    for job in matched_jobs:
        raw_job_id = job.get("id")
        if raw_job_id is None:
            failed += 1
            continue
        job_id = int(raw_job_id)
        status_value = str(job.get("status") or "").lower()
        if status_value in _TERMINAL_MEDIA_INGEST_JOB_STATUSES:
            _retry_unclaimed_upload_cleanup(job)
            already_terminal += 1
            if upload_batch_id is not None and status_value != "cancelled":
                failed += 1
            continue
        try:
            if _cancel_ingest_job(jm, job, reason):
                cancelled += 1
                continue
        except JobCancellationTooLate:
            finishing += 1
            failed += 1
            continue

        refreshed = jm.get_job(job_id) or {}
        refreshed_status = str(refreshed.get("status") or "").lower()
        if refreshed.get("uuid") == job.get("uuid") and refreshed_status in _TERMINAL_MEDIA_INGEST_JOB_STATUSES:
            _retry_unclaimed_upload_cleanup(refreshed)
            already_terminal += 1
            if upload_batch_id is not None and refreshed_status != "cancelled":
                failed += 1
        else:
            failed += 1

    if cancelled > 0:
        message = f"Cancellation requested for {cancelled} job(s)"
    elif already_terminal == requested:
        message = "All jobs already terminal"
    else:
        message = "No jobs were cancelled"
    if finishing:
        message = f"{message}. {finishing} job(s) were already saving."

    return CancelMediaIngestBatchResponse(
        success=failed == 0,
        batch_id=resolved_batch_id,
        requested=requested,
        cancelled=cancelled,
        already_terminal=already_terminal,
        failed=failed,
        message=message,
    )


__all__ = ["router"]
