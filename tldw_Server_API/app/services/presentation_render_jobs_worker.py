"""Jobs worker for Presentation Studio video render requests."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock, LockAcquisitionError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.app.core.Slides.presentation_rendering import (
    PresentationRenderError,
    finish_render_registration,
    load_presentation_render_snapshot,
    render_presentation_video,
)
from tldw_Server_API.app.core.Slides.presentation_service import STRUCTURED_SLIDES
from tldw_Server_API.app.core.Slides.slides_db import SlidesDatabase

_DOMAIN = "presentation_render"
_JOB_TYPE = "presentation_render"


@dataclass
class _ProgressState:
    """Mutable progress snapshot reported back to the Jobs worker SDK."""

    percent: float | None = None
    message: str | None = None


class PresentationRenderJobError(RuntimeError):
    """Normalized worker error with retry metadata for presentation renders."""

    def __init__(self, message: str, *, retryable: bool = False, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


def _jobs_manager() -> JobManager:
    """Create a Jobs manager using the configured backend for render jobs."""

    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    if not db_url:
        return JobManager()
    backend = "postgres" if db_url.startswith("postgres") else None
    return JobManager(backend=backend, db_url=db_url)


def _coerce_int(value: Any, default: int) -> int:
    """Best-effort integer coercion for worker configuration environment values."""

    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _build_worker_config(*, worker_id: str, queue: str) -> WorkerConfig:
    """Build the worker SDK configuration for presentation render jobs."""

    return WorkerConfig(
        domain=_DOMAIN,
        queue=queue,
        worker_id=worker_id,
        lease_seconds=_coerce_int(os.getenv("PRESENTATION_RENDER_JOBS_LEASE_SECONDS"), 180),
        renew_jitter_seconds=_coerce_int(os.getenv("PRESENTATION_RENDER_JOBS_RENEW_JITTER_SECONDS"), 5),
        renew_threshold_seconds=_coerce_int(os.getenv("PRESENTATION_RENDER_JOBS_RENEW_THRESHOLD_SECONDS"), 20),
        backoff_base_seconds=_coerce_int(os.getenv("PRESENTATION_RENDER_JOBS_BACKOFF_BASE_SECONDS"), 2),
        backoff_max_seconds=_coerce_int(os.getenv("PRESENTATION_RENDER_JOBS_BACKOFF_MAX_SECONDS"), 30),
        retry_on_exception=True,
        retry_backoff_seconds=_coerce_int(os.getenv("PRESENTATION_RENDER_JOBS_RETRY_BACKOFF_SECONDS"), 10),
    )


def _resolve_queue_name() -> str:
    """Normalize the configured render queue name to a supported Jobs queue."""

    configured_queue = (os.getenv("PRESENTATION_RENDER_JOBS_QUEUE") or "").strip().lower()
    if configured_queue in {"default", "high", "low"}:
        return configured_queue
    if configured_queue.endswith("-high"):
        return "high"
    if configured_queue.endswith("-low"):
        return "low"
    if configured_queue.endswith("-default"):
        return "default"
    return "default"


def _normalize_payload(value: Any) -> dict[str, Any]:
    """Normalize stored job payloads into a dictionary for worker processing."""

    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _resolve_user_id(job: dict[str, Any], payload: dict[str, Any]) -> int:
    """Use only the persisted Jobs owner to authorize the render and its receipts."""
    try:
        owner = int(str(job.get("owner_user_id") or "").strip())
    except ValueError as exc:
        raise PresentationRenderJobError("missing owner_user_id", retryable=False) from exc
    if owner <= 0:
        raise PresentationRenderJobError("missing owner_user_id", retryable=False)
    if "user_id" in payload and str(payload["user_id"]) != str(owner):
        raise PresentationRenderJobError("presentation_render_owner_mismatch", retryable=False)
    return owner


def _create_slides_db(user_id: int) -> SlidesDatabase:
    """Open the Slides database for the job owner."""

    return SlidesDatabase(
        db_path=str(DatabasePaths.get_slides_db_path(user_id)),
        client_id=str(user_id),
    )


def _find_render(
    db: CollectionsDatabase,
    job_id: int,
    key: str,
    presentation_id: str,
    version: int,
    output_format: str,
    *,
    check_legacy: bool,
) -> CollectionsDatabase.OutputArtifactRow | None:
    """Find the retained receipt even if the owner has since removed the output."""
    try:
        return db.get_output_artifact_by_idempotency_key(key, include_deleted=True)
    except KeyError:
        if not check_legacy:
            return None
    rows, _ = db.list_output_artifacts(job_id=job_id, type_="presentation_render", limit=1, include_deleted=True)
    if not rows or rows[0].idempotency_key is not None:
        return None
    artifact = rows[0]
    try:
        metadata = json.loads(artifact.metadata_json or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(metadata, dict) or (
        artifact.format != output_format
        or metadata.get("presentation_id") != presentation_id
        or metadata.get("presentation_version") != version
    ):
        return None
    return artifact


def _resolve_render_output(
    user_id: int,
    job_id: int,
    identity: str,
    key: str,
    presentation_id: str,
    version: int,
    output_format: str,
    *,
    check_legacy: bool,
    register: Callable[[CollectionsDatabase], CollectionsDatabase.OutputArtifactRow] | None = None,
) -> int | None:
    """Recover a render or register it once, respecting concurrent workers and owner deletes."""
    output_dir = DatabasePaths.get_user_outputs_dir(user_id)
    # Only competing registrations need serialization. A worker can have begun
    # encoding before another worker committed and the owner deleted that row.
    guard = FileLock(output_dir / ".presentation-render" / "registration.lock") if register else nullcontext()
    try:
        with scoped_context(user_id=user_id), CollectionsDatabase.for_user(str(user_id)) as db, guard:
            artifact = _find_render(db, job_id, key, presentation_id, version, output_format, check_legacy=check_legacy)
            if artifact is None:
                legacy_key = f"legacy-presentation-render:{job_id}:{presentation_id}:{version}:{output_format}"
                removed_token = db.get_removed_presentation_render_token(key, legacy_key if check_legacy else None)
                if removed_token is not None:
                    finish_render_registration(
                        output_dir, presentation_id, version, output_format, identity, None, removed_file_token=removed_token,
                    )
                    raise PresentationRenderJobError("presentation_render_output_removed")
                if register is None:
                    return None
                artifact = register(db)
            filename = db.resolve_output_storage_path(artifact.storage_path)
            finish_render_registration(output_dir, presentation_id, version, output_format, identity, filename)
            try:
                current = db.get_output_artifact(artifact.id)
            except KeyError as exc:
                raise PresentationRenderJobError("presentation_render_output_removed") from exc
            # SQLite can immediately reuse an ID after a physical DELETE.
            if (current.job_id, current.idempotency_key) != (artifact.job_id, artifact.idempotency_key) or (
                db.resolve_output_storage_path(current.storage_path) != filename
            ):
                raise PresentationRenderJobError("presentation_render_output_removed")
            if not (output_dir / filename).is_file():
                raise PresentationRenderJobError("presentation_render_output_missing")
            return artifact.id
    except LockAcquisitionError as exc:
        raise PresentationRenderJobError("presentation_render_publish_busy", retryable=True) from exc


def _render_receipt(presentation_id: str, version: int, output_format: str, output_id: int) -> dict[str, Any]:
    """Return the same downloadable output receipt on publication and redelivery."""
    return {
        "presentation_id": presentation_id,
        "presentation_version": version,
        "format": output_format,
        "output_id": output_id,
        "download_url": f"/api/v1/outputs/{output_id}/download",
    }


async def process_presentation_render_job(
    job: dict[str, Any],
    *,
    job_manager: JobManager,
    worker_id: str = "presentation-render-worker",
    progress: _ProgressState | None = None,
) -> dict[str, Any]:
    """Render and persist one presentation render job."""

    payload = _normalize_payload(job.get("payload"))
    if str(job.get("job_type") or "").lower() != _JOB_TYPE:
        raise PresentationRenderJobError("unsupported job_type", retryable=False)

    user_id = _resolve_user_id(job, payload)
    presentation_id = str(payload.get("presentation_id") or "").strip()
    if not presentation_id:
        raise PresentationRenderJobError("presentation_id_required", retryable=False)
    try:
        presentation_version = int(payload.get("presentation_version"))
    except (TypeError, ValueError) as exc:
        raise PresentationRenderJobError("presentation_version_required", retryable=False) from exc
    output_format = str(payload.get("format") or "").strip().lower()
    if not output_format:
        raise PresentationRenderJobError("presentation_render_format_invalid", retryable=False)

    job_id = int(job["id"])
    render_identity = str(job.get("uuid") or job_id)
    key = f"presentation-render:{render_identity}:{presentation_id}:{presentation_version}:{output_format}"
    resolve_output = partial(
        _resolve_render_output, user_id, job_id, render_identity, key, presentation_id, presentation_version, output_format,
        check_legacy=payload.get("render_artifact_version") != 1,
    )
    previous = await asyncio.to_thread(resolve_output)
    outputs_dir = DatabasePaths.get_user_outputs_dir(user_id)
    if previous is not None:
        return _render_receipt(presentation_id, presentation_version, output_format, previous)

    if progress is not None:
        progress.percent = 10.0
        progress.message = "load_snapshot"
    job_manager.update_job_progress(int(job["id"]), progress_percent=10.0, progress_message="load_snapshot")

    slides_db = _create_slides_db(user_id)
    try:
        try:
            kind = slides_db.get_presentation_kind(presentation_id)
        except KeyError as exc:
            raise PresentationRenderJobError(
                "presentation_render_version_not_found",
                retryable=False,
            ) from exc
        if kind.content_kind != STRUCTURED_SLIDES:
            raise PresentationRenderJobError(
                "operation_not_supported_for_content_kind",
                retryable=False,
            )
        snapshot = load_presentation_render_snapshot(
            slides_db,
            presentation_id=presentation_id,
            presentation_version=presentation_version,
        )
    except PresentationRenderError as exc:
        raise PresentationRenderJobError(exc.code, retryable=getattr(exc, "retryable", False)) from exc
    finally:
        slides_db.close_connection()

    if progress is not None:
        progress.percent = 60.0
        progress.message = "render_video"
    job_manager.update_job_progress(int(job["id"]), progress_percent=60.0, progress_message="render_video")

    try:
        render_result = await asyncio.to_thread(
            render_presentation_video,
            presentation_id=snapshot.presentation_id,
            presentation_version=snapshot.presentation_version,
            title=snapshot.title,
            slides=snapshot.slides,
            output_format=output_format,
            output_dir=outputs_dir,
            job_id=render_identity,
            user_id=user_id,
        )
    except PresentationRenderError as exc:
        raise PresentationRenderJobError(exc.code, retryable=getattr(exc, "retryable", False)) from exc

    if progress is not None:
        progress.percent = 90.0
        progress.message = "persist_artifact"
    job_manager.update_job_progress(int(job["id"]), progress_percent=90.0, progress_message="persist_artifact")

    metadata_json = json.dumps(
        {
            "origin": "presentation_studio",
            "presentation_id": snapshot.presentation_id,
            "presentation_version": snapshot.presentation_version,
            "output_format": render_result.output_format,
            "slide_count": len(snapshot.slides),
            "theme": snapshot.theme,
            "byte_size": render_result.byte_size,
        },
        ensure_ascii=False,
    )
    def register(collections_db: CollectionsDatabase) -> CollectionsDatabase.OutputArtifactRow:
        return collections_db.create_output_artifact(
            job_id=job_id,
            idempotency_key=key,
            disambiguate_title=True,
            type_="presentation_render",
            title=f"{snapshot.title} ({render_result.output_format})",
            format_=render_result.output_format,
            storage_path=render_result.storage_path,
            metadata_json=metadata_json,
        )

    output_id = await asyncio.to_thread(resolve_output, register=register)
    if output_id is None:
        raise PresentationRenderJobError("presentation_render_registration_failed", retryable=True)
    return _render_receipt(snapshot.presentation_id, snapshot.presentation_version, render_result.output_format, output_id)


async def run_presentation_render_jobs_worker(stop_event: asyncio.Event | None = None) -> None:
    """Run the long-lived Presentation Studio render worker until stopped."""

    queue_name = _resolve_queue_name()
    worker_id = (os.getenv("PRESENTATION_RENDER_JOBS_WORKER_ID") or "presentation-render-worker").strip()
    cfg = _build_worker_config(worker_id=worker_id, queue=queue_name)
    jm = _jobs_manager()
    sdk = WorkerSDK(jm, cfg)
    progress = _ProgressState()

    async def _handle_job(job: dict[str, Any]) -> dict[str, Any]:
        return await process_presentation_render_job(
            job,
            job_manager=jm,
            worker_id=worker_id,
            progress=progress,
        )

    def _progress_cb() -> dict[str, Any]:
        update: dict[str, Any] = {}
        if progress.percent is not None:
            update["progress_percent"] = progress.percent
        if progress.message:
            update["progress_message"] = progress.message
        return update

    async def _watch_stop() -> None:
        if stop_event is None:
            return
        await stop_event.wait()
        sdk.stop()

    logger.info("Starting Presentation Render Jobs worker")
    stop_task = asyncio.create_task(_watch_stop())
    try:
        await sdk.run(handler=_handle_job, progress_cb=_progress_cb)
    finally:
        stop_task.cancel()
