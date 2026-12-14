from __future__ import annotations

import asyncio
import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path as PathlibPath
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response
from loguru import logger
from starlette.background import BackgroundTask
from starlette.responses import FileResponse

import tldw_Server_API.app.core.Image_Generation.reference_images as _reference_images
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.schemas.file_artifacts_schemas import (
    FileArtifactResponse,
    FileArtifactsPurgeRequest,
    FileArtifactsPurgeResponse,
    FileCreateRequest,
    FileCreateResponse,
    FileDeleteResponse,
    ReferenceImageListItem,
    ReferenceImageListResponse,
)
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, FileExportRef
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import FileArtifactsError, file_artifacts_http_status
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import (
    DEFAULT_EXPORT_TTL_SECONDS,
    FileArtifactsService,
)
from tldw_Server_API.app.core.Image_Generation.reference_images import (
    ReferenceImageOperationalError,
)

router = APIRouter(prefix="/files", tags=["files"])

_EXPORT_MIME_TYPES = {
    "ics": "text/calendar",
    "md": "text/markdown",
    "html": "text/html",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "csv": "text/csv",
    "json": "application/json",
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}
_EXPORT_RESPONSE_CONTENT = {content_type: {} for content_type in sorted(set(_EXPORT_MIME_TYPES.values()))}

def _file_artifacts_http_exception(exc: FileArtifactsError) -> HTTPException:
    detail = exc.detail if exc.detail is not None else exc.code
    status_code = file_artifacts_http_status(exc)
    return HTTPException(status_code=status_code, detail=detail)


def _resolve_export_path_for_user(user_id: int, path_value: str) -> PathlibPath:
    base_dir = DatabasePaths.get_user_temp_outputs_dir(user_id)
    try:
        base_resolved = base_dir.resolve(strict=False)
    except Exception as exc:
        logger.error("files: failed to resolve temp outputs base dir")
        raise HTTPException(status_code=500, detail="storage_unavailable") from exc

    candidate = PathlibPath(path_value)
    if candidate.is_absolute():
        raise HTTPException(status_code=400, detail="invalid_path")
    if len(candidate.parts) != 1:
        raise HTTPException(status_code=400, detail="invalid_path")
    candidate_name = candidate.name
    if not candidate_name or candidate_name in (".", ".."):
        raise HTTPException(status_code=400, detail="invalid_path")
    if os.sep in candidate_name or (os.altsep and os.altsep in candidate_name):
        raise HTTPException(status_code=400, detail="invalid_path")
    if not re.match(r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$", candidate_name):
        raise HTTPException(status_code=400, detail="invalid_path")

    resolved = (base_resolved / candidate_name).resolve(strict=False)
    if not resolved.is_relative_to(base_resolved):
        raise HTTPException(status_code=400, detail="invalid_path")
    return resolved


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _clean_export(
    cdb: CollectionsDatabase,
    ref: FileExportRef,
    user_id: int,
    *,
    action: str,
    request_cleanup: bool = True,
) -> bool:
    """Attempt one durable cleanup without exposing local paths in errors."""
    try:
        if request_cleanup:
            cdb.request_export_cleanup(ref)

        def unlink(name: str) -> None:
            _resolve_export_path_for_user(user_id, name)
            # Remove the owner's named directory entry, even when it is a link to another export.
            (DatabasePaths.get_user_temp_outputs_dir(user_id) / name).unlink()

        _, deleted = cdb.clean_export_file(ref, unlink)
        return bool(deleted)
    except HTTPException:
        logger.warning(f"{action}: invalid export path")
    except Exception:
        logger.warning(f"{action}: failed to delete export file")
    return False


def _copy_historical_export(source: PathlibPath, target: PathlibPath) -> None:
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer)


def _finish_download(ref: FileExportRef, user_id: int, snapshot: FileExportRef | None = None) -> None:
    try:
        with CollectionsDatabase.for_user(user_id=user_id) as cdb:
            _clean_export(cdb, ref, user_id, action="files.export")
            if snapshot:
                cdb.clean_export_file(snapshot)
    except Exception:
        logger.warning("files.export: failed to clear export state")


@router.post(
    "/create",
    response_model=FileCreateResponse,
    summary="Create a structured file artifact",
)
async def create_file_artifact(
    request: FileCreateRequest,
    response: Response,
    http_request: Request,
    cdb: CollectionsDatabase = Depends(get_collections_db_for_user),
    current_user: User = Depends(get_request_user),
) -> FileCreateResponse:
    service = FileArtifactsService(cdb, user_id=current_user.id)
    request_id = getattr(getattr(http_request, "state", None), "request_id", None) or http_request.headers.get("X-Request-ID")
    try:
        artifact, status_code = await service.create_artifact(
            request, request_id=request_id, idempotency_key=http_request.headers.get("Idempotency-Key"),
        )
    except FileArtifactsError as exc:
        raise _file_artifacts_http_exception(exc) from exc
    response.status_code = status_code
    return FileCreateResponse(artifact=artifact)


@router.get(
    "/reference-images",
    response_model=ReferenceImageListResponse,
    summary="List picker-safe managed reference images",
)
async def get_reference_images(
    before_file_id: int | None = Query(default=None, gt=0, le=9223372036854775807),
    media_db = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
) -> ReferenceImageListResponse:
    try:
        items = await _reference_images.list_reference_image_candidates(
            media_db, user_id=current_user.id, before_file_id=before_file_id,
        )
    except ReferenceImageOperationalError as exc:
        raise HTTPException(status_code=503, detail="reference_image_storage_unavailable") from exc
    return ReferenceImageListResponse(
        next_before_file_id=items.next_before_file_id,
        items=[
            ReferenceImageListItem(
                file_id=item.file_id,
                title=item.title,
                mime_type=item.mime_type,
                width=item.width,
                height=item.height,
                created_at=item.created_at,
            )
            for item in items
        ]
    )


@router.get(
    "/{file_id}",
    response_model=FileArtifactResponse,
    summary="Get a structured file artifact",
)
async def get_file_artifact(
    file_id: int,
    cdb: CollectionsDatabase = Depends(get_collections_db_for_user),
    current_user: User = Depends(get_request_user),
) -> FileArtifactResponse:
    service = FileArtifactsService(cdb, user_id=current_user.id)
    try:
        artifact = service.get_artifact(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="file_artifact_not_found") from None
    return FileArtifactResponse(artifact=artifact)


@router.get(
    "/{file_id}/export",
    summary="Download a file artifact export",
    response_class=FileResponse,
    responses={
        200: {
            "description": "Raw file artifact export",
            "content": _EXPORT_RESPONSE_CONTENT,
        },
    },
)
async def export_file_artifact(
    file_id: int,
    format: str = Query(..., description="Export format (ics|md|html|xlsx|csv|json|png|jpg|webp)"),
    cdb: CollectionsDatabase = Depends(get_collections_db_for_user),
    current_user: User = Depends(get_request_user),
) -> FileResponse:
    if format not in _EXPORT_MIME_TYPES:
        raise HTTPException(status_code=422, detail="unsupported_export_format")
    try:
        row = cdb.get_file_artifact(file_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="file_artifact_not_found") from None

    consumed_at = _parse_iso_datetime(getattr(row, "export_consumed_at", None))
    if consumed_at is not None:
        raise HTTPException(status_code=409, detail="export_consumed")

    if row.export_status != "ready" or not row.export_storage_path:
        raise HTTPException(status_code=404, detail="export_not_ready")
    if row.export_format and row.export_format != format:
        raise HTTPException(status_code=404, detail="export_format_mismatch")

    user_id = int(current_user.id)
    expires_at = _parse_iso_datetime(getattr(row, "export_expires_at", None))
    now = datetime.now(timezone.utc)
    if expires_at is not None and expires_at <= now:
        _clean_export(cdb, row.export_ref, user_id, action="files.export")
        raise HTTPException(status_code=404, detail="export_expired")

    path = _resolve_export_path_for_user(user_id, row.export_storage_path)
    if not path.exists():
        _clean_export(cdb, row.export_ref, user_id, action="files.export")
        raise HTTPException(status_code=404, detail="export_missing")

    filename = path.name
    snapshot = None
    recover_at = max(now + timedelta(seconds=DEFAULT_EXPORT_TTL_SECONDS), expires_at or now).isoformat()
    if re.fullmatch(
        rf"file_(?:{file_id}_[0-9a-f]{{32}}|[0-9a-f]{{8}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{4}}-[0-9a-f]{{12}})\.{re.escape(format)}",
        filename,
    ):
        filename = f"file_{file_id}.{format}"
    else:
        # Historical producers reused the filename. Freeze those bytes before the conditional claim.
        snapshot_name = f"download_{uuid4().hex}.{format}"
        snapshot = cdb.track_detached_export(file_id, snapshot_name, due_at=recover_at)
    claimed = False
    try:
        if snapshot:
            target = DatabasePaths.get_user_temp_outputs_dir(user_id) / snapshot_name
            await asyncio.to_thread(_copy_historical_export, path, target)
            path = target
        consumed_at_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        claimed = cdb.consume_file_artifact_export(
            file_id,
            consumed_at=consumed_at_iso,
            expected=row.export_ref,
            cleanup_due_at=recover_at,
        )
        if not claimed:
            raise HTTPException(status_code=409, detail="export_consumed")
    except FileNotFoundError:
        _clean_export(cdb, row.export_ref, user_id, action="files.export")
        raise HTTPException(status_code=404, detail="export_missing") from None
    except OSError:
        logger.warning("files.export: failed to copy historical export")
        raise HTTPException(status_code=500, detail="storage_unavailable") from None
    finally:
        if snapshot and not claimed:
            _clean_export(cdb, snapshot, user_id, action="files.export", request_cleanup=False)

    media_type = row.export_content_type or _EXPORT_MIME_TYPES.get(format, "application/octet-stream")
    return FileResponse(
        path=path,
        media_type=media_type,
        filename=filename,
        background=BackgroundTask(_finish_download, row.export_ref, user_id, snapshot),
    )


@router.delete(
    "/{file_id}",
    response_model=FileDeleteResponse,
    summary="Delete a file artifact (soft delete by default)",
)
async def delete_file_artifact(
    file_id: int,
    hard: bool = False,
    delete_file: bool = False,
    cdb: CollectionsDatabase = Depends(get_collections_db_for_user),
    current_user: User = Depends(get_request_user),
) -> FileDeleteResponse:
    fs_deleted = False
    user_id = int(current_user.id)
    if hard and delete_file:
        try:
            row = cdb.get_file_artifact(file_id, include_deleted=True)
        except KeyError:
            raise HTTPException(status_code=404, detail="file_artifact_not_found") from None
        ok = cdb.retire_file_artifact(row.export_ref)
        if not ok:
            raise HTTPException(status_code=409, detail="file_artifact_changed")
        if row.export_storage_path:
            fs_deleted = _clean_export(cdb, row.export_ref, user_id, action="files.delete", request_cleanup=False)
    else:
        ok = cdb.delete_file_artifact(file_id, hard=hard)
    if not ok:
        raise HTTPException(status_code=404, detail="file_artifact_not_found")
    return FileDeleteResponse(success=True, file_deleted=fs_deleted)


@router.post(
    "/purge",
    response_model=FileArtifactsPurgeResponse,
    summary="Purge expired and aged soft-deleted file artifacts",
)
async def purge_file_artifacts(
    payload: FileArtifactsPurgeRequest = Body(default=FileArtifactsPurgeRequest()),
    cdb: CollectionsDatabase = Depends(get_collections_db_for_user),
    current_user: User = Depends(get_request_user),
) -> FileArtifactsPurgeResponse:
    user_id = int(current_user.id)
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    candidates = cdb.list_file_artifact_purge_refs(
        now_iso=now,
        soft_deleted_grace_days=payload.soft_deleted_grace_days,
        include_retention=payload.include_retention,
    )
    files_deleted = removed = 0
    if payload.delete_files:
        for ref in candidates:
            if cdb.retire_file_artifact(ref):
                removed += 1
                if ref.storage_path:
                    files_deleted += int(_clean_export(cdb, ref, user_id, action="files.purge", request_cleanup=False))
    else:
        removed = cdb.delete_file_artifacts_by_ids([ref.file_id for ref in candidates])
    return FileArtifactsPurgeResponse(removed=removed, files_deleted=files_deleted)
