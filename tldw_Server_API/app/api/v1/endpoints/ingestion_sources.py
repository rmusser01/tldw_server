"""API endpoints for user-managed ingestion sources and sync operations."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel

import tldw_Server_API.app.core.AuthNZ.database as _database
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Ingestion_Sources.git_repository as _git_repository
import tldw_Server_API.app.core.Ingestion_Sources.jobs as _jobs
import tldw_Server_API.app.core.Ingestion_Sources.service as _service
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, check_rate_limit, get_request_user
from tldw_Server_API.app.api.v1.schemas.ingestion_sources import (
    IngestionSourceCapabilitiesResponse,
    IngestionSourceCreateRequest,
    IngestionSourceDirectoryBrowseResponse,
    IngestionSourceDirectoryEntryResponse,
    IngestionSourceItemPage,
    IngestionSourceItemResponse,
    IngestionSourcePage,
    IngestionSourcePatchRequest,
    IngestionSourceResponse,
    IngestionSourceSyncTriggerResponse,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import IngestionSourceValidationError
from tldw_Server_API.app.core.Ingestion_Media_Processing.path_utils import resolve_safe_local_path
from tldw_Server_API.app.core.Ingestion_Sources.access_policy import (
    can_create_local_directory_ingestion_source,
)
from tldw_Server_API.app.core.Ingestion_Sources.archive_snapshot import (
    archive_artifact_path,
    inspect_archive_candidate_file,
    move_archive_file,
    record_archive_artifact,
    run_archive_file_io,
    validate_archive_upload_filename,
)
from tldw_Server_API.app.core.Ingestion_Sources.local_directory import validate_local_directory_source
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    create_source_snapshot,
    get_source_item_by_id,
    list_source_items,
    list_sources_by_user,
    update_source_item_state,
    validate_source_sink_pair,
)

from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesPublicationRoute

router = APIRouter(prefix="/ingestion-sources", tags=["ingestion-sources"], route_class=NotesPublicationRoute)
_ARCHIVE_UPLOAD_CHUNK_SIZE = 1024 * 1024
_DEFAULT_ARCHIVE_UPLOAD_MAX_BYTES = 250 * 1024 * 1024


def _archive_upload_max_bytes() -> int:
    """Return the configured maximum accepted archive upload size in bytes."""
    raw = os.getenv("INGESTION_SOURCES_ARCHIVE_UPLOAD_MAX_BYTES")
    if raw is None or str(raw).strip() == "":
        return _DEFAULT_ARCHIVE_UPLOAD_MAX_BYTES
    try:
        return max(1, int(str(raw).strip()))
    except (TypeError, ValueError):
        return _DEFAULT_ARCHIVE_UPLOAD_MAX_BYTES


async def _stream_archive_upload_to_temp_file(
    archive: UploadFile,
    *,
    filename: str,
    directory: Path | None = None,
) -> dict[str, Any]:
    """Stream and hash bounded chunks in the artifact filesystem."""
    max_bytes = _archive_upload_max_bytes()
    suffix = "".join(Path(filename).suffixes) or ".archive"
    hasher = hashlib.sha256()
    byte_size = 0
    async with contextlib.AsyncExitStack() as cleanup:

        def open_stage():
            open_kwargs: dict[str, Any] = {"delete": False, "suffix": suffix}
            if directory is not None:
                open_kwargs["dir"] = directory
            handle = tempfile.NamedTemporaryFile(**open_kwargs)
            cleanup.push_async_callback(run_archive_file_io, Path(handle.name).unlink, missing_ok=True)
            cleanup.push_async_callback(run_archive_file_io, handle.close)
            return handle

        try:
            handle = await run_archive_file_io(open_stage)
            while chunk := await archive.read(_ARCHIVE_UPLOAD_CHUNK_SIZE):
                byte_size += len(chunk)
                if byte_size > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Archive upload exceeds the configured maximum size of {max_bytes} bytes",
                    )
                hasher.update(chunk)
                await run_archive_file_io(handle.write, chunk)
            if not byte_size:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Archive upload is empty")
            await run_archive_file_io(handle.close)
        finally:
            with contextlib.suppress(Exception):
                await archive.close()
        cleanup.pop_all()
        return {"temp_path": Path(handle.name), "byte_size": byte_size, "checksum": hasher.hexdigest()}


def _prepare_create_payload(payload: IngestionSourceCreateRequest) -> dict[str, Any]:
    """Normalize create payloads and validate local directory sources eagerly."""
    result = payload.model_dump()
    validate_source_sink_pair(
        source_type=str(payload.source_type),
        sink_type=str(payload.sink_type),
    )
    config = dict(result.get("config") or {})
    try:
        config = _prepare_source_config(payload.source_type, config)
    except ValueError as exc:
        raise IngestionSourceValidationError(str(exc)) from exc
    result["config"] = config
    return result


def _prepare_source_config(source_type: str, config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize source-type-specific configuration payloads."""
    if source_type == "local_directory":
        normalized = dict(config)
        normalized["path"] = str(validate_local_directory_source(normalized))
        return normalized
    if source_type == "git_repository":
        return _git_repository.validate_git_repository_source(config)
    return dict(config)


def _prepare_patch_payload(
    *,
    existing: dict[str, Any],
    payload: IngestionSourcePatchRequest,
) -> dict[str, Any]:
    """Normalize a patch payload against the existing source row."""
    patch = payload.model_dump(exclude_unset=True)
    effective_source_type = str(
        patch.get("source_type")
        if patch.get("source_type") is not None
        else existing.get("source_type") or ""
    ).strip()
    effective_sink_type = str(
        patch.get("sink_type")
        if patch.get("sink_type") is not None
        else existing.get("sink_type") or ""
    ).strip()
    if effective_source_type and effective_sink_type:
        validate_source_sink_pair(
            source_type=effective_source_type,
            sink_type=effective_sink_type,
        )
    if patch.get("source_type") is None:
        patch.pop("source_type", None)
    if any(key in patch for key in ("source_type", "config")):
        effective_config = (
            dict(patch.get("config") or {})
            if patch.get("config") is not None
            else dict(existing.get("config") or {})
        )
        try:
            patch["config"] = _prepare_source_config(effective_source_type, effective_config)
        except ValueError as exc:
            raise IngestionSourceValidationError(str(exc)) from exc
    return patch


def _requires_local_directory_entitlement(
    *,
    source_type: str | None,
    config_changed: bool = True,
) -> bool:
    """Return whether a source mutation needs local-directory entitlement."""
    return config_changed and str(source_type or "").strip().lower() == "local_directory"


def _can_create_local_directory_ingestion_source_for_request(
    *,
    current_user: User,
    request: Request,
) -> bool:
    """Evaluate local-directory source entitlement with request-scoped org context."""
    state = getattr(request, "state", None)
    return can_create_local_directory_ingestion_source(
        current_user,
        active_org_id=getattr(state, "active_org_id", None),
        org_ids=getattr(state, "org_ids", None),
    )


def _directory_display_name(path: Path) -> str:
    """Return a human-readable name for a browsable directory path."""
    return path.name or str(path)


def _directory_entry(
    path: Path,
    *,
    is_root: bool = False,
) -> IngestionSourceDirectoryEntryResponse:
    """Build a directory-browser response entry for a server path."""
    return IngestionSourceDirectoryEntryResponse(
        name=_directory_display_name(path),
        path=str(path),
        is_root=is_root,
    )


def _browseable_allowed_roots() -> list[Path]:
    """Return unique, existing allowed roots that may be exposed to the picker."""
    roots: list[Path] = []
    seen: set[str] = set()
    for root in _config.get_ingestion_source_allowed_roots():
        resolved = Path(root).expanduser().resolve(strict=False)
        marker = str(resolved)
        if marker in seen:
            continue
        seen.add(marker)
        if resolved.exists() and resolved.is_dir():
            roots.append(resolved)
    return roots


def _resolve_browse_directory(raw_path: str, roots: list[Path]) -> tuple[Path | None, Path | None]:
    """Resolve a requested browse path to an allowed root-bounded directory."""
    candidate = Path(str(raw_path or "").strip()).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    for root in roots:
        safe_path = resolve_safe_local_path(candidate, root)
        if safe_path is not None:
            return safe_path, root
    return None, None


def _parent_path_within_root(path: Path, root: Path) -> str | None:
    """Return the parent path when it remains inside the matched allowed root."""
    if path == root:
        return None
    parent = resolve_safe_local_path(path.parent, root)
    if parent is None or parent == path:
        return None
    return str(parent)


def _list_browse_directory_entries(
    directory: Path,
) -> tuple[list[IngestionSourceDirectoryEntryResponse], str | None]:
    """List immediate non-symlink child directories for the server path picker."""
    try:
        children = list(directory.iterdir())
    except OSError:
        return [], "Unable to read directory"

    entries: list[IngestionSourceDirectoryEntryResponse] = []
    for child in sorted(children, key=lambda value: value.name.casefold()):
        try:
            if child.is_symlink() or not child.is_dir():
                continue
        except OSError:
            continue
        entries.append(_directory_entry(child))
    return entries, None


def _browse_directory_payload(path: str | None) -> IngestionSourceDirectoryBrowseResponse:
    """Build the directory-browser payload from blocking filesystem operations."""
    roots = _browseable_allowed_roots()
    root_entries = [_directory_entry(root, is_root=True) for root in roots]
    if not path or not str(path).strip():
        return IngestionSourceDirectoryBrowseResponse(
            roots=root_entries,
            entries=root_entries,
        )

    current_path, matched_root = _resolve_browse_directory(path, roots)
    if current_path is None or matched_root is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Directory path is outside configured ingestion source roots",
        )
    if not current_path.exists() or not current_path.is_dir():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Directory path is not a readable directory",
        )

    entries, browse_error = _list_browse_directory_entries(current_path)
    return IngestionSourceDirectoryBrowseResponse(
        roots=root_entries,
        current_path=str(current_path),
        parent_path=_parent_path_within_root(current_path, matched_root),
        entries=entries,
        error=browse_error,
    )


def _local_directory_identity_changed(
    *,
    existing: dict[str, Any],
    patch: dict[str, Any],
) -> bool:
    """Return whether a normalized patch retargets a local-directory source."""
    effective_source_type = (
        patch.get("source_type")
        if patch.get("source_type") is not None
        else existing.get("source_type")
    )
    if not _requires_local_directory_entitlement(source_type=effective_source_type):
        return False
    existing_source_type = str(existing.get("source_type") or "").strip().lower()
    patch_source_type = str(patch.get("source_type") or "").strip().lower()
    if "source_type" in patch and patch_source_type != existing_source_type:
        return True
    if "sink_type" in patch and patch.get("sink_type") not in (None, existing.get("sink_type")):
        return True
    if "config" in patch:
        return dict(patch.get("config") or {}) != dict(existing.get("config") or {})
    return False


def _raw_local_directory_identity_changed(
    *,
    existing: dict[str, Any],
    patch: dict[str, Any],
) -> bool:
    """Return whether a raw patch may retarget a local-directory source."""
    effective_source_type = (
        patch.get("source_type")
        if patch.get("source_type") is not None
        else existing.get("source_type")
    )
    if not _requires_local_directory_entitlement(source_type=effective_source_type):
        return False
    if "source_type" in patch and patch.get("source_type") not in (None, existing.get("source_type")):
        return True
    if "sink_type" in patch and patch.get("sink_type") not in (None, existing.get("sink_type")):
        return True
    if "config" in patch and patch.get("config") is not None:
        return _raw_local_directory_config_requires_entitlement(
            existing_config=dict(existing.get("config") or {}),
            patch_config=dict(patch.get("config") or {}),
        )
    return False


def _raw_local_directory_config_requires_entitlement(
    *,
    existing_config: dict[str, Any],
    patch_config: dict[str, Any],
) -> bool:
    """Return whether raw config changes exceed same-path normalization."""
    if patch_config == existing_config:
        return False
    existing_keys = set(existing_config)
    patch_keys = set(patch_config)
    if existing_keys != patch_keys or "path" not in existing_keys:
        return True
    for key in existing_keys - {"path"}:
        if patch_config.get(key) != existing_config.get(key):
            return True
    return os.path.normpath(str(patch_config.get("path") or "")) != os.path.normpath(
        str(existing_config.get("path") or "")
    )


@router.post(
    "/",
    response_model=IngestionSourceResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_ingestion_source(
    payload: IngestionSourceCreateRequest,
    request: Request,
    current_user: User = Depends(get_request_user),
) -> IngestionSourceResponse:
    """Create a new ingestion source for the authenticated user."""
    if (
        payload.source_type == "local_directory"
        and not _can_create_local_directory_ingestion_source_for_request(
            current_user=current_user,
            request=request,
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local directory ingestion sources are not enabled for this user",
        )
    try:
        prepared_payload = _prepare_create_payload(payload)
    except IngestionSourceValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    db_pool = await _database.get_db_pool()
    async with db_pool.transaction() as db:
        row = await _service.create_source(db, user_id=int(current_user.id), payload=prepared_payload)
    return row


_PageSize = Annotated[int | None, Query(ge=1, le=200)]
_DEFAULT_PAGE_SIZE = 50


def _legacy_collection(
    rows: list[dict], limit: int, cursor_key: str, model: type[BaseModel],
    fetch: Callable[..., Awaitable[list[dict]]],
):
    """Keep the old complete array, streaming larger collections one database page at a time."""
    if len(rows) <= limit:
        return rows

    async def chunks():
        page = rows
        yield b"["
        separator = b""
        while page:
            values = (model.model_validate(row).model_dump_json().encode() for row in page[:limit])
            yield separator + b",".join(values)
            if len(page) <= limit:
                break
            separator = b","
            page = await fetch(page[limit - 1][cursor_key])
        yield b"]"

    return StreamingResponse(chunks(), media_type="application/json")


@router.get("/", response_model=IngestionSourcePage | list[IngestionSourceResponse])
async def list_ingestion_sources(
    current_user: User = Depends(get_request_user),
    paged: bool = False,
    limit: _PageSize = None,
    cursor: Annotated[int | None, Query(ge=1, le=2**31 - 1)] = None,
):
    """Browse owned sources by ID. Set paged, limit or cursor for a bounded page."""
    db_pool = await _database.get_db_pool()
    page_size = limit or _DEFAULT_PAGE_SIZE

    async def fetch(after_id: int):
        async with db_pool.acquire() as db:
            return await list_sources_by_user(db, user_id=int(current_user.id), after_id=after_id, limit=page_size + 1)

    rows = await fetch(cursor or 0)
    if paged or limit is not None or cursor is not None:
        next_cursor = rows[page_size - 1]["id"] if len(rows) > page_size else None
        return {"sources": rows[:page_size], "next_cursor": next_cursor}
    return _legacy_collection(rows, page_size, "id", IngestionSourceResponse, fetch)


@router.get("/capabilities", response_model=IngestionSourceCapabilitiesResponse)
async def get_ingestion_source_capabilities(
    request: Request,
    current_user: User = Depends(get_request_user),
) -> IngestionSourceCapabilitiesResponse:
    """Return ingestion-source capabilities for the authenticated user."""
    return IngestionSourceCapabilitiesResponse(
        can_create_local_directory=_can_create_local_directory_ingestion_source_for_request(
            current_user=current_user,
            request=request,
        ),
    )


@router.get(
    "/browse-directories",
    response_model=IngestionSourceDirectoryBrowseResponse,
)
async def browse_ingestion_source_directories(
    request: Request,
    path: str | None = None,
    current_user: User = Depends(get_request_user),
) -> IngestionSourceDirectoryBrowseResponse:
    """List server directories available for local ingestion source creation."""
    if not _can_create_local_directory_ingestion_source_for_request(
        current_user=current_user,
        request=request,
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local directory ingestion sources are not enabled for this user",
        )

    return await asyncio.to_thread(_browse_directory_payload, path)


@router.get("/{source_id}", response_model=IngestionSourceResponse)
async def get_ingestion_source(source_id: int, current_user: User = Depends(get_request_user)):
    """Fetch a single ingestion source by identifier for the authenticated user."""
    db_pool = await _database.get_db_pool()
    async with db_pool.acquire() as db:
        row = await _service.get_source_by_id(db, source_id=source_id, user_id=int(current_user.id))
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion source not found")
    return row


@router.patch("/{source_id}", response_model=IngestionSourceResponse)
async def patch_ingestion_source(
    source_id: int,
    payload: IngestionSourcePatchRequest,
    request: Request,
    current_user: User = Depends(get_request_user),
) -> IngestionSourceResponse:
    """Update mutable ingestion source settings while enforcing identity immutability."""
    db_pool = await _database.get_db_pool()
    async with db_pool.transaction() as db:
        existing = await _service.get_source_by_id(db, source_id=source_id, user_id=int(current_user.id))
        if not existing:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion source not found")
        raw_patch = payload.model_dump(exclude_unset=True)
        if _raw_local_directory_identity_changed(
            existing=existing,
            patch=raw_patch,
        ) and not _can_create_local_directory_ingestion_source_for_request(
            current_user=current_user,
            request=request,
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Local directory ingestion sources are not enabled for this user",
            )
        try:
            patch = _prepare_patch_payload(existing=existing, payload=payload)
            if _local_directory_identity_changed(
                existing=existing,
                patch=patch,
            ) and not _can_create_local_directory_ingestion_source_for_request(
                current_user=current_user,
                request=request,
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Local directory ingestion sources are not enabled for this user",
                )
            row = await _service.update_source(
                db,
                source_id=source_id,
                user_id=int(current_user.id),
                patch=patch,
            )
        except IngestionSourceValidationError as exc:
            detail = str(exc)
            status_code = (
                status.HTTP_409_CONFLICT
                if detail == "Source identity is immutable after the first successful sync"
                else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(status_code=status_code, detail=detail) from exc
    return row


@router.get("/{source_id}/items", response_model=IngestionSourceItemPage | list[IngestionSourceItemResponse])
async def list_ingestion_source_items(
    source_id: int,
    current_user: User = Depends(get_request_user),
    paged: bool = False,
    limit: _PageSize = None,
    cursor: Annotated[str | None, Query(min_length=1, pattern=r"^[^\x00]+$")] = None,
    present_in_source: bool | None = None,
    sync_status: Annotated[str | None, Query(min_length=1, pattern=r"^[^\x00]+$")] = None,
):
    """Browse owned item history by path. Filter presence or sync status before pagination."""
    db_pool = await _database.get_db_pool()
    user_id = int(current_user.id)
    page_size = limit or _DEFAULT_PAGE_SIZE

    async def fetch(after_path: str | None, verify_owner: bool = False):
        async with db_pool.acquire() as db:
            if verify_owner and not await _service.source_belongs_to_user(
                db, source_id=source_id, user_id=user_id
            ):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion source not found")
            return await list_source_items(
                db,
                source_id=source_id,
                user_id=user_id,
                after_path=after_path,
                present_in_source=present_in_source,
                sync_status=sync_status,
                limit=page_size + 1,
            )

    rows = await fetch(cursor, verify_owner=True)
    if paged or limit is not None or cursor is not None:
        next_cursor = rows[page_size - 1]["normalized_relative_path"] if len(rows) > page_size else None
        return {"items": rows[:page_size], "next_cursor": next_cursor}
    return _legacy_collection(rows, page_size, "normalized_relative_path", IngestionSourceItemResponse, fetch)


def _require_enabled_source(source: dict[str, Any]) -> None:
    """Keep foreign sources concealed and reject disabled sources before accepting work."""
    if not source:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion source not found")
    if not source["enabled"]:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Ingestion source is disabled")


@router.post(
    "/{source_id}/sync",
    response_model=IngestionSourceSyncTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={409: {"description": "Ingestion source is disabled"}},
    dependencies=[Depends(check_rate_limit)],
)
async def trigger_ingestion_source_sync(source_id: int, current_user: User = Depends(get_request_user)):
    """Enqueue a manual sync job for an ingestion source."""
    db_pool = await _database.get_db_pool()
    async with db_pool.acquire() as db:
        row = await _service.get_source_by_id(db, source_id=source_id, user_id=int(current_user.id))
        _require_enabled_source(row)
    # Keep manual sync admission non-blocking on SQLite readers; the worker checks
    # any concurrent disable under a write lock before claiming work and before publication.
    job = await asyncio.to_thread(
        _jobs.enqueue_ingestion_source_job,
        user_id=int(current_user.id),
        source_id=source_id,
    )
    return {
        "status": "queued",
        "source_id": source_id,
        "job_id": job.get("id"),
    }


async def _discard_uncommitted_archive(db_pool, artifact_id: int, storage_path: Path) -> None:
    """Resolve an ambiguous commit before removing a potentially catalog-owned file."""
    try:
        async with db_pool.transaction() as db:
            artifact = await _service.get_source_artifact_by_id(db, artifact_id=artifact_id)
    except Exception as exc:  # noqa: BLE001 - retain the file on any uncertain catalog result
        logger.warning(
            "Could not confirm ingestion archive commit for artifact {} ({}); retaining file",
            artifact_id,
            type(exc).__name__,
        )
        return
    if not artifact or artifact["storage_path"] != str(storage_path):
        await run_archive_file_io(storage_path.unlink, missing_ok=True)


@router.post(
    "/{source_id}/archive",
    response_model=IngestionSourceSyncTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={409: {"description": "Ingestion source is disabled"}},
    dependencies=[Depends(check_rate_limit)],
)
async def upload_ingestion_source_archive(
    source_id: int,
    archive: UploadFile = File(...),
    current_user: User = Depends(get_request_user),
):
    """Stage a new archive payload for an archive-backed ingestion source."""
    user_id = int(current_user.id)
    db_pool = await _database.get_db_pool()
    async with db_pool.acquire() as db:
        row = await _service.get_source_by_id(db, source_id=source_id, user_id=user_id)
        _require_enabled_source(row)
        if str(row.get("source_type") or "").strip().lower() != "archive_snapshot":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Archive upload is only supported for archive_snapshot sources",
            )
        previous_snapshot_id = (
            None if row.get("last_successful_snapshot_id") is None else int(row["last_successful_snapshot_id"])
        )
        sink_type = str(row.get("sink_type") or "notes")

    try:
        filename = validate_archive_upload_filename(archive.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    storage_path = await run_archive_file_io(
        archive_artifact_path, user_id=user_id, source_id=source_id, filename=filename
    )
    staged_upload = await _stream_archive_upload_to_temp_file(archive, filename=filename, directory=storage_path.parent)
    staged_path = staged_upload["temp_path"]
    try:
        try:
            inspection = await run_archive_file_io(
                inspect_archive_candidate_file, archive_path=staged_path, filename=filename, sink_type=sink_type
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        commit_artifact_id = None
        try:
            await run_archive_file_io(move_archive_file, staged_path, storage_path)
            async with db_pool.transaction() as db:
                admitted = await _service.get_source_by_id(
                    db, source_id=source_id, user_id=user_id, for_update=True,
                )
                _require_enabled_source(admitted)
                snapshot = await create_source_snapshot(
                    db,
                    source_id=source_id,
                    snapshot_kind="archive_snapshot",
                    status="pending_enqueue",
                    summary={
                        "upload_job": True,
                        "filename": inspection["filename"],
                        "previous_snapshot_id": previous_snapshot_id,
                        "item_count": int(inspection["item_count"]),
                    },
                )
                artifact = await record_archive_artifact(
                    db,
                    source_id=source_id,
                    snapshot_id=int(snapshot["id"]),
                    filename=inspection["filename"],
                    storage_path=storage_path,
                    byte_size=int(staged_upload["byte_size"]),
                    checksum=str(staged_upload["checksum"]),
                )
                await _service.update_source_snapshot(
                    db,
                    snapshot_id=int(snapshot["id"]),
                    summary={"artifact_id": int(artifact["id"])},
                )
                # If exiting the transaction fails, its commit may already have taken effect.
                commit_artifact_id = int(artifact["id"])
                snapshot_id = int(snapshot["id"])
        except BaseException:
            if commit_artifact_id is None:
                await run_archive_file_io(storage_path.unlink, missing_ok=True)
            else:
                await _database.await_cancellation_safe_cleanup(
                    _discard_uncommitted_archive(db_pool, commit_artifact_id, storage_path)
                )
            raise
    finally:
        await run_archive_file_io(staged_path.unlink, missing_ok=True)

    try:
        job = await _jobs.dispatch_archive_upload(
            db_pool, user_id=user_id, source_id=source_id, snapshot_id=snapshot_id,
        )
    except Exception as exc:  # noqa: BLE001 - Jobs and catalog drivers can independently lose acknowledgement
        # The committed intent is recoverable even if Jobs accepted the request
        # but the caller never observed its reply.
        logger.warning("Archive upload {} awaits queue acknowledgement ({})", snapshot_id, type(exc).__name__)
        return {"status": "pending_enqueue", "source_id": source_id, "job_id": None,
                "snapshot_status": "pending_enqueue"}
    return {
        "status": "queued",
        "source_id": source_id,
        "job_id": job.get("id"),
        "snapshot_status": "staged",
    }


@router.post("/{source_id}/items/{item_id}/reattach", response_model=IngestionSourceItemResponse)
async def reattach_ingestion_source_item(
    source_id: int,
    item_id: int,
    current_user: User = Depends(get_request_user),
):
    """Reattach a detached notes-backed source item to resume managed sync updates."""
    db_pool = await _database.get_db_pool()
    async with db_pool.transaction() as db:
        source = await _service.get_source_by_id(db, source_id=source_id, user_id=int(current_user.id))
        if not source:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion source not found")
        if str(source.get("sink_type") or "").strip().lower() != "notes":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Reattach is only supported for notes sinks",
            )
        item = await get_source_item_by_id(db, source_id=source_id, item_id=item_id)
        if not item:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion source item not found")
        if str(item.get("sync_status") or "").strip().lower() != "conflict_detached":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Only detached items can be reattached",
            )

        binding = dict(item.get("binding") or {})
        note_id = binding.get("note_id")
        if not note_id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Detached item is missing a bound note",
            )

        notes_db = CharactersRAGDB(
            db_path=str(DatabasePaths.get_chacha_db_path(int(current_user.id))),
            client_id=str(current_user.id),
        )
        from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_existing_product_owner

        require_existing_product_owner(notes_db)
        note = notes_db.get_note_by_id(note_id=str(note_id))
        if note is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Bound note no longer exists",
            )

        binding["sync_status"] = "sync_managed"
        binding["current_version"] = int(note["version"])
        updated = await update_source_item_state(
            db,
            item_id=item_id,
            sync_status="sync_managed",
            binding=binding,
            clear_content_hash=True,
        )
    return updated
