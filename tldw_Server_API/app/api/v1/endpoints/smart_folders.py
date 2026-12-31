"""Authenticated, feature-gated Smart Folder management and reader API."""

from __future__ import annotations

from collections.abc import Callable
from typing import ParamSpec, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import rbac_rate_limit
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.schemas.smart_folders import (
    ArticleGroup,
    ExceptionChange,
    ExceptionPage,
    FilingBatch,
    FilingConfirmation,
    FolderCapabilities,
    FolderDraft,
    FolderList,
    FolderOperation,
    FolderPage,
    FolderPause,
    FolderPreview,
    FolderProvider,
    FolderSelectors,
    FolderSummary,
    Grant,
    GrantRequest,
)
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import ReadResult
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.smart_folders import FolderConflict
from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.filing import FilingService
from tldw_Server_API.app.core.Watchlists.folder_access import owner_check
from tldw_Server_API.app.core.Watchlists.folder_embeddings import FolderPermissions
from tldw_Server_API.app.core.Watchlists.folders import FolderService

router = APIRouter(prefix="/smart-folders", tags=["smart-folders"])
_READ = [Depends(rbac_rate_limit("watchlists.read"))]
_WRITE = [Depends(rbac_rate_limit("watchlists.create"))]
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


async def folder_request(
    handler: Callable[_Params, _Result], /, *args: _Params.args, **kwargs: _Params.kwargs
) -> _Result:
    """Map private owner-scoped store errors to stable HTTP outcomes."""
    try:
        result: _Result = await run_in_threadpool(handler, *args, **kwargs)
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="folder_target_not_found") from exc
    except (FolderConflict, ReaderConflict) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/capabilities", dependencies=_READ)
async def capabilities(db: WatchlistsDatabase = Depends(get_watchlists_db_for_user)) -> FolderCapabilities:
    """Discover rollout, migration readiness and unavailable selectors."""
    return await folder_request(FolderService(db).capabilities)


def require_folders(db: WatchlistsDatabase = Depends(get_watchlists_db_for_user)) -> FolderService:
    """FastAPI runs this synchronous readiness check in its worker pool."""
    service = FolderService(db)
    status = service.capabilities()
    if not status.enabled:
        raise HTTPException(status_code=409 if not status.reader_ready else 404, detail="smart_folders_unavailable")
    return service


def filing_service(
    service: FolderService = Depends(require_folders),
    collections: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> FilingService:
    """Use both authenticated stores behind the same allowlist as the reader."""
    return FilingService(service.db, collections)


@router.get("", dependencies=_READ)
async def list_folders(service: FolderService = Depends(require_folders)) -> FolderList:
    """List the owner's topic folders with badges and current progress."""
    return await folder_request(service.list)


@router.get("/selectors", dependencies=_READ)
async def selectors(service: FolderService = Depends(require_folders)) -> FolderSelectors:
    """Map current Watchlist, group and feed names to owned UUIDs."""
    return await folder_request(service.selectors)


@router.get("/providers", dependencies=_READ)
async def providers(service: FolderService = Depends(require_folders)) -> list[FolderProvider]:
    """List exactly the configured local models and remote destinations."""
    return await folder_request(FolderPermissions(service.db).providers)


@router.post("/grants", status_code=201, dependencies=_WRITE)
async def grant_processing(request: GrantRequest, service: FolderService = Depends(require_folders)) -> Grant:
    """Approve a displayed choice for one pending draft or saved preview."""
    return await folder_request(FolderPermissions(service.db).issue, request)


@router.delete("/grants/{uid}", status_code=204, dependencies=_WRITE)
async def revoke_processing(uid: UUID, service: FolderService = Depends(require_folders)) -> Response:
    """Prevent new attempts and discard responses from the prior generation."""
    await folder_request(FolderPermissions(service.db).revoke, uid)
    return Response(status_code=204)


@router.post("", status_code=201, dependencies=_WRITE)
async def create_folder(
    draft: FolderDraft, grant_uid: UUID | None = None, service: FolderService = Depends(require_folders)
) -> FolderSummary:
    """Save a new folder and stage its initial rebuild."""
    if draft.uid is not None:
        raise HTTPException(status_code=422, detail="server_issues_folder_uid")
    folder = await folder_request(service.save, draft, None, grant_uid=grant_uid)
    return await folder_request(service.summary, folder.uid)


@router.post("/preview", dependencies=_READ, responses={202: {"model": FolderPreview}})
async def preview_folder(
    draft: FolderDraft,
    response: Response,
    entry_uid: UUID | None = None,
    full: bool = False,
    grant_uid: UUID | None = None,
    service: FolderService = Depends(require_folders),
    collections: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> FolderPreview:
    """Test a draft against retained entries. Request a full diff explicitly."""
    if full:
        response.status_code = 202
    return await folder_request(
        FolderService(service.db, collections).preview,
        draft,
        entry_uid,
        full,
        grant_uid=grant_uid,
        active_owner=owner_check(int(service.db.user_id)),
    )


@router.get("/operations/{operation_uid}", dependencies=_READ)
async def operation(
    operation_uid: UUID,
    service: FolderService = Depends(require_folders),
    collections: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> FolderOperation:
    """Read public progress and the completed preview diff, if present."""
    return await folder_request(FolderService(service.db, collections).operation, operation_uid)


@router.post("/operations/{operation_uid}/cancel", status_code=202, dependencies=_WRITE)
async def cancel_operation(operation_uid: UUID, service: FolderService = Depends(require_folders)) -> FolderOperation:
    """Fence this owner's pending scan."""
    return await folder_request(service.operation, operation_uid, "cancel")


@router.post("/operations/{operation_uid}/retry", status_code=202, dependencies=_WRITE)
async def retry_operation(operation_uid: UUID, service: FolderService = Depends(require_folders)) -> FolderOperation:
    """Issue a new operation after validating the original scope and rule."""
    return await folder_request(service.operation, operation_uid, "retry")


@router.get("/{uid:uuid}", dependencies=_READ)
async def get_folder(uid: UUID, service: FolderService = Depends(require_folders)) -> FolderSummary:
    """Load the latest definition and live badge."""
    return await folder_request(service.summary, uid)


@router.patch("/{uid:uuid}", dependencies=_WRITE)
async def update_folder(
    uid: UUID,
    draft: FolderDraft | FolderPause,
    expected_revision: int = Query(gt=0),
    grant_uid: UUID | None = None,
    service: FolderService = Depends(require_folders),
) -> FolderSummary:
    """Replace an observed definition or change just the pause controls."""
    if isinstance(draft, FolderPause):
        return await folder_request(service.pause, uid, draft.pause, expected_revision)
    if draft.uid not in (None, uid):
        raise HTTPException(status_code=422, detail="folder_uid_mismatch")
    await folder_request(service.save, draft.model_copy(update={"uid": uid}), expected_revision, grant_uid=grant_uid)
    return await folder_request(service.summary, uid)


@router.get("/{uid:uuid}/exceptions", dependencies=_READ)
async def list_exceptions(
    uid: UUID,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    cursor: str | None = Query(None, min_length=1, max_length=128),
    service: FolderService = Depends(require_folders),
) -> ExceptionPage:
    """Use next_cursor to continue without skipping retained targets when an earlier entry expires."""
    return await folder_request(service.exceptions, uid, limit=limit, offset=offset, cursor=cursor)


@router.put("/{uid:uuid}/exceptions/{target_uid:uuid}", dependencies=_WRITE)
async def set_exception(
    uid: UUID,
    target_uid: UUID,
    change: ExceptionChange,
    expected_revision: int = Query(gt=0),
    service: FolderService = Depends(require_folders),
) -> FolderSummary:
    """Correct one occurrence or source, never a client-expanded group."""
    await folder_request(service.set_exception, uid, target_uid, change.kind, expected_revision)
    return await folder_request(service.summary, uid)


@router.delete("/{uid:uuid}", status_code=204, dependencies=_WRITE)
async def delete_folder(
    uid: UUID,
    expected_revision: int = Query(gt=0),
    expected_latest_batch_uid: UUID | None = None,
    service: FolderService = Depends(require_folders),
) -> Response:
    """Delete folder state and cancel pending work without deleting originals."""
    await folder_request(service.delete, uid, expected_revision, expected_latest_batch_uid)
    return Response(status_code=204)


@router.get("/{uid:uuid}/items", dependencies=_READ)
async def folder_page(
    uid: UUID,
    cursor: str | None = Query(None, min_length=1, max_length=128),
    unread_only: bool = False,
    limit: int = Query(50, ge=1, le=200),
    service: FolderService = Depends(require_folders),
) -> FolderPage:
    """Load a keyset page with evidence, current decisions and source summaries."""
    return await folder_request(service.page, uid, cursor, unread_only, limit)


@router.get("/{uid:uuid}/groups/{group_uid}/copies", dependencies=_READ)
async def group_copies(
    uid: UUID,
    group_uid: UUID,
    version: str = Query(min_length=1, max_length=128),
    cursor: str | None = Query(None, min_length=1, max_length=128),
    limit: int = Query(50, ge=1, le=200),
    service: FolderService = Depends(require_folders),
) -> ArticleGroup:
    """Expand one checked version of an observed article group."""
    return await folder_request(service.copies, uid, group_uid, version, cursor, limit)


@router.post("/{uid:uuid}/rebuild", status_code=202, dependencies=_WRITE)
async def rebuild_folder(uid: UUID, service: FolderService = Depends(require_folders)) -> FolderOperation:
    """Enqueue a rebuild of stored entries. Never file or fetch."""
    return await folder_request(service.rebuild, uid)


@router.post("/{uid:uuid}/filing/preview", status_code=202, dependencies=_WRITE)
async def filing_preview(
    uid: UUID,
    expected_revision: int = Query(gt=0),
    grant_uid: UUID | None = None,
    service: FolderService = Depends(require_folders),
    collections: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> FolderOperation:
    """Enqueue an exact saved preview without permission to file."""
    return await folder_request(
        FolderService(service.db, collections).filing_preview, uid, expected_revision, grant_uid=grant_uid
    )


@router.post("/{uid:uuid}/filing", dependencies=_WRITE)
async def confirm_filing(
    uid: UUID, approval: FilingConfirmation, service: FilingService = Depends(filing_service)
) -> FilingBatch:
    """Consume one complete preview. Protected targets need a second explicit choice."""
    return await folder_request(
        service.confirm, uid, approval.preview_uid, include_protected=approval.include_protected
    )


@router.get("/{uid:uuid}/filing", dependencies=_READ)
async def filing_history(
    uid: UUID,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    service: FilingService = Depends(filing_service),
) -> list[FilingBatch]:
    """List this owner's latest automatic contributions, including reversals."""
    return await folder_request(service.history, uid, limit=limit, offset=offset)


@router.get("/{uid:uuid}/filing/{batch_uid:uuid}", dependencies=_READ)
async def filing_detail(
    uid: UUID,
    batch_uid: UUID,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    service: FilingService = Depends(filing_service),
) -> FilingBatch:
    """Inspect bounded pages of affected targets and current eligibility."""
    return await folder_request(service.detail, uid, batch_uid, limit=limit, offset=offset)


@router.post("/{uid:uuid}/filing/{batch_uid:uuid}/undo", dependencies=_WRITE)
async def undo_filing(uid: UUID, batch_uid: UUID, service: FilingService = Depends(filing_service)) -> ReadResult:
    """Remove just this batch's contribution, even while processing is paused."""
    return await folder_request(service.undo, batch_uid, folder_uid=uid)
