"""Authenticated owned workspace exchange through the native ChaChaNotes database."""

import base64
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import Field

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user, require_expected_user_if_present
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bindings
from tldw_Server_API.app.core.DB_Management import (
    owned_workspace_exchange,
    research_chat_exchange,
    research_studio_exchange,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, NotFoundError
from tldw_Server_API.app.core.Sync_Contracts.chat_files import MAX_FILES
from tldw_Server_API.app.core.Sync_Contracts.research_chat import CHUNK_BYTES
from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import CHUNK_BYTES as STUDIO_CHUNK_BYTES

from .personal_collections import _Ancestry
from .reading_bookmark_sync import _ContentScan, _Enable, _Write

Database = Annotated[CharactersRAGDB, Depends(get_chacha_db_for_user)]
ScopeId = Annotated[str, Query(min_length=1, max_length=255)]


class _ResearchFile(_Enable):
    workspace_id: str = Field(min_length=1, max_length=36)
    conversation_id: str = Field(min_length=1, max_length=1024)
    message_id: str = Field(min_length=1, max_length=1024)
    position: int = Field(ge=0, lt=MAX_FILES)
    index: int = Field(ge=0)


class _UploadResearchFile(_ResearchFile):
    descriptor: dict
    mutation_id: str = Field(min_length=1, max_length=36)
    expected_head: str | None = Field(min_length=1, max_length=256)
    data_base64: str = Field(max_length=((CHUNK_BYTES + 2) // 3) * 4)


class _DownloadResearchFile(_ResearchFile):
    head: str = Field(min_length=1, max_length=256)


class _StudioFile(_Enable):
    workspace_id: str = Field(min_length=1, max_length=36)
    id: str = Field(min_length=1, max_length=36)
    index: int = Field(ge=0)


class _UploadStudioFile(_StudioFile):
    descriptor: dict
    mutation_id: str = Field(min_length=1, max_length=36)
    expected_head: str | None = Field(min_length=1, max_length=256)
    data_base64: str = Field(max_length=((STUDIO_CHUNK_BYTES + 2) // 3) * 4)


class _DownloadStudioFile(_StudioFile):
    head: str = Field(min_length=1, max_length=256)


def install(sync_router: APIRouter, get_service, user_id) -> None:
    """Register owner-bound workspace operations under the main sync router."""
    _install(sync_router, get_service, user_id, owned_workspace_exchange, "/owned-workspaces")
    _install(
        sync_router,
        get_service,
        user_id,
        research_studio_exchange,
        "/research-workspace-studio",
        name="research_studio",
    )
    _install(
        sync_router,
        get_service,
        user_id,
        research_studio_exchange,
        "/research-workspace-studio-files",
        name="research_studio_files",
        files=True,
    )
    _install(
        sync_router, get_service, user_id, research_chat_exchange, "/research-workspace-chat", name="research_chat"
    )
    _install(
        sync_router,
        get_service,
        user_id,
        research_chat_exchange,
        "/research-workspace-chat-details",
        name="research_chat_details",
        details=True,
    )


def _install(
    sync_router: APIRouter, get_service, user_id, store, prefix: str, *, name=None, details=False, files=False
) -> None:
    """Use the same personal account boundary for independently enrolled workspace capabilities."""
    options = {"files": True} if files else {"details": True} if details else {}
    router = APIRouter(prefix=prefix, dependencies=[Depends(require_expected_user_if_present)])

    @contextmanager
    def checked(service, db, user, dataset, device):
        try:
            bindings.check_owner_binding(service, db.owner_user_id, user_id(user), dataset, device)
            yield
        except bindings.BookmarkEpochError:
            raise HTTPException(412, "The workspace database has changed.") from None
        except bindings.BookmarkSelectionError:
            raise HTTPException(403, "Workspace exchange is unavailable for this binding.") from None
        except (bindings.BookmarkConflict, ConflictError, NotFoundError):
            raise HTTPException(409, "The workspace changed. Review its current revision.") from None
        except ValueError:
            raise HTTPException(422, "Invalid workspace exchange request.") from None

    @router.get("/readiness", name=f"{name}_readiness" if name else None)
    def owned_workspace_readiness(
        dataset_id: ScopeId,
        device_id: ScopeId,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, dataset_id, device_id):
            return store.selection(db, dataset_id, device_id, **options)

    @router.post("/enable", name=f"enable_{name}" if name else None)
    def enable_owned_workspaces(
        request: _Enable, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.selection(
                db, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch, **options
            )

    @router.post("/scan", name=f"scan_{name}" if name else None)
    def scan_owned_workspaces(
        request: _ContentScan, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.scan(
                db, request.dataset_id, request.device_id, request.owner_epoch, request.after, request.limit, **options
            )

    @router.post("/ancestry", name=f"check_{name}_ancestry" if name else None)
    def check_owned_workspace_ancestry(
        request: _Ancestry, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.ancestry(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                request.id,
                request.head,
                request.ancestor,
                **options,
            )

    @router.put("/items/{workspace_id}", name=f"write_{name}" if name else None)
    def write_owned_workspace(
        workspace_id: str, request: _Write, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.put(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                workspace_id,
                request.mutation_id,
                request.expected_head,
                request.record,
                **options,
            )

    if details or files:
        # FastAPI binds the exact schema selected for this router at registration.
        if TYPE_CHECKING:
            upload_request = _UploadStudioFile | _UploadResearchFile
            download_request = _DownloadStudioFile | _DownloadResearchFile
        else:
            upload_request = _UploadStudioFile if files else _UploadResearchFile
            download_request = _DownloadStudioFile if files else _DownloadResearchFile
        resource = "research_studio_file" if files else "research_chat_file"

        @router.post("/upload", name=f"upload_{resource}")
        def upload_research_file(
            request: upload_request, db: Database, user=Depends(get_request_user), service=Depends(get_service)
        ):
            with checked(service, db, user, request.dataset_id, request.device_id):
                quota = service.settings.user_blob_quota_bytes
                if quota is not None:
                    usage = service.store.summarize_blob_quota(user_id(user))
                    quota -= usage.used_blob_bytes + usage.reserved_blob_bytes
                store.upload(db, **request.model_dump(), quota=quota)
                return {"ok": True}

        @router.post("/download", name=f"download_{resource}")
        def download_research_file(
            request: download_request, db: Database, user=Depends(get_request_user), service=Depends(get_service)
        ):
            with checked(service, db, user, request.dataset_id, request.device_id):
                payload = store.download(db, **request.model_dump())
                return {"data_base64": base64.b64encode(payload).decode("ascii")}

    sync_router.include_router(router)
