"""Authenticated Research source exchange through the owner’s native workspace and Media databases."""

from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user, require_expected_user_if_present
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bindings
from tldw_Server_API.app.core.DB_Management import research_source_exchange as store
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, NotFoundError
from tldw_Server_API.app.core.DB_Management.managed_media_originals import MediaOwnerMismatch
from tldw_Server_API.app.core.DB_Management.media_db.api import MediaDbSession
from tldw_Server_API.app.core.Sync.v2.media_originals import available as originals_available

from .personal_collections import _Ancestry
from .reading_bookmark_sync import _ContentScan, _Enable, _Write

Database = Annotated[CharactersRAGDB, Depends(get_chacha_db_for_user)]
Media = Annotated[MediaDbSession, Depends(get_media_db_for_user)]
ScopeId = Annotated[str, Query(min_length=1, max_length=255)]


def install(sync_router: APIRouter, get_service, user_id) -> None:
    """Register source-set operations under the personal sync router."""
    router = APIRouter(prefix="/research-workspace-sources", dependencies=[Depends(require_expected_user_if_present)])

    @contextmanager
    def checked(service, db, user, dataset, device):
        try:
            bindings.check_owner_binding(service, db.owner_user_id, user_id(user), dataset, device)
            if not originals_available(service):
                raise bindings.BookmarkSelectionError
            yield
        except MediaOwnerMismatch as exc:
            raise HTTPException(403, str(exc)) from exc
        except bindings.BookmarkEpochError:
            raise HTTPException(412, "The workspace database has changed.") from None
        except bindings.BookmarkSelectionError:
            raise HTTPException(403, "Workspace exchange is unavailable for this binding.") from None
        except (bindings.BookmarkConflict, ConflictError, NotFoundError):
            raise HTTPException(409, "The workspace changed. Review its current revision.") from None
        except ValueError:
            raise HTTPException(422, "Invalid workspace exchange request.") from None

    @router.get("/readiness")
    def research_source_readiness(
        dataset_id: ScopeId,
        device_id: ScopeId,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, dataset_id, device_id):
            return store.selection(db, dataset_id, device_id)

    @router.post("/enable")
    def enable_research_sources(
        request: _Enable, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.selection(db, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch)

    @router.post("/scan")
    def scan_research_sources(
        request: _ContentScan, db: Database, media: Media, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.scan(
                db, media, request.dataset_id, request.device_id, request.owner_epoch, request.after, request.limit
            )

    @router.post("/ancestry")
    def check_research_source_ancestry(
        request: _Ancestry, db: Database, media: Media, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.ancestry(
                db,
                media,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                request.id,
                request.head,
                request.ancestor,
            )

    @router.put("/items/{workspace_id}")
    def write_research_sources(
        workspace_id: str,
        request: _Write,
        db: Database,
        media: Media,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.put(
                db,
                media,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                workspace_id,
                request.mutation_id,
                request.expected_head,
                request.record,
            )

    sync_router.include_router(router)
