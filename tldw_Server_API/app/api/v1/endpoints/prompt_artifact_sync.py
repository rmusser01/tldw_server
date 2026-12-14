"""Authenticated manual exchange through the same Prompt Library used by the product API."""

from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user, require_expected_user_if_present
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import get_prompts_db_for_user
from tldw_Server_API.app.api.v1.endpoints.personal_collections import _Ancestry
from tldw_Server_API.app.api.v1.endpoints.prompts import _is_prompt_persistence_authorized
from tldw_Server_API.app.api.v1.endpoints.reading_bookmark_sync import _ContentScan, _Enable, _Write
from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bindings
from tldw_Server_API.app.core.DB_Management import prompt_artifact_exchange as store
from tldw_Server_API.app.core.DB_Management.Prompts_DB import ConflictError, PromptsDatabase

Database = Annotated[PromptsDatabase, Depends(get_prompts_db_for_user)]
ScopeId = Annotated[str, Query(min_length=1, max_length=255)]


def install(sync_router: APIRouter, get_service, user_id) -> None:
    """Register account-bound prompt operations under the main sync router."""
    router = APIRouter(prefix="/prompts", dependencies=[Depends(require_expected_user_if_present)])

    @contextmanager
    def checked(service, db, user, dataset, device):
        if not _is_prompt_persistence_authorized(user):
            raise HTTPException(403, "Prompt Library access requires an administrator.")
        try:
            bindings.check_binding(service, db, user_id(user), dataset, device)
            yield
        except bindings.BookmarkEpochError:
            raise HTTPException(412, "The Prompt Library database has changed.") from None
        except bindings.BookmarkSelectionError:
            raise HTTPException(403, "Prompt exchange is unavailable for this binding.") from None
        except (bindings.BookmarkConflict, ConflictError):
            raise HTTPException(409, "This prompt or its name or keywords require review.") from None
        except ValueError:
            raise HTTPException(422, "Invalid prompt exchange request.") from None

    @router.get("/readiness")
    def prompt_artifact_readiness(
        dataset_id: ScopeId,
        device_id: ScopeId,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, dataset_id, device_id):
            return store.selection(db, dataset_id, device_id)

    @router.post("/enable")
    def enable_prompt_artifacts(
        request: _Enable, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.selection(db, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch)

    @router.post("/scan")
    def scan_prompt_artifacts(
        request: _ContentScan, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.scan(
                db, request.dataset_id, request.device_id, request.owner_epoch, request.after, request.limit
            )

    @router.post("/ancestry")
    def check_prompt_artifact_ancestry(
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
            )

    @router.put("/items/{prompt_id}")
    def write_prompt_artifact(
        prompt_id: str, request: _Write, db: Database, user=Depends(get_request_user), service=Depends(get_service)
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.put(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                prompt_id,
                request.mutation_id,
                request.expected_head,
                request.record,
            )

    sync_router.include_router(router)
