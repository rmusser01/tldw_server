"""Authenticated native personal collections and separately enrolled manual exchange."""

from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import Field

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints.reading_bookmark_sync import _ContentScan, _Enable, _Write
from tldw_Server_API.app.api.v1.schemas.personal_collections import (
    CreatePersonalCollection,
    PersonalCollection,
    PersonalCollectionPage,
    UpdatePersonalCollection,
)
from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as bindings
from tldw_Server_API.app.core.DB_Management import personal_collections as store
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

router = APIRouter(prefix="/personal-collections")
Database = Annotated[CollectionsDatabase, Depends(get_collections_db_for_user)]
ScopeId = Annotated[str, Query(min_length=1, max_length=255)]


class _Ancestry(_Enable):
    owner_epoch: str = Field(min_length=36, max_length=36)
    id: str = Field(min_length=36, max_length=36)
    head: str = Field(min_length=1, max_length=256)
    ancestor: str = Field(min_length=1, max_length=256)


@contextmanager
def _errors():
    try:
        yield
    except bindings.BookmarkEpochError:
        raise HTTPException(412, "The Collections database has changed.") from None
    except bindings.BookmarkSelectionError:
        raise HTTPException(403, "Personal collection exchange is unavailable for this binding.") from None
    except bindings.BookmarkConflict:
        raise HTTPException(409, "The collection has changed. Review its current revision.") from None
    except KeyError:
        raise HTTPException(404, "Personal collection not found.") from None
    except ValueError:
        raise HTTPException(422, "Invalid personal collection request.") from None


@router.get("", response_model=PersonalCollectionPage)
def list_personal_collections(
    db: Database,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=2**63 - 1),
):
    """List collections in creation order. Advance offset by the returned count on byte-limited pages."""
    with _errors():
        return store.list_collections(db, limit, offset)


@router.post("", response_model=PersonalCollection, status_code=201)
def create_personal_collection(request: CreatePersonalCollection, db: Database):
    """Create a named collection, optionally retrying the same draft with its creation UUID."""
    with _errors():
        return store.create(db, request.record, request.creation_id)


@router.get("/{collection_id}", response_model=PersonalCollection)
def get_personal_collection(collection_id: str, db: Database):
    """Open a collection with its current revision and ordered members."""
    with _errors():
        return store.get(db, collection_id)


@router.put("/{collection_id}", response_model=PersonalCollection)
def update_personal_collection(collection_id: str, request: UpdatePersonalCollection, db: Database):
    """Replace a collection at the observed revision, including archive and restore."""
    with _errors():
        return store.replace(db, collection_id, request.expected_revision, request.record)


def install_exchange(sync_router: APIRouter, get_service, user_id) -> None:
    """Mount the exchange on the authenticated sync router with its per-account service."""

    @contextmanager
    def checked(service, db, user, dataset, device):
        with _errors():
            bindings.check_binding(service, db, user_id(user), dataset, device)
            yield

    @sync_router.get("/personal-collections/readiness")
    def personal_collection_readiness(
        dataset_id: ScopeId,
        device_id: ScopeId,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, dataset_id, device_id):
            return store.selection(db, dataset_id, device_id)

    @sync_router.post("/personal-collections/enable")
    def enable_personal_collections(
        request: _Enable,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.selection(db, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch)

    @sync_router.post("/personal-collections/scan")
    def scan_personal_collections(
        request: _ContentScan,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.scan(
                db, request.dataset_id, request.device_id, request.owner_epoch, request.after, request.limit
            )

    @sync_router.post("/personal-collections/ancestry")
    def check_personal_collection_ancestry(
        request: _Ancestry,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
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

    @sync_router.put("/personal-collections/items/{collection_id}")
    def write_personal_collection(
        collection_id: str,
        request: _Write,
        db: Database,
        user=Depends(get_request_user),
        service=Depends(get_service),
    ):
        with checked(service, db, user, request.dataset_id, request.device_id):
            return store.put(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                collection_id,
                request.mutation_id,
                request.expected_head,
                request.record,
            )
