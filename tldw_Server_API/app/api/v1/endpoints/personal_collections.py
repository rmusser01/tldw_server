"""Authenticated native personal collections."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.schemas.personal_collections import (
    CreatePersonalCollection,
    PersonalCollection,
    PersonalCollectionPage,
    UpdatePersonalCollection,
)
from tldw_Server_API.app.api.v1.utils.personal_collection_errors import collection_errors
from tldw_Server_API.app.core.DB_Management import personal_collections as store
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

router = APIRouter(prefix="/personal-collections")
Database = Annotated[CollectionsDatabase, Depends(get_collections_db_for_user)]


@router.get("", response_model=PersonalCollectionPage)
def list_personal_collections(
    db: Database,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=2**63 - 1),
):
    """List collections in creation order. Advance offset by the returned count on byte-limited pages."""
    with collection_errors():
        return store.list_collections(db, limit, offset)


@router.post("", response_model=PersonalCollection, status_code=201)
def create_personal_collection(request: CreatePersonalCollection, db: Database):
    """Create a named collection, optionally retrying the same draft with its creation UUID."""
    with collection_errors():
        return store.create(db, request.record, request.creation_id)


@router.get("/{collection_id}", response_model=PersonalCollection)
def get_personal_collection(collection_id: str, db: Database):
    """Open a collection with its current revision and ordered members."""
    with collection_errors():
        return store.get(db, collection_id)


@router.put("/{collection_id}", response_model=PersonalCollection)
def update_personal_collection(collection_id: str, request: UpdatePersonalCollection, db: Database):
    """Replace a collection at the observed revision, including archive and restore."""
    with collection_errors():
        return store.replace(db, collection_id, request.expected_revision, request.record)
