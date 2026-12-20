"""Manually selected bookmark exchange through the authenticated native Reading List owner."""

from contextlib import contextmanager
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler, field_validator
from pydantic_core import CoreSchema

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.core.Collections import reading_bookmark_exchange as exchange
from tldw_Server_API.app.core.Collections import reading_content_exchange as content


class _Selection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    dataset_id: str = Field(min_length=1, max_length=255)
    device_id: str = Field(min_length=1, max_length=255)


class _Scan(_Selection):
    after: str | None = Field(default=None, min_length=1, max_length=2048)
    limit: int = Field(default=50, ge=1, le=100)


class _Enable(_Selection):
    owner_epoch: str

    @field_validator("owner_epoch")
    @classmethod
    def canonical_uuid(cls, value):
        if str(UUID(value)) != value:
            raise ValueError("Expected a canonical UUID")
        return value


class _Write(_Enable):
    @classmethod
    def __get_pydantic_core_schema__(cls, source: type[BaseModel], handler: GetCoreSchemaHandler, /) -> CoreSchema:
        # Both Sync write models share a name. Preserve their published OpenAPI component IDs.
        return {**handler(source), "ref": "tldw_Server_API.app.api.v1.endpoints.reading_bookmark_sync._Write"}

    mutation_id: str
    expected_head: str | None = Field(min_length=1, max_length=256)
    record: dict[str, Any]

    @field_validator("mutation_id")
    @classmethod
    def canonical_mutation_id(cls, value):
        return cls.canonical_uuid(value)


class _ContentScan(_Enable):
    after: str | None = Field(default=None, min_length=1, max_length=2048)
    limit: int = Field(default=50, ge=1, le=100)


@contextmanager
def _checked(service, db, user, dataset, device):
    try:
        exchange.check_binding(service, db, user, dataset, device)
        yield
    except exchange.BookmarkEpochError:
        raise HTTPException(412, "The Reading List database has changed.") from None
    except exchange.BookmarkSelectionError:
        raise HTTPException(403, "Reading List exchange is unavailable for this binding.") from None
    except exchange.BookmarkConflict:
        raise HTTPException(409, "The bookmark requires review.") from None
    except ValueError:
        raise HTTPException(422, "Invalid Reading List request.") from None


def install(router, get_service, user_id):
    from . import reading_copy_sync

    reading_copy_sync.install(router, get_service, user_id)

    @router.get("/reading/content/readiness")
    def reading_content_readiness(
        dataset_id: Annotated[str, Query(min_length=1, max_length=255)],
        device_id: Annotated[str, Query(min_length=1, max_length=255)],
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), dataset_id, device_id):
            return content.selection(db, dataset_id, device_id)

    @router.post("/reading/content/enable")
    def enable_reading_content(
        request: _Enable,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), request.dataset_id, request.device_id):
            return content.selection(db, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch)

    @router.post("/reading/content/scan")
    def scan_reading_content(
        request: _ContentScan,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), request.dataset_id, request.device_id):
            return content.scan(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                request.after,
                request.limit,
                service=service,
            )

    @router.put("/reading/content/items/{content_id}")
    def write_reading_content(
        content_id: str,
        request: _Write,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), request.dataset_id, request.device_id):
            return content.put(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                content_id,
                request.mutation_id,
                request.expected_head,
                request.record,
                service=service,
            )

    @router.get("/reading/readiness")
    def reading_readiness(
        dataset_id: Annotated[str, Query(min_length=1, max_length=255)],
        device_id: Annotated[str, Query(min_length=1, max_length=255)],
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), dataset_id, device_id):
            return exchange.selection(db, dataset_id, device_id)

    @router.post("/reading/enable")
    def enable_reading(
        request: _Enable,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), request.dataset_id, request.device_id):
            return exchange.selection(db, request.dataset_id, request.device_id, enable_epoch=request.owner_epoch)

    @router.post("/reading/scan")
    def scan_reading(
        request: _Scan,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), request.dataset_id, request.device_id):
            return exchange.scan(db, request.dataset_id, request.device_id, request.after, request.limit)

    @router.put("/reading/items/{bookmark_id}")
    def write_reading_bookmark(
        bookmark_id: str,
        request: _Write,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_collections_db_for_user),
    ):
        with _checked(service, db, user_id(user), request.dataset_id, request.device_id):
            return exchange.put(
                db,
                request.dataset_id,
                request.device_id,
                request.owner_epoch,
                bookmark_id,
                request.mutation_id,
                request.expected_head,
                request.record,
            )
