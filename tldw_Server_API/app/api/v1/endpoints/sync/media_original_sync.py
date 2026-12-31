"""Authenticated, manually selected native Library original endpoints."""

from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import CoreSchema

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.core.Storage.storage_interface import StorageError
from tldw_Server_API.app.core.Sync.v2 import media_originals as owner


class _Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: str = Field(min_length=1, max_length=255)
    device_id: str = Field(min_length=1, max_length=255)


class _Capture(_Selection):
    media_uuid: UUID
    head: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class _Write(_Selection):
    @classmethod
    def __get_pydantic_core_schema__(cls, source: type[BaseModel], handler: GetCoreSchemaHandler, /) -> CoreSchema:
        # Both Sync write models share a name. Preserve their published OpenAPI component IDs.
        return {**handler(source), "ref": "tldw_Server_API.app.api.v1.endpoints.media_original_sync._Write"}

    mutation_id: UUID
    expected_head: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    upload_id: str | None = Field(default=None, min_length=1, max_length=255)
    record: dict[str, Any]


def install(router, get_service, user_id, sync_error):
    def context(dataset, device, user, service, db, *, enable=False):
        uid = user_id(user)
        try:
            owner.check_binding(service, uid, dataset, device)
            if not owner.database_ready(db):
                raise HTTPException(409, "Managed originals are unavailable for this Media database.")
            if enable:
                owner.enable_domain(service, uid, dataset, device)
                owner.enable_owner(db, uid, dataset, device)
            with owner.owner_session(db, uid) as conn:
                selected = owner.device_selected(conn, uid, dataset, device)
            return {
                "feature": owner.FEATURE,
                "user_id": uid,
                "dataset_id": dataset,
                "device_id": device,
                "selected": selected,
                "max_chunk_bytes": service.settings.max_chunk_bytes,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise sync_error(exc, user_id=uid, dataset_id=dataset) from exc

    @router.get("/media/originals/readiness")
    def readiness(
        dataset_id: str,
        device_id: str,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_media_db_for_user),
    ):
        return context(dataset_id, device_id, user, service, db)

    @router.post("/media/originals/enable")
    def enable(
        request: _Selection,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_media_db_for_user),
    ):
        return context(request.dataset_id, request.device_id, user, service, db, enable=True)

    @router.get("/media/originals")
    async def inventory(
        dataset_id: str,
        device_id: str,
        after: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_media_db_for_user),
    ):
        c = context(dataset_id, device_id, user, service, db)
        await owner.repair_registered_descriptors(db, c["user_id"], dataset_id, device_id, after, limit)
        return owner.inventory(db, c["user_id"], dataset_id, device_id, after=after, limit=limit)

    @router.post("/media/originals/capture")
    async def capture(
        request: _Capture,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_media_db_for_user),
    ):
        uid = user_id(user)
        try:
            return await owner.capture(
                service, db, uid, request.dataset_id, request.device_id, str(request.media_uuid), request.head
            )
        except HTTPException:
            raise
        except (OSError, ValueError, StorageError) as exc:
            raise HTTPException(409, "Library original is unavailable or failed verification.") from exc
        except Exception as exc:
            raise sync_error(exc, user_id=uid, dataset_id=request.dataset_id) from exc

    @router.put("/media/originals/{media_uuid}")
    async def put(
        media_uuid: UUID,
        request: _Write,
        user=Depends(get_request_user),
        service=Depends(get_service),
        db=Depends(get_media_db_for_user),
    ):
        uid = user_id(user)
        if request.record.get("media_uuid") != str(media_uuid):
            raise HTTPException(422, "Library identity mismatch.")
        try:
            return await owner.apply_write(
                service,
                db,
                uid,
                request.dataset_id,
                request.device_id,
                str(request.mutation_id),
                request.record,
                request.expected_head,
                request.upload_id,
            )
        except HTTPException:
            raise
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, "Invalid Library original.") from exc
        except Exception as exc:
            raise sync_error(exc, user_id=uid, dataset_id=request.dataset_id) from exc
