"""Authenticated HTTP operations for permanently deleting personal Database Notes."""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Path, Query
from pydantic import BaseModel, ValidationError

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.schemas.notes_purge_models import PurgeAcknowledgment, PurgeCommit, PurgePreview
from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerConflict, LedgerUnavailable
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.notes_purge_receipts import NotesPurgeAuthority, PurgeError
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service


def _response_error(code: str, http: int) -> HTTPException:
    return HTTPException(status_code=http, detail={"error_code": code})


def _validated(model: type[BaseModel], raw: dict[str, Any]) -> dict[str, Any]:
    try:
        value: dict[str, Any] = model.model_validate(raw).model_dump()
        return value
    except ValidationError as error:
        raise _response_error("notes_purge_invalid_request", 422) from error


def install_notes_purge_routes(
    router: APIRouter,
    service_provider: Callable[..., SyncV2Service],
    user_id: Callable[[User], str],
    safe_error: Callable[..., HTTPException],
) -> None:
    """Bind the same identity and Sync service dependencies used by the versioned Sync router."""
    base = "/notes/purges"
    proof_header = Header(None, alias="X-Notes-Replica-Proof")
    proof_header.repr = False

    def call(
        service: SyncV2Service,
        user: User,
        dataset: str | None,
        operation: Callable[[NotesPurgeAuthority], dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            return operation(NotesPurgeAuthority(service, user_id(user), dataset))
        except PurgeError as error:
            raise _response_error(error.code, error.http) from error
        except LedgerConflict as error:
            raise _response_error("sync_idempotency_conflict", 409) from error
        except LedgerUnavailable as error:
            raise safe_error(error, user_id=user_id(user), dataset_id=dataset) from error
        except SyncStoreError as error:
            if str(error) in {
                "notes_purge_scope_unverified",
                "notes_purge_plan_changed",
                "notes_purge_scope_conflict",
                "note_purged",
            }:
                raise _response_error(str(error), 409) from error
            raise safe_error(error, user_id=user_id(user), dataset_id=dataset) from error
        except ValueError as error:
            raise _response_error("notes_purge_invalid_request", 422) from error
        except Exception as error:
            raise safe_error(error, user_id=user_id(user), dataset_id=dataset) from error

    @router.post(base + "/preview", response_model=dict)
    def preview_notes_purge(
        raw: dict[str, Any] = Body(...),
        user: User = Depends(get_request_user),
        service: SyncV2Service = Depends(service_provider),
        proof: str | None = proof_header,
    ) -> dict[str, Any]:
        """Prepare a private, expiring grant after checking the exact Notes heads and their replicas."""
        value = _validated(PurgePreview, raw)
        return call(service, user, value["scope"]["dataset_id"], lambda home: home.preview(value, proof))

    @router.post(base + "/commit", status_code=202, response_model=dict)
    def commit_notes_purge(
        raw: dict[str, Any] = Body(...),
        user: User = Depends(get_request_user),
        service: SyncV2Service = Depends(service_provider),
        proof: str | None = proof_header,
        key: str | None = Header(None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        """Accept the confirmed grant or return the original receipt on an exact retry."""
        value = _validated(PurgeCommit, raw)
        return call(service, user, value["dataset_id"], lambda home: home.commit(value, proof, key))

    @router.get(base + "/barriers", response_model=dict)
    def notes_purge_barriers(
        dataset_id: str = Query(..., min_length=1, max_length=192),
        dataset_generation: str = Query(..., min_length=1, max_length=192),
        device_id: str | None = Query(None, min_length=1, max_length=192),
        after: int = Query(0, ge=0, le=2**63 - 1),
        through: int | None = Query(None, ge=0, le=2**63 - 1),
        limit: int = Query(100, ge=1, le=100),
        proof: str | None = proof_header,
        user: User = Depends(get_request_user),
        service: SyncV2Service = Depends(service_provider),
    ) -> dict[str, Any]:
        """Recover the authority's bounded barrier history and the device's surviving ACK prefix."""
        return call(
            service,
            user,
            dataset_id,
            lambda home: home.feed(dataset_generation, device_id, proof, after=after, through=through, limit=limit),
        )

    @router.post(base + "/{purge_id}/ack", response_model=dict)
    def acknowledge_notes_purge(
        purge_id: Annotated[str, Path(min_length=1, max_length=192)],
        raw: dict[str, Any] = Body(...),
        proof: str | None = proof_header,
        user: User = Depends(get_request_user),
        service: SyncV2Service = Depends(service_provider),
    ) -> dict[str, Any]:
        """Persist this installation's receipt for a completed owner transaction."""
        value = _validated(PurgeAcknowledgment, raw)
        return call(service, user, value["scope"]["dataset_id"], lambda home: home.acknowledge(purge_id, value, proof))

    @router.get(base + "/{purge_id}", response_model=dict)
    def notes_purge_status(
        purge_id: Annotated[str, Path(min_length=1, max_length=192)],
        dataset_id: str | None = Query(None, min_length=1, max_length=192),
        device_id: str | None = Query(None, min_length=1, max_length=192),
        proof: str | None = proof_header,
        user: User = Depends(get_request_user),
        service: SyncV2Service = Depends(service_provider),
    ) -> dict[str, Any]:
        """Read peer progress and backup disclosure for an authenticated permanent deletion."""
        return call(service, user, dataset_id, lambda home: home.status(purge_id, device_id, proof))
