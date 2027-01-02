"""Public ADR-050 H2 Native Chat Fork endpoints (B01-B03 / ADR-138).

Exposes owner-fenced atomic fork capture, commit, burned-receipt recovery,
retained asset context toggling, and temporary-fork root promotion over
``NativeForkStore`` without altering ``ChaChaNotes_DB`` DDL.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
from tldw_Server_API.app.core.Chat.native_fork_projection import (
    AuthorizedNativeOwner,
    capture_native_fork,
    native_fork_request_digest,
)
from tldw_Server_API.app.core.Chat.native_fork_schemas import (
    NativeForkCaptureRequestV1,
    NativeForkRequestV1,
    NativeForkResolveRequestV1,
    NativeScopeV1,
)
from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key
from tldw_Server_API.app.core.DB_Management.chacha.native_fork_store import (
    NativeAttempt,
    NativeForkStoreError,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sync.v2.server_origin import get_active_server_origin_sync_service_for_user

router = APIRouter(prefix="/chat/native-forks", tags=["chat-native-forks"])


class NativeForkExecuteBody(BaseModel):
    """Execute an atomic native fork, optionally marking the branch as temporary."""

    model_config = ConfigDict(extra="forbid")

    request: NativeForkRequestV1
    temporary: bool = False


class NativeForkAssetContextPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context_enabled: bool
    scope_type: str = Field(default="global", pattern=r"^(global|workspace)$")
    workspace_id: str | None = None


class NativeForkPromoteRootBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=200)
    scope_type: str = Field(default="global", pattern=r"^(global|workspace)$")
    workspace_id: str | None = None


def _build_owner(
    request: Request,
    current_user: User,
    db: CharactersRAGDB,
    *,
    scope_type: str = "global",
    workspace_id: str | None = None,
) -> AuthorizedNativeOwner:
    owner_key = native_history_owner_key(request, current_user.id)
    scope = (
        NativeScopeV1(kind="workspace", workspace_id=workspace_id)
        if scope_type == "workspace"
        else NativeScopeV1(kind="global")
    )
    return AuthorizedNativeOwner(
        client_id=db.client_id,
        owner_key=owner_key,
        scope=scope,
    )


def _status_for_store_error(code: str) -> int:
    if code in {"conversation_not_found", "asset_reference_not_found"}:
        return 404
    if code in {"operation_owner_mismatch"}:
        return 403
    if code in {
        "operation_id_conflict",
        "stale_retained_source",
        "stale_attempt",
        "workspace_native_unavailable",
        "reconciliation_required",
        "operation_commit_conflict",
        "not_temporary_fork",
    }:
        return 409
    return 400


def _serialize_operation_result(result: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "state": result.state,
        "child_conversation_id": result.child_conversation_id,
    }
    if result.receipt is not None:
        payload["receipt"] = result.receipt.model_dump(mode="json")
    return payload


@router.get("/capabilities")
async def get_native_fork_capabilities(
    request: Request,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """Advertise ADR-050 H2 public native-fork protocol capabilities for the authenticated owner."""
    try:
        sync_service = await run_in_threadpool(get_active_server_origin_sync_service_for_user, str(current_user.id))
        character_alternatives = sync_service is None
    except Exception as exc:  # noqa: BLE001 - forking does not depend on Sync, so broken Sync must not stop it.
        logger.warning("Sync state is unavailable for fork capabilities ({})", type(exc).__name__)
        character_alternatives = False
    return {
        "protocol": "native_atomic_v1",
        "projection_version": "native-fork-v1",
        "owner_key": native_history_owner_key(request, current_user.id),
        "rich_assets": True,
        "character_snapshot": True,
        "fork_of_fork": True,
        "temporary_fork_promotion": True,
        "supported_fidelities": ["strict", "allow_unavailable"],
        "character_alternatives": character_alternatives,
    }


@router.post("/capture")
async def capture_native_fork_endpoint(
    payload: NativeForkCaptureRequestV1,
    request: Request,
    scope_type: str = Query(default="global", pattern=r"^(global|workspace)$"),
    workspace_id: str | None = Query(default=None),
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Perform a read-only ADR-050 native fork capture over an owned conversation view."""
    owner = _build_owner(
        request,
        current_user,
        db,
        scope_type=scope_type,
        workspace_id=workspace_id,
    )

    def _run() -> dict[str, Any]:
        with db.transaction() as conn:
            db.native_forks.lock_open_workspace(owner, conn=conn)
        capture = capture_native_fork(db, owner, payload)
        return capture.model_dump(mode="json")

    try:
        return await asyncio.to_thread(_run)
    except NativeForkStoreError as exc:
        raise HTTPException(
            status_code=_status_for_store_error(exc.code),
            detail={"code": exc.code},
        ) from exc
    except HistorySelectionError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc


@router.post("")
async def execute_native_fork_endpoint(
    body: NativeForkExecuteBody,
    request: Request,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Atomically reserve, lease, and commit an ADR-050 H2 native fork operation.

    Idempotent on identical ``(operation_id, request_digest)``. Returns 410 Gone if
    the child receipt was already burned after deletion (replay never duplicates).
    """
    fork_req = body.request
    owner = _build_owner(
        request,
        current_user,
        db,
        scope_type=fork_req.scope.kind,
        workspace_id=fork_req.scope.workspace_id,
    )
    if fork_req.owner_key != owner.owner_key:
        raise HTTPException(status_code=403, detail={"code": "operation_owner_mismatch"})
    if native_fork_request_digest(fork_req) != fork_req.request_digest:
        raise HTTPException(status_code=409, detail={"code": "operation_id_conflict"})

    def _run() -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        with db.transaction() as conn:
            reserved = db.native_forks.reserve_operation(
                owner,
                "native_fork_v1",
                fork_req.operation_id,
                fork_req.request_digest,
                fork_req.model_dump(mode="json"),
                conn=conn,
            )
            if reserved.state == "committed":
                return _serialize_operation_result(reserved)
            if reserved.state == "gone":
                raise NativeForkStoreError("operation_child_gone")
            claimed = db.native_forks.claim_attempt(
                owner,
                "native_fork_v1",
                fork_req.operation_id,
                fork_req.request_digest,
                now=now,
                conn=conn,
            )
            if not isinstance(claimed, NativeAttempt):
                if claimed.state == "gone":
                    raise NativeForkStoreError("operation_child_gone")
                return _serialize_operation_result(claimed)
            committed = db.native_forks.commit_rich_fork(
                owner,
                fork_req,
                claimed,
                now=now,
                conn=conn,
                temporary=body.temporary,
            )
            return _serialize_operation_result(committed)

    try:
        return await asyncio.to_thread(_run)
    except NativeForkStoreError as exc:
        if exc.code == "operation_child_gone":
            raise HTTPException(
                status_code=410,
                detail={"code": "child_deleted", "state": "gone"},
            ) from exc
        raise HTTPException(
            status_code=_status_for_store_error(exc.code),
            detail={"code": exc.code},
        ) from exc
    except HistorySelectionError as exc:
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc


@router.post("/{operation_id}/resolve")
async def resolve_native_fork_endpoint(
    operation_id: str,
    payload: NativeForkResolveRequestV1,
    request: Request,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Owner-fenced recovery lookup for an uncertain native fork request."""
    owner = _build_owner(
        request,
        current_user,
        db,
        scope_type=payload.scope.kind,
        workspace_id=payload.scope.workspace_id,
    )
    if payload.owner_key != owner.owner_key:
        raise HTTPException(status_code=403, detail={"code": "operation_owner_mismatch"})

    def _run() -> dict[str, Any]:
        with db.transaction() as conn:
            result = db.native_forks.resolve_operation(
                owner,
                "native_fork_v1",
                operation_id,
                payload.request_digest,
                conn=conn,
            )
            return _serialize_operation_result(result)

    try:
        return await asyncio.to_thread(_run)
    except NativeForkStoreError as exc:
        raise HTTPException(
            status_code=_status_for_store_error(exc.code),
            detail={"code": exc.code},
        ) from exc


@router.patch("/{conversation_id}/assets/{reference_id}")
async def patch_native_fork_asset_context_endpoint(
    conversation_id: str,
    reference_id: str,
    body: NativeForkAssetContextPatch,
    request: Request,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Toggle ``context_enabled`` on a retained asset reference for a forked child."""
    owner = _build_owner(
        request,
        current_user,
        db,
        scope_type=body.scope_type,
        workspace_id=body.workspace_id,
    )

    def _run() -> dict[str, Any]:
        with db.transaction() as conn:
            return db.native_forks.update_asset_context_flag(
                owner,
                conversation_id,
                reference_id,
                context_enabled=body.context_enabled,
                conn=conn,
            )

    try:
        return await asyncio.to_thread(_run)
    except NativeForkStoreError as exc:
        raise HTTPException(
            status_code=_status_for_store_error(exc.code),
            detail={"code": exc.code},
        ) from exc


@router.post("/{conversation_id}/promote-root")
async def promote_temporary_fork_endpoint(
    conversation_id: str,
    body: NativeForkPromoteRootBody,
    request: Request,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    """Promote a temporary forked branch into an explicit durable independent root."""
    owner = _build_owner(
        request,
        current_user,
        db,
        scope_type=body.scope_type,
        workspace_id=body.workspace_id,
    )

    def _run() -> dict[str, Any]:
        with db.transaction() as conn:
            return db.native_forks.promote_temporary_fork(
                owner,
                conversation_id,
                title=body.title,
                conn=conn,
            )

    try:
        return await asyncio.to_thread(_run)
    except NativeForkStoreError as exc:
        raise HTTPException(
            status_code=_status_for_store_error(exc.code),
            detail={"code": exc.code},
        ) from exc
