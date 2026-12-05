"""Sync v2 H4 Chat Continuity REST endpoints (F04, F06, F07 / ADR-138)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Sync.v2.chat_h4_continuity import (
    ChatSyncH4Service,
    ConflictAction,
    SyncH4Domain,
    SyncH4Error,
    SyncH4Operation,
)

router = APIRouter(prefix="/sync/v2/chat", tags=["sync-v2-chat-h4"])


def _get_h4_service(chat_db: CharactersRAGDB, user: User) -> ChatSyncH4Service:
    db_dir = Path(str(getattr(chat_db, "db_path", "."))).resolve().parent
    return ChatSyncH4Service(db_dir / "sync_v2_chat_h4.db", chat_db, str(user.id))


class SyncH4ConsentUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_enabled: bool
    detach_dataset_id: str | None = None
    reattach_dataset_id: str | None = None


class SyncH4RegisterDeviceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device_id: str = Field(min_length=1, max_length=256)
    dataset_ids: list[str] | None = None


class SyncH4EnvelopeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_envelope_id: str = Field(min_length=1, max_length=256)
    domain: SyncH4Domain
    object_id: str = Field(min_length=1, max_length=256)
    operation: SyncH4Operation
    base_revision: int | None = Field(default=None, ge=0)
    base_content_hash: str | None = None
    manifest_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class SyncH4PushBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=256)
    device_id: str = Field(min_length=1, max_length=256)
    expected_consent_revision: int = Field(ge=1)
    envelopes: list[SyncH4EnvelopeInput] = Field(default_factory=list)


class SyncH4ManifestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=256)
    expected_consent_revision: int = Field(ge=1)
    manifest_id: str = Field(min_length=1, max_length=256)
    conversation_id: str = Field(min_length=1, max_length=256)
    required_blobs: list[dict[str, Any]] = Field(default_factory=list)
    fork_lineage: dict[str, Any] | None = None
    settings: dict[str, Any] | None = None
    tombstones: list[dict[str, Any]] = Field(default_factory=list)


class SyncH4StageBlobBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=256)
    expected_consent_revision: int = Field(ge=1)
    blob_hash: str = Field(min_length=1, max_length=256)
    content_base64: str | None = None


class SyncH4ResolveConflictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=256)
    expected_consent_revision: int = Field(ge=1)
    action: ConflictAction


@router.get("/consent")
async def get_sync_h4_consent(
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    state = await asyncio.to_thread(svc.get_consent)
    return {
        "consent_revision": state.consent_revision,
        "sync_enabled": state.sync_enabled,
        "detached_epochs": state.detached_epochs,
        "updated_at": state.updated_at,
    }


@router.post("/consent")
async def update_sync_h4_consent(
    body: SyncH4ConsentUpdateBody,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    state = await asyncio.to_thread(
        svc.update_consent,
        sync_enabled=body.sync_enabled,
        detach_dataset_id=body.detach_dataset_id,
        reattach_dataset_id=body.reattach_dataset_id,
    )
    return {
        "consent_revision": state.consent_revision,
        "sync_enabled": state.sync_enabled,
        "detached_epochs": state.detached_epochs,
        "updated_at": state.updated_at,
    }


@router.post("/devices/register")
async def register_sync_h4_device(
    body: SyncH4RegisterDeviceBody,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.register_device,
            device_id=body.device_id,
            dataset_ids=body.dataset_ids,
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/devices/{device_id}/revoke")
async def revoke_sync_h4_device(
    device_id: str,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.revoke_device,
            device_id=device_id,
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/push")
async def push_sync_h4(
    body: SyncH4PushBody,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.push,
            dataset_id=body.dataset_id,
            device_id=body.device_id,
            expected_consent_revision=body.expected_consent_revision,
            envelopes=[env.model_dump() for env in body.envelopes],
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.get("/pull")
async def pull_sync_h4(
    dataset_id: str = Query(..., min_length=1),
    expected_consent_revision: int = Query(..., ge=1),
    after_cursor: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.pull,
            dataset_id=dataset_id,
            expected_consent_revision=expected_consent_revision,
            after_cursor=after_cursor,
            limit=limit,
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/manifests")
async def register_sync_h4_manifest(
    body: SyncH4ManifestBody,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.register_manifest,
            dataset_id=body.dataset_id,
            expected_consent_revision=body.expected_consent_revision,
            manifest_id=body.manifest_id,
            conversation_id=body.conversation_id,
            required_blobs=body.required_blobs,
            fork_lineage=body.fork_lineage,
            settings=body.settings,
            tombstones=body.tombstones,
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/manifests/{manifest_id}/stage-blob")
async def stage_sync_h4_manifest_blob(
    manifest_id: str,
    body: SyncH4StageBlobBody,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.stage_manifest_blob,
            dataset_id=body.dataset_id,
            expected_consent_revision=body.expected_consent_revision,
            manifest_id=manifest_id,
            blob_hash=body.blob_hash,
            content_base64=body.content_base64,
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc


@router.post("/conflicts/{conflict_id}/resolve")
async def resolve_sync_h4_conflict(
    conflict_id: str,
    body: SyncH4ResolveConflictBody,
    current_user: User = Depends(get_request_user),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, Any]:
    svc = _get_h4_service(chat_db, current_user)
    try:
        return await asyncio.to_thread(
            svc.resolve_conflict,
            dataset_id=body.dataset_id,
            expected_consent_revision=body.expected_consent_revision,
            conflict_id=conflict_id,
            action=body.action,
        )
    except SyncH4Error as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.message},
        ) from exc
