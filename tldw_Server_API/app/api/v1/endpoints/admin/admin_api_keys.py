"""Admin endpoints for managing user API keys and virtual keys."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import date, datetime
from typing import Any

import asyncpg
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from loguru import logger

import tldw_Server_API.app.services.admin_system_ops_service as _admin_system_ops_service
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    get_auth_principal,
    get_db_read_transaction,
    get_db_transaction,
)
from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    ApiKeyUsageSummary,
    ApiKeyUsageTopItem,
    ApiKeyUsageTopResponse,
)
from tldw_Server_API.app.api.v1.schemas.api_key_schemas import (
    APIKeyAuditListResponse,
    APIKeyCreateRequest,
    APIKeyCreateResponse,
    ApiKeyHygieneFilter,
    ApiKeyInventoryPage,
    ApiKeyInventoryStatus,
    ApiKeyInventoryUsage,
    APIKeyMetadata,
    APIKeyRevokeResponse,
    APIKeyRotateRequest,
    APIKeyUpdateRequest,
)
from tldw_Server_API.app.api.v1.schemas.auth_schemas import MessageResponse
from tldw_Server_API.app.api.v1.schemas.org_team_schemas import VirtualKeyCreateRequest
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos import api_key_inventory_repo
from tldw_Server_API.app.services import admin_api_keys_service, admin_scope_service

router = APIRouter()


@router.get("/api-keys/inventory", response_model=ApiKeyInventoryPage)
async def admin_api_key_inventory(
    page: int = Query(1, ge=1), limit: int = Query(20, ge=1, le=100),
    org_id: int | None = Query(None, ge=1), owner_id: int | None = Query(None, ge=1),
    status: ApiKeyInventoryStatus | None = None, q: str | None = Query(None, max_length=256),
    created_before: date | None = None, hygiene: ApiKeyHygieneFilter | None = None,
    include_usage: bool = False,
    principal: AuthPrincipal = Depends(get_auth_principal), db: Any = Depends(get_db_read_transaction),
) -> ApiKeyInventoryPage:
    """Page visible owners' keys and count hygiene across the authorized organization scope."""
    org_ids = await admin_scope_service.get_admin_org_ids(principal, active_only=True, conn=db)
    if org_id is not None:
        org_ids = [org_id] if org_ids is None or org_id in org_ids else []
    is_postgres = await _get_is_pg_fn()()
    result = await api_key_inventory_repo.inventory_page(
        db, is_postgres=is_postgres, org_ids=org_ids, owner_id=owner_id,
        status=status, search=q, created_before=created_before, hygiene=hygiene, page=page, limit=limit,
    )
    if include_usage:
        try:
            usage = await api_key_inventory_repo.page_usage(
                db, is_postgres=is_postgres, key_ids=[row["id"] for row in result["items"]],
            )
            result["usage"] = {str(row["key_id"]): ApiKeyInventoryUsage.model_validate(row) for row in usage}
        except (sqlite3.Error, asyncpg.PostgresError, asyncpg.InterfaceError, ValueError) as exc:
            logger.bind(error_type=type(exc).__name__).warning("API key inventory usage unavailable")
            result["usage"] = None
    return ApiKeyInventoryPage(**result)


@router.get("/users/{user_id}/api-keys", response_model=list[APIKeyMetadata])
async def admin_list_user_api_keys(
    user_id: int,
    principal: AuthPrincipal = Depends(get_auth_principal),
    include_revoked: bool = False,
) -> list[APIKeyMetadata]:
    """List API keys for a specific user (admin)."""
    return await admin_api_keys_service.list_user_api_keys(
        principal,
        user_id,
        include_revoked=include_revoked,
    )


@router.post("/users/{user_id}/api-keys", response_model=APIKeyCreateResponse)
async def admin_create_user_api_key(
    user_id: int,
    request: APIKeyCreateRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> APIKeyCreateResponse:
    """Create a new API key for the given user (admin)."""
    return await admin_api_keys_service.create_user_api_key(
        principal,
        user_id,
        request,
        credential_checked_at=getattr(http_request.state, "credential_checked_at", None),
    )


@router.post("/users/{user_id}/api-keys/{key_id}/rotate", response_model=APIKeyCreateResponse)
async def admin_rotate_user_api_key(
    user_id: int,
    key_id: int,
    request: APIKeyRotateRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> APIKeyCreateResponse:
    """Rotate an API key for the given user and return the new key (admin)."""
    return await admin_api_keys_service.rotate_user_api_key(
        principal,
        user_id,
        key_id,
        request,
        credential_checked_at=getattr(http_request.state, "credential_checked_at", None),
    )


@router.delete("/users/{user_id}/api-keys/{key_id}", response_model=APIKeyRevokeResponse)
async def admin_revoke_user_api_key(
    user_id: int,
    key_id: int,
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> APIKeyRevokeResponse:
    """Revoke an API key for the given user (admin)."""
    return await admin_api_keys_service.revoke_user_api_key(
        principal,
        user_id,
        key_id,
    )


@router.patch("/users/{user_id}/api-keys/{key_id}", response_model=APIKeyMetadata)
async def admin_update_user_api_key(
    user_id: int,
    key_id: int,
    request: APIKeyUpdateRequest,
    principal: AuthPrincipal = Depends(get_auth_principal),
    db: Any = Depends(get_db_transaction),
) -> APIKeyMetadata:
    """Update per-key limits like rate_limit and allowed_ips (admin)."""
    return await admin_api_keys_service.update_user_api_key(
        principal,
        user_id,
        key_id,
        request,
        db,
        is_pg_fn=_get_is_pg_fn(),
    )


@router.post("/users/{user_id}/virtual-keys", response_model=APIKeyCreateResponse)
async def admin_create_virtual_key(
    user_id: int,
    payload: VirtualKeyCreateRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> APIKeyCreateResponse:
    """Create a virtual API key for the given user (admin)."""
    return await admin_api_keys_service.create_virtual_key(
        principal,
        user_id,
        payload,
        credential_checked_at=getattr(http_request.state, "credential_checked_at", None),
    )


def _get_is_pg_fn():
    """Return the backend check function used for Postgres-specific logic."""
    from tldw_Server_API.app.api.v1.endpoints import admin as admin_mod

    return admin_mod._is_postgres_backend


@router.get("/users/{user_id}/virtual-keys", response_model=list[APIKeyMetadata])
async def admin_list_virtual_keys(
    user_id: int,
    principal: AuthPrincipal = Depends(get_auth_principal),
    db: Any = Depends(get_db_transaction),
    name: str | None = Query(None, description="Filter by key name (case-insensitive substring)"),
    status_filter: str | None = Query(None, alias="status", description="Filter by key status"),
    org_id: int | None = Query(None, description="Filter by org_id"),
    team_id: int | None = Query(None, description="Filter by team_id"),
    created_after: datetime | None = Query(None, description="ISO-8601 created_at lower bound (UTC)"),
    created_before: datetime | None = Query(None, description="ISO-8601 created_at upper bound (UTC)"),
) -> list[APIKeyMetadata]:
    """List virtual API keys for a user with optional filters (admin)."""
    return await admin_api_keys_service.list_virtual_keys(
        principal,
        user_id,
        db=db,
        name=name,
        status_filter=status_filter,
        org_id=org_id,
        team_id=team_id,
        created_after=created_after,
        created_before=created_before,
        is_pg_fn=_get_is_pg_fn(),
    )


@router.get("/api-keys/usage/top", response_model=ApiKeyUsageTopResponse)
async def admin_get_top_api_key_usage(
    limit: int = Query(10, ge=1, le=100, description="Max keys to return"),
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> ApiKeyUsageTopResponse:
    """Return top API keys ranked by total token consumption (admin)."""
    admin_scope_service.require_platform_admin(principal)
    items_raw = await asyncio.to_thread(_admin_system_ops_service.list_api_key_usage, limit=limit)
    items = [
        ApiKeyUsageTopItem(
            key_id=str(item.get("key_id", "")),
            request_count=int(item.get("request_count", 0)),
            total_tokens=int(item.get("total_tokens", 0)),
            estimated_cost_usd=float(item.get("estimated_cost_usd", 0.0)),
            last_used_at=item.get("last_used_at"),
        )
        for item in items_raw
    ]
    return ApiKeyUsageTopResponse(items=items)


@router.get(
    "/api-keys/{key_id}/usage", response_model=ApiKeyUsageSummary,
    responses={404: {"description": "No visible key uniquely matches this identifier."}},
)
async def admin_get_api_key_usage(
    key_id: str,
    principal: AuthPrincipal = Depends(get_auth_principal),
    db: Any = Depends(get_db_read_transaction),
) -> ApiKeyUsageSummary:
    """Return attribution for a registered key in the operator's readable scope."""
    visible = await api_key_inventory_repo.can_read_key_usage(
        db, is_postgres=await _get_is_pg_fn()(), key_id=key_id, actor_user_id=principal.user_id,
        platform_admin=admin_scope_service.is_platform_admin(principal),
    )
    if not visible:
        raise HTTPException(status_code=404, detail="API key not found")
    data = await asyncio.to_thread(_admin_system_ops_service.get_api_key_usage, key_id)
    return ApiKeyUsageSummary(**data)


@router.delete("/users/{user_id}/virtual-keys/{key_id}", response_model=MessageResponse)
async def admin_delete_virtual_key(
    user_id: int,
    key_id: int,
    principal: AuthPrincipal = Depends(get_auth_principal),
) -> MessageResponse:
    """Delete (revoke) a virtual API key for the given user (admin)."""
    await admin_api_keys_service.revoke_user_api_key(principal, user_id, key_id, virtual_only=True)
    return MessageResponse(message=f"Virtual key {key_id} revoked")


@router.get("/api-keys/{key_id}/audit-log", response_model=APIKeyAuditListResponse)
async def admin_get_api_key_audit_log(
    key_id: int,
    principal: AuthPrincipal = Depends(get_auth_principal),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Any = Depends(get_db_transaction),
) -> APIKeyAuditListResponse:
    """Return audit log entries for a specific API key (admin)."""
    return await admin_api_keys_service.get_api_key_audit_log(
        principal,
        key_id,
        limit=limit,
        offset=offset,
        db=db,
        is_pg_fn=_get_is_pg_fn(),
    )
