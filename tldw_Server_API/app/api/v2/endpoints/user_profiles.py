from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    check_rate_limit,
    get_auth_principal,
    get_db_transaction,
)
from tldw_Server_API.app.api.v1.endpoints.users import (
    _USERS_AUDIT_EXCEPTIONS,
    _emit_user_profile_audit_event,
    _notify_email_change,
    _requested_email,
    _require_principal_active_verified,
)
from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import (
    UserProfileUpdateRequest,
)
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.UserProfiles.command_service import ProfileCommandService
from tldw_Server_API.app.core.UserProfiles.contracts import (
    ProfileContractMode,
    ProfileUpdateCommand,
)

router = APIRouter()


class UserProfileV2UpdateResponse(BaseModel):
    profile_version: datetime = Field(..., description="Profile version timestamp")
    applied: list[str] = Field(default_factory=list)


async def get_profile_command_service(
    db_pool: Any = Depends(get_db_pool),
) -> ProfileCommandService:
    """Build the profile command service through FastAPI dependency injection."""
    return ProfileCommandService(db_pool=db_pool)


@router.patch(
    "/users/me/profile",
    response_model=UserProfileV2UpdateResponse,
    dependencies=[Depends(check_rate_limit)],
)
async def update_current_user_profile_v2(
    payload: UserProfileUpdateRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(get_auth_principal),
    db: Any = Depends(get_db_transaction),
    command_service: ProfileCommandService = Depends(get_profile_command_service),
) -> UserProfileV2UpdateResponse | JSONResponse:
    user_context = await _require_principal_active_verified(principal, write_conn=db)
    user_id = int(user_context["id"])

    command = ProfileUpdateCommand(
        actor_user_id=user_id,
        target_user_id=user_id,
        updates=tuple((entry.key, entry.value) for entry in payload.updates),
        roles=frozenset({"user"}),
        dry_run=payload.dry_run,
        expected_profile_version=payload.profile_version,
        contract_mode=ProfileContractMode.CLEAN_V2,
        current_password=payload.current_password.get_secret_value() if payload.current_password else None,
    )
    result = await command_service.apply(command, db_conn=db, scope=None)
    if result.status_code != status.HTTP_200_OK:
        detail = {
            "error_code": result.error_code or "profile_update_failed",
            "detail": result.detail or "One or more updates failed validation",
            "errors": [dict(item) for item in result.skipped],
        }
        if result.error_code == "current_password_invalid":
            # The wrong password was counted on this request's connection (TASK-15641). A raise would roll the
            # count back, so this one refusal is returned, with the body the raise below produces. It is made
            # before anything is written; the other refusals can follow a partial write and must roll back.
            return JSONResponse(status_code=result.status_code, content={"detail": detail})
        raise HTTPException(
            status_code=result.status_code,
            detail=detail,
            headers={"Retry-After": str(result.retry_after)} if result.retry_after is not None else None,
        )

    if not payload.dry_run and "identity.email" in result.applied:
        await _notify_email_change(http_request, user_context, _requested_email(payload))
    if not payload.dry_run:
        try:
            await _emit_user_profile_audit_event(
                http_request,
                user_id=user_id,
                update_keys=[entry.key for entry in payload.updates],
                applied_count=len(result.applied),
                skipped_count=0,
                dry_run=False,
            )
        except _USERS_AUDIT_EXCEPTIONS:
            logger.debug("User profile v2 audit emission skipped")

    return UserProfileV2UpdateResponse(
        profile_version=result.profile_version,
        applied=list(result.applied),
    )
