from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from loguru import logger
from pydantic import BaseModel, Field

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    check_rate_limit,
    get_auth_principal,
)
from tldw_Server_API.app.api.v1.endpoints.users import (
    _USERS_AUDIT_EXCEPTIONS,
    _emit_user_profile_audit_event,
    _notify_email_change,
    _require_principal_active_verified,
)
from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import (
    UserProfileUpdateRequest,
)
from tldw_Server_API.app.core.AuthNZ.account_lock_errors import AccountSecurityLockedError
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.profile_version import normalize_profile_version
from tldw_Server_API.app.core.UserProfiles.pipeline.command_service import ProfileCommandService
from tldw_Server_API.app.core.UserProfiles.pipeline.composition import get_initialized_profile_service
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileUpdateCommand
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode
from tldw_Server_API.app.core.UserProfiles.response_mappers import map_v2_self_update

router = APIRouter()


class UserProfileV2UpdateResponse(BaseModel):
    profile_version: datetime = Field(..., description="Profile version timestamp")
    applied: list[str] = Field(default_factory=list)


async def get_profile_command_service(
    db_pool: Any = Depends(get_db_pool),
) -> ProfileCommandService:
    """Read the capability verified by the startup owner; no request bootstrap."""
    return get_initialized_profile_service(db_pool)


@router.patch(
    "/users/me/profile",
    response_model=UserProfileV2UpdateResponse,
    dependencies=[Depends(check_rate_limit)],
)
async def update_current_user_profile_v2(
    payload: UserProfileUpdateRequest,
    http_request: Request,
    principal: AuthPrincipal = Depends(get_auth_principal),
    command_service: ProfileCommandService = Depends(get_profile_command_service),
) -> UserProfileV2UpdateResponse:
    user_context = await _require_principal_active_verified(principal)
    user_id = int(user_context["id"])

    command = ProfileUpdateCommand(
        actor_user_id=user_id,
        target_user_id=user_id,
        updates=tuple((entry.key, entry.value) for entry in payload.updates),
        roles=("user",),
        dry_run=payload.dry_run,
        current_password=payload.current_password.get_secret_value() if payload.current_password else None,
        expected_version=(
            normalize_profile_version(payload.profile_version, allow_naive=True)
            if payload.profile_version is not None
            else None
        ),
    )
    command_result = await command_service.apply(command)
    if command_result.failure_code is ProfileFailureCode.ACCOUNT_LOCKED:
        raise AccountSecurityLockedError()
    result = map_v2_self_update(command_result)
    if result.use_global_error_handler:
        raise RuntimeError("Profile update failed")
    if result.status_code != status.HTTP_200_OK:
        detail = result.detail
        if not isinstance(detail, str) and detail is not None:
            detail = {
                "error_code": detail["error_code"],
                "detail": detail["detail"],
                "errors": [dict(item) for item in detail["errors"]],
            }
        raise HTTPException(
            status_code=result.status_code,
            detail=detail,
            headers={"Retry-After": str(result.retry_after_seconds)}
            if result.retry_after_seconds is not None
            else None,
        )

    if command_result.email_change is not None:
        await _notify_email_change(http_request, user_context, command_result.email_change)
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
