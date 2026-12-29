"""
Single-update UserProfiles command orchestration.
"""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.AuthNZ import email_change as _email_change
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    MembershipAuthorizationError,
    MembershipPreflightChanged,
    MembershipScopeNotFound,
    MembershipTargetNotFound,
)
from tldw_Server_API.app.core.DB_Management.user_profile_writes import email_in_use_by_another_user
from tldw_Server_API.app.core.UserProfiles.contracts import ProfileUpdateCommand
from tldw_Server_API.app.core.UserProfiles.effects import ProfileEffectDispatcher
from tldw_Server_API.app.core.UserProfiles.error_mapping import (
    classify_legacy_profile_update_skips,
)
from tldw_Server_API.app.core.UserProfiles.planner import ProfileUpdatePlanner
from tldw_Server_API.app.core.UserProfiles.response_mappers import LegacyProfileCommandResult
from tldw_Server_API.app.core.UserProfiles.service import UserProfileService
from tldw_Server_API.app.core.UserProfiles.update_service import (
    ProfileUpdateScope,
    UserProfileUpdateService,
    _is_postgres_backend_for_pool,
)


async def _email_change_refusal(
    command: ProfileUpdateCommand,
    *,
    db_conn: Any,
    is_postgres: bool,
) -> LegacyProfileCommandResult | None:
    """A refusal result for an email change, else None.

    Own change: no or a wrong current password, or a limit (403, or 429 with ``retry_after``), or an address in use
    (409), through ``authorize_own_email_change``. Another user's change: only an address another account holds
    (409, TASK-16023). A route must answer ``current_password_invalid`` with a returned response: the wrong password
    was counted on ``db_conn``, and a raise would roll the count back.
    """
    new_emails = tuple(str(value) for key, value in command.updates if key == "identity.email")
    if not new_emails:
        return None
    try:
        if command.actor_user_id == command.target_user_id:
            await _email_change.authorize_own_email_change(
                db_conn=db_conn,
                is_postgres=is_postgres,
                user_id=command.target_user_id,
                new_emails=new_emails,
                current_password=command.current_password,
            )
        elif await email_in_use_by_another_user(
            db_conn, new_emails, user_id=command.target_user_id, is_postgres=is_postgres
        ):  # an administrator's change of another user: the address in use only (TASK-16023)
            raise _email_change.EmailChangeRefused(
                _email_change.EMAIL_IN_USE, _email_change.EMAIL_IN_USE_DETAIL, status_code=409
            )
    except _email_change.EmailChangeRefused as exc:
        return LegacyProfileCommandResult(
            status_code=exc.status_code,
            error_code=exc.code,
            detail=exc.detail,
            skipped=({"key": "identity.email", "message": exc.code},),
            retry_after=exc.retry_after,
        )
    return None


class ProfileCommandService:
    def __init__(
        self,
        *,
        db_pool: Any,
        profile_service: Any | None = None,
        planner: Any | None = None,
        executor: Any | None = None,
        effects: ProfileEffectDispatcher | None = None,
    ) -> None:
        self._db_pool = db_pool
        self._profile_service = profile_service or UserProfileService(db_pool)
        self._planner = planner or ProfileUpdatePlanner(db_pool)
        self._executor = executor or UserProfileUpdateService(db_pool)
        self._effects = effects or ProfileEffectDispatcher()

    async def apply(
        self,
        command: ProfileUpdateCommand,
        *,
        db_conn: Any,
        scope: ProfileUpdateScope | None,
    ) -> LegacyProfileCommandResult:
        membership_keys = tuple(
            key for key, _value in command.updates if key.startswith("memberships.")
        )
        current_version = None
        if command.expected_profile_version is not None:
            current_version = await self._profile_service.get_profile_version(
                user_id=command.target_user_id,
                db_conn=db_conn,
            )
            if not self._profile_service.versions_match(
                current_version,
                command.expected_profile_version,
            ):
                return LegacyProfileCommandResult(
                    status_code=409,
                    profile_version=current_version,
                    error_code="profile_version_mismatch",
                    detail="profile_version_mismatch",
                    skipped=({"key": "profile_version", "message": "mismatch"},),
                )

        preflight = await self._planner.plan(command, db_conn=db_conn, scope=scope)
        if preflight.skipped:
            mapped = classify_legacy_profile_update_skips(tuple(preflight.skipped))
            if mapped is None:
                raise RuntimeError(
                    "preflight skipped result could not be classified"
                )
            return LegacyProfileCommandResult(
                status_code=mapped.status_code,
                applied=tuple(preflight.applied),
                skipped=tuple(preflight.skipped),
                error_code=mapped.error_code,
                detail=mapped.detail,
            )

        if current_version is None:
            current_version = await self._profile_service.get_profile_version(
                user_id=command.target_user_id,
                db_conn=db_conn,
            )
        if command.dry_run:
            return LegacyProfileCommandResult(
                profile_version=current_version,
                applied=tuple(preflight.applied),
                skipped=(),
            )

        if command.expected_profile_version is not None or membership_keys:
            lock_user_ids = tuple(
                sorted(
                    user_id
                    for user_id in {command.actor_user_id, command.target_user_id}
                    if user_id is not None
                )
            )
            locked_versions = await self._profile_service.lock_profile_users(
                user_ids=lock_user_ids,
                db_conn=db_conn,
            )
            if command.expected_profile_version is not None:
                locked_version = locked_versions[command.target_user_id]
                if not self._profile_service.versions_match(
                    locked_version,
                    command.expected_profile_version,
                ):
                    return LegacyProfileCommandResult(
                        status_code=409,
                        profile_version=locked_version,
                        error_code="profile_version_mismatch",
                        detail="profile_version_mismatch",
                        skipped=({"key": "profile_version", "message": "mismatch"},),
                    )

        refusal = await _email_change_refusal(
            command,
            db_conn=db_conn,
            is_postgres=_is_postgres_backend_for_pool(self._db_pool),
        )
        if refusal is not None:
            return refusal

        executor_kwargs = {
            "user_id": command.target_user_id,
            "updates": command.updates,
            "roles": set(command.roles),
            "dry_run": False,
            "db_conn": db_conn,
            "updated_by": command.actor_user_id,
            "scope": scope,
            "own_email_authorized": True,  # _email_change_refusal passed above
        }
        if membership_keys:
            try:
                result = await self._executor.apply_updates(**executor_kwargs)
            except (
                MembershipAuthorizationError,
                MembershipPreflightChanged,
                MembershipScopeNotFound,
                MembershipTargetNotFound,
            ) as exc:
                if isinstance(exc, MembershipAuthorizationError):
                    status_code = 403
                    error_code = "profile_update_forbidden"
                    detail = "Caller cannot edit one or more fields"
                    message = "forbidden"
                elif isinstance(exc, MembershipPreflightChanged):
                    status_code = 409
                    error_code = "profile_update_conflict"
                    detail = "Membership write conflicted; retry the request"
                    message = "membership_conflict"
                else:
                    status_code = 404
                    error_code = "profile_update_not_found"
                    detail = "Membership scope or target not found"
                    message = "membership_not_found"
                return LegacyProfileCommandResult(
                    status_code=status_code,
                    applied=(),
                    skipped=tuple(
                        {"key": key, "message": message}
                        for key in membership_keys
                    ),
                    error_code=error_code,
                    detail=detail,
                )
        else:
            result = await self._executor.apply_updates(**executor_kwargs)
        current_version = await self._profile_service.get_profile_version(
            user_id=command.target_user_id,
            db_conn=db_conn,
        )
        return LegacyProfileCommandResult(
            profile_version=current_version,
            applied=tuple(result.applied),
            skipped=tuple(result.skipped),
        )
