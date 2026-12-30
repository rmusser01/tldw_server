from __future__ import annotations

import json
import secrets
import string
from collections.abc import Awaitable
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from uuid import uuid4

from fastapi import HTTPException, status
from fastapi.responses import JSONResponse
from loguru import logger

from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
    AdminMfaRequirementRequest,
    AdminPasswordResetRequest,
    AdminUserCreateRequest,
    SecurityUnlockRequest,
    UserUpdateRequest,
    unwrap_optional_secret,
)
from tldw_Server_API.app.core.Admin_Webhooks.domain import EventSourceKind
from tldw_Server_API.app.core.Admin_Webhooks.producer import (
    AdminWebhookEventProducer,
    build_admin_webhook_event_producer,
    build_user_deleted_data,
)
from tldw_Server_API.app.core.Audit.unified_audit_service import (
    AuditEventCategory,
    AuditEventType,
)
from tldw_Server_API.app.core.AuthNZ import account_lock, token_blacklist
from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock, write_account_audit
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.email_change import EMAIL_IN_USE, EMAIL_IN_USE_DETAIL
from tldw_Server_API.app.core.AuthNZ.exceptions import (
    DuplicateUserError,
    RegistrationDisabledError,
    RegistrationError,
    UserNotFoundError,
    WeakPasswordError,
)
from tldw_Server_API.app.core.AuthNZ.password_change import user_metadata as _parse_user_metadata
from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.profile_version import (
    ProfileVersionNotFound,
    UserVersionOwnership,
    VersionedUserWriteGateway,
    normalize_profile_version,
)
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_profile
from tldw_Server_API.app.core.AuthNZ.transaction_hooks import defer_until_after_commit
from tldw_Server_API.app.core.DB_Management.user_profile_writes import email_in_use_by_another_user
from tldw_Server_API.app.core.Usage import quota_resolver
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.services import admin_scope_service
from tldw_Server_API.app.services.admin_audit_service import (
    emit_admin_account_audit_event as _emit_admin_account_audit_event,
)
from tldw_Server_API.app.services.admin_data_ops_service import (
    build_users_csv as svc_build_users_csv,
)
from tldw_Server_API.app.services.admin_data_ops_service import (
    build_users_json as svc_build_users_json,
)
from tldw_Server_API.app.services.admin_guardrails_service import step_up_transaction, verify_privileged_action
from tldw_Server_API.app.services.storage_quota_service import (
    STORAGE_QUOTA_KEY,
    with_resolved_storage_quota,
    with_resolved_storage_quotas,
)


def _generate_temporary_password(length: int = 20) -> str:
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*()-_=+"
    while True:
        password = ''.join(secrets.choice(alphabet) for _ in range(length))
        has_upper = any(char.isupper() for char in password)
        has_lower = any(char.islower() for char in password)
        has_digit = any(char.isdigit() for char in password)
        has_symbol = any(char in "!@#$%^&*()-_=+" for char in password)
        if has_upper and has_lower and has_digit and has_symbol:
            return password


async def _sync_system_role_membership(
    db,
    *,
    user_id: int,
    role_name: str,
    is_pg: bool,
) -> None:
    """Replace system-role membership while preserving custom role grants."""
    if is_pg:
        role_row = await db.fetchrow(
            "SELECT id, is_system FROM roles WHERE name = $1",
            role_name,
        )
        if not role_row or not bool(role_row["is_system"]):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unknown role '{role_name}'",
            )
        role_id = int(role_row["id"])
        await db.execute(
            """
            DELETE FROM user_roles AS ur
            USING roles AS r
            WHERE ur.role_id = r.id
              AND ur.user_id = $1
              AND r.is_system = TRUE
              AND ur.role_id <> $2
            """,
            user_id,
            role_id,
        )
        await db.execute(
            """
            INSERT INTO user_roles (user_id, role_id)
            VALUES ($1, $2)
            ON CONFLICT (user_id, role_id)
            DO UPDATE SET expires_at = NULL
            """,
            user_id,
            role_id,
        )
        return

    cursor = await db.execute(
        "SELECT id, is_system FROM roles WHERE name = ?",
        (role_name,),
    )
    role_row = await cursor.fetchone()
    if not role_row or not bool(role_row[1]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown role '{role_name}'",
        )
    role_id = int(role_row[0])
    await db.execute(
        """
        DELETE FROM user_roles
        WHERE user_id = ?
          AND role_id IN (
              SELECT id FROM roles
              WHERE is_system = 1 AND id <> ?
          )
        """,
        (user_id, role_id),
    )
    await db.execute(
        """
        INSERT INTO user_roles (user_id, role_id)
        VALUES (?, ?)
        ON CONFLICT(user_id, role_id) DO UPDATE SET expires_at = NULL
        """,
        (user_id, role_id),
    )


async def _insert_user_deactivation_audit(
    db,
    *,
    is_pg: bool,
    actor_id: int | None,
    target_user_id: int,
    reason: str | None,
    source_request_id: str | None = None,
) -> None:
    """Insert the required account audit in the source mutation transaction."""

    details = json.dumps(
        {
            "actor_id": actor_id,
            "target_user_id": target_user_id,
            "reason": reason,
            **({"request_id": source_request_id} if source_request_id else {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    if is_pg:
        await db.execute(
            """
            INSERT INTO audit_logs (
                user_id, action, resource_type, resource_id, status, details
            ) VALUES ($1, $2, $3, $4, $5, $6)
            """,
            actor_id,
            "admin_user_deactivated",
            "user_account",
            target_user_id,
            "success",
            details,
        )
        return
    await db.execute(
        """
        INSERT INTO audit_logs (
            user_id, action, resource_type, resource_id, status, details
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            actor_id,
            "admin_user_deactivated",
            "user_account",
            target_user_id,
            "success",
            details,
        ),
    )


async def create_user(
    payload: AdminUserCreateRequest,
    principal: AuthPrincipal,
    registration_service,
    *,
    source_request_id: str | None = None,
):
    profile = get_profile()
    if isinstance(profile, str) and profile.strip().lower() in {"local-single-user", "single_user"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User creation is not allowed in local-single-user profile",
        )

    created_by = int(principal.user_id) if principal.user_id is not None else None
    try:
        user_info = await registration_service.register_user(
            username=payload.username,
            email=payload.email,
            password=payload.password,
            created_by=created_by,
            role_override=payload.role,
            is_active_override=payload.is_active,
            is_verified_override=payload.is_verified,
            storage_quota_override=payload.storage_quota_mb,
            source_request_id=source_request_id,
        )
        repo = await AuthnzUsersRepo.from_pool()
        user = await repo.get_user_by_id(int(user_info["user_id"]))
        if not user:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to load created user",
            )
        logger.info("Admin created user {} (id={})", payload.username, user_info["user_id"])
        return await with_resolved_storage_quota(user)
    except DuplicateUserError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="User already exists.") from exc
    except WeakPasswordError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="; ".join(exc.public_requirements) or "Password does not meet requirements.",
        ) from exc
    except RegistrationDisabledError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Registration is currently disabled.",
        ) from exc
    except RegistrationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Registration failed.") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "Failed to create user (principal={}, username={})",
            created_by,
            payload.username,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create user",
        ) from exc


async def list_users(
    principal: AuthPrincipal,
    *,
    page: int,
    limit: int,
    role: str | None,
    admin_capable: bool,
    is_active: bool | None,
    is_verified: bool | None = None,
    mfa_enabled: bool | None = None,
    search: str | None,
    org_id: int | None,
) -> tuple[list[dict[str, Any]], int]:
    try:
        offset = (page - 1) * limit
        repo = await AuthnzUsersRepo.from_pool()
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        users, total = await repo.list_users(
            offset=offset,
            limit=limit,
            role=role,
            admin_capable=admin_capable,
            is_active=is_active,
            is_verified=is_verified,
            mfa_enabled=mfa_enabled,
            search=search,
            org_ids=org_ids,
        )
        # ponytail: up to ~5 resolver queries per user on a cold 60 s cache when quotas are on
        # (free when off); batch by user ids (one user_config_overrides IN-query plus the
        # membership queries) if exports pass a few thousand users
        users = [await with_resolved_storage_quota(u) for u in users]
        return users, total
    except Exception as e:
        logger.error(
            "Failed to list users (principal={}, page={}, limit={}, role={}, org_id={})",
            getattr(principal, "user_id", None),
            page,
            limit,
            role,
            org_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve users",
        ) from e


async def export_users(
    principal: AuthPrincipal,
    *,
    role: str | None,
    is_active: bool | None,
    search: str | None,
    org_id: int | None,
    limit: int,
    offset: int,
    format: str,
) -> tuple[str, str, str]:
    try:
        org_ids = await admin_scope_service.get_admin_org_ids(principal)
        if org_id is not None:
            org_ids = [org_id] if org_ids is None else [org_id] if org_id in org_ids else []
        repo = await AuthnzUsersRepo.from_pool()
        users, total = await repo.list_users(
            offset=offset,
            limit=limit,
            role=role,
            is_active=is_active,
            search=search,
            org_ids=org_ids,
        )
        users = await with_resolved_storage_quotas(users)
        if format == "json":
            content = svc_build_users_json(users, total=total, limit=limit, offset=offset)
            media_type = "application/json"
            default_name = "users.json"
        else:
            content = svc_build_users_csv(users)
            media_type = "text/csv"
            default_name = "users.csv"
        return content, media_type, default_name
    except Exception as exc:
        logger.error("Failed to export users")
        raise HTTPException(status_code=500, detail="Failed to export users") from exc


async def get_user_details(
    principal: AuthPrincipal,
    user_id: int,
) -> dict[str, Any]:
    try:
        try:
            await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=True)
            can_manage = True
        except HTTPException as exc:
            if exc.status_code != status.HTTP_403_FORBIDDEN:
                raise
            await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=False)
            can_manage = False

        repo = await AuthnzUsersRepo.from_pool()
        user = await repo.get_user_by_id(user_id)
        if not user:
            raise UserNotFoundError(f"User {user_id}")

        user_dict: dict[str, Any] = dict(user)
        user_dict.pop("password_hash", None)
        user_dict["can_manage"] = can_manage

        return await with_resolved_storage_quota(user_dict)
    except UserNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found",
        ) from err
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get user")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve user details",
        ) from e


async def update_user(
    principal: AuthPrincipal,
    user_id: int,
    request: UserUpdateRequest,
    db,
    password_service,
    *,
    is_pg_fn: Callable[[], Awaitable[bool]],
) -> dict[str, str] | JSONResponse:
    try:
        await admin_scope_service.enforce_admin_user_scope(
            principal,
            user_id,
            require_hierarchy=True,
        )
        reason: str | None = None
        own_email_change = (
            request.email is not None and principal.user_id is not None and int(principal.user_id) == int(user_id)
        )
        if request.role is not None or request.is_active is not None or own_email_change:
            # must stay first: a refused step-up commits (TASK-16022)
            reason = await verify_privileged_action(
                principal,
                db,
                password_service,
                reason=request.reason,
                admin_password=unwrap_optional_secret(request.admin_password),
                admin_reauth_token=unwrap_optional_secret(request.admin_reauth_token),
            )

        is_pg = await is_pg_fn()
        gateway = VersionedUserWriteGateway("postgres" if is_pg else "sqlite")
        updates = []
        params = []
        param_count = 0
        profile_visible_fields: list[str] = []

        if request.email is not None:
            # PUT /users/me's refusal (TASK-16023), read on the request transaction the write below uses.
            # Returned, not raised, as there: nothing but the step-up's own records was written before it.
            if await email_in_use_by_another_user(db, (request.email,), user_id=user_id, is_postgres=is_pg):
                return JSONResponse(
                    status_code=status.HTTP_409_CONFLICT,
                    content={
                        "error_code": EMAIL_IN_USE,
                        "detail": EMAIL_IN_USE_DETAIL,
                        "errors": [{"key": "email", "message": EMAIL_IN_USE}],
                    },
                )
            param_count += 1
            updates.append(f"email = ${param_count}" if is_pg else "email = ?")
            params.append(request.email)
            profile_visible_fields.append("email")

        if request.role is not None:
            param_count += 1
            updates.append(f"role = ${param_count}" if is_pg else "role = ?")
            params.append(request.role)
            profile_visible_fields.append("role")
            if request.role != "admin":
                updates.append("is_superuser = FALSE" if is_pg else "is_superuser = 0")
                profile_visible_fields.append("is_superuser")

        if request.is_active is not None:
            param_count += 1
            updates.append(f"is_active = ${param_count}" if is_pg else "is_active = ?")
            params.append(request.is_active)
            profile_visible_fields.append("is_active")

        if request.is_verified is not None:
            param_count += 1
            updates.append(f"is_verified = ${param_count}" if is_pg else "is_verified = ?")
            params.append(request.is_verified)
            profile_visible_fields.append("is_verified")

        quota_requested = "storage_quota_mb" in request.model_fields_set

        if not updates and not quota_requested:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No fields to update",
            )

        compound_floor = None
        if request.role is not None:
            compound_floor = await gateway.capture_floor(
                db,
                user_id=user_id,
            )
            await _sync_system_role_membership(
                db,
                user_id=user_id,
                role_name=request.role,
                is_pg=is_pg,
            )

        if updates:
            param_count += 1
            if is_pg:
                updates.append("updated_at = CURRENT_TIMESTAMP")
                params.append(user_id)
                set_clause = ", ".join(updates)
                update_user_sql_template = "UPDATE users SET {set_clause} WHERE id = ${param_count}"
                query = update_user_sql_template.format_map(locals())  # nosec B608
            else:
                updates.append("updated_at = datetime('now')")
                params.append(user_id)
                set_clause = ", ".join(updates)
                update_user_sql_template = "UPDATE users SET {set_clause} WHERE id = ?"
                query = update_user_sql_template.format_map(locals())  # nosec B608

            ownership = (
                UserVersionOwnership.CALLER_OWNS_ANCHOR
                if compound_floor is not None
                else UserVersionOwnership.GATEWAY_OWNS_ANCHOR
            )
            write_result = await gateway.execute_update(
                db,
                user_id=user_id,
                profile_visible_fields=tuple(profile_visible_fields),
                statement=query,
                parameters=tuple(params),
                ownership=ownership,
            )
            if compound_floor is not None:
                await gateway.final_touch(
                    db,
                    user_id=user_id,
                    version_floor=max(compound_floor, write_result.version_floor),
                )

        if quota_requested:
            overrides = UserProfileOverridesRepo(await get_db_pool())
            await overrides.ensure_tables(db_conn=db)
            if request.storage_quota_mb is None:
                quota_floor = await gateway.capture_floor(db, user_id=int(user_id))
                await overrides.delete_override(user_id=int(user_id), key=STORAGE_QUOTA_KEY, db_conn=db)
                await gateway.final_touch(db, user_id=int(user_id), version_floor=quota_floor)
            else:
                await overrides.upsert_override(
                    user_id=int(user_id),
                    key=STORAGE_QUOTA_KEY,
                    value=int(request.storage_quota_mb),
                    updated_by=int(principal.user_id) if principal.user_id is not None else None,
                    db_conn=db,
                )
            quota_resolver.invalidate_user(int(user_id))

        if reason is not None or quota_requested:
            metadata: dict[str, Any] = {} if reason is None else {"reason": reason}
            if request.role is not None:
                metadata["role"] = request.role
            if request.is_active is not None:
                metadata["is_active"] = request.is_active
            if quota_requested:
                metadata["storage_quota_mb"] = request.storage_quota_mb
            await _emit_admin_account_audit_event(
                actor_id=principal.user_id,
                target_user_id=user_id,
                event_type=AuditEventType.USER_UPDATED,
                category=AuditEventCategory.AUTHORIZATION,
                resource_type="user_account",
                resource_id=str(user_id),
                action="admin.user.update",
                metadata=metadata,
            )

        logger.info(f"Admin updated user {user_id}")

        return {"message": f"User {user_id} updated successfully"}

    except (ProfileVersionNotFound, UserNotFoundError) as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found",
        ) from err
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to update user")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update user",
        ) from e


async def security_unlock(
    principal: AuthPrincipal,
    user_id: int,
    request: SecurityUnlockRequest,
    password_service,
) -> dict[str, bool]:
    """Unlock an account its owner locked; ``unlocked`` is False when it was not locked.

    No write transaction may be open while ``clear_lock`` runs (SQLite would wait out its busy timeout), so the
    step-up check runs in its own short transaction, committed before ``clear_lock``.
    """
    await admin_scope_service.enforce_admin_user_scope(principal, user_id, require_hierarchy=True)
    async with step_up_transaction(await get_db_pool()) as conn:
        reason = await verify_privileged_action(
            principal,
            conn,
            password_service,
            reason=request.reason,
            admin_password=unwrap_optional_secret(request.admin_password),
            admin_reauth_token=unwrap_optional_secret(request.admin_reauth_token),
        )
    unlocked_at = await clear_lock(user_id)
    if unlocked_at is None:
        return {"unlocked": False}
    await write_account_audit(AuditEventType.AUTH_ACCOUNT_UNLOCKED, user_id=user_id, metadata={"via": "admin"})
    await _emit_admin_account_audit_event(
        actor_id=principal.user_id,
        target_user_id=user_id,
        event_type=AuditEventType.AUTH_ACCOUNT_UNLOCKED,
        category=AuditEventCategory.AUTHORIZATION,
        resource_type="user_account",
        resource_id=str(user_id),
        action="admin.user.security_unlock",
        metadata={"reason": reason},
    )
    logger.info("Admin unlocked account user_id={}", user_id)
    return {"unlocked": True}


async def reset_user_password(
    principal: AuthPrincipal,
    user_id: int,
    request: AdminPasswordResetRequest,
    db,
    password_service,
    *,
    is_pg_fn: Callable[[], Awaitable[bool]],
) -> dict[str, Any]:
    try:
        await admin_scope_service.enforce_admin_user_scope(
            principal,
            user_id,
            require_hierarchy=True,
        )
        # must stay first: a refused step-up commits (TASK-16022)
        reason = await verify_privileged_action(
            principal,
            db,
            password_service,
            reason=request.reason,
            admin_password=unwrap_optional_secret(request.admin_password),
            admin_reauth_token=unwrap_optional_secret(request.admin_reauth_token),
        )

        temporary_password = request.temporary_password
        password_hash = hash_password(temporary_password)
        force_password_change = bool(request.force_password_change)

        is_pg = await is_pg_fn()
        if is_pg:
            row = await db.fetchrow(
                "SELECT metadata FROM public.users WHERE id = $1 FOR NO KEY UPDATE",
                user_id,
            )
            if not row:
                raise UserNotFoundError(f"User {user_id}")
            existing_metadata = _parse_user_metadata(row.get("metadata"))
        else:
            cursor = await db.execute("SELECT metadata FROM users WHERE id = ?", (user_id,))
            row = await cursor.fetchone()
            if not row:
                raise UserNotFoundError(f"User {user_id}")
            if isinstance(row, (tuple, list)):
                metadata_raw = row[0] if row else None
            elif hasattr(row, "keys"):
                metadata_raw = dict(row).get("metadata")
            else:
                metadata_raw = None
            existing_metadata = _parse_user_metadata(metadata_raw)

        if not await password_service.check_password_history(user_id, temporary_password, db, is_postgres=is_pg):
            raise HTTPException(status_code=400, detail="Choose a password different from recent passwords")
        existing_metadata["force_password_change"] = force_password_change
        now = datetime.now(timezone.utc)
        existing_metadata["password_reset_at"] = now.isoformat()
        # Whole-second issue times before this change include pending MFA challenges.
        valid_after = now.replace(microsecond=0) + timedelta(seconds=1)
        metadata_json = json.dumps(existing_metadata)

        if is_pg:
            update_result = await db.execute(
                """
                UPDATE public.users
                SET password_hash = $1,
                    metadata = $2::jsonb,
                    credentials_valid_after = $4, updated_at = CURRENT_TIMESTAMP
                WHERE id = $3
                """,
                password_hash,
                metadata_json,
                user_id,
                valid_after,
            )
            if type(update_result) is not str or update_result != "UPDATE 1":
                raise UserNotFoundError(f"User {user_id}")
        else:
            cursor = await db.execute(
                """
                UPDATE users
                SET password_hash = ?,
                    metadata = ?, credentials_valid_after = ?,
                    updated_at = datetime('now')
                WHERE id = ?
                """,
                (password_hash, metadata_json, valid_after.isoformat(), user_id),
            )
            if cursor.rowcount != 1:
                raise UserNotFoundError(f"User {user_id}")

        await token_blacklist.get_token_blacklist().revoke_all_user_tokens(
            user_id, "Admin password reset", revoked_by=principal.user_id, conn=db
        )
        if not defer_until_after_commit(lambda: account_lock._wait_until_begun(valid_after)):
            await account_lock._wait_until_begun(valid_after)

        await password_service.add_to_password_history(user_id, password_hash, db, is_postgres=is_pg)
        await _emit_admin_account_audit_event(
            actor_id=principal.user_id,
            target_user_id=user_id,
            event_type=AuditEventType.USER_PASSWORD_RESET,
            category=AuditEventCategory.AUTHENTICATION,
            resource_type="user_account",
            resource_id=str(user_id),
            action="admin.user.password_reset",
            metadata={
                "reason": reason,
                "force_password_change": force_password_change,
                "credential_provided_by_admin": True,
            },
        )

        logger.info("Admin reset password for user {}", user_id)

        return {
            "user_id": user_id,
            "temporary_password": temporary_password,
            "force_password_change": force_password_change,
            "message": "Password reset successfully",
        }

    except UserNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found",
        ) from err
    except WeakPasswordError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to reset password")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reset password",
        ) from exc


async def set_user_mfa_requirement(
    principal: AuthPrincipal,
    user_id: int,
    request: AdminMfaRequirementRequest,
    db,
    password_service,
    *,
    is_pg_fn: Callable[[], Awaitable[bool]],
) -> dict[str, Any]:
    try:
        await admin_scope_service.enforce_admin_user_scope(
            principal,
            user_id,
            require_hierarchy=True,
        )
        # must stay first: a refused step-up commits (TASK-16022)
        reason = await verify_privileged_action(
            principal,
            db,
            password_service,
            reason=request.reason,
            admin_password=unwrap_optional_secret(request.admin_password),
            admin_reauth_token=unwrap_optional_secret(request.admin_reauth_token),
        )

        require_mfa = bool(request.require_mfa)
        is_pg = await is_pg_fn()
        if is_pg:
            row = await db.fetchrow(
                "SELECT metadata, two_factor_enabled FROM public.users WHERE id = $1 FOR NO KEY UPDATE",
                user_id,
            )
            if not row:
                raise UserNotFoundError(f"User {user_id}")
            existing_metadata = _parse_user_metadata(row.get("metadata"))
        else:
            cursor = await db.execute("SELECT metadata, two_factor_enabled FROM users WHERE id = ?", (user_id,))
            row = await cursor.fetchone()
            if not row:
                raise UserNotFoundError(f"User {user_id}")
            if isinstance(row, (tuple, list)):
                metadata_raw = row[0] if row else None
            elif hasattr(row, "keys"):
                metadata_raw = dict(row).get("metadata")
            else:
                metadata_raw = None
            existing_metadata = _parse_user_metadata(metadata_raw)

        enrolled = bool(row[1] if isinstance(row, (tuple, list)) else row["two_factor_enabled"])
        existing_metadata["require_mfa"] = require_mfa
        existing_metadata["mfa_requirement_updated_at"] = datetime.now(timezone.utc).isoformat()
        metadata_json = json.dumps(existing_metadata)

        if is_pg:
            update_result = await db.execute(
                """
                UPDATE public.users
                SET metadata = $1::jsonb,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = $2
                """,
                metadata_json,
                user_id,
            )
            if type(update_result) is not str or update_result != "UPDATE 1":
                raise UserNotFoundError(f"User {user_id}")
        else:
            await db.execute(
                """
                UPDATE users
                SET metadata = ?,
                    updated_at = datetime('now')
                WHERE id = ?
                """,
                (metadata_json, user_id),
            )

        await _emit_admin_account_audit_event(
            actor_id=principal.user_id,
            target_user_id=user_id,
            event_type=AuditEventType.CONFIG_CHANGED,
            category=AuditEventCategory.SECURITY,
            resource_type="user_mfa",
            resource_id=str(user_id),
            action="admin.user.mfa_requirement.update",
            metadata={
                "reason": reason,
                "require_mfa": require_mfa,
            },
        )

        logger.info("Admin updated MFA requirement for user {} to {}", user_id, require_mfa)

        return {
            "user_id": user_id,
            "require_mfa": require_mfa,
            "mfa_required": require_mfa or enrolled,
            "message": "MFA requirement updated successfully",
        }

    except UserNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found",
        ) from err
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to update MFA requirement")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update MFA requirement",
        ) from exc


async def delete_user(
    principal: AuthPrincipal,
    user_id: int,
    request,
    password_service,
    *,
    db_pool: DatabasePool | None = None,
    webhook_event_producer: AdminWebhookEventProducer | None = None,
    command_id_factory: Callable[[], str] | None = None,
    source_request_id: str | None = None,
) -> dict[str, str]:
    try:
        if principal.user_id is not None and str(user_id) == str(principal.user_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot delete your own account",
            )
        await admin_scope_service.enforce_admin_user_scope(
            principal,
            user_id,
            require_hierarchy=True,
        )
        pool = db_pool or await get_db_pool()
        is_pg = bool(getattr(pool, "pool", None)) or str(
            getattr(pool, "backend", "")
        ).strip().lower() in {"postgres", "postgresql", "pg"}
        event_producer = webhook_event_producer or build_admin_webhook_event_producer(pool)
        event_preparation = await event_producer.begin_capture(
            source_component="admin_users_service",
            source_request_id=source_request_id,
        )
        source_command_id = (
            (command_id_factory or (lambda: str(uuid4())))()
            if event_preparation is not None
            else None
        )
        gateway = VersionedUserWriteGateway("postgres" if is_pg else "sqlite")
        reason: str | None = None
        async with step_up_transaction(pool) as db:
            # must stay first: a refused step-up commits (TASK-16022)
            reason = await verify_privileged_action(
                principal,
                db,
                password_service,
                reason=getattr(request, "reason", None),
                admin_password=unwrap_optional_secret(
                    getattr(request, "admin_password", None)
                ),
                admin_reauth_token=unwrap_optional_secret(
                    getattr(request, "admin_reauth_token", None)
                ),
            )
            if is_pg:
                row = await db.fetchrow(
                    "SELECT is_active, created_at FROM users WHERE id = $1 FOR NO KEY UPDATE",
                    user_id,
                )
            else:
                cursor = await db.execute(
                    "SELECT is_active, created_at FROM users WHERE id = ?",
                    (user_id,),
                )
                row = await cursor.fetchone()
            if row is None:
                raise UserNotFoundError(f"User {user_id}")
            if not bool(row["is_active"] if is_pg else row[0]):
                return {"message": f"User {user_id} has been deactivated"}
            created_at = row["created_at"] if is_pg else row[1]

            await gateway.execute_update(
                db,
                user_id=user_id,
                profile_visible_fields=("is_active",),
                statement=(
                    "UPDATE users SET is_active = FALSE, updated_at = CURRENT_TIMESTAMP "
                    "WHERE id = $1"
                    if is_pg
                    else "UPDATE users SET is_active = 0, updated_at = datetime('now') "
                    "WHERE id = ?"
                ),
                parameters=(user_id,),
            )
            if is_pg:
                updated_row = await db.fetchrow(
                    "SELECT updated_at FROM users WHERE id = $1",
                    user_id,
                )
            else:
                cursor = await db.execute(
                    "SELECT updated_at FROM users WHERE id = ?",
                    (user_id,),
                )
                updated_row = await cursor.fetchone()
            if updated_row is None:
                raise UserNotFoundError(f"User {user_id}")
            if is_pg:
                updated_at = updated_row["updated_at"]
            else:
                updated_at = updated_row[0]
            resource_version = await gateway.capture_floor(
                db,
                user_id=user_id,
                lock_user=False,
            )
            if event_preparation is not None:
                await event_producer.capture_in_transaction(
                    event_preparation,
                    tx=event_producer.bind_transaction(db),
                    event_type="user.deleted",
                    source_kind=EventSourceKind.COMMAND,
                    aggregate_type=None,
                    aggregate_id=None,
                    aggregate_version=None,
                    source_command_id=source_command_id,
                    data=build_user_deleted_data(
                        user_id=user_id,
                        resource_version=resource_version,
                        created_at=normalize_profile_version(
                            created_at,
                            allow_naive=True,
                        ),
                        updated_at=normalize_profile_version(
                            updated_at,
                            allow_naive=True,
                        ),
                    ),
                )
            await _insert_user_deactivation_audit(
                db,
                is_pg=is_pg,
                actor_id=principal.user_id,
                target_user_id=user_id,
                reason=reason,
                source_request_id=source_request_id,
            )
        await _emit_admin_account_audit_event(
            actor_id=principal.user_id,
            target_user_id=user_id,
            event_type=AuditEventType.USER_DEACTIVATED,
            category=AuditEventCategory.AUTHORIZATION,
            resource_type="user_account",
            resource_id=str(user_id),
            action="admin.user.deactivate",
            metadata={"reason": reason},
        )

        logger.info(f"Admin soft-deleted user {user_id}")

        return {"message": f"User {user_id} has been deactivated"}

    except (ProfileVersionNotFound, UserNotFoundError) as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found",
        ) from err
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to delete user")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete user",
        ) from e
