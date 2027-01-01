"""
Admin user profile orchestration helpers.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from fastapi.responses import JSONResponse
from loguru import logger

from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import (
    UserProfileBatchResponse,
    UserProfileBulkUpdateRequest,
    UserProfileBulkUpdateResponse,
    UserProfileBulkUpdateUserResult,
    UserProfileErrorDetail,
    UserProfileErrorResponse,
    UserProfileResponse,
    UserProfileUpdateEntry,
    UserProfileUpdateError,
    UserProfileUpdateRequest,
    UserProfileUpdateResponse,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_page_pagination_meta
from tldw_Server_API.app.core.AuthNZ.api_key_manager import get_api_key_manager
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionCleanupAfterCommitError, UserNotFoundError
from tldw_Server_API.app.core.AuthNZ.orgs_teams import (
    get_team,
    list_memberships_for_user,
    list_org_memberships_for_user,
    list_team_members,
)
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS, PLATFORM_ADMIN_ROLES
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.rate_limiter import get_rate_limiter
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.transaction_bound_pool import TransactionBoundPool
from tldw_Server_API.app.core.AuthNZ.transaction_policy import (
    get_authnz_transaction_policy,
)
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.Usage.quota_resolver import invalidate_all as invalidate_all_quotas
from tldw_Server_API.app.core.UserProfiles.bulk_command_service import BulkProfileSnapshot, ProfileBulkCommandService
from tldw_Server_API.app.core.UserProfiles.command_service import ProfileCommandService
from tldw_Server_API.app.core.UserProfiles.contracts import (
    ProfileContractMode,
    ProfileReadRequest,
    ProfileUpdateCommand,
)
from tldw_Server_API.app.core.UserProfiles.overrides_repo import (
    OrgProfileOverridesRepo,
    TeamProfileOverridesRepo,
    UserProfileOverridesRepo,
)
from tldw_Server_API.app.core.UserProfiles.query_service import ProfileQueryService
from tldw_Server_API.app.core.UserProfiles.response_mappers import (
    LegacyProfileCommandResult,
)
from tldw_Server_API.app.core.UserProfiles.service import UserProfileService
from tldw_Server_API.app.core.UserProfiles.update_service import (
    AppliedProfileEntry,
    BulkEmailPreview,
    ProfileUpdateScope,
    UserProfileUpdateService,
    _validate_value,
)
from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog
from tldw_Server_API.app.services import admin_scope_service

REQUIRED_ADMIN_RANK = admin_scope_service.REQUIRED_ADMIN_RANK
REQUIRED_TEAM_ADMIN_RANK = admin_scope_service.REQUIRED_TEAM_ADMIN_RANK
# Imported, not restated: see AuthNZ/platform_admin.py for why there is one copy.
_PLATFORM_ADMIN_ROLES = PLATFORM_ADMIN_ROLES
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py


def _role_rank(role: str | None) -> int:
    """Map role strings to numeric rank using the shared hierarchy."""
    return admin_scope_service.role_rank(role)


def _normalized_claim_values(values: list[Any] | tuple[Any, ...] | set[Any] | None) -> set[str]:
    return {
        str(value).strip().lower()
        for value in (values or [])
        if str(value).strip()
    }


def _principal_has_platform_admin_claims(principal: AuthPrincipal) -> bool:
    roles = _normalized_claim_values(principal.roles)
    permissions = _normalized_claim_values(principal.permissions)
    if roles & _PLATFORM_ADMIN_ROLES:
        return True
    return bool(permissions & _ADMIN_CLAIM_PERMISSIONS)


def _derive_profile_update_roles(principal: AuthPrincipal) -> set[str]:
    """Build the role set used for profile update enforcement."""
    roles = {str(role).strip().lower() for role in (principal.roles or []) if role}
    has_platform_admin_claims = _principal_has_platform_admin_claims(principal)
    if has_platform_admin_claims or "admin" in roles:
        roles.add("admin")
        roles.update({"org_admin", "team_admin"})
    if has_platform_admin_claims or admin_scope_service.is_platform_admin(principal):
        roles.add("platform_admin")
    return roles


def _get_bulk_confirm_threshold() -> int:
    """Resolve the bulk update confirmation threshold from env/config."""
    raw_env = os.getenv("BULK_UPDATE_CONFIRM_THRESHOLD")
    if raw_env:
        try:
            return max(1, int(raw_env))
        except Exception:
            return 1000
    try:
        config_parser = load_comprehensive_config()
        for section in ("user_profile", "profile", "admin"):
            if config_parser and config_parser.has_section(section):
                raw_cfg = config_parser.get(section, "bulkUpdateConfirmThreshold", fallback="").strip()
                if raw_cfg:
                    return max(1, int(raw_cfg))
    except Exception as threshold_error:
        logger.bind(error_type=type(threshold_error).__name__).debug(
            "Failed to load bulk-update threshold from config; using default"
        )
    return 1000


def _coerce_bulk_candidate_user_id(user: Any) -> int | None:
    """Return a candidate user id, or None when a malformed repo row should be skipped."""
    try:
        return int(user.get("id"))
    except Exception as user_id_error:
        logger.bind(error_type=type(user_id_error).__name__).debug(
            "Skipping bulk user candidate with invalid id"
        )
        return None


def _profile_error_response(
    *,
    status_code: int,
    error_code: str,
    detail: str,
    errors: list[UserProfileErrorDetail] | None = None,
    retry_after: int | None = None,
) -> JSONResponse:
    """Return a structured profile error response payload; ``retry_after`` sets the Retry-After header."""
    payload = UserProfileErrorResponse(
        error_code=error_code,
        detail=detail,
        errors=errors or [],
    )
    headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
    return JSONResponse(status_code=status_code, content=payload.model_dump(), headers=headers)


def _legacy_profile_command_response(
    result: LegacyProfileCommandResult,
) -> UserProfileUpdateResponse | JSONResponse:
    if result.status_code != status.HTTP_200_OK:
        return _profile_error_response(
            status_code=result.status_code,
            error_code=result.error_code or "profile_update_invalid",
            detail=result.detail or "One or more updates failed validation",
            errors=[UserProfileErrorDetail(**item) for item in result.skipped],
            retry_after=result.retry_after,
        )
    return UserProfileUpdateResponse(
        profile_version=result.profile_version,
        applied=list(result.applied),
        skipped=[UserProfileUpdateError(**item) for item in result.skipped],
    )


async def _build_bulk_update_before_values(
    *,
    user_id: int,
    updates: list[UserProfileUpdateEntry],
    db: TransactionBoundPool,
) -> BulkProfileSnapshot:
    """Read direct values and initial inheritance sources before the user is changed."""
    keys = {entry.key for entry in updates}
    profile = UserProfileService(db)
    snapshot = BulkProfileSnapshot()
    if any(key.startswith("identity.") for key in keys):
        user = await AuthnzUsersRepo(db).get_user_by_id(user_id)
        if user:
            identity = profile._build_identity(user)
            if "identity.is_locked" in keys:
                until = await AuthnzRateLimitsRepo(db).get_active_lockout(
                    identifier=user["username"],
                    now=datetime.now(timezone.utc),
                    prune_expired=False,
                )
                identity["is_locked"] = until is not None
            snapshot.direct.update({f"identity.{key}": value for key, value in identity.items()})
    config_keys = {key for key in keys if key.startswith(("limits.", "preferences."))}
    if config_keys:
        snapshot.defaults = {
            entry.key: entry.default for entry in load_user_profile_catalog().entries if entry.key in config_keys
        }
        users = UserProfileOverridesRepo(db)
        await users.ensure_tables()
        snapshot.direct.update(
            {
                row["key"]: row["value"]
                for row in await users.list_overrides_for_user(user_id)
                if row["key"] in config_keys and row.get("value") is not None
            }
        )
        org_ids, team_ids = await profile._get_membership_ids(user_id)
        snapshot.active_team_ids = set(team_ids)
        if org_ids:
            orgs = OrgProfileOverridesRepo(db)
            await orgs.ensure_tables()
            snapshot.org_rows = await orgs.list_overrides_for_orgs(org_ids)
    return snapshot


async def _load_bulk_team_overrides(
    db: TransactionBoundPool,
    user_id: int,
    snapshot: BulkProfileSnapshot,
    entries: list[AppliedProfileEntry],
) -> None:
    """Load policies for initial and newly eligible teams before replaying the receipt."""
    if not any(entry.key.startswith(("limits.", "preferences.")) for entry in entries):
        return
    added_teams = {
        entry.value["team_id"]
        for entry in entries
        if entry.key == "memberships.teams.member"
        and entry.value["action"] == "add"
        and not entry.membership_before["member"]
    }
    snapshot.eligible_team_ids = snapshot.active_team_ids.copy()
    groups = AuthnzOrgsTeamsRepo(db)
    snapshot.eligible_team_ids.update(
        await groups.eligible_profile_override_team_ids(user_id, sorted(added_teams - snapshot.active_team_ids))
    )
    if snapshot.eligible_team_ids:
        teams = TeamProfileOverridesRepo(db)
        await teams.ensure_tables()
        snapshot.team_rows = await teams.list_overrides_for_teams(sorted(snapshot.eligible_team_ids))


def _parse_user_id_list(raw: str | None) -> list[int] | None:
    """Parse a comma-separated list of user IDs."""
    if raw is None:
        return None
    values: list[int] = []
    for part in str(raw).split(","):
        piece = part.strip()
        if not piece:
            continue
        try:
            values.append(int(piece))
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="invalid_user_ids",
            ) from exc
    return values or None


class _ProfileAdminScope:
    """Resolved admin scope for profile batch operations."""

    def __init__(
        self,
        *,
        org_admin_ids: set[int] | None,
        team_admin_ids: set[int],
        team_admin_org_ids: set[int],
        team_admin_org_map: dict[int, int],
    ) -> None:
        self.org_admin_ids = org_admin_ids
        self.team_admin_ids = team_admin_ids
        self.team_admin_org_ids = team_admin_org_ids
        self.team_admin_org_map = team_admin_org_map

    @property
    def is_platform_admin(self) -> bool:
        return self.org_admin_ids is None


async def _get_profile_admin_scope(principal: AuthPrincipal) -> _ProfileAdminScope:
    """Resolve the principal's organization/team admin scope."""
    # is_platform_admin() already grants single-user principals outside enterprise
    # mode; checking is_single_user_principal() here too would bypass its
    # enterprise-mode denial.
    if admin_scope_service.is_platform_admin(principal):
        return _ProfileAdminScope(
            org_admin_ids=None,
            team_admin_ids=set(),
            team_admin_org_ids=set(),
            team_admin_org_map={},
        )
    if principal.user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to manage users",
        )
    org_memberships = await list_org_memberships_for_user(principal.user_id)
    org_admin_ids = {
        int(m["org_id"])
        for m in org_memberships
        if m.get("org_id") is not None
        and (m.get("status") is None or str(m.get("status")).lower() == "active")
        and _role_rank(m.get("role")) >= REQUIRED_ADMIN_RANK
    }

    team_memberships = await list_memberships_for_user(principal.user_id)
    team_admin_ids: set[int] = set()
    team_admin_org_ids: set[int] = set()
    team_admin_org_map: dict[int, int] = {}
    for membership in team_memberships:
        team_id = membership.get("team_id")
        org_id = membership.get("org_id")
        if team_id is None or org_id is None:
            continue
        status_val = membership.get("status")
        if status_val is not None and str(status_val).lower() != "active":
            continue
        if _role_rank(membership.get("role")) < REQUIRED_TEAM_ADMIN_RANK:
            continue
        team_id_int = int(team_id)
        org_id_int = int(org_id)
        team_admin_ids.add(team_id_int)
        team_admin_org_ids.add(org_id_int)
        team_admin_org_map[team_id_int] = org_id_int

    if not org_admin_ids and not team_admin_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to manage users",
        )

    return _ProfileAdminScope(
        org_admin_ids=org_admin_ids,
        team_admin_ids=team_admin_ids,
        team_admin_org_ids=team_admin_org_ids,
        team_admin_org_map=team_admin_org_map,
    )


async def _load_team_user_ids(team_ids: set[int]) -> set[int]:
    """Collect active user IDs from the specified teams."""
    user_ids: set[int] = set()
    for team_id in team_ids:
        members = await list_team_members(int(team_id))
        for member in members:
            if member.get("user_id") is None:
                continue
            status_val = member.get("status")
            if status_val is not None and str(status_val).lower() != "active":
                continue
            user_ids.add(int(member["user_id"]))
    return user_ids


async def _load_bulk_user_candidates(
    *,
    principal: AuthPrincipal,
    org_id: int | None,
    team_id: int | None,
    role: str | None,
    is_active: bool | None,
    search: str | None,
    user_ids: list[int] | None,
) -> list[int]:
    """Resolve target user IDs for batch profile operations."""
    scope = await _get_profile_admin_scope(principal)
    org_ids: list[int] | None = None
    team_user_ids: set[int] | None = None
    restrict_to_team_scope = False

    if org_id is not None:
        if not scope.is_platform_admin:
            if org_id not in scope.org_admin_ids and org_id not in scope.team_admin_org_ids:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Not authorized to access this organization",
                )
        org_ids = [org_id]
        if not scope.is_platform_admin and org_id not in scope.org_admin_ids:
            restrict_to_team_scope = True

    if team_id is not None:
        team = await get_team(team_id)
        if not team:
            raise HTTPException(status_code=404, detail="team_not_found")
        team_org_id = int(team.get("org_id"))
        if org_id is not None and team_org_id != int(org_id):
            return []
        if not scope.is_platform_admin:
            if team_id not in scope.team_admin_ids and team_org_id not in scope.org_admin_ids:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Not authorized to access this team",
                )
        if org_ids is None:
            org_ids = [team_org_id]
        elif team_org_id not in org_ids:
            return []

    if user_ids == []:
        return []

    if team_id is not None:
        team_user_ids = await _load_team_user_ids({int(team_id)})

    if not scope.is_platform_admin and org_ids is None:
        if scope.org_admin_ids:
            org_ids = sorted(scope.org_admin_ids)
        elif scope.team_admin_org_ids:
            org_ids = sorted(scope.team_admin_org_ids)
            restrict_to_team_scope = True

    if restrict_to_team_scope and team_user_ids is None:
        allowed_team_ids = set(scope.team_admin_ids)
        if org_id is not None:
            allowed_team_ids = {
                team_id for team_id, team_org in scope.team_admin_org_map.items()
                if team_org == int(org_id)
            }
        if not allowed_team_ids:
            return []
        team_user_ids = await _load_team_user_ids(allowed_team_ids)
        if not team_user_ids:
            return []

    repo = await AuthnzUsersRepo.from_pool()
    target_ids: set[int] = set()
    offset = 0
    limit = 500
    while True:
        users, total = await repo.list_users(
            offset=offset,
            limit=limit,
            role=role,
            is_active=is_active,
            search=search,
            org_ids=org_ids,
        )
        for user in users:
            user_id = _coerce_bulk_candidate_user_id(user)
            if user_id is None:
                continue
            target_ids.add(user_id)
        offset += limit
        if len(target_ids) >= total:
            break

    if user_ids is not None:
        target_ids &= {int(uid) for uid in user_ids}
    if team_user_ids is not None:
        target_ids &= team_user_ids

    return sorted(target_ids)


async def list_user_profiles(
    *,
    principal: AuthPrincipal,
    sections: str | None,
    include_sources: bool,
    include_raw: bool,
    mask_secrets: bool,
    user_ids: str | None,
    org_id: int | None,
    team_id: int | None,
    role: str | None,
    is_active: bool | None,
    search: str | None,
    page: int,
    limit: int,
    session_manager,
) -> tuple[UserProfileBatchResponse, dict[str, Any]]:
    """Return a batch of user profiles within admin scope."""
    batch_start = time.perf_counter()
    user_id_list = _parse_user_id_list(user_ids)
    target_ids = await _load_bulk_user_candidates(
        principal=principal,
        org_id=org_id,
        team_id=team_id,
        role=role,
        is_active=is_active,
        search=search,
        user_ids=user_id_list,
    )
    total = len(target_ids)
    offset = (page - 1) * limit
    page_ids = target_ids[offset : offset + limit]

    db_pool = await get_db_pool()
    service = UserProfileService(db_pool)
    query_service = ProfileQueryService(service)
    requested = service.parse_sections(sections)
    if requested is None:
        requested = {"identity", "memberships", "quotas"}
    api_mgr = await get_api_key_manager()

    repo = await AuthnzUsersRepo.from_pool()
    profiles: list[UserProfileResponse] = []
    for user_id in page_ids:
        user = await repo.get_user_by_id(int(user_id))
        if not user:
            continue
        user_dict: dict[str, Any] = dict(user)
        user_dict.pop("password_hash", None)

        security: dict[str, Any] | None = None
        if "security" in requested:
            security = await service.build_security(
                user_id=int(user_id),
                session_manager=session_manager,
                api_key_manager=api_mgr,
            )

        profile = await query_service.build(
            ProfileReadRequest(
                actor_user_id=principal.user_id,
                target_user_id=int(user_id),
                sections=frozenset(requested) if requested is not None else None,
                include_sources=include_sources,
                include_raw=include_raw,
                mask_secrets=mask_secrets,
                contract_mode=ProfileContractMode.LEGACY_V1,
            ),
            user=user_dict,
            security=security,
            metrics_scope="batch",
        )
        profiles.append(UserProfileResponse(**profile))

    pages = (total + limit - 1) // limit if limit else 0
    response = UserProfileBatchResponse(
        profiles=profiles,
        total=total,
        page=page,
        limit=limit,
        pages=pages,
        pagination=build_page_pagination_meta(
            page=page,
            per_page=limit,
            total=total,
            total_pages=pages,
        ),
    )

    try:
        registry = service._get_metrics_registry()
        if registry:
            page_size = len(page_ids)
            latency_ms = (time.perf_counter() - batch_start) * 1000.0
            registry.observe(
                "profile_batch_latency_ms",
                latency_ms,
                labels={"page_size": str(page_size)},
            )
            threshold_ms = UserProfileService.batch_sla_threshold_ms(max(1, page_size))
            if latency_ms > threshold_ms:
                registry.increment(
                    "profile_batch_sla_breach_total",
                    1,
                    labels={"page_size": str(page_size)},
                )
                logger.warning(
                    "Profile batch SLA exceeded: {:.2f}ms for page_size={} (threshold {}ms)",
                    latency_ms,
                    page_size,
                    threshold_ms,
                )
            timeout_ms = UserProfileService.batch_timeout_ms()
            if latency_ms > timeout_ms:
                registry.increment(
                    "profile_batch_timeout_total",
                    1,
                    labels={"page_size": str(page_size)},
                )
                logger.warning(
                    "Profile batch timeout threshold exceeded: {:.2f}ms for page_size={} (timeout {}ms)",
                    latency_ms,
                    page_size,
                    timeout_ms,
                )
    except Exception as telemetry_error:
        logger.bind(error_type=type(telemetry_error).__name__).debug(
            "Bulk profile update telemetry failed; continuing"
        )

    audit_metadata = {
        "filters": {
            "user_ids_count": len(user_id_list or []),
            "org_id": org_id,
            "team_id": team_id,
            "role": role,
            "is_active": is_active,
            "search": search,
        },
        "page": page,
        "limit": limit,
        "total": total,
        "sections": sorted(requested or []),
        "include_sources": include_sources,
        "include_raw": include_raw,
        "mask_secrets": mask_secrets,
    }
    audit_info = {
        "event_type": "data.read",
        "category": "data_access",
        "resource_type": "user_profile",
        "resource_id": None,
        "action": "user_profile.batch_read",
        "metadata": audit_metadata,
    }
    return response, audit_info


async def get_user_profile(
    *,
    user_id: int,
    principal: AuthPrincipal,
    sections: str | None,
    include_sources: bool,
    include_raw: bool,
    mask_secrets: bool,
    session_manager,
) -> tuple[UserProfileResponse, dict[str, Any]]:
    """Return a single user profile within admin scope."""
    try:
        await admin_scope_service.enforce_admin_user_scope(
            principal,
            user_id,
            require_hierarchy=False,
        )

        repo = await AuthnzUsersRepo.from_pool()
        user = await repo.get_user_by_id(user_id)
        if not user:
            raise UserNotFoundError(f"User {user_id}")

        user_dict: dict[str, Any] = dict(user)
        user_dict.pop("password_hash", None)

        db_pool = await get_db_pool()
        service = UserProfileService(db_pool)
        query_service = ProfileQueryService(service)
        requested = service.parse_sections(sections)
        api_mgr = await get_api_key_manager()
        security = await service.build_security(
            user_id=int(user_id),
            session_manager=session_manager,
            api_key_manager=api_mgr,
        )
        profile = await query_service.build(
            ProfileReadRequest(
                actor_user_id=principal.user_id,
                target_user_id=int(user_id),
                sections=frozenset(requested) if requested is not None else None,
                include_sources=include_sources,
                include_raw=include_raw,
                mask_secrets=mask_secrets,
                contract_mode=ProfileContractMode.LEGACY_V1,
            ),
            user=user_dict,
            security=security,
            metrics_scope="admin",
        )
        response = UserProfileResponse(**profile)
        audit_metadata = {
            "sections": sorted(requested or []),
            "include_sources": include_sources,
            "include_raw": include_raw,
            "mask_secrets": mask_secrets,
        }
        audit_info = {
            "event_type": "data.read",
            "category": "data_access",
            "resource_type": "user_profile",
            "resource_id": str(user_id),
            "action": "user_profile.read",
            "metadata": audit_metadata,
        }
        return response, audit_info

    except UserNotFoundError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User {user_id} not found",
        ) from err
    except HTTPException:
        raise
    except Exception as exc:
        logger.bind(error_type=type(exc).__name__).error(
            "Failed to build profile for user {}",
            user_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve user profile",
        ) from exc


async def update_user_profile(
    *,
    user_id: int,
    payload: UserProfileUpdateRequest,
    principal: AuthPrincipal,
    db,
) -> tuple[UserProfileUpdateResponse | JSONResponse, dict[str, Any] | None]:
    """Update a user's profile within admin scope."""
    if not payload.updates:
        return (
            _profile_error_response(
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="profile_update_invalid",
                detail="No updates provided",
                errors=[UserProfileErrorDetail(key="updates", message="missing")],
            ),
            None,
        )

    await admin_scope_service.enforce_admin_user_scope(
        principal,
        user_id,
        require_hierarchy=True,
    )

    db_pool = await get_db_pool()
    repo = await AuthnzUsersRepo.from_pool()
    user = await repo.get_user_by_id(int(user_id))
    if not user:
        return (
            _profile_error_response(
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="profile_update_not_found",
                detail=f"User {user_id} not found",
                errors=[UserProfileErrorDetail(key="user_id", message="not_found")],
            ),
            None,
        )

    roles = _derive_profile_update_roles(principal)
    scope = ProfileUpdateScope(
        actor_user_id=principal.user_id,
        active_org_id=principal.active_org_id,
        active_team_id=principal.active_team_id,
    )
    command = ProfileUpdateCommand(
        actor_user_id=principal.user_id,
        target_user_id=int(user_id),
        updates=tuple((entry.key, entry.value) for entry in payload.updates),
        roles=frozenset(roles),
        dry_run=payload.dry_run,
        expected_profile_version=payload.profile_version,
        active_org_id=principal.active_org_id,
        active_team_id=principal.active_team_id,
        contract_mode=ProfileContractMode.LEGACY_V1,
        current_password=payload.current_password.get_secret_value() if payload.current_password else None,
    )
    result = await ProfileCommandService(db_pool=db_pool).apply(
        command,
        db_conn=db,
        scope=scope,
    )
    response = _legacy_profile_command_response(result)
    if isinstance(response, JSONResponse):
        return (
            response,
            None,
        )

    audit_metadata = {
        "dry_run": payload.dry_run,
        "update_keys": [entry.key for entry in payload.updates],
        "applied_count": len(response.applied),
        "skipped_count": len(response.skipped),
    }
    audit_info = {
        "event_type": "data.read" if payload.dry_run else "data.update",
        "category": "data_access" if payload.dry_run else "data_modification",
        "resource_type": "user_profile",
        "resource_id": str(user_id),
        "action": "user_profile.update_preview" if payload.dry_run else "user_profile.update",
        "metadata": audit_metadata,
    }
    return response, audit_info


async def bulk_update_user_profiles(
    *,
    payload: UserProfileBulkUpdateRequest,
    principal: AuthPrincipal,
) -> tuple[UserProfileBulkUpdateResponse, dict[str, Any]]:
    """Bulk update user profiles within admin scope."""
    if not payload.updates:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No updates provided")

    target_ids = await _load_bulk_user_candidates(
        principal=principal,
        org_id=payload.org_id,
        team_id=payload.team_id,
        role=payload.role,
        is_active=payload.is_active,
        search=payload.search,
        user_ids=payload.user_ids,
    )
    total_targets = len(target_ids)
    bulk_command_service = ProfileBulkCommandService()
    threshold = _get_bulk_confirm_threshold()
    if bulk_command_service.requires_confirmation(
        dry_run=payload.dry_run,
        total_targets=total_targets,
        threshold=threshold,
        confirmed=payload.confirm,
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error": "bulk_update_confirm_required",
                "target_count": total_targets,
                "threshold": threshold,
            },
        )

    db_pool = await get_db_pool()
    update_service = UserProfileUpdateService(db_pool)
    profile_service = UserProfileService(db_pool)
    catalog = load_user_profile_catalog()
    catalog_map = {entry.key: entry for entry in catalog.entries}
    roles = _derive_profile_update_roles(principal)
    updates = [(entry.key, entry.value) for entry in payload.updates]
    writes_lockout = not payload.dry_run and any(key == "identity.is_locked" for key, _ in updates)
    contains_membership_updates = any(
        entry.key.startswith("memberships.") for entry in payload.updates
    )
    transaction_acquire_timeout_seconds = (
        None
        if payload.dry_run
        else get_authnz_transaction_policy().db_pool_acquire_timeout_seconds
    )
    results: list[UserProfileBulkUpdateUserResult] = []
    updated_count = 0
    skipped_count = 0
    failed_count = 0
    email_preview = (
        BulkEmailPreview()
        if payload.dry_run and any(key == "identity.email" for key, _ in updates)
        else None
    )

    for user_id in target_ids:
        try:
            await admin_scope_service.enforce_admin_user_scope(
                principal,
                int(user_id),
                require_hierarchy=True,
            )
        except HTTPException as exc:
            failed_count += 1
            results.append(
                UserProfileBulkUpdateUserResult(
                    user_id=int(user_id),
                    error=str(exc.detail) if exc.detail else "forbidden",
                )
            )
            continue

        receipt = None
        error = None
        try:
            if writes_lockout:
                # Cold initialization provisions its schema using a separate checkout.
                await get_rate_limiter().initialize()
            async with db_pool.transaction(
                acquire_timeout_seconds=transaction_acquire_timeout_seconds,
                read_only=payload.dry_run,
            ) as conn:
                if not payload.dry_run:
                    if contains_membership_updates:
                        await profile_service.lock_profile_users(
                            user_ids=tuple(sorted({int(principal.user_id), int(user_id)})),
                            db_conn=conn,
                        )
                    else:
                        await profile_service.get_profile_version(user_id=int(user_id), db_conn=conn, lock_user=True)
                db = TransactionBoundPool(conn, postgres=bool(getattr(db_pool, "pool", None)))
                snapshot = await _build_bulk_update_before_values(
                    user_id=int(user_id),
                    updates=payload.updates,
                    db=db,
                )
                previous_email = snapshot.direct.get("identity.email") if email_preview is not None else None
                # Only the self-service route can authorize a change of the caller's own email.
                result = await update_service.apply_updates(
                    user_id=int(user_id),
                    updates=updates,
                    roles=roles,
                    dry_run=payload.dry_run,
                    db_conn=conn,
                    updated_by=principal.user_id,
                    bulk_receipt=True,
                    email_preview=email_preview,
                    scope=ProfileUpdateScope(
                        actor_user_id=principal.user_id,
                        active_org_id=principal.active_org_id,
                        active_team_id=principal.active_team_id,
                    ),
                )
                version = await profile_service.get_profile_version(user_id=int(user_id), db_conn=conn)
                await _load_bulk_team_overrides(db, int(user_id), snapshot, result.entries)
                receipt = UserProfileBulkUpdateUserResult(
                    user_id=int(user_id),
                    profile_version=version,
                    applied=result.applied,
                    skipped=[UserProfileUpdateError(**item) for item in result.skipped],
                    diffs=bulk_command_service.build_diffs(
                        entries=result.entries,
                        snapshot=snapshot,
                        mask_value=lambda key, value: profile_service._format_value(
                            key,
                            value,
                            include_sources=False,
                            source=None,
                            catalog_map=catalog_map,
                            mask_secrets=True,
                        ),
                    ),
                )
        except TransactionCleanupAfterCommitError:
            # The pool logged the cleanup failure. The receipt describes an acknowledged commit.
            error = None
        except HTTPException as exc:
            error = str(exc.detail) if exc.detail else "update_failed"
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).error(
                "Bulk profile update failed for user {}",
                user_id,
            )
            error = "update_failed"

        if error is not None or receipt is None:
            failed_count += 1
            results.append(UserProfileBulkUpdateUserResult(user_id=int(user_id), error=error or "update_failed"))
        else:
            results.append(receipt)
            if email_preview is not None:
                email_preview.accept(int(user_id), previous_email, result.entries)
            if receipt.applied:
                updated_count += 1
            else:
                skipped_count += 1

    try:
        registry = profile_service._get_metrics_registry()
        if registry:
            registry.increment(
                "profile_bulk_update_total",
                total_targets,
                labels={"dry_run": str(payload.dry_run).lower()},
            )
    except Exception as metrics_error:
        logger.bind(error_type=type(metrics_error).__name__).debug(
            "Bulk profile update metrics emission failed; continuing"
        )

    response = UserProfileBulkUpdateResponse(
        total_targets=total_targets,
        updated=updated_count,
        skipped=skipped_count,
        failed=failed_count,
        dry_run=payload.dry_run,
        results=results,
    )

    update_keys = [entry.key for entry in payload.updates]
    audit_metadata = {
        "dry_run": payload.dry_run,
        "confirm": payload.confirm,
        "target_count": total_targets,
        "updated": updated_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "filters": {
            "org_id": payload.org_id,
            "team_id": payload.team_id,
            "role": payload.role,
            "is_active": payload.is_active,
            "search": payload.search,
            "user_ids_count": len(payload.user_ids or []),
        },
        "update_keys": update_keys,
    }
    audit_info = {
        "event_type": "data.read" if payload.dry_run else "data.update",
        "category": "data_access" if payload.dry_run else "data_modification",
        "resource_type": "user_profile",
        "resource_id": None,
        "action": "user_profile.bulk_preview" if payload.dry_run else "user_profile.bulk_update",
        "metadata": audit_metadata,
    }
    return response, audit_info


async def set_group_limit_override(
    *,
    scope: str,
    group_id: int,
    key: str,
    value: Any,
    principal: AuthPrincipal,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Set (or, with value None, remove) a team/org ``limits.*`` override (spec 2 §3).

    Platform admins only: a customer's org admin must not lift their own members.
    The value is each member's allowance: a team or org
    ``limits.storage_quota_mb`` override is each member's personal storage
    allowance, separate from the team/org's own shared storage pool.
    """
    # is_platform_admin() already grants single-user principals outside enterprise
    # mode; an extra `is_single_user_principal(...) or` here would bypass its
    # enterprise-mode denial.
    if not admin_scope_service.is_platform_admin(principal):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Platform admin required")
    entry = {e.key: e for e in load_user_profile_catalog().entries}.get(key)
    if entry is None or not key.startswith("limits."):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": "unsupported_key", "key": key})
    normalized = None
    if value is not None:
        ok, normalized, err = _validate_value(entry, value)
        if not ok:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": err or "invalid_value", "key": key})

    pool = await get_db_pool()
    memberships = AuthnzOrgsTeamsRepo(db_pool=pool)
    if scope == "org":
        # get_organization_metadata() returns None both for a missing org and for one
        # with no metadata set (its own docstring says so) -- list_organizations() checks
        # existence by row, not by the (usually-NULL) metadata column.
        org_rows, _ = await memberships.list_organizations(org_ids=[group_id])
        group_exists = bool(org_rows)
    else:
        group_exists = bool(await memberships.get_team(group_id))
    if not group_exists:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{scope} {group_id} not found")

    if scope == "org":
        repo = OrgProfileOverridesRepo(pool)
        await repo.ensure_tables()
        if value is None:
            await repo.delete_override(org_id=group_id, key=key)
        else:
            await repo.upsert_override(org_id=group_id, key=key, value=normalized, updated_by=principal.user_id)
    else:
        repo = TeamProfileOverridesRepo(pool)
        await repo.ensure_tables()
        if value is None:
            await repo.delete_override(team_id=group_id, key=key)
        else:
            await repo.upsert_override(team_id=group_id, key=key, value=normalized, updated_by=principal.user_id)
    invalidate_all_quotas()

    response = {"scope": scope, "id": group_id, "key": key, "value": normalized}
    audit_info = {
        "event_type": "data.update",
        "category": "data_modification",
        "resource_type": f"{scope}_profile_override",
        "resource_id": f"{group_id}:{key}",
        "action": f"{scope}_profile_override.{'delete' if value is None else 'set'}",
        "metadata": {"key": key, "value": normalized},
    }
    return response, audit_info
