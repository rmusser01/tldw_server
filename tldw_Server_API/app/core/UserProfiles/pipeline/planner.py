"""Independent read-only planning for the dormant typed profile pipeline."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Any, Protocol

from tldw_Server_API.app.core.AuthNZ.profile_version import normalize_profile_version
from tldw_Server_API.app.core.exceptions import ProfileDatabaseBusy

from . import update_policy as policy
from .contracts import (
    AccountLockStateMutation,
    ExecutionContext,
    InvalidateStorageQuotaCache,
    LockoutConfiguration,
    MembershipSnapshot,
    Mutation,
    OrgRoleMutation,
    OverrideDeleteMutation,
    OverrideUpsertMutation,
    PlanAccepted,
    PlanDecision,
    PlanRejected,
    ProfileRejection,
    ProfileUpdateCommand,
    TeamMembershipMutation,
    TeamRoleMutation,
    TouchUserVersionMutation,
    UserFieldMutation,
)
from .error_mapping import ProfileErrorCode, ProfileFailureCode

_MEMBERSHIP_KEYS = frozenset({"memberships.orgs.role", "memberships.teams.role", "memberships.teams.member"})


class MembershipReader(Protocol):
    """Read-only subset implemented by the existing AuthNZ membership repo."""

    async def list_org_memberships_for_user(self, user_id: int) -> list[dict[str, Any]]: ...
    async def list_memberships_for_user(self, user_id: int) -> list[dict[str, Any]]: ...
    async def get_team_parent_organization_id(self, team_id: int) -> int | None: ...


class ProfilePlanningError(RuntimeError):
    """Fail closed when authorization context cannot be read or projected."""

    failure_code = ProfileFailureCode.EXECUTION_FAILED

    def __init__(self) -> None:
        super().__init__("Profile planning context is unavailable")


class ProfileUpdatePlanner:
    """Validate each input once, resolving only membership data actually needed."""

    def __init__(self, *, catalog: Iterable[policy.CatalogEntry], memberships: MembershipReader) -> None:
        self._catalog = {entry.key: entry for entry in catalog}
        self._memberships = memberships

    async def plan(
        self,
        command: ProfileUpdateCommand,
        *,
        operation_time: datetime,
        lockout: LockoutConfiguration,
    ) -> PlanDecision:
        """Return an all-or-nothing typed decision without writes or effects."""
        operation_time = normalize_profile_version(operation_time)
        roles = policy.normalize_roles(command.roles)
        normalized: list[tuple[int, str, Any]] = []
        rejections: list[ProfileRejection] = []
        for ordinal, (key, value) in enumerate(command.updates):
            ok, value, error = policy.validate_update(self._catalog.get(key), value, roles, frozen=True)
            if ok:
                try:
                    if key == "identity.email":
                        value = policy.normalize_email(value)
                    elif key == "identity.role" and not value.strip():
                        raise ValueError("invalid_role")
                    elif key in {"memberships.orgs.role", "memberships.teams.role"}:
                        value = policy.parse_scoped_role_payload(
                            value,
                            scope="org" if key == "memberships.orgs.role" else "team",
                            frozen=True,
                        )
                        if value[0] is not None and value[0] <= 0:
                            raise ValueError("membership_not_found")
                    elif key == "memberships.teams.member":
                        value = policy.parse_team_membership_payload(value, frozen=True)
                        if value[0] <= 0:
                            raise ValueError("team_not_found")
                        if value[1] == "add" and value[2] not in {None, "", "owner", "admin", "lead", "member"}:
                            raise ValueError("invalid_role")
                except ValueError as exc:
                    error = str(exc)
                    ok = False
            if not ok:
                rejections.append(ProfileRejection(key=key, ordinal=ordinal, code=ProfileErrorCode(error)))
            else:
                normalized.append((ordinal, key, value))

        membership_updates = tuple(item for item in normalized if item[1] in _MEMBERSHIP_KEYS)
        is_platform_admin = "platform_admin" in roles
        snapshot = await self._snapshot(command, membership_updates, is_platform_admin) if membership_updates else None
        mutations: list[Mutation] = []
        accepted: list[str] = []
        invalidate = False
        for ordinal, key, value in normalized:
            try:
                if key in _MEMBERSHIP_KEYS:
                    mutation = self._membership(command, snapshot, key, value, ordinal, is_platform_admin)
                elif key == "identity.is_locked":
                    mutation = AccountLockStateMutation(
                        key=key,
                        ordinal=ordinal,
                        locked=value,
                        failed_attempts=lockout.lockout_threshold if value else 0,
                        locked_until=operation_time + timedelta(minutes=lockout.lockout_duration_minutes)
                        if value
                        else None,
                    )
                elif key in {"identity.email", "identity.role", "identity.is_active", "identity.is_verified"}:
                    mutation = UserFieldMutation(key=key, ordinal=ordinal, column=key.split(".")[1], value=value)
                elif key.startswith(("preferences.", "limits.")):
                    mutation = (
                        OverrideDeleteMutation(key=key, ordinal=ordinal)
                        if value is None
                        else OverrideUpsertMutation(key=key, ordinal=ordinal, value=value)
                    )
                    invalidate = invalidate or key.startswith("limits.") or value is None
                else:
                    raise ValueError("unsupported_key")
            except ValueError as exc:
                rejections.append(ProfileRejection(key=key, ordinal=ordinal, code=ProfileErrorCode(str(exc))))
            else:
                mutations.append(mutation)
                accepted.append(key)
        if rejections:
            return PlanRejected(
                accepted_keys=tuple(accepted), rejections=tuple(sorted(rejections, key=lambda r: r.ordinal))
            )
        return PlanAccepted(
            context=ExecutionContext(
                actor_user_id=command.actor_user_id,
                target_user_id=command.target_user_id,
                roles=command.roles,
                active_org_id=command.active_org_id,
                active_team_id=command.active_team_id,
                membership_snapshot=snapshot,
            ),
            mutations=tuple(mutations) + ((TouchUserVersionMutation(),) if mutations else ()),
            effects=(InvalidateStorageQuotaCache(user_id=command.target_user_id),) if invalidate else (),
            accepted_keys=tuple(accepted),
        )

    async def _snapshot(self, command: ProfileUpdateCommand, updates: tuple, platform: bool) -> MembershipSnapshot:
        try:
            need_orgs = any(key == "memberships.orgs.role" for _, key, _ in updates)
            need_teams = any(key.startswith("memberships.teams.") for _, key, _ in updates)
            need_target_team_roles = any(key == "memberships.teams.role" for _, key, _ in updates)
            orgs = await self._memberships.list_org_memberships_for_user(command.target_user_id) if need_orgs else []
            teams = (
                await self._memberships.list_memberships_for_user(command.target_user_id)
                if need_target_team_roles
                else []
            )
            team_orgs = {int(row["team_id"]): int(row["org_id"]) for row in teams if row.get("org_id") is not None}
            requested = {value[0] for _, key, value in updates if key == "memberships.teams.member" and value[0] > 0}
            for team_id in sorted(requested - team_orgs.keys()):
                parent = await self._memberships.get_team_parent_organization_id(team_id)
                if parent is not None:
                    team_orgs[team_id] = parent
            actor_orgs, actor_teams = [], []
            if not platform and command.actor_user_id is not None:
                actor_orgs = await self._memberships.list_org_memberships_for_user(command.actor_user_id)
                if need_teams:
                    actor_teams = await self._memberships.list_memberships_for_user(command.actor_user_id)
            return MembershipSnapshot(
                target_org_roles={int(row["org_id"]): str(row.get("role") or "member").lower() for row in orgs},
                target_team_roles={int(row["team_id"]): str(row.get("role") or "member").lower() for row in teams},
                target_team_orgs=team_orgs,
                actor_org_roles={int(row["org_id"]): str(row.get("role") or "member").lower() for row in actor_orgs},
                actor_team_roles={int(row["team_id"]): str(row.get("role") or "member").lower() for row in actor_teams},
            )
        except ProfileDatabaseBusy:
            raise
        except Exception:  # noqa: BLE001 - never turn authorization read failure into an empty snapshot
            raise ProfilePlanningError() from None

    @staticmethod
    def _membership(
        command: ProfileUpdateCommand,
        snapshot: MembershipSnapshot,
        key: str,
        value: Any,
        ordinal: int,
        platform: bool,
    ) -> Mutation:
        if key == "memberships.teams.member":
            team_id, action, role = value
            if team_id <= 0 or team_id not in snapshot.target_team_orgs:
                raise ValueError("team_not_found")
            if not platform and not policy.actor_can_access_team(snapshot, team_id=team_id):
                raise ValueError("forbidden_scope")
            return TeamMembershipMutation(
                key=key,
                ordinal=ordinal,
                team_id=team_id,
                action=action,
                role=(role or "member") if action == "add" else None,
            )
        scope_id, role = value
        org = key == "memberships.orgs.role"
        if scope_id is None:
            resolver = policy.resolve_org_id if org else policy.resolve_team_id
            scope_id = resolver(snapshot, scope=command, is_platform_admin=platform)
        else:
            target_roles = snapshot.target_org_roles if org else snapshot.target_team_roles
            if scope_id not in target_roles:
                raise ValueError("membership_not_found")
            access = (
                policy.actor_can_access_org(snapshot, org_id=scope_id)
                if org
                else policy.actor_can_access_team(snapshot, team_id=scope_id)
            )
            if not platform and not access:
                raise ValueError("forbidden_scope")
        if org:
            return OrgRoleMutation(key=key, ordinal=ordinal, org_id=scope_id, role=role)
        return TeamRoleMutation(key=key, ordinal=ordinal, team_id=scope_id, role=role)
