"""Typed mutation dispatch on a caller-owned transaction; no clocks or effects."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import datetime
from typing import Any

from tldw_Server_API.app.core.AuthNZ import email_change
from tldw_Server_API.app.core.AuthNZ.account_lock_errors import AccountSecurityLockedError
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    ActorMembershipWriteContext,
    AnchorOwnership,
    MembershipAuthority,
    MembershipMutation,
    MembershipMutationKind,
    MembershipScopeType,
    MembershipWriter,
)
from tldw_Server_API.app.core.AuthNZ.profile_version import (
    ProfileVersionNotFound,
    UserVersionOwnership,
    VersionedUserWriteGateway,
    normalize_profile_version,
)
from tldw_Server_API.app.core.AuthNZ.repos.rate_limits_repo import AuthnzRateLimitsRepo
from tldw_Server_API.app.core.DB_Management.user_profile_writes import read_user_email, update_user_email
from tldw_Server_API.app.core.exceptions import (
    MembershipAuthorizationError,
    MembershipParentRequired,
    MembershipPreflightChanged,
    MembershipScopeNotFound,
    MembershipTargetNotFound,
    MembershipWriterContractError,
)
from tldw_Server_API.app.core.UserProfiles.backend import resolve_profile_backend
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway

from .contracts import (
    AccountLockStateMutation,
    ExecutionState,
    ExecutionVersionFloor,
    OrgRoleMutation,
    OverrideDeleteMutation,
    OverrideUpsertMutation,
    PlanAccepted,
    ProfileRejection,
    TeamMembershipMutation,
    TeamRoleMutation,
    TouchUserVersionMutation,
    UserFieldMutation,
)
from .error_mapping import ProfileErrorCode, ProfileFailureCode, failure_code_for
from .update_policy import normalize_roles

MutationHandler = Callable[..., Awaitable[datetime | None]]
_MEMBERSHIP_TYPES = (OrgRoleMutation, TeamRoleMutation, TeamMembershipMutation)
_USER_SQL = {
    "sqlite": {
        "email": "UPDATE users SET email = ?, updated_at = ? WHERE id = ?",
        "role": "UPDATE users SET role = ?, updated_at = ? WHERE id = ?",
        "is_active": "UPDATE users SET is_active = ?, updated_at = ? WHERE id = ?",
        "is_verified": "UPDATE users SET is_verified = ?, updated_at = ? WHERE id = ?",
    },
    "postgres": {
        "email": "UPDATE users SET email = $1, updated_at = $2 WHERE id = $3",
        "role": "UPDATE users SET role = $1, updated_at = $2 WHERE id = $3",
        "is_active": "UPDATE users SET is_active = $1, updated_at = $2 WHERE id = $3",
        "is_verified": "UPDATE users SET is_verified = $1, updated_at = $2 WHERE id = $3",
    },
}


class RegistryConfigurationError(RuntimeError):
    """A closed handler set or internal execution handshake is invalid."""

    def __init__(self) -> None:
        super().__init__("Invalid profile executor configuration")


class ProfileExecutionError(RuntimeError):
    """Sanitized failure for the future service's rollback-inside/map-outside flow."""

    def __init__(self, failure_code: ProfileFailureCode, rejection: ProfileRejection | None = None) -> None:
        self.failure_code = failure_code
        self.rejection = rejection
        super().__init__("Profile mutation execution failed")


def _failure(error: Exception, mutation: Any | None) -> ProfileExecutionError:
    """Use closed types/metadata only; never inspect backend exception text."""
    code = None
    if isinstance(error, (MembershipTargetNotFound, ProfileVersionNotFound)):
        code = ProfileErrorCode.TARGET_NOT_FOUND
    elif isinstance(error, MembershipAuthorizationError):
        code = ProfileErrorCode.FORBIDDEN_SCOPE
    elif isinstance(error, MembershipParentRequired):
        code = ProfileErrorCode.ORG_MEMBERSHIP_REQUIRED
    elif isinstance(error, MembershipScopeNotFound):
        scope = getattr(error, "scope_type", None)
        code = (
            ProfileErrorCode.ORG_NOT_FOUND
            if scope is MembershipScopeType.ORGANIZATION or (scope is None and type(mutation) is OrgRoleMutation)
            else ProfileErrorCode.TEAM_NOT_FOUND
        )
    sqlstate = getattr(error, "sqlstate", None)
    sqlite_code = getattr(error, "sqlite_errorcode", None)
    if (
        type(mutation) is UserFieldMutation
        and mutation.column == "email"
        and (sqlstate == "23505" or sqlite_code == sqlite3.SQLITE_CONSTRAINT_UNIQUE)
    ):
        code = ProfileErrorCode.INVALID_EMAIL
    if code is not None:
        rejection = (
            ProfileRejection(key=mutation.key, ordinal=mutation.ordinal, code=code)
            if mutation is not None and hasattr(mutation, "key")
            else None
        )
        return ProfileExecutionError(failure_code_for(code), rejection)
    if isinstance(error, MembershipPreflightChanged) or sqlstate in {"40001", "40P01"}:
        return ProfileExecutionError(ProfileFailureCode.CONCURRENCY_CONFLICT)
    if sqlstate == "55P03" or (
        type(sqlite_code) is int and sqlite_code & 255 in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
    ):
        return ProfileExecutionError(ProfileFailureCode.DATABASE_BUSY)
    return ProfileExecutionError(ProfileFailureCode.EXECUTION_FAILED)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _json_value(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return [_json_value(child) for child in value]
    return value


class MutationExecutorRegistry:
    """Stateless per-command dispatch; private storage preparation holds locks."""

    def __init__(
        self,
        *,
        handlers: Iterable[tuple[type, MutationHandler]] | None = None,
        versions: Any = None,
        backend: str | None = None,
        overrides: Any = None,
        memberships: Any = None,
        rate_limits: Any = None,
    ) -> None:
        self._versions = versions
        self._backend = backend
        self._overrides = overrides
        self._memberships = memberships
        self._rate_limits = rate_limits
        self._handlers: dict[type, MutationHandler] = {}
        if handlers is None:
            handlers = (
                (UserFieldMutation, self._user_field),
                (OverrideUpsertMutation, self._override_upsert),
                (OverrideDeleteMutation, self._override_delete),
                (AccountLockStateMutation, self._account_lock),
                *((kind, self._membership_ordinal) for kind in _MEMBERSHIP_TYPES),
                (TouchUserVersionMutation, self.execute_touch),
            )
        allowed = {
            UserFieldMutation,
            OverrideUpsertMutation,
            OverrideDeleteMutation,
            AccountLockStateMutation,
            TouchUserVersionMutation,
            *_MEMBERSHIP_TYPES,
        }
        for kind, handler in handlers:
            if kind not in allowed or kind in self._handlers or not callable(handler):
                raise RegistryConfigurationError()
            self._handlers[kind] = handler

    @classmethod
    def for_pool(cls, pool: Any) -> MutationExecutorRegistry:
        """Assemble storage-only handlers without acquiring or starting anything."""
        return cls(
            versions=ProfileVersionGateway(pool),
            backend=resolve_profile_backend(pool),
            overrides=UserProfileOverridesRepo(pool),
            memberships=MembershipWriter(pool),
            rate_limits=AuthnzRateLimitsRepo(pool),
        )

    def validate_plan(self, plan: PlanAccepted) -> None:
        """Check closed plan coverage before the future caller enters a transaction."""
        if type(plan) is not PlanAccepted or any(type(m) not in self._handlers for m in plan.mutations):
            raise RegistryConfigurationError()

    @staticmethod
    def _batch(plan: PlanAccepted) -> tuple[tuple[Any, ...], tuple[MembershipMutation, ...]]:
        keyed = tuple(m for m in plan.mutations if type(m) in _MEMBERSHIP_TYPES)
        mutations = []
        for mutation in keyed:
            if type(mutation) is OrgRoleMutation:
                scope_type, scope_id, kind, role = (
                    MembershipScopeType.ORGANIZATION,
                    mutation.org_id,
                    MembershipMutationKind.UPDATE_ROLE,
                    mutation.role,
                )
            elif type(mutation) is TeamRoleMutation:
                scope_type, scope_id, kind, role = (
                    MembershipScopeType.TEAM,
                    mutation.team_id,
                    MembershipMutationKind.UPDATE_ROLE,
                    mutation.role,
                )
            else:
                scope_type, scope_id, kind, role = (
                    MembershipScopeType.TEAM,
                    mutation.team_id,
                    MembershipMutationKind.ADD if mutation.action == "add" else MembershipMutationKind.REMOVE,
                    mutation.role,
                )
            mutations.append(
                MembershipMutation(
                    scope_type=scope_type, scope_id=scope_id, user_id=plan.context.target_user_id, kind=kind, role=role
                )
            )
        return keyed, tuple(mutations)

    @staticmethod
    def _context(plan: PlanAccepted) -> ActorMembershipWriteContext:
        actor = plan.context.actor_user_id
        if actor is None:
            raise MembershipAuthorizationError()
        return ActorMembershipWriteContext(
            actor_user_id=actor,
            required_authority=(
                MembershipAuthority.PLATFORM_ADMIN
                if "platform_admin" in normalize_roles(plan.context.roles)
                else MembershipAuthority.SCOPED_MEMBERSHIP
            ),
        )

    async def lock_membership_users(self, conn: Any, plan: PlanAccepted) -> bool:
        """Hold ascending actor/target locks without volatile scope validation."""
        self.validate_plan(plan)
        keyed, batch = self._batch(plan)
        if not batch:
            return False
        try:
            await self._memberships._lock_mutation_users(conn=conn, context=self._context(plan), mutations=batch)
        except ProfileExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - same closed boundary as full preparation
            raise _failure(exc, keyed[0]) from None
        return True

    async def prepare_memberships(self, conn: Any, plan: PlanAccepted, *, operation_time: datetime) -> Any | None:
        """Lock every actor/target user before higher phases or mixed mutation DML."""
        self.validate_plan(plan)
        keyed, batch = self._batch(plan)
        if not batch:
            return None
        try:
            prepared = await self._memberships.prepare_membership_mutations(
                conn=conn,
                context=self._context(plan),
                mutations=batch,
                anchor_ownership=AnchorOwnership.CALLER_OWNS_ANCHOR,
                operation_time=operation_time,
            )
            if prepared.blocked_parent:
                mutation = keyed[min(prepared.blocked_parent)]
                raise ProfileExecutionError(
                    ProfileFailureCode.FORBIDDEN,
                    ProfileRejection(
                        key=mutation.key, ordinal=mutation.ordinal, code=ProfileErrorCode.ORG_MEMBERSHIP_REQUIRED
                    ),
                )
            # Recheck volatile row presence under the full lock set. Fold the
            # ordered batch so an earlier add can satisfy a later removal.
            presence: dict[tuple[MembershipScopeType, int, int], bool] = {}
            for candidate, stored in zip(keyed, batch, strict=True):
                identity = (stored.scope_type, stored.scope_id, stored.user_id)
                if identity not in presence:
                    presence[identity] = await self._memberships._read_membership(conn, *identity) is not None
                if stored.kind is not MembershipMutationKind.ADD and not presence[identity]:
                    raise ProfileExecutionError(
                        ProfileFailureCode.NOT_FOUND,
                        ProfileRejection(
                            key=candidate.key, ordinal=candidate.ordinal, code=ProfileErrorCode.MEMBERSHIP_NOT_FOUND
                        ),
                    )
                presence[identity] = stored.kind is not MembershipMutationKind.REMOVE
            return prepared
        except ProfileExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - closed sanitization boundary
            failed = keyed[0]
            scope = getattr(exc, "scope_type", None)
            scope_id = getattr(exc, "scope_id", None)
            snapshot = plan.context.membership_snapshot
            for candidate, stored in zip(keyed, batch, strict=True):
                if (stored.scope_type is scope and stored.scope_id == scope_id) or (
                    scope is MembershipScopeType.ORGANIZATION
                    and stored.scope_type is MembershipScopeType.TEAM
                    and snapshot is not None
                    and snapshot.target_team_orgs.get(stored.scope_id) == scope_id
                ):
                    failed = candidate
                    break
            raise _failure(exc, failed) from None

    async def authorize_own_email_change(
        self, conn: Any, *, user_id: int, new_emails: tuple[str, ...], current_password: str | None
    ) -> str | None:
        """Apply the AuthNZ identity gate on the existing write transaction."""
        try:
            await email_change.authorize_own_email_change(
                db_conn=conn,
                is_postgres=self._backend == "postgres",
                user_id=user_id,
                new_emails=new_emails,
                current_password=current_password,
            )
        except AccountSecurityLockedError:
            raise ProfileExecutionError(ProfileFailureCode.ACCOUNT_LOCKED) from None
        except email_change.EmailChangeRefused as error:
            raise ProfileExecutionError(ProfileFailureCode(error.code)) from None
        except Exception as error:  # noqa: BLE001 - map after the command rolls back
            raise _failure(error, None) from None
        return await self.read_email(conn, user_id)

    async def read_email(self, conn: Any, user_id: int) -> str | None:
        try:
            return await read_user_email(conn, backend=self._backend, user_id=user_id)
        except Exception as error:  # noqa: BLE001 - translate without backend exception text
            raise _failure(error, None) from None

    async def execute_non_touch(
        self,
        conn: Any,
        plan: PlanAccepted,
        *,
        operation_time: datetime,
        memberships: Any | None,
    ) -> ExecutionState:
        """Interleave normalized ordinals, preserving duplicates and removed floors."""
        self.validate_plan(plan)
        keyed, batch = self._batch(plan)
        if batch:
            try:
                prepared = self._memberships._require_preparation(conn, memberships)
            except MembershipWriterContractError:
                raise RegistryConfigurationError() from None
            if (
                prepared.plan.mutations != batch
                or prepared.plan.context != self._context(plan)
                or prepared.operation_time != operation_time
                or prepared.next_ordinal != 0
                or prepared.ownership is not AnchorOwnership.CALLER_OWNS_ANCHOR
            ):
                raise RegistryConfigurationError()
        elif memberships is not None:
            raise RegistryConfigurationError()
        if not plan.mutations:
            return ExecutionState()
        mutation = None
        try:
            # Capture even idempotent writes/deletes; the sole final marker stays owned by the caller.
            target = plan.context.target_user_id
            floor = await self._versions.read_in_transaction(conn, target, lock_user=not bool(batch))
            membership_ordinal = 0
            for mutation in plan.mutations[:-1]:
                observed = await self._handlers[type(mutation)](
                    conn,
                    mutation,
                    plan=plan,
                    operation_time=operation_time,
                    memberships=memberships,
                    ordinal=membership_ordinal,
                )
                if observed is not None:
                    floor = max(floor, observed)
                if type(mutation) in _MEMBERSHIP_TYPES:
                    membership_ordinal += 1
            if batch:
                result = await self._memberships.finalize_membership_mutations(conn=conn, preparation=memberships)
                if target in result.affected_user_ids:
                    floor = max(floor, result.floor_for(target))
            floor = max(floor, await self._versions.read_in_transaction(conn, target, lock_user=False))
            return ExecutionState(
                affected_user_ids=(target,),
                version_floors=(ExecutionVersionFloor(user_id=target, version_floor=floor),),
            )
        except ProfileExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001 - caller maps failure only after rollback
            raise _failure(exc, mutation) from None

    async def execute_touch(
        self,
        conn: Any,
        mutation: TouchUserVersionMutation,
        value: datetime,
        *,
        user_id: int,
    ) -> None:
        """Write exactly the supplied normalized time, never compute another advance."""
        if type(mutation) is not TouchUserVersionMutation or type(user_id) is not int or user_id <= 0:
            raise RegistryConfigurationError()
        if type(value) is not datetime or value.tzinfo is None or value.utcoffset() is None:
            raise RegistryConfigurationError()
        try:
            await self._versions.touch(conn, user_id, normalize_profile_version(value))
        except Exception as exc:  # noqa: BLE001 - never expose backend error text
            raise _failure(exc, None) from None

    async def _user_field(
        self,
        conn: Any,
        mutation: UserFieldMutation,
        *,
        plan: PlanAccepted,
        operation_time: datetime,
        **_kwargs: Any,
    ) -> datetime:
        gateway = VersionedUserWriteGateway(
            self._backend, profile_version_gateway=self._versions, clock=lambda: operation_time
        )
        if mutation.column == "email" and plan.context.actor_user_id == plan.context.target_user_id:
            result = await update_user_email(
                conn,
                backend=self._backend,
                user_id=plan.context.target_user_id,
                email=mutation.value,
                gateway=gateway,
                ownership=UserVersionOwnership.CALLER_OWNS_ANCHOR,
            )
            return result.version_floor
        result = await gateway.execute_update(
            conn,
            user_id=plan.context.target_user_id,
            profile_visible_fields=(mutation.column,),
            statement=_USER_SQL[self._backend][mutation.column],
            parameters=(
                mutation.value,
                operation_time if self._backend == "postgres" else operation_time.isoformat(),
                plan.context.target_user_id,
            ),
            ownership=UserVersionOwnership.CALLER_OWNS_ANCHOR,
        )
        return result.version_floor

    async def _override_upsert(
        self,
        conn: Any,
        mutation: OverrideUpsertMutation,
        *,
        plan: PlanAccepted,
        operation_time: datetime,
        **_kwargs: Any,
    ) -> None:
        await self._overrides.upsert_override_on_connection(
            conn,
            user_id=plan.context.target_user_id,
            key=mutation.key,
            value=_json_value(mutation.value),
            updated_by=plan.context.actor_user_id,
            operation_time=operation_time,
        )

    async def _override_delete(
        self,
        conn: Any,
        mutation: OverrideDeleteMutation,
        *,
        plan: PlanAccepted,
        **_kwargs: Any,
    ) -> None:
        await self._overrides.delete_override_on_connection(conn, user_id=plan.context.target_user_id, key=mutation.key)

    async def _account_lock(
        self,
        conn: Any,
        mutation: AccountLockStateMutation,
        *,
        plan: PlanAccepted,
        operation_time: datetime,
        **_kwargs: Any,
    ) -> None:
        await self._rate_limits.set_profile_account_lock(
            conn,
            user_id=plan.context.target_user_id,
            locked=mutation.locked,
            failed_attempts=mutation.failed_attempts,
            locked_until=mutation.locked_until,
            operation_time=operation_time,
        )

    async def _membership_ordinal(
        self,
        conn: Any,
        mutation: OrgRoleMutation | TeamRoleMutation | TeamMembershipMutation,
        *,
        memberships: Any,
        ordinal: int,
        **_kwargs: Any,
    ) -> datetime:
        result = await self._memberships.execute_prepared_membership_mutation(
            conn=conn,
            preparation=memberships,
            ordinal=ordinal,
        )
        code = ProfileErrorCode(result.error) if result.error is not None else None
        if code is None and (
            not result.found or (result.mutation.kind is MembershipMutationKind.REMOVE and not result.changed)
        ):
            code = ProfileErrorCode.MEMBERSHIP_NOT_FOUND
        if code is not None:
            raise ProfileExecutionError(
                failure_code_for(code), ProfileRejection(key=mutation.key, ordinal=mutation.ordinal, code=code)
            )
        # Retain inherited candidates before a later ordinal can remove them.
        return await self._versions.read_in_transaction(conn, result.mutation.user_id, lock_user=False)
