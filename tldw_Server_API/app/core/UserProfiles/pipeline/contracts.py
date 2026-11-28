"""Frozen, discriminated domain contracts for the dormant Stage 2 pipeline.

No object here owns a connection, clock, configuration lookup, or transport
contract. Submitted data is excluded from repr, including nested plan context.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Literal, TypeAlias

from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import EvaluationLimitChange

from .error_mapping import ProfileErrorCode, ProfileFailureCode, ProfileOutcome, classify_profile_rejections

FrozenValue: TypeAlias = (
    str | int | float | bool | None | tuple["FrozenValue", ...] | frozenset["FrozenValue"] | Mapping[str, "FrozenValue"]
)
UserColumn: TypeAlias = Literal["email", "role", "is_active", "is_verified"]
MembershipRole: TypeAlias = Literal["owner", "admin", "lead", "member"]
_MEMBERSHIP_ROLES = frozenset({"owner", "admin", "lead", "member"})


def freeze_value(value: object) -> FrozenValue:
    """Detach supported value containers; reject cycles and opaque objects.

    Even frozen foreign dataclasses can contain mutable state. Only exact
    built-in scalar/container types are admitted, never arbitrary object hooks.
    An explicit traversal stack avoids imposing a new payload depth policy.
    """
    pending: list[tuple[object, int | None, tuple[str, ...]]] = [(value, None, ())]
    completed: list[FrozenValue] = []
    active: set[int] = set()
    while pending:
        item, child_count, keys = pending.pop()
        if child_count is not None:
            # Children finish in input order before their container is rebuilt.
            children = completed[-child_count:] if child_count else []
            if child_count:
                del completed[-child_count:]
            if type(item) in (dict, MappingProxyType):
                frozen = MappingProxyType(dict(zip(keys, children, strict=True)))
            elif type(item) in (set, frozenset):
                frozen = frozenset(children)
            else:
                frozen = tuple(children)
            completed.append(frozen)
            active.remove(id(item))
        elif item is None or type(item) in (str, int, bool):
            completed.append(item)
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError("Invalid profile payload number")
            completed.append(item)
        else:
            if type(item) not in (dict, MappingProxyType, list, tuple, set, frozenset):
                raise TypeError("Unsupported profile payload type")
            if id(item) in active:
                raise ValueError("Cyclic profile payload")
            active.add(id(item))
            if type(item) in (dict, MappingProxyType):
                entries = tuple(item.items())
                keys = tuple(key for key, _ in entries)
                if any(type(key) is not str for key in keys):
                    raise TypeError("Invalid profile payload key")
                children = tuple(child for _, child in entries)
            else:
                children = tuple(item)
            pending.append((item, len(children), keys))
            pending.extend((child, None, ()) for child in reversed(children))
    return completed[0]


def _positive_id(value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid profile identifier")


def _optional_id(value: object) -> None:
    if value is not None:
        _positive_id(value)


def _text(value: object) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("Invalid profile identifier text")


def _input_key(value: object) -> None:
    if type(value) is not str:
        raise ValueError("Invalid profile input key")


def _sequence(value: object) -> tuple:
    if type(value) not in (list, tuple):
        raise TypeError("Invalid profile sequence")
    return tuple(value)


def _strings(value: object) -> tuple[str, ...]:
    result = _sequence(value)
    for item in result:
        _text(item)
    return result


def _roles(value: object) -> tuple[str, ...]:
    return tuple(sorted({role.strip().lower() for role in _strings(value)}))


def _role(value: object) -> None:
    if type(value) is not str or value not in _MEMBERSHIP_ROLES:
        raise ValueError("Invalid profile membership role")


def _utc(value: object) -> datetime:
    if type(value) is not datetime or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Invalid profile timestamp")
    return value.astimezone(timezone.utc)


def _scope_identifiers(actor: object, target: object, org: object, team: object) -> None:
    _optional_id(actor)
    _positive_id(target)
    _optional_id(org)
    _optional_id(team)


@dataclass(frozen=True, slots=True, kw_only=True)
class LockoutConfiguration:
    """Resolved settings, supplied to planning without configuration access."""

    lockout_threshold: int
    lockout_duration_minutes: int

    def __post_init__(self) -> None:
        _positive_id(self.lockout_threshold)
        _positive_id(self.lockout_duration_minutes)


@dataclass(frozen=True, slots=True, kw_only=True)
class MembershipSnapshot:
    """Minimum authorization/target-resolution IDs and roles, never records."""

    target_org_roles: Mapping[int, str] = field(default_factory=dict, repr=False)
    target_team_roles: Mapping[int, str] = field(default_factory=dict, repr=False)
    target_team_orgs: Mapping[int, int] = field(default_factory=dict, repr=False)
    actor_org_roles: Mapping[int, str] = field(default_factory=dict, repr=False)
    actor_team_roles: Mapping[int, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for name in (
            "target_org_roles",
            "target_team_roles",
            "target_team_orgs",
            "actor_org_roles",
            "actor_team_roles",
        ):
            source = getattr(self, name)
            if type(source) not in (dict, MappingProxyType):
                raise TypeError("Invalid profile membership snapshot")
            normalized = {}
            for scope_id, value in source.items():
                _positive_id(scope_id)
                if name == "target_team_orgs":
                    _positive_id(value)
                    normalized[scope_id] = value
                else:
                    _text(value)
                    role = value.strip().lower()
                    _role(role)
                    normalized[scope_id] = role
            object.__setattr__(self, name, MappingProxyType(dict(sorted(normalized.items()))))


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionContext:
    """Immutable identifiers for transaction-local authorization rechecks."""

    actor_user_id: int | None
    target_user_id: int
    roles: tuple[str, ...] = field(default=(), repr=False)
    active_org_id: int | None = None
    active_team_id: int | None = None
    membership_snapshot: MembershipSnapshot | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _scope_identifiers(self.actor_user_id, self.target_user_id, self.active_org_id, self.active_team_id)
        object.__setattr__(self, "roles", _roles(self.roles))
        if self.membership_snapshot is not None and type(self.membership_snapshot) is not MembershipSnapshot:
            raise TypeError("Invalid profile membership snapshot")


@dataclass(frozen=True, slots=True, kw_only=True)
class ProfileUpdateCommand:
    """Ordered input with duplicate keys retained, without caller mode or DB."""

    actor_user_id: int | None
    target_user_id: int
    updates: tuple[tuple[str, FrozenValue], ...] = field(repr=False)
    roles: tuple[str, ...] = field(default=(), repr=False)
    dry_run: bool = False
    expected_version: datetime | None = field(default=None, repr=False)
    active_org_id: int | None = None
    active_team_id: int | None = None
    current_password: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _scope_identifiers(self.actor_user_id, self.target_user_id, self.active_org_id, self.active_team_id)
        if type(self.dry_run) is not bool:
            raise ValueError("Invalid profile dry-run state")
        if self.current_password is not None and type(self.current_password) is not str:
            raise TypeError("Invalid profile credential")
        updates = []
        for update in _sequence(self.updates):
            pair = _sequence(update)
            if len(pair) != 2:
                raise ValueError("Invalid profile update pair")
            _input_key(pair[0])
            updates.append((pair[0], freeze_value(pair[1])))
        object.__setattr__(self, "updates", tuple(updates))
        object.__setattr__(self, "roles", _roles(self.roles))
        if self.expected_version is not None:
            object.__setattr__(self, "expected_version", _utc(self.expected_version))


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionVersionFloor:
    """A transaction-local floor for one affected user's profile version."""

    user_id: int
    version_floor: datetime

    def __post_init__(self) -> None:
        _positive_id(self.user_id)
        object.__setattr__(self, "version_floor", _utc(self.version_floor))


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionState:
    """Non-touch execution data; operation time and final touch stay service-owned."""

    affected_user_ids: tuple[int, ...] = ()
    version_floors: tuple[ExecutionVersionFloor, ...] = ()

    def __post_init__(self) -> None:
        ids = _sequence(self.affected_user_ids)
        for user_id in ids:
            _positive_id(user_id)
        ids = tuple(sorted(set(ids)))
        floors = _sequence(self.version_floors)
        if any(type(floor) is not ExecutionVersionFloor for floor in floors):
            raise TypeError("Invalid execution version floor")
        floor_ids = tuple(sorted(floor.user_id for floor in floors))
        if floor_ids != ids:
            raise ValueError("Execution floors must match affected users exactly")
        object.__setattr__(self, "affected_user_ids", ids)
        object.__setattr__(self, "version_floors", tuple(sorted(floors, key=lambda floor: floor.user_id)))

    def floor_for(self, user_id: int) -> datetime | None:
        """Return an affected user's floor, or None when the user was unaffected."""
        for floor in self.version_floors:
            if floor.user_id == user_id:
                return floor.version_floor
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class _KeyedMutation:
    key: str = field(repr=False)
    ordinal: int

    def __post_init__(self) -> None:
        _text(self.key)
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("Invalid profile update ordinal")


@dataclass(frozen=True, slots=True, kw_only=True)
class UserFieldMutation(_KeyedMutation):
    """A whitelisted user-column set, not arbitrary column dispatch."""

    column: UserColumn
    value: str | bool = field(repr=False)
    kind: Literal["user_field"] = field(default="user_field", init=False)

    def __post_init__(self) -> None:
        _KeyedMutation.__post_init__(self)
        if type(self.column) is not str or self.column not in {"email", "role", "is_active", "is_verified"}:
            raise ValueError("Invalid profile user column")
        if self.key != "identity." + self.column:
            raise ValueError("Invalid profile user-field key")
        if self.column in {"email", "role"}:
            _text(self.value)
        elif type(self.value) is not bool:
            raise ValueError("Invalid normalized profile flag")


@dataclass(frozen=True, slots=True, kw_only=True)
class TouchUserVersionMutation:
    """Final marker only; the command service supplies the exact touch value."""

    kind: Literal["touch_user_version"] = field(default="touch_user_version", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class AccountLockStateMutation(_KeyedMutation):
    """Exact login lock state; never an increment or relative expiry."""

    locked: bool = field(repr=False)
    failed_attempts: int = field(repr=False)
    locked_until: datetime | None = field(repr=False)
    kind: Literal["account_lock_state"] = field(default="account_lock_state", init=False)

    def __post_init__(self) -> None:
        _KeyedMutation.__post_init__(self)
        if self.key != "identity.is_locked" or type(self.locked) is not bool or type(self.failed_attempts) is not int:
            raise ValueError("Invalid profile lock state")
        if self.locked:
            _positive_id(self.failed_attempts)
            object.__setattr__(self, "locked_until", _utc(self.locked_until))
        elif self.failed_attempts != 0 or self.locked_until is not None:
            raise ValueError("Invalid profile unlock state")


@dataclass(frozen=True, slots=True, kw_only=True)
class OverrideUpsertMutation(_KeyedMutation):
    """Personal layered override, including profile limits under ADR064."""

    value: FrozenValue = field(repr=False)
    kind: Literal["override_upsert"] = field(default="override_upsert", init=False)

    def __post_init__(self) -> None:
        _KeyedMutation.__post_init__(self)
        object.__setattr__(self, "value", freeze_value(self.value))


@dataclass(frozen=True, slots=True, kw_only=True)
class OverrideDeleteMutation(_KeyedMutation):
    """Delete a personal override to expose the inherited effective value."""

    kind: Literal["override_delete"] = field(default="override_delete", init=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class OrgRoleMutation(_KeyedMutation):
    """Resolved organization role set."""

    org_id: int
    role: MembershipRole = field(repr=False)
    kind: Literal["org_role"] = field(default="org_role", init=False)

    def __post_init__(self) -> None:
        _KeyedMutation.__post_init__(self)
        _positive_id(self.org_id)
        _role(self.role)


@dataclass(frozen=True, slots=True, kw_only=True)
class TeamRoleMutation(_KeyedMutation):
    """Resolved team role set."""

    team_id: int
    role: MembershipRole = field(repr=False)
    kind: Literal["team_role"] = field(default="team_role", init=False)

    def __post_init__(self) -> None:
        _KeyedMutation.__post_init__(self)
        _positive_id(self.team_id)
        _role(self.role)


@dataclass(frozen=True, slots=True, kw_only=True)
class TeamMembershipMutation(_KeyedMutation):
    """Resolved membership add/remove, with no open operation mapping."""

    team_id: int
    action: Literal["add", "remove"]
    role: MembershipRole | None = field(default=None, repr=False)
    kind: Literal["team_membership"] = field(default="team_membership", init=False)

    def __post_init__(self) -> None:
        _KeyedMutation.__post_init__(self)
        _positive_id(self.team_id)
        if type(self.action) is not str or self.action not in {"add", "remove"}:
            raise ValueError("Invalid profile membership action")
        if self.action == "add":
            _role(self.role)
        elif self.role is not None:
            raise ValueError("Invalid profile membership removal role")


Mutation: TypeAlias = (
    UserFieldMutation
    | TouchUserVersionMutation
    | AccountLockStateMutation
    | OverrideUpsertMutation
    | OverrideDeleteMutation
    | OrgRoleMutation
    | TeamRoleMutation
    | TeamMembershipMutation
)
_MUTATION_TYPES = (
    UserFieldMutation,
    TouchUserVersionMutation,
    AccountLockStateMutation,
    OverrideUpsertMutation,
    OverrideDeleteMutation,
    OrgRoleMutation,
    TeamRoleMutation,
    TeamMembershipMutation,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SetEvaluationLimits:
    """Required complete-state handler capability; not emitted for profile limits.

    The handler folds ordered changes, including duplicates, under one reserved
    generation and performs one state write. No tier model is copied here.
    """

    user_id: int
    changes: tuple[EvaluationLimitChange, ...] = field(repr=False)
    kind: Literal["set_evaluation_limits"] = field(default="set_evaluation_limits", init=False)
    required: Literal[True] = field(default=True, init=False)

    def __post_init__(self) -> None:
        _positive_id(self.user_id)
        changes = _sequence(self.changes)
        if not changes or any(type(change) is not EvaluationLimitChange for change in changes):
            raise ValueError("Invalid evaluation limit changes")
        object.__setattr__(self, "changes", changes)


@dataclass(frozen=True, slots=True, kw_only=True)
class InvalidateStorageQuotaCache:
    """Postcommit best-effort user quota/storage cache invalidation."""

    user_id: int
    kind: Literal["invalidate_storage_quota_cache"] = field(default="invalidate_storage_quota_cache", init=False)
    required: Literal[False] = field(default=False, init=False)

    def __post_init__(self) -> None:
        _positive_id(self.user_id)


Effect: TypeAlias = SetEvaluationLimits | InvalidateStorageQuotaCache


@dataclass(frozen=True, slots=True, kw_only=True)
class ProfileRejection:
    """Request-ordered key and stable reason, without submitted value or text."""

    key: str = field(repr=False)
    ordinal: int
    code: ProfileErrorCode

    def __post_init__(self) -> None:
        _input_key(self.key)
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("Invalid profile update ordinal")
        if type(self.code) is not ProfileErrorCode:
            raise ValueError("Invalid profile rejection code")


def _rejections(value: object) -> tuple[ProfileRejection, ...]:
    result = _sequence(value)
    if any(type(item) is not ProfileRejection for item in result):
        raise TypeError("Invalid profile rejections")
    ordinals = tuple(item.ordinal for item in result)
    if ordinals != tuple(sorted(set(ordinals))):
        raise ValueError("Invalid profile rejection order")
    return result


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanAccepted:
    """Normalized executable plan, never a retained raw command.

    Dry runs may inspect this same plan but do not execute it. A no-op storage
    result does not remove the sole final touch of a nonempty accepted plan.
    """

    context: ExecutionContext = field(repr=False)
    mutations: tuple[Mutation, ...] = field(default=(), repr=False)
    effects: tuple[Effect, ...] = field(default=(), repr=False)
    accepted_keys: tuple[str, ...] = field(default=(), repr=False)
    rejections: tuple[ProfileRejection, ...] = field(default=(), repr=False)
    kind: Literal["accepted"] = field(default="accepted", init=False)

    def __post_init__(self) -> None:
        if type(self.context) is not ExecutionContext:
            raise TypeError("Invalid profile execution context")
        keys = _strings(self.accepted_keys)
        mutations = _sequence(self.mutations)
        effects = _sequence(self.effects)
        if any(type(item) not in _MUTATION_TYPES for item in mutations):
            raise TypeError("Invalid profile mutation")
        if any(type(item) not in (SetEvaluationLimits, InvalidateStorageQuotaCache) for item in effects):
            raise TypeError("Invalid profile effect")
        if any(item.user_id != self.context.target_user_id for item in effects):
            raise ValueError("Invalid profile effect target")
        if _rejections(self.rejections):
            raise ValueError("Accepted profile plan cannot contain rejections")
        if not keys:
            if mutations or effects:
                raise ValueError("Empty profile plan cannot contain work")
        else:
            touches = sum(type(item) is TouchUserVersionMutation for item in mutations)
            if touches != 1 or type(mutations[-1]) is not TouchUserVersionMutation:
                raise ValueError("Profile plan requires one final version touch")
            keyed = mutations[:-1]
            if tuple(item.key for item in keyed) != keys:
                raise ValueError("Profile plan keys must match ordered mutations")
            ordinals = tuple(item.ordinal for item in keyed)
            if ordinals != tuple(sorted(set(ordinals))):
                raise ValueError("Invalid profile mutation order")
        object.__setattr__(self, "accepted_keys", keys)
        object.__setattr__(self, "mutations", mutations)
        object.__setattr__(self, "effects", effects)
        object.__setattr__(self, "rejections", ())


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanRejected:
    """All-or-nothing planning rejection with ordered compatibility diagnostics."""

    accepted_keys: tuple[str, ...] = field(default=(), repr=False)
    rejections: tuple[ProfileRejection, ...] = field(default=(), repr=False)
    failure_code: ProfileFailureCode = field(init=False)
    kind: Literal["rejected"] = field(default="rejected", init=False)

    def __post_init__(self) -> None:
        rejections = _rejections(self.rejections)
        if not rejections:
            raise ValueError("Rejected profile plan requires rejections")
        object.__setattr__(self, "accepted_keys", _strings(self.accepted_keys))
        object.__setattr__(self, "rejections", rejections)
        object.__setattr__(self, "failure_code", classify_profile_rejections(item.code for item in rejections))


PlanDecision: TypeAlias = PlanAccepted | PlanRejected


@dataclass(frozen=True, slots=True, kw_only=True)
class EmailChangeReceipt:
    """The two stored addresses used for a notice after confirmed commit."""

    previous_email: str = field(repr=False)
    new_email: str = field(repr=False)

    def __post_init__(self) -> None:
        _text(self.previous_email)
        _text(self.new_email)
        if self.previous_email.strip().lower() == self.new_email.strip().lower():
            raise ValueError("Unchanged email does not need a notice")


@dataclass(frozen=True, slots=True, kw_only=True)
class ProfileCommandResult:
    """Domain result; only confirmed success can report applied keys."""

    outcome: ProfileOutcome
    profile_version: datetime | None = None
    accepted_keys: tuple[str, ...] = field(default=(), repr=False)
    applied_keys: tuple[str, ...] = field(default=(), repr=False)
    rejections: tuple[ProfileRejection, ...] = field(default=(), repr=False)
    failure_code: ProfileFailureCode | None = None
    retry_after_seconds: int | None = None
    email_change: EmailChangeReceipt | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.outcome) is not ProfileOutcome:
            raise ValueError("Invalid profile outcome")
        accepted = _strings(self.accepted_keys)
        applied = _strings(self.applied_keys)
        rejections = _rejections(self.rejections)
        successful = self.outcome in {ProfileOutcome.SUCCESS, ProfileOutcome.DRY_RUN_ACCEPTED}
        if successful:
            if self.failure_code is not None or rejections:
                raise ValueError("Successful profile result cannot contain failure")
        elif type(self.failure_code) is not ProfileFailureCode:
            raise ValueError("Failed profile result requires a domain failure code")
        if self.outcome is ProfileOutcome.SUCCESS:
            if applied != accepted:
                raise ValueError("Committed profile keys must match accepted keys")
        elif applied:
            raise ValueError("Uncommitted profile result cannot contain applied keys")
        if self.email_change is not None and (
            type(self.email_change) is not EmailChangeReceipt
            or self.outcome is not ProfileOutcome.SUCCESS
            or "identity.email" not in applied
        ):
            raise ValueError("Invalid profile email change receipt")
        fixed_codes = {
            ProfileOutcome.VERSION_CONFLICT: ProfileFailureCode.VERSION_MISMATCH,
            ProfileOutcome.CONCURRENCY_CONFLICT: ProfileFailureCode.CONCURRENCY_CONFLICT,
            ProfileOutcome.DATABASE_BUSY: ProfileFailureCode.DATABASE_BUSY,
            ProfileOutcome.REQUIRED_EFFECT_FAILED: ProfileFailureCode.REQUIRED_EFFECT_FAILED,
        }
        if self.outcome in fixed_codes and self.failure_code is not fixed_codes[self.outcome]:
            raise ValueError("Inconsistent profile failure code")
        if self.outcome is ProfileOutcome.PLAN_REJECTED:
            expected = classify_profile_rejections(item.code for item in rejections)
            if expected is None or self.failure_code is not expected:
                raise ValueError("Inconsistent profile plan rejection")
        retry = self.retry_after_seconds
        if retry is not None:
            if self.outcome is not ProfileOutcome.DATABASE_BUSY or type(retry) is not int or retry < 0:
                raise ValueError("Invalid profile retry interval")
        if self.profile_version is not None:
            object.__setattr__(self, "profile_version", _utc(self.profile_version))
        object.__setattr__(self, "accepted_keys", accepted)
        object.__setattr__(self, "applied_keys", applied)
        object.__setattr__(self, "rejections", rejections)
