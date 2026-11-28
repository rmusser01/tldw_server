"""Shared, I/O-free profile validation and payload parsing.

Catalog entries are supplied by the caller. ``frozen=True`` deliberately opts
into the command's mapping proxies and tuples; legacy API callers retain their
dict/list boundary. Membership resolution and authorization stay with callers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from types import MappingProxyType
from typing import Any, Literal, Protocol

from pydantic import EmailStr, TypeAdapter, ValidationError

from .contracts import freeze_value


class CatalogEntry(Protocol):
    """Only catalog data needed by policy, not its configuration loader."""

    key: str
    type: str
    editable_by: Iterable[str]
    enum: Iterable[Any] | None
    minimum: float | None
    maximum: float | None


class MembershipContext(Protocol):
    """Structural scope data shared by the legacy facade and frozen planner."""

    target_org_roles: Mapping[int, str]
    target_team_roles: Mapping[int, str]
    target_team_orgs: Mapping[int, int]
    actor_org_roles: Mapping[int, str]
    actor_team_roles: Mapping[int, str]


class ActiveScope(Protocol):
    active_org_id: int | None
    active_team_id: int | None


def actor_can_access_org(context: MembershipContext, *, org_id: int) -> bool:
    """Preserve existing organization owner/admin scope access."""
    return context.actor_org_roles.get(org_id, "").strip().lower() in {"owner", "admin"}


def actor_can_access_team(
    context: MembershipContext,
    *,
    team_id: int,
    team_org_id: int | None = None,
) -> bool:
    """Team authority or authority over its persisted parent grants access."""
    if context.actor_team_roles.get(team_id, "").strip().lower() in {"owner", "admin", "lead"}:
        return True
    org_id = team_org_id if team_org_id is not None else context.target_team_orgs.get(team_id)
    return org_id is not None and actor_can_access_org(context, org_id=org_id)


def resolve_org_id(
    context: MembershipContext,
    *,
    scope: ActiveScope | None,
    is_platform_admin: bool,
) -> int:
    """Resolve the legacy active/shared/single organization scope precedence."""
    target_org_ids = set(context.target_org_roles)
    if not target_org_ids:
        raise ValueError("membership_not_found")
    active_org_id = scope.active_org_id if scope else None
    if active_org_id is not None:
        org_id = int(active_org_id)
        if org_id not in target_org_ids:
            raise ValueError("membership_not_found")
        if not is_platform_admin and not actor_can_access_org(context, org_id=org_id):
            raise ValueError("forbidden_scope")
        return org_id
    shared_orgs = {org_id for org_id in target_org_ids if actor_can_access_org(context, org_id=org_id)}
    if shared_orgs:
        if len(shared_orgs) == 1:
            return next(iter(shared_orgs))
        raise ValueError("ambiguous_org_membership")
    if len(target_org_ids) == 1:
        if not is_platform_admin:
            raise ValueError("forbidden_scope")
        return next(iter(target_org_ids))
    raise ValueError("ambiguous_org_membership")


def resolve_team_id(
    context: MembershipContext,
    *,
    scope: ActiveScope | None,
    is_platform_admin: bool,
) -> int:
    """Resolve the legacy active/shared/single team scope precedence."""
    target_team_ids = set(context.target_team_roles)
    if not target_team_ids:
        raise ValueError("membership_not_found")
    active_team_id = scope.active_team_id if scope else None
    if active_team_id is not None:
        team_id = int(active_team_id)
        if team_id not in target_team_ids:
            raise ValueError("membership_not_found")
        if not is_platform_admin and not actor_can_access_team(context, team_id=team_id):
            raise ValueError("forbidden_scope")
        return team_id
    shared_teams = target_team_ids & set(context.actor_team_roles)
    if shared_teams:
        if len(shared_teams) == 1:
            return next(iter(shared_teams))
        raise ValueError("ambiguous_team_membership")
    if len(target_team_ids) == 1:
        team_id = next(iter(target_team_ids))
        if not is_platform_admin and not actor_can_access_team(context, team_id=team_id):
            raise ValueError("forbidden_scope")
        return team_id
    raise ValueError("ambiguous_team_membership")


def normalize_roles(roles: Iterable[str]) -> set[str]:
    """Normalize actor roles with existing admin implications, never user."""
    normalized = {str(role).strip().lower() for role in roles if role}
    if "admin" in normalized:
        normalized.update({"org_admin", "team_admin", "platform_admin"})
    return normalized


def can_edit(entry: CatalogEntry, roles: Set[str]) -> bool:
    """Match normalized actor roles without a blanket administrator bypass."""
    entry_roles = {str(role).strip() for role in (entry.editable_by or []) if role}
    return bool(entry_roles & roles)


def is_override_delete(key: str, value: Any) -> bool:
    """Null deletes only personal preferences and layered limit overrides."""
    return value is None and key.startswith(("preferences.", "limits."))


def validate_update(
    entry: CatalogEntry | None,
    value: Any,
    roles: Set[str],
    *,
    frozen: bool = False,
) -> tuple[bool, Any, str | None]:
    """Apply catalog-stage precedence; email and scope parsing are separate.

    The facade must retain its existing batch-abort and write-stage ordering.
    In particular email diagnostics are produced when its key is processed,
    not during membership batch preparation.
    """
    if entry is None:
        return False, None, "unknown_key"
    if not can_edit(entry, roles):
        return False, None, "forbidden"
    if value is None:
        if is_override_delete(entry.key, value):
            return True, None, None
        return False, None, "null_not_allowed"
    return validate_value(entry, value, frozen=frozen)


def _is_mapping(value: Any, frozen: bool) -> bool:
    return isinstance(value, dict) or (frozen and isinstance(value, MappingProxyType))


def validate_value(
    entry: CatalogEntry,
    value: Any,
    *,
    frozen: bool = False,
) -> tuple[bool, Any, str | None]:
    """Validate existing enum/type/boundary rules without scalar coercion."""
    if entry.key in {"memberships.orgs.role", "memberships.teams.role"}:
        mapping = _is_mapping(value, frozen)
        if mapping and "role" not in value:
            return False, None, "invalid_membership_payload"
        role = value.get("role") if mapping else value
        if not isinstance(role, str):
            return False, None, "invalid_value"
        role = role.strip().lower()
        if role not in {"owner", "admin", "lead", "member"} or (entry.enum and role not in entry.enum):
            return False, None, "enum_violation"
        if mapping:
            normalized = {**value, "role": role}
            if isinstance(value, MappingProxyType):
                normalized = MappingProxyType(normalized)
            return True, normalized, None
        return True, role, None

    if entry.enum:
        # JSON enum comparisons must treat frozen arrays like submitted lists.
        allowed = (freeze_value(item) for item in entry.enum) if frozen else entry.enum
        if value not in allowed:
            return False, None, "enum_violation"

    if entry.type == "string":
        if not isinstance(value, str):
            return False, None, "type_mismatch"
        return True, value, None
    if entry.type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, None, "type_mismatch"
        return validate_numeric(entry, value)
    if entry.type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, None, "type_mismatch"
        return validate_numeric(entry, float(value))
    if entry.type == "boolean":
        if not isinstance(value, bool):
            return False, None, "type_mismatch"
        return True, value, None
    if entry.type == "json":
        if not (_is_mapping(value, frozen) or isinstance(value, list) or (frozen and isinstance(value, tuple))):
            return False, None, "type_mismatch"
        return True, value, None
    return False, None, "unsupported_type"


def validate_numeric(entry: CatalogEntry, value: float) -> tuple[bool, Any, str | None]:
    """Check inclusive numeric bounds, keeping legacy integer/float results."""
    if entry.minimum is not None and value < entry.minimum:
        return False, None, "min_violation"
    if entry.maximum is not None and value > entry.maximum:
        return False, None, "max_violation"
    if entry.type == "integer":
        return True, int(value), None
    return True, value, None


def normalize_email(value: Any) -> str:
    """Validate with the existing Pydantic email rules and lowercase storage."""
    try:
        email = TypeAdapter(EmailStr).validate_python(value)
    except ValidationError as exc:
        raise ValueError("invalid_email") from exc
    return str(email).lower()


def parse_scoped_role_payload(
    value: Any,
    *,
    scope: Literal["org", "team"],
    frozen: bool = False,
) -> tuple[int | None, Any]:
    """Parse an optional explicit scope ID; role validation precedes this step."""
    if not _is_mapping(value, frozen):
        return None, value
    id_key = f"{scope}_id"
    if id_key not in value or "role" not in value:
        raise ValueError("invalid_membership_payload")
    try:
        scope_id = int(value.get(id_key))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid_{scope}_id") from exc
    return scope_id, value.get("role")


def parse_team_membership_payload(value: Any, *, frozen: bool = False) -> tuple[int, str, str | None]:
    """Parse the legacy team action; the membership writer validates its role."""
    if not _is_mapping(value, frozen):
        raise ValueError("invalid_team_membership")
    raw_team_id = value.get("team_id")
    try:
        team_id = int(raw_team_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_team_id") from exc
    action = str(value.get("action") or "").strip().lower()
    if action not in {"add", "remove"}:
        raise ValueError("invalid_team_action")
    role = value.get("role")
    role_value = str(role).strip().lower() if role is not None else None
    return team_id, action, role_value
