"""Stable domain taxonomy, independent of response adapters and legacy bulk.

Command precedence is initial version mismatch, planner rejection, locked
version conflict, execution/required-effect failure, then transaction exit.
Phase observation is private to the command service. Planner classification
below is independent of diagnostic request order.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from types import MappingProxyType


class _DomainCode(str, Enum):
    @classmethod
    def _missing_(cls, value: object) -> None:
        raise ValueError("Invalid profile domain code")


class ProfileOutcome(_DomainCode):
    """Transport-neutral command completion states."""

    SUCCESS = "success"
    DRY_RUN_ACCEPTED = "dry_run_accepted"
    PLAN_REJECTED = "plan_rejected"
    VERSION_CONFLICT = "version_conflict"
    CONCURRENCY_CONFLICT = "concurrency_conflict"
    DATABASE_BUSY = "database_busy"
    REQUIRED_EFFECT_FAILED = "required_effect_failed"
    EXECUTION_FAILED = "execution_failed"


class ProfileFailureCode(_DomainCode):
    """Stable top-level failure codes; adapters supply status and caller text."""

    UNKNOWN_KEY = "profile_update_unknown_key"
    INVALID = "profile_update_invalid"
    FORBIDDEN = "profile_update_forbidden"
    NOT_FOUND = "profile_update_not_found"
    VERSION_MISMATCH = "profile_version_mismatch"

    ACCOUNT_LOCKED = "account_locked"
    EMAIL_CHANGE_REQUIRES_ADMIN = "email_change_requires_admin"
    CURRENT_PASSWORD_REQUIRED = "current_password_required"
    CURRENT_PASSWORD_INVALID = "current_password_invalid"
    EMAIL_RECENTLY_RELEASED = "email_recently_released"

    CONCURRENCY_CONFLICT = "profile_update_concurrency_conflict"
    DATABASE_BUSY = "database_busy"
    REQUIRED_EFFECT_FAILED = "profile_update_dependency_unavailable"
    EXECUTION_FAILED = "profile_update_execution_failed"


class ProfileErrorCode(_DomainCode):
    """Closed, sanitized per-key rejection reasons."""

    UNKNOWN_KEY = "unknown_key"
    UNSUPPORTED_KEY = "unsupported_key"
    INVALID_PAYLOAD = "invalid_payload"
    INVALID_ACTION = "invalid_action"
    INVALID_VALUE = "invalid_value"
    TYPE_MISMATCH = "type_mismatch"
    ENUM_VIOLATION = "enum_violation"
    MIN_VIOLATION = "min_violation"
    MAX_VIOLATION = "max_violation"
    INVALID_ROLE = "invalid_role"
    FORBIDDEN_KEY = "forbidden"
    FORBIDDEN_SCOPE = "forbidden_scope"
    FORBIDDEN_ROLE_ESCALATION = "forbidden_role_escalation"
    TARGET_NOT_FOUND = "user_not_found"
    MEMBERSHIP_NOT_FOUND = "membership_not_found"
    TEAM_NOT_FOUND = "team_not_found"
    ORG_NOT_FOUND = "org_not_found"
    VERSION_MISMATCH = "profile_version_mismatch"
    NULL_NOT_ALLOWED = "null_not_allowed"
    INVALID_EMAIL = "invalid_email"
    INVALID_MEMBERSHIP_PAYLOAD = "invalid_membership_payload"
    INVALID_ORG_ID = "invalid_org_id"
    INVALID_TEAM_ID = "invalid_team_id"
    INVALID_TEAM_ACTION = "invalid_team_action"
    INVALID_TEAM_MEMBERSHIP = "invalid_team_membership"
    OWNER_REQUIRED = "owner_required"
    ORG_MEMBERSHIP_REQUIRED = "org_membership_required"
    UNSUPPORTED_TYPE = "unsupported_type"
    AMBIGUOUS_ORG_MEMBERSHIP = "ambiguous_org_membership"
    AMBIGUOUS_TEAM_MEMBERSHIP = "ambiguous_team_membership"


# Full active classifier order: early target, forbidden and unknown buckets,
# then the legacy domain fallback. Owner-required is a last-owner invariant,
# deliberately INVALID rather than part of the legacy forbidden bucket.
PLANNER_CODE_PRECEDENCE = (
    ProfileErrorCode.TARGET_NOT_FOUND,
    ProfileErrorCode.FORBIDDEN_KEY,
    ProfileErrorCode.FORBIDDEN_SCOPE,
    ProfileErrorCode.FORBIDDEN_ROLE_ESCALATION,
    ProfileErrorCode.ORG_MEMBERSHIP_REQUIRED,
    ProfileErrorCode.UNKNOWN_KEY,
    ProfileErrorCode.UNSUPPORTED_KEY,
    ProfileErrorCode.UNSUPPORTED_TYPE,
    ProfileErrorCode.TEAM_NOT_FOUND,
    ProfileErrorCode.ORG_NOT_FOUND,
    ProfileErrorCode.VERSION_MISMATCH,
    ProfileErrorCode.INVALID_PAYLOAD,
    ProfileErrorCode.INVALID_ACTION,
    ProfileErrorCode.MEMBERSHIP_NOT_FOUND,
    ProfileErrorCode.INVALID_VALUE,
    ProfileErrorCode.TYPE_MISMATCH,
    ProfileErrorCode.ENUM_VIOLATION,
    ProfileErrorCode.MIN_VIOLATION,
    ProfileErrorCode.MAX_VIOLATION,
    ProfileErrorCode.INVALID_ROLE,
    # These legacy reasons use the final INVALID fallback, not an early bucket.
    ProfileErrorCode.NULL_NOT_ALLOWED,
    ProfileErrorCode.INVALID_EMAIL,
    ProfileErrorCode.INVALID_MEMBERSHIP_PAYLOAD,
    ProfileErrorCode.INVALID_ORG_ID,
    ProfileErrorCode.INVALID_TEAM_ID,
    ProfileErrorCode.INVALID_TEAM_ACTION,
    ProfileErrorCode.INVALID_TEAM_MEMBERSHIP,
    ProfileErrorCode.OWNER_REQUIRED,
    ProfileErrorCode.AMBIGUOUS_ORG_MEMBERSHIP,
    ProfileErrorCode.AMBIGUOUS_TEAM_MEMBERSHIP,
)

_FAILURE_CODES = MappingProxyType(
    {
        ProfileErrorCode.UNKNOWN_KEY: ProfileFailureCode.UNKNOWN_KEY,
        ProfileErrorCode.UNSUPPORTED_KEY: ProfileFailureCode.UNKNOWN_KEY,
        ProfileErrorCode.UNSUPPORTED_TYPE: ProfileFailureCode.UNKNOWN_KEY,
        ProfileErrorCode.INVALID_PAYLOAD: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_ACTION: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_VALUE: ProfileFailureCode.INVALID,
        ProfileErrorCode.TYPE_MISMATCH: ProfileFailureCode.INVALID,
        ProfileErrorCode.ENUM_VIOLATION: ProfileFailureCode.INVALID,
        ProfileErrorCode.MIN_VIOLATION: ProfileFailureCode.INVALID,
        ProfileErrorCode.MAX_VIOLATION: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_ROLE: ProfileFailureCode.INVALID,
        ProfileErrorCode.NULL_NOT_ALLOWED: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_EMAIL: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_MEMBERSHIP_PAYLOAD: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_ORG_ID: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_TEAM_ID: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_TEAM_ACTION: ProfileFailureCode.INVALID,
        ProfileErrorCode.INVALID_TEAM_MEMBERSHIP: ProfileFailureCode.INVALID,
        ProfileErrorCode.AMBIGUOUS_ORG_MEMBERSHIP: ProfileFailureCode.INVALID,
        ProfileErrorCode.AMBIGUOUS_TEAM_MEMBERSHIP: ProfileFailureCode.INVALID,
        ProfileErrorCode.OWNER_REQUIRED: ProfileFailureCode.INVALID,
        ProfileErrorCode.FORBIDDEN_KEY: ProfileFailureCode.FORBIDDEN,
        ProfileErrorCode.FORBIDDEN_SCOPE: ProfileFailureCode.FORBIDDEN,
        ProfileErrorCode.FORBIDDEN_ROLE_ESCALATION: ProfileFailureCode.FORBIDDEN,
        ProfileErrorCode.ORG_MEMBERSHIP_REQUIRED: ProfileFailureCode.FORBIDDEN,
        ProfileErrorCode.TARGET_NOT_FOUND: ProfileFailureCode.NOT_FOUND,
        ProfileErrorCode.MEMBERSHIP_NOT_FOUND: ProfileFailureCode.NOT_FOUND,
        ProfileErrorCode.TEAM_NOT_FOUND: ProfileFailureCode.NOT_FOUND,
        ProfileErrorCode.ORG_NOT_FOUND: ProfileFailureCode.NOT_FOUND,
        ProfileErrorCode.VERSION_MISMATCH: ProfileFailureCode.VERSION_MISMATCH,
    }
)


def failure_code_for(code: ProfileErrorCode) -> ProfileFailureCode:
    """Classify a closed domain reason, including membership-not-found (R11)."""
    if type(code) is not ProfileErrorCode:
        raise ValueError("Invalid profile rejection code")
    return _FAILURE_CODES[code]


def classify_profile_rejections(codes: Iterable[ProfileErrorCode]) -> ProfileFailureCode | None:
    """Choose taxonomy precedence without reordering per-key diagnostics."""
    observed = set()
    for code in codes:
        if type(code) is not ProfileErrorCode:
            raise ValueError("Invalid profile rejection code")
        observed.add(code)
    for code in PLANNER_CODE_PRECEDENCE:
        if code in observed:
            return failure_code_for(code)
    return None
