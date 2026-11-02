"""Stable domain taxonomy, independent of response adapters and legacy bulk.

Command precedence is initial version mismatch, planner rejection, locked
version conflict, execution/required-effect failure, then transaction exit.
Phase observation is private to the command service. Planner classification
below is independent of diagnostic request order.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum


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


# Preserve deterministic legacy domain ordering, not the legacy transport map.
PLANNER_CODE_PRECEDENCE = (
    ProfileErrorCode.TEAM_NOT_FOUND,
    ProfileErrorCode.ORG_NOT_FOUND,
    ProfileErrorCode.TARGET_NOT_FOUND,
    ProfileErrorCode.VERSION_MISMATCH,
    ProfileErrorCode.FORBIDDEN_KEY,
    ProfileErrorCode.FORBIDDEN_SCOPE,
    ProfileErrorCode.FORBIDDEN_ROLE_ESCALATION,
    ProfileErrorCode.UNKNOWN_KEY,
    ProfileErrorCode.UNSUPPORTED_KEY,
    ProfileErrorCode.INVALID_PAYLOAD,
    ProfileErrorCode.INVALID_ACTION,
    ProfileErrorCode.MEMBERSHIP_NOT_FOUND,
    ProfileErrorCode.INVALID_VALUE,
    ProfileErrorCode.TYPE_MISMATCH,
    ProfileErrorCode.ENUM_VIOLATION,
    ProfileErrorCode.MIN_VIOLATION,
    ProfileErrorCode.MAX_VIOLATION,
    ProfileErrorCode.INVALID_ROLE,
)


def failure_code_for(code: ProfileErrorCode) -> ProfileFailureCode:
    """Classify a closed domain reason, including membership-not-found (R11)."""
    if type(code) is not ProfileErrorCode:
        raise ValueError("Invalid profile rejection code")
    if code in {
        ProfileErrorCode.TEAM_NOT_FOUND,
        ProfileErrorCode.ORG_NOT_FOUND,
        ProfileErrorCode.TARGET_NOT_FOUND,
        ProfileErrorCode.MEMBERSHIP_NOT_FOUND,
    }:
        return ProfileFailureCode.NOT_FOUND
    if code is ProfileErrorCode.VERSION_MISMATCH:
        return ProfileFailureCode.VERSION_MISMATCH
    if code in {
        ProfileErrorCode.FORBIDDEN_KEY,
        ProfileErrorCode.FORBIDDEN_SCOPE,
        ProfileErrorCode.FORBIDDEN_ROLE_ESCALATION,
    }:
        return ProfileFailureCode.FORBIDDEN
    if code in {ProfileErrorCode.UNKNOWN_KEY, ProfileErrorCode.UNSUPPORTED_KEY}:
        return ProfileFailureCode.UNKNOWN_KEY
    return ProfileFailureCode.INVALID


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
