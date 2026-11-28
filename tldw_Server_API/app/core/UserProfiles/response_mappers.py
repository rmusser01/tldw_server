"""
Response mapping helpers for UserProfiles command flows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

from tldw_Server_API.app.core.email_change_contract import EMAIL_CHANGE_REFUSAL_DETAILS

from .pipeline.contracts import FrozenValue, ProfileCommandResult, freeze_value
from .pipeline.error_mapping import ProfileErrorCode, ProfileFailureCode, ProfileOutcome


@dataclass(frozen=True, slots=True, kw_only=True)
class LegacyUpdateDecision:
    """V1/admin policy, not a serialized response or audit instruction.

    A missing error_code on failure means plain busy detail or delegation to
    the existing global handler, never a legacy profile error envelope.
    """

    status_code: int = 200
    profile_version: datetime | None = None
    applied: tuple[str, ...] = field(default=(), repr=False)
    skipped: tuple[Mapping[str, str], ...] = field(default=(), repr=False)
    error_code: str | None = None
    detail: str | None = None
    retry_after_seconds: int | None = None
    use_global_error_handler: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "applied", tuple(self.applied))
        object.__setattr__(self, "skipped", freeze_value(self.skipped))


@dataclass(frozen=True, slots=True, kw_only=True)
class V2UpdateDecision:
    """V2 success fields, nested profile detail, or non-profile failure policy."""

    status_code: int = 200
    profile_version: datetime | None = None
    applied: tuple[str, ...] = field(default=(), repr=False)
    detail: Mapping[str, FrozenValue] | str | None = field(default=None, repr=False)
    retry_after_seconds: int | None = None
    use_global_error_handler: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "applied", tuple(self.applied))
        object.__setattr__(self, "detail", freeze_value(self.detail))


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatbooksRestoreDecision:
    """Only committed success permits the workflow to report restored counts."""

    accepted: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class DeprecatedEmailDecision:
    """Email-only policy; user response construction and headers stay outside."""

    status_code: int = 200
    detail: str | None = None
    retry_after_seconds: int | None = None
    apply_deprecation_headers: bool = False
    error_code: str | None = None


_BUSY_DETAIL = "Authentication database is busy. Please retry shortly."
_FAILURE_POLICY = {
    ProfileFailureCode.UNKNOWN_KEY: (400, "One or more keys are not recognized"),
    ProfileFailureCode.INVALID: (422, "One or more updates failed validation"),
    ProfileFailureCode.FORBIDDEN: (403, "Caller cannot edit one or more fields"),
    ProfileFailureCode.NOT_FOUND: (404, "Target resource not found"),
    ProfileFailureCode.VERSION_MISMATCH: (409, "profile_version_mismatch"),
    ProfileFailureCode.CONCURRENCY_CONFLICT: (409, "Profile update conflicted"),
    ProfileFailureCode.REQUIRED_EFFECT_FAILED: (503, "Profile update dependency is unavailable"),
}


def _target_user_missing(result: ProfileCommandResult) -> bool:
    return result.failure_code is ProfileFailureCode.NOT_FOUND and (
        not result.rejections or any(item.code is ProfileErrorCode.TARGET_NOT_FOUND for item in result.rejections)
    )


def _map_legacy_update(result: ProfileCommandResult) -> LegacyUpdateDecision:
    """Share v1/admin adapter policy without reclassifying domain failures."""
    if result.outcome in {ProfileOutcome.SUCCESS, ProfileOutcome.DRY_RUN_ACCEPTED}:
        return LegacyUpdateDecision(
            profile_version=result.profile_version,
            applied=(result.applied_keys if result.outcome is ProfileOutcome.SUCCESS else result.accepted_keys),
        )
    if result.failure_code is ProfileFailureCode.DATABASE_BUSY:
        return LegacyUpdateDecision(
            status_code=503,
            detail=_BUSY_DETAIL,
            retry_after_seconds=result.retry_after_seconds,
        )
    if result.failure_code is ProfileFailureCode.EXECUTION_FAILED:
        return LegacyUpdateDecision(status_code=500, use_global_error_handler=True)

    if (detail := EMAIL_CHANGE_REFUSAL_DETAILS.get(result.failure_code.value)) is not None:
        return LegacyUpdateDecision(
            status_code=403,
            error_code=result.failure_code.value,
            detail=detail,
            skipped=({"key": "identity.email", "message": result.failure_code.value},),
        )

    status_code, detail = _FAILURE_POLICY[result.failure_code]
    reasons = {item.code for item in result.rejections}
    if result.failure_code is ProfileFailureCode.INVALID:
        if ProfileErrorCode.INVALID_PAYLOAD in reasons:
            status_code, detail = 400, "Invalid profile update payload"
        elif ProfileErrorCode.INVALID_ACTION in reasons:
            status_code, detail = 400, "Invalid profile update action"
    elif _target_user_missing(result):
        detail = "Target user not found"

    if result.outcome is ProfileOutcome.VERSION_CONFLICT:
        skipped = ({"key": "profile_version", "message": "mismatch"},)
    else:
        skipped = tuple({"key": item.key, "message": item.code.value} for item in result.rejections)
    return LegacyUpdateDecision(
        status_code=status_code,
        error_code=result.failure_code.value,
        detail=detail,
        skipped=skipped,
    )


def map_v1_self_update(result: ProfileCommandResult) -> LegacyUpdateDecision:
    """Prepare the legacy self response without serializing its transport."""
    return _map_legacy_update(result)


def map_v2_self_update(result: ProfileCommandResult) -> V2UpdateDecision:
    """Use nested profile detail, but preserve plain busy/global error paths."""
    legacy = _map_legacy_update(result)
    detail = legacy.detail
    if legacy.error_code is not None:
        detail = {"error_code": legacy.error_code, "detail": legacy.detail, "errors": legacy.skipped}
    return V2UpdateDecision(
        status_code=legacy.status_code,
        profile_version=result.profile_version,
        applied=legacy.applied,
        detail=detail,
        retry_after_seconds=legacy.retry_after_seconds,
        use_global_error_handler=legacy.use_global_error_handler,
    )


def map_admin_single_update(result: ProfileCommandResult) -> LegacyUpdateDecision:
    """Prepare the admin single response; audit metadata remains caller-owned."""
    return _map_legacy_update(result)


def map_chatbooks_restore(result: ProfileCommandResult) -> ChatbooksRestoreDecision:
    """Let the workflow retain its existing generic failure and count policy."""
    return ChatbooksRestoreDecision(accepted=result.outcome is ProfileOutcome.SUCCESS)


def map_deprecated_email_update(result: ProfileCommandResult) -> DeprecatedEmailDecision:
    """Preserve email-only sanitized failures and success-only deprecation."""
    if result.outcome is ProfileOutcome.SUCCESS:
        return DeprecatedEmailDecision(apply_deprecation_headers=True)
    if result.failure_code is not None and (
        detail := EMAIL_CHANGE_REFUSAL_DETAILS.get(result.failure_code.value)
    ) is not None:
        return DeprecatedEmailDecision(status_code=403, error_code=result.failure_code.value, detail=detail)
    if result.failure_code is ProfileFailureCode.DATABASE_BUSY:
        return DeprecatedEmailDecision(
            status_code=503,
            detail=_BUSY_DETAIL,
            retry_after_seconds=result.retry_after_seconds,
        )
    if _target_user_missing(result):
        return DeprecatedEmailDecision(status_code=404, detail="User not found")
    return DeprecatedEmailDecision(status_code=500, detail="Failed to update profile")
