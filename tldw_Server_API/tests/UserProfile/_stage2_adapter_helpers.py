"""Translate historical transport fixtures to typed results, not production policy."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileCommandResult, ProfileRejection
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import (
    ProfileErrorCode,
    ProfileFailureCode,
    ProfileOutcome,
)


@dataclass(frozen=True)
class TransportResult:
    """Historical input literals only, never a production command result."""

    status_code: int = 200
    profile_version: datetime | None = None
    applied: tuple[str, ...] = ()
    skipped: tuple[Mapping[str, str], ...] = ()
    error_code: str | None = None
    detail: str | None = None


def domain_fixture(result, *, dry_run=False):
    """Retain existing adapter oracles while replacing the obsolete injected DTO."""
    if result.status_code == 200:
        return ProfileCommandResult(
            outcome=ProfileOutcome.DRY_RUN_ACCEPTED if dry_run else ProfileOutcome.SUCCESS,
            profile_version=result.profile_version,
            accepted_keys=result.applied,
            applied_keys=() if dry_run else result.applied,
        )
    if result.status_code == 500:
        return ProfileCommandResult(
            outcome=ProfileOutcome.EXECUTION_FAILED, failure_code=ProfileFailureCode.EXECUTION_FAILED
        )
    if result.error_code == "profile_version_mismatch":
        return ProfileCommandResult(
            outcome=ProfileOutcome.VERSION_CONFLICT,
            failure_code=ProfileFailureCode.VERSION_MISMATCH,
            profile_version=result.profile_version,
        )
    return ProfileCommandResult(
        outcome=ProfileOutcome.PLAN_REJECTED,
        failure_code=ProfileFailureCode(result.error_code),
        rejections=tuple(
            ProfileRejection(key=item["key"], ordinal=index, code=ProfileErrorCode(item["message"]))
            for index, item in enumerate(result.skipped)
        ),
    )
