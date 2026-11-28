"""Translate historical transport fixtures to typed results, not production policy."""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileCommandResult, ProfileRejection
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import (
    ProfileErrorCode,
    ProfileFailureCode,
    ProfileOutcome,
)


def profile_service_pool(service):
    """Expose an adapter double through the real published capability accessor."""
    from tldw_Server_API.app.core.UserProfiles.pipeline.composition import ProfilePipelineComposition

    pool = SimpleNamespace(_initialized=True, pool=None)
    root = ProfilePipelineComposition(pool, None, None, None)
    root.service = service
    root.ready = True
    pool._profile_pipeline_root = root
    return pool


@contextmanager
def profile_service_on_app(app, monkeypatch, service):
    """Replace the request's service view without altering the lifespan owner."""
    with monkeypatch.context() as patch:
        patch.setattr(app.state, "services", replace(app.state.services, db_pool=profile_service_pool(service)))
        yield


def stub_profile_user(monkeypatch, user):
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.services import storage_quota_service

    repo = SimpleNamespace(get_user_by_id=AsyncMock(return_value=user))
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=repo))
    monkeypatch.setattr(
        storage_quota_service, "resolved_storage_quota_mb", AsyncMock(return_value=user.get("storage_quota_mb"))
    )
    quota = SimpleNamespace(native_usage=AsyncMock(return_value={"bytes": 0}))
    monkeypatch.setattr(storage_quota_service, "get_storage_service", AsyncMock(return_value=quota))


def stub_profile_audit_sink(monkeypatch, log_event):
    from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps

    factory = AsyncMock(return_value=SimpleNamespace(log_event=log_event))
    monkeypatch.setattr(Audit_DB_Deps, "get_or_create_audit_service_for_user_id", factory)
    return factory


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
