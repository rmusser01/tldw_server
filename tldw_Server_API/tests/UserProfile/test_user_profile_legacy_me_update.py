"""Deprecated transport policy around the initialized, transaction-owning service."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_db_transaction
from tldw_Server_API.app.api.v1.endpoints import users
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileCommandResult
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode, ProfileOutcome
from tldw_Server_API.app.main import app
from tldw_Server_API.tests.UserProfile._stage2_adapter_helpers import profile_service_on_app


def _active_user_context():
    return {
        "id": 1,
        "username": "legacy-user",
        "email": "legacy@example.com",
        "role": "user",
        "is_active": True,
        "is_verified": True,
        "created_at": datetime.now(timezone.utc),
        "storage_quota_mb": 5120,
        "storage_used_mb": 0.0,
    }


@pytest.mark.parametrize(
    "outcome,code,status,detail,retry",
    [
        (ProfileOutcome.SUCCESS, None, 200, None, None),
        (ProfileOutcome.EXECUTION_FAILED, ProfileFailureCode.NOT_FOUND, 404, "User not found", None),
        (
            ProfileOutcome.CONCURRENCY_CONFLICT,
            ProfileFailureCode.CONCURRENCY_CONFLICT,
            500,
            "Failed to update profile",
            None,
        ),
        (ProfileOutcome.EXECUTION_FAILED, ProfileFailureCode.EXECUTION_FAILED, 500, "Failed to update profile", None),
        (
            ProfileOutcome.DATABASE_BUSY,
            ProfileFailureCode.DATABASE_BUSY,
            503,
            "Authentication database is busy. Please retry shortly.",
            0,
        ),
        (
            ProfileOutcome.DATABASE_BUSY,
            ProfileFailureCode.DATABASE_BUSY,
            503,
            "Authentication database is busy. Please retry shortly.",
            86401,
        ),
    ],
)
def test_deprecated_email_apply_only_policy(auth_headers, monkeypatch, outcome, code, status, detail, retry):
    calls = []
    messages = []
    monkeypatch.setattr(users, "logger", SimpleNamespace(info=messages.append, error=messages.append))

    class Service:
        async def apply(self, command):
            calls.append(command)
            keys = ("identity.email",) if outcome is ProfileOutcome.SUCCESS else ()
            return ProfileCommandResult(
                outcome=outcome, failure_code=code, accepted_keys=keys, applied_keys=keys, retry_after_seconds=retry
            )

    monkeypatch.setattr(users, "_resolve_user_context", AsyncMock(return_value=_active_user_context()))
    prior = dict(app.dependency_overrides)

    async def no_request_transaction():
        pytest.fail("Deprecated email acquired a request-owned transaction")
        yield

    app.dependency_overrides[get_db_transaction] = no_request_transaction
    try:
        with TestClient(app) as client:
            with profile_service_on_app(app, monkeypatch, Service()):
                response = client.put("/api/v1/users/me", headers=auth_headers, json={"email": "UPDATED@EXAMPLE.COM"})
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(prior)
    assert response.status_code == status
    assert len(calls) == 1
    assert calls[0].updates == (("identity.email", "updated@example.com"),)
    assert calls[0].roles == ("user",)
    if status == 200:
        assert response.json()["email"] == "updated@example.com"
        assert response.headers["Deprecation"] == "true"
        assert response.json()["successor"] == "/api/v1/users/me/profile"
    else:
        assert response.json() == {"detail": detail}
        assert "Deprecation" not in response.headers and "Sunset" not in response.headers
    assert response.headers.get("Retry-After") == (str(retry) if retry is not None else None)
    assert messages == (["User profile email updated"] if status == 200 else [])


@pytest.mark.parametrize(
    "request_json,status",
    [({}, 400), ({"email": None}, 400), ({"email": "legacy@example.com"}, 400), ({"email": "not-an-email"}, 422)],
)
def test_deprecated_email_external_guards_do_not_apply(auth_headers, monkeypatch, request_json, status):
    monkeypatch.setattr(users, "_resolve_user_context", AsyncMock(return_value=_active_user_context()))
    service = SimpleNamespace(apply=AsyncMock(side_effect=AssertionError("guard called command")))
    with TestClient(app) as client:
        with profile_service_on_app(app, monkeypatch, service):
            response = client.put("/api/v1/users/me", headers=auth_headers, json=request_json)
    assert response.status_code == status
    assert "Deprecation" not in response.headers
    service.apply.assert_not_awaited()


def test_deprecated_email_disabled_has_no_deprecation_headers(auth_headers, monkeypatch):
    monkeypatch.setenv("ENABLE_LEGACY_USER_ME_ENDPOINTS", "false")
    with TestClient(app) as client:
        response = client.put("/api/v1/users/me", headers=auth_headers, json={"email": "new@example.com"})
    assert response.status_code == 410
    assert "Deprecation" not in response.headers
