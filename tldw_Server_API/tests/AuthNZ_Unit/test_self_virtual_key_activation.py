"""Self-service activation windows at the HTTP boundary, with a synthetic issuer."""

import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import auth

pytestmark = pytest.mark.unit
PATH = "/api/v1/auth/virtual-key"
CHECKED_AT = datetime(2025, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def activation_client(monkeypatch):
    def principal(request: Request):
        request.state.credential_checked_at = int(CHECKED_AT.timestamp())
        return SimpleNamespace(user_id=1, username="example", roles=[], permissions=[])

    issue = Mock(return_value="synthetic")
    service = SimpleNamespace(create_virtual_access_token=issue)
    monkeypatch.setattr(auth._jwt_service, "JWTService", lambda settings: service)
    monkeypatch.setattr(auth, "_build_scope_claims", AsyncMock(return_value={"team_ids": [2]}))
    app = FastAPI()
    app.include_router(auth.router, prefix="/api/v1")
    app.dependency_overrides[auth.get_auth_principal] = principal
    app.dependency_overrides[auth.get_settings] = lambda: SimpleNamespace(AUTH_MODE="multi_user")
    with TestClient(app) as client:
        yield client, issue


@pytest.mark.parametrize(
    "value",
    [
        "",
        "invalid",
        "2025-02-30T00:00:00Z",
        "2025-01-01",
        "2025-01-01T00:00:15",
        "1735689615",
        1735689615,
        "2025-01-01T00:01:00Z",
        "2025-01-01T01:01:01+01:00",
        "2025-01-01T00:00:59.1Z",
        "2025-01-01T00:00:59.0000001Z",
    ],
)
def test_invalid_activation_rejected_before_issuance(activation_client, value):
    client, issue = activation_client
    response = client.post(PATH, json={"ttl_minutes": 1, "not_before": value})
    assert response.status_code == 422
    issue.assert_not_called()


@pytest.mark.parametrize("zone", ["UTC0", "PST8PDT"])
@pytest.mark.parametrize("value", ["2025-01-01T00:00:59Z", "2024-12-31T16:00:59-08:00"])
def test_activation_independent_of_process_timezone(activation_client, monkeypatch, zone, value):
    client, issue = activation_client
    try:
        with monkeypatch.context() as env:
            env.setenv("TZ", zone)
            if hasattr(time, "tzset"):
                time.tzset()
            response = client.post(PATH, json={"ttl_minutes": 1, "not_before": value})
    finally:
        if hasattr(time, "tzset"):
            time.tzset()
    assert response.status_code == 200
    assert issue.call_args.kwargs["additional_claims"]["nbf"] == int(CHECKED_AT.timestamp()) + 59


@pytest.mark.parametrize("activation", [{}, {"not_before": None}, {"not_before": "2025-01-01T00:00:00.1Z"}])
def test_activation_preserves_scope_and_ttl(activation_client, activation):
    client, issue = activation_client
    constraints = {
        "allowed_endpoints": ["evals.create_run"],
        "allowed_methods": ["post"],
        "allowed_paths": ["/api/v1/evaluations"],
        "max_calls": 3,
        "max_runs": 0,
    }
    response = client.post(
        PATH,
        json={
            **constraints,
            **activation,
            "ttl_minutes": 5,
            "scope": "workflows",
            "schedule_id": "example",
        },
    )
    assert response.status_code == 200
    assert response.json()["expires_at"] == "2025-01-01T00:05:00"
    args = issue.call_args.kwargs
    assert args["issued_at"] == CHECKED_AT
    assert args["ttl_minutes"] == 5
    assert args["scope"] == "workflows"
    assert args["schedule_id"] == "example"
    expected = {**constraints, "allowed_methods": ["POST"], "team_ids": [2]}
    if activation.get("not_before"):
        expected["nbf"] = int(CHECKED_AT.timestamp()) + 1
    assert args["additional_claims"] == expected


@pytest.mark.parametrize("ttl", [0, 1441])
def test_invalid_ttl_rejected_before_issuance(activation_client, ttl):
    client, issue = activation_client
    response = client.post(PATH, json={"ttl_minutes": ttl, "not_before": "2025-01-01T00:00:01Z"})
    assert response.status_code == 422
    issue.assert_not_called()
