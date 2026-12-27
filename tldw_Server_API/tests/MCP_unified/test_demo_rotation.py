"""Exercise demo login and refresh against the mounted MCP routes."""

import os
from datetime import timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint
from tldw_Server_API.app.core.MCP_unified.auth import jwt_manager
from tldw_Server_API.app.core.MCP_unified.protocol_types import metadata_has_admin_claims


@pytest.fixture
def demo_rotation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("MCP_ENABLE_DEMO_AUTH", "1")
    monkeypatch.setenv("MCP_DEMO_AUTH_SECRET", "example-for-local-fixture")
    monkeypatch.setenv("MCP_DEMO_AUTH_USER", "dev-user")
    monkeypatch.setenv("MCP_DEMO_AUTH_SUBJECT", "dev-id")
    manager = jwt_manager.JWTManager()
    monkeypatch.setattr(jwt_manager, "get_jwt_manager", lambda: manager)
    app = FastAPI()
    app.include_router(mcp_unified_endpoint.router, prefix="/api/v1")
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/mcp/auth/token",
            json={"username": "dev-user", "password": os.environ["MCP_DEMO_AUTH_SECRET"]},
        )
        assert response.status_code == 200
        yield client, manager, response.json()


def test_demo_rotation_preserves_authorized_operations(demo_rotation) -> None:
    client, manager, tokens = demo_rotation
    for _ in range(2):
        prior = tokens["refresh_token"]
        response = client.post("/api/v1/mcp/auth/refresh", json={"refresh_token": prior})
        assert response.status_code == 200
        tokens = response.json()
        claims = manager.verify_token(tokens["access_token"])
        assert metadata_has_admin_claims(claims.model_dump())
        assert (claims.sub, claims.username, claims.roles, claims.permissions) == (
            "dev-id",
            "dev-user",
            ["admin"],
            ["*"],
        )
        assert client.post("/api/v1/mcp/auth/refresh", json={"refresh_token": prior}).status_code == 401


@pytest.mark.parametrize(
    ("setting", "value", "status"),
    [
        ("MCP_ENABLE_DEMO_AUTH", "0", 501),
        ("MCP_DEMO_AUTH_USER", "different-user", 401),
        ("MCP_DEMO_AUTH_SUBJECT", "different-id", 401),
    ],
)
def test_demo_rotation_requires_current_identity(demo_rotation, monkeypatch, setting, value, status) -> None:
    client, _, tokens = demo_rotation
    monkeypatch.setenv(setting, value)
    response = client.post("/api/v1/mcp/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert response.status_code == status
    assert "access_token" not in response.json()


def test_demo_rotation_does_not_promote_ordinary_matching_subject(demo_rotation) -> None:
    client, manager, _ = demo_rotation
    ordinary, _ = manager.create_refresh_token(subject="dev-id")
    response = client.post("/api/v1/mcp/auth/refresh", json={"refresh_token": ordinary})
    assert response.status_code == 200
    claims = manager.verify_token(response.json()["access_token"])
    assert (claims.sub, claims.username, claims.roles, claims.permissions) == ("dev-id", None, [], [])


def test_demo_rotation_rejects_expired_record(demo_rotation) -> None:
    client, manager, _ = demo_rotation
    expired, token_id = manager.create_refresh_token(
        subject="dev-id", demo_username="dev-user", expires_delta=timedelta(minutes=-1)
    )
    response = client.post("/api/v1/mcp/auth/refresh", json={"refresh_token": expired, "token_id": token_id})
    assert response.status_code == 401


def test_demo_rotation_uses_current_grants(demo_rotation, monkeypatch: pytest.MonkeyPatch) -> None:
    client, manager, tokens = demo_rotation
    current = jwt_manager.TokenData(sub="dev-id", username="dev-user", roles=["user"], permissions=["read"])
    monkeypatch.setattr(mcp_unified_endpoint, "_demo_principal", lambda: current)
    response = client.post("/api/v1/mcp/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert response.status_code == 200
    claims = manager.verify_token(response.json()["access_token"])
    assert (claims.roles, claims.permissions) == (["user"], ["read"])
    assert not metadata_has_admin_claims(claims.model_dump())
