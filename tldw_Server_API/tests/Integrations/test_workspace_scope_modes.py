"""Workspace desk scope selection using the validated AuthNZ settings model."""

import secrets
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import integrations_control_plane as desk
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(("mode", "claims", "expected"), [
    ("single_user", {}, (1, "org", 1)),
    ("multi_user", {}, "An active org scope is required"),
    ("multi_user", {"org_ids": [7, 9]}, "An active org scope is required"),
    ("single_user", {"org_ids": [7], "team_ids": [8]}, (7, "org", 7)),
    ("multi_user", {"org_ids": [7], "team_ids": [8]}, "An active org/team scope is required"),
    ("multi_user", {"org_ids": [7], "team_ids": [8], "active_team_id": 8}, (7, "team", 8)),
    ("multi_user", {"org_ids": [7], "team_ids": [8], "active_team_id": 9}, "An active org/team scope is required"),
])
def test_workspace_scope_by_mode(monkeypatch, mode, claims, expected):
    settings = Settings(_env_file=None, AUTH_MODE=mode, JWT_SECRET_KEY=secrets.token_urlsafe(48))
    assert settings.AUTH_MODE == mode
    monkeypatch.setattr(desk, "get_settings", lambda: settings)
    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"], **claims)
    service = AsyncMock()
    service.build_workspace_overview.return_value = desk.IntegrationOverviewResponse(scope="workspace")
    app = FastAPI()
    app.include_router(desk.router, prefix="/api/v1")
    app.dependency_overrides[desk.get_auth_principal] = lambda: principal
    app.dependency_overrides[desk.get_integrations_control_plane_service] = lambda: service

    with TestClient(app) as client:
        response = client.get("/api/v1/integrations/workspace")
    if isinstance(expected, str):
        assert response.status_code == 400
        assert response.json()["detail"] == expected
        service.build_workspace_overview.assert_not_awaited()
    else:
        assert response.status_code == 200
        org_id, scope_type, scope_id = expected
        service.build_workspace_overview.assert_awaited_once_with(
            org_id=org_id, scope_type=scope_type, scope_id=scope_id,
        )
