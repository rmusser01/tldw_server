"""Verify target-scope decisions at the mounted admin handlers."""

from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from tldw_Server_API.app.api.v1.endpoints import admin
from tldw_Server_API.app.api.v1.endpoints.admin import admin_rate_limits, admin_rbac
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "route", "hierarchy"),
    [
        ("GET", "/users/11/roles", False),
        ("POST", "/users/11/roles/3", True),
        ("DELETE", "/users/11/roles/3", True),
        ("GET", "/users/11/overrides", False),
        ("POST", "/users/11/rate-limits", True),
        ("POST", "/kanban/fts/optimize?user_id=11", True),
    ],
)
async def test_admin_target_denial_precedes_database_work(
    method: str, route: str, hierarchy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain the guard's response and never start the target operation."""
    app = FastAPI()
    app.include_router(admin_rbac.router, prefix="/admin")
    app.include_router(admin_rate_limits.router, prefix="/admin")
    principal = AuthPrincipal(kind="user", user_id=7, roles=["admin"])
    db = AsyncMock()
    app.dependency_overrides[admin_rbac.get_auth_principal] = lambda: principal
    app.dependency_overrides[admin_rbac.get_db_transaction] = lambda: db
    app.dependency_overrides[admin_rbac.check_rate_limit] = lambda: None
    guard = AsyncMock(side_effect=HTTPException(status_code=403, detail="Target outside scope"))
    monkeypatch.setattr(admin, "_enforce_admin_user_scope", guard)
    repo = Mock()
    kanban = Mock()
    monkeypatch.setattr(admin_rbac, "_get_rbac_repo", repo)
    monkeypatch.setattr(admin_rbac, "_get_kanban_db_for_user_id", kanban)
    body = {"resource": "api.default", "limit_per_min": 40} if route.endswith("rate-limits") else None

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.request(method, "/admin" + route, json=body)

    guard.assert_awaited_once_with(principal, 11, require_hierarchy=hierarchy)
    assert response.status_code == 403
    assert response.json() == {"detail": "Target outside scope"}
    assert not db.mock_calls
    repo.assert_not_called()
    kanban.assert_not_called()
