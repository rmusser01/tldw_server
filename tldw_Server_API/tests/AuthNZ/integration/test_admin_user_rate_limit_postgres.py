"""Exercise the admin user rate-limit routes on the shared PostgreSQL fixture."""

from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.admin import admin_rate_limits
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


@pytest.mark.integration
@pytest.mark.asyncio
async def test_user_rate_limit_update_postgres(test_db_pool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A permitted write still reaches the PostgreSQL upsert and scoped read."""
    user_id = await ensure_test_user(test_db_pool, "rate-limit-target")
    app = FastAPI()
    app.include_router(admin_rate_limits.router, prefix="/admin")
    principal = AuthPrincipal(kind="user", user_id=7, roles=["admin"])
    app.dependency_overrides[admin_rate_limits.get_auth_principal] = lambda: principal
    monkeypatch.setattr(admin_rate_limits, "_enforce_admin_user_scope", AsyncMock())
    monkeypatch.setattr(admin_rate_limits, "_get_is_postgres_backend_fn", lambda: AsyncMock(return_value=True))
    route = f"/admin/users/{user_id}/rate-limits"
    async with test_db_pool.transaction() as conn:
        app.dependency_overrides[admin_rate_limits.get_db_transaction] = lambda: conn
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for limit in (40, 60):
                body = {"resource": "api.default", "limit_per_min": limit, "burst": 6}
                response = await client.post(route, json=body)
                assert response.status_code == 200
                assert response.json() == {"scope": "user", "id": user_id, **body}
            assert (await client.get(route)).json() == [response.json()]
