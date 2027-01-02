"""Integration check that identity-only profile reads skip security inputs."""

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.Usage import quota_resolver
from tldw_Server_API.app.main import app


@pytest.mark.integration
def test_security_reads_only_for_requested_sections(auth_headers, monkeypatch):
    """Identity-only self and admin reads skip security tables and cold quota loads."""
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    quota_resolver.invalidate_all()
    cold_calls: list[tuple] = []

    async def _record_cold(*args, **kwargs):
        cold_calls.append(args)
        return {}

    monkeypatch.setattr(quota_resolver, "_load_limits", _record_cold)

    security_tables = ("api_keys", "sessions", "user_provider_secrets")
    seen_queries: list[str] = []

    with TestClient(app) as client:
        pool = client.portal.call(get_db_pool)
        orig_fetchall = pool.fetchall

        async def _record_fetchall(query, *args, **kwargs):
            seen_queries.append(str(query).lower())
            return await orig_fetchall(query, *args, **kwargs)

        monkeypatch.setattr(pool, "fetchall", _record_fetchall)

        url = "/api/v1/users/me/profile"
        response = client.get(url, headers=auth_headers, params={"sections": "identity"})
        assert response.status_code == 200
        uid = response.json()["user"]["id"]
        admin = f"/api/v1/admin/users/{uid}/profile"
        response = client.get(admin, headers=auth_headers, params={"sections": "identity"})
        assert response.status_code == 200
        assert cold_calls == []
        assert not any(any(tbl in q for tbl in security_tables) for q in seen_queries)

        seen_queries.clear()
        for endpoint, params in ((url, {}), (admin, {"sections": "security"})):
            response = client.get(endpoint, headers=auth_headers, params=params)
            assert response.status_code == 200
            security = response.json()["security"]
            assert isinstance(security["api_keys"], list)
            assert isinstance(security["byok_keys"], list)
            assert isinstance(security["active_sessions"], int)
        assert cold_calls == []
        assert any(any(tbl in q for tbl in security_tables) for q in seen_queries)
