"""Admin dependency health checks must include a real database operation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_system
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.services import admin_acp_sessions_service, admin_system_service

pytestmark = pytest.mark.integration


@pytest.fixture
def acp(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Record the independent ACP check for every database outcome."""
    sessions = AsyncMock(return_value=([], 4))
    monkeypatch.setattr(
        admin_acp_sessions_service,
        "get_acp_session_store",
        AsyncMock(return_value=SimpleNamespace(list_sessions=sessions)),
    )
    return sessions


@pytest.mark.parametrize("outcome", ["healthy", "failed", "missing", "empty", "timeout"])
async def test_health_checks_cached_pool_and_preserves_acp(
    monkeypatch: pytest.MonkeyPatch, acp: AsyncMock, outcome: str
) -> None:
    """Measure a completed probe and return a bounded failure without leaking driver errors."""
    cancelled = asyncio.Event()

    async def query(statement: str) -> int | None:
        if outcome == "failed":
            raise RuntimeError("private database error")
        if outcome == "timeout":
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        await asyncio.sleep(0.01)
        return None if outcome == "empty" else 1

    probe = AsyncMock(side_effect=query)
    pool = None if outcome == "missing" else SimpleNamespace(fetchval=probe)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(admin_system_service, "_DB_HEALTH_TIMEOUT_SECONDS", 0.1)
    app = FastAPI()
    app.include_router(admin_system.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin_system.get_auth_principal] = lambda: object()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await asyncio.wait_for(client.get("/api/v1/admin/dependencies/health"), 2)

    assert response.status_code == 200
    payload = response.json()
    db, sessions = payload["dependencies"]
    assert sessions["name"] == "ACP Sessions"
    assert sessions["status"] == "healthy" and sessions["detail"] == "4 sessions"
    acp.assert_awaited_once_with(limit=0, offset=0)
    assert db["name"] == "Database"
    assert db["status"] == ("healthy" if outcome == "healthy" else "down")
    assert payload["status"] == ("healthy" if outcome == "healthy" else "degraded")
    assert db["latency_ms"] >= 0
    if outcome != "missing":
        probe.assert_awaited_once_with("SELECT 1")
    if outcome == "healthy":
        assert db["latency_ms"] >= 9
    elif outcome == "timeout":
        assert cancelled.is_set()
        assert "timed out" in db["error"].lower()
    else:
        assert db["error"] and "private" not in response.text
