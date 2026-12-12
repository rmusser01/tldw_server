"""Storage-backed checks for scoped admin error counts."""

import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_system
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import admin_scope_service
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


def mounted_app(pool: DatabasePool) -> FastAPI:
    """Inject only the temporary database and caller."""

    async def transaction():
        async with pool.transaction() as db:
            yield db

    app = FastAPI()
    app.include_router(admin_system.router, prefix="/api/v1/admin")
    app.dependency_overrides[admin_system.get_db_transaction] = transaction
    app.dependency_overrides[admin_system.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=88)
    return app


async def check_counts(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A user in both allowed organizations contributes each action exactly once."""
    member = await ensure_test_user(pool, "audit-member")
    other = await ensure_test_user(pool, "audit-other")
    context = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    repo = AuthnzOrgsTeamsRepo(pool)
    allowed = []
    for index, owner in enumerate((member, member, other)):
        organization = await repo.create_organization_with_owner_membership(
            name=f"Audit {index}", owner_user_id=owner, context=context
        )
        if owner == member:
            allowed.append(int(organization["id"]))

    insert = "INSERT INTO audit_logs (user_id, action) VALUES (?, ?)"
    for i in range(53):
        await pool.execute(insert, member, f"action_{i}_failed")
    for _ in range(3):
        await pool.execute(insert, member, "read_denied")
    await pool.execute(insert, member, "file_read_succeeded")
    await pool.execute(insert, other, "external_error")
    old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=3)
    await pool.execute(
        "INSERT INTO audit_logs (user_id, action, created_at) VALUES (?, ?, ?)",
        member,
        "historical_error",
        old if pool.pool is not None else old.isoformat(),
    )

    scope = AsyncMock(return_value=allowed)
    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", scope)
    path = "/api/v1/admin/errors/breakdown"
    async with AsyncClient(transport=ASGITransport(app=mounted_app(pool)), base_url="http://test") as client:
        response = await client.get(path)
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["total_errors"] == 56
        assert len(payload["items"]) == 50
        first = payload["items"][0]
        assert first["endpoint"] == "read_denied"
        assert first["status_code"] == 403 and first["count"] == 3
        assert first["last_occurred"]
        assert all(item["endpoint"].startswith("action_") for item in payload["items"][1:])
        scope.return_value = None
        assert (await client.get(path)).json()["total_errors"] == 57
        assert (await client.get(path, params={"hours": 120})).json()["total_errors"] == 58
        scope.return_value = []
        assert (await client.get(path)).json() == {"items": [], "total_errors": 0, "period": "24h"}
        scope.side_effect = HTTPException(status_code=403, detail="denied")
        assert (await client.get(path)).status_code == 403


@pytest.mark.integration
async def test_error_breakdown_sqlite(tmp_path, monkeypatch):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'audit.db'}"))
    await pool.initialize()
    try:
        await check_counts(pool, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.integration
async def test_error_breakdown_postgres(pg_temp_db, monkeypatch):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=pg_temp_db["dsn"]))
    await pool.initialize()
    try:
        assert await ensure_authnz_core_tables_pg(pool)
        await check_counts(pool, monkeypatch)
    finally:
        await pool.close()


@pytest.mark.integration
async def test_empty_log_and_unavailable_log_are_different(tmp_path, monkeypatch):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'empty.db'}"))
    await pool.initialize()
    monkeypatch.setattr(admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=None))
    path = "/api/v1/admin/errors/breakdown"
    try:
        client_app = mounted_app(pool)
        async with AsyncClient(transport=ASGITransport(app=client_app), base_url="http://test") as client:
            response = await client.get(path)
            assert response.status_code == 200 and response.json()["total_errors"] == 0
            failing = AsyncMock()
            failing._is_sqlite = True
            failing.execute.side_effect = sqlite3.OperationalError("private diagnostic")
            client_app.dependency_overrides[admin_system.get_db_transaction] = lambda: failing
            response = await client.get(path)
            assert response.status_code == 503
            assert response.json() == {"detail": "Error breakdown unavailable"}
    finally:
        await pool.close()
