"""Exercise the administrator endpoint with migrated accounts and the real JWT service."""

import time
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_impersonation
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import TokenExpiredError
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.app.services import admin_audit_service


@pytest_asyncio.fixture
async def sqlite_accounts(tmp_path, fresh_services, monkeypatch):
    path = tmp_path / "users.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()
    ensure_authnz_tables(path)
    pool = await get_db_pool()
    assert str(pool.db_path) == str(path)
    return pool


@pytest_asyncio.fixture
async def postgres_accounts(isolated_test_environment, fresh_services):
    _, db_name = isolated_test_environment
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT current_database()") == db_name
    assert await ensure_authnz_core_tables_pg(pool)
    return pool


@pytest_asyncio.fixture
async def admin_client(monkeypatch, jwt_service, fresh_services):
    principal = AuthPrincipal(kind="user", user_id=10001, username="fixture_admin", roles=["admin"], is_admin=True)
    app = FastAPI()
    app.include_router(admin_impersonation.router, prefix="/admin")
    app.dependency_overrides[admin_impersonation.get_auth_principal] = lambda: principal
    monkeypatch.setattr(app_services(), "jwt_service", jwt_service)
    monkeypatch.setattr(admin_audit_service, "emit_admin_account_audit_event", AsyncMock())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def _account(pool, name, *, active=True):
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    return await users.create_user(
        username=name,
        email=f"{name}@example.test",
        password_hash=uuid.uuid4().hex,
        role="viewer",
        is_active=active,
        is_verified=True,
        uuid_value=uuid.uuid4(),
    )


async def _assert_account_lookup(pool, client, jwt_service):
    await pool.execute(
        "INSERT INTO roles (name, description, is_system) VALUES ('viewer', 'Viewer', FALSE) "
        "ON CONFLICT (name) DO NOTHING"
    )
    target = await _account(pool, "active_target")
    disabled = await _account(pool, "disabled_target", active=False)
    target_id = target["id"]
    repo = AuthnzUsersRepo(db_pool=pool)
    for role in ("admin", "user", "viewer"):
        await repo.assign_role_if_missing(user_id=target_id, role_name=role)
        assert await repo.has_role_assignment(user_id=target_id, role_name=role)
    await pool.execute(
        "UPDATE user_roles SET expires_at = '2000-01-01' "
        "WHERE user_id = ? AND role_id = (SELECT id FROM roles WHERE name = 'admin')",
        target_id,
    )
    assert not await repo.has_role_assignment(user_id=target_id, role_name="admin")

    # Login uses the account role, regardless of the order of additional assignments.
    account = await repo.get_user_by_username("active_target")
    assert account["role"] == "viewer"
    response = await client.post(f"/admin/impersonate/{target_id}/token")
    assert response.status_code == 200
    body = response.json()
    claims = jwt_service.verify_token(body["token"], "access")
    assert claims["sub"] == str(account["id"])
    assert claims["username"] == account["username"]
    assert claims["role"] == account["role"]
    assert claims["impersonation"] is True
    assert claims["impersonated_by"] == body["impersonated_by"] == 10001
    assert body["impersonated_user_id"] == target_id

    for user_id, expected in ((disabled["id"], 400), (disabled["id"] + 1, 404)):
        response = await client.post(f"/admin/impersonate/{user_id}/token")
        assert response.status_code == expected
        assert "token" not in response.json()


@pytest.mark.asyncio
async def test_sqlite_admin_target(sqlite_accounts, admin_client, jwt_service):
    await _assert_account_lookup(sqlite_accounts, admin_client, jwt_service)


@pytest.mark.asyncio
async def test_postgres_admin_target(postgres_accounts, admin_client, jwt_service):
    await _assert_account_lookup(postgres_accounts, admin_client, jwt_service)


@pytest.mark.asyncio
async def test_admin_lifetime_is_independent_of_access_ttl(sqlite_accounts, admin_client, jwt_service, monkeypatch):
    target = await _account(sqlite_accounts, "ttl_target")
    path = f"/admin/impersonate/{target['id']}/token"
    response = await admin_client.post(path)
    assert response.status_code == 200
    body = response.json()
    claims = jwt_service.verify_token(body["token"], "access")
    assert body["expires_in_minutes"] == 15
    assert claims["exp"] - claims["iat"] == body["expires_in_minutes"] * 60

    # Issue both 16 minutes ago so the real verifier sees only one as expired.
    issued = int(time.time()) - 16 * 60
    monkeypatch.setattr(admin_impersonation, "time", SimpleNamespace(time=lambda: issued))
    response = await admin_client.post(path)
    assert response.status_code == 200
    with pytest.raises(TokenExpiredError):
        jwt_service.verify_token(response.json()["token"], "access")
    ordinary = jwt_service.create_access_token(
        user_id=target["id"],
        username=target["username"],
        role=target["role"],
        issued_at=datetime.fromtimestamp(issued, tz=timezone.utc),
    )
    standard = jwt_service.verify_token(ordinary, "access")
    assert standard["exp"] - standard["iat"] == 30 * 60
