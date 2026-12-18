"""Creation, response validation and audit delivery use the request transaction."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps, auth_deps
from tldw_Server_API.app.api.v1.endpoints.admin import admin_registration
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.services import admin_registration_service

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def _exercise_creation(pool, monkeypatch, outcome):
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    creator = await users.create_user("code-admin", "code-admin@example.org", "fixture-hash", role="admin")
    actor = AuthPrincipal(kind="user", user_id=creator["id"], roles=["admin"], is_admin=True)
    repo = AuthnzOrgsTeamsRepo(pool)
    org = await repo.create_organization(name="Code organization")
    team = await repo.create_team(org_id=org["id"], name="Code team")
    app = FastAPI()
    app.include_router(admin_registration.router, prefix="/api/v1/admin")
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: actor
    monkeypatch.setattr(auth_deps, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(
        admin_registration_service,
        "get_settings",
        lambda: SimpleNamespace(
            ENABLE_ORG_SCOPED_REGISTRATION_CODES=True,
        ),
    )

    count_sql = "SELECT count(*) FROM registration_codes WHERE created_by = ?"
    visible_at_audit = []

    async def observe_audit(**event):
        visible_at_audit.append((event["action"], event["resource_id"], await pool.fetchval(count_sql, actor.user_id)))

    monkeypatch.setattr(
        Audit_DB_Deps,
        "get_or_create_audit_service_for_user_id",
        AsyncMock(return_value=SimpleNamespace(log_event=observe_audit)),
    )
    if outcome == "invalid_response":

        def invalid_response(**fields):
            raise ValueError("injected response failure")

        monkeypatch.setattr(admin_registration_service, "RegistrationCodeResponse", invalid_response)
    elif outcome == "failed_commit":
        transaction = pool.transaction

        @asynccontextmanager
        async def fail_on_exit(**kwargs):
            async with transaction(**kwargs) as conn:
                yield conn
                raise RuntimeError("injected commit failure")

        monkeypatch.setattr(pool, "transaction", fail_on_exit)

    request = {
        "org_id": org["id"],
        "team_id": team["id"],
        "allowed_email_domain": "@Example.ORG",
        "max_uses": 3,
        "metadata": {"purpose": "integration"},
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/admin/registration-codes", json=request)
    count = await pool.fetchval(count_sql, actor.user_id)
    if outcome == "success":
        assert response.status_code == 200, response.text
        body = response.json()
        assert count == 1
        assert await pool.fetchval("SELECT code FROM registration_codes WHERE id = ?", body["id"]) == body["code"]
        assert body["created_by"] == actor.user_id and body["is_valid"] is True
        assert (body["org_id"], body["org_name"], body["org_role"], body["team_id"]) == (
            org["id"],
            org["name"],
            "member",
            team["id"],
        )
        assert body["metadata"] == request["metadata"] and body["allowed_email_domain"] == "example.org"
        assert visible_at_audit == [("registration_code.create", str(body["id"]), 1)]
    else:
        assert response.status_code == 500
        assert count == 0
        assert visible_at_audit == []


@pytest.mark.parametrize("outcome", ["success", "invalid_response", "failed_commit"])
async def test_sqlite_registration_code_transaction(tmp_path, monkeypatch, outcome):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))
    await pool.initialize()
    try:
        await _exercise_creation(pool, monkeypatch, outcome)
    finally:
        await pool.close()


@pytest.mark.parametrize("outcome", ["success", "invalid_response", "failed_commit"])
async def test_postgres_registration_code_transaction(test_db_pool, monkeypatch, outcome):
    await _exercise_creation(test_db_pool, monkeypatch, outcome)
