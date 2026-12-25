"""Exercise shared-key management against oversized SQLite rosters."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import shared_keys_scoped as routes
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.Provider_Credentials import byok_testing
from tldw_Server_API.app.core.Provider_Credentials.repos import (
    org_provider_secrets_repo as _org_provider_secrets_repo,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_endpoints_sqlite import _setup_byok_sqlite

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["org", "team"])
async def test_shared_key_status_looks_up_only_active_actor(tmp_path, monkeypatch, scope: str) -> None:
    """The oldest manager stays visible past page one until suspended or removed."""
    state = await _setup_byok_sqlite(tmp_path, monkeypatch)
    actor = int(state["user"]["id"])
    org_id = int(state["org"]["id"])
    team_id = int(state["team"]["id"])
    scope_id = int(state[scope]["id"])
    path = state["pool"].db_path
    with closing(sqlite3.connect(path)) as db, db:
        rows = [
            db.execute(
                "INSERT INTO users(username,email,password_hash) VALUES (?,?,'fixture')",
                (f"member{i}", f"member{i}@example.invalid"),
            ).lastrowid
            for i in range(1000)
        ]
        db.executemany(
            "INSERT INTO org_members(org_id,user_id,added_at) VALUES (?,?,'2099-01-01')",
            [(org_id, user_id) for user_id in rows],
        )
        db.executemany(
            "INSERT INTO team_members(team_id,user_id,added_at) VALUES (?,?,'2099-01-01')",
            [(team_id, user_id) for user_id in rows],
        )

    principal = AuthPrincipal(kind="user", user_id=actor, roles=["user"])
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[routes.get_auth_principal] = lambda: principal
    roster = AsyncMock(side_effect=AssertionError("full roster read"))
    monkeypatch.setattr(AuthnzOrgsTeamsRepo, f"list_{scope}_members", roster)
    probe = MagicMock(return_value=False)
    monkeypatch.setattr(byok_testing, "is_obviously_invalid_key", probe)
    lookup = getattr(AuthnzOrgsTeamsRepo, f"get_{scope}_member")
    calls = []

    async def record_lookup(repo, requested_scope: int, user_id: int):
        calls.append((requested_scope, user_id))
        return await lookup(repo, requested_scope, user_id)

    monkeypatch.setattr(AuthnzOrgsTeamsRepo, f"get_{scope}_member", record_lookup)
    url = f"/api/v1/{scope}s/{scope_id}/keys/shared"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        payload = {"provider": "openai", "api_key": "synthetic-value-2345"}
        saved = await client.post(url, json=payload)
        assert saved.status_code == 200, saved.text
        assert saved.json()["key_hint"] == "2345"
        response = await client.get(url)
        assert response.status_code == 200, response.text
        assert response.json()["items"][0]["key_hint"] == "2345"
        assert payload["api_key"] not in response.text
        assert calls == [(scope_id, actor)] * 2
        secret_repo = MagicMock(side_effect=AssertionError("secret access after revocation"))
        monkeypatch.setattr(_org_provider_secrets_repo, "AuthnzOrgProviderSecretsRepo", secret_repo)
        changes = {
            "org": (
                "UPDATE org_members SET status='suspended' WHERE org_id=? AND user_id=?",
                "DELETE FROM org_members WHERE org_id=? AND user_id=?",
            ),
            "team": (
                "UPDATE team_members SET status='suspended' WHERE team_id=? AND user_id=?",
                "DELETE FROM team_members WHERE team_id=? AND user_id=?",
            ),
        }
        for statement in changes[scope]:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute(statement, (scope_id, actor))
            assert (await client.get(url)).status_code == 403
            assert (await client.post(url, json=payload)).status_code == 403
        secret_repo.assert_not_called()
        roster.assert_not_awaited()
        probe.assert_called_once_with(payload["api_key"])
