"""Exercise MCP catalog management against oversized SQLite rosters."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import mcp_catalogs_manage as routes
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_endpoints_sqlite import _setup_byok_sqlite

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["org", "team"])
async def test_catalog_routes_look_up_only_active_actor_on_real_sqlite_tx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    """The earliest manager stays visible past 1,000 entries under real get_db_transaction."""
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
                (f"catmember{i}", f"catmember{i}@example.invalid"),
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
    non_manager = int(rows[-1])

    principal = AuthPrincipal(kind="user", user_id=actor, roles=["user"])
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_auth_principal] = lambda: principal

    async def forbid_full_roster(*_args, **_kwargs):
        raise AssertionError("full roster read")

    lookup = getattr(AuthnzOrgsTeamsRepo, f"get_{scope}_member")
    calls: list[tuple[int, int]] = []

    async def record_lookup(repo, requested_scope: int, user_id: int, conn=None):
        calls.append((requested_scope, user_id))
        return await lookup(repo, requested_scope, user_id, conn=conn)

    monkeypatch.setattr(AuthnzOrgsTeamsRepo, f"list_{scope}_members", forbid_full_roster)
    monkeypatch.setattr(AuthnzOrgsTeamsRepo, f"get_{scope}_member", record_lookup)

    url = f"/{scope}s/{scope_id}/mcp/tool_catalogs"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        listed = await client.get(url)
        assert listed.status_code == 200, listed.text
        assert listed.json() == []

        created = await client.post(url, json={"name": "Docs"})
        assert created.status_code == 201, created.text
        assert created.json()["name"] == "Docs"
        assert calls == [(scope_id, actor), (scope_id, actor)]

        listed_after = await client.get(url)
        assert listed_after.status_code == 200, listed_after.text
        assert [item["name"] for item in listed_after.json()] == ["Docs"]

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
            denied = await client.get(url)
            assert denied.status_code == 403
            assert denied.json()["detail"] == f"{scope.title()} manager role required"
            denied_post = await client.post(url, json={"name": "Blocked"})
            assert denied_post.status_code == 403

        principal = AuthPrincipal(kind="user", user_id=non_manager, roles=["user"])
        calls.clear()
        assert (await client.get(url)).status_code == 403
        assert calls == [(scope_id, non_manager)]

        principal = AuthPrincipal(kind="user", user_id=None, roles=["admin"])
        calls.clear()
        admin_resp = await client.get(url)
        assert admin_resp.status_code == 200, admin_resp.text
        assert [item["name"] for item in admin_resp.json()] == ["Docs"]
        assert calls == []
