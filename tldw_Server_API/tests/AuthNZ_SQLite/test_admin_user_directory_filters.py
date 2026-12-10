"""Verify the scoped admin directory filters and pagination against the SQLite store."""

import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.admin import admin_user
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings


@pytest.mark.asyncio
async def test_scoped_verified_users_page_and_total(tmp_path, monkeypatch, fresh_services):
    """All predicates apply before both COUNT and LIMIT, including on tied timestamps."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'directory.db'}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    with sqlite3.connect(pool.db_path) as conn:
        org = conn.execute("INSERT INTO organizations(name) VALUES ('Selected')").lastrowid
        other = conn.execute("INSERT INTO organizations(name) VALUES ('Other')").lastrowid
        expected = set()
        for index in range(210):
            slug = "reader" if index != 209 else "elsewhere"
            username = f"{slug}-{index}"
            uid = conn.execute(
                "INSERT INTO users(username,email,password_hash,is_verified,is_active,two_factor_enabled) "
                "VALUES (?,?, 'fixture',?,?,?)",
                (username, f"{username}@example.com", index != 205, index != 206, index != 207),
            ).lastrowid
            conn.execute(
                "INSERT INTO org_members(org_id,user_id,status) VALUES (?,?,'active')",
                (other if index == 208 else org, uid),
            )
            if index < 205:
                expected.add(uid)

    app = FastAPI()
    app.include_router(admin_user.router, prefix="/admin")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"], is_admin=True
    )
    params = {
        "org_id": org,
        "search": "reader",
        "is_active": "true",
        "mfa_enabled": "true",
        "is_verified": "true",
        "limit": 20,
    }
    seen = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for page in range(1, 12):
            response = await client.get("/admin/users", params={**params, "page": page})
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["total"] == 205
            assert len(body["users"]) == (5 if page == 11 else 20)
            seen.extend(row["id"] for row in body["users"])
        unverified = await client.get("/admin/users", params={**params, "is_verified": "false"})
        assert [row["username"] for row in unverified.json()["users"]] == ["reader-205"]
    assert len(seen) == len(set(seen)) == 205
    assert set(seen) == expected


@pytest.mark.asyncio
async def test_user_detail_exposes_the_same_target_scope_as_writes(tmp_path, monkeypatch, fresh_services):
    """Platform and team admins can edit; shared-org readers stay read-only."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'scope.db'}")
    monkeypatch.delenv("ADMIN_UI_ENTERPRISE_MODE", raising=False)
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    with sqlite3.connect(pool.db_path) as conn:
        def add_user(name):
            return conn.execute(
                "INSERT INTO users(username,email,password_hash) VALUES (?,?, 'fixture')",
                (name, f"{name}@example.com"),
            ).lastrowid

        target = add_user("target")
        unassigned = add_user("unassigned")
        member = add_user("reader")
        lead = add_user("lead")
        org = conn.execute("INSERT INTO organizations(name) VALUES ('Readers')").lastrowid
        team = conn.execute("INSERT INTO teams(org_id,name) VALUES (?, 'Team')", (org,)).lastrowid
        conn.executemany("INSERT INTO org_members(org_id,user_id,role) VALUES (?,?,'member')", [(org, target), (org, member)])
        conn.executemany("INSERT INTO team_members(team_id,user_id,role) VALUES (?,?,?)", [(team, lead, "lead"), (team, target, "member")])

    app = FastAPI()
    app.include_router(admin_user.router, prefix="/admin")
    cases = [
        (AuthPrincipal(kind="user", user_id=9001, roles=["admin"]), unassigned, True),
        (AuthPrincipal(kind="api_key", user_id=9001, subject="single_user"), unassigned, True),
        (AuthPrincipal(kind="user", user_id=lead, roles=["user"]), target, True),
        (AuthPrincipal(kind="user", user_id=member, roles=["user"]), target, False),
    ]
    def current_principal() -> AuthPrincipal:
        return active_principal

    app.dependency_overrides[get_auth_principal] = current_principal
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for principal, subject, expected_edit in cases:
            active_principal = principal
            url = f"/admin/users/{subject}"
            read = await client.get(url)
            assert read.status_code == 200, read.text
            assert read.json()["can_manage"] is expected_edit
            write = await client.put(url, json={"storage_quota_mb": 700})
            assert write.status_code == (200 if expected_edit else 403), write.text
        denied = await client.get(f"/admin/users/{unassigned}")
        assert denied.status_code == 403
