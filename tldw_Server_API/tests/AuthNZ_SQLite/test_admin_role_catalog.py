"""Integration coverage for the standalone role catalog against a disposable database."""

import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.admin import admin_rbac
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings


@pytest.fixture
async def role_catalog(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'roles.db'}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    app = FastAPI()
    app.include_router(admin_rbac.router, prefix="/admin")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield app, client, pool


@pytest.mark.asyncio
async def test_tool_deletion_preserves_unrelated_assigned_permissions(role_catalog):
    _, client, _ = role_catalog
    role = (await client.post("/admin/roles", json={"name": "catalog readers"})).json()
    created = await client.post("/admin/permissions", json={"name": "catalog.read"})
    assert created.status_code == 200
    general = created.json()
    assert (await client.post("/admin/permissions/tools", json={"tool_name": "catalog"})).status_code == 200
    rows = (await client.get("/admin/permissions")).json()
    tool = next(row for row in rows if row["name"] == "tools.execute:catalog")
    grants = f"/admin/roles/{role['id']}/permissions"
    for entry in (general, tool):
        assert (await client.post(f"{grants}/{entry['id']}")).status_code == 200

    deleted = await client.delete("/admin/permissions/tools/tools.execute%3Acatalog")
    assert deleted.status_code == 200
    assert [p["id"] for p in (await client.get(grants)).json()] == [general["id"]]
    after = (await client.get("/admin/permissions")).json()
    assert general["id"] in {p["id"] for p in after}
    assert tool["id"] not in {p["id"] for p in after}

@pytest.mark.asyncio
async def test_role_detail_metadata_and_active_assignments(role_catalog):
    app, client, pool = role_catalog
    role = (await client.post("/admin/roles", json={"name": "catalog reviewers", "description": "Initial"})).json()
    role_id = role["id"]
    url = f"/admin/roles/{role_id}"
    with sqlite3.connect(pool.db_path) as conn:
        for i in range(15):
            uid = conn.execute("INSERT INTO users(username,email,password_hash) VALUES (?,?, 'fixture')",
                               (f"member-{i:02d}", f"member-{i}@example.com")).lastrowid
            if i != 14:
                conn.execute("INSERT INTO user_roles(user_id,role_id,expires_at) VALUES (?,?,?)",
                             (uid, role_id, "2000-01-01" if i == 13 else None))
        system_id = conn.execute("SELECT id FROM roles WHERE is_system=1 LIMIT 1").fetchone()[0]

    principal = AuthPrincipal(kind="user", user_id=1000, roles=["admin"])
    app.dependency_overrides[get_auth_principal] = lambda: principal
    assert (await client.get(url)).json() == role
    for offset, size in ((0, 10), (10, 3)):
        response = await client.get(f"{url}/users", params={"limit": 10, "offset": offset})
        assert response.status_code == 200, response.text
        page = response.json()
        assert page["total"] == 13
        assert [x["username"] for x in page["items"]] == [f"member-{i:02d}" for i in range(offset, offset + size)]
        assert all(set(row) == {"id", "username", "email"} for row in page["items"])
    changed = await client.patch(url, json={"description": "Edited"})
    assert changed.status_code == 200
    assert (await client.get(url)).json()["description"] == "Edited"
    assert (await client.patch(url, json={"name": "Changed"})).status_code == 422
    assert (await client.patch(f"/admin/roles/{system_id}", json={"description": "Changed"})).status_code == 403
    assert (await client.get("/admin/roles/999999")).status_code == 404
    assert (await client.get("/admin/roles/matrix")).status_code == 200
    principal = AuthPrincipal(kind="user", user_id=1000, roles=["user"])
    assert (await client.get(f"{url}/users")).status_code == 403
    assert (await client.patch(url, json={"description": "Wrong"})).status_code == 403


@pytest.mark.asyncio
async def test_matrix_grants_are_bounded_by_role_page(role_catalog):
    _, client, pool = role_catalog
    with sqlite3.connect(pool.db_path) as conn:
        ids = [conn.execute("INSERT INTO roles(name) VALUES (?)", (f"fixture-matrix-{i:03d}",)).lastrowid
               for i in range(101)]
        permissions = [conn.execute("INSERT INTO permissions(name) VALUES (?)", (name,)).lastrowid
                       for name in ("fixture.matrix.read", "fixture.matrix.write")]
        for role, perm in ((ids[0], permissions[0]), (ids[1], permissions[1]), (ids[-1], permissions[0])):
            conn.execute("INSERT INTO role_permissions(role_id, permission_id) VALUES (?,?)", (role, perm))
    for offset, expected_ids in ((0, ids[:100]), (100, ids[100:]), (200, [])):
        response = await client.get("/admin/roles/matrix", params={
            "role_search": "fixture-matrix-", "roles_offset": offset, "search": "fixture.matrix",
        })
        assert response.status_code == 200
        page = response.json()
        assert page["total_roles"] == 101
        assert [row["id"] for row in page["roles"]] == expected_ids
        assert {x["id"] for x in page["permissions"]} == set(permissions)
        assert {(x["role_id"], x["permission_id"]) for x in page["grants"]} == {
            (role, perm) for role, perm in ((ids[0], permissions[0]), (ids[1], permissions[1]), (ids[-1], permissions[0]))
            if role in expected_ids
        }
