"""Authorized metadata-only admin key inventory with disposable SQLite records."""

import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.admin import admin_api_keys
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings


@pytest.mark.asyncio
async def test_inventory_pages_scope_status_and_dates(tmp_path, fresh_services, monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'inventory.db'}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    with sqlite3.connect(pool.db_path) as db:
        owners = [db.execute("INSERT INTO users(username,email,password_hash) VALUES (?,?,'fixture')",
                             (f"owner{i:04}", f"user{i}@example.com")).lastrowid for i in range(1000)]
        orgs = [db.execute("INSERT INTO organizations(name,slug,owner_user_id) VALUES (?,?,?)",
                           (name, name, owners[i])).lastrowid for i, name in enumerate(["scope-a", "scope-b"])]
        for i, owner in enumerate(owners):
            db.execute("INSERT INTO org_members(org_id,user_id) VALUES (?,?)", (orgs[i % 2], owner))
            if i < 25:
                db.execute("""
                    INSERT INTO api_keys(user_id,key_hash,key_prefix,scope,status,suspended_at,created_at,expires_at)
                    VALUES (?,?,?,'read',?,?,?,?)
                """, (owner, f"fixture-hash-{i}", f"prefix-{i:02}", "revoked" if i == 2 else "active",
                      "2020-01-01" if i == 4 else None, "2020-01-01" if i < 10 else "2025-05-02",
                      "2020-01-02" if i == 6 else None))
    principal = AuthPrincipal(kind="user", user_id=owners[0], roles=["admin"])
    app = FastAPI()
    app.include_router(admin_api_keys.router, prefix="/admin")
    app.dependency_overrides[get_auth_principal] = lambda: principal
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def read(**filters):
            response = await client.get("/admin/api-keys/inventory", params={"limit": 20, **filters})
            assert response.status_code == 200, response.text
            return response.json()

        page = await read()
        assert len(page["items"]) == 20 and page["total"] == 25
        assert len((await read(page=2))["items"]) == 5
        assert all(set(row) == {"id", "key_prefix", "status", "created_at", "expires_at", "last_used_at",
                                "owner_user_id", "owner_username", "owner_email"} for row in page["items"])
        assert not ({row["id"] for row in page["items"]} & {row["id"] for row in (await read(page=2))["items"]})
        assert (await read(owner_id=owners[999]))["total"] == 0
        assert (await read(created_before="2020-01-01"))["total"] == 10
        assert (await read(q="owner0004"))["items"][0]["status"] == "suspended"
        assert (await read(status="expired"))["total"] == 1
        assert (await read(status="revoked"))["total"] == 1
        assert (await read(status="active"))["total"] == 22
        assert (await read(org_id=orgs[0]))["total"] == 13
        assert (await read(org_id=orgs[0], status="revoked"))["items"][0]["owner_user_id"] == owners[2]
        assert (await read(hygiene="needs-rotation"))["total"] == page["summary"]["needs_rotation"] == 22
        assert page["summary"]["active"] == 22
        assert page["summary"]["examined"] == page["summary"]["age_known"] == 25
        with sqlite3.connect(pool.db_path) as db:
            db.execute("UPDATE api_keys SET created_at=NULL WHERE user_id=?", (owners[0],))
        partial = (await read())["summary"]
        assert (partial["examined"], partial["age_known"], partial["needs_rotation"]) == (25, 24, 21)
        principal = AuthPrincipal(kind="api_key", user_id=1, subject="single_user")
        assert (await read())["total"] == 25
        principal = AuthPrincipal(kind="user", user_id=owners[0], roles=["user"])
        assert (await read())["total"] == 13
        outside = await read(org_id=orgs[1])
        assert outside["total"] == outside["summary"]["active"] == 0
        assert (await read(owner_id=owners[1]))["items"] == []
