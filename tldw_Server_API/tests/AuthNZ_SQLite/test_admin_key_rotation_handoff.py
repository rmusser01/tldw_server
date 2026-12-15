"""Verify standalone admin credential handoffs against the real key lifecycle."""

import json
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.admin import admin_api_keys
from tldw_Server_API.app.core.AuthNZ.api_key_manager import get_api_key_manager
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings


@pytest.fixture
async def admin_key_client(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'keys.db'}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    with sqlite3.connect(pool.db_path) as db:
        ids = [db.execute("INSERT INTO users(username,email,password_hash) VALUES (?,?,?)",
                          (name, name + "@example.test", "fixture")).lastrowid for name in ("first", "second")]
    app = FastAPI()
    app.include_router(admin_api_keys.router, prefix="/admin")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=ids[0], roles=["admin"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, ids, pool.db_path


@pytest.mark.asyncio
async def test_rotation_requires_json_and_returns_replacement_only_once(admin_key_client):
    client, ids, _ = admin_key_client
    for owner_id in ids:
        collection = f"/admin/users/{owner_id}/api-keys"
        created = await client.post(collection, json={"name": "Fixture", "scope": "read"})
        assert created.status_code == 200
        key_id = created.json()["id"]
        url = f"{collection}/{key_id}/rotate"
        assert (await client.post(url)).status_code == 422
        rotated = await client.post(url, json={})
        assert rotated.status_code == 200
        assert bool(rotated.json().get("key"))
        public_rows = (await client.get(collection, params={"include_revoked": True})).json()
        assert all("key" not in row for row in public_rows)
        assert {row["status"] for row in public_rows} == {"active", "rotated"}


@pytest.mark.asyncio
async def test_virtual_key_creation_persists_only_the_selected_llm_endpoints(admin_key_client):
    client, owners, db_path = admin_key_client
    collection = f"/admin/users/{owners[0]}/virtual-keys"
    for endpoint in ("chat.completions", "embeddings"):
        response = await client.post(collection, json={"name": endpoint, "allowed_endpoints": [endpoint]})
        assert response.status_code == 200
        issued = response.json()
        assert bool(issued["key"])
        with sqlite3.connect(db_path) as db:
            row = db.execute("SELECT llm_allowed_endpoints FROM api_keys WHERE id = ? AND user_id = ?",
                             (issued["id"], owners[0])).fetchone()
        assert json.loads(row[0]) == [endpoint]
    listed = await client.get(collection)
    assert listed.status_code == 200
    rows = listed.json()
    assert {row["name"] for row in rows} == {"chat.completions", "embeddings"}
    assert all(row["scope"] and "last_used_at" in row and "key" not in row for row in rows)


@pytest.mark.asyncio
async def test_virtual_key_delete_revokes_the_key_of_the_named_user_only(admin_key_client):
    """The admin delete revokes the virtual key, only under its owner's path (TASK-16070)."""
    client, ids, db_path = admin_key_client
    created = (await client.post(f"/admin/users/{ids[0]}/virtual-keys", json={"name": "v"})).json()
    key_id, raw = created["id"], created["key"]
    manager = await get_api_key_manager()
    wrong_owner = await client.delete(f"/admin/users/{ids[1]}/virtual-keys/{key_id}")
    valid_before = await manager.validate_api_key(raw, record_usage=False)
    first = await client.delete(f"/admin/users/{ids[0]}/virtual-keys/{key_id}")
    second = await client.delete(f"/admin/users/{ids[0]}/virtual-keys/{key_id}")
    with sqlite3.connect(db_path) as db:
        status = db.execute("SELECT status FROM api_keys WHERE id = ?", (key_id,)).fetchone()[0]

    assert (wrong_owner.status_code, wrong_owner.json()) == (404, {"detail": "API key not found"})
    assert valid_before is not None
    assert (first.status_code, first.json()["message"]) == (200, f"Virtual key {key_id} revoked")
    assert (second.status_code, second.json()) == (404, {"detail": "API key not found"})
    assert status == "revoked"
    assert await manager.validate_api_key(raw, record_usage=False) is None
