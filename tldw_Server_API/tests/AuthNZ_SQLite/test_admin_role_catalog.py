"""Integration coverage for the standalone role catalog against a disposable database."""

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints.admin import admin_rbac
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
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
