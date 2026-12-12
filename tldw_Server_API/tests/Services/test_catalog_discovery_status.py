"""Public catalog discovery uses identical scope and activity semantics on both databases."""

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_tool_catalogs_tables_pg
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import mcp_discovery_module as discovery
from tldw_Server_API.app.core.MCP_unified.protocol import RequestContext
from tldw_Server_API.app.services import admin_tool_catalog_service as catalogs


@pytest.fixture
async def sqlite_catalogs(tmp_path):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'catalog.db'}"))
    await pool.initialize()
    try:
        yield pool
    finally:
        await pool.close()


@pytest.fixture
async def postgres_catalogs(pg_temp_db):
    pool = DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=pg_temp_db["dsn"]))
    await pool.initialize()
    try:
        assert await ensure_tool_catalogs_tables_pg(pool)
        yield pool
    finally:
        await pool.close()


async def exercise_discovery(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep disabled catalogs visible with a false flag. NULL means enabled."""
    for org in (701, 702):
        await pool.execute("INSERT INTO organizations (id, name, slug) VALUES (?, ?, ?)", org, f"o{org}", f"o{org}")
        await pool.execute(
            "INSERT INTO teams (id, org_id, name, slug) VALUES (?, ?, ?, ?)", org + 100, org, f"t{org}", f"t{org}"
        )

    expected = {}
    for scope, org, team in [
        ("global", None, None),
        ("org", 701, None),
        ("team", None, 801),
        ("other-org", 702, None),
        ("other-team", None, 802),
    ]:
        for flag in (False, True, None):
            name = f"{scope}-{flag}"
            await pool.execute(
                "INSERT INTO tool_catalogs (name, org_id, team_id, is_active) VALUES (?, ?, ?, ?)",
                name,
                org,
                team,
                flag,
            )
            expected[name] = flag is not False

    async with pool.acquire() as db:
        rows = await catalogs.list_tool_catalogs(db, org_id=None, team_id=None, limit=100, offset=0)
        assert {row["name"]: row["is_active"] for row in rows} == expected
        for org_id, team_id, label in ((701, None, "org"), (None, 801, "team")):
            filtered = await catalogs.list_tool_catalogs(db, org_id=org_id, team_id=team_id, limit=100, offset=0)
            assert {r["name"]: r["is_active"] for r in filtered} == {
                k: v for k, v in expected.items() if k.startswith(label + "-")
            }
        for row in rows:
            saved = await catalogs.get_tool_catalog(db, row["id"])
            assert saved["is_active"] is expected[row["name"]]

    async def connection():
        async with pool.acquire() as db:
            yield db

    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[endpoint.get_db_transaction] = connection
    app.dependency_overrides[endpoint.enforce_http_security] = lambda: None
    monkeypatch.setattr(endpoint, "_attach_api_key_metadata", AsyncMock(return_value={}))
    monkeypatch.setattr(discovery, "get_db_pool", AsyncMock(return_value=pool))
    module = discovery.MCPDiscoveryModule(ModuleConfig(name="mcp_discovery", description="Discovery"))

    def current_auth() -> endpoint.McpAuthContext:
        return auth

    app.dependency_overrides[endpoint.get_mcp_auth_context] = current_auth
    for admin in (False, True):
        principal = AuthPrincipal(
            kind="user",
            user_id=9,
            subject="9",
            roles=["admin"] if admin else [],
            is_admin=admin,
            org_ids=[701],
            team_ids=[801],
        )
        auth = endpoint.McpAuthContext(user=None, principal=principal, api_key_info=None, raw_api_key=None)
        monkeypatch.setattr(module, "_is_admin", AsyncMock(return_value=admin))
        context = RequestContext(
            request_id="catalog", user_id="anonymous", client_id="test", metadata={"org_id": 701, "team_id": 801}
        )
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for scope in ("all", "global", "org", "team"):
                wanted = {
                    k: v
                    for k, v in expected.items()
                    if (admin or not k.startswith("other-"))
                    and (scope == "all" or k.removeprefix("other-").startswith(scope + "-"))
                }
                response = await client.get("/mcp/tool_catalogs", params={"scope": scope})
                assert response.status_code == 200, response.text
                assert {r["name"]: r["is_active"] for r in response.json()} == wanted
                result = await module._list_catalogs({"scope": scope}, context)
                assert result["count"] == len(wanted)
                assert {r["name"]: r["is_active"] for rows in result["catalogs"].values() for r in rows} == wanted


@pytest.mark.integration
async def test_discovery_sqlite_mapping_rows(sqlite_catalogs, monkeypatch):
    await exercise_discovery(sqlite_catalogs, monkeypatch)


@pytest.mark.integration
async def test_discovery_postgres_boolean_rows(postgres_catalogs, monkeypatch):
    await exercise_discovery(postgres_catalogs, monkeypatch)


@pytest.mark.unit
@pytest.mark.parametrize("scope", ["global", "org", "team", "all"])
async def test_discovery_queries_only_requested_memberships(scope, monkeypatch):
    pool = AsyncMock()
    pool.fetchone.return_value = None
    pool.fetchall.return_value = []
    orgs = AsyncMock(return_value=[{"org_id": 701}])
    monkeypatch.setattr(discovery, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(discovery, "list_org_memberships_for_user", orgs)
    context = RequestContext(request_id="scope", user_id="9", client_id="test")
    module = discovery.MCPDiscoveryModule(ModuleConfig(name="mcp_discovery", description="Discovery"))
    await module._list_catalogs({"scope": scope}, context)
    assert pool.fetchone.await_count == int(scope != "global")
    assert orgs.await_count == int(scope in {"org", "all"})
    queries = [call.args[0] for call in pool.fetchall.await_args_list]
    assert sum("FROM team_members" in sql for sql in queries) == int(scope in {"team", "all"})
    assert sum("org_id IS NULL AND team_id IS NULL" in sql for sql in queries) == int(scope in {"global", "all"})
