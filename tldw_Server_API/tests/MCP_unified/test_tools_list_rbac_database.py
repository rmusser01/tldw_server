"""Discovery query counts against live AuthNZ tables on SQLite and PostgreSQL."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.MCP_unified.auth.authnz_rbac import AuthNZRBAC
from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol, MCPRequest, RequestContext
from tldw_Server_API.app.core.MCP_unified.protocol_types import _trusted_compat_claims_metadata
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

OWNER = "42"


class _CatalogProbeModule(BaseModule):
    def __init__(self, config: ModuleConfig) -> None:
        super().__init__(config)
        self.tool_names: list[str] = []

    async def on_initialize(self) -> None:
        return None

    async def on_shutdown(self) -> None:
        return None

    async def check_health(self) -> dict[str, bool]:
        return {"ok": True}

    async def get_tools(self) -> list[dict[str, Any]]:
        return [{"name": name, "inputSchema": {"type": "object"}} for name in self.tool_names]

    def is_write_tool_def(self, tool_def: dict[str, Any]) -> bool:
        return tool_def.get("name") == "edit"

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        return {"ok": True}


def _make_pool(dsn: str) -> DatabasePool:
    return DatabasePool(
        Settings(
            _env_file=None,
            AUTH_MODE="single_user",
            DATABASE_URL=dsn,
            JWT_SECRET_KEY=secrets.token_urlsafe(32),
            DATABASE_POOL_MIN_SIZE=1,
            DATABASE_POOL_MAX_SIZE=5,
        )
    )


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def authnz_pool(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[DatabasePool]:
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", request.param)
    is_postgres = request.param == "postgres"
    dsn = request.getfixturevalue("pg_temp_db")["dsn"] if is_postgres else f"sqlite:///{tmp_path / 'authnz.db'}"
    pool = _make_pool(dsn)
    try:
        await pool.initialize()
        if is_postgres and not await ensure_authnz_core_tables_pg(pool):
            pytest.fail("Could not provision RBAC tables in the PostgreSQL test database")
        await create_authnz_test_user(
            pool,
            username="discovery-owner",
            email="discovery-owner@example.test",
            user_id=int(OWNER),
            role="admin",
            is_superuser=True,
        )
        yield pool
    finally:
        await pool.close()


async def _assign_role(pool: DatabasePool, name: str, *permissions: str, user_id: int = int(OWNER)) -> None:
    await pool.execute("INSERT INTO roles (name) VALUES (?) ON CONFLICT (name) DO NOTHING", name)
    await pool.execute(
        "INSERT INTO user_roles (user_id, role_id) SELECT ?, id FROM roles WHERE name = ? ON CONFLICT DO NOTHING",
        user_id,
        name,
    )
    for permission in permissions:
        await pool.execute("INSERT INTO permissions (name) VALUES (?) ON CONFLICT (name) DO NOTHING", permission)
        await pool.execute(
            """
            INSERT INTO role_permissions (role_id, permission_id)
            SELECT r.id, p.id FROM roles r, permissions p WHERE r.name = ? AND p.name = ? ON CONFLICT DO NOTHING
            """,
            name,
            permission,
        )


async def _override(
    pool: DatabasePool, name: str, granted: bool, expires_at: datetime | str | None = None
) -> None:
    is_postgres = pool.pool is not None
    if isinstance(expires_at, datetime):
        expires_at = expires_at.replace(tzinfo=None) if is_postgres else expires_at.isoformat()
    async with pool.transaction() as conn:
        permission = await rbac_admin_repo.ensure_permission(
            conn, is_postgres=is_postgres, name=name, description="Discovery test", category="tools"
        )
        assert permission is not None
        await rbac_admin_repo.upsert_user_override(
            conn,
            is_postgres=is_postgres,
            user_id=int(OWNER),
            permission_id=permission["id"],
            granted=granted,
            expires_at=expires_at,
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_discovery_reads_permissions_once_per_listing(
    authnz_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare live and batched decisions on the same committed AuthNZ grants."""
    pool = authnz_pool
    await _assign_role(pool, "discovery-reader", "modules.read", "tools.execute:*", "tools.execute:deny")
    await _override(pool, "tools.execute:deny", False)
    protocol = MCPProtocol()
    protocol.rbac_policy = AuthNZRBAC(pool)
    registry = ModuleRegistry()
    for i in range(10):
        module_id = f"module_{i}"
        await registry.register_module(module_id, _CatalogProbeModule, ModuleConfig(name=module_id))
    modules = await registry.get_all_modules()
    protocol.module_registry = registry

    context = RequestContext(request_id="list", user_id=OWNER, metadata={"api_key_scopes": ["read"]})
    request = MCPRequest(method="tools/list", params={}, id="list")
    names = ["bash", "edit", "deny", "exact", *(f"probe_{i}" for i in range(96))]

    async def discover(
        size: int, expected_reads: int, active_context: RequestContext = context
    ) -> dict[str, bool]:
        for i in range(10):
            module = modules[f"module_{i}"]
            assert isinstance(module, _CatalogProbeModule)
            module.tool_names = names[i:size:10]
        read_count = 0
        orig_fetchone = pool.fetchone
        orig_fetchall = pool.fetchall

        async def count_fetchone(*args: Any, **kwargs: Any) -> Any:
            nonlocal read_count
            read_count += 1
            return await orig_fetchone(*args, **kwargs)

        async def count_fetchall(*args: Any, **kwargs: Any) -> Any:
            nonlocal read_count
            read_count += 1
            return await orig_fetchall(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(pool, "fetchone", count_fetchone)
            patch.setattr(pool, "fetchall", count_fetchall)
            result = await protocol.process_request(request, active_context)
        assert result.error is None
        assert read_count == expected_reads
        return {tool["name"]: tool["canExecute"] for tool in result.result["tools"]}

    for size in (10, 100):
        listed = await discover(size, 3)
        assert listed == {name: name not in {"deny", "edit"} for name in names[:size]}
        for name in names[:4]:
            assert listed[name] == await protocol._has_tool_permission(context, name, is_write=name == "edit")

    await _override(pool, "tools.execute:*", False)
    await _override(pool, "tools.execute:run", True)
    await _override(pool, "tools.execute:exact", True)
    listed = await discover(10, 3)
    assert {name for name, allowed in listed.items() if allowed} == {"bash", "exact"}

    await _assign_role(pool, "admin")
    for size in (10, 100):
        assert await discover(size, 1) == {name: name != "edit" for name in names[:size]}
    context.metadata["permissions"] = ["mcp:module:*", "mcp:tool:run", "mcp:tool:edit"]
    assert await discover(100, 1) == {"bash": True, "edit": False}

    compat_context = RequestContext(
        request_id="list-compat",
        user_id=OWNER,
        metadata={
            **_trusted_compat_claims_metadata(
                auth_via="single_user_api_key",
                compat_claims_source="mounted_http",
            ),
            "roles": ["admin"],
            "api_key_scopes": ["read"],
            "permissions": ["mcp:module:*", "mcp:tool:run", "mcp:tool:edit"],
        },
    )
    assert await discover(100, 0, compat_context) == {"bash": True, "edit": False}
