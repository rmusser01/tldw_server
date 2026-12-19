"""Discovery query counts against live AuthNZ tables on SQLite and PostgreSQL."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.MCP_unified.auth.authnz_rbac import AuthNZRBAC
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol, MCPRequest, RequestContext
from tldw_Server_API.tests.MCP_unified import test_mcp_hub_workspace_preview_rbac as preview

hub = preview.hub


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_discovery_reads_permissions_once_per_listing(
    hub: McpHubRepo, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare live and batched decisions on the same committed AuthNZ grants."""
    pool = hub.db_pool
    await preview._assign_role(pool, "discovery-reader", "modules.read", "tools.execute:*", "tools.execute:deny")
    await preview._override(pool, "tools.execute:deny", False)
    protocol = MCPProtocol()
    protocol.rbac_policy = AuthNZRBAC(pool)
    context = RequestContext(request_id="list", user_id=preview.OWNER, metadata={"api_key_scopes": ["read"]})
    request = MCPRequest(method="tools/list", params={}, id="list")
    names = ["bash", "edit", "deny", "exact", *(f"probe_{i}" for i in range(96))]

    async def discover(size: int, expected_reads: int) -> dict[str, bool]:
        modules = {
            f"module_{i}": SimpleNamespace(
                get_tools=AsyncMock(return_value=[
                    {"name": name, "inputSchema": {"type": "object"}}
                    for name in names[i:size:10]
                ]),
                is_write_tool_def=lambda tool: tool["name"] == "edit",
            )
            for i in range(10)
        }
        protocol.module_registry = SimpleNamespace(get_all_modules=AsyncMock(return_value=modules))
        one = AsyncMock(wraps=pool.fetchone)
        many = AsyncMock(wraps=pool.fetchall)
        with monkeypatch.context() as patch:
            patch.setattr(pool, "fetchone", one)
            patch.setattr(pool, "fetchall", many)
            result = await protocol.process_request(request, context)
        assert result.error is None
        assert one.await_count + many.await_count == expected_reads
        return {tool["name"]: tool["canExecute"] for tool in result.result["tools"]}

    for size in (10, 100):
        listed = await discover(size, 3)
        assert listed == {name: name not in {"deny", "edit"} for name in names[:size]}
        for name in names[:4]:
            assert listed[name] == await protocol._has_tool_permission(context, name, is_write=name == "edit")

    await preview._override(pool, "tools.execute:*", False)
    await preview._override(pool, "tools.execute:run", True)
    await preview._override(pool, "tools.execute:exact", True)
    listed = await discover(10, 3)
    assert {name for name, allowed in listed.items() if allowed} == {"bash", "exact"}

    await preview._assign_role(pool, "admin")
    for size in (10, 100):
        assert await discover(size, 1) == {name: name != "edit" for name in names[:size]}
    context.metadata["permissions"] = ["mcp:module:*", "mcp:tool:run", "mcp:tool:edit"]
    assert await discover(100, 1) == {"bash": True, "edit": False}
