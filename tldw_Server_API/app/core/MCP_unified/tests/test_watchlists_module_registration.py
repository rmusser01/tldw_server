from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.MCP_unified.module_surface import (
    MODULE_RISK_TIERS,
    describe_module_surface,
)
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module import (
    WatchlistsModule,
)
from tldw_Server_API.app.core.MCP_unified.server import (
    get_mcp_server,
    reset_mcp_server,
)
from tldw_Server_API.app.core.Tools.tool_executor import ToolExecutor

pytestmark = pytest.mark.unit


class _AllowAllRBAC:
    async def check_permission(self, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return True


def test_mcp_modules_yaml_declares_watchlists_after_slides() -> None:
    config_path = Path("tldw_Server_API/Config_Files/mcp_modules.yaml")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    modules = data["modules"]
    module_ids = [module["id"] for module in modules]

    assert "slides" in module_ids  # nosec B101
    assert "watchlists" in module_ids  # nosec B101
    assert module_ids[module_ids.index("slides") + 1] == "watchlists"  # nosec B101

    watchlists_entry = next(m for m in modules if m["id"] == "watchlists")
    assert watchlists_entry == {  # nosec B101
        "id": "watchlists",
        "class": "tldw_Server_API.app.core.MCP_unified.modules.implementations.watchlists_module:WatchlistsModule",
        "enabled": True,
        "name": "Watchlists",
        "version": "1.0.0",
        "department": "monitoring",
        "max_concurrent": 10,
        "settings": {
            "allow_network_preview": True,
            "max_preview_limit": 20,
            "preview_timeout_seconds": 8.0,
            "max_bulk_create": 25,
            "max_settings_bytes": 16384,
            "default_restore_window_seconds": 604800,
            "default_source_undo_window_seconds": 86400,
        },
    }


def test_module_surface_classifies_watchlists_as_write() -> None:
    assert "watchlists" in MODULE_RISK_TIERS  # nosec B101
    tier, description = MODULE_RISK_TIERS["watchlists"]
    assert tier == "write"  # nosec B101
    assert description  # nosec B101

    surface = describe_module_surface(
        {"watchlists": {"enabled": True, "status": "healthy"}}
    )
    write_modules = surface["tiers"]["write"]["modules"]
    assert any(  # nosec B101
        m["id"] == "watchlists" and m["description"] == description
        for m in write_modules
    )


@pytest.mark.asyncio
async def test_mcp_tool_categories_maps_all_watchlists_tools() -> None:
    categories_path = Path("tldw_Server_API/Config_Files/mcp_tool_categories.yaml")
    mapping = yaml.safe_load(categories_path.read_text(encoding="utf-8"))

    module = WatchlistsModule(ModuleConfig(name="watchlists"))
    tools = await module.get_tools()
    assert len(tools) == 23  # nosec B101
    assert "watchlists.starter_lists.list" in {t["name"] for t in tools}  # nosec B101

    for tool in tools:
        tool_name = tool["name"]
        meta = tool.get("metadata") or {}
        is_read_only = bool(meta.get("readOnlyHint"))
        expected_category = (
            "read"
            if (is_read_only and tool_name != "watchlists.sources.test")
            else "ingestion"
        )
        assert mapping.get(tool_name) == expected_category, (  # nosec B101
            f"Expected {tool_name} -> {expected_category}, got {mapping.get(tool_name)!r}"
        )


@pytest.mark.asyncio
async def test_tool_executor_discovers_and_executes_watchlists_tools(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    monkeypatch.setenv("MCP_RATE_LIMIT_ENABLED", "false")
    monkeypatch.setenv("MCP_DISABLE_WRITE_TOOLS", "0")
    db_file = tmp_path / "user_1_media.db"

    def _forbid_ambient_media_db(_uid: Any) -> Path:
        raise AssertionError("WatchlistsModule should use db_paths from _resolve_user_db_paths")

    monkeypatch.setattr(DatabasePaths, "get_media_db_path", staticmethod(_forbid_ambient_media_db))

    await reset_mcp_server()
    server = get_mcp_server()
    server.protocol.rbac_policy = _AllowAllRBAC()
    monkeypatch.setattr(
        server.protocol,
        "_resolve_user_db_paths",
        lambda uid: {"media": str(tmp_path / f"user_{uid}_media.db")},
    )

    try:
        await server.module_registry.register_module(
            "watchlists",
            WatchlistsModule,
            ModuleConfig(name="watchlists"),
        )

        executor = ToolExecutor()
        listing = await executor.list_tools(user_id="1", client_id="test_client")
        discovered = [
            t
            for t in listing.get("tools", [])
            if isinstance(t, dict) and str(t.get("name", "")).startswith("watchlists.")
        ]
        expected_names = {
            t["name"]
            for t in await WatchlistsModule(ModuleConfig(name="watchlists")).get_tools()
        }
        assert len(discovered) == 23  # nosec B101
        assert "watchlists.starter_lists.list" in expected_names  # nosec B101
        assert {t["name"] for t in discovered} == expected_names  # nosec B101
        assert all(t.get("canExecute") is True for t in discovered)  # nosec B101

        create_resp = await executor.execute(
            user_id="1",
            client_id="test_client",
            tool_name="watchlists.create",
            arguments={
                "name": "MCP Integration Watchlist",
                "domain": "news",
                "tags": ["mcp", "integration"],
            },
        )
        created_payload = create_resp["content"][0]["json"]
        assert created_payload["name"] == "MCP Integration Watchlist"  # nosec B101
        assert created_payload["domain"] == "news"  # nosec B101
        assert created_payload["tags"] == ["mcp", "integration"]  # nosec B101
        created_id = created_payload["id"]

        list_resp = await executor.execute(
            user_id="1",
            client_id="test_client",
            tool_name="watchlists.list",
            arguments={},
        )
        listed_payload = list_resp["content"][0]["json"]
        assert listed_payload["total"] == 1  # nosec B101
        assert len(listed_payload["items"]) == 1  # nosec B101
        assert listed_payload["items"][0]["id"] == created_id  # nosec B101
        assert listed_payload["items"][0]["name"] == "MCP Integration Watchlist"  # nosec B101
        assert db_file.exists()  # nosec B101
    finally:
        await reset_mcp_server()
