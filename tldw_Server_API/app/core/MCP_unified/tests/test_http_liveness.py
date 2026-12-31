"""HTTP liveness and explicit diagnostics for an isolated MCP server."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.MCP_unified import BaseModule, MCPServer, ModuleConfig, ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.adapters.tldw_runtime import build_default_runtime_dependencies
from tldw_Server_API.app.core.MCP_unified.modules.base import HealthStatus, ModuleHealth
from tldw_Server_API.app.core.MCP_unified.monitoring.metrics import MetricsCollector


@pytest.mark.integration
@pytest.mark.asyncio
async def test_liveness_skips_module_probes_and_diagnostics_stay_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure only calls from HTTP requests, excluding the registry's periodic sweep."""
    checks: list[str] = []

    class ProbeModule(BaseModule):
        async def on_initialize(self) -> None:
            pass

        async def on_shutdown(self) -> None:
            pass

        async def get_tools(self) -> list[dict[str, Any]]:
            return []

        async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any = None) -> Any:
            raise AssertionError("Health probes should never invoke tools")

        async def check_health(self) -> dict[str, bool]:
            return {"db": False}

        async def health_check(self) -> ModuleHealth:
            checks.append(self.config.name)
            return ModuleHealth(status=HealthStatus.DEGRADED, checks=await self.check_health())

    registry = ModuleRegistry()
    server = MCPServer(
        replace(
            build_default_runtime_dependencies(),
            module_registry=registry,
            metrics_collector=MetricsCollector(enable_prometheus=False),
        )
    )
    monkeypatch.setattr(server, "_register_default_modules", AsyncMock())
    monkeypatch.setattr(server, "_ensure_default_tool_permissions", AsyncMock())

    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_mcp_server_dep] = lambda: server
    app.dependency_overrides[endpoint.enforce_http_security] = lambda: None
    app.dependency_overrides[endpoint.get_mcp_auth_context] = lambda: None
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=1, roles=["admin"], permissions=["system.logs"], is_admin=True
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test/api/v1/mcp/") as client:
        cold = await client.get("health")
        assert cold.status_code == 503
        assert cold.json() == {"detail": "Server not initialized"}
        assert not server.initialized
        try:
            await server.initialize()
            await registry.stop_health_monitoring()
            for name in ("media", "notes"):
                await registry.register_module(name, ProbeModule, ModuleConfig(name=name))
            checks.clear()

            for _ in range(20):
                response = await client.get("health")
                assert response.status_code == 200
                assert response.json() == {"status": "healthy"}
            assert checks == []

            status = await client.get("status")
            assert status.status_code == 200
            assert status.json()["modules"]["degraded"] == 2
            assert sorted(checks) == ["media", "notes"]
            checks.clear()

            details = await client.get("modules/health")
            assert details.status_code == 200
            assert details.json()["health"]["media"]["status"] == "degraded"
            assert sorted(checks) == ["media", "notes"]
        finally:
            await server.shutdown()
