"""Mounted Skills catalog and disabled model-execution contract."""

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.core.MCP_unified.adapters.tldw_runtime import build_default_runtime_dependencies
from tldw_Server_API.app.core.MCP_unified.interfaces.runtime import AuthenticatedIdentity
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.server import MCPServer
from tldw_Server_API.app.core.Utils.app_services import app_services

_CONFIG = Path(__file__).resolve().parents[4] / "Config_Files" / "mcp_modules.yaml"
_CLASS = "tldw_Server_API.app.core.MCP_unified.modules.implementations.skills_runner_module:SkillsRunnerModule"


def _skills_entries():
    modules = yaml.safe_load(_CONFIG.read_text(encoding="utf-8"))["modules"]
    return {m["id"]: m for m in modules if m["id"] in {"skills", "skills_runner"}}


def test_shipped_runner_is_independently_disabled():
    modules = _skills_entries()
    assert modules["skills"]["enabled"] is True
    assert "skills_runner" in modules
    entry = modules["skills_runner"]
    assert entry["class"] == _CLASS
    assert entry["enabled"] is False
    assert entry["max_retries"] == 0
    assert entry["max_concurrent"] == 2
    assert entry["timeout_seconds"] == 75
    assert entry["settings"]["provider"] == "${MCP_SKILLS_RUNNER_PROVIDER:-}"
    assert entry["settings"]["model"] == "${MCP_SKILLS_RUNNER_MODEL:-}"


@pytest.mark.integration
@pytest.mark.parametrize("source", ["disabled", "yaml", "environment"])
async def test_mounted_runner_stays_unavailable_without_skill_policy(monkeypatch, tmp_path, source):
    from tldw_Server_API.app.api.v1.endpoints import mcp_unified_endpoint as endpoint
    from tldw_Server_API.app.core.MCP_unified.auth.jwt_manager import TokenData

    entries = _skills_entries()
    entry = {
        "id": "skills_runner",
        "class": _CLASS,
        "enabled": source == "yaml",
        "max_retries": 0,
        "max_concurrent": 2,
        "timeout_seconds": 75,
        "settings": {"provider": "private-provider-sentinel", "model": "private-model-sentinel"},
    }
    config = tmp_path / "modules.yaml"
    modules = [entries["skills"]]
    if source == "environment":
        monkeypatch.setenv("MCP_MODULES", f"alternate_runner={_CLASS}")
    else:
        monkeypatch.delenv("MCP_MODULES", raising=False)
        modules.append(entry)
    config.write_text(yaml.safe_dump({"modules": modules}), encoding="utf-8")
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(config))
    monkeypatch.setenv("MCP_ENABLE_MEDIA_MODULE", "false")
    deps = build_default_runtime_dependencies()
    if source == "yaml":
        deps.policy_context_provider = Mock(is_policy_context_enabled=Mock(return_value=False))
    deps.module_registry = ModuleRegistry()
    register = AsyncMock(wraps=deps.module_registry.register_module)
    monkeypatch.setattr(deps.module_registry, "register_module", register)
    deps.rbac_policy = Mock(check_permission=AsyncMock(return_value=True))
    deps.auth_provider = Mock(
        is_authnz_access_token=Mock(return_value=True),
        authenticate_authnz_websocket_token=AsyncMock(
            return_value=AuthenticatedIdentity(user_id="42", roles=["admin"], permissions=["*"])
        ),
    )
    factory = Mock()
    deps.model_completion_port_factory = factory
    server = MCPServer(dependencies=deps)
    monkeypatch.setattr(app_services(), "mcp_server", server)

    async def authenticated():
        return endpoint.McpAuthContext(
            user=TokenData(sub="42", roles=["admin"], permissions=["*"]),
            principal=None,
            api_key_info=None,
            raw_api_key=None,
        )

    app = FastAPI()
    app.include_router(endpoint.router, prefix="/api/v1")
    app.dependency_overrides[endpoint.get_mcp_auth_context] = authenticated
    logs = []
    sink = logger.add(logs.append, level="INFO")
    try:
        await server._register_default_modules()
        server.initialized = True
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:

            async def rpc(method, params):
                response = await client.post(
                    "/api/v1/mcp/request",
                    json={
                        "jsonrpc": "2.0",
                        "method": method,
                        "id": "skills",
                        "params": params,
                    },
                )
                assert response.status_code == 200
                return response.json()

            listing = await rpc("tools/list", {})
            names = {item["name"] for item in listing["result"]["tools"]}
            assert {name for name in names if name.startswith("skills.")} == {
                "skills.list",
                "skills.get",
                "skills.render",
            }
            call = {"name": "skills.run", "arguments": {"skill_name": "review"}}
            denied = await rpc("tools/call", call)
            assert denied["error"]["code"] == -32602
            assert denied["error"]["message"] == "Tool not found: skills.run"
            batch = await client.post(
                "/api/v1/mcp/request/batch",
                json=[
                    {"jsonrpc": "2.0", "method": "tools/call", "id": "batch", "params": call},
                ],
            )
            assert batch.status_code == 200
            assert batch.json()[0]["error"]["code"] == -32602
            assert batch.json()[0]["error"]["message"] == "Tool not found: skills.run"
            execute = await client.post(
                "/api/v1/mcp/tools/execute", json={"tool_name": "skills.run", "arguments": call["arguments"]}
            )
            assert execute.status_code == 400
            assert execute.json()["detail"] == "Tool not found: skills.run"
            status = await client.get("/api/v1/mcp/status")
            assert status.status_code == 200
            surface = status.json()["surface"]

        with TestClient(app) as ws_client:
            with ws_client.websocket_connect(
                "/api/v1/mcp/ws?client_id=skills-test", headers={"Authorization": "Bearer test"}
            ) as ws:
                ws.send_json({"jsonrpc": "2.0", "method": "tools/call", "id": "ws", "params": call})
                rejected = ws.receive_json()
                assert rejected["error"]["code"] == -32602
                assert rejected["error"]["message"] == "Tool not found: skills.run"
        assert not any(c.args[0] in {"skills_runner", "alternate_runner"} for c in register.await_args_list)
        factory.assert_not_called()
        assert "private-provider-sentinel" not in "".join(logs)
        assert "private-model-sentinel" not in "".join(logs)
        disabled = {item["id"]: item for item in surface["disabled_available"]}
        assert disabled["skills_runner"]["tier"] == "model_execution"
        assert disabled["skills_runner"]["requires_explicit_opt_in"] is True
        assert "unavailable" in disabled["skills_runner"]["next_action"].lower()
    finally:
        logger.remove(sink)
        await server.shutdown()
