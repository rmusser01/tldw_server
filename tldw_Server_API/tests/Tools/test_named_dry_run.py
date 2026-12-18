"""Exercise the REST dry run with a real MCP registry and execution policy."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.tools import execute_tool_endpoint
from tldw_Server_API.app.api.v1.schemas.tools import ExecuteToolRequest
from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol
from tldw_Server_API.app.core.Tools import tool_executor

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


class _Probe(BaseModule):
    """One executable write, with separate lookup and invocation counters."""

    async def on_initialize(self) -> None:
        self.lookups = self.invocations = 0

    async def on_shutdown(self) -> None:
        pass

    async def check_health(self) -> dict[str, bool]:
        return {"ready": True}

    async def get_tools(self) -> list[dict]:
        self.lookups += 1
        return [
            {
                "name": f"{self.name}.record",
                "inputSchema": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
            }
        ]

    def is_write_tool_def(self, tool_def: dict) -> bool:
        return True

    def validate_tool_arguments(self, tool_name: str, arguments: dict) -> None:
        if arguments.get("count") == -1:
            raise ValueError("Negative count")

    async def execute_tool(self, tool_name: str, arguments: dict, context=None) -> dict:
        self.invocations += 1
        return {}


async def _setup(monkeypatch, extra: int = 0):
    protocol = MCPProtocol()
    registry = ModuleRegistry()
    protocol.module_registry = registry
    modules = []
    for index in range(extra + 1):
        name = f"probe{index}"
        await registry.register_module(name, _Probe, ModuleConfig(name=name))
        module = await registry.get_module(name)
        module.lookups = 0
        modules.append(module)
    monkeypatch.setattr(protocol, "_has_module_permission", AsyncMock(return_value=True))
    monkeypatch.setattr(protocol, "_has_tool_permission", AsyncMock(return_value=True))
    monkeypatch.setattr(protocol, "_resolve_effective_tool_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(protocol, "_evaluate_runtime_approval", AsyncMock())
    monkeypatch.setattr(protocol, "_make_idempotency_cache_key", Mock())
    monkeypatch.setattr(tool_executor, "get_mcp_server", lambda: SimpleNamespace(protocol=protocol))
    return protocol, modules


async def _dry_run(arguments: dict, name: str = "probe0.record"):
    request = ExecuteToolRequest(tool_name=name, arguments=arguments, dry_run=True, idempotency_key="unused")
    return await execute_tool_endpoint(request, SimpleNamespace(id=1, username="test"))


@pytest.mark.parametrize("extra", [0, 30])
async def test_validates_only_the_named_tool_without_preparing_execution(monkeypatch, extra):
    protocol, modules = await _setup(monkeypatch, extra)
    result = await _dry_run({"count": 7})
    assert result.result == {"validated": True}
    assert sum(module.invocations for module in modules) == 0
    assert sum(module.lookups for module in modules[1:]) == 0
    protocol._has_module_permission.assert_awaited_once()
    protocol._has_tool_permission.assert_awaited_once()
    protocol._evaluate_runtime_approval.assert_not_awaited()
    protocol._make_idempotency_cache_key.assert_not_called()


@pytest.mark.parametrize("arguments", [{}, {"count": "bad"}, {"count": 1, "extra": 2}, {"count": -1}])
async def test_rejects_invalid_arguments_before_dispatch(monkeypatch, arguments):
    protocol, modules = await _setup(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        await _dry_run(arguments)
    assert exc.value.status_code == 422
    assert modules[0].invocations == 0
    protocol._evaluate_runtime_approval.assert_not_awaited()


@pytest.mark.parametrize("reason", ["module", "tool", "policy", "unknown"])
async def test_rejects_missing_or_denied_tools_without_catalog_scan(monkeypatch, reason):
    protocol, modules = await _setup(monkeypatch, 10)
    protocol._has_module_permission.return_value = reason != "module"
    protocol._has_tool_permission.return_value = reason != "tool"
    if reason == "policy":
        protocol._resolve_effective_tool_policy.return_value = {"enabled": True, "denied_tools": ["probe0.record"]}
    name = "absent.record" if reason == "unknown" else "probe0.record"
    with pytest.raises(HTTPException) as exc:
        await _dry_run({"count": 1}, name)
    assert exc.value.status_code == 403
    assert sum(module.invocations for module in modules) == 0
    assert sum(module.lookups for module in modules[1:]) == 0
    protocol._evaluate_runtime_approval.assert_not_awaited()


async def test_dry_run_honors_context_without_consuming_approval(monkeypatch):
    await _setup(monkeypatch)
    verifier = Mock(return_value=(True, None))
    with pytest.raises(tool_executor.ToolExecutionError):
        await tool_executor.ToolExecutor().execute(
            user_id="1",
            client_id="test",
            tool_name="probe0.record",
            arguments={"count": 1},
            allowed_tools=["other"],
            validate_only=True,
            approval_token=str(uuid4()),
            approval_context={},
            approval_verifier=verifier,
        )
    verifier.assert_not_called()


async def test_http_dry_run_checks_required_arguments_without_dispatch(client_user_only, monkeypatch):
    protocol, modules = await _setup(monkeypatch)
    body = {"tool_name": "probe0.record", "dry_run": True}
    invalid = client_user_only.post("/api/v1/tools/execute", json=body)
    assert invalid.status_code == 422
    valid = client_user_only.post("/api/v1/tools/execute", json={**body, "arguments": {"count": 2}})
    assert valid.status_code == 200
    assert valid.json()["result"] == {"validated": True}
    assert modules[0].invocations == 0
    protocol._evaluate_runtime_approval.assert_not_awaited()


async def test_path_scope_requiring_approval_is_not_validated(monkeypatch):
    protocol, modules = await _setup(monkeypatch)
    scope = {"within_scope": False, "force_approval": True, "reason": "outside"}
    monkeypatch.setattr(protocol, "_evaluate_path_scope", AsyncMock(return_value=scope))
    with pytest.raises(HTTPException) as exc:
        await _dry_run({"count": 1})
    assert exc.value.status_code == 403
    assert modules[0].invocations == 0
    protocol._evaluate_runtime_approval.assert_not_awaited()
