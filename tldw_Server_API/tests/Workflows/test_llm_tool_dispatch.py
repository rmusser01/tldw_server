"""A scripted model calls a real registered read-only MCP tool."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core import MCP_unified as mcp
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.MCP_unified.adapters import tldw_runtime
from tldw_Server_API.app.core.Workflows.adapters.llm import run_llm_with_tools_adapter

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

TOOL = {"name": "read_marker", "description": "Read a marker", "parameters": {"type": "object"}}
CONTEXT = {"user_id": "42", "workflow_mcp_policy": {"allowlist": ["read_*"], "scopes": ["marker.read"]}}


def proposed(key, name="read_marker", arguments="{}"):
    return {"id": key, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.fixture
async def runtime(monkeypatch):
    seen = []

    class Reader(mcp.BaseModule):
        async def on_initialize(self):
            pass

        async def on_shutdown(self):
            pass

        async def check_health(self):
            return {"ok": True}

        async def get_tools(self):
            return [
                {
                    "name": "read_marker",
                    "description": "Read a marker",
                    "inputSchema": TOOL["parameters"],
                    "metadata": {"scopes": ["marker.read"], "readOnlyHint": True},
                }
            ]

        async def execute_tool(self, tool_name, arguments, context=None):
            seen.append((context.user_id, tool_name, arguments))
            return {"marker": "blue"}

    registry = mcp.ModuleRegistry()
    await registry.register_module("marker", Reader, mcp.ModuleConfig(name="marker"))
    monkeypatch.setattr(tldw_runtime, "get_module_registry", lambda: registry)
    server = mcp.MCPServer()
    server.initialized = True
    monkeypatch.setattr(server.rbac_policy, "check_permission", AsyncMock(return_value=True))
    monkeypatch.setattr(mcp, "get_mcp_server", lambda: server)
    try:
        yield seen, server
    finally:
        await registry.unregister_module("marker")


def model(monkeypatch, proposals, *, repeat=False):
    history = []

    async def generate(**kwargs):
        history.append(kwargs)
        message = {"role": "assistant", "content": "finished"}
        if len(history) == 1 or repeat:
            message.update(content=None, tool_calls=proposals)
        return {"choices": [{"message": message}]}

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", generate)
    return history


async def test_dispatch_through_installed_registry(runtime, monkeypatch):
    seen, _ = runtime
    history = model(monkeypatch, [proposed("a")])
    result = await run_llm_with_tools_adapter({"prompt": "get the marker", "tools": [TOOL]}, CONTEXT)
    assert seen == [("42", "read_marker", {})]
    assert result["text"] == "finished" and result["iterations"] == 2
    assert history[0]["tools"][0]["function"]["name"] == "read_marker"
    sent = history[1]["messages"][-1]
    assert sent["role"] == "tool" and sent["tool_call_id"] == "a"
    assert json.loads(sent["content"])["content"][0]["json"]["marker"] == "blue"


@pytest.mark.parametrize("option", [{"max_tool_rounds": 1}, {"max_tool_calls": 1}])
async def test_multiple_calls_share_one_round_and_one_assistant_message(runtime, monkeypatch, option):
    seen, _ = runtime
    calls = [proposed("first"), proposed("second")]
    history = model(monkeypatch, calls, repeat=True)
    controls = {"temperature": 0, "max_tokens": 123, "tool_choice": "required"}
    messages = [{"role": "system", "content": "history"}, {"role": "user", "content": "go"}]
    config = {**controls, "tools": [TOOL], **option, "messages": messages}
    out = await run_llm_with_tools_adapter(config, CONTEXT)
    assert len(history) == out["iterations"] == 2
    assert len(seen) == len(out["tool_results"]) == 2
    assert history[0]["messages"] == messages and len(messages) == 2
    assert all(history[0][k] == v for k, v in controls.items())
    assert history[1]["temperature"] == 0 and history[1]["max_tokens"] == 123
    assert history[1].get("tools") is None and history[1].get("tool_choice") in ("none", None)
    final = history[1]["messages"]
    assert [m["role"] for m in final] == ["system", "user", "assistant", "tool", "tool"]
    assert final[2]["tool_calls"] == calls
    assert [m["tool_call_id"] for m in final[-2:]] == ["first", "second"]


@pytest.mark.parametrize(
    "reason", ["malformed", "array", "undeclared", "unknown", "owner", "policy", "scope", "rbac", "manual", "none"]
)
async def test_invalid_or_disallowed_calls_never_execute(runtime, monkeypatch, reason):
    seen, server = runtime
    context = dict(CONTEXT)
    config = {"tools": [TOOL], "prompt": "test"}
    call = proposed("request")
    if reason in {"malformed", "array"}:
        call["function"]["arguments"] = "{" if reason == "malformed" else "[]"
    elif reason == "undeclared":
        config["tools"] = []
    elif reason == "unknown":
        call["function"]["name"] = "read_missing"
        config["tools"] = [{**TOOL, "name": "read_missing"}]
    elif reason == "owner":
        context = {"inputs": {"user_id": "42"}, "workflow_mcp_policy": CONTEXT["workflow_mcp_policy"]}
    elif reason == "policy":
        context["workflow_mcp_policy"] = {"allowlist": ["other"], "scopes": ["marker.read"]}
    elif reason == "scope":
        context["workflow_mcp_policy"] = {"allowlist": ["read_marker"]}
    elif reason == "rbac":
        server.rbac_policy.check_permission.return_value = False
    elif reason == "manual":
        config["auto_execute"] = False
    else:
        config["tool_choice"] = "none"
    history = model(monkeypatch, [call])
    result = await run_llm_with_tools_adapter(config, context)
    assert seen == []
    if reason in {"manual", "none"}:
        assert len(history) == 1 and result["tool_results"] == []
    else:
        assert result["tool_results"] == [{"tool": call["function"]["name"], "error": "tool_execution_error"}]
        assert history[-1]["messages"][-1]["tool_call_id"] == "request"


async def test_cancel_after_model_before_execution(runtime, monkeypatch):
    seen, _ = runtime
    history = model(monkeypatch, [proposed("a")])
    context = {**CONTEXT, "is_cancelled": lambda: bool(history)}
    result = await run_llm_with_tools_adapter({"prompt": "test", "tools": [TOOL]}, context)
    assert result == {"__status__": "cancelled"}
    assert not seen and len(history) == 1


async def test_engine_uses_stored_owner_and_workflow_policy(runtime, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    seen, _ = runtime
    model(monkeypatch, [proposed("stored")])
    run = SimpleNamespace(
        run_id="request",
        tenant_id="home",
        user_id="42",
        definition_snapshot_json=json.dumps({"mcp_policy": CONTEXT["workflow_mcp_policy"]}),
    )
    engine = SimpleNamespace(db=SimpleNamespace(is_cancel_requested=lambda _: False))
    await WorkflowEngine._run_step_adapter(
        engine,
        "llm_with_tools",
        {"prompt": "marker", "tools": [TOOL]},
        {"user_id": "90", "workflow_mcp_policy": {"allowlist": ["other"]}},
        {},
        run,
    )
    assert seen == [("42", "read_marker", {})]


async def test_legacy_zero_rounds_makes_one_text_request(runtime, monkeypatch):
    seen, _ = runtime
    history = model(monkeypatch, [proposed("unused")])
    result = await run_llm_with_tools_adapter({"tools": [TOOL], "max_tool_calls": 0}, CONTEXT)
    assert len(history) == result["iterations"] == 1
    assert not history[0].get("tools") and not seen


@pytest.mark.parametrize("limit", [0, 21])
async def test_invalid_catalog_limits_do_not_dispatch(runtime, monkeypatch, limit):
    history = model(monkeypatch, [proposed("unused")])
    result = await run_llm_with_tools_adapter({"tools": [TOOL], "max_tool_rounds": limit}, CONTEXT)
    assert result["error"] == "llm_with_tools_error" and not history


async def test_cancelled_dispatch_propagates(runtime, monkeypatch):
    _, server = runtime
    history = model(monkeypatch, [proposed("request")])
    monkeypatch.setattr(server, "handle_http_request", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await run_llm_with_tools_adapter({"tools": [TOOL]}, CONTEXT)
    assert len(history) == 1


async def test_named_choice_cannot_dispatch_another_declared_tool(runtime, monkeypatch):
    seen, _ = runtime
    history = model(monkeypatch, [proposed("other")])
    choice = {"type": "function", "function": {"name": "read_other"}}
    tools = [TOOL, {**TOOL, "name": "read_other"}]
    result = await run_llm_with_tools_adapter({"tools": tools, "tool_choice": choice}, CONTEXT)
    assert history[0]["tool_choice"] == choice and not seen
    assert result["tool_results"] == [{"tool": "read_marker", "error": "tool_execution_error"}]
