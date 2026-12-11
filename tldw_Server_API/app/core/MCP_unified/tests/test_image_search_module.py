"""Image tools preserve original arguments and independent operation schemas."""

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.protocol_types import RequestContext
from tldw_Server_API.app.core.MCP_unified.tests.test_protocol_tool_hooks import _protocol
from tldw_Server_API.tests.Image_Search.test_service import inline
from tldw_Server_API.tests.Image_Search.test_service import service as service


def test_module_sanitizer_cannot_repair_invalid_base64():
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule

    module = ImageSearchModule.__new__(ImageSearchModule)
    with pytest.raises(ValidationError):
        module.sanitize_input({"image_base64": "aG\x00k=", "mime_type": "image/png"})


@pytest.mark.parametrize(
    "raw",
    [
        {"upload_id": True},
        {"image_url": None},
        {"upload_id": 1, "limit": True},
        {"upload_id": 1, "unexpected": 1},
        {"upload_id": 1, "mime_type": "image/png"},
    ],
)
def test_sanitizer_rejects_original_invalid_arguments(raw):
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule

    with pytest.raises(ValidationError):
        ImageSearchModule.__new__(ImageSearchModule).sanitize_input(raw)


async def test_three_tools_have_strict_schemas_and_external_network_classification():
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule

    module = ImageSearchModule(ModuleConfig(name="image_search"), service=object())
    await module.initialize()
    try:
        tools = await module.get_tools()
        assert [tool["name"] for tool in tools] == ["web.image_sources", "web.image_similar", "web.image_identify"]
        for tool in tools:
            assert tool["inputSchema"]["additionalProperties"] is False
            assert tool["metadata"]["uses_network"] is True
            assert tool["metadata"]["readOnlyHint"] is True
        raw = {"upload_id": 1}
        assert module.sanitize_input(raw) is raw
    finally:
        await module.shutdown()


async def test_initialized_module_uses_shared_service_and_current_backend_grants(service):
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule

    instance, submissions, config, _ = service
    protocol, _, _ = _protocol()
    module = ImageSearchModule(
        ModuleConfig(name="image_search"),
        service=instance,
        authorize_context=protocol._tool_execution_security.has_tool_permission,
    )
    await module.initialize()
    context = RequestContext(request_id="mcp", user_id="u1", metadata={"roles": ["untrusted"]})
    try:
        result = await module.execute_tool("web.image_sources", inline().model_dump(exclude_unset=True), context)
        assert result["ok"] is True
        assert result["result_count"] == 1
        assert len(submissions) == 1
        assert await module.get_resources_for_context(context)
        config.allowed_user_ids.clear()
        assert await module.get_resources_for_context(context) == []
        result = await module.execute_tool("web.image_sources", inline().model_dump(exclude_unset=True), context)
        assert result["reason_code"] == "backend_not_found"
        assert result["operation"] == "sources"
        assert len(submissions) == 1
    finally:
        await module.shutdown()


@pytest.mark.parametrize(
    "arguments",
    [
        {"upload_id": True},
        {"image_url": None},
        {"upload_id": 1, "limit": True},
        {"upload_id": 1, "unexpected": "private-image"},
        {"upload_id": 1, "mime_type": "image/png"},
        {"image_base64": "aG\x00k=", "mime_type": "image/png"},
    ],
)
async def test_real_initialized_protocol_rejects_original_arguments_before_provider(service, arguments):
    from functools import partial

    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
    from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPRequest

    instance, submissions, _, _ = service
    registry = ModuleRegistry()
    await registry.register_module(
        "image_search", partial(ImageSearchModule, service=instance), ModuleConfig(name="image_search")
    )
    module = await registry.find_module_for_tool("web.image_sources")
    protocol, _, _ = _protocol(module=module)
    protocol.module_registry = registry
    response = await protocol.process_request(
        MCPRequest(id="test", method="tools/call", params={"name": "web.image_sources", "arguments": arguments}),
        RequestContext("test", user_id="u1"),
    )
    assert response.error.code == -32602
    assert "private-image" not in response.model_dump_json()
    assert submissions == []
    await registry.shutdown_all()


async def test_real_protocol_one_logical_call_and_safe_hooks_on_provider_failure(service):
    from functools import partial

    from tldw_Server_API.app.core.MCP_unified.modules.implementations.image_search_module import ImageSearchModule
    from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPRequest

    instance, submissions, _, _ = service

    async def failed(*args, **kwargs):
        submissions.append("sent")
        raise RuntimeError("private-provider-body")

    instance.adapters["b"] = failed
    registry = ModuleRegistry()
    await registry.register_module(
        "image_search",
        partial(ImageSearchModule, service=instance),
        ModuleConfig(name="image_search", max_retries=7, timeout_seconds=1),
    )
    module = await registry.find_module_for_tool("web.image_sources")
    protocol, _, hooks = _protocol(module=module)
    protocol.module_registry = registry
    response = await protocol.process_request(
        MCPRequest(
            id="test",
            method="tools/call",
            params={"name": "web.image_sources", "arguments": inline().model_dump(exclude_unset=True)},
        ),
        RequestContext("test", user_id="u1"),
    )
    assert response.error is None
    assert submissions == ["sent"]
    assert module.config.timeout_seconds == 70 and module.config.max_retries == 0
    assert hooks.before_contexts and hooks.after_contexts
    assert all(
        context.tool_args == {} and context.arguments_hash is None
        for context in hooks.before_contexts + hooks.after_contexts
    )
    assert "private-provider-body" not in response.model_dump_json()
    await registry.shutdown_all()


@pytest.mark.parametrize(("flag", "enabled"), [("false", False), ("true", False), ("true", True), (None, True)])
async def test_actual_server_optin_registration_and_scoped_resource_authority(
    service, monkeypatch, tmp_path, flag, enabled
):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Image_Search.config import ImageSearchSettings
    from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
    from tldw_Server_API.app.core.MCP_unified.protocol import MCPRequest
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer

    instance, _, _, _ = service
    if flag is None:
        monkeypatch.delenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", raising=False)
    else:
        monkeypatch.setenv("MCP_ENABLE_IMAGE_SEARCH_MODULE", flag)
    monkeypatch.setenv("MCP_ENABLE_MEDIA_MODULE", "false")
    monkeypatch.setenv("MCP_MODULES_CONFIG", str(tmp_path / "absent.yaml"))
    monkeypatch.setenv("IMAGE_SEARCH_CONFIG", "{}")
    server = MCPServer()
    registry = ModuleRegistry()
    protocol, _, _ = _protocol()
    protocol.module_registry = registry
    server.module_registry = registry
    server.protocol = protocol
    server.app_host = SimpleNamespace(
        state=SimpleNamespace(
            image_search_service=instance,
            image_search_settings=ImageSearchSettings() if enabled else None,
        )
    )
    await server._register_default_modules()
    module = await registry.get_module("image_search")
    assert (module is not None) is enabled
    if enabled:
        context = RequestContext("resource", user_id="u1")
        response = await protocol.process_request(MCPRequest(id="list", method="resources/list", params={}), context)
        assert response.result["resources"]

        async def denied_policy(**kwargs):
            return {"enabled": True, "denied_tools": ["web.image_sources", "web.image_similar", "web.image_identify"]}

        original_resolver = protocol._tool_execution_security.dependencies.effective_policy_resolver
        context.metadata["mcp_policy_context_enabled"] = True
        protocol._tool_execution_security.dependencies.effective_policy_resolver = SimpleNamespace(
            resolve_for_context=denied_policy
        )
        response = await protocol.process_request(MCPRequest(id="profile", method="resources/list", params={}), context)
        assert response.result["resources"] == []
        with pytest.raises(PermissionError):
            await module.read_resource("image-search://backends", context)
        protocol._tool_execution_security.dependencies.effective_policy_resolver = original_resolver
        context.metadata.pop("_mcp_effective_tool_policy", None)
        context.metadata["permissions"] = [
            "mcp:tool:unrelated",
            "mcp:module:image_search",
            "mcp:resource:image-search://backends",
        ]
        response = await protocol.process_request(MCPRequest(id="list", method="resources/list", params={}), context)
        assert response.result["resources"] == []
        with pytest.raises(PermissionError):
            await module.read_resource("image-search://backends", context)
    await registry.shutdown_all()
