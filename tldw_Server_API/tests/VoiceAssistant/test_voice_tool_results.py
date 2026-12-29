"""Voice command validation and spoken responses through the configured MCP runtime."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.endpoints import voice_assistant
from tldw_Server_API.app.core.MCP_unified.adapters.tldw_runtime import build_default_runtime_dependencies
from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry
from tldw_Server_API.app.core.MCP_unified.server import MCPServer
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionType, VoiceCommand, VoiceIntent, VoiceSessionContext


class _BookSearch(BaseModule):
    """A read-only catalog that only exists in this server's private registry."""

    async def on_initialize(self) -> None:
        pass

    async def on_shutdown(self) -> None:
        pass

    async def check_health(self) -> dict[str, bool]:
        return {"ok": True}

    async def get_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "books.search",
                "description": "Search a fixed local catalog",
                "inputSchema": {
                    "type": "object",
                    "properties": {"limit": {"type": "integer"}},
                    "required": ["limit"],
                },
                "annotations": {"readOnlyHint": True},
            }
        ]

    async def execute_tool(self, tool_name: str, arguments: dict[str, Any], context: Any = None) -> dict:
        books = ["Dune", "Foundation", "Solaris", "Neuromancer"]
        return {"results": [{"title": title} for title in books[: arguments["limit"]]]}


class _ReaderPolicy:
    async def check_permission(self, user_id, *args, **kwargs) -> bool:
        return str(user_id) == "42"


@pytest.fixture
async def catalog(fresh_services, monkeypatch):
    dependencies = build_default_runtime_dependencies()
    dependencies.module_registry = ModuleRegistry()
    dependencies.rbac_policy = _ReaderPolicy()
    server = MCPServer(dependencies=dependencies)
    fresh_services.mcp_server = server
    await server.module_registry.register_module("books", _BookSearch, ModuleConfig(name="books"))
    try:
        registry = VoiceCommandRegistry()
        command = VoiceCommand(
            id="catalog",
            name="Catalog",
            user_id=0,
            phrases=["find books"],
            action_type=ActionType.MCP_TOOL,
            action_config={"tool_name": "books.search"},
        )
        registry.register_command(command)
        router = VoiceCommandRouter(registry=registry)
        monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.get_voice_command_router", lambda: router)
        monkeypatch.setattr("tldw_Server_API.app.core.VoiceAssistant.get_voice_command_registry", lambda: registry)
        validation_spy = AsyncMock(wraps=server.protocol.validate_tool_call)
        monkeypatch.setattr(server.protocol, "validate_tool_call", validation_spy)
        protocol_spy = AsyncMock(wraps=server.protocol.process_request)
        monkeypatch.setattr(server.protocol, "process_request", protocol_spy)
        yield router, validation_spy, protocol_spy
    finally:
        await server.module_registry.unregister_module("books")
        await server.shutdown()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_validation_and_spoken_search_use_the_configured_catalog_and_caller(catalog):
    router, validation_spy, protocol_spy = catalog
    validation = await voice_assistant.validate_voice_command(
        "catalog",
        current_user=SimpleNamespace(id=42),
        persona_id=None,
        db=SimpleNamespace(execute_query=lambda *args, **kwargs: []),
    )
    assert validation.valid
    validation_spy.assert_awaited_once()
    name, arguments, context = validation_spy.await_args.args
    assert (name, arguments) == ("books.search", {})
    assert validation_spy.await_args.kwargs == {"validate_arguments": False}
    assert (context.user_id, context.client_id) == ("42", "voice_assistant")
    protocol_spy.assert_not_awaited()
    session = VoiceSessionContext(session_id="library", user_id=42)
    for limit, speech in (
        (0, "I didn't find any results."),
        (1, "I found one result: Dune"),
        (4, "I found 4 results. The top results are: Dune, Foundation, Solaris"),
    ):
        intent = VoiceIntent(
            action_type=ActionType.MCP_TOOL,
            raw_text="find books",
            action_config={"tool_name": "books.search"},
            entities={"limit": limit},
        )
        result = await router._execute_mcp_tool(intent, session)
        assert result.success and result.response_text == speech
        assert result.result_data["tool"] == "books.search"
        assert len(result.result_data["content"][0]["json"]["results"]) == limit
    assert [call.args[0].method for call in protocol_spy.await_args_list] == ["tools/call"] * 3
    validation_spy.assert_awaited_once()
    assert {(call.args[1].user_id, call.args[1].client_id) for call in protocol_spy.await_args_list} == {
        ("42", "voice_assistant")
    }


@pytest.mark.asyncio
@pytest.mark.integration
async def test_validation_refuses_a_tool_the_caller_cannot_use(catalog):
    _, validation_spy, protocol_spy = catalog
    validation = await voice_assistant.validate_voice_command(
        "catalog",
        current_user=SimpleNamespace(id=43),
        persona_id=None,
        db=SimpleNamespace(execute_query=lambda *args, **kwargs: []),
    )
    assert not validation.valid
    validation_spy.assert_awaited_once()
    name, arguments, context = validation_spy.await_args.args
    assert (name, arguments) == ("books.search", {})
    assert validation_spy.await_args.kwargs == {"validate_arguments": False}
    assert (context.user_id, context.client_id) == ("43", "voice_assistant")
    protocol_spy.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("tool_name", "payload", "speech"),
    [
        ("books.search", {"results": []}, "I didn't find any results."),
        ("books.search", {"results": [{"title": None, "name": "Book"}]}, "I found one result: Book"),
        ("notes.create", {"note_id": "n1"}, "I've created the note for you."),
        ("notes.delete", {"note_id": "n1", "action": "soft_deleted", "success": True}, "Done."),
        ("notes.update", {"note_id": "n1", "updated_fields": ["title"], "success": True}, "Done."),
        ("books.search", {"status": "ok"}, "Done."),
    ],
)
def test_json_content_formats_like_an_unwrapped_result(tool_name, payload, speech):
    router = VoiceCommandRouter()
    content = [{"type": "text", "text": "preface"}, {"type": "json", "json": payload}]
    assert router._format_tool_result(tool_name, {"content": content}) == speech
    assert router._format_tool_result(tool_name, payload) == speech


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_error_content_does_not_announce_success(monkeypatch):
    from tldw_Server_API.app.core.Tools.tool_executor import ToolExecutor

    envelope = {"isError": True, "content": [{"type": "json", "json": {"status": "failed"}}]}
    monkeypatch.setattr(ToolExecutor, "execute", AsyncMock(return_value=envelope))
    intent = VoiceIntent(
        action_type=ActionType.MCP_TOOL, raw_text="search", action_config={"tool_name": "books.search"}
    )
    session = VoiceSessionContext(session_id="library", user_id=42)
    result = await VoiceCommandRouter()._execute_mcp_tool(intent, session)
    assert not result.success
    assert "couldn't complete" in result.response_text
    assert result.result_data == envelope
