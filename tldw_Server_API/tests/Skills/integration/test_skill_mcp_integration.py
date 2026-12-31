# tests/Skills/integration/test_skill_mcp_integration.py
#
# Integration tests for Skills context_integration module
#
import tempfile
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Skills.context_integration import (
    add_skill_tool_to_tools_list,
    build_system_message_with_skills,
    get_skill_tool_definition,
    get_skills_context_text,
    handle_skill_tool_call,
)
from tldw_Server_API.app.core.Skills.exceptions import SkillsError
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

pytestmark = pytest.mark.integration


@pytest.fixture()
def temp_env():
    """Provide temp dir with a SkillsService that has skills."""
    with tempfile.TemporaryDirectory() as tmpdir:
        base_path = Path(tmpdir)
        db_path = base_path / "ChaChaNotes.db"
        db = CharactersRAGDB(db_path=db_path, client_id="test_mcp")
        service = SkillsService(user_id=1, base_path=base_path, db=db)
        yield {
            "base_path": base_path,
            "db": db,
            "service": service,
            "user_id": 1,
        }
        db.close_connection()


@pytest.fixture()
def env_with_skills(temp_env):
    """Provide temp env with 2 skills already created."""
    import asyncio

    service = temp_env["service"]
    loop = asyncio.new_event_loop()
    loop.run_until_complete(
        service.create_skill(
            "summarize",
            '---\ndescription: Summarize text\nargument-hint: "[text]"\n---\nSummarize: $ARGUMENTS',
        )
    )
    loop.run_until_complete(
        service.create_skill(
            "review",
            "---\ndescription: Code review\n---\nReview the code:\n$ARGUMENTS",
        )
    )
    loop.close()
    return temp_env


class TestGetSkillsContextText:
    def test_returns_formatted_string(self, env_with_skills):
        env = env_with_skills
        text = get_skills_context_text(env["user_id"], env["base_path"], db=env["db"])

        assert "<available-skills>" in text
        assert "summarize" in text
        assert "review" in text
        assert "Summarize text" in text

    def test_returns_empty_when_no_skills(self, temp_env):
        env = temp_env
        text = get_skills_context_text(env["user_id"], env["base_path"], db=env["db"])
        assert text == ""


class TestBuildSystemMessageWithSkills:
    def test_appends_to_base(self, env_with_skills):
        env = env_with_skills
        result = build_system_message_with_skills(
            "You are a helpful assistant.",
            env["user_id"],
            env["base_path"],
            db=env["db"],
        )

        assert result.startswith("You are a helpful assistant.")
        assert "<available-skills>" in result
        assert "summarize" in result

    def test_returns_base_when_no_skills(self, temp_env):
        env = temp_env
        result = build_system_message_with_skills(
            "Base message",
            env["user_id"],
            env["base_path"],
            db=env["db"],
        )
        assert result == "Base message"

    @pytest.mark.asyncio
    async def test_async_variant_uses_async_context_payload(self, monkeypatch, temp_env):
        """Async chat paths should not call the synchronous Skills context scan."""
        env = temp_env

        async def _fake_async_payload(self):
            return {
                "available_skills": [{"name": "async-skill"}],
                "context_text": "<available-skills>\n- async-skill: Async context\n</available-skills>",
            }

        def _unexpected_sync_payload(self):
            raise AssertionError("async Skills context must not call sync payload")

        monkeypatch.setattr(SkillsService, "get_context_payload_async", _fake_async_payload)
        monkeypatch.setattr(SkillsService, "get_context_payload", _unexpected_sync_payload)

        from tldw_Server_API.app.core.Skills.context_integration import build_system_message_with_skills_async

        result = await build_system_message_with_skills_async(
            "Base message",
            env["user_id"],
            env["base_path"],
            db=env["db"],
        )

        assert result.startswith("Base message")
        assert "async-skill" in result


class TestGetSkillToolDefinition:
    def test_has_correct_schema(self):
        tool_def = get_skill_tool_definition()

        assert tool_def["type"] == "function"
        func = tool_def["function"]
        assert func["name"] == "Skill"
        assert "skill" in func["parameters"]["properties"]
        assert "args" in func["parameters"]["properties"]
        assert "skill" in func["parameters"]["required"]


class TestHandleSkillToolCall:
    @pytest.mark.asyncio
    async def test_success(self, env_with_skills):
        env = env_with_skills
        result = await handle_skill_tool_call(
            skill_name="summarize",
            args="this is my text",
            user_id=env["user_id"],
            base_path=env["base_path"],
            db=env["db"],
        )

        assert result["success"] is True
        assert result["skill_name"] == "summarize"
        assert "this is my text" in result["rendered_prompt"]
        assert result["execution_mode"] == "inline"

    @pytest.mark.asyncio
    async def test_not_found(self, temp_env):
        env = temp_env
        result = await handle_skill_tool_call(
            skill_name="nonexistent",
            args="",
            user_id=env["user_id"],
            base_path=env["base_path"],
            db=env["db"],
        )

        assert result["success"] is False
        assert "not found" in result["error"]

    @pytest.mark.asyncio
    async def test_sanitizes_backend_errors(self, monkeypatch, temp_env):
        env = temp_env

        async def fail_get_skill(self, name):
            raise SkillsError("skills backend exploded at /private/skills-context-cache")

        monkeypatch.setattr(SkillsService, "get_skill", fail_get_skill)

        result = await handle_skill_tool_call(
            skill_name="summarize",
            args="",
            user_id=env["user_id"],
            base_path=env["base_path"],
            db=env["db"],
        )

        assert result == {"success": False, "error": "skill_execution_failed"}

    @pytest.mark.asyncio
    async def test_returns_content_free_integrity_error(self, temp_env):
        from tldw_Server_API.app.core.Context_Integrity.models import (
            ContextIntegrityBootState,
            ContextIntegrityFinding,
        )
        from tldw_Server_API.app.core.Context_Integrity.resolver import (
            ContextIntegrityResolver,
            clear_global_context_integrity_resolver,
            set_global_context_integrity_resolver,
        )

        env = temp_env
        await env["service"].create_skill(
            "blocked-skill",
            "---\ndescription: Blocked\n---\nBody",
        )
        resolver = ContextIntegrityResolver(
            ContextIntegrityBootState(
                mode="enforce",
                degraded=False,
                manifest_sequence=1,
                manifest_digest="sha256:manifest",
                findings=(
                    ContextIntegrityFinding(
                        asset_id="skill:user:1/blocked-skill",
                        state="changed_approved_executable",
                        severity="error",
                        summary="changed",
                        remediation="review",
                        source_type="skill_file",
                    ),
                ),
            )
        )
        set_global_context_integrity_resolver(resolver)
        try:
            result = await handle_skill_tool_call(
                skill_name="blocked-skill",
                args="",
                user_id=env["user_id"],
                base_path=env["base_path"],
                db=env["db"],
            )
        finally:
            clear_global_context_integrity_resolver()

        assert result == {
            "success": False,
            "error": "context_integrity_blocked",
        }


class TestAddSkillToolToToolsList:
    def test_adds_when_skills_exist(self, env_with_skills):
        env = env_with_skills
        tools = [{"type": "function", "function": {"name": "Read"}}]
        result = add_skill_tool_to_tools_list(
            tools,
            env["user_id"],
            env["base_path"],
            db=env["db"],
        )

        tool_names = []
        for t in result:
            func = t.get("function", {})
            name = func.get("name") or t.get("name")
            if name:
                tool_names.append(name)

        assert "Skill" in tool_names
        assert "Read" in tool_names
        assert len(result) == 2  # Original + Skill

    def test_skips_when_no_skills(self, temp_env):
        env = temp_env
        tools = [{"type": "function", "function": {"name": "Read"}}]
        result = add_skill_tool_to_tools_list(
            tools,
            env["user_id"],
            env["base_path"],
            db=env["db"],
        )

        # Skill tool should NOT be added since no skills exist
        tool_names = []
        for t in result:
            func = t.get("function", {})
            name = func.get("name") or t.get("name")
            if name:
                tool_names.append(name)

        assert "Skill" not in tool_names
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_async_variant_uses_async_context_payload(self, monkeypatch, temp_env):
        """Async tool injection should use the async Skills service method."""
        env = temp_env

        async def _fake_async_payload(self):
            return {
                "available_skills": [{"name": "async-tool-skill"}],
                "context_text": "<available-skills />",
            }

        def _unexpected_sync_payload(self):
            raise AssertionError("async Skills tool injection must not call sync payload")

        monkeypatch.setattr(SkillsService, "get_context_payload_async", _fake_async_payload)
        monkeypatch.setattr(SkillsService, "get_context_payload", _unexpected_sync_payload)

        from tldw_Server_API.app.core.Skills.context_integration import add_skill_tool_to_tools_list_async

        result = await add_skill_tool_to_tools_list_async(
            [{"type": "function", "function": {"name": "Read"}}],
            env["user_id"],
            env["base_path"],
            db=env["db"],
        )

        tool_names = []
        for tool in result:
            func = tool.get("function", {})
            name = func.get("name") or tool.get("name")
            if name:
                tool_names.append(name)

        assert "Skill" in tool_names
        assert "Read" in tool_names


def _greeting(*, disabled: bool, invocable: bool = True) -> str:
    return (
        "---\ndescription: Greeting\ncontext: fork\nallowed-tools: [Echo]\n"
        f"disable-model-invocation: {str(disabled).lower()}\n"
        f"user-invocable: {str(invocable).lower()}\n---\nGreet $ARGUMENTS"
    )


@pytest.mark.asyncio
async def test_persona_rechecks_invocation_after_registry_reload(temp_env, monkeypatch):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.Skills.skill_executor import RequestContext

    service = temp_env["service"]
    provider = AsyncMock(return_value="hello")
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    tools = AsyncMock()
    tools.list_tools.return_value = {"tools": [{"name": "Echo"}]}
    ctx = RequestContext(user_id=1, default_provider="fake", tool_executor=tools, available_tools=["Echo"])

    async def dispatch():
        return await handle_skill_tool_call(
            "greet", "Sam", 1, temp_env["base_path"], db=temp_env["db"], request_context=ctx
        )

    await service.create_skill("greet", _greeting(disabled=False))
    assert "greet" in (await service.get_context_payload_async())["context_text"]
    await service.update_skill("greet", _greeting(disabled=True))
    assert (await service.get_context_payload_async())["available_skills"] == []
    assert await dispatch() == {"success": False, "error": "skill_not_invocable"}
    provider.assert_not_awaited()
    tools.list_tools.assert_not_awaited()
    tools.execute.assert_not_awaited()

    await service.update_skill("greet", _greeting(disabled=False))
    assert (await dispatch())["fork_output"] == "hello"
    provider.assert_awaited_once()
    await service.update_skill("greet", _greeting(disabled=False, invocable=False))
    assert await dispatch() == {"success": False, "error": "skill_not_invocable"}
    provider.assert_awaited_once()


@pytest.mark.asyncio
async def test_registry_can_revoke_model_dispatch_independently_of_file(temp_env):
    service = temp_env["service"]
    skill = await service.create_skill("greet", "Greet $ARGUMENTS")
    db = temp_env["db"]
    db.update_skill_registry("greet", {"disable_model_invocation": True}, expected_version=skill["version"])
    assert (await service.get_context_payload_async())["available_skills"] == []
    result = await handle_skill_tool_call("greet", "Sam", 1, temp_env["base_path"], db=db)
    assert result == {"success": False, "error": "skill_not_invocable"}


@pytest.fixture
def skill_command(temp_env, monkeypatch):
    """Run the real command router with fresh rate limit state and an isolated user DB."""
    from tldw_Server_API.app.core.Chat import command_router

    monkeypatch.setattr(command_router, "_buckets", command_router.UserCommandBuckets())
    monkeypatch.setattr(command_router, "_global_buckets", {})
    return command_router.CommandContext(
        user_id="1",
        request_meta={
            "chat_db": temp_env["db"],
            "user_base_dir": temp_env["base_path"],
            "tools": [{"name": "Echo"}],
            "selected_provider": "fake",
        },
    )


@pytest.mark.asyncio
async def test_explicit_user_only_command_preserves_rbac_and_user_invocable(temp_env, skill_command, monkeypatch):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Chat import chat_service, command_router

    provider = AsyncMock(return_value="hello")
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    service = temp_env["service"]
    await service.create_skill("greet", _greeting(disabled=True))
    ctx = skill_command
    denied = await command_router.async_dispatch_command(ctx, "skill", "greet Sam")
    assert denied.metadata["error"] == "permission_denied"
    provider.assert_not_awaited()

    ctx.auth_user_id = 1
    ctx.request_meta["permissions"] = ["chat.commands.skill"]
    result = await command_router.async_dispatch_command(ctx, "skill", "greet Sam")
    assert result.ok and result.content == "hello"
    provider.assert_awaited_once()

    await service.update_skill("greet", _greeting(disabled=True, invocable=False))
    hidden = await command_router.async_dispatch_command(ctx, "skill", "greet Sam")
    assert hidden.metadata["error"] == "skill_not_invocable"
    provider.assert_awaited_once()


@pytest.mark.asyncio
async def test_continued_tool_requests_surface_budget_error_to_model_and_command(temp_env, skill_command, monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Chat import chat_service, command_router
    from tldw_Server_API.app.core.Skills.skill_executor import RequestContext
    from tldw_Server_API.app.core.Tools import tool_executor

    await temp_env["service"].create_skill("greet", _greeting(disabled=False))
    requests = []

    async def provider(**kwargs):
        calls = [{"id": str(i), "function": {"name": "Echo", "arguments": "{}"}} for i in range(6)]
        return {"choices": [{"message": {"tool_calls": calls}}]}

    async def process_request(request, context):
        requests.append((request.method, request.params["name"], context.user_id))
        return SimpleNamespace(result={"text": "hello"})

    server = SimpleNamespace(protocol=SimpleNamespace(process_request=process_request))
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    monkeypatch.setattr(tool_executor, "get_mcp_server", lambda: server)
    ctx = RequestContext(
        user_id=1,
        default_provider="fake",
        tool_definitions=skill_command.request_meta["tools"],
        available_tools=["Echo"],
    )
    model = await handle_skill_tool_call(
        "greet",
        "",
        1,
        temp_env["base_path"],
        db=temp_env["db"],
        request_context=ctx,
    )
    assert model == {"success": False, "error": "skill_tool_budget_exhausted"}
    assert requests == [("tools/call", "Echo", "1")] * 5

    skill_command.auth_user_id = 1
    skill_command.request_meta["permissions"] = ["chat.commands.skill"]
    result = await command_router.async_dispatch_command(skill_command, "skill", "greet Sam")
    assert not result.ok
    assert result.metadata["error"] == "skill_tool_budget_exhausted"
    assert requests == [("tools/call", "Echo", "1")] * 10


@pytest.mark.asyncio
async def test_persona_tool_refuses_user_only_skill_before_provider(temp_env, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Chat import chat_service
    from tldw_Server_API.app.core.Persona import live_stream_tools

    await temp_env["service"].create_skill("greet", _greeting(disabled=True))
    provider = AsyncMock(return_value="hello")
    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", provider)
    monkeypatch.setattr(
        live_stream_tools.DatabasePaths, "get_user_base_directory", staticmethod(lambda uid: temp_env["base_path"])
    )
    state = SimpleNamespace(
        authenticated_user_id="1",
        persona_scope_db=temp_env["db"],
        deps=SimpleNamespace(handle_skill_tool_call=handle_skill_tool_call),
        _api_key_scope_allows=lambda scope: True,
    )
    result = await live_stream_tools._call_skill(state, "greet", "Sam", policy={"allow": True})
    assert result["ok"] is False
    assert result["error"] == "skill_not_invocable"
    assert result["output"] is None
    provider.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_text_cannot_dispatch_an_explicit_skill_command(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.Chat import command_router, completion_admission

    monkeypatch.setenv("CHAT_COMMANDS_ENABLED", "1")
    assert command_router.commands_enabled()
    assert command_router.parse_slash_command("/skill greet Sam") == ("skill", "greet Sam")
    dispatch = AsyncMock()
    monkeypatch.setattr(command_router, "async_dispatch_command", dispatch)
    messages = [
        SimpleNamespace(role="user", content="Hello"),
        SimpleNamespace(role="assistant", content="/skill greet Sam"),
        SimpleNamespace(role="tool", content="/skill greet Sam"),
    ]
    state = SimpleNamespace(
        request_data=SimpleNamespace(
            messages=messages,
            conversation_id=None,
            character_id=None,
            tools=[],
            tldw_turn=None,
        ),
        current_user=SimpleNamespace(id=1, permissions=["chat.commands.skill"]),
        chat_db=None,
        user_base_dir=None,
        selected_provider="fake",
        selected_model=None,
    )
    await completion_admission._apply_chat_slash_command(state)
    dispatch.assert_not_awaited()
