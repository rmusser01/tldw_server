"""Exercise voice through the gateway and a configured local provider with HTTP stubbed."""

import json

import httpx
import pytest

from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.LLM_Calls import adapter_registry
from tldw_Server_API.app.core.LLM_Calls.providers.local_adapters import LocalLLMAdapter
from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionType, VoiceCommand
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def voice(monkeypatch):
    calls = []
    replies = []

    def fetch(**kwargs):
        calls.append(kwargs["json"]["messages"])
        return httpx.Response(
            200,
            request=httpx.Request(kwargs["method"], kwargs["url"]),
            json={"choices": [{"message": {"role": "assistant", "content": replies.pop(0)}}]},
        )

    # Only the test adapter may be reached, including if routing regresses.
    providers = adapter_registry.ChatProviderRegistry(include_defaults=False)
    providers.register_adapter("local-llm", LocalLLMAdapter)
    monkeypatch.setattr(adapter_registry, "get_registry", lambda: providers)
    monkeypatch.setattr(LocalLLMAdapter, "http_fetcher", staticmethod(fetch))
    monkeypatch.setenv("LOCAL_LLM_API_URL", "http://127.0.0.1:18082")
    monkeypatch.setattr(config_llm_providers, "load_and_log_configs", lambda: {"API": {"default_api": "local-llm"}})

    sessions = VoiceSessionManager()
    registry = VoiceCommandRegistry()
    registry.load_defaults()
    router = VoiceCommandRouter(registry=registry, parser=IntentParser(registry), session_manager=sessions)
    try:
        yield router, calls, replies
    finally:
        await sessions.stop()


async def test_follow_up_sends_only_recent_complete_chat_pairs_once(voice):
    router, calls, replies = voice
    session_id = None
    for index in range(4):
        replies.extend(['{"intent":"chat"}', f"Reply {index}"])
        result, session_id = await router.process_command(f"Question {index}", 1, session_id, persona_id="one")
        assert result.success and result.response_text == f"Reply {index}"

    assert len(calls) == 8
    assert calls[-2][1:] == [
        {"role": "user", "content": "Question 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "Question 3"},
    ]
    assert calls[-1][1:] == [
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "Reply 1"},
        *calls[-2][1:],
    ]
    replies.extend(['{"intent":"chat"}', "Fresh reply"])
    result, _ = await router.process_command("Fresh start", 1, session_id, persona_id="two")
    assert result.success
    for messages in calls[-2:]:
        assert messages[1:] == [{"role": "user", "content": "Fresh start"}]


@pytest.mark.parametrize("entities", [{}, {"topic": "cloud {nine}", "style": {"tone": "quiet"}}])
async def test_classification_and_help_share_enabled_persona_commands(voice, entities):
    router, calls, replies = voice
    for name, owner, enabled in (
        ("Other", "two", True),
        ("Hidden", "one", False),
        ("Legacy", None, True),
        ("Active", "one", True),
    ):
        router.registry.register_command(
            VoiceCommand(
                id=f"cmd-{name}",
                name=name,
                user_id=1,
                persona_id=owner,
                enabled=enabled,
                phrases=[f"run {name}"],
                action_type=ActionType.LLM_CHAT,
                action_config={},
            )
        )
    replies.append(json.dumps({"intent": "command", "command_name": "Active", "entities": entities}))
    parsed = await router.parser.parse("compose something", 1, persona_id="one")
    assert parsed.intent.command_id == "cmd-Active"
    assert parsed.intent.entities == entities
    prompt = calls[0][0]["content"]
    result, _ = await router.process_command("help", 1, persona_id="one")
    names = result.result_data["available_commands"]
    for visible in ("Active", "Help"):
        assert f"- {visible}:" in prompt and visible in names
    for hidden in ("Hidden", "Other", "Legacy"):
        assert f"- {hidden}:" not in prompt and hidden not in names
        replies.append(json.dumps({"intent": "command", "command_name": hidden, "entities": {}}))
        parsed = await router.parser.parse("compose something", 1, persona_id="one")
        assert parsed.intent.command_id is None


async def test_no_persona_does_not_advertise_persona_libraries(voice):
    router, calls, replies = voice
    for scope, name in (("one", "Scoped"), (None, "Unscoped")):
        router.registry.register_command(
            VoiceCommand(
                id=f"cmd-{name}",
                user_id=1,
                persona_id=scope,
                name=name,
                phrases=[f"run {name}"],
                action_type=ActionType.LLM_CHAT,
                action_config={},
            )
        )
    replies.append('{"intent":"command","command_name":"Scoped"}')
    parsed = await router.parser.parse("compose something", 1)
    result, _ = await router.process_command("help", 1)
    assert parsed.intent.command_id is None
    assert "- Scoped:" not in calls[0][0]["content"]
    assert "- Unscoped:" in calls[0][0]["content"]
    assert "Scoped" not in result.result_data["available_commands"]
    assert "Unscoped" in result.result_data["available_commands"]
