"""Check saved history after prompt templating, at both provider dispatch boundaries."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.api.v1.endpoints.chat import _save_message_turn_to_db
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.core.Chat import chat_orchestrator, chat_service
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.tests.Chat.integration.test_chat_image_recovery import image_data

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sync", "async"])
def replay_at_provider(mock_chacha_db, monkeypatch, request):
    """Write real chat rows and capture the request delivered to the adapter."""
    db = mock_chacha_db
    conversation_id = db.add_conversation({"title": "Saved history", "client_id": db.client_id})
    adapter = MagicMock(async_chat_is_native=True)
    adapter.chat.return_value = {}
    adapter.achat = AsyncMock(return_value={})
    registry = MagicMock()
    registry.get_adapter.return_value = adapter
    monkeypatch.setattr(gateway, "_get_llm_registry", lambda: registry)

    async def replay(history, current, *, first_message_update=None):
        for index, message in enumerate(history):
            message_id = await _save_message_turn_to_db(
                db,
                conversation_id,
                {**message, "timestamp": f"2025-01-01T00:00:{index:02}Z"},
                use_transaction=True,
            )
            if index == 0 and first_message_update is not None:
                assert db.update_message(message_id, first_message_update, expected_version=1)
        chat_request = ChatCompletionRequest(
            model="model",
            messages=[current],
            conversation_id=conversation_id,
            history_message_order="asc",
            save_to_db=False,
        )
        character, _, _, _, messages, _ = await chat_service.build_context_and_messages(
            db,
            chat_request,
            asyncio.get_running_loop(),
            MagicMock(),
            False,
            conversation_id,
            _save_message_turn_to_db,
        )
        system, messages = chat_service.apply_prompt_templating(chat_request, character, messages)
        args = {
            "api_endpoint": "e2e-fake",
            "model": "model",
            "app_config": {},
            "messages_payload": messages,
            "system_message": system,
            "streaming": False,
        }
        if request.param == "async":
            await chat_orchestrator.chat_api_call_async(**args)
            return adapter.achat.await_args.args[0]["messages"]
        chat_orchestrator.chat_api_call(**args)
        return adapter.chat.call_args.args[0]["messages"]

    return replay


@pytest.mark.parametrize("result_text", ['{"temperature":12}', ""])
async def test_replays_tool_call_and_named_result_in_order(replay_at_provider, result_text):
    call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Boston"}'}}
    assistant = {"role": "assistant", "name": "Forecast", "content": None, "tool_calls": [call]}
    result = {"role": "tool", "name": "weather", "tool_call_id": "call_1", "content": result_text}
    current = {"role": "user", "content": "Explain the forecast"}
    messages = await replay_at_provider([assistant, result], current)
    assert messages == [
        assistant,
        result,
        {"role": "user", "content": [{"type": "text", "text": current["content"]}]},
    ]


async def test_replays_call_only_legacy_function(replay_at_provider):
    assistant = {
        "role": "assistant",
        "name": "Forecast",
        "content": None,
        "function_call": {"name": "weather", "arguments": "{}"},
    }
    messages = await replay_at_provider([assistant], {"role": "user", "content": "Continue"})
    assert messages[0] == assistant


@pytest.mark.parametrize("kind", ["tool_calls", "function_call"])
async def test_ranking_a_call_only_turn_keeps_its_placeholder_out_of_context(replay_at_provider, kind):
    function = {"name": "weather", "arguments": "{}"}
    payload = [{"id": "call_1", "type": "function", "function": function}] if kind == "tool_calls" else function
    assistant = {"role": "assistant", "name": "Forecast", "content": None, kind: payload}
    messages = await replay_at_provider(
        [assistant],
        {"role": "user", "content": "Continue"},
        first_message_update={"ranking": 1},
    )
    assert messages[0] == assistant


@pytest.mark.parametrize("edit_after_save", [False, True], ids=["submitted-text", "edited-text"])
async def test_replays_real_text_on_tool_call(replay_at_provider, edit_after_save):
    text = "[tool_call: unrelated]" if edit_after_save else "[tool_call: weather]"
    call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
    assistant = {
        "role": "assistant",
        "name": "Forecast",
        "content": None if edit_after_save else text,
        "tool_calls": [call],
    }
    result = {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}
    messages = await replay_at_provider(
        [assistant, result],
        {"role": "user", "content": "Continue"},
        first_message_update={"content": text} if edit_after_save else None,
    )
    assert messages[0] == {**assistant, "content": [{"type": "text", "text": text}]}


@pytest.mark.parametrize("other_turns", [False, True], ids=["sole-history", "surrounded"])
async def test_image_only_history_preserves_its_turn(replay_at_provider, other_turns):
    def image_message(color, detail):
        _, url = image_data(color)
        return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url, "detail": detail}}]}

    prior = image_message("blue", "low")
    selected = image_message("red", "high")
    current = image_message("green", "auto")
    before = {"role": "user", "content": [{"type": "text", "text": "Before"}]}
    after = {"role": "user", "content": [{"type": "text", "text": "After"}]}
    history = [prior, before, selected, after] if other_turns else [selected]
    assert await replay_at_provider(history, current) == [*history, current]
