"""Chat gateway coverage for provider tool history and explicit tool choices."""

from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.exceptions import ChatBadRequestError
from tldw_Server_API.app.core.LLM_Calls import chat_calls
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call

pytestmark = pytest.mark.integration


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Capture the provider's HTTP request while exercising the actual gateway and adapter."""
    factory = Mock()
    response = factory.return_value.post.return_value
    response.status_code = 200
    response.headers = {"content-type": "text/event-stream"}
    response.json.return_value = {"choices": []}
    response.iter_lines.return_value = ['data: {"choices":[{"delta":{"content":"ok"}}]}', "data: [DONE]"]
    monkeypatch.setattr(chat_calls, "create_session_with_retries", factory)
    return factory


def _send(provider: str, stream: bool, **kwargs: Any) -> None:
    """Drain streaming responses to exercise the complete provider path."""
    result = perform_chat_api_call(
        api_provider=provider,
        api_key="test-key",
        streaming=stream,
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        **kwargs,
    )
    if stream:
        list(result)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("vision", [False, True])
def test_moonshot_keeps_call_only_turn_and_matching_result(transport: Mock, stream: bool, vision: bool) -> None:
    system = {"role": "system", "content": "Original instructions"}
    text = {"type": "text", "text": "Look up the tag"}
    image = {"type": "image_url", "image_url": {"url": "https://example.org/tag.png"}}
    call = {"id": "call_7", "type": "function", "function": {"name": "lookup", "arguments": '{"tag":"oak"}'}}
    assistant = {"role": "assistant", "content": None, "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "call_7", "content": "oak"}
    _send(
        "moonshot",
        stream,
        model="moonshot-v1-8k-vision-preview" if vision else "moonshot-v1-8k",
        system_message="Duplicate instructions",
        messages=[system, {"role": "user", "content": [text, image]}, assistant, result],
    )
    payload = transport.return_value.post.call_args.kwargs["json"]
    user = {"role": "user", "content": [text, image] if vision else text["text"]}
    assert payload["stream"] is stream  # nosec B101
    assert payload["messages"] == [system, user, assistant, result]  # nosec B101


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"tool_choice": "auto"},
        {"tool_choice": " AUTO "},
        {"tool_choice": "auto", "extra_body": {"tool_choice": "none"}},
    ],
)
def test_zai_respects_automatic_or_missing_choice(transport: Mock, stream: bool, options: dict[str, Any]) -> None:
    _send("zai", stream, model="glm-4.5", messages=[{"role": "user", "content": "Search"}], **options)
    payload = transport.return_value.post.call_args.kwargs["json"]
    assert payload["stream"] is stream  # nosec B101
    assert payload["tools"][0]["function"]["name"] == "lookup"  # nosec B101
    if "tool_choice" in options:
        assert payload["tool_choice"] == "auto"  # nosec B101
    else:
        assert "tool_choice" not in payload  # nosec B101


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"tool_choice": "none"},
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "function": {"name": "lookup"}}},
        {"extra_body": {"tool_choice": "required"}},
    ],
)
def test_zai_rejects_incompatible_choice_before_dispatch(
    transport: Mock, stream: bool, options: dict[str, Any]
) -> None:
    with pytest.raises(ChatBadRequestError, match="tool_choice"):
        _send("zai", stream, model="glm-4.5", messages=[{"role": "user", "content": "Search"}], **options)
    transport.assert_not_called()


@pytest.mark.parametrize("choice", ["auto", "none", " AUTO ", " NONE "])
def test_zai_no_tools_still_accepts_default_and_disabled_choices(transport: Mock, choice: str) -> None:
    perform_chat_api_call(
        api_provider="zai",
        api_key="test-key",
        model="glm-4.5",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[],
        tool_choice=choice,
    )
    payload = transport.return_value.post.call_args.kwargs["json"]
    assert "tools" not in payload and "tool_choice" not in payload  # nosec B101
