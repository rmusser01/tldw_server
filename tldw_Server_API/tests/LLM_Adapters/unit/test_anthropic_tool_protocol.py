"""Exercise Anthropic's wire format through the public adapter with a fake HTTP peer."""

import json
from collections.abc import Callable

import httpx
import pytest

from tldw_Server_API.app.core.exceptions import ChatProviderError
from tldw_Server_API.app.core.LLM_Calls.providers import anthropic_adapter
from tldw_Server_API.app.core.LLM_Calls.sse import sse_data, sse_done

REQUEST = {
    "model": "claude-sonnet",
    "messages": [{"role": "user", "content": "hello"}],
    "api_key": "fixture",
}
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


@pytest.fixture
def fake_provider(monkeypatch: pytest.MonkeyPatch) -> Callable:
    """Capture actual outbound POST bodies and return a controlled Messages response."""

    def install(response: httpx.Response) -> list[dict]:
        requests = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert request.method == "POST"
            assert request.url.path == "/v1/messages"
            requests.append(json.loads(request.content))
            return response

        monkeypatch.setattr(
            anthropic_adapter,
            "http_client_factory",
            lambda **kwargs: httpx.Client(transport=httpx.MockTransport(handle), **kwargs),
        )
        return requests

    return install


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("choice", "native_choice"),
    [
        ("required", {"type": "any"}),
        ("auto", None),
        ("none", None),
        ({"type": "function", "function": {"name": "lookup"}}, {"type": "tool", "name": "lookup"}),
    ],
)
def test_tool_choice_on_provider_post(fake_provider, stream, choice, native_choice):
    response = httpx.Response(200, text="data: [DONE]\n\n") if stream else httpx.Response(200, json={})
    requests = fake_provider(response)
    request = {**REQUEST, "tools": [TOOL], "tool_choice": choice}
    adapter = anthropic_adapter.AnthropicAdapter()
    if stream:
        list(adapter.stream(request))
    else:
        adapter.chat(request)
    [payload] = requests
    assert payload["stream"] is stream
    assert payload.get("tool_choice") == native_choice
    if choice == "none":
        assert "tools" not in payload
    else:
        assert [tool["name"] for tool in payload["tools"]] == ["lookup"]


def _start(index, name, arguments):
    return {
        "type": "content_block_start",
        "index": index,
        "content_block": {"type": "tool_use", "id": f"tool_{index}", "name": name, "input": arguments},
    }


def _partial(index, text):
    return {"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": text}}


def _stop(index):
    return {"type": "content_block_stop", "index": index}


def test_streamed_arguments_concatenate_once_per_tool(fake_provider):
    events = [
        _start(2, "city", {}),
        _start(5, "time", {}),
        _partial(2, '{"city":'),
        _partial(5, '{"hour":'),
        _partial(2, '"Paris"}'),
        _partial(5, "12}"),
        _stop(2),
        _stop(5),
        _start(6, "whole", {"ready": True}),
        _stop(6),
        _start(7, "empty", {}),
        _stop(7),
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
        {"type": "message_stop"},
    ]
    fake_provider(httpx.Response(200, text="".join(sse_data(ev) for ev in events)))
    chunks = list(anthropic_adapter.AnthropicAdapter().stream(REQUEST))
    assert chunks.count(sse_done()) == 1
    assert chunks[-1] == sse_done()
    choices = [json.loads(chunk.removeprefix("data: "))["choices"][0] for chunk in chunks[:-1]]
    assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["tool_calls"]
    calls = [call for choice in choices for call in choice["delta"].get("tool_calls", [])]
    for index, (tool_id, name, arguments) in enumerate(
        [
            ("tool_2", "city", {"city": "Paris"}),
            ("tool_5", "time", {"hour": 12}),
            ("tool_6", "whole", {"ready": True}),
            ("tool_7", "empty", {}),
        ]
    ):
        pieces = [call for call in calls if call["index"] == index]
        assert [p["id"] for p in pieces if "id" in p] == [tool_id]
        assert [p["function"]["name"] for p in pieces if "name" in p["function"]] == [name]
        assert json.loads("".join(p["function"].get("arguments", "") for p in pieces)) == arguments


def test_non_streamed_tool_keeps_id_and_arguments(fake_provider):
    fake_provider(
        httpx.Response(
            200,
            json={
                "type": "message",
                "content": [_start(2, "city", {"city": "Paris"})["content_block"]],
                "stop_reason": "tool_use",
            },
        )
    )
    choice = anthropic_adapter.AnthropicAdapter().chat(REQUEST)["choices"][0]
    [call] = choice["message"]["tool_calls"]
    assert call["id"] == "tool_2"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert choice["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("after_text", [False, True])
def test_native_error_ends_openai_stream_and_closes_response(fake_provider, after_text):
    events = [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hello"}}] if after_text else []
    events.append({"type": "error", "error": {"type": "overloaded_error", "message": "private upstream detail"}})
    data = "".join(sse_data(event) for event in events).encode()
    response = httpx.Response(200, stream=httpx.ByteStream(data))
    fake_provider(response)
    stream = iter(anthropic_adapter.AnthropicAdapter().stream(REQUEST))
    if after_text:
        assert json.loads(next(stream).removeprefix("data: "))["choices"][0]["delta"]["content"] == "hello"
    with pytest.raises(ChatProviderError) as exc:
        next(stream)
    assert "private upstream detail" not in str(exc.value)
    assert list(stream) == []
    assert response.is_closed


@pytest.mark.parametrize("upstream_done", [True, False])
def test_legacy_complete_input_survives_stream_end_without_block_stop(fake_provider, upstream_done):
    events = [
        _start(0, None, {}),
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "tool_use_delta", "name": "lookup", "input": {"q": "a"}},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "tool_use_delta", "name": "lookup", "input": {"q": "abc"}},
        },
    ]
    body = "".join(sse_data(ev) for ev in events) + (sse_done() if upstream_done else "")
    fake_provider(httpx.Response(200, text=body))
    chunks = list(anthropic_adapter.AnthropicAdapter().stream(REQUEST))
    assert chunks[-1] == sse_done()
    functions = [json.loads(chunk[6:])["choices"][0]["delta"]["tool_calls"][0]["function"] for chunk in chunks[:-1]]
    assert [fn["name"] for fn in functions if fn.get("name")] == ["lookup"]
    assert json.loads("".join(fn.get("arguments", "") for fn in functions)) == {"q": "abc"}


def test_non_string_argument_fragment_fails_the_stream(fake_provider):
    events = [_start(0, "lookup", {}), _partial(0, {"q": "bad fragment"})]
    fake_provider(httpx.Response(200, text="".join(sse_data(event) for event in events)))
    chunks = iter(anthropic_adapter.AnthropicAdapter().stream(REQUEST))
    assert "lookup" in next(chunks)
    with pytest.raises(ChatProviderError):
        next(chunks)
