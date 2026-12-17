"""Native Kobold generation through the registered chat and simulated-stream adapters."""

import json

import httpx
import pytest

from tldw_Server_API.app.core.exceptions import ChatProviderError
from tldw_Server_API.app.core.LLM_Calls import provider_config_resolution
from tldw_Server_API.app.core.LLM_Calls.adapter_registry import ChatProviderRegistry
from tldw_Server_API.app.core.LLM_Calls.providers import local_adapters

pytestmark = pytest.mark.unit


@pytest.fixture
def kobold(monkeypatch):
    endpoint = "http://127.0.0.1:5001/api/v1/generate"
    config = {"kobold_api": {"api_ip": endpoint}}
    monkeypatch.setattr(provider_config_resolution, "load_settings", lambda: config)
    monkeypatch.setattr(local_adapters, "load_settings", lambda: config)

    def configure(payload):
        calls = []

        def fetch(*, method, url, json, **_kwargs):
            calls.append(json)
            return httpx.Response(200, json=payload, request=httpx.Request(method, url))

        adapter = ChatProviderRegistry().get_adapter("kobold")
        adapter.http_fetcher = fetch
        return adapter, {"messages": [{"role": "user", "content": "Hello"}]}, calls

    return configure


@pytest.mark.parametrize("count_field", ["n", "num_responses"])
def test_each_native_result_becomes_an_indexed_choice(kobold, count_field):
    adapter, request, calls = kobold({"results": [{"text": " first "}, {"text": "second"}]})
    result = adapter.chat({**request, count_field: 2})
    assert [call.get("n") for call in calls] == [2]
    assert result["choices"] == [
        {"index": i, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        for i, text in enumerate(["first", "second"])
    ]


@pytest.mark.parametrize("params", [{}, {"n": 1}])
@pytest.mark.parametrize("text", [" a single answer ", ""])
def test_one_choice_retains_original_response(kobold, text, params):
    adapter, request, calls = kobold({"results": [{"text": text}]})
    result = adapter.chat({**request, **params})
    assert [call.get("n", 1) for call in calls] == [1]
    assert result == {"choices": [{"message": {"role": "assistant", "content": text.strip()}, "finish_reason": "stop"}]}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": []},
        {"results": "wrong"},
        {"results": [{"text": "first"}, {}]},
        {"results": [None]},
        {"results": [{"text": "first"}, {"text": 5}]},
    ],
)
def test_malformed_provider_results_fail_before_partial_output(kobold, payload, stream):
    adapter, request, calls = kobold(payload)
    with pytest.raises(ChatProviderError):
        if stream:
            list(adapter.stream({**request, "n": 2}))
        else:
            adapter.chat({**request, "n": 2})
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("async_stream", [False, True])
async def test_simulated_stream_keeps_each_choice_and_one_done(kobold, async_stream):
    texts = ["first", "", "third"]
    adapter, request, calls = kobold({"results": [{"text": text} for text in texts]})
    request["n"] = len(texts)
    if async_stream:
        frames = [frame async for frame in adapter.astream(request)]
    else:
        frames = list(adapter.stream(request))
    assert [call.get("n") for call in calls] == [len(texts)]
    assert frames[-1] == "data: [DONE]\n\n"
    choices = [choice for frame in frames[:-1] for choice in json.loads(frame.removeprefix("data: "))["choices"]]
    assert [(choice["index"], choice["delta"]["content"]) for choice in choices] == list(enumerate(texts))


def test_single_choice_simulated_stream_retains_existing_frames(kobold):
    adapter, request, _ = kobold({"results": [{"text": " answer "}]})
    frame, done = adapter.stream(request)
    assert json.loads(frame.removeprefix("data: ")) == {"choices": [{"delta": {"content": "answer"}}]}
    assert done == "data: [DONE]\n\n"


def test_multi_choice_request_keeps_only_the_indices_actually_returned(kobold):
    adapter, request, calls = kobold({"results": [{"text": "only result"}]})
    result = adapter.chat({**request, "n": 2})
    assert [call["n"] for call in calls] == [2]
    assert result["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "only result"}, "finish_reason": "stop"}
    ]


@pytest.mark.asyncio
async def test_complete_alternatives_share_the_stream_size_limit(kobold):
    from tldw_Server_API.app.core.Chat.streaming_utils import StreamingResponseHandler

    adapter, request, _ = kobold({"results": [{"text": "1234"}, {"text": "5678"}]})
    handler = StreamingResponseHandler("conversation", "kobold", max_response_size=7)
    frames = [frame async for frame in handler.safe_stream_generator(adapter.stream({**request, "n": 2}))]
    assert any("Response size limit exceeded" in frame for frame in frames)
    assert not any("5678" in frame for frame in frames)
