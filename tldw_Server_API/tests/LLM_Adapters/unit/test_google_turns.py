"""HTTP contract for multi-turn Gemini tool calls and interleaved candidates."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core.LLM_Calls.providers import google_adapter as google

pytestmark = pytest.mark.unit

_REQUEST = {"model": "gemini-2.5-flash", "api_key": "test", "messages": [{"role": "user", "content": "Check both"}]}
_FIRST = {"functionCall": {"name": "forecast", "args": {"cities": ["Paris", "Rome"]}}, "thoughtSignature": "opaque"}
_SECOND = {"functionCall": {"name": "clock", "args": {"zone": "UTC"}}}


def _client_factory(handler: Callable[[httpx.Request], httpx.Response]) -> Callable[..., httpx.Client]:
    """Provide a fresh client per Google request with a local transport."""

    def client(**kwargs: Any) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(handler))

    return client


def _stream_choices(lines: list[str]) -> list[dict[str, Any]]:
    """Decode just the choices and enforce the transport terminator contract."""
    frames = [line.removeprefix("data:").strip() for line in lines]
    assert frames[-1] == "[DONE]"
    return [choice for body in frames[:-1] for choice in json.loads(body)["choices"]]


@pytest.mark.parametrize("stream", [False, True])
def test_two_calls_round_trip_through_the_next_post(monkeypatch: pytest.MonkeyPatch, stream: bool) -> None:
    """A mixed reply can continue with both results and the original signature."""
    posts = []
    parts = [{"text": "Checking"}, _FIRST, _SECOND]

    def handle(request: httpx.Request) -> httpx.Response:
        posts.append(json.loads(request.content))
        reply = {"candidates": [{"content": {"parts": parts if len(posts) == 1 else [{"text": "ok"}]}}]}
        if stream:
            return httpx.Response(200, text=f"data: {json.dumps(reply)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(google, "http_client_factory", _client_factory(handle))
    adapter = google.GoogleAdapter()
    if stream:
        deltas = [choice["delta"] for choice in _stream_choices(list(adapter.stream(dict(_REQUEST))))]
        message = {
            "role": "assistant",
            "content": "".join(d.get("content", "") for d in deltas),
            "tool_calls": [tool for d in deltas for tool in d.get("tool_calls", [])],
        }
    else:
        message = adapter.chat(dict(_REQUEST))["choices"][0]["message"]
    first, second = message["tool_calls"]
    assert first["id"] != second["id"]
    followup = {
        **_REQUEST,
        "messages": [
            *_REQUEST["messages"],
            message,
            {"role": "tool", "tool_call_id": first["id"], "content": '{"rain":false}'},
            {"role": "tool", "tool_call_id": second["id"], "content": "noon"},
        ],
    }
    if stream:
        _stream_choices(list(adapter.stream(followup)))
    else:
        adapter.chat(followup)
    assert posts[1]["contents"] == [
        {"role": "user", "parts": [{"text": "Check both"}]},
        {"role": "model", "parts": parts},
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "forecast", "response": {"rain": False}}},
                {"functionResponse": {"name": "clock", "response": {"output": "noon"}}},
            ],
        },
    ]


def test_preparsed_arguments_survive_replay() -> None:
    """Internal chat callers can supply an argument object instead of serialized JSON."""
    call = {"id": "custom-id", "function": {"name": "clock", "arguments": {"zone": "UTC"}}}
    history = [{"role": "assistant", "content": None, "tool_calls": [call]}]
    assert google.GoogleAdapter._to_gemini_contents(history) == [{"role": "model", "parts": [_SECOND]}]


def test_call_only_assistant_turn_with_empty_string_content_omits_blank_text_part() -> None:
    """Streamed call-only assistant turns with content='' must not prepend an empty text part before functionCall."""
    call = {
        "id": "call_0",
        "type": "function",
        "function": {"name": "forecast", "arguments": '{"cities":["Paris","Rome"]}'},
        "extra_content": {"google": {"thought_signature": "opaque"}},
    }
    history = [{"role": "assistant", "content": "", "tool_calls": [call]}]
    assert google.GoogleAdapter._to_gemini_contents(history) == [{"role": "model", "parts": [_FIRST]}]


@pytest.mark.parametrize(
    ("raw_reason", "expected"),
    [
        (None, None),
        ("FINISH_REASON_UNSPECIFIED", None),
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("RECITATION", "content_filter"),
        ("LANGUAGE", "content_filter"),
        ("BLOCKLIST", "content_filter"),
        ("PROHIBITED_CONTENT", "content_filter"),
        ("SPII", "content_filter"),
        ("IMAGE_SAFETY", "content_filter"),
        ("OTHER", "OTHER"),
    ],
)
def test_finish_reason_normalization(raw_reason: str | None, expected: str | None) -> None:
    assert google.GoogleAdapter._finish_reason(raw_reason) == expected


@pytest.mark.parametrize("use_array", [False, True])
def test_interleaved_candidates_keep_text_calls_and_termination(
    monkeypatch: pytest.MonkeyPatch, use_array: bool
) -> None:
    """Candidate identity survives single-candidate events, arrays and proxy completion."""
    events = [
        {"candidates": [{"index": 1, "content": {"parts": [{"text": "one"}]}}]},
        {"candidates": [{"index": 0, "content": {"parts": [_SECOND]}}]},
        {"candidates": [{"index": 1, "content": {"parts": [_FIRST]}, "finishReason": "MAX_TOKENS"}]},
        {"candidates": [{"index": 0, "content": {"parts": [_FIRST, {"text": "zero"}]}, "finishReason": "MAX_TOKENS"}]},
    ]
    body = (
        json.dumps(events)
        if use_array
        else "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    )
    factory = _client_factory(lambda request: httpx.Response(200, text=body))
    monkeypatch.setattr(google, "http_client_factory", factory)
    choices = _stream_choices(list(google.GoogleAdapter().stream({**_REQUEST, "n": 2})))
    assert [(c["index"], c["delta"]["content"]) for c in choices if "content" in c["delta"]] == [
        (1, "one"),
        (0, "zero"),
    ]
    assert [
        (c["index"], tool["index"], tool["function"]["name"])
        for c in choices
        for tool in c["delta"].get("tool_calls", [])
    ] == [(0, 0, "clock"), (1, 0, "forecast"), (0, 1, "forecast")]
    assert [(c["index"], c["finish_reason"]) for c in choices if c.get("finish_reason")] == [
        (1, "length"),
        (0, "length"),
    ]


@pytest.mark.parametrize("bad_index", [None, -1, False, "bad", 1.5])
def test_missing_or_invalid_indices_use_the_position(bad_index: Any) -> None:
    event = {"candidates": [{"content": {"parts": [{"text": "first"}]}}, {"index": bad_index, "finishReason": "STOP"}]}
    chunks = list(google.GoogleAdapter._stream_event_deltas(event))
    choices = [json.loads(line.removeprefix("data:"))["choices"][0] for line in chunks]
    assert choices == [{"index": 0, "delta": {"content": "first"}}, {"index": 1, "delta": {}, "finish_reason": "stop"}]


def test_trailing_non_content_part_keeps_the_reason_and_original_event() -> None:
    """A thought signature after the last text cannot swallow the stop signal."""
    event = {
        "candidates": [
            {"index": 3, "content": {"parts": [{"text": "ok"}, {"thoughtSignature": "opaque"}]}, "finishReason": "STOP"}
        ]
    }
    frames = [json.loads(line.removeprefix("data:")) for line in google.GoogleAdapter._stream_event_deltas(event)]
    assert all(frame["provider_response"] == event for frame in frames)
    assert [frame["choices"][0] for frame in frames] == [
        {"index": 3, "delta": {"content": "ok"}},
        {"index": 3, "delta": {}, "finish_reason": "stop"},
    ]
