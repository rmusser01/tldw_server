"""Converted Messages streams must collect usage without reopening completed choices."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import messages
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.anthropic_messages import openai_stream_to_anthropic
from tldw_Server_API.tests.Chat.unit.test_messages_endpoint_usage import (
    _consume_converted_sse_boundary,
    _converted_open_text_frame,
    _ConvertedSSEBoundaryRuntime,
    _install_resolutions,
    _message_request,
    _openai_sse_frame,
    _resolved_credentials,
)
from tldw_Server_API.tests.Chat.unit.test_messages_endpoint_usage import (
    current_inventory_for_usage_fixtures as current_inventory_for_usage_fixtures,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
_DONE = "data: [DONE]\n\n"
_FINISH = _openai_sse_frame({"choices": [{"delta": {}, "finish_reason": "length"}]})
_USAGE = _openai_sse_frame({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}})


def _events(chunks: list[str]) -> list[dict[str, Any]]:
    """Decode each converted SSE event without relying on JSON key ordering."""
    return [json.loads(chunk.split("data: ", 1)[1]) for chunk in chunks]


async def test_messages_reports_trailing_usage_on_one_terminal_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    touched = []
    _install_resolutions(monkeypatch, {1: _resolved_credentials("openai", "fixture", touched)})
    closed = []

    async def stream():
        try:
            yield _converted_open_text_frame("hello")
            yield _FINISH
            yield _USAGE
            yield _DONE
            pytest.fail("read past DONE")
        finally:
            closed.append(True)

    async def adapter(**kwargs: Any):
        return stream()

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", adapter)
    response = await messages._handle_messages(
        _message_request("openai/gpt-4o-mini", stream=True),
        current_user=SimpleNamespace(id_int=1),
        request=SimpleNamespace(),
        anthropic_version=None,
        anthropic_beta=None,
    )
    events = _events([item async for item in response.body_iterator])
    assert [event["type"] for event in events] == [  # nosec B101
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[-2]["delta"]["stop_reason"] == "max_tokens"  # nosec B101
    assert events[-2]["usage"] == {"input_tokens": 11, "output_tokens": 7}  # nosec B101
    assert closed == [True] and touched == ["fixture"]  # nosec B101


@pytest.mark.parametrize(
    ("inline", "trailers", "expected"),
    [
        (None, [], (0, 0)),
        ({"prompt_tokens": 1, "completion_tokens": 2}, [], (1, 2)),
        ({"prompt_tokens": 1}, [_USAGE], (11, 7)),
        ({"completion_tokens": 2}, [_USAGE], (11, 7)),
        ({"prompt_tokens": 1}, [_openai_sse_frame({"choices": [], "usage": {"completion_tokens": 7}})], (1, 7)),
        (None, [_USAGE, _openai_sse_frame({"choices": [], "usage": {"completion_tokens": 0}})], (11, 0)),
    ],
)
async def test_eof_preserves_inline_and_latest_valid_counts(
    inline: dict[str, int] | None,
    trailers: list[str],
    expected: tuple[int, int],
) -> None:
    frames = [
        _converted_open_text_frame(),
        _openai_sse_frame({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": inline}),
        *trailers,
    ]
    events = _events([chunk async for chunk in openai_stream_to_anthropic(frames, model="m")])
    assert events[-2]["usage"] == {"input_tokens": expected[0], "output_tokens": expected[1]}  # nosec B101
    assert events[-2]["delta"]["stop_reason"] == "end_turn"  # nosec B101
    assert events[-1]["type"] == "message_stop"  # nosec B101


async def test_late_content_cannot_change_the_finished_choice() -> None:
    frames = [
        _converted_open_text_frame("hello"),
        _FINISH,
        _USAGE,
        _openai_sse_frame(
            {"choices": [{"delta": {"content": "ignored"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 99}}
        ),
        _DONE,
    ]
    events = _events([chunk async for chunk in openai_stream_to_anthropic(frames, model="m")])
    assert [e["delta"]["text"] for e in events if e["type"] == "content_block_delta"] == ["hello"]  # nosec B101
    assert events[-2]["delta"]["stop_reason"] == "max_tokens"  # nosec B101
    assert events[-2]["usage"] == {"input_tokens": 11, "output_tokens": 7}  # nosec B101


@pytest.mark.parametrize(
    "frame",
    [
        {"choices": [], "usage": {"completion_tokens": False}},
        {"choices": [], "usage": {"prompt_tokens": -1}},
        {"choices": [], "usage": {"completion_tokens": "7"}},
        {"choices": [], "usage": ["private"]},
        {"choices": []},
        {"usage": {"prompt_tokens": 1}},
        {"error": {"message": "private"}},
        {"choices": [{"delta": {"error": {"message": "private"}}}]},
    ],
)
async def test_invalid_trailer_or_provider_error_disallows_success(frame: dict[str, Any]) -> None:
    marks = []
    body = await _consume_converted_sse_boundary(
        key="fixture",
        frames=[_converted_open_text_frame(), _FINISH, _USAGE, _openai_sse_frame(frame), _DONE],
        marks=marks,
        lifecycle=[],
    )
    assert body.count("event: error") == 1  # nosec B101
    assert "event: message_delta" not in body and "event: message_stop" not in body  # nosec B101
    assert not marks and "private" not in body  # nosec B101


@pytest.mark.parametrize("cancel", [True, False])
async def test_cancel_or_failure_while_reading_trailer_closes_before_runtime(cancel: bool) -> None:
    marks, lifecycle, events = [], [], []
    runtime = _ConvertedSSEBoundaryRuntime("fixture", marks, lifecycle)
    waiting = asyncio.Event()

    async def source():
        try:
            yield _converted_open_text_frame()
            yield _FINISH
            if cancel:
                waiting.set()
                await asyncio.Event().wait()
            raise RuntimeError("private failure")
        finally:
            lifecycle.append("source-close")

    async def drain() -> None:
        converted = openai_stream_to_anthropic(source(), model="m")
        async for item in messages._touch_on_first_stream_output(
            messages._sanitize_converted_messages_stream(converted), runtime, SimpleNamespace(provider="openai")
        ):
            events.append(item)

    if cancel:
        task = asyncio.create_task(drain())
        try:
            await asyncio.wait_for(waiting.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    else:
        await drain()
        assert "".join(events).count("event: error") == 1  # nosec B101
    assert "private failure" not in "".join(events)  # nosec B101
    assert "event: message_stop" not in "".join(events)  # nosec B101
    assert not marks  # nosec B101
    assert lifecycle == ["source-close", "runtime-close:fixture"]  # nosec B101


async def test_complete_finish_usage_requires_no_further_provider_read() -> None:
    """Keep the provider open until the caller has consumed the successful terminal."""
    closed = []

    async def source():
        try:
            yield _converted_open_text_frame()
            yield _openai_sse_frame(
                {
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                }
            )
            pytest.fail("read past a complete inline terminal")
        finally:
            closed.append(True)

    chunks = []
    async for chunk in openai_stream_to_anthropic(source(), model="m"):
        chunks.append(chunk)
        assert not closed  # nosec B101
    assert _events(chunks)[-1]["type"] == "message_stop"  # nosec B101
    assert closed == [True]  # nosec B101


async def test_trailer_requires_prior_finish_even_after_text() -> None:
    marks = []
    body = await _consume_converted_sse_boundary(
        key="early",
        frames=[_converted_open_text_frame(), _USAGE, _FINISH, _DONE],
        marks=marks,
        lifecycle=[],
    )
    assert body.count("event: error") == 1  # nosec B101
    assert not marks and "event: message_stop" not in body  # nosec B101


async def test_usage_after_tool_finish_does_not_duplicate_or_reopen_tool_blocks() -> None:
    tool = {"index": 0, "id": "call-1", "function": {"name": "lookup", "arguments": "{}"}}
    frames = [
        _openai_sse_frame({"choices": [{"delta": {"tool_calls": [tool]}, "finish_reason": "tool_calls"}]}),
        _USAGE,
        _DONE,
    ]
    events = _events([chunk async for chunk in openai_stream_to_anthropic(frames, model="m")])
    assert [event["type"] for event in events] == [  # nosec B101
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[-2]["usage"] == {"input_tokens": 11, "output_tokens": 7}  # nosec B101
    assert events[-2]["delta"]["stop_reason"] == "tool_use"  # nosec B101
