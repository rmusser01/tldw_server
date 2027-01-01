"""Tests for streamed tool-call argument buffering (list buffer + running counter).

TASK-13514 Stage 7: argument deltas must accumulate via list appends with a
running length counter (no quadratic string concatenation), the external
accumulator dict shape must stay identical, the length cap must be enforced
against the counter, and the SSE wire output must stay byte-identical.
"""

import json
import re

import pytest

from tldw_Server_API.app.core.Chat import streaming_utils as su

pytestmark = [pytest.mark.unit, pytest.mark.streaming]

_TS_PATTERNS = [
    (re.compile(r'"timestamp": "[^"]+"'), '"timestamp": "<TS>"'),
    (re.compile(r'"created": \d+'), '"created": <TS>'),
    (re.compile(r"chatcmpl-[\d.]+"), "chatcmpl-<TS>"),
]


def _normalize(frame: str) -> str:
    for pattern, repl in _TS_PATTERNS:
        frame = pattern.sub(repl, frame)
    return frame


def _frame(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# Synthetic delta sequence: two tool calls split across deltas plus a legacy
# function_call stream.
_ARG_PARTS = ['{"city"', ': "Par', "is", '"}']
_FN_PARTS = ['{"k":', "1}"]
_LEGACY_PARTS = ['{"a"', ": 1}"]

_DELTA_SEQUENCE = [
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": ""},
                        }
                    ]
                },
            }
        ]
    },
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": _ARG_PARTS[0]}}]}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": _ARG_PARTS[1]}}]}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": _ARG_PARTS[2]}}]}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": _ARG_PARTS[3]}}]}}]},
    {
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "noop", "arguments": _FN_PARTS[0]},
                        }
                    ]
                },
            }
        ]
    },
    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "function": {"arguments": _FN_PARTS[1]}}]}}]},
    {"choices": [{"index": 0, "delta": {"function_call": {"name": "legacy_fn", "arguments": _LEGACY_PARTS[0]}}}]},
    {"choices": [{"index": 0, "delta": {"function_call": {"arguments": _LEGACY_PARTS[1]}}}]},
]

# Golden SSE capture recorded against the pre-change implementation
# (timestamps normalized to <TS>).
_GOLDEN_FRAMES = [
    'event: stream_start\ndata: {"conversation_id": "golden-conv", "model": "golden-model", "timestamp": "<TS>", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\\"city\\""}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": \\"Par"}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "is"}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\\"}"}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "id": "call_1", "type": "function", "function": {"name": "noop", "arguments": "{\\"k\\":"}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "function": {"arguments": "1}"}}]}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"function_call": {"name": "legacy_fn", "arguments": "{\\"a\\""}}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"choices": [{"index": 0, "delta": {"function_call": {"arguments": ": 1}"}}}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'data: {"id": "chatcmpl-<TS>", "object": "chat.completion.chunk", "created": <TS>, "model": "golden-model", "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}], "conversation_id": "golden-conv", "tldw_conversation_id": "golden-conv"}\n\n',
    'event: stream_end\ndata: {"conversation_id": "golden-conv", "success": true, "timestamp": "<TS>", "tldw_conversation_id": "golden-conv"}\n\n',
    "data: [DONE]\n\n",
]

_GOLDEN_TOOL_CALLS = [
    {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
    {"id": "call_1", "type": "function", "function": {"name": "noop", "arguments": '{"k":1}'}},
]
_GOLDEN_FUNCTION_CALL = {"name": "legacy_fn", "arguments": '{"a": 1}'}


async def _run_stream(handler: su.StreamingResponseHandler, payloads: list[dict]) -> list[str]:
    async def agen():
        for payload in payloads:
            yield _frame(payload)
        yield "data: [DONE]\n\n"

    frames: list[str] = []
    async for emitted in handler.safe_stream_generator(agen()):
        frames.append(emitted)
    return frames


def _make_handler() -> su.StreamingResponseHandler:
    return su.StreamingResponseHandler(conversation_id="golden-conv", model_name="golden-model")


async def test_tool_args_accumulate_identically() -> None:
    """Joined arguments and full SSE wire output match the pre-change golden."""
    handler = _make_handler()
    frames = await _run_stream(handler, _DELTA_SEQUENCE)

    normalized = [_normalize(f) for f in frames]
    assert normalized == _GOLDEN_FRAMES
    assert handler.get_accumulated_tool_calls() == _GOLDEN_TOOL_CALLS
    assert handler.get_accumulated_function_call() == _GOLDEN_FUNCTION_CALL


async def test_large_stream_uses_list_buffer() -> None:
    """A 5,000-delta stream echoes wire frames verbatim and buffers via list append."""
    chunks = [f"{i:05d}," for i in range(5000)]
    payloads = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": chunk}}]},
                }
            ]
        }
        for chunk in chunks
    ]
    handler = _make_handler()
    frames = await _run_stream(handler, payloads)

    # 5000 echoed delta frames + stream_start + done chunk + stream_end + [DONE]
    assert len(frames) == 5004
    for payload, emitted in zip(payloads, frames[1:5001]):
        expected_payload = dict(payload)
        expected_payload.setdefault("conversation_id", "golden-conv")
        expected_payload.setdefault("tldw_conversation_id", "golden-conv")
        assert emitted == _frame(expected_payload)

    tool_calls = handler.get_accumulated_tool_calls()
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["arguments"] == "".join(chunks)

    # Buffering: parts stored as a list with a running counter (no quadratic copies).
    fn_block = handler.tool_call_accumulator[0]["function"]
    assert isinstance(fn_block["arguments_parts"], list)
    assert len(fn_block["arguments_parts"]) == 5000
    assert fn_block["arguments_len"] == len("".join(chunks))


def test_length_cap_enforced_on_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 50k cap is enforced against the running counter, preserving truncation semantics."""
    monkeypatch.setattr(su, "MAX_TOOL_ARGUMENT_LENGTH", 50000)
    handler = _make_handler()

    # 60 x 1000-char deltas: the 50th delta straddles the cap boundary (49900 -> 50900).
    deltas = [("x" * 1000) for _ in range(60)]
    handler._accumulate_tool_calls(
        [{"index": 0, "id": "c", "type": "function", "function": {"name": "f", "arguments": deltas[0]}}]
    )
    for delta in deltas[1:]:
        handler._accumulate_tool_calls([{"index": 0, "function": {"arguments": delta}}])

    expected_prefix = "".join(deltas)[:50000]
    tool_calls = handler.get_accumulated_tool_calls()
    assert tool_calls == [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": expected_prefix}}
    ]
    fn_block = handler.tool_call_accumulator[0]["function"]
    assert fn_block["arguments_len"] == 50000
    assert "".join(fn_block["arguments_parts"]) == expected_prefix


def test_length_cap_truncation_semantics_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """Golden small-cap behavior (cap=10) recorded pre-change: partial tail kept, later drops ignored."""
    monkeypatch.setattr(su, "MAX_TOOL_ARGUMENT_LENGTH", 10)
    handler = _make_handler()
    handler._accumulate_tool_calls(
        [{"index": 0, "id": "c", "type": "function", "function": {"name": "f", "arguments": "01234567"}}]
    )
    handler._accumulate_tool_calls([{"index": 0, "function": {"arguments": "89"}}])  # exactly reaches cap
    handler._accumulate_tool_calls([{"index": 0, "function": {"arguments": "ABC"}}])  # straddles -> keep "AB"? no, remaining=0
    handler._accumulate_tool_calls([{"index": 0, "function": {"arguments": "DEF"}}])  # post-cap drop
    assert handler.get_accumulated_tool_calls() == [
        {"id": "c", "type": "function", "function": {"name": "f", "arguments": "0123456789"}}
    ]

    fn_handler = _make_handler()
    fn_handler._accumulate_function_call({"name": "fn", "arguments": "0123456789"})
    fn_handler._accumulate_function_call({"arguments": "XYZ"})
    fn_handler._accumulate_function_call({"arguments": "Q"})
    assert fn_handler.get_accumulated_function_call() == {"name": "fn", "arguments": "0123456789"}


def test_function_call_variant_buffers_and_joins() -> None:
    """Legacy function_call deltas join identically; external dict shape unchanged."""
    handler = _make_handler()
    handler._accumulate_function_call({"name": "legacy_fn", "arguments": _LEGACY_PARTS[0]})
    handler._accumulate_function_call({"arguments": _LEGACY_PARTS[1]})

    result = handler.get_accumulated_function_call()
    assert result == {"name": "legacy_fn", "arguments": '{"a": 1}'}
    assert isinstance(result["arguments"], str)

    buffered = handler.function_call_accumulator
    assert isinstance(buffered["arguments_parts"], list)
    assert buffered["arguments_parts"] == _LEGACY_PARTS
    assert buffered["arguments_len"] == 8

    empty = _make_handler()
    assert empty.get_accumulated_function_call() is None
