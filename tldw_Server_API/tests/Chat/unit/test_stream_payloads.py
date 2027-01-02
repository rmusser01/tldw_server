"""End-to-end provider chunks, client-visible events and assistant settlement."""

import json
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Chat import streaming_utils as su
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summary

pytestmark = pytest.mark.unit
DONE = "data: [DONE]\n\n"


def event(*choices: dict) -> str:
    return "data: " + json.dumps({"choices": choices}, ensure_ascii=False) + "\n\n"


def choice(content: str, index: int = 0, **fields) -> dict:
    return {"index": index, "delta": {"content": content, **fields}}


async def collect(chunks: list, **kwargs):
    handler = su.StreamingResponseHandler("conv", "model", **kwargs)
    saved = []

    async def stream():
        for chunk in chunks:
            yield chunk

    def save(text, tools, legacy):
        saved.append((text, tools, legacy))
        return "message-1"

    frames = [f async for f in handler.safe_stream_generator(stream(), save_callback=save)]
    choices = [
        item
        for frame in frames
        if frame.startswith("data:") and frame.strip() != DONE.strip()
        for item in json.loads(frame[5:]).get("choices", [])
        if item.get("delta") or item.get("delta") == ""
    ]
    return saved, choices, "".join(frames)


def summarize(monkeypatch, chunks):
    registry = Mock()
    registry.get_adapter.return_value.stream.return_value = iter(chunks)
    monkeypatch.setattr(summary, "get_registry", lambda: registry)
    return list(
        summary.analyze(
            api_name="openai",
            input_data="hello",
            custom_prompt_arg="summarize",
            api_key="x",
            system_message="system",
            streaming=True,
            model_override="gpt-4o-mini",
        )
    )


RAW = "  print('猫')\r\n\nline two\n"
WIRE = (": ping\r\nevent: chunk\r\n" + event(choice("猫")) + event(choice("B")) + DONE + event(choice("late"))).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks,expected",
    [
        ([RAW], RAW),
        ([": ping", "event: message", event(choice("B")), DONE], "B"),
        ([WIRE], "猫B"),
        ([WIRE[i : i + 1] for i in range(len(WIRE))], "猫B"),
        ([WIRE[:40], WIRE[40 : WIRE.index(b"\xe7") + 1], WIRE[WIRE.index(b"\xe7") + 1 :]], "猫B"),
        ([event(choice("ok")).strip(), DONE.strip()], "ok"),
        (["d", "og\n\n"], "dog\n\n"),
    ],
)
async def test_chunk_partitions(monkeypatch, chunks, expected):
    saved, choices, frames = await collect(chunks)
    assert saved == [(expected, None, None)]
    assert "".join(c["delta"]["content"] for c in choices) == expected
    assert frames.count("[DONE]") == 1
    assert "".join(summarize(monkeypatch, chunks)) == expected


def test_summary_named_events_and_terminal_error(monkeypatch):
    chunks = [
        "event: result\n" + event(choice("A")) + event(choice("B")) + 'data: {"error":{"message":"oops"}}\n\n' + DONE
    ]
    assert summarize(monkeypatch, chunks) == ["A", "B", "Error: Provider streaming failed."]


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", ["secret", {"content": "secret"}])
@pytest.mark.parametrize("replacement", ["changed", ""])
async def test_transformed_delta_keeps_its_shape(delta, replacement):
    saved, choices, frames = await collect([event({"delta": delta}), DONE], text_transform=lambda _: replacement)
    assert "secret" not in frames
    assert choices[0]["delta"] == (replacement if isinstance(delta, str) else {"content": replacement})
    assert (saved[0][0] if saved else "") == replacement


def calls(args, index=0):
    return [{"index": index, "function": {"name": "tool", "arguments": args}}]


@pytest.mark.asyncio
async def test_only_primary_choice_is_saved():
    def alternative(i, text):
        return choice(text, i, tool_calls=calls(text), function_call={"name": "legacy", "arguments": text})

    items = [alternative(1, "X"), alternative(0, "A"), alternative(1, "Y"), alternative(0, "B")]
    saved, choices, frames = await collect([event(*items[:2]), event(items[2]), event(items[3]), DONE])
    assert choices == items
    text, tools, legacy = saved[0]
    assert text == tools[0]["function"]["arguments"] == legacy["arguments"] == "AB"
    assert "message-1" in frames


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [True, False])
async def test_mixed_payloads_share_byte_budget(monkeypatch, legacy):
    observed = []
    original = su.StreamingResponseHandler._append_provider_frame

    def record(handler, data, outputs):
        observed.append(handler.response_size)
        return original(handler, data, outputs)

    monkeypatch.setattr(su.StreamingResponseHandler, "_append_provider_frame", record)
    last = {"function_call": {"arguments": "界"}} if legacy else {"tool_calls": calls("界", 2)}
    chunks = [
        event(choice("猫", tool_calls=calls("abc"))),
        event(choice("", tool_calls=calls("de", 1))),
        event(choice("", **last)),
        DONE,
    ]
    saved, _, frames = await collect(chunks, max_response_size=16)
    assert observed == [10, 16]
    assert not saved
    assert "Response size limit exceeded" in frames
    assert "界" not in frames and "\\u754c" not in frames


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [True, False])
async def test_per_call_overflow_never_settles_a_truncated_invocation(monkeypatch, legacy):
    monkeypatch.setattr(su, "MAX_TOOL_ARGUMENT_LENGTH", 4)
    chunks = [
        event(
            choice("", **({"function_call": {"name": "f", "arguments": arg}} if legacy else {"tool_calls": calls(arg)}))
        )
        for arg in ("abc", "de")
    ]
    saved, _, frames = await collect([*chunks, DONE])
    assert not saved
    assert "Response size limit exceeded" in frames


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", [True, False, "inline"])
async def test_moderation_tail_never_crosses_choice_boundaries(monkeypatch, finished):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Chat import streaming_pipeline as pipeline

    state = SimpleNamespace(stream_holdback="", stream_buffer_limit=1)

    async def holdback(cst, text):
        return pipeline._emit_with_holdback(cst, cst.stream_holdback + text)

    monkeypatch.setattr(pipeline._moderation_pipeline, "_out_transform", holdback)
    transform = pipeline._ChoiceTransform(state)
    chunks = [event(choice("A"), choice("X", 1)), event(choice("B"), choice("Y", 1))]
    if finished == "inline":
        chunks[-1] = event(choice("B"), {**choice("Y", 1), "finish_reason": "stop"})
    elif finished:
        chunks.append(event({"index": 1, "delta": {}, "finish_reason": "stop"}))
    saved, choices, _ = await collect([*chunks, DONE], text_transform=transform)
    assert saved == [("AB", None, None)]
    for index, expected in enumerate(("AB", "XY")):
        assert "".join(c["delta"]["content"] for c in choices if c.get("index", 0) == index) == expected


def test_all_byte_splits_preserve_sse_payloads():
    from tldw_Server_API.app.core.LLM_Calls.sse import ProviderStreamDecoder

    for split in range(len(WIRE) + 1):
        lines = ProviderStreamDecoder().decode([WIRE[:split], WIRE[split:]])
        assert [line for line, framed in lines if framed and line.startswith("data:")] == [
            event(choice("猫")).strip(),
            event(choice("B")).strip(),
            DONE.strip(),
            event(choice("late")).strip(),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("control", ["id: 42", "retry: 500"])
async def test_split_initial_control_stays_out_of_chat_and_summary(monkeypatch, control):
    chunks = [control, "\r\n", event(choice("ok")), DONE]
    saved, _, _ = await collect(chunks)
    assert saved == [("ok", None, None)]
    assert "".join(summarize(monkeypatch, chunks)) == "ok"
    assert "".join(summarize(monkeypatch, [control, DONE])) == control


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_bytes", [b"\xff", b"\xe7"])
async def test_selected_chat_rejects_invalid_utf8_inside_a_text_event(bad_bytes):
    handler = su.StreamingResponseHandler("conv", "model")
    handler.selected_text_event_is_supported = lambda data: True

    async def stream():
        yield event(choice("bad")).encode().replace(b"bad", bad_bytes)
        yield DONE

    frames = "".join([frame async for frame in handler.safe_stream_generator(stream())])
    assert handler.error_occurred
    assert '"error"' in frames
    assert "\\ufffd" not in frames.lower() and "\ufffd" not in frames


@pytest.mark.asyncio
async def test_selected_chat_reassembles_split_multibyte_text():
    handler = su.StreamingResponseHandler("conv", "model")
    handler.selected_text_event_is_supported = lambda data: True

    async def stream():
        for byte in event(choice("猫")).encode():
            yield bytes([byte])
        yield DONE

    frames = [frame async for frame in handler.safe_stream_generator(stream())]
    assert not handler.error_occurred
    assert any("猫" in frame or "\\u732b" in frame for frame in frames)


@pytest.mark.asyncio
async def test_moderation_block_clears_primary_and_alternative_holdbacks(monkeypatch):
    """A moderation block on any choice must never flush primary or alternative holdback text (#5233 C1)."""
    from types import SimpleNamespace
    import tldw_Server_API.app.core.Chat.streaming_pipeline as pipeline

    state = SimpleNamespace(
        stream_buffer_limit=10,
        stream_holdback="",
        stream_mod_state={},
    )

    async def blocking_transform(cst, text):
        if "BAD" in text:
            cst.stream_mod_state["pending_stop_error"] = "blocked"
            cst.stream_holdback = ""
            return ""
        return pipeline._emit_with_holdback(cst, cst.stream_holdback + text)

    monkeypatch.setattr(pipeline._moderation_pipeline, "_out_transform", blocking_transform)
    transform = pipeline._ChoiceTransform(state)
    chunks = [
        event(choice("SECRET0"), choice("SECRET1", 1)),
        event(choice("ok"), {**choice("BAD", 1), "finish_reason": "stop"}),
        event({"index": 0, "delta": {}, "finish_reason": "stop"}),
        DONE,
    ]
    _, choices, _ = await collect(chunks, text_transform=transform)
    emitted = "".join(str(c.get("delta", {}).get("content") or "") for c in choices)
    assert "SECRET0" not in emitted
    assert "SECRET1" not in emitted
    assert state.stream_holdback == ""
    assert transform.alternatives == {}

    # Also verify primary-choice block clears alternative holdback.
    state2 = SimpleNamespace(stream_buffer_limit=10, stream_holdback="", stream_mod_state={})
    transform2 = pipeline._ChoiceTransform(state2)
    chunks2 = [
        event(choice("KEEP0"), choice("SECRET_ALT", 1)),
        event({**choice("BAD", 0), "finish_reason": "stop"}, {**choice("ok", 1), "finish_reason": "stop"}),
        DONE,
    ]
    _, choices2, _ = await collect(chunks2, text_transform=transform2)
    emitted2 = "".join(str(c.get("delta", {}).get("content") or "") for c in choices2)
    assert "SECRET_ALT" not in emitted2
    assert state2.stream_holdback == ""
    assert transform2.alternatives == {}


@pytest.mark.asyncio
async def test_index_null_persists_primary_and_indexless_alt_tool_call_does_not_clobber_index():
    """Explicit index:null still saves primary reply, bool/unhashable indexes never collide or crash (#5233 C2)."""
    saved, _, _ = await collect([event({"index": None, "delta": {"content": "hello"}, "finish_reason": "stop"}), DONE])
    assert saved == [("hello", None, None)]

    # Choice 1 without explicit index carries both tool_calls and content; must not clobber index to 0.
    saved2, _, _ = await collect([
        event(
            {"index": 0, "delta": {"content": "primary"}, "finish_reason": "stop"},
            {"delta": {"content": "alt", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}},
        ),
        DONE,
    ])
    assert saved2 == [("primary", None, None)]

    # Boolean and unhashable indexes must not be treated as primary (False == 0) or crash.
    for bad_index in (False, True, [], {"k": "v"}):
        saved_bad, _, _ = await collect([
            event(
                {"index": bad_index, "delta": {"content": "nonprimary"}, "finish_reason": "stop"},
                {"index": 0, "delta": {"content": "real-primary"}, "finish_reason": "stop"},
            ),
            DONE,
        ])
        assert saved_bad == [("real-primary", None, None)]


def test_provider_stream_decoder_blocks_comment_injection_leading_newline_and_nonjson_split():
    """Verify SSE split-comment injection, leading-newline SSE bypass, and non-JSON data split (#5233 C3)."""
    from tldw_Server_API.app.core.LLM_Calls.sse import ProviderStreamDecoder

    # Split byte comment followed by "data: INJECTED\n\n" must stay one comment line, never a data: line.
    comment_lines = list(ProviderStreamDecoder().decode([b": waiting for ", b"data: INJECTED\n\n"]))
    assert not any(line.startswith("data:") for line, _ in comment_lines)

    # Leading newline before framed SSE (single-chunk, byte-split, and id: frame) must parse as framed SSE.
    leading = list(ProviderStreamDecoder().decode(["\ndata: {\"a\": 1}\n\ndata: {\"a\": 2}\n\n"]))
    assert leading == [('data: {"a": 1}', True), ('data: {"a": 2}', True)]

    split_leading = list(ProviderStreamDecoder().decode([b"\n", b'data: {"a": 1}\n\n']))
    assert split_leading == [('data: {"a": 1}', True)]

    leading_id = list(ProviderStreamDecoder().decode(['\nid: 42\ndata: {"a": 1}\n\n']))
    assert leading_id == [("id: 42", True), ('data: {"a": 1}', True)]

    # Split non-JSON data: line must not leak trailing \n\n delimiters as unframed text.
    nonjson = list(ProviderStreamDecoder().decode(["data: hel", "lo\n\n"]))
    assert nonjson == [("data: hello", True)]


@pytest.mark.asyncio
async def test_alternative_reasoning_charged_and_malformed_deltas_safe():
    """Alternative reasoning/analysis is charged against max_response_size and malformed deltas never crash (#5233 I1)."""
    handler = su.StreamingResponseHandler("conv", "model", max_response_size=16)

    async def big_alt_reasoning():
        yield event({"index": 1, "delta": {"reasoning_content": "R" * 100}})
        yield DONE

    frames = "".join([frame async for frame in handler.safe_stream_generator(big_alt_reasoning())])
    assert handler.error_occurred
    assert "Response size limit exceeded" in frames

    # Malformed non-dict tool_calls / non-dict function / non-str fields must not raise TypeError/AttributeError.
    handler2 = su.StreamingResponseHandler("conv", "model", max_response_size=1024)

    async def malformed_alt():
        yield event(
            {"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"},
            {
                "index": 1,
                "delta": {
                    "content": 123,
                    "tool_calls": ["not-a-dict", {"function": "not-a-dict"}],
                    "function_call": "not-a-dict",
                },
            },
        )
        yield DONE

    _ = [frame async for frame in handler2.safe_stream_generator(malformed_alt())]
    assert not handler2.error_occurred

    # Non-primary-only streams still invoke settlement save_callback with empty primary payload so usage/RG settles.
    saved, _, _ = await collect([event({"index": 1, "delta": {"content": "only-alt"}, "finish_reason": "stop"}), DONE])
    assert saved == [("", None, None)]
