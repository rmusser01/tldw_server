"""Per-admission negotiation and bounded provider decoration (ADR-333)."""

import json
from dataclasses import replace

import pytest

from tldw_Server_API.app.core.Chat import visual_state_tool as visual

pytestmark = pytest.mark.unit

ATTEMPT = "3d864936-cf3c-493d-9dfe-b44d9b03a962"
HEADER = {"version": 1, "surface": "playground", "attempt_id": ATTEMPT, "states": ["curious", "joyful"]}
SCOPE = visual.VisualScope("1", "owner", "chat", "input", "42")


def _offer(**overrides):
    return visual.parse_offer(json.dumps({**HEADER, **overrides}))


def _negotiate(**overrides):
    options = {
        "offer": _offer(), "scope": SCOPE, "enabled": True, "provider": "openai",
        "model": "gpt-4o-mini", "first_attempt": True,
        "args": {"streaming": True, "app_config": {"openai_api": {"api_base_url": "https://api.openai.com/v1"}}},
    }
    return visual.negotiate(**{**options, **overrides})


def test_no_saved_content_cannot_settle_a_visual_call():
    assert not visual.has_visible_answer(None)


def test_admitted_function_carries_only_the_offered_enum():
    turn = _negotiate()
    assert turn.mode_frame() == {"tldw_visual_mode_v1": {"attempt_id": ATTEMPT, "mode": "tool"}}
    assert turn.tool() == {"type": "function", "function": {
        "name": "set_visual_state",
        "parameters": {"type": "object", "required": ["state"], "additionalProperties": False,
                       "properties": {"state": {"type": "string", "enum": ["curious", "joyful"]}}},
    }}


@pytest.mark.parametrize("fields", [
    {"version": True}, {"version": 1.0}, {"attempt_id": "stale"}, {"surface": "roleplay"},
    {"states": ["idle"]}, {"states": ["speaking", "joyful"]}, {"states": ["file:local"]},
    {"states": ["curious", "curious"]}, {"states": [True]}, {"states": ["Curious"]},
    {"states": [f"s{i}" for i in range(17)]}, {"actor_id": "42"},
])
def test_rejects_malformed_or_unshareable_offer(fields):
    assert _offer(**fields) is None


def test_invalid_wire_is_not_negotiated():
    raw = json.dumps(HEADER)
    for bad in (None, raw + " " * 2048, raw.replace("{", '{"version":1,'), "🦆", "[" * 1500):
        assert visual.parse_offer(bad) is None


@pytest.mark.parametrize("kwargs", [
    {"enabled": False}, {"first_attempt": False}, {"provider": "other"}, {"model": "unknown"},
    {"args": {"streaming": False}}, {"args": {"streaming": True, "n": 2}},
    {"args": {"streaming": True, "tool_choice": "required"}},
    {"args": {"streaming": True, "response_format": {"type": "json_object"}}},
    {"args": {"streaming": True, "extra_body": {"tools": []}}},
    {"scope": None},
])
def test_unsupported_attempts_only_acknowledge_text(kwargs):
    turn = _negotiate(**kwargs)
    assert turn.mode_frame() == {"tldw_visual_mode_v1": {"attempt_id": ATTEMPT, "mode": "text"}}
    assert turn.tool() is None


def _delta(index, call_id, arguments):
    return {"index": index, "id": call_id, "type": "function",
            "function": {"name": "set_visual_state", "arguments": arguments}}


def _consume(calls, *fragments):
    delta = {"content": "ok", "tool_calls": list(fragments)}
    calls.filter_delta(delta)
    assert delta == {"content": "ok"}


def test_fragmented_calls_deduplicate_and_stop_after_five_distinct_events():
    turn = _negotiate()
    calls = visual.VisualCalls(turn)
    _consume(calls, _delta(0, "first", '{"state":'))
    _consume(calls, {"index": 0, "function": {"arguments": '"curious"}'}})
    _consume(calls, _delta(1, "first", '{"state":"joyful"}'))
    for index in range(2, 9):
        _consume(calls, _delta(index, f"call_{index}", '{"state":"joyful"}'))
    assert calls.events() == [
        {"tldw_visual_state_v1": {"attempt_id": ATTEMPT, "call_id": key, "state": state}}
        for key, state in [("first", "curious"), ("call_2", "joyful"), ("call_3", "joyful"),
                           ("call_4", "joyful"), ("call_5", "joyful")]
    ]


@pytest.mark.parametrize("arguments", [
    "{}", '{"state":"joyful","state":"curious"}', '{"state":"other"}', '{"state":123}',
    '{"state":"curious","target":"42"}', '{"state":"curious"}' + " " * 1024,
    '{"state":"curious"', {"state": "curious"}, None, "null",
])
def test_invalid_arguments_never_escape_or_play(arguments):
    calls = visual.VisualCalls(_negotiate())
    _consume(calls, _delta(0, "call", arguments))
    assert calls.events() == []


@pytest.mark.parametrize("call_id", [None, 1, "", "bad id"])
def test_invalid_call_id_is_stripped_without_authorizing_a_visual(call_id):
    calls = visual.VisualCalls(_negotiate())
    _consume(calls, _delta(0, call_id, '{"state":"curious"}'))
    assert calls.events() == []


def test_spoofed_calls_are_inert_without_an_offer_and_siblings_are_preserved():
    calls = visual.VisualCalls(None)
    sibling = {"index": 1, "id": "lookup", "function": {"name": "lookup", "arguments": "{}"}}
    delta = {"tool_calls": [_delta(0, "unsafe", '{"state":"curious"}'), sibling]}
    calls.filter_delta(delta)
    assert delta == {"tool_calls": [sibling]}
    assert calls.events() == []


@pytest.mark.parametrize("change", [
    {"client_id": "2"}, {"assistant_kind": "persona"}, {"character_id": 41},
    {"scope_type": "workspace", "workspace_id": "other"}, {"deleted": True},
])
def test_stale_actor_owner_or_scope_cannot_settle(change):
    conversation = {"id": "chat", "client_id": "1", "assistant_kind": "character", "character_id": 42}
    assert SCOPE.matches(conversation)
    assert not SCOPE.matches({**conversation, **change})
    assert not replace(SCOPE, conversation_id="other").matches(conversation)


@pytest.mark.asyncio
async def test_reserved_call_never_consumes_sibling_execution_budget():
    from unittest.mock import create_autospec

    from tldw_Server_API.app.core.Chat.tool_auto_exec import execute_assistant_tool_calls
    from tldw_Server_API.app.core.Tools.tool_executor import ToolExecutor

    executor = create_autospec(ToolExecutor, instance=True)
    executor.execute.return_value = {"ok": True}

    batch = await execute_assistant_tool_calls(
        tool_calls=[_delta(0, "visual", '{"state":"curious"}'),
                    {"id": "other", "function": {"name": "lookup", "arguments": "{}"}}],
        user_id="1", client_id="1", max_tool_calls=1, timeout_ms=500, allow_catalog=["*"],
        attach_idempotency=False, tool_executor=executor,
    )
    executor.execute.assert_awaited_once()
    assert executor.execute.await_args.kwargs["tool_name"] == "lookup"
    assert len(batch.tool_messages()) == 1


@pytest.mark.parametrize("defaults", [
    {"response_format": {"type": "json_object"}}, {"n": "3"}, {"base_url": "https://proxy.example/v1"},
    {"api_base": "https://api.openai.com.example/v1"}, {"api_base_url": "https://not.example/"},
])
def test_openai_effective_config_restricts_decorations(defaults):
    turn = _negotiate(args={"streaming": True, "app_config": {"openai_api": defaults}})
    assert turn.tool() is None


def test_non_assistant_continuations_poison_an_open_visual_call():
    calls = visual.VisualCalls(_negotiate())
    _consume(calls, _delta(0, "call_A", '{"state":'))
    delta = {"role": "tool", "tool_calls": [{"index": 0, "function": {"arguments": '"curious"}'}}]}
    calls.filter_delta(delta)
    assert calls.events() == []
    assert "tool_calls" not in delta


@pytest.mark.parametrize("key", ["function_declarations", "functionDeclarations"])
def test_reserved_name_uses_all_function_declarations(key):
    assert visual.is_reserved({key: [{"name": "lookup"}, {"name": " set_visual_state "}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("field", [
    "reasoning_content", "reasoning", "reasoning_details", "thinking",
    "analysis", "signature", "thinking_signature", "redacted_thinking",
])
@pytest.mark.parametrize("part", [0, 1])
async def test_private_stream_fields_invalidate_every_visual_fragment(field, part):
    deltas = [
        {"tool_calls": [_delta(0, "visual", '{"state":')]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"curious"}'}}]},
    ]
    deltas[part][field] = "private"
    response, _ = await _stream_visual_fragments(deltas)
    assert "tldw_visual_state_v1" not in response
    assert "set_visual_state" not in response


@pytest.mark.asyncio
@pytest.mark.parametrize("first,second", [(128, 128), ("0", 0), (0, "0"), (None, 0), (False, 0)])
async def test_invalid_visual_index_cannot_leak_continuations_to_other_tools(first, second):
    sibling = {"index": 1, "type": "function", "id": "lookup",
               "function": {"name": "lookup", "arguments": "{}"}}
    response, tools = await _stream_visual_fragments([
        {"tool_calls": [_delta(first, "visual", '{"state":'), sibling]},
        {"tool_calls": [{"index": second, "function": {"arguments": '"curious"}'}}]},
    ])
    assert "set_visual_state" not in response
    assert "tldw_visual_state_v1" not in response
    assert "curious" not in response
    assert "lookup" in response
    assert [tool["function"] for tool in tools] == [sibling["function"]]


def test_out_of_range_quarantine_stays_bounded_and_keeps_named_siblings():
    calls = visual.VisualCalls(_negotiate())
    for index in range(128, 300):
        _consume(calls, _delta(index, "ignored", '{"state":'))
    assert len(calls.invalid_indices) <= 128
    assert not calls.calls
    sibling = {"index": 301, "function": {"name": "lookup", "arguments": "{}"}}
    delta = {"tool_calls": [{"index": "299", "function": {"arguments": '"curious"}'}}, sibling]}
    calls.filter_delta(delta)
    assert delta == {"tool_calls": [sibling]}
    assert calls.events() == []


async def _stream_visual_fragments(deltas):
    from tldw_Server_API.app.core.Chat.streaming_utils import create_streaming_response_with_timeout
    from tldw_Server_API.app.core.LLM_Calls.sse import sse_data, sse_done

    calls = visual.VisualCalls(_negotiate())
    saved = []

    async def provider():
        for delta in deltas:
            yield sse_data({"choices": [{"index": 0, "delta": delta}]})
        yield sse_data({"choices": [{"index": 0, "delta": {"content": "Answer"}}]})
        yield sse_data({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        yield sse_done()

    def save(text, tools, function, generation):
        saved.append(tools)
        calls.settled = True
        return "message"

    response = "".join([chunk async for chunk in create_streaming_response_with_timeout(
        stream=provider(), conversation_id="chat", model_name="gpt-4o-mini", visual_calls=calls,
        save_callback=save, defer_provider_finish=True,
    )])
    assert "Answer" in response
    return response, saved[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [True, False])
async def test_first_finish_freezes_visuals_without_losing_usage(late):
    from tldw_Server_API.app.core.Chat.streaming_utils import create_streaming_response_with_timeout
    from tldw_Server_API.app.core.LLM_Calls.sse import sse_data, sse_done

    calls = visual.VisualCalls(_negotiate())
    tool = {"tool_calls": [_delta(0, "call", '{"state":"curious"}')]}
    usage = {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    saved = []

    async def provider():
        yield sse_data({"choices": [{"index": 0, "delta": {"content": "Answer"}}]})
        if not late:
            yield sse_data({"choices": [{"index": 0, "delta": tool}]})
        yield sse_data({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if late else "length"}]})
        yield sse_data({"choices": [{"index": 0, "delta": tool if late else {}, "finish_reason": "stop"}]})
        yield sse_data({"choices": [], "usage": usage})
        yield sse_done()

    def save(text, tools, function, generation):
        saved.append(generation)
        calls.settled = True
        return "message"

    response = "".join([chunk async for chunk in create_streaming_response_with_timeout(
        stream=provider(), conversation_id="chat", model_name="gpt-4o-mini", visual_calls=calls,
        save_callback=save, defer_provider_finish=True,
    )])
    assert "tldw_visual_state_v1" not in response and "set_visual_state" not in response
    assert saved[0]["usage"] == usage
    assert saved[0]["finish_reason"] == ("stop" if late else "length")


@pytest.mark.parametrize("extension", [
    {"extra_headers": {"X-Tldw-Visual-Offer": json.dumps(HEADER)}},
    {"extra_body": {"tldw_visual_state_v1": {"state": "curious"}}},
    {"extra_body": {"tools": [{"type": "function", "function": {"name": "set_visual_state"}}]}},
])
def test_provider_extensions_cannot_bypass_the_reserved_channel(extension):
    from pydantic import ValidationError

    from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest

    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [{"role": "user", "content": "Hi"}], **extension})
