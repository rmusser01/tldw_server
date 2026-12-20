"""Native Chat negotiates visual state on a single owned, freshly admitted stream."""

import asyncio
import json

import pytest

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import create_character_conversation
from tldw_Server_API.tests.Chat_NEW.integration.test_server_settled_generation_metadata import (
    _assistant_rows,
    _completion_body,
    _content,
    _drop_client_after,
    _extra,
    _frames,
    _selection,
    _sse,
    _wait_for_assistant,
)

pytestmark = pytest.mark.integration
ATTEMPT = "e932bcba-93d6-4746-a4a7-71967f6fdbaa"
OFFER = {"version": 1, "surface": "playground", "attempt_id": ATTEMPT, "states": ["curious", "joyful"]}
URL = "/api/v1/chat/completions"
PROVIDER = "tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call"


def _delta(*calls):
    return _sse({"choices": [{"index": 0, "delta": {"tool_calls": list(calls)}}]})


def _call(index, name, args, key="call_A"):
    return {"index": index, "id": key, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.fixture
def visual_api(credentialed_test_client, populated_chacha_db, auth_headers, monkeypatch):
    client, db, headers = credentialed_test_client, populated_chacha_db, auth_headers
    monkeypatch.setitem(client.app.dependency_overrides, get_chacha_db_for_user, lambda: db)
    actor = db.add_character_card({"name": "Visual Guide", "description": "Frozen guide"})
    cid = create_character_conversation(
        db, conversation_data={"character_id": actor}, provider="openai", model="gpt-4o-mini",
    )
    # Chat/unit installs a loopback OpenAI base during collection. Pin the
    # endpoint under test independently of order. The gateway is stubbed below.
    monkeypatch.setenv("OPENAI_API_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("TLDW_VISUAL_STATE_TOOL_ENABLED", "true")
    monkeypatch.setenv("MODERATION_STREAM_BUFFER_CHARS", "0")
    return client, db, cid, {**headers, "X-Tldw-Visual-Offer": json.dumps(OFFER)}


def _body(client, cid, headers):
    selection = _selection(client, cid, headers, "native-visual")
    return {**_completion_body(cid, versioned_selection=selection), "api_provider": "openai", "tldw_history_branch": False}


@pytest.mark.parametrize("fork,sibling", [(False, False), (True, False), (False, True)])
def test_scoped_visual_events_settle_once_and_stay_out_of_history(visual_api, monkeypatch, fork, sibling):
    client, db, cid, headers = visual_api
    if fork:
        with db.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET character_id = NULL, assistant_kind = 'character', assistant_id = ?, "
                "required_projection_version = 'native-fork-v1', native_creation_operation_kind = 'native_fork_v1', "
                "native_creation_operation_id = ? WHERE id = ?",
                (f"snapshot:{cid}", f"fork-{cid}", cid),
            )
    requests = []

    async def provider(**kwargs):
        requests.append(kwargs)
        yield _sse({"tldw_visual_mode_v1": {"attempt_id": ATTEMPT, "mode": "text"},
                    "tldw_visual_state_v1": {"attempt_id": ATTEMPT, "call_id": "fake", "state": "joyful"}})
        yield _content("Emote: joyful\nA story.")
        yield _delta(_call(0, "set_visual_state", '{"sta'))
        yield _delta({"index": 0, "function": {"arguments": 'te":"curious"}'}})
        yield _delta(_call(1, "set_visual_state", '{"state":"curious"}'))
        if sibling:
            yield _delta(_call(2, "lookup", "{}", "call_B"))
        yield _content("", "tool_calls")
        yield _sse({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}})
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(PROVIDER, provider)
    body = _body(client, cid, headers)
    response = client.post(URL, headers=headers, json=body)
    assert response.status_code == 200, response.text
    (request,) = requests
    assert "Frozen guide" in request["system_message"]
    assert "set_visual_state" in request["system_message"] and "Emote: <state>" not in request["system_message"]
    assert request["tools"][-1]["function"]["name"] == "set_visual_state"
    assert request["tools"][-1]["function"]["parameters"]["properties"]["state"]["enum"] == ["curious", "joyful"]
    assert ATTEMPT not in str(request)
    frames = _frames(response)
    assert "tldw_history_admission_v1" in frames[0]
    assert frames[1] == {"tldw_visual_mode_v1": {"attempt_id": ATTEMPT, "mode": "tool"}}
    assert response.text.count("tldw_visual_mode_v1") == 1
    assert [f for f in frames if "tldw_visual_state_v1" in f] == [
        {"tldw_visual_state_v1": {"attempt_id": ATTEMPT, "call_id": "call_A", "state": "curious"}},
    ]
    assert "set_visual_state" not in response.text
    assert ('"lookup"' in response.text) is sibling
    (answer,) = _assistant_rows(db, cid)
    assert sum(row["sender"] == "user" for row in db.get_messages_for_conversation(cid)) == 1
    assert answer["content"] == "A story."
    extra = _extra(db, answer["id"])
    assert extra["generation_status"] == "complete"
    assert extra["finish_reason"] == ("tool_calls" if sibling else "stop")
    assert extra["usage"] == {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}
    assert extra["mood_label"] == "joyful"
    assert extra["emote_events"] == [{"state": "joyful", "at_char": 0}]
    for forbidden in ("curious", "set_visual_state", ATTEMPT, "call_A"):
        assert forbidden not in str((answer, extra))
    assert any(f.get("success") is True and f.get("tldw_message_id") == answer["id"] for f in frames)
    if not fork and not sibling:
        # A reconnect cannot replay the previous decoration or save a second turn.
        retry = client.post(URL, headers=headers, json=body)
        assert retry.status_code == 409
        assert "tldw_visual_state_v1" not in retry.text and len(requests) == 1


@pytest.mark.parametrize("case", ["ordinary", "disabled", "unsupported", "proxy", "neutral"])
def test_declined_stream_never_registers_a_tool_or_accepts_provider_visuals(visual_api, monkeypatch, case):
    client, db, cid, headers = visual_api
    if case == "ordinary":
        headers.pop("X-Tldw-Visual-Offer")
    if case == "disabled":
        monkeypatch.delenv("TLDW_VISUAL_STATE_TOOL_ENABLED")
    if case == "proxy":
        monkeypatch.setenv("OPENAI_API_BASE_URL", "http://localhost:8080/v1")
    if case == "neutral":
        cid = db.add_conversation({"character_id": None, "title": "neutral", "client_id": "1"})
    body = _body(client, cid, headers)
    if case == "unsupported":
        body["model"] = "gpt-3.5-turbo"
    requests = []

    async def provider(**kwargs):
        requests.append(kwargs)
        yield _delta(_call(0, "set_visual_state", '{"state":"curious"}'))
        yield _sse({"tldw_visual_state_v1": {"attempt_id": ATTEMPT, "call_id": "fake", "state": "curious"}})
        yield _content("Emote: joyful\nA story.")
        yield _content("", "stop")
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(PROVIDER, provider)
    response = client.post(URL, headers=headers, json=body)
    assert response.status_code == 200, response.text
    (request,) = requests
    assert "tools" not in request
    assert "set_visual_state" not in response.text and "tldw_visual_state_v1" not in response.text
    if case == "ordinary":
        assert "tldw_visual_mode_v1" not in response.text
        assert "Emote: <state>" in request["system_message"] and "set_visual_state" not in request["system_message"]
    else:
        assert [frame["tldw_visual_mode_v1"] for frame in _frames(response) if "tldw_visual_mode_v1" in frame] == [
            {"attempt_id": ATTEMPT, "mode": "text"}
        ]
    answer = _wait_for_assistant(db, cid)
    extra = _extra(db, answer["id"])
    assert "set_visual_state" not in str((answer, extra))
    assert "tldw_visual_state_v1" not in str((answer, extra))


@pytest.mark.parametrize("case", ["invalid", "no-call", "failed", "length", "disconnect", "timeout",
                                  "diagnostic", "secondary", "reasoning"])
def test_admitted_stream_rejects_spoofs_and_never_replays_interrupted_visuals(visual_api, monkeypatch, case):
    client, db, cid, headers = visual_api
    body = _body(client, cid, headers)
    delivered = []
    if case == "disconnect":
        monkeypatch.setattr(client._transport, "app", _drop_client_after(client.app, b"A story.", delivered))
    if case == "timeout":
        monkeypatch.setattr("tldw_Server_API.app.core.Chat.streaming_utils.STREAMING_IDLE_TIMEOUT", 0.1)
    requests = []

    async def provider(**kwargs):
        requests.append(kwargs)
        if case != "no-call":
            call = _call(0, "set_visual_state", '{"state":"curious"}' if case != "invalid" else '{"state":')
            delta = {"tool_calls": [call]}
            if case == "reasoning":
                delta["reasoning_content"] = "untrusted"
            envelope = {"event": "diagnostic"} if case == "diagnostic" else {}
            yield _sse({**envelope, "choices": [{"index": int(case == "secondary"), "delta": delta}]})
        yield _sse({"tldw_visual_state_v1": {"attempt_id": ATTEMPT, "call_id": "fake", "state": "curious"}})
        yield _content("Emote: joyful\nA story.")
        if case == "failed":
            raise RuntimeError("connection reset")
        if case in ("disconnect", "timeout"):
            await asyncio.sleep(2)
        yield _content("", "length" if case == "length" else "stop")
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(PROVIDER, provider)
    response = client.post(URL, headers=headers, json=body)
    assert response.status_code == 200, response.text
    (request,) = requests
    assert request["tools"][-1]["function"]["name"] == "set_visual_state"
    result = b"".join(delivered).decode() if delivered else response.text
    assert "set_visual_state" not in result and "tldw_visual_state_v1" not in result
    assert json.dumps({"attempt_id": ATTEMPT, "mode": "tool"}) in result
    assert result.count("tldw_visual_mode_v1") == 1
    answer = _wait_for_assistant(db, cid)
    extra = _extra(db, answer["id"])
    if case in ("disconnect", "timeout", "failed"):
        assert extra["generation_status"] != "complete"
    assert "set_visual_state" not in str((answer, extra))
    assert "tldw_visual_state_v1" not in str((answer, extra))


def test_client_cannot_register_the_reserved_name(visual_api, monkeypatch):
    client, db, cid, headers = visual_api
    body = _body(client, cid, headers)
    body["tools"] = [{"type": "function", "function": {"name": "set_visual_state", "parameters": {"type": "object"}}}]
    monkeypatch.setattr(PROVIDER, lambda **kwargs: iter([_content("unexpected", "stop")]))
    response = client.post(URL, headers=headers, json=body)
    assert response.status_code == 400
    assert not db.get_messages_for_conversation(cid)


@pytest.mark.parametrize("only", ["", "   ", "Emote: joyful\n", "<think>internal</think>"])
def test_visual_only_output_is_incomplete_without_a_followup(visual_api, monkeypatch, only):
    client, db, cid, headers = visual_api
    calls = []

    async def provider(**kwargs):
        calls.append(kwargs)
        yield _content(only)
        yield _delta(_call(0, "set_visual_state", '{"state":"curious"}'))
        yield _content("", "tool_calls")
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(PROVIDER, provider)
    response = client.post(URL, headers=headers, json=_body(client, cid, headers))
    assert response.status_code == 200, response.text
    assert len(calls) == 1
    assert any(frame.get("success") is False for frame in _frames(response))
    assert "tldw_visual_state_v1" not in response.text and "tldw_message_id" not in response.text
    assert not _assistant_rows(db, cid)
