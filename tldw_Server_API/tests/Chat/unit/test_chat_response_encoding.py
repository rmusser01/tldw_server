"""Exercise the non-streaming response path from provider reply to HTTP body."""

import asyncio
import json
import threading
from datetime import date
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import fastapi.encoders as encoders
import pytest
from pydantic import BaseModel
from starlette.responses import JSONResponse

from tldw_Server_API.app.core.Chat import chat_service, completion_execution
from tldw_Server_API.app.core.Monitoring import topic_monitoring_service
from tldw_Server_API.app.core.Usage import usage_tracker

pytestmark = pytest.mark.asyncio


class _ProviderReply(dict):
    """Count attempts to render the full provider payload as a Python string."""

    repr_count = 0

    def __repr__(self) -> str:
        self.repr_count += 1
        return super().__repr__()


class _Source(BaseModel):
    title: str
    published: date


def _chat_state(monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any]) -> SimpleNamespace:
    """Run the real non-streaming branch with isolated provider, persistence and usage sinks."""
    monkeypatch.setattr(chat_service, "INJECT_ASSISTANT_NAME", True)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: False)
    monkeypatch.setattr(usage_tracker, "log_llm_usage", AsyncMock())
    monkeypatch.setattr(topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    messages = [{"role": "user", "content": "hello"}]
    return SimpleNamespace(
        current_loop=asyncio.get_running_loop(),
        provider="openai",
        selected_provider="openai",
        model="fixture",
        cleaned_args={
            "api_endpoint": "openai",
            "model": "fixture",
            "messages_payload": messages,
            "streaming": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                },
            },
        },
        templated_llm_payload=messages,
        llm_call_func=lambda: reply,
        provider_manager=None,
        request_json="{}",
        request=None,
        metrics=Mock(),
        should_persist=True,
        selected_durable=False,
        chat_db=SimpleNamespace(),
        completion_save_message=AsyncMock(return_value="answer"),
        final_conversation_id="conversation",
        character_card_for_context={"name": "Test Bot"},
        system_message_id="system",
        assistant_parent_message_id="anchor",
        continuation_runtime={"user_message_id": "question"},
        continuation_meta={"applied": True, "mode": "branch", "from_message_id": "anchor"},
        audit_service=None,
        context=None,
        user_id="user",
        allow_provider_fallback_for_request=False,
        _mark_provider_used=None,
        rebuild_call_params_for_provider=None,
        _get_moderation_with_guardian=lambda: SimpleNamespace(
            get_effective_policy=lambda *_args, **_kwargs: SimpleNamespace(enabled=False)
        ),
        _active_provider_uses_openai_oauth=None,
        _is_auth_401_error=None,
        _self_mon_service=None,
        _estimated_request_tokens=None,
        should_record_persona_telemetry=False,
        persona_debug_requested=False,
        assistant_context=None,
        _billing_enforcer=None,
        persona_alias_used=True,
        media_analysis_id=None,
        analyzed_source_sha256=None,
        history_admission={"version": 1},
    )


@pytest.mark.integration
@pytest.mark.parametrize("size", [9_999, 10_000, 10_001, "nested"])
@pytest.mark.parametrize("media_analysis", [False, True], ids=["history", "media"])
async def test_chat_converts_once_and_renders_once_off_loop(
    monkeypatch: pytest.MonkeyPatch, size: int | str, media_analysis: bool
) -> None:
    """Measure root conversions, full JSON renders and loop progress during each pass."""
    content = '{"answer":"café 東京 🚀"}'
    tool = {"id": "call", "type": "function", "function": {"name": "search", "arguments": "{}"}}
    message = {"role": "assistant", "content": content, "tool_calls": [tool]}
    reply = _ProviderReply(id="chatcmpl-encoding", choices=[{"message": message}], padding="")
    if size == "nested":
        reply["sources"] = [
            {"title": f"文書 {n}", "spans": [{"text": "🌍" * 75, "offset": i} for i in range(20)]} for n in range(80)
        ]
        reply["source"] = _Source(title="résumé", published=date(2026, 1, 2))
        reply["date"] = date(2026, 1, 3)
    else:
        # The old size check ran after assistant-name injection.
        named = dict(reply, choices=[{"message": {**message, "name": "Test_Bot"}}])
        reply["padding"] = "x" * (size - len(repr(named)))
    state = _chat_state(monkeypatch, reply)
    if media_analysis:
        state.media_analysis_id = 1
        state.analyzed_source_sha256 = "a" * 64
        state.history_admission = None
    deps = SimpleNamespace(QUEUED_EXECUTION=False, _persist_persona_chat_reply_if_enabled=AsyncMock())
    loop = asyncio.get_running_loop()
    event_loop_thread = threading.get_ident()
    passes = []
    encode = encoders.jsonable_encoder
    dumps = json.dumps

    def wait_for_heartbeat(stage: str) -> None:
        heartbeat = threading.Event()
        loop.call_soon_threadsafe(heartbeat.set)
        passes.append((stage, threading.get_ident() != event_loop_thread and heartbeat.wait(timeout=2)))

    def count_conversion(value: Any, *args: Any, **kwargs: Any) -> Any:
        if value is reply:
            wait_for_heartbeat("convert")
        return encode(value, *args, **kwargs)

    def count_render(value: Any, *args: Any, **kwargs: Any) -> str:
        if isinstance(value, dict) and value.get("id") == reply["id"]:
            wait_for_heartbeat("render")
        return dumps(value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(encoders, "jsonable_encoder", count_conversion)
        patch.setattr(json, "dumps", count_render)
        response = await completion_execution._run_chat_non_stream_branch(state, deps, "chat")

    assert (reply.repr_count, passes) == (0, [("convert", True), ("render", True)])
    body = json.loads(response.body)
    assert body["choices"][0]["message"] == {**message, "name": "Test_Bot"}
    assert body["tldw_continuation"] == state.continuation_meta
    assert body["tldw_structured"]["validated_payload"] == {"answer": "café 東京 🚀"}
    assert body["tldw_message_id"] == "answer"
    assert body["tldw_user_message_id"] == "question"
    assert body["tldw_system_message_id"] == "system"
    assert body["tldw_conversation_id"] == "conversation"
    if media_analysis:
        assert body["tldw_media_source_sha256"] == state.analyzed_source_sha256
        assert "tldw_history_admission_v1" not in body
    else:
        assert body["tldw_history_admission_v1"] == state.history_admission
        assert "tldw_media_source_sha256" not in body
    assert response.headers["x-tldw-persona-id-alias-replacement"] == "character_id"
    assert response.headers["content-length"] == str(len(response.body))
    expected = {
        **reply,
        "choices": [{"message": {**message, "name": "Test_Bot"}}],
        **{k: v for k, v in body.items() if k.startswith("tldw_")},
    }
    assert response.body == JSONResponse(encoders.jsonable_encoder(expected)).body
    state.metrics.metrics.response_size_bytes.record.assert_called_once_with(
        len(response.body), {"provider": "openai", "model": "fixture", "streaming": "false"}
    )
    saved = state.completion_save_message.await_args.args[2]
    assert saved["content"] == content
    assert saved["tool_calls"] == [tool]
    assert saved["parent_message_id"] == "anchor"
    if size == "nested":
        assert body["sources"] == reply["sources"]
        assert body["source"] == {"title": "résumé", "published": "2026-01-02"}
        assert body["date"] == "2026-01-03"
