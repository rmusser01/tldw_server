from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.responses import StreamingResponse

import tldw_Server_API.app.core.Monitoring.topic_monitoring_service as _topic_monitoring_service
import tldw_Server_API.app.core.Usage.usage_tracker as _usage_tracker
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.chat_service import (
    execute_non_stream_call,
    execute_streaming_call,
)
from tldw_Server_API.app.core.Chat.prompt_cost_envelope import build_prompt_cost_envelope
from tldw_Server_API.app.core.Chat.prompt_cost_guardrails import (
    PromptCostGuardrailConfig,
    evaluate_prompt_cost_guardrails,
)


class _DummyStreamTracker:
    def add_heartbeat(self) -> None:
        return None

    def add_chunk(self) -> None:
        return None


class _DummyMetrics:
    def track_llm_call(self, *_args: object, **_kwargs: object) -> None:
        return None

    def track_provider_fallback_success(self, *_args: object, **_kwargs: object) -> None:
        return None

    def track_rate_limit(self, *_args: object, **_kwargs: object) -> None:
        return None

    def track_tokens(self, **_kwargs: object) -> None:
        return None

    def track_moderation_output(self, *_args: object, **_kwargs: object) -> None:
        return None

    def track_moderation_stream_block(self, *_args: object, **_kwargs: object) -> None:
        return None

    @contextlib.asynccontextmanager
    async def track_streaming(self, *_args: object, **_kwargs: object) -> AsyncIterator[_DummyStreamTracker]:
        yield _DummyStreamTracker()


class _NoModeration:
    class _Policy:
        enabled = False
        output_enabled = False

    def get_effective_policy(self, *_args: object, **_kwargs: object) -> _NoModeration._Policy:
        return self._Policy()

    def evaluate_action(self, *_args: object, **_kwargs: object) -> None:
        return None

    def check_text(self, *_args: object, **_kwargs: object) -> tuple[bool, None]:
        return (False, None)

    def redact_text(self, text: str, *_args: object, **_kwargs: object) -> str:
        return text


def _warning_codes(decision: Any) -> set[str]:
    return {warning["code"] for warning in decision.to_response_metadata()["warnings"]}


def _chat_request() -> SimpleNamespace:
    return SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )


async def _save_message_fn(*_args: object, **_kwargs: object) -> None:
    return None


async def _collect_sse_chunks(response: StreamingResponse) -> list[str]:
    chunks: list[str] = []
    agen = response.body_iterator
    try:
        async for chunk in agen:
            if isinstance(chunk, (bytes, bytearray)):
                chunks.append(chunk.decode("utf-8", errors="replace"))
            else:
                chunks.append(str(chunk))
    finally:
        with contextlib.suppress(Exception):
            await agen.aclose()
    return chunks


def test_default_config_is_disabled_and_warn_only() -> None:
    envelope = build_prompt_cost_envelope(
        [{"role": "system", "content": "rules " * 1000}],
        world_book_text="world " * 1000,
    )

    decision = evaluate_prompt_cost_guardrails(envelope)

    assert PromptCostGuardrailConfig().enabled is False
    assert PromptCostGuardrailConfig().default_action == "warn"
    assert decision.action == "allow"
    assert decision.to_response_metadata()["warnings"] == []


def test_warn_only_thresholds_return_bounded_metadata_without_prompt_text() -> None:
    secret_text = "secret-" + ("x" * 600)
    envelope = build_prompt_cost_envelope(
        [{"role": "system", "content": secret_text}],
        world_book_text=secret_text,
    )

    decision = evaluate_prompt_cost_guardrails(
        envelope,
        config=PromptCostGuardrailConfig(
            enabled=True,
            warn_total_estimated_tokens=1,
            warn_static_segment_tokens=1,
            warn_world_book_tokens=1,
        ),
    )
    metadata = decision.to_response_metadata()

    assert decision.action == "warn"
    assert {
        "large_prompt_estimate",
        "large_static_segment",
        "large_world_book_segment",
    }.issubset(_warning_codes(decision))
    assert secret_text not in repr(metadata)
    assert "secret-" not in repr(metadata)


def test_hard_block_threshold_overrides_warn_only_defaults() -> None:
    envelope = build_prompt_cost_envelope([{"role": "user", "content": "hello world"}])

    decision = evaluate_prompt_cost_guardrails(
        envelope,
        config=PromptCostGuardrailConfig(
            enabled=True,
            block_total_estimated_tokens=1,
        ),
    )

    assert decision.action == "block"
    assert "prompt_estimate_exceeds_hard_cap" in _warning_codes(decision)


def test_fingerprint_churn_warns_for_adjacent_turn_cache_risk() -> None:
    envelope = build_prompt_cost_envelope([{"role": "system", "content": "new stable rules"}])

    decision = evaluate_prompt_cost_guardrails(
        envelope,
        previous_fingerprints={
            "aggregate": "prompt-v1:sha256:old",
            "static": "prompt-v1:sha256:older-static",
        },
        config=PromptCostGuardrailConfig(enabled=True),
    )

    assert decision.action == "warn"
    assert {"prompt_fingerprint_churn", "static_fingerprint_churn"}.issubset(
        _warning_codes(decision)
    )


def test_output_choice_and_reasoning_risks_warn_from_request_parameters() -> None:
    envelope = build_prompt_cost_envelope([{"role": "user", "content": "hi"}])

    decision = evaluate_prompt_cost_guardrails(
        envelope,
        request_options={
            "max_completion_tokens": 4096,
            "n": 4,
            "reasoning_effort": "high",
        },
        config=PromptCostGuardrailConfig(
            enabled=True,
            warn_max_output_tokens=1024,
            warn_choice_count=1,
            warn_reasoning_efforts=("high", "xhigh"),
        ),
    )

    assert decision.action == "warn"
    assert {
        "high_output_token_cap",
        "high_choice_count",
        "reasoning_effort_risk",
    }.issubset(_warning_codes(decision))


def test_chat_prompt_guardrail_envelope_includes_separate_system_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_messages: list[dict[str, Any]] = []

    def fake_build_prompt_cost_envelope(messages: list[dict[str, Any]], **_kwargs: object) -> Any:
        captured_messages[:] = [dict(message) for message in messages]
        return build_prompt_cost_envelope(messages)

    monkeypatch.setattr(
        chat_service,
        "load_prompt_cost_guardrail_config",
        lambda: PromptCostGuardrailConfig(enabled=True),
    )
    monkeypatch.setattr(chat_service, "build_prompt_cost_envelope", fake_build_prompt_cost_envelope)

    decision = chat_service._evaluate_chat_prompt_cost_guardrails(
        cleaned_args={"system_message": "stable rules"},
        templated_llm_payload=[{"role": "user", "content": "hello"}],
        selected_provider="openai",
        model="gpt-4o-mini",
        streaming=False,
    )

    assert decision is None
    assert captured_messages == [
        {"role": "system", "content": "stable rules"},
        {"role": "user", "content": "hello"},
    ]


@pytest.mark.asyncio
async def test_execute_non_stream_call_attaches_prompt_guardrail_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(
        chat_service,
        "load_prompt_cost_guardrail_config",
        lambda: PromptCostGuardrailConfig(enabled=True, warn_total_estimated_tokens=1),
    )

    async def fake_log_llm_usage(**_kwargs: object) -> None:
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)

    response = await execute_non_stream_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "openai",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-4o-mini",
            "streaming": False,
        },
        selected_provider="openai",
        provider="openai",
        model="gpt-4o-mini",
        request_json="{}",
        request=_chat_request(),
        metrics=_DummyMetrics(),
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": "hello world"}],
        should_persist=False,
        final_conversation_id="conv-guardrail-warn",
        character_card_for_context=None,
        chat_db=None,
        save_message_fn=_save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=lambda: {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
        refresh_provider_params=lambda *_args, **_kwargs: None,
        moderation_getter=lambda: _NoModeration(),
    )

    assert response["tldw_prompt_guardrails"]["action"] == "warn"
    assert "large_prompt_estimate" in {
        warning["code"] for warning in response["tldw_prompt_guardrails"]["warnings"]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_execute_non_stream_call_blocks_before_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    with_tools: bool,
) -> None:
    called = False
    monkeypatch.setattr(
        chat_service,
        "load_prompt_cost_guardrail_config",
        lambda: PromptCostGuardrailConfig(enabled=True, block_total_estimated_tokens=100 if with_tools else 1),
    )

    def llm_call_func() -> dict[str, object]:
        nonlocal called
        called = True
        return {"choices": [{"message": {"role": "assistant", "content": "late"}}]}

    with pytest.raises(HTTPException) as exc_info:
        await execute_non_stream_call(
            current_loop=asyncio.get_running_loop(),
            cleaned_args={
                "api_endpoint": "openai",
                "api_key": "test-key",
                "messages_payload": [{"role": "user", "content": "hi"}],
                "model": "gpt-4o-mini",
                "streaming": False,
                "tools": [{"type": "function", "function": {"name": "lookup", "description": "private" * 100}}]
                if with_tools
                else [],
            },
            selected_provider="openai",
            provider="openai",
            model="gpt-4o-mini",
            request_json="{}",
            request=_chat_request(),
            metrics=_DummyMetrics(),
            provider_manager=None,
            templated_llm_payload=[{"role": "user", "content": "hello world"}],
            should_persist=False,
            final_conversation_id="conv-guardrail-block",
            character_card_for_context=None,
            chat_db=None,
            save_message_fn=_save_message_fn,
            audit_service=None,
            audit_context=None,
            client_id="client",
            queue_execution_enabled=False,
            enable_provider_fallback=False,
            llm_call_func=llm_call_func,
            refresh_provider_params=lambda *_args, **_kwargs: None,
            moderation_getter=lambda: _NoModeration(),
        )

    assert called is False
    assert exc_info.value.status_code == 413
    assert exc_info.value.detail["code"] == "prompt_cost_guardrail_block"
    assert exc_info.value.detail["type"] == "prompt_cost_guardrail_block"
    assert "private" not in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_execute_streaming_call_blocks_before_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False
    secret = "never-emit-guardrail-prompt-or-api-key"
    monkeypatch.setattr(
        chat_service,
        "load_prompt_cost_guardrail_config",
        lambda: PromptCostGuardrailConfig(enabled=True, block_total_estimated_tokens=1),
    )

    def llm_call_func() -> Iterator[str]:
        nonlocal called
        called = True
        return iter(["late"])

    response = await execute_streaming_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "openai",
            "api_key": secret,
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-4o-mini",
            "streaming": True,
        },
        selected_provider="openai",
        provider="openai",
        model="gpt-4o-mini",
        request_json="{}",
        request=_chat_request(),
        metrics=_DummyMetrics(),
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": secret}],
        should_persist=False,
        final_conversation_id="conv-guardrail-stream-block",
        character_card_for_context=None,
        chat_db=None,
        save_message_fn=_save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=llm_call_func,
        refresh_provider_params=lambda *_args, **_kwargs: ({}, None),
        moderation_getter=lambda: _NoModeration(),
    )
    chunks = await _collect_sse_chunks(response)

    assert called is False
    assert response.status_code == 200
    joined = "".join(chunks)
    error_frame = next(chunk for chunk in chunks if chunk.startswith("data: {") and '"error"' in chunk)
    payload = json.loads(error_frame.removeprefix("data:").strip())
    assert payload["error"] == {
        "code": "prompt_cost_guardrail_block",
        "type": "prompt_cost_guardrail_block",
        "message": "Prompt cost guardrail blocked request before provider dispatch.",
    }
    assert secret not in joined
    assert chunks[-1].strip() == "data: [DONE]"
