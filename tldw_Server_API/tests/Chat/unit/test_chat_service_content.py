import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import tldw_Server_API.app.core.Monitoring.topic_monitoring_service as _topic_monitoring_service
import tldw_Server_API.app.core.Usage.usage_tracker as _usage_tracker
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.chat_service import execute_non_stream_call
from tldw_Server_API.app.core.Chat.persistence_service import (
    build_assistant_message_payload,
    save_tool_messages,
)
from tldw_Server_API.app.core.Chat.response_processor import (
    apply_redaction_to_content,
    collect_non_stream_choices,
    extract_text_from_content,
)
from tldw_Server_API.app.core.LLM_Calls.structured_generation import (
    StructuredGenerationSchemaError,
)


class _DummyMetrics:
    def track_llm_call(self, *_args, **_kwargs):
        return None

    def track_provider_fallback_success(self, *_args, **_kwargs):
        return None

    def track_tokens(self, *_args, **_kwargs):
        return None

    def track_moderation_output(self, *_args, **_kwargs):
        return None


class _CapturingMetrics(_DummyMetrics):
    def __init__(self):
        self.tokens: dict[str, object] = {}

    def track_tokens(self, **kwargs):
        self.tokens.update(kwargs)


def test_collect_non_stream_choices_skips_unsupported_choices_without_mutation():
    payload = {"choices": [{"text": "legacy"}]}

    choices = collect_non_stream_choices(payload)

    assert choices == []
    assert payload == {"choices": [{"text": "legacy"}]}


def test_extract_text_from_dict_content_uses_visible_text_only():
    assert extract_text_from_content({"type": "text", "text": "visible"}) == "visible"
    assert extract_text_from_content({"type": "output_text", "text": "also visible"}) == "also visible"
    assert extract_text_from_content({"type": "image_url", "image_url": {"url": "secret"}}) == ""


def test_build_assistant_message_payload_preserves_persisted_shape():
    payload = build_assistant_message_payload(
        character_card_for_context={"name": "Test Bot"},
        assistant_parent_message_id="parent-1",
        content="hello",
        tool_calls=[{"id": "call-1"}],
        function_call={"name": "lookup", "arguments": "{}"},
    )

    assert payload == {
        "role": "assistant",
        "name": "Test_Bot",
        "parent_message_id": "parent-1",
        "content": "hello",
        "tool_calls": [{"id": "call-1"}],
        "function_call": {"name": "lookup", "arguments": "{}"},
    }


@pytest.mark.asyncio
async def test_execute_non_stream_call_routes_through_pipeline(monkeypatch):
    from tldw_Server_API.app.core.Chat import completion_pipeline

    captured = []
    audit_service, audit_context = object(), object()

    async def run_non_stream(state):
        captured.append(state)
        return {"routed": True}

    monkeypatch.setattr(completion_pipeline, "run_non_stream_call", run_non_stream)

    response = await chat_service.execute_non_stream_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={"api_endpoint": "openai", "streaming": False},
        selected_provider="openai",
        provider="openai",
        model="gpt-test",
        request_json="{}",
        request=None,
        metrics=_DummyMetrics(),
        provider_manager=None,
        templated_llm_payload=[],
        should_persist=False,
        final_conversation_id="conv-pipeline",
        character_card_for_context=None,
        chat_db=None,
        save_message_fn=lambda *_args, **_kwargs: None,
        audit_service=audit_service,
        audit_context=audit_context,
        selected_durable_text_only=True,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=lambda: {"choices": []},
        refresh_provider_params=lambda *_args, **_kwargs: None,
    )

    assert response == {"routed": True}
    [state] = captured
    assert state.model == "gpt-test"
    assert state.final_conversation_id == "conv-pipeline"
    assert state.audit_service is audit_service
    assert state.audit_context is audit_context
    assert state.selected_durable_text_only is True

@pytest.mark.asyncio
async def test_save_tool_messages_preserves_order_and_transaction_flag():
    calls: list[tuple[str, str, dict[str, object], bool]] = []

    async def save_message_fn(chat_db, conversation_id, payload, use_transaction=True):
        calls.append((chat_db, conversation_id, payload, use_transaction))
        return f"message-{len(calls)}"

    first = {"role": "tool", "tool_call_id": "call-1", "content": "first"}
    second = {"role": "tool", "tool_call_id": "call-2", "content": "second"}

    await save_tool_messages(
        chat_db="db",
        conversation_id="conv-1",
        save_message_fn=save_message_fn,
        tool_messages=[first, second],
    )

    assert calls == [
        ("db", "conv-1", first, True),
        ("db", "conv-1", second, True),
    ]


@pytest.mark.asyncio
async def test_output_moderation_pipeline_redacts_choices_and_returns_first_choice_fallback():
    from tldw_Server_API.app.core.Chat.moderation_pipeline import (
        OutputModerationRuntime,
        apply_output_safety_to_choices,
    )

    llm_response = {
        "choices": [
            {"message": {"role": "assistant", "content": "first secret"}, "finish_reason": "stop"},
            {"message": {"role": "assistant", "content": "second secret"}, "finish_reason": "stop"},
        ]
    }
    choices = collect_non_stream_choices(llm_response)

    result = await apply_output_safety_to_choices(
        choices=choices,
        fallback_content=choices[0].content,
        fallback_content_text=choices[0].content_text,
        runtime=OutputModerationRuntime(
            request=None,
            client_id="client",
            conversation_id="conversation-1",
            metrics=_DummyMetrics(),
            audit_service=None,
            audit_context=None,
            moderation_getter=lambda: _RedactingModeration(),
            topic_monitoring_getter=lambda: None,
        ),
    )

    assert llm_response["choices"][0]["message"]["content"] == "REDACTED:first secret"
    assert llm_response["choices"][1]["message"]["content"] == "REDACTED:second secret"
    assert result.content_to_save == "REDACTED:first secret"
    assert result.content_text_for_usage == "REDACTED:first secret"


class _RedactingModeration:
    class _Policy:
        enabled = True
        output_enabled = True
        output_action = "redact"

    def get_effective_policy(self, *_args, **_kwargs):
        return self._Policy()

    def evaluate_action_with_match(self, *_args, **_kwargs):
        return ("redact", None, None, None, None)

    def check_text(self, *_args, **_kwargs):
        return (False, None)

    def redact_text(self, text, *_args, **_kwargs):
        return f"REDACTED:{text}"


class _NoModeration:
    class _Policy:
        enabled = False
        output_enabled = False
        output_action = "block"

    def get_effective_policy(self, *_args, **_kwargs):
        return self._Policy()

    def evaluate_action_with_match(self, *_args, **_kwargs):
        return ("pass", None, None, None, None)

    def check_text(self, *_args, **_kwargs):
        return (False, None)

    def redact_text(self, text, *_args, **_kwargs):
        return text


class _KeywordModeration:
    class _Policy:
        enabled = True
        output_enabled = True

        def __init__(self, action: str):
            self.output_action = action

    def __init__(self, *, keyword: str, action: str):
        self.keyword = keyword
        self.action = action

    def get_effective_policy(self, *_args, **_kwargs):
        return self._Policy(self.action)

    def evaluate_action_with_match(self, text, *_args, **_kwargs):
        if self.keyword in str(text):
            return (self.action, str(text).replace(self.keyword, "[redacted]"), "keyword", "default", (0, len(self.keyword)))
        return ("pass", None, None, None, None)

    def check_text(self, text, *_args, **_kwargs):
        if self.keyword in str(text):
            return (True, "keyword")
        return (False, None)

    def redact_text(self, text, *_args, **_kwargs):
        return str(text).replace(self.keyword, "[redacted]")


class _ObjectTextPart:
    type = "text"

    def __init__(self, text: str):
        self.text = text
        self.model_copy_updates: list[dict[str, object]] = []

    def model_copy(self, *, update: dict[str, object]):
        self.model_copy_updates.append(update)
        copied = _ObjectTextPart(str(update.get("text", self.text)))
        return copied


async def _run_non_stream_content_test(
    monkeypatch: pytest.MonkeyPatch,
    *,
    llm_response: dict | str,
    moderation,
    should_persist: bool = False,
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    response_format: dict | None = None,
    metrics: object | None = None,
    save_calls: list[dict[str, object]] | None = None,
    app_config: dict | None = None,
) -> tuple[dict, list[dict[str, object]], dict[str, object]]:
    logged_usage: dict[str, object] = {}

    async def fake_log_llm_usage(**kwargs):
        logged_usage.update(kwargs)

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)

    if save_calls is None:
        save_calls = []

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_calls.append(payload)
        return f"message-{len(save_calls)}"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )
    cleaned_args = {
        "api_endpoint": provider,
        "api_key": "test-key",
        "messages_payload": [{"role": "user", "content": "hi"}],
        "model": model,
        "streaming": False,
    }
    if app_config is not None:
        cleaned_args["app_config"] = app_config
    if response_format is not None:
        cleaned_args["response_format"] = response_format

    response = await execute_non_stream_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args=cleaned_args,
        selected_provider=provider,
        provider=provider,
        model=model,
        request_json="{}",
        request=request,
        metrics=metrics or _DummyMetrics(),
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=should_persist,
        final_conversation_id="conv-multi-choice",
        character_card_for_context={"name": "Test"},
        chat_db=None,
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=lambda: llm_response,
        refresh_provider_params=lambda *_args, **_kwargs: None,
        moderation_getter=lambda: moderation,
    )
    return response, save_calls, logged_usage


@pytest.mark.asyncio
async def test_execute_non_stream_call_rejects_malformed_choice_without_persistence(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(chat_service, "INJECT_ASSISTANT_NAME", False)
    save_calls: list[dict[str, object]] = []
    llm_response = {
        "choices": [
            {"text": "legacy"},
            {
                "message": {"role": "assistant", "content": "provider choice 1"},
                "finish_reason": "stop",
            },
        ]
    }

    with pytest.raises(chat_service.SanitizedProviderStreamError):
        await _run_non_stream_content_test(
            monkeypatch,
            llm_response=llm_response,
            moderation=_NoModeration(),
            should_persist=True,
            save_calls=save_calls,
        )

    assert save_calls == []


@pytest.mark.asyncio
async def test_execute_non_stream_call_redacts_list_content(monkeypatch):
    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)

    def llm_call_func():
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "secret"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,AAA"},
                            },
                        ],
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    async def save_message_fn(*_args, **_kwargs):
        return None

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )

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
        request=request,
        metrics=_DummyMetrics(),
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=False,
        final_conversation_id="conv-123",
        character_card_for_context={"name": "Test"},
        chat_db=None,
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=llm_call_func,
        refresh_provider_params=lambda *_args, **_kwargs: None,
        moderation_getter=lambda: _RedactingModeration(),
    )

    content = response["choices"][0]["message"]["content"]
    assert isinstance(content, list)
    assert content[0]["text"].startswith("REDACTED:")
    assert content[1]["type"] == "image_url"


@pytest.mark.asyncio
async def test_execute_non_stream_call_normalizes_gemini_usage_for_logging(monkeypatch):
    logged_usage: dict[str, object] = {}

    async def fake_log_llm_usage(**kwargs):
        logged_usage.update(kwargs)

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)

    def llm_call_func():
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "promptTokenCount": 80,
                "candidatesTokenCount": 30,
                "totalTokenCount": 115,
                "cachedContentTokenCount": 50,
                "thoughtsTokenCount": 5,
            },
        }

    async def save_message_fn(*_args, **_kwargs):
        return None

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )
    metrics = _CapturingMetrics()

    await execute_non_stream_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "google",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gemini-2.5-pro",
            "streaming": False,
        },
        selected_provider="google",
        provider="google",
        model="gemini-2.5-pro",
        request_json="{}",
        request=request,
        metrics=metrics,
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=False,
        final_conversation_id="conv-123",
        character_card_for_context={"name": "Test"},
        chat_db=None,
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=llm_call_func,
        refresh_provider_params=lambda *_args, **_kwargs: None,
        moderation_getter=lambda: _RedactingModeration(),
    )

    assert logged_usage["prompt_tokens"] == 80
    # candidatesTokenCount 30 + thoughtsTokenCount 5: thinking tokens are billed as output (TASK-13952).
    assert logged_usage["completion_tokens"] == 35
    assert logged_usage["total_tokens"] == 115
    assert logged_usage["usage_metadata"] == {
        "promptTokenCount": 80,
        "candidatesTokenCount": 30,
        "totalTokenCount": 115,
        "cachedContentTokenCount": 50,
        "thoughtsTokenCount": 5,
    }
    assert logged_usage["estimate_source"] == "provider_usage"
    assert logged_usage["choice_count"] == 1
    assert metrics.tokens["prompt_tokens"] == 80
    assert metrics.tokens["completion_tokens"] == 35


@pytest.mark.asyncio
async def test_execute_non_stream_call_records_the_service_tier_the_response_reports(monkeypatch):
    """OpenAI reports service_tier beside usage; the usage record carries it so the tier is costed (TASK-13936)."""
    logged_usage: dict[str, object] = {}

    async def fake_log_llm_usage(**kwargs):
        logged_usage.update(kwargs)

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    usage = {"prompt_tokens": 80, "completion_tokens": 30, "total_tokens": 110}
    reply = {
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "service_tier": "priority",
        "usage": usage,
    }

    async def save_message_fn(*_args, **_kwargs):
        return None

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )

    await execute_non_stream_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "openai",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-5-mini",
            "streaming": False,
        },
        selected_provider="openai",
        provider="openai",
        model="gpt-5-mini",
        request_json="{}",
        request=request,
        metrics=_CapturingMetrics(),
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=False,
        final_conversation_id="conv-123",
        character_card_for_context={"name": "Test"},
        chat_db=None,
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=lambda: reply,
        refresh_provider_params=lambda *_args, **_kwargs: None,
        moderation_getter=lambda: _RedactingModeration(),
    )

    assert logged_usage["usage_metadata"] == {**usage, "service_tier": "priority"}
    assert "service_tier" not in usage


@pytest.mark.asyncio
async def test_execute_non_stream_call_rejects_invalid_structured_output_before_persist(
    monkeypatch: pytest.MonkeyPatch,
):
    sentinel = "raw-model-schema-secret-/srv/provider"

    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(
        chat_service,
        "validate_structured_response",
        lambda **_kwargs: (_ for _ in ()).throw(
            StructuredGenerationSchemaError(sentinel)
        ),
    )

    save_calls: list[dict[str, object]] = []

    def llm_call_func():
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": sentinel},
                    "finish_reason": "stop",
                }
            ]
        }

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_calls.append(payload)
        return "message-1"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )

    with pytest.raises(HTTPException) as exc_info:
        await execute_non_stream_call(
            current_loop=asyncio.get_running_loop(),
            cleaned_args={
                "api_endpoint": "openai",
                "api_key": "test-key",
                "messages_payload": [{"role": "user", "content": "hi"}],
                "model": "gpt-4o-mini",
                "streaming": False,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer_schema",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                        },
                    },
                },
            },
            selected_provider="openai",
            provider="openai",
            model="gpt-4o-mini",
            request_json="{}",
            request=request,
            metrics=_DummyMetrics(),
            provider_manager=None,
            templated_llm_payload=[{"role": "user", "content": "hi"}],
            should_persist=True,
            final_conversation_id="conv-structured-invalid",
            character_card_for_context={"name": "Test"},
            chat_db=None,
            save_message_fn=save_message_fn,
            audit_service=None,
            audit_context=None,
            client_id="client",
            queue_execution_enabled=False,
            enable_provider_fallback=False,
            llm_call_func=llm_call_func,
            refresh_provider_params=lambda *_args, **_kwargs: None,
            moderation_getter=lambda: _RedactingModeration(),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "code": "structured_output_schema_error",
        "message": "Model output did not match the requested JSON schema.",
    }
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert sentinel not in repr(exc_info.value)
    assert save_calls == []


@pytest.mark.asyncio
async def test_execute_non_stream_call_rejects_invalid_structured_raw_string_before_persist(
    monkeypatch: pytest.MonkeyPatch,
):
    save_calls: list[dict[str, object]] = []
    monkeypatch.setattr(chat_service, "should_force_normalize_string_responses", lambda: False)

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_schema",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    }

    with pytest.raises(HTTPException) as exc_info:
        await _run_non_stream_content_test(
            monkeypatch,
            llm_response='{"answer":123}',
            moderation=_NoModeration(),
            should_persist=True,
            response_format=response_format,
            save_calls=save_calls,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "code": "structured_output_schema_error",
        "message": "Model output did not match the requested JSON schema.",
    }
    assert save_calls == []


@pytest.mark.asyncio
async def test_execute_non_stream_call_preserves_single_choice_structured_metadata_shape(monkeypatch):
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_schema",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    }

    response, _save_calls, _logged_usage = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={
            "choices": [
                {
                    "message": {"role": "assistant", "content": '{"answer":"ok"}'},
                    "finish_reason": "stop",
                },
            ]
        },
        moderation=_NoModeration(),
        response_format=response_format,
    )

    metadata = response["tldw_structured"]
    assert metadata["validated"] is True
    assert metadata["validated_payload"] == {"answer": "ok"}
    assert "mode_used" in metadata
    assert "fallback_used" in metadata
    assert "choice_index" not in metadata
    assert "choices" not in metadata


@pytest.mark.asyncio
async def test_execute_non_stream_call_redacts_all_returned_choices(monkeypatch):
    response, _save_calls, _logged_usage = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={
            "choices": [
                {"message": {"role": "assistant", "content": "first secret"}, "finish_reason": "stop"},
                {"message": {"role": "assistant", "content": "second secret"}, "finish_reason": "stop"},
            ]
        },
        moderation=_RedactingModeration(),
    )

    assert response["choices"][0]["message"]["content"] == "REDACTED:first secret"
    assert response["choices"][1]["message"]["content"] == "REDACTED:second secret"


@pytest.mark.asyncio
async def test_execute_non_stream_call_persists_first_choice_only(monkeypatch):
    response, save_calls, _logged_usage = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={
            "choices": [
                {"message": {"role": "assistant", "content": "persist me"}, "finish_reason": "stop"},
                {"message": {"role": "assistant", "content": "return only"}, "finish_reason": "stop"},
            ]
        },
        moderation=_NoModeration(),
        should_persist=True,
    )

    assert len(response["choices"]) == 2
    assert len(save_calls) == 1
    assert save_calls[0]["content"] == "persist me"


@pytest.mark.asyncio
async def test_execute_non_stream_call_persists_first_choice_function_call_only(monkeypatch):
    response, save_calls, _logged_usage = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "function_call": {"name": "first_lookup", "arguments": "{}"},
                    },
                    "finish_reason": "function_call",
                },
                {
                    "message": {
                        "role": "assistant",
                        "function_call": {"name": "second_lookup", "arguments": "{}"},
                    },
                    "finish_reason": "function_call",
                },
            ]
        },
        moderation=_NoModeration(),
        should_persist=True,
    )

    assert len(response["choices"]) == 2
    assert len(save_calls) == 1
    assert save_calls[0]["function_call"] == {"name": "first_lookup", "arguments": "{}"}


def test_response_processor_redacts_object_style_content_part():
    text_part = _ObjectTextPart("secret")
    content = apply_redaction_to_content(
        [text_part],
        lambda text: f"REDACTED:{text}",
    )

    assert content[0].text == "REDACTED:secret"
    assert text_part.text == "secret"
    assert text_part.model_copy_updates == [{"text": "REDACTED:secret"}]


def test_response_processor_redacts_dict_content_text():
    original_content = {"type": "text", "text": "secret"}
    content = apply_redaction_to_content(
        original_content,
        lambda text: f"REDACTED:{text}",
    )

    assert content == {"type": "text", "text": "REDACTED:secret"}
    assert original_content == {"type": "text", "text": "secret"}


@pytest.mark.asyncio
async def test_execute_non_stream_call_blocks_when_later_choice_violates(monkeypatch):
    save_calls: list[dict[str, object]] = []

    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_calls.append(payload)
        return "message-1"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=None, api_key_id=None),
    )

    with pytest.raises(HTTPException) as exc_info:
        await execute_non_stream_call(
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
            request=request,
            metrics=_DummyMetrics(),
            provider_manager=None,
            templated_llm_payload=[{"role": "user", "content": "hi"}],
            should_persist=True,
            final_conversation_id="conv-block-later-choice",
            character_card_for_context={"name": "Test"},
            chat_db=None,
            save_message_fn=save_message_fn,
            audit_service=None,
            audit_context=None,
            client_id="client",
            queue_execution_enabled=False,
            enable_provider_fallback=False,
            llm_call_func=lambda: {
                "choices": [
                    {"message": {"role": "assistant", "content": "safe"}, "finish_reason": "stop"},
                    {"message": {"role": "assistant", "content": "unsafe-token"}, "finish_reason": "stop"},
                ]
            },
            refresh_provider_params=lambda *_args, **_kwargs: None,
            moderation_getter=lambda: _KeywordModeration(keyword="unsafe-token", action="block"),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Output violates moderation policy"
    assert save_calls == []


@pytest.mark.asyncio
async def test_execute_non_stream_call_validates_all_structured_choices_before_persist(monkeypatch):
    save_calls: list[dict[str, object]] = []
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_schema",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    }

    with pytest.raises(HTTPException) as exc_info:
        await _run_non_stream_content_test(
            monkeypatch,
            llm_response={
                "choices": [
                    {"message": {"role": "assistant", "content": '{"answer":"ok"}'}, "finish_reason": "stop"},
                    {"message": {"role": "assistant", "content": '{"answer":123}'}, "finish_reason": "stop"},
                ]
            },
            moderation=_NoModeration(),
            should_persist=True,
            response_format=response_format,
            save_calls=save_calls,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "code": "structured_output_schema_error",
        "message": "Model output did not match the requested JSON schema.",
    }
    assert save_calls == []


@pytest.mark.asyncio
async def test_execute_non_stream_call_missing_usage_estimates_all_returned_choices(monkeypatch):
    metrics = _CapturingMetrics()
    response, _save_calls, logged_usage = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={
            "choices": [
                {"message": {"role": "assistant", "content": "abcd"}, "finish_reason": "stop"},
                {"message": {"role": "assistant", "content": "abcdefgh"}, "finish_reason": "stop"},
            ]
        },
        moderation=_NoModeration(),
        metrics=metrics,
    )

    assert len(response["choices"]) == 2
    assert logged_usage["completion_tokens"] == 3
    assert logged_usage["total_tokens"] == logged_usage["prompt_tokens"] + 3
    assert logged_usage["estimate_source"] == "missing_usage"



@pytest.mark.asyncio
@pytest.mark.parametrize("tool_turn", [False, True])
async def test_saved_moonshot_reply_replays_verbatim_to_moonshot_only(monkeypatch, tool_turn):
    from tldw_Server_API.app.core.Chat.persistence_service import assistant_generation_extra
    from tldw_Server_API.app.core.LLM_Calls.gateway import _build_adapter_request_from_chat_args

    reason = "  Plan <tool> & preserve this\n"
    assistant: dict[str, object] = {"role": "assistant", "content": "Answer", "reasoning_content": reason}
    if tool_turn:
        assistant["tool_calls"] = [
            {"id": "lookup_0", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ]
    _, saved, _ = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={"choices": [
            {"message": assistant, "finish_reason": "tool_calls" if tool_turn else "stop"}
        ]},
        moderation=_NoModeration(),
        should_persist=True,
        provider="moonshot",
        model="kimi-k3.1-pro",
    )
    extra = assistant_generation_extra(saved[0])
    assert extra["moonshot_reasoning_content"] == reason
    projection = [{
        "id": "reply",
        "message": saved[0]["content"],
        "images": [],
        "_message_version": 1,
        "extra_metadata": extra,
        "tool_calls": saved[0].get("tool_calls"),
    }]
    snapshot = SimpleNamespace(nodes=[{"id": "reply", "role": "assistant"}])
    history = chat_service._format_selected_history_messages(snapshot, projection, {})
    for provider, model, scoped, expected in (
        ("openai", "gpt-4o-mini", {}, None),
        ("moonshot", "kimi-k3.1-pro", {}, reason),
        ("moonshot", "kimi-k3.1-pro", {"moonshot_api": {"api_base_url": "https://example.com/v1"}}, None),
    ):
        _, request, _ = _build_adapter_request_from_chat_args({
            "api_endpoint": provider, "model": model, "messages_payload": history, "app_config": scoped,
        })
        message = request["messages"][0]
        assert message["content"] == "Answer"
        assert "moonshot_reasoning_content" not in message
        assert message.get("reasoning_content") == expected



@pytest.mark.asyncio
async def test_redacted_moonshot_reasoning_is_not_saved(monkeypatch):
    from tldw_Server_API.app.core.Chat.persistence_service import assistant_generation_extra

    class ModerateReasoning(_RedactingModeration):
        def evaluate_action_with_match(self, text, *_args, **_kwargs):
            action = "redact" if "secret" in text else "pass"
            return (action, None, None, None, None)

    _, saved, _ = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={"choices": [{
            "message": {"role": "assistant", "content": "Answer", "reasoning_content": "Private secret"},
            "finish_reason": "stop",
        }]},
        moderation=ModerateReasoning(),
        should_persist=True,
        provider="moonshot",
        model="kimi-k3.1-pro",
    )
    assert saved[0]["content"] == "Answer"
    assert "moonshot_reasoning_content" not in assistant_generation_extra(saved[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["policy_error", "custom_endpoint"])
async def test_unapproved_moonshot_reasoning_is_not_saved(monkeypatch, scenario):
    from tldw_Server_API.app.core.Chat.persistence_service import assistant_generation_extra

    class ReasoningPolicy(_RedactingModeration):
        def evaluate_action_with_match(self, text, *_args):
            if text == "Private reasoning" and scenario == "policy_error":
                raise RuntimeError("moderation unavailable")
            return ("pass", None, None, None, None)

    config: dict[str, dict[str, str]] = {"moonshot_api": {}}
    if scenario == "custom_endpoint":
        config["moonshot_api"]["api_base_url"] = "https://example.com/v1"
    _, saved, _ = await _run_non_stream_content_test(
        monkeypatch,
        llm_response={"choices": [{
            "message": {"role": "assistant", "content": "Answer", "reasoning_content": "Private reasoning"},
            "finish_reason": "stop",
        }]},
        moderation=ReasoningPolicy(),
        should_persist=True,
        provider="moonshot",
        model="kimi-k3.1-pro",
        app_config=config,
    )
    assert saved[0]["content"] == "Answer"
    assert "moonshot_reasoning_content" not in assistant_generation_extra(saved[0])


@pytest.mark.parametrize("literal_close", ["</reason>", "</think>"])
def test_selected_history_omits_ambiguous_legacy_thinking(literal_close):
    snapshot = SimpleNamespace(nodes=[{"id": "reply", "role": "assistant"}])
    rows = [{
        "id": "reply",
        "message": f"<think>Trace {literal_close} private text</think>Answer",
        "images": [],
        "_message_version": 1,
        "extra_metadata": {},
    }]
    assert chat_service._format_selected_history_messages(snapshot, rows, {})[0]["content"] == "Answer"


def test_selected_prompt_ignores_non_object_metadata():
    instruction = {"role": "system", "content": "current"}
    request = SimpleNamespace(messages=[instruction], tldw_history_selection_v1={}, metadata="example")
    system, _ = chat_service.apply_prompt_templating(
        request, {}, [{"role": "system", "content": "saved"}, instruction],
    )
    assert system == "saved\n\ncurrent"


@pytest.mark.parametrize("current", [[], ["current one", "current two"]])
@pytest.mark.parametrize("action", ["send", "retry", "regenerate", "continue"])
def test_selected_system_rows_reach_prompt_once(current, action):
    instructions = [{"role": "system", "content": text} for text in current]
    request = SimpleNamespace(
        messages=instructions, tldw_history_selection_v1={} if action != "retry" else None,
        tldw_history_server_existing_input_v1={} if action == "retry" else None,
        metadata={f"tldw_{action}_from_message_id": "reply"} if action in {"continue", "regenerate"} else {},
    )
    question = {"role": "user", "content": "question"}
    payload = [{"role": "system", "content": text} for text in ("first", "second")] + [question]
    if action in {"send", "retry"}:
        payload.extend(instructions)
    system, messages = chat_service.apply_prompt_templating(request, {}, payload)
    assert system == "\n\n".join(["first", "second", *current])
    assert messages == [{"role": "user", "content": [{"type": "text", "text": "question"}]}]


def test_selected_history_keeps_saved_system_and_question_without_diagnostic_answer():
    snapshot = SimpleNamespace(nodes=[
        {"id": "s", "role": "system"},
        {"id": "q", "role": "user"},
        {"id": "a", "role": "assistant"},
    ])
    diagnostic = '__tldw_error__:{"summary":"Failed","hint":"Retry"}'
    rows = [
        {"id": "s", "message": "Saved instructions", "images": [], "_message_version": 1},
        {"id": "q", "message": "What happened?", "images": [], "_message_version": 1},
        {"id": "a", "message": diagnostic, "images": [], "_message_version": 1},
    ]

    assert chat_service._format_selected_history_messages(snapshot, rows, {}) == [
        {"role": "system", "content": "Saved instructions"},
        {"role": "user", "content": "What happened?"},
    ]


@pytest.mark.parametrize(("role", "text"), [
    ("user", '__tldw_error__:{"summary":"Failed","hint":"Retry"}'),
    ("system", '__tldw_error__:{"summary":"Failed","hint":"Retry"}'),
    ("assistant", '__tldw_error__:{"summary":"Not a diagnostic"}'),
])
def test_selected_history_preserves_literal_error_like_text(role, text):
    snapshot = SimpleNamespace(nodes=[{"id": "m", "role": role}])
    rows = [{"id": "m", "message": text, "images": [], "_message_version": 1}]
    assert chat_service._format_selected_history_messages(snapshot, rows, {}) == [
        {"role": role, "content": text},
    ]


def test_selected_history_keeps_tool_placeholders_and_rejects_invalid_ones():
    snapshot = SimpleNamespace(nodes=[{"id": "a", "role": "assistant"}, {"id": "t", "role": "tool"}])
    calls = [{"id": "call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
    rows = [
        {"id": "a", "message": "[tool_calls]", "images": [], "_message_version": 1,
         "tool_calls": calls, "extra_metadata": {"content_placeholder_reason": "tool_calls"}},
        {"id": "t", "message": "[empty tool result]", "images": [], "_message_version": 1,
         "extra_metadata": {"sender_role": "tool", "tool_call_id": "call",
                            "content_placeholder_reason": "empty_tool_result"}},
    ]
    assert chat_service._format_selected_history_messages(snapshot, rows, {}) == [
        {"role": "assistant", "content": None, "tool_calls": calls},
        {"role": "tool", "content": "", "tool_call_id": "call"},
    ]

    rows[0].pop("tool_calls")
    with pytest.raises(chat_service.HistorySelectionError, match="unsupported_history_context_content_placeholder"):
        chat_service._format_selected_history_messages(snapshot, rows, {})
