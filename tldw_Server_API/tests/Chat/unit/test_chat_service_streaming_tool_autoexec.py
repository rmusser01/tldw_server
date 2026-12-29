from __future__ import annotations

import asyncio
import contextlib
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from starlette.responses import StreamingResponse

import tldw_Server_API.app.core.Chat.request_queue as _request_queue
import tldw_Server_API.app.core.Chat.tool_auto_exec as _tool_auto_exec
import tldw_Server_API.app.core.LLM_Calls.gateway as _gateway
import tldw_Server_API.app.core.Monitoring.topic_monitoring_service as _topic_monitoring_service
import tldw_Server_API.app.core.Usage.llm_call_context as _llm_call_context
import tldw_Server_API.app.core.Usage.usage_tracker as _usage_tracker
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.chat_service import execute_streaming_call
from tldw_Server_API.app.core.Chat.tool_auto_exec import (
    ToolExecutionBatchResult,
    ToolExecutionRecord,
)
from tldw_Server_API.app.core.exception_types import ModerationExecutionError
from tldw_Server_API.app.core.Usage import usage_tracker
from tldw_Server_API.app.core.Usage.llm_accounting import drain_accounting
from tldw_Server_API.app.core.Usage.pricing_catalog import reset_pricing_catalog


class _DummyStreamTracker:
    def add_heartbeat(self):
        return None

    def add_chunk(self):
        return None


class _DummyMetrics:
    def track_llm_call(self, *_args, **_kwargs):
        return None

    def track_run_first_rollout(self, *_args, **_kwargs):
        return None

    def track_run_first_first_tool(self, *_args, **_kwargs):
        return None

    def track_run_first_fallback_after_run(self, *_args, **_kwargs):
        return None

    def track_run_first_completion_proxy(self, *_args, **_kwargs):
        return None

    def track_provider_fallback_success(self, *_args, **_kwargs):
        return None

    def track_rate_limit(self, *_args, **_kwargs):
        return None

    def track_moderation_output(self, *_args, **_kwargs):
        return None

    def track_moderation_stream_block(self, *_args, **_kwargs):
        return None

    @asynccontextmanager
    async def track_streaming(self, *_args, **_kwargs):
        yield _DummyStreamTracker()


class _NoModeration:
    class _Policy:
        enabled = False
        output_enabled = False

    def get_effective_policy(self, *_args, **_kwargs):
        return self._Policy()

    def evaluate_action(self, *_args, **_kwargs):
        return None

    def check_text(self, *_args, **_kwargs):
        return (False, None)

    def redact_text(self, text, *_args, **_kwargs):
        return text


def _tool_call_stream() -> Any:
    def _stream() -> Any:
        tool_delta = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "notes.search",
                                    "arguments": "{}",
                                },
                            }
                        ]
                    }
                }
            ]
        }
        yield f"data: {json.dumps(tool_delta)}\n\n"
        yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield "data: [DONE]\n\n"

    return _stream()


def _run_then_notes_stream(second_id: str | None = "c2") -> Any:
    def _stream() -> Any:
        tool_delta = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "run",
                                    "arguments": "{\"command\":\"ls\"}",
                                },
                            },
                            {
                                "index": 1,
                                "id": second_id,
                                "type": "function",
                                "function": {
                                    "name": "notes.search",
                                    "arguments": "{\"query\":\"todo\"}",
                                },
                            },
                        ]
                    }
                }
            ]
        }
        yield f"data: {json.dumps(tool_delta)}\n\n"
        yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
        yield "data: [DONE]\n\n"

    return _stream()


def _content_stream() -> Any:
    def _stream() -> Any:
        yield 'data: {"choices": [{"delta": {"content": "hello"}}]}\n\n'
        yield "data: [DONE]\n\n"

    return _stream()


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


def _json_payload_chunks(chunks: list[str]) -> list[tuple[int, dict[str, Any]]]:
    payloads = []
    for chunk_idx, chunk in enumerate(chunks):
        for line in chunk.splitlines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if not raw or raw == "[DONE]":
                continue
            payload = None
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                payloads.append((chunk_idx, payload))
    return payloads


async def _run_execute_streaming_call(
    *,
    llm_call_func,
    save_message_fn,
    cleaned_args_overrides: dict[str, Any] | None = None,
    metrics: Any | None = None,
    provider_manager: Any | None = None,
    selected_provider: str = "openai",
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    should_persist: bool = True,
    queue_execution_enabled: bool = False,
    enable_provider_fallback: bool = False,
    refresh_provider_params=None,
    rg_commit_cb=None,
    rg_refund_cb=None,
    moderation_getter=_NoModeration,
    native_persistence=None,
    self_monitoring_service=None,
    forward_usage_chunk=False,
) -> StreamingResponse:
    cleaned_args = {
        "api_endpoint": selected_provider,
        "api_key": "test-key",
        "messages_payload": [{"role": "user", "content": "hi"}],
        "model": model,
        "streaming": True,
    }
    if cleaned_args_overrides:
        cleaned_args.update(cleaned_args_overrides)

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=10, api_key_id=None, team_ids=None, org_ids=None),
    )

    return await execute_streaming_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args=cleaned_args,
        selected_provider=selected_provider,
        provider=provider,
        model=model,
        request_json="{}",
        request=request,
        metrics=metrics or _DummyMetrics(),
        provider_manager=provider_manager,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=should_persist,
        final_conversation_id="conv-stream-guard",
        character_card_for_context={"name": "Test"},
        chat_db=SimpleNamespace(),
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client-stream-guard",
        queue_execution_enabled=queue_execution_enabled,
        enable_provider_fallback=enable_provider_fallback,
        llm_call_func=llm_call_func,
        refresh_provider_params=refresh_provider_params or (lambda *_args, **_kwargs: ({}, None)),
        moderation_getter=moderation_getter,
        native_persistence=native_persistence,
        self_monitoring_service=self_monitoring_service,
        rg_commit_cb=rg_commit_cb,
        rg_refund_cb=rg_refund_cb,
        forward_usage_chunk=forward_usage_chunk,
    )


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("branch", ["http_error", "provider_error", "fallback_guard", "unified", "legacy"])
async def test_all_chat_sse_responses_disable_proxy_transformation(monkeypatch, branch):
    monkeypatch.setenv("STREAMS_UNIFIED", "1" if branch == "unified" else "0")
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: branch == "fallback_guard")

    async def save_message_fn(*_args, **_kwargs):
        return "saved-reply"

    def stream_factory():
        if branch == "http_error":
            raise HTTPException(429, "Rate limited")
        if branch in {"provider_error", "fallback_guard"}:
            error = chat_service.ChatAPIError("Provider unavailable")
            error.upstream_dispatched = False
            error.output_emitted = False
            error.allow_non_stream_fallback = True
            raise error
        return _content_stream()

    response = await _run_execute_streaming_call(
        llm_call_func=stream_factory,
        save_message_fn=save_message_fn,
        provider_manager=_ProviderManagerStub("openai") if branch == "fallback_guard" else None,
        enable_provider_fallback=branch == "fallback_guard",
        refresh_provider_params=lambda _: ({
            "api_endpoint": "openai", "model": "gpt-4o-mini", "messages_payload": [],
            "n": 2, "tools": [{"type": "function", "function": {"name": "notes.search", "parameters": {}}}],
        }, "gpt-4o-mini"),
    )
    try:
        assert response.headers["cache-control"] == "no-cache, no-transform"
        assert response.headers["x-accel-buffering"] == "no"
        assert response.media_type == "text/event-stream"
    finally:
        await response.body_iterator.aclose()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_tool_autoexec_rejects_multi_choice_before_provider_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_called = False

    def llm_call_func():
        nonlocal provider_called
        provider_called = True
        return _content_stream()

    async def save_message_fn(*_args, **_kwargs):
        return "message-1"

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)

    response = await _run_execute_streaming_call(
        llm_call_func=llm_call_func,
        save_message_fn=save_message_fn,
        cleaned_args_overrides={
            "n": 2,
            "tool_choice": "auto",
            "tools": [{"type": "function", "function": {"name": "notes.search", "parameters": {}}}],
        },
    )
    chunks = await _collect_sse_chunks(response)

    assert provider_called is False
    assert "unsupported_multi_choice_tool_autoexec" in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_tool_autoexec_rejects_multi_choice_before_queue_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_called = False

    def llm_call_func():
        nonlocal provider_called
        provider_called = True
        return _content_stream()

    async def save_message_fn(*_args, **_kwargs):
        return "message-1"

    class _FakeActiveQueue:
        is_running = True

        def __init__(self) -> None:
            self.enqueued = False

        async def enqueue(self, *, processor, stream_channel, **_kwargs):
            self.enqueued = True
            processor()
            await stream_channel.put(None)
            fut = asyncio.Future()
            fut.set_result({"status": "ok"})
            return fut

    fake_queue = _FakeActiveQueue()

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(_request_queue, "get_request_queue", lambda: fake_queue)

    response = await _run_execute_streaming_call(
        llm_call_func=llm_call_func,
        save_message_fn=save_message_fn,
        queue_execution_enabled=True,
        cleaned_args_overrides={
            "n": 2,
            "tools": [{"type": "function", "function": {"name": "notes.search", "parameters": {}}}],
        },
    )
    chunks = await _collect_sse_chunks(response)

    assert fake_queue.enqueued is False
    assert provider_called is False
    assert "unsupported_multi_choice_tool_autoexec" in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_tool_autoexec_rejects_multi_choice_fallback_args_before_provider_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback_provider_called = False
    check_budget = Mock(wraps=chat_service._check_fallback_prompt_cost)
    monkeypatch.setattr(chat_service, "_check_fallback_prompt_cost", check_budget)

    def fake_fallback_call(**_kwargs):
        nonlocal fallback_provider_called
        fallback_provider_called = True
        return _content_stream()

    async def save_message_fn(*_args, **_kwargs):
        return "message-1"

    provider_manager = _ProviderManagerStub("anthropic")
    primary_error = chat_service.ChatAPIError("primary failed")
    primary_error.upstream_dispatched = False
    primary_error.output_emitted = False
    primary_error.allow_non_stream_fallback = True

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(_gateway, "perform_chat_api_call", fake_fallback_call)

    response = await _run_execute_streaming_call(
        llm_call_func=lambda: (_ for _ in ()).throw(primary_error),
        save_message_fn=save_message_fn,
        provider_manager=provider_manager,
        enable_provider_fallback=True,
        refresh_provider_params=lambda fallback_provider: (
            {
                "api_endpoint": fallback_provider,
                "api_key": "fallback-key",
                "messages_payload": [{"role": "user", "content": "hi"}],
                "model": "claude-3-7-sonnet",
                "streaming": True,
                "n": 2,
                "tools": [{"type": "function", "function": {"name": "notes.search", "parameters": {}}}],
            },
            "claude-3-7-sonnet",
        ),
    )
    chunks = await _collect_sse_chunks(response)

    assert fallback_provider_called is False
    check_budget.assert_called_once()
    assert provider_manager.failures == [("openai", "SanitizedProviderStreamError")]
    assert "unsupported_multi_choice_tool_autoexec" in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_tool_autoexec_rejects_multi_choice_queued_fallback_args_before_provider_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback_provider_called = False
    check_budget = Mock(wraps=chat_service._check_fallback_prompt_cost)
    monkeypatch.setattr(chat_service, "_check_fallback_prompt_cost", check_budget)

    def fake_fallback_call(**_kwargs):
        nonlocal fallback_provider_called
        fallback_provider_called = True
        return _content_stream()

    async def save_message_fn(*_args, **_kwargs):
        return "message-1"

    class _FakeActiveQueue:
        is_running = True

        async def enqueue(self, *, processor, stream_channel, **_kwargs):
            async def _run_processor():
                try:
                    result = await asyncio.get_running_loop().run_in_executor(None, processor)
                    if hasattr(result, "__aiter__"):
                        async for chunk in result:
                            await stream_channel.put(chunk)
                    else:
                        for chunk in result:
                            await stream_channel.put(chunk)
                except Exception as exc:  # noqa: BLE001 - mirrors the queue worker boundary
                    await stream_channel.put(f"data: {json.dumps({'error': {'message': str(exc)}})}\n\n")
                    await stream_channel.put("data: [DONE]\n\n")
                finally:
                    await stream_channel.put(None)

            asyncio.create_task(_run_processor())
            fut = asyncio.Future()
            fut.set_result({"status": "ok"})
            return fut

    provider_manager = _ProviderManagerStub("anthropic")
    primary_error = chat_service.ChatAPIError("primary failed")
    primary_error.upstream_dispatched = False
    primary_error.output_emitted = False
    primary_error.allow_non_stream_fallback = True

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(_gateway, "perform_chat_api_call", fake_fallback_call)
    monkeypatch.setattr(_request_queue, "get_request_queue", lambda: _FakeActiveQueue())

    response = await _run_execute_streaming_call(
        llm_call_func=lambda: (_ for _ in ()).throw(primary_error),
        save_message_fn=save_message_fn,
        provider_manager=provider_manager,
        queue_execution_enabled=True,
        enable_provider_fallback=True,
        refresh_provider_params=lambda fallback_provider: (
            {
                "api_endpoint": fallback_provider,
                "api_key": "fallback-key",
                "messages_payload": [{"role": "user", "content": "hi"}],
                "model": "claude-3-7-sonnet",
                "streaming": True,
                "n": 2,
                "tools": [{"type": "function", "function": {"name": "notes.search", "parameters": {}}}],
            },
            "claude-3-7-sonnet",
        ),
    )
    chunks = await _collect_sse_chunks(response)

    assert fallback_provider_called is False
    check_budget.assert_not_called()
    assert provider_manager.failures == [("openai", "SanitizedProviderStreamError")]
    assert "unsupported_multi_choice_tool_autoexec" in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_tool_autoexec_allows_multi_choice_without_request_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_called = False

    def llm_call_func():
        nonlocal provider_called
        provider_called = True
        return _content_stream()

    async def save_message_fn(*_args, **_kwargs):
        return "message-1"

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)

    response = await _run_execute_streaming_call(
        llm_call_func=llm_call_func,
        save_message_fn=save_message_fn,
        cleaned_args_overrides={"n": 2},
    )
    chunks = await _collect_sse_chunks(response)

    assert provider_called is True
    assert "unsupported_multi_choice_tool_autoexec" not in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_tool_autoexec_allows_multi_choice_tool_choice_without_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_called = False

    def llm_call_func():
        nonlocal provider_called
        provider_called = True
        return _content_stream()

    async def save_message_fn(*_args, **_kwargs):
        return "message-1"

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)

    response = await _run_execute_streaming_call(
        llm_call_func=llm_call_func,
        save_message_fn=save_message_fn,
        cleaned_args_overrides={"n": 2, "tool_choice": "auto"},
    )
    chunks = await _collect_sse_chunks(response)

    assert provider_called is True
    assert "unsupported_multi_choice_tool_autoexec" not in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("second_id", ["c1", None])
async def test_streaming_unpairable_call_ids_across_cap_skip_execution_and_history(
    monkeypatch: pytest.MonkeyPatch, second_id: str | None,
) -> None:
    monkeypatch.setattr(_usage_tracker, "log_llm_usage", AsyncMock())
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(chat_service, "get_chat_tool_allow_catalog", lambda: ["run", "notes.*"])
    execute = AsyncMock(return_value={"result": "done"})
    monkeypatch.setattr(_tool_auto_exec, "ToolExecutor", lambda: SimpleNamespace(execute=execute))
    save = AsyncMock(return_value="m-1")

    response = await _run_execute_streaming_call(
        llm_call_func=lambda: _run_then_notes_stream(second_id),
        save_message_fn=save,
        cleaned_args_overrides={"_chat_max_tool_calls": 1},
    )
    frames = _json_payload_chunks(await _collect_sse_chunks(response))
    results = next(data["tool_results"] for _, data in frames if "tool_results" in data)
    execute.assert_not_awaited()
    save.assert_not_awaited()
    assert [r["tool_call_id"] for r in results] == ["c1", second_id or "tool_call_2"]
    assert all(r["skipped"] and "unique" in r["error"] for r in results)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_capped_batch_reports_and_saves_skipped_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_usage_tracker, "log_llm_usage", AsyncMock())
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(chat_service, "get_chat_tool_allow_catalog", lambda: ["run", "notes.*"])
    execute = AsyncMock(return_value={"result": "done"})
    monkeypatch.setattr(_tool_auto_exec, "ToolExecutor", lambda: SimpleNamespace(execute=execute))
    saved = []

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        saved.append(payload)
        return f"m-{len(saved)}"

    response = await _run_execute_streaming_call(
        llm_call_func=_run_then_notes_stream,
        save_message_fn=save_message_fn,
        cleaned_args_overrides={"_chat_max_tool_calls": 1},
    )
    frames = _json_payload_chunks(await _collect_sse_chunks(response))
    results = next(data["tool_results"] for _, data in frames if "tool_results" in data)
    assert execute.await_count == 1
    assert [call["id"] for call in saved[0]["tool_calls"]] == ["c1", "c2"]
    assert [m["tool_call_id"] for m in saved[1:]] == ["c1", "c2"]
    assert json.loads(saved[2]["content"])["skipped"]
    assert [(r["tool_call_id"], r["skipped"]) for r in results] == [("c1", False), ("c2", True)]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_autoexec_enabled_persists_tool_messages_and_emits_tool_results_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(chat_service, "get_chat_max_tool_calls", lambda: 2)
    monkeypatch.setattr(chat_service, "get_chat_tool_timeout_ms", lambda: 4321)
    monkeypatch.setattr(chat_service, "get_chat_tool_allow_catalog", lambda: ["notes.*"])
    monkeypatch.setattr(chat_service, "should_attach_tool_idempotency", lambda: True)

    captured_kwargs: dict[str, Any] = {}

    async def fake_autoexec(**kwargs):
        captured_kwargs.update(kwargs)
        rec = ToolExecutionRecord(
            tool_call_id="c1",
            tool_name="notes.search",
            ok=True,
            result={"ok": True},
            module="notes",
            content='{"ok":true}',
        )
        return ToolExecutionBatchResult(
            requested_calls=1,
            processed_calls=1,
            execution_attempts=1,
            executed_calls=1,
            truncated=False,
            results=[rec],
        )

    monkeypatch.setattr(_tool_auto_exec, "execute_assistant_tool_calls", fake_autoexec)

    save_payloads: list[dict[str, Any]] = []

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_payloads.append(payload)
        return f"m-{len(save_payloads)}"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=7, api_key_id=None, team_ids=None, org_ids=None),
    )

    response = await execute_streaming_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "openai",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-4o-mini",
            "streaming": True,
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
        final_conversation_id="conv-stream-1",
        character_card_for_context={"name": "Test"},
        chat_db=SimpleNamespace(),
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client-1",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=_tool_call_stream,
        refresh_provider_params=lambda *_args, **_kwargs: ({}, None),
        moderation_getter=lambda: _NoModeration(),
        assistant_parent_message_id="anchor-stream-1",
        continuation_metadata={
            "applied": True,
            "mode": "branch",
            "from_message_id": "anchor-stream-1",
        },
    )

    assert isinstance(response, StreamingResponse)
    chunks = await _collect_sse_chunks(response)

    assert captured_kwargs["max_tool_calls"] == 2
    assert captured_kwargs["timeout_ms"] == 4321
    assert captured_kwargs["allow_catalog"] == ["notes.*"]
    assert captured_kwargs["attach_idempotency"] is True
    assert len(save_payloads) == 2
    assert save_payloads[0]["role"] == "assistant"
    assert save_payloads[0]["parent_message_id"] == "anchor-stream-1"
    assert save_payloads[1]["role"] == "tool"
    assert save_payloads[1]["tool_call_id"] == "c1"

    payload_chunks = _json_payload_chunks(chunks)
    finish_frames = [
        (i, item)
        for i, item in payload_chunks
        if item.get("choices") and item["choices"][0].get("finish_reason") is not None
    ]
    assert len(finish_frames) == 1
    upstream_finish_idx, upstream_finish_payload = finish_frames[0]
    assert upstream_finish_payload["choices"][0]["finish_reason"] == "tool_calls"

    tool_event_idx, payload = next(
        (i, item) for i, item in payload_chunks if "tool_results" in item
    )
    post_save_idx, post_save_payload = next(
        (i, item)
        for i, item in payload_chunks
        if item.get("object") == "chat.completion.chunk"
        and item.get("tldw_message_id") == "m-1"
    )
    assert post_save_payload["choices"][0]["finish_reason"] is None
    end_idx = next(i for i, item in payload_chunks if item.get("success") is True)
    done_idx = next(i for i, msg in enumerate(chunks) if "data: [DONE]" in msg)
    assert upstream_finish_idx < tool_event_idx < post_save_idx < end_idx < done_idx

    assert payload["tool_results"][0]["tool_call_id"] == "c1"
    assert payload["tldw_conversation_id"] == "conv-stream-1"
    assert payload["tldw_message_id"] == "m-1"
    assert payload["tldw_continuation"]["mode"] == "branch"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_autoexec_disabled_does_not_emit_tool_results_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: False)

    called = {"autoexec": 0}

    async def fake_autoexec(**_kwargs):
        called["autoexec"] += 1
        return ToolExecutionBatchResult(0, 0, 0, 0, False, [])

    monkeypatch.setattr(_tool_auto_exec, "execute_assistant_tool_calls", fake_autoexec)

    save_payloads: list[dict[str, Any]] = []

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_payloads.append(payload)
        return f"m-{len(save_payloads)}"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=8, api_key_id=None, team_ids=None, org_ids=None),
    )

    response = await execute_streaming_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "openai",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-4o-mini",
            "streaming": True,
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
        final_conversation_id="conv-stream-2",
        character_card_for_context={"name": "Test"},
        chat_db=SimpleNamespace(),
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client-2",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=_tool_call_stream,
        refresh_provider_params=lambda *_args, **_kwargs: ({}, None),
        moderation_getter=lambda: _NoModeration(),
    )

    assert isinstance(response, StreamingResponse)
    chunks = await _collect_sse_chunks(response)

    assert called["autoexec"] == 0
    assert len(save_payloads) == 1
    assert save_payloads[0]["role"] == "assistant"
    assert not any('"tool_results"' in msg for msg in chunks)


class _RunFirstMetrics(_DummyMetrics):
    def __init__(self) -> None:
        self.rollout_calls: list[dict[str, Any]] = []
        self.first_tool_calls: list[dict[str, Any]] = []
        self.fallback_calls: list[dict[str, Any]] = []
        self.completion_calls: list[dict[str, Any]] = []

    def track_run_first_rollout(self, **kwargs):
        self.rollout_calls.append(kwargs)

    def track_run_first_first_tool(self, **kwargs):
        self.first_tool_calls.append(kwargs)

    def track_run_first_fallback_after_run(self, **kwargs):
        self.fallback_calls.append(kwargs)

    def track_run_first_completion_proxy(self, **kwargs):
        self.completion_calls.append(kwargs)

class _ProviderManagerStub:
    def __init__(self, fallback_provider: str) -> None:
        self.fallback_provider = fallback_provider
        self.failures: list[tuple[str, str]] = []
        self.successes: list[tuple[str, float]] = []

    def record_failure(self, provider: str, error: Exception) -> None:
        self.failures.append((provider, type(error).__name__))

    def record_success(self, provider: str, latency: float) -> None:
        self.successes.append((provider, latency))

    def get_available_provider(self, *, exclude: list[str] | None = None) -> str | None:
        if exclude and self.fallback_provider in exclude:
            return None
        return self.fallback_provider
@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_autoexec_records_run_first_rollout_and_tool_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: False)
    monkeypatch.setattr(chat_service, "resolve_chat_run_first_rollout_mode", lambda raw_mode=None, default="off": "default_on")
    monkeypatch.setattr(
        chat_service,
        "resolve_chat_run_first_presentation_variant",
        lambda raw_variant=None, default="chat_phase2a_v1": "chat_phase2b_v1",
    )
    monkeypatch.setattr(
        chat_service,
        "resolve_chat_run_first_provider_allowlist",
        lambda raw_allowlist=None: ["openai:gpt-4o-mini"],
    )
    monkeypatch.setattr(chat_service, "get_chat_tool_allow_catalog", lambda: ["run", "notes.*"])

    run_tool = {
        "type": "function",
        "function": {
            "name": "run",
            "description": "Execute shell commands.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }
    notes_tool = {
        "type": "function",
        "function": {
            "name": "notes.search",
            "description": "Search notes for relevant passages.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    request_data = SimpleNamespace(
        model="gpt-4o-mini",
        stream=True,
        tools=[run_tool, notes_tool],
        tool_choice=None,
        temperature=0.2,
    )

    def _model_dump(*, exclude_none=True, exclude=None):
        payload = {
            "model": request_data.model,
            "stream": request_data.stream,
            "tools": request_data.tools,
            "temperature": request_data.temperature,
        }
        if exclude:
            payload = {k: v for k, v in payload.items() if k not in exclude}
        if exclude_none:
            payload = {k: v for k, v in payload.items() if v is not None}
        return payload

    request_data.model_dump = _model_dump  # type: ignore[attr-defined]

    cleaned_args = chat_service.build_call_params_from_request(
        request_data=request_data,
        target_api_provider="openai",
        provider_api_key="test-key",
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        final_system_message="Base system prompt.",
        app_config=None,
        grammar_record=None,
    )

    metrics = _RunFirstMetrics()
    save_payloads: list[dict[str, Any]] = []

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_payloads.append(payload)
        return f"m-{len(save_payloads)}"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=9, api_key_id=None, team_ids=None, org_ids=None),
    )
    response = await execute_streaming_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            **cleaned_args,
            "api_endpoint": "openai",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-4o-mini",
            "streaming": True,
        },
        selected_provider="openai",
        provider="openai",
        model="gpt-4o-mini",
        request_json="{}",
        request=request,
        metrics=metrics,
        provider_manager=None,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=True,
        final_conversation_id="conv-stream-run-first",
        character_card_for_context={"name": "Test"},
        chat_db=SimpleNamespace(),
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client-3",
        queue_execution_enabled=False,
        enable_provider_fallback=False,
        llm_call_func=_run_then_notes_stream,
        refresh_provider_params=lambda *_args, **_kwargs: ({}, None),
        moderation_getter=lambda: _NoModeration(),
    )

    assert isinstance(response, StreamingResponse)
    await _collect_sse_chunks(response)

    assert metrics.rollout_calls[0]["presentation_variant"] == "chat_phase2b_v1"
    assert metrics.rollout_calls[0]["cohort"] == "default_on"
    assert metrics.rollout_calls[0]["streaming"] is True
    assert metrics.rollout_calls[0]["eligible"] is True
    assert metrics.first_tool_calls[0]["first_tool"] == "run"
    assert metrics.fallback_calls[0]["fallback_tool"] == "notes.search"
    assert metrics.completion_calls[0]["outcome"] == "success"
    assert save_payloads[0]["role"] == "assistant"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_streaming_provider_fallback_refreshes_run_first_metric_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_log_llm_usage(**_kwargs):
        return None

    monkeypatch.setattr(_usage_tracker, "log_llm_usage", fake_log_llm_usage)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    monkeypatch.setattr(chat_service, "prepare_structured_response_request", lambda **_kwargs: None)
    monkeypatch.setattr(chat_service, "apply_structured_response_request", lambda **_kwargs: None)
    monkeypatch.setattr(_gateway, "perform_chat_api_call", lambda **_kwargs: _run_then_notes_stream())

    metrics = _RunFirstMetrics()
    provider_manager = _ProviderManagerStub("anthropic")
    save_payloads: list[dict[str, Any]] = []

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        save_payloads.append(payload)
        return f"m-{len(save_payloads)}"

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/api/v1/chat/completions"),
        headers={},
        state=SimpleNamespace(user_id=9, api_key_id=None, team_ids=None, org_ids=None),
    )
    primary_error = chat_service.ChatAPIError("primary failed")
    primary_error.upstream_dispatched = False
    primary_error.output_emitted = False
    primary_error.allow_non_stream_fallback = True

    response = await execute_streaming_call(
        current_loop=asyncio.get_running_loop(),
        cleaned_args={
            "api_endpoint": "openai",
            "api_key": "test-key",
            "messages_payload": [{"role": "user", "content": "hi"}],
            "model": "gpt-4o-mini",
            "streaming": True,
            "_chat_run_first_presentation_variant": "chat_phase2b_v1",
            "_chat_run_first_cohort": "default_on",
            "_chat_run_first_eligible": True,
            "_chat_effective_tool_names": ["run", "notes.search"],
        },
        selected_provider="openai",
        provider="openai",
        model="gpt-4o-mini",
        request_json="{}",
        request=request,
        metrics=metrics,
        provider_manager=provider_manager,
        templated_llm_payload=[{"role": "user", "content": "hi"}],
        should_persist=True,
        final_conversation_id="conv-stream-fallback",
        character_card_for_context={"name": "Test"},
        chat_db=SimpleNamespace(),
        save_message_fn=save_message_fn,
        audit_service=None,
        audit_context=None,
        client_id="client-4",
        queue_execution_enabled=False,
        enable_provider_fallback=True,
        llm_call_func=lambda: (_ for _ in ()).throw(primary_error),
        refresh_provider_params=lambda fallback_provider: (
            {
                "api_endpoint": fallback_provider,
                "api_key": "fallback-key",
                "messages_payload": [{"role": "user", "content": "hi"}],
                "model": "claude-3-7-sonnet",
                "streaming": True,
                "_chat_run_first_presentation_variant": "chat_phase2b_v1",
                "_chat_run_first_cohort": "out_of_cohort",
                "_chat_run_first_eligible": False,
                "_chat_run_first_ineligible_reason": "provider_not_in_rollout_allowlist",
                "_chat_effective_tool_names": ["run", "notes.search"],
            },
            "claude-3-7-sonnet",
        ),
        moderation_getter=lambda: _NoModeration(),
    )

    assert isinstance(response, StreamingResponse)
    await _collect_sse_chunks(response)

    assert len(metrics.rollout_calls) == 2
    assert metrics.rollout_calls[-1]["provider"] == "anthropic"
    assert metrics.rollout_calls[-1]["model"] == "claude-3-7-sonnet"
    assert metrics.rollout_calls[-1]["cohort"] == "out_of_cohort"
    assert metrics.completion_calls[0]["provider"] == "anthropic"
    assert metrics.completion_calls[0]["model"] == "claude-3-7-sonnet"
    assert metrics.completion_calls[0]["cohort"] == "out_of_cohort"


@pytest.mark.unit
def test_emit_chat_run_first_rollout_metrics_logs_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    metrics = SimpleNamespace(track_run_first_rollout=Mock(side_effect=RuntimeError("metrics down")))
    warning = Mock()
    monkeypatch.setattr(chat_service, "logger", SimpleNamespace(warning=warning))

    context = chat_service._emit_chat_run_first_rollout_metrics(
        metrics,
        cleaned_args={
            "_chat_run_first_presentation_variant": "chat_phase2b_v1",
            "_chat_run_first_cohort": "default_on",
            "_chat_run_first_eligible": True,
        },
        provider="openai",
        model="gpt-4o-mini",
        streaming=False,
    )

    assert context is not None
    assert context["cohort"] == "default_on"
    warning.assert_called_once()


@pytest.mark.unit
def test_emit_chat_run_first_rollout_metrics_propagates_unexpected_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = SimpleNamespace(track_run_first_rollout=Mock(side_effect=AssertionError("unexpected")))
    warning = Mock()
    monkeypatch.setattr(chat_service, "logger", SimpleNamespace(warning=warning))

    with pytest.raises(AssertionError, match="unexpected"):
        chat_service._emit_chat_run_first_rollout_metrics(
            metrics,
            cleaned_args={
                "_chat_run_first_presentation_variant": "chat_phase2b_v1",
                "_chat_run_first_cohort": "default_on",
                "_chat_run_first_eligible": True,
            },
            provider="openai",
            model="gpt-4o-mini",
            streaming=False,
        )

    warning.assert_not_called()
@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("unified, reject", [(False, False), (True, False), (False, True)])
async def test_chat_sse_forbids_proxy_compression(monkeypatch, unified, reject):
    """Proxies must forward each Chat frame while generation is still running."""
    monkeypatch.setenv("STREAMS_UNIFIED", "1" if unified else "0")
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: reject)

    async def save_message_fn(*_args, **_kwargs):
        return "message-stream-header"

    response = await _run_execute_streaming_call(
        llm_call_func=_content_stream,
        save_message_fn=save_message_fn,
        cleaned_args_overrides={
            "n": 2 if reject else 1,
            **(
                {"tools": [{"type": "function", "function": {"name": "notes.search", "parameters": {}}}]}
                if reject
                else {}
            ),
        },
    )
    try:
        assert "no-transform" in response.headers["cache-control"]  # nosec B101: Required SSE proxy behavior.
    finally:
        await _collect_sse_chunks(response)


# --- A streamed reply is recorded from the provider's usage chunk (TASK-13951) ---


@pytest.fixture
def stream_usage_rows(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The llm_usage_log rows the stream's real log_llm_usage inserts, costed by the shipped catalog."""
    rows: list[dict[str, Any]] = []

    class _Repo:
        """Stands in for AuthnzUsageRepo and keeps the inserted rows."""

        def __init__(self, _pool: Any) -> None:
            """No database."""

        async def insert_llm_usage_log(self, **kwargs: Any) -> None:
            """Record the row instead of writing it."""
            rows.append(kwargs)

    async def _none() -> None:
        """No pool and no daily ledger."""

    monkeypatch.delenv("PRICING_OVERRIDES", raising=False)
    monkeypatch.setenv("LLM_USAGE_ENABLED", "true")
    monkeypatch.setattr(usage_tracker, "get_db_pool", _none)
    monkeypatch.setattr(usage_tracker, "_get_tokens_daily_ledger", _none)
    monkeypatch.setattr(usage_tracker, "AuthnzUsageRepo", _Repo)
    monkeypatch.setattr(_topic_monitoring_service, "get_topic_monitoring_service", lambda: None)
    reset_pricing_catalog()
    yield rows
    reset_pricing_catalog()


def _reply_then(*frames: dict[str, Any]) -> Any:
    """A provider call that streams "hello world!", stops, then sends ``frames`` before DONE."""

    def _call() -> Any:
        def _stream() -> Any:
            yield 'data: {"choices": [{"delta": {"content": "hello world!"}}]}\n\n'
            yield 'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
            for frame in frames:
                yield f"data: {json.dumps(frame)}\n\n"
            yield "data: [DONE]\n\n"

        return _stream()

    return _call


async def _save_nothing(*_args: Any, **_kwargs: Any) -> str:
    return "message-1"


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "model", "usage_chunk", "tier", "total_cost", "forwarded"),
    [
        # OpenAI Fast, reported as priority: 2,000 uncached and 8,000 cached input tokens and 1,000 output tokens
        # at gpt-4o-mini's priority rates ($0.25, $0.125 and $1.00 per million).
        (
            "openai",
            "gpt-4o-mini",
            {
                "service_tier": "priority",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10_000,
                    "completion_tokens": 1_000,
                    "total_tokens": 11_000,
                    "prompt_tokens_details": {"cached_tokens": 8_000},
                },
            },
            "priority",
            (2_000 * 0.25 + 8_000 * 0.125 + 1_000 * 1.00) / 1_000_000,
            False,
        ),
        # OpenRouter reports the call's cost; an uncatalogued model is not costed at the unknown-model rate.
        # Its usage chunk carries one content-free choice, not empty choices (OpenRouter's streaming reference).
        (
            "openrouter",
            "acme/brand-new-model",
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "", "role": "assistant"},
                        "finish_reason": "stop",
                        "native_finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10_000, "completion_tokens": 1_000, "total_tokens": 11_000, "cost": 0.0042},
            },
            None,
            0.0042,
            True,
        ),
        # Gemini: the chunk GoogleAdapter.stream ends with (TASK-13952), 8,000 of 10,000 prompt tokens cached and
        # the thinking share inside completion_tokens, at gemini-2.5-flash's standard rates ($0.30, $0.03, $2.50
        # per million), then at its flex rates ($0.15, $0.03, $1.25) when usageMetadata.serviceTier says so.
        (
            "google",
            "gemini-2.5-flash",
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 10_000,
                    "completion_tokens": 1_000,
                    "total_tokens": 11_000,
                    "thoughtsTokenCount": 400,
                    "cachedContentTokenCount": 8_000,
                },
            },
            None,
            (2_000 * 0.30 + 8_000 * 0.03 + 1_000 * 2.50) / 1_000_000,
            False,
        ),
        (
            "google",
            "gemini-2.5-flash",
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 10_000,
                    "completion_tokens": 1_000,
                    "total_tokens": 11_000,
                    "thoughtsTokenCount": 400,
                    "cachedContentTokenCount": 8_000,
                    "service_tier": "flex",
                },
            },
            "flex",
            (2_000 * 0.15 + 8_000 * 0.03 + 1_000 * 1.25) / 1_000_000,
            False,
        ),
    ],
    ids=["openai-fast-cached", "openrouter-reported-cost", "gemini-cached-thinking", "gemini-flex"],
)
async def test_a_streamed_reply_is_recorded_from_the_usage_chunk_its_provider_sends(
    stream_usage_rows, provider, model, usage_chunk, tier, total_cost, forwarded
) -> None:
    """Its service tier, cache rate and reported cost apply, as for a reply that is not streamed (AC #1)."""
    committed: list[int] = []

    response = await _run_execute_streaming_call(
        llm_call_func=_reply_then(usage_chunk),
        save_message_fn=_save_nothing,
        selected_provider=provider,
        provider=provider,
        model=model,
        rg_commit_cb=committed.append,
    )
    chunks = await _collect_sse_chunks(response)

    await drain_accounting()
    (row,) = stream_usage_rows
    assert row["estimate_source"] == "provider_usage"
    assert row["estimated"] is False
    assert (row["prompt_tokens"], row["completion_tokens"]) == (10_000, 1_000)
    assert row["total_cost_usd"] == pytest.approx(total_cost)
    assert json.loads(row["raw_usage_metadata_json"]).get("service_tier") == tier
    assert committed == [11_000]
    # This client did not ask for usage: OpenAI's empty-choices chunk is not forwarded, and OpenRouter's,
    # which carries a choice, reaches it as today (Decision 2).
    assert [payload["usage"] for _, payload in _json_payload_chunks(chunks) if payload.get("usage")] == (
        [usage_chunk["usage"]] if forwarded else []
    )


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    "frames",
    [
        (),
        ({"choices": [], "usage": None},),
        ({"choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}},),
    ],
    ids=["no-usage-chunk", "null-usage", "zero-usage"],
)
async def test_a_streamed_reply_without_usage_is_recorded_from_the_estimate(stream_usage_rows, frames) -> None:
    """No usable usage chunk: the row is the stream estimate, as before (AC #2)."""
    committed: list[int] = []

    response = await _run_execute_streaming_call(
        llm_call_func=_reply_then(*frames),
        save_message_fn=_save_nothing,
        rg_commit_cb=committed.append,
    )
    await _collect_sse_chunks(response)

    await drain_accounting()
    (row,) = stream_usage_rows
    assert row["estimate_source"] == "stream_estimate"
    assert row["estimated"] is True
    assert row["completion_tokens"] == len("hello world!") // 4
    assert row["raw_usage_metadata_json"] is None
    assert committed == [row["total_tokens"]]


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    ("usage", "expected_tokens"),
    [
        ({"prompt_tokens": 50}, (50, len("hello world!") // 4)),
        (
            {"completion_tokens": 7},
            (chat_service._estimate_tokens_from_messages([{"role": "user", "content": "hi"}]), 7),
        ),
    ],
    ids=["prompt-only", "completion-only"],
)
async def test_a_usage_block_without_completion_tokens_counts_the_reply_from_the_estimate(
    stream_usage_rows, usage, expected_tokens
) -> None:
    """A block that counts one side takes the other from the estimate, so neither counts as nothing (TASK-13951)."""
    committed: list[int] = []

    response = await _run_execute_streaming_call(
        llm_call_func=_reply_then({"choices": [], "usage": usage}),
        save_message_fn=_save_nothing,
        rg_commit_cb=committed.append,
    )
    await _collect_sse_chunks(response)

    await drain_accounting()
    (row,) = stream_usage_rows
    assert (row["prompt_tokens"], row["completion_tokens"]) == expected_tokens
    assert row["estimated"] is True
    assert committed == [row["total_tokens"]]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_streamed_tool_call_reply_is_recorded_once_from_its_usage_chunk(
    monkeypatch: pytest.MonkeyPatch, stream_usage_rows
) -> None:
    """Auto-executed tools add no row of their own; the reply's usage chunk is recorded (TASK-13951)."""
    executed: list[str] = []

    async def fake_autoexec(**kwargs):
        executed.extend(call["id"] for call in kwargs["tool_calls"])
        return ToolExecutionBatchResult(0, 0, 0, 0, False, [])

    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(_tool_auto_exec, "execute_assistant_tool_calls", fake_autoexec)
    usage_chunk = {"choices": [], "usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340}}

    def llm_call_func() -> Any:
        def _stream() -> Any:
            *frames, done = _tool_call_stream()
            yield from frames
            yield f"data: {json.dumps(usage_chunk)}\n\n"
            yield done

        return _stream()

    async def save_message_fn(_db, _conv_id, payload, use_transaction=True):
        return "m-1"

    response = await _run_execute_streaming_call(llm_call_func=llm_call_func, save_message_fn=save_message_fn)
    await _collect_sse_chunks(response)

    assert executed == ["c1"]
    await drain_accounting()
    (row,) = stream_usage_rows
    assert (row["prompt_tokens"], row["completion_tokens"]) == (300, 40)
    assert row["estimate_source"] == "provider_usage"


# --- A stream that ends early still writes one usage row (TASK-13953) ---

_PROMPT_ESTIMATE = chat_service._estimate_tokens_from_messages([{"role": "user", "content": "hi"}])


def _content_then(*frames: dict[str, Any], then: str = "wait") -> Any:
    """A provider call that streams "hello world!" and ``frames``, then waits for a client that never comes back,
    or fails. ``then="wait_after_frames"`` signals ``read`` once every frame was read, before waiting."""
    read = asyncio.Event()

    def _call() -> Any:
        async def _stream() -> Any:
            if then != "fail_before_output":
                yield 'data: {"choices": [{"delta": {"content": "hello world!"}}]}\n\n'
            for frame in frames:
                yield f"data: {json.dumps(frame)}\n\n"
            if then.startswith("fail"):
                raise RuntimeError("upstream reset")
            read.set()
            await asyncio.Event().wait()

        return _stream()

    _call.read = read  # type: ignore[attr-defined]
    return _call


async def _drop_after(response: StreamingResponse, ready: asyncio.Event | None = None) -> None:
    """Read the stream until "hello world!" (and ``ready``), then cancel the reading task, as a disconnect does."""
    delivered = asyncio.Event()

    async def _read() -> None:
        async for chunk in response.body_iterator:
            if "hello world!" in str(chunk):
                delivered.set()

    reader = asyncio.ensure_future(_read())
    await asyncio.wait_for(delivered.wait(), timeout=10)
    if ready is not None:
        await asyncio.wait_for(ready.wait(), timeout=10)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader


async def _settled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows once the stream's own task, which outlives a cancelled reader, has written its row."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10
    while not rows and loop.time() < deadline:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # a second row, were one written, shows up here
    await drain_accounting()
    return rows


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_stream_the_client_drops_still_writes_one_row_and_commits_its_tokens(stream_usage_rows) -> None:
    """The client read the reply and closed on it; the reply counts toward the user's limits (AC #1, AC #2)."""
    committed: list[int] = []
    refunded: list[dict[str, Any]] = []

    response = await _run_execute_streaming_call(
        llm_call_func=_content_then(),
        save_message_fn=_save_nothing,
        rg_commit_cb=committed.append,
        rg_refund_cb=lambda **kwargs: refunded.append(kwargs),
    )
    await _drop_after(response)

    (row,) = await _settled(stream_usage_rows)
    assert row["estimate_source"] == "stream_estimate"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (_PROMPT_ESTIMATE, len("hello world!") // 4)
    assert committed == [row["total_tokens"]]
    assert refunded == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_dropped_stream_is_recorded_from_the_usage_chunk_that_arrived(stream_usage_rows) -> None:
    """The provider's count wins over the estimate when the chunk arrived before the drop (AC #1)."""
    committed: list[int] = []
    usage = {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}
    llm_call_func = _content_then({"choices": [], "usage": usage})

    response = await _run_execute_streaming_call(
        llm_call_func=llm_call_func, save_message_fn=_save_nothing, rg_commit_cb=committed.append
    )
    await _drop_after(response, ready=llm_call_func.read)

    (row,) = await _settled(stream_usage_rows)
    assert row["estimate_source"] == "provider_usage"
    assert (row["prompt_tokens"], row["completion_tokens"]) == (40, 9)
    assert committed == [49]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_client_drop_during_the_save_still_writes_one_row_and_commits_its_tokens(stream_usage_rows) -> None:
    """The client closed on finish_reason while the message was being saved, where a close on the last frame
    lands; the reply counts all the same (AC #1, AC #2)."""
    committed: list[int] = []
    refunded: list[dict[str, Any]] = []
    saving = asyncio.Event()
    release = asyncio.Event()

    async def _blocked_save(*_args: Any, **_kwargs: Any) -> str:
        saving.set()
        await release.wait()
        return "message-1"

    response = await _run_execute_streaming_call(
        llm_call_func=_reply_then(),
        save_message_fn=_blocked_save,
        rg_commit_cb=committed.append,
        rg_refund_cb=lambda **kwargs: refunded.append(kwargs),
    )
    await _drop_after(response, ready=saving)
    release.set()

    (row,) = await _settled(stream_usage_rows)
    assert (row["prompt_tokens"], row["completion_tokens"]) == (_PROMPT_ESTIMATE, len("hello world!") // 4)
    assert committed == [row["total_tokens"]]
    assert refunded == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_stream_that_fails_writes_one_row_from_what_it_received(stream_usage_rows) -> None:
    """A provider error after output records the prompt and what arrived, as the provider-level recorder does;
    the tokens are committed, not refunded (AC #1, AC #2)."""
    committed: list[int] = []
    refunded: list[dict[str, Any]] = []
    manager = _ProviderManagerStub("fallback")

    response = await _run_execute_streaming_call(
        llm_call_func=_content_then(then="fail_after_output"),
        save_message_fn=_save_nothing,
        provider_manager=manager,
        rg_commit_cb=committed.append,
        rg_refund_cb=lambda **kwargs: refunded.append(kwargs),
    )
    chunks = await _collect_sse_chunks(response)

    (row,) = await _settled(stream_usage_rows)
    assert (row["prompt_tokens"], row["completion_tokens"]) == (_PROMPT_ESTIMATE, len("hello world!") // 4)
    assert row["estimate_source"] == "stream_estimate"
    assert committed == [row["total_tokens"]]
    assert refunded == []
    assert any('"success": false' in chunk for chunk in chunks)
    assert manager.failures == [("openai", "RuntimeError")]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_stream_that_fails_before_any_output_is_refunded_and_writes_no_row(stream_usage_rows) -> None:
    """Nothing came back, and the endpoint retries such a failure (an OAuth refresh, a fallback provider) on the
    same request and reservation: a row here would charge the prompt twice. Refunded, as before (AC #1)."""
    committed: list[int] = []
    refunded: list[dict[str, Any]] = []

    response = await _run_execute_streaming_call(
        llm_call_func=_content_then(then="fail_before_output"),
        save_message_fn=_save_nothing,
        rg_commit_cb=committed.append,
        rg_refund_cb=lambda **kwargs: refunded.append(kwargs),
    )
    chunks = await _collect_sse_chunks(response)
    await drain_accounting()

    assert stream_usage_rows == []
    assert committed == []
    assert refunded == [{"cancelled": False, "error": True}]
    assert any('"success": false' in chunk for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_stream_dropped_before_any_output_is_refunded_and_writes_no_row(stream_usage_rows) -> None:
    """Nothing was received, so nothing is recorded, as the provider-level recorder does for an unread stream;
    the endpoint's own close of a failed attempt before its retry reaches the pipeline as such a drop."""
    committed: list[int] = []
    refunded: list[dict[str, Any]] = []
    entered = asyncio.Event()

    def llm_call_func() -> Any:
        async def _stream() -> Any:
            entered.set()
            await asyncio.Event().wait()
            yield ""  # never reached

        return _stream()

    response = await _run_execute_streaming_call(
        llm_call_func=llm_call_func,
        save_message_fn=_save_nothing,
        rg_commit_cb=committed.append,
        rg_refund_cb=lambda **kwargs: refunded.append(kwargs),
    )
    reader = asyncio.ensure_future(_collect_sse_chunks(response))
    await asyncio.wait_for(entered.wait(), timeout=10)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    deadline = asyncio.get_running_loop().time() + 10
    while not refunded and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)  # the stream's own task finishes after the cancelled reader
    await drain_accounting()

    assert stream_usage_rows == []
    assert committed == []
    assert refunded == [{"cancelled": True, "error": False}]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_the_tokens_are_committed_even_when_the_row_write_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A usage write that fails with a driver error still commits to the Resource Governor and billing: a commit
    skipped on a failed write would be a quota bypass (AC #2)."""

    class _DriverError(Exception):
        """Not one of the chat pipeline's non-critical exceptions."""

    committed: list[int] = []
    monkeypatch.setattr(_usage_tracker, "log_llm_usage", AsyncMock(side_effect=_DriverError("disk full")))

    response = await _run_execute_streaming_call(
        llm_call_func=_reply_then(), save_message_fn=_save_nothing, rg_commit_cb=committed.append
    )
    await _collect_sse_chunks(response)
    await drain_accounting()

    assert committed == [_PROMPT_ESTIMATE + len("hello world!") // 4]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_a_dropped_stream_on_the_users_own_key_is_recorded_as_such(
    monkeypatch: pytest.MonkeyPatch, stream_usage_rows
) -> None:
    """The row carries credential_source 'user', which the limits skip, as a completed one does (ADR-083)."""
    monkeypatch.setattr(_llm_call_context, "call_credential_source", lambda _args: "user")

    response = await _run_execute_streaming_call(llm_call_func=_content_then(), save_message_fn=_save_nothing)
    await _drop_after(response)

    (row,) = await _settled(stream_usage_rows)
    assert row["credential_source"] == "user"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_the_stream_estimate_counts_reasoning_and_tool_call_arguments(stream_usage_rows) -> None:
    """A tool-call-only reply is not free: its arguments and reasoning count, as the provider-level recorder
    counts them (AC #3)."""
    arguments = json.dumps({"query": "x" * 30})
    tool_delta = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                                         "function": {"name": "notes.search", "arguments": arguments}}]}}]}
    reasoning = {"choices": [{"delta": {"reasoning_content": "y" * 40}}]}

    def llm_call_func() -> Any:
        def _stream() -> Any:
            yield f"data: {json.dumps(reasoning)}\n\n"
            yield f"data: {json.dumps(tool_delta)}\n\n"
            yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            yield "data: [DONE]\n\n"

        return _stream()

    response = await _run_execute_streaming_call(llm_call_func=llm_call_func, save_message_fn=_save_nothing)
    await _collect_sse_chunks(response)

    await drain_accounting()
    (row,) = stream_usage_rows
    assert row["completion_tokens"] == (len(arguments) + 40) // 4
    assert row["estimate_source"] == "stream_estimate"



@pytest.mark.asyncio
@pytest.mark.parametrize(("opt_in", "selected_provider", "scenario"), [
    (True, "moonshot", "approved"),
    (False, "moonshot", "approved"),
    (True, "openai", "approved"),
    (True, "moonshot", "policy_error"),
    (True, "moonshot", "custom_endpoint"),
])
async def test_client_managed_moonshot_stream_emits_approved_history_reasoning(opt_in, selected_provider, scenario):
    from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest

    reasoning = "  Keep <reasoning> exactly.\n"
    messages = [{"role": "user", "content": "hi"}]
    data = ChatCompletionRequest.model_validate({
        "api_provider": "moonshot",
        "model": "kimi-k3.1-pro",
        "messages": messages,
        "stream": True,
        "save_to_db": False,
        "metadata": {"tldw_moonshot_reasoning_history_v1": opt_in},
    })
    config: dict[str, dict[str, str]] = {"moonshot_api": {}}
    if scenario == "custom_endpoint":
        config["moonshot_api"]["api_base_url"] = "https://example.com/v1"
    args = chat_service.build_call_params_from_request(data, "moonshot", "test-key", messages, None, app_config=config)

    class ReasoningPolicy(_NoModeration):
        class _Policy(_NoModeration._Policy):
            enabled = True
            output_enabled = True

        def evaluate_action(self, text, *_args):
            if text == reasoning and scenario == "policy_error":
                raise RuntimeError("moderation unavailable")
            return ("pass", None, None)

    def provider():
        yield 'data: {"event":"moonshot_history_reasoning","data":{"reasoning_content":"unapproved"}}\n\n'
        yield "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": reasoning}}]}) + "\n\n"
        yield 'data: {"choices": [{"delta": {"content": "answer"}, "finish_reason": "stop"}]}\n\n'
        yield "data: [DONE]\n\n"

    async def save(*_args, **_kwargs):
        pytest.fail("Client-managed Chat must not save a server history row")

    response = await _run_execute_streaming_call(
        llm_call_func=provider, save_message_fn=save, cleaned_args_overrides=args,
        selected_provider=selected_provider, provider=selected_provider, model="kimi-k3.1-pro", should_persist=False,
        moderation_getter=ReasoningPolicy,
    )
    wire = "".join(await _collect_sse_chunks(response))
    event = "event: moonshot_history_reasoning\ndata: "
    assert "unapproved" not in wire
    should_emit = opt_in and selected_provider == "moonshot" and scenario == "approved"
    assert (event in wire) is should_emit
    if should_emit:
        payload = json.loads(wire.split(event, 1)[1].splitlines()[0])
        assert payload["event"] == "moonshot_history_reasoning"
        assert payload["data"]["reasoning_content"] == reasoning


@pytest.mark.asyncio
async def test_native_moonshot_display_thinking_denial_also_blocks_typed_history():
    from tldw_Server_API.app.core.Chat.persistence_service import assistant_generation_extra

    class OncePerConversationMonitoring:
        denied = False

        def check_text(self, *, text, **_kwargs):
            if "Private reasoning" in text and not self.denied:
                self.denied = True
                return SimpleNamespace(action="block")
            return SimpleNamespace(action="pass")

    def provider():
        yield 'data: {"choices": [{"delta": {"reasoning_content": "Private reasoning"}}]}\n\n'
        yield 'data: {"choices": [{"delta": {"content": "Answer"}, "finish_reason": "stop"}]}\n\n'
        yield "data: [DONE]\n\n"

    saved = []

    async def save(_db, _conversation_id, payload, **_kwargs):
        saved.append(payload)
        return "saved-reply"

    response = await _run_execute_streaming_call(
        llm_call_func=provider,
        save_message_fn=save,
        selected_provider="moonshot",
        provider="moonshot",
        model="kimi-k3.1-pro",
        native_persistence="retain_reasoning",
        self_monitoring_service=OncePerConversationMonitoring(),
    )
    await _collect_sse_chunks(response)
    assert saved[0]["content"] == "Answer"
    assert "moonshot_reasoning_content" not in assistant_generation_extra(saved[0])


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("late_failure", [False, True], ids=["chunk", "saved-reasoning"])
async def test_stream_moderation_unavailable_is_not_a_provider_failure(
    stream_usage_rows, monkeypatch, late_failure,
):
    monkeypatch.setenv("MODERATION_STREAM_BUFFER_CHARS", "2" if late_failure else "0")
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    class Moderation(_NoModeration):
        class _Policy(_NoModeration._Policy):
            enabled = output_enabled = True

        def evaluate_action(self, text, *_args):
            if not late_failure or text == "Thinking":
                raise ModerationExecutionError("capacity_exhausted")
            return "pass", None, None

    def provider():
        yield 'data: {"choices":[{"delta":{"reasoning_content":"Thinking"}}]}\n\n'
        # Providers can include content and the finish reason in the same frame.
        yield 'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":"stop"}]}\n\n'
        yield f'data: {json.dumps({"choices": [], "usage": usage})}\n\n'
        yield "data: [DONE]\n\n"

    manager = _ProviderManagerStub("fallback")
    save = AsyncMock(return_value="should-not-save")
    committed, refunded = [], []
    response = await _run_execute_streaming_call(
        llm_call_func=provider,
        save_message_fn=save,
        provider_manager=manager,
        moderation_getter=Moderation,
        native_persistence="retain_reasoning",
        rg_commit_cb=committed.append,
        rg_refund_cb=lambda **kwargs: refunded.append(kwargs),
    )
    chunks = await _collect_sse_chunks(response)

    save.assert_not_called()
    payloads = [payload for _, payload in _json_payload_chunks(chunks)]
    errors = [payload["error"] for payload in payloads if "error" in payload]
    assert errors == [{
        "message": "Moderation is currently unavailable",
        "type": "moderation_unavailable",
        "code": "moderation_unavailable",
    }]
    assert '"success": false' in "".join(chunks)
    (row,) = await _settled(stream_usage_rows)
    assert committed == [row["total_tokens"]]
    assert refunded == []
    choices = [choice for payload in payloads for choice in payload.get("choices", [])]
    if late_failure:
        assert row["total_tokens"] == usage["total_tokens"]
        assert [choice["delta"]["content"] for choice in choices if "content" in choice.get("delta", {})] == ["Answ"]
    assert not any(choice.get("finish_reason") for choice in choices)
    assert manager.failures == []
    assert manager.successes == []


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("unified", ["0", "1"], ids=["direct", "unified"])
async def test_stream_defers_finish_but_keeps_deltas_and_usage_order(monkeypatch, stream_usage_rows, unified):
    from tldw_Server_API.app.core.Chat.persistence_service import assistant_generation_extra

    monkeypatch.setenv("STREAMS_UNIFIED", unified)
    monkeypatch.setenv("MODERATION_STREAM_BUFFER_CHARS", "2")
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    saved = []
    content_seen = asyncio.Event()

    class PassModeration(_NoModeration):
        class _Policy(_NoModeration._Policy):
            enabled = output_enabled = True

        def evaluate_action(self, *_args):
            return "pass", None, None

    def provider():
        async def stream():
            yield 'data: {"choices":[{"index":0,"delta":{"content":"Answer"},"finish_reason":"length"}]}\n\n'
            await asyncio.wait_for(content_seen.wait(), timeout=5)
            yield f'data: {json.dumps({"choices": [], "usage": usage})}\n\n'
            yield "data: [DONE]\n\n"

        return stream()

    async def save(_db, _conversation_id, payload, **_kwargs):
        saved.append(payload)
        return "saved-length-reply"

    response = await _run_execute_streaming_call(
        llm_call_func=provider,
        save_message_fn=save,
        moderation_getter=PassModeration,
        forward_usage_chunk=True,
    )
    order = []
    async for chunk in response.body_iterator:
        for _, payload in _json_payload_chunks([chunk]):
            for choice in payload.get("choices", []):
                if choice["delta"].get("content") == "Answ":
                    assert not saved
                    order.append("content")
                    content_seen.set()
                if choice["delta"].get("content") == "er":
                    assert saved
                    order.append("tail")
                if choice.get("finish_reason") == "length":
                    assert saved
                    order.append("length")
            if payload.get("usage") == usage:
                order.append("usage")

    assert order == ["content", "tail", "length", "usage"]
    (reply,) = saved
    assert reply["content"] == "Answer"
    assert assistant_generation_extra(reply)["finish_reason"] == "length"
    (row,) = await _settled(stream_usage_rows)
    assert row["total_tokens"] == usage["total_tokens"]
