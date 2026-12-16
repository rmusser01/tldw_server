"""Chat settles every completed round, independently of the public reply."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.Chat import chat_service, completion_execution, tool_auto_exec
from tldw_Server_API.app.core.Chat.prompt_cost_guardrails import PromptCostGuardrailConfig
from tldw_Server_API.app.core.LLM_Calls import gateway
from tldw_Server_API.app.core.Usage import usage_tracker
from tldw_Server_API.app.core.Usage.llm_accounting import drain_accounting
from tldw_Server_API.tests.Chat.unit import test_chat_service_streaming_tool_autoexec as streams
from tldw_Server_API.tests.Chat.unit.test_chat_service_tool_autoexec import (
    _build_llm_response_with_tool_calls,
    _DummyMetrics,
    _NoModeration,
    _registry_openai_app_config,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
TOOL_TEXT = "benign note " * 300


@pytest.fixture
def rounds(monkeypatch):
    """Exercise the endpoint branch with a real tool loop and two provider stubs."""
    first = _build_llm_response_with_tool_calls()
    first["usage"] = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
    second = {
        "choices": [{"message": {"role": "assistant", "content": "final answer"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 13,
            "completion_tokens": 4,
            "total_tokens": 17,
            "prompt_tokens_details": {"cached_tokens": 7},
        },
    }
    result = tool_auto_exec.ToolExecutionRecord(
        tool_call_id="c1", tool_name="notes.search", ok=True, result={}, module="notes", content=TOOL_TEXT
    )
    batch = tool_auto_exec.ToolExecutionBatchResult(
        requested_calls=1, processed_calls=1, execution_attempts=1, executed_calls=1, truncated=False, results=[result]
    )
    followup = AsyncMock(return_value=second)
    ledger = AsyncMock()
    monkeypatch.setattr(gateway, "perform_chat_api_call_async", followup)
    monkeypatch.setattr(usage_tracker, "log_llm_usage", ledger)
    monkeypatch.setattr(chat_service, "should_auto_execute_tools", lambda: True)
    monkeypatch.setattr(chat_service, "should_auto_continue_tools_once", lambda: True)
    monkeypatch.setattr(chat_service, "get_chat_tool_allow_catalog", lambda: ["notes.*"])
    monkeypatch.setattr(chat_service, "load_prompt_cost_guardrail_config", PromptCostGuardrailConfig)
    monkeypatch.setattr(tool_auto_exec, "execute_assistant_tool_calls", AsyncMock(return_value=batch))
    monkeypatch.setattr(completion_execution._sync_outbox_arming, "drain_after_completion_save", AsyncMock())
    messages = [{"role": "user", "content": "hi"}]
    model = "gpt-4o-mini"
    governor = SimpleNamespace(commit=AsyncMock())
    billing = SimpleNamespace(record_actual=Mock(), settle_actual=AsyncMock())
    metrics = _DummyMetrics()
    metrics.metrics = Mock()
    state = SimpleNamespace(
        selected_provider="openai",
        model=model,
        provider="openai",
        request_json="{}",
        metrics=metrics,
        request=SimpleNamespace(
            method="POST",
            url=SimpleNamespace(path="/api/v1/chat/completions"),
            headers={},
            state=SimpleNamespace(user_id=11, api_key_id=None),
            app=SimpleNamespace(state=SimpleNamespace(rg_governor=governor)),
        ),
        cleaned_args={
            "api_endpoint": "openai",
            "model": model,
            "credentials_resolved": True,
            "app_config": _registry_openai_app_config(),
            "messages_payload": messages,
            "streaming": False,
        },
        templated_llm_payload=messages,
        should_persist=False,
        final_conversation_id="conv",
        chat_db=None,
        character_card_for_context=None,
        completion_save_message=None,
        system_message_id=None,
        user_id="11",
        audit_service=None,
        context=None,
        provider_manager=None,
        continuation_runtime={},
        continuation_meta=None,
        allow_provider_fallback_for_request=False,
        llm_call_func=Mock(return_value=first),
        rebuild_call_params_for_provider=None,
        _get_moderation_with_guardian=_NoModeration,
        _mark_provider_used=None,
        _self_mon_service=None,
        assistant_parent_message_id=None,
        _estimated_request_tokens=None,
        _active_provider_uses_openai_oauth=None,
        _is_auth_401_error=None,
        _rg_handle_id="hold",
        _billing_enforcer=billing,
        should_record_persona_telemetry=False,
        persona_debug_requested=False,
        assistant_context=None,
        persona_alias_used=False,
        analyzed_source_sha256=None,
        selected_durable=False,
        media_analysis_id=None,
        history_admission=None,
    )

    async def run():
        state.current_loop = asyncio.get_running_loop()
        response = await completion_execution._run_chat_non_stream_branch(
            state, SimpleNamespace(QUEUED_EXECUTION=False), "chat.completions"
        )
        return json.loads(response.body)

    return SimpleNamespace(
        run=run,
        first=first,
        second=second,
        initial=state.llm_call_func,
        followup=followup,
        state=state,
        ledger=ledger,
        governor=governor,
        billing=billing,
    )


@pytest.mark.parametrize("missing", [None, "first", "second"])
async def test_completed_rounds_settle_once_without_changing_final_usage(rounds, missing, monkeypatch):
    estimate = Mock(return_value=30)
    monkeypatch.setattr(chat_service, "_estimate_tokens_from_messages", estimate)
    if missing:
        getattr(rounds, missing).pop("usage")
    body = await rounds.run()
    assert body["choices"][0]["message"]["content"] == "final answer"
    assert body.get("usage") == rounds.second.get("usage")
    rounds.initial.assert_called_once()
    rounds.followup.assert_awaited_once()
    first, second = [call.kwargs for call in rounds.ledger.await_args_list]
    if missing:
        expected = rounds.followup.await_args.kwargs if missing == "second" else rounds.state.cleaned_args
        estimate.assert_called_once_with(expected["messages_payload"])
        assert (first if missing == "first" else second)["estimated"] is True
    else:
        assert (first["total_tokens"], second["total_tokens"]) == (11, 17)
        assert second["usage_metadata"]["prompt_tokens_details"] == {"cached_tokens": 7}
    total = first["total_tokens"] + second["total_tokens"]
    rounds.governor.commit.assert_awaited_once_with("hold", actuals={"tokens": total})
    rounds.billing.record_actual.assert_called_once_with(total)


@pytest.mark.parametrize("mode", ["block", "warn", "disabled", "failed"])
async def test_actual_tool_prompt_checked_before_dispatch(rounds, mode, monkeypatch):
    config = PromptCostGuardrailConfig(
        enabled=True, warn_total_estimated_tokens=100, block_total_estimated_tokens=100 if mode == "block" else None
    )
    monkeypatch.setattr(chat_service, "load_prompt_cost_guardrail_config", lambda: config)
    if mode == "block":
        with pytest.raises(HTTPException) as caught:
            await rounds.run()
        assert caught.value.status_code == 413
        assert caught.value.detail["code"] == "prompt_cost_guardrail_block"
        metadata = caught.value.detail["prompt_guardrails"]
        rounds.billing.settle_actual.assert_awaited_once_with(11)
    else:
        if mode == "disabled":
            monkeypatch.setattr(chat_service, "should_auto_continue_tools_once", lambda: False)
        if mode == "failed":
            rounds.followup.side_effect = RuntimeError("unavailable")
        body = await rounds.run()
        metadata = body.get("tldw_tool_auto_continue", {}).get("prompt_guardrails")
        rounds.billing.record_actual.assert_called_once_with(28 if mode == "warn" else 11)
    if mode in {"block", "warn"}:
        assert metadata["action"] == mode
        assert metadata["message_count"] == 3
        assert metadata["total_estimated_tokens"] > 100
        assert "benign note" not in json.dumps(metadata)
    rounds.initial.assert_called_once()
    assert rounds.followup.await_count == int(mode in {"warn", "failed"})
    assert rounds.ledger.await_count == (2 if mode == "warn" else 1)
    rounds.governor.commit.assert_awaited_once_with("hold", actuals={"tokens": 28 if mode == "warn" else 11})


async def test_last_cumulative_usage_goes_to_ledger_billing_and_governor_once(monkeypatch):
    ledger = AsyncMock()
    monkeypatch.setattr(usage_tracker, "log_llm_usage", ledger)
    governor = SimpleNamespace(commit=AsyncMock())
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(rg_governor=governor)))
    billing = SimpleNamespace(record_actual=Mock(), settle_actual=AsyncMock())
    callback = completion_execution._build_streaming_commit_cb("hold", request, billing, 1)
    usage = {
        "prompt_tokens": 8,
        "completion_tokens": 3,
        "total_tokens": 23,
        "prompt_tokens_details": {"cached_tokens": 5},
    }
    response = await streams._run_execute_streaming_call(
        llm_call_func=streams._reply_then(
            {"choices": [], "usage": {"total_tokens": 4}}, {"choices": [], "usage": usage}
        ),
        save_message_fn=streams._save_nothing,
        rg_commit_cb=callback,
        forward_usage_chunk=True,
    )
    chunks = await streams._collect_sse_chunks(response)
    await drain_accounting()
    assert "hello world!" in "".join(chunks)
    assert "[DONE]" in chunks[-1]
    ledger.assert_awaited_once()
    row = ledger.await_args.kwargs
    assert row["total_tokens"] == 23
    assert row["usage_metadata"] == usage
    assert not row["estimated"]
    governor.commit.assert_awaited_once_with("hold", actuals={"tokens": 23})
    billing.record_actual.assert_called_once_with(23)
    billing.settle_actual.assert_awaited_once_with(23)


async def test_failed_continuation_keeps_the_completed_round(rounds):
    """A provider rejecting the follow-up must leave the initial eleven tokens accounted for."""
    rounds.state.oauth_retry_state = {"attempted": True}
    rounds.followup.side_effect = completion_execution.ChatAuthenticationError(provider="openai")
    await rounds.run()
    rounds.billing.record_actual.assert_called_once_with(11)
    rounds.billing.settle_actual.assert_not_awaited()
    rounds.initial.assert_called_once()
    rounds.followup.assert_awaited_once()
    rounds.governor.commit.assert_awaited_once_with("hold", actuals={"tokens": 11})


async def test_pre_dispatch_retry_does_not_add_a_provider_round(rounds, monkeypatch):
    state = rounds.state
    state.oauth_retry_state = {"attempted": False}
    state._active_provider_uses_openai_oauth = lambda: True
    state._is_auth_401_error = lambda exc: True
    refreshed = dict(state.cleaned_args, api_key="replacement")
    state.rebuild_call_params_for_provider = AsyncMock(return_value=(refreshed, state.model))
    original = chat_service.execute_non_stream_call

    async def retry_once(**kwargs):
        if not state.oauth_retry_state["attempted"]:
            raise completion_execution.ChatAuthenticationError(provider="openai")
        return await original(**kwargs)

    monkeypatch.setattr(chat_service, "execute_non_stream_call", retry_once)
    monkeypatch.setattr(gateway, "perform_chat_api_call", rounds.initial)
    await rounds.run()
    state.rebuild_call_params_for_provider.assert_awaited_once()
    assert rounds.ledger.await_count == 2
    rounds.billing.record_actual.assert_called_once_with(28)
    rounds.governor.commit.assert_awaited_once_with("hold", actuals={"tokens": 28})


@pytest.mark.parametrize(
    ("usage", "estimated"),
    [
        ({"total_tokens": 23}, True),
        ({"totalTokenCount": 23}, True),
        ({"prompt_tokens": 17, "completion_tokens": 6, "total_tokens": float("inf")}, False),
        ({"prompt_tokens": 17, "total_tokens": 23}, False),
        ({"completion_tokens": 6, "total_tokens": 23}, False),
    ],
)
async def test_stream_with_partial_breakdown_preserves_reported_total(monkeypatch, usage, estimated):
    ledger = AsyncMock()
    monkeypatch.setattr(usage_tracker, "log_llm_usage", ledger)
    committed = []
    response = await streams._run_execute_streaming_call(
        llm_call_func=streams._reply_then({"choices": [], "usage": usage}),
        save_message_fn=streams._save_nothing,
        rg_commit_cb=committed.append,
    )
    await streams._collect_sse_chunks(response)
    await drain_accounting()
    row = ledger.await_args.kwargs
    assert row["prompt_tokens"] + row["completion_tokens"] == row["total_tokens"] == 23
    assert bool(row["estimated"]) == estimated
    assert committed == [23]
