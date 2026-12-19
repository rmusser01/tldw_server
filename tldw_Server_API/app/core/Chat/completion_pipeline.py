# completion_pipeline.py
# Description: Coordinator boundary for Chat completion execution.
"""Coordinator object for Chat completion execution paths."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import time as _time
from typing import TYPE_CHECKING, Any

import fastapi as _fastapi
import loguru as _loguru

import tldw_Server_API.app.core.Audit.unified_audit_service as _unified_audit_service
import tldw_Server_API.app.core.Chat.bounded_daemon as _bounded_daemon
import tldw_Server_API.app.core.Chat.chat_exceptions as _chat_exceptions
import tldw_Server_API.app.core.Chat.prompt_cost_guardrails as _prompt_cost_guardrails
import tldw_Server_API.app.core.Chat.provider_manager as _provider_manager
import tldw_Server_API.app.core.Chat.request_queue as _request_queue
import tldw_Server_API.app.core.Chat.streaming_utils as _streaming_utils
import tldw_Server_API.app.core.exceptions as _exceptions
import tldw_Server_API.app.core.LLM_Calls.gateway as _gateway
import tldw_Server_API.app.core.Provider_Credentials.byok_runtime as _byok_runtime
import tldw_Server_API.app.core.Usage.llm_call_context as _llm_call_context
import tldw_Server_API.app.core.Usage.llm_usage_normalizer as _llm_usage_normalizer
import tldw_Server_API.app.core.Usage.usage_tracker as _usage_tracker

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.call_state import NonStreamCall


__all__ = ["run_non_stream_call"]


async def _record_provider_use(cst: "NonStreamCall", provider_name: str) -> bool:
    """Best-effort, once-only accounting immediately after provider success."""

    from tldw_Server_API.app.core.Chat.chat_service import _CHAT_NONCRITICAL_EXCEPTIONS

    if not callable(cst.on_success):
        return False
    async with cst.provider_use_lock:
        if cst.provider_use_recorded:
            return True
        try:
            persisted = await cst.on_success(provider_name)
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            return False
        if persisted is False:
            return False
        cst.provider_use_recorded = True
        return True


async def _record_dict_response_usage(
    cst: "NonStreamCall",
    *,
    response: dict[str, Any],
    messages: list[dict[str, Any]],
    content: Any,
    provider_name: str,
    model_name: str,
    started_at: float,
) -> int:
    """Record usage once and return the same token count for settlement."""

    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _estimate_tokens_from_messages,
        _extract_text_from_content,
    )

    total = 0
    choices = response.get("choices")
    usage = _llm_usage_normalizer.usage_with_service_tier(response)  # OpenAI reports service_tier beside usage
    normalized_usage = None
    if usage:
        try:
            normalized_usage = _llm_usage_normalizer.normalize_llm_usage(
                provider=provider_name,
                usage=usage if isinstance(usage, dict) else None,
                choices=choices if isinstance(choices, list) else None,
            )
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            return total

    # A zero-only usage block cannot account for a completed durable turn.
    # Choose the estimate before emitting metrics or recording usage.
    if normalized_usage is not None and (
        normalized_usage.total_tokens > 0 or not cst.selected_durable_text_only
    ):
        try:
            prompt_tokens = normalized_usage.input_tokens
            completion_tokens = normalized_usage.output_tokens
            total = normalized_usage.total_tokens
            cst.metrics.track_tokens(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=model_name,
                provider=provider_name,
            )
            user_id = None
            api_key_id = None
            try:
                if cst.request is not None and hasattr(cst.request, "state"):
                    user_id = getattr(cst.request.state, "user_id", None)
                    api_key_id = getattr(cst.request.state, "api_key_id", None)
            except _CHAT_NONCRITICAL_EXCEPTIONS:
                pass
            await _usage_tracker.log_llm_usage(
                user_id=user_id,
                key_id=api_key_id,
                request=cst.request,
                endpoint=(
                    f"{cst.request.method}:{cst.request.url.path}"
                    if cst.request
                    else "POST:/api/v1/chat/completions"
                ),
                operation="chat",
                provider=provider_name,
                model=model_name,
                status=200,
                latency_ms=int((_time.time() - started_at) * 1000),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total,
                request_id=(
                    cst.request.headers.get("X-Request-ID") if cst.request else None
                )
                or (_chat_exceptions.get_request_id() or None),
                conversation_id=(
                    str(cst.final_conversation_id)
                    if cst.final_conversation_id is not None
                    else None
                ),
                usage_metadata=usage if isinstance(usage, dict) else None,
                choice_count=normalized_usage.choice_count,
                estimate_source=normalized_usage.estimate_source,
                credential_source=_llm_call_context.call_credential_source(cst.cleaned_args),
            )
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            pass
        return total

    try:
        try:
            prompt_tokens = _estimate_tokens_from_messages(messages)
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            prompt_tokens = 0
        response_choices = _response_processor.collect_non_stream_choices(response)
        completion_tokens = (
            _response_processor.estimate_completion_tokens_from_choices(response_choices)
            if response_choices
            else max(0, len(_extract_text_from_content(content)) // 4)
        )
        total = int(prompt_tokens + completion_tokens)
        cst.metrics.track_tokens(
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            model=model_name,
            provider=provider_name,
        )
        user_id = None
        api_key_id = None
        try:
            if cst.request is not None and hasattr(cst.request, "state"):
                user_id = getattr(cst.request.state, "user_id", None)
                api_key_id = getattr(cst.request.state, "api_key_id", None)
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            pass
        await _usage_tracker.log_llm_usage(
            user_id=user_id,
            key_id=api_key_id,
            request=cst.request,
            endpoint=(
                f"{cst.request.method}:{cst.request.url.path}"
                if cst.request
                else "POST:/api/v1/chat/completions"
            ),
            operation="chat",
            provider=provider_name,
            model=model_name,
            status=200,
            latency_ms=int((_time.time() - started_at) * 1000),
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            total_tokens=total,
            request_id=(cst.request.headers.get("X-Request-ID") if cst.request else None)
            or (_chat_exceptions.get_request_id() or None),
            conversation_id=(
                str(cst.final_conversation_id)
                if cst.final_conversation_id is not None
                else None
            ),
            estimated=True,
            estimate_source="missing_usage",
            credential_source=_llm_call_context.call_credential_source(cst.cleaned_args),
        )
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        pass
    return total


async def _record_provider_use_after_cancel(cst: "NonStreamCall", result: Any) -> None:
    """Record only usable late output before cancellation closes its runtime."""

    from tldw_Server_API.app.core.Chat.chat_service import _nonstream_provider_result_is_usable

    if _nonstream_provider_result_is_usable(result):
        await _record_provider_use(cst, cst.selected_provider)


def _queued_processor(cst: "NonStreamCall"):
    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _bound_provider_invocation_exception,
        _require_usable_nonstream_provider_result,
    )

    local_start = _time.time()
    try:
        with cst.provider_attempt.reserve(cst.selected_provider):
            result = cst.llm_call_func()
            _require_usable_nonstream_provider_result(result)
        latency = _time.time() - local_start
        cst.metrics.track_llm_call(cst.selected_provider, cst.model, latency, success=True)
        if cst.provider_manager:
            cst.provider_attempt.record_success(cst.selected_provider, latency)
        if cst.selected_provider != cst.provider:
            with contextlib.suppress(_CHAT_NONCRITICAL_EXCEPTIONS):
                cst.metrics.track_provider_fallback_success(
                    requested_provider=cst.provider,
                    selected_provider=cst.selected_provider,
                    streaming=False,
                    queued=True,
                )
        return result
    except (_exceptions.LLMQuotaExceededError, _exceptions.LLMPolicyRefusal):
        raise  # the user's limit or a policy refusal, not the provider's health: no failure, no fallback
    except _CHAT_NONCRITICAL_EXCEPTIONS as proc_error:
        latency = _time.time() - local_start
        cst.metrics.track_llm_call(
            cst.selected_provider,
            cst.model,
            latency,
            success=False,
            error_type=type(proc_error).__name__,
        )
        if cst.provider_manager and not isinstance(proc_error, _provider_manager.ProviderBusyError):
            cst.provider_attempt.record_failure(
                cst.selected_provider,
                _streaming_utils.sanitized_provider_stream_exception(proc_error),
            )
        cst.queue_failure_recorded = True
        bounded_error = _bound_provider_invocation_exception(proc_error)
        _exceptions.raise_detached_error(bounded_error)


def _invoke_non_stream_provider(cst: "NonStreamCall") -> Any:
    try:
        with cst.provider_attempt.reserve(cst.selected_provider):
            return cst.llm_call_func()
    except asyncio.CancelledError as provider_cancel:
        _exceptions.raise_detached_error(
            _streaming_utils.sanitized_provider_stream_exception(provider_cancel)
        )


async def _record_fallback_use_after_cancel(cst: "NonStreamCall", result: Any) -> None:
    from tldw_Server_API.app.core.Chat.chat_service import _nonstream_provider_result_is_usable

    if _nonstream_provider_result_is_usable(result):
        await _record_provider_use(cst, cst.fallback_provider)


async def call_non_stream_provider(cst: "NonStreamCall") -> None:
    """Call the provider through the request queue or a bounded worker."""
    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _bound_provider_invocation_exception,
        _mark_trusted_local_chat_signal,
        _queue_token_estimate,
        _require_usable_nonstream_provider_result,
    )

    if cst.queue_enabled:
        est_tokens_for_queue = _queue_token_estimate(cst.request_json, cst.estimated_request_tokens)
        try:
            fut = await cst.queue_for_exec.enqueue(
                request_id=(_chat_exceptions.get_request_id() or "unknown"),
                request_data={"endpoint": "/api/v1/chat/completions", "mode": "non-stream"},
                client_id=str(cst.client_id),
                priority=_request_queue.RequestPriority.NORMAL,
                estimated_tokens=est_tokens_for_queue,
                processor=functools.partial(_queued_processor, cst),
                processor_args=(),
                processor_kwargs={},
                streaming=False,
                stream_channel=None,
            )
        except (ValueError, TimeoutError) as admission_error:
            with contextlib.suppress(_CHAT_NONCRITICAL_EXCEPTIONS):
                cst.metrics.track_rate_limit(str(cst.client_id))
            detail = str(admission_error) or "Service busy. Please retry."
            status_code = (
                _fastapi.status.HTTP_429_TOO_MANY_REQUESTS
                if "rate limit" in detail.lower()
                else _fastapi.status.HTTP_503_SERVICE_UNAVAILABLE
            )
            queue_exc = _fastapi.HTTPException(status_code=status_code, detail=detail)
            raise _mark_trusted_local_chat_signal(
                queue_exc,
                "queue_admission",
            ) from admission_error
        try:
            cst.llm_response = await _bounded_daemon.await_owned_worker(
                fut,
                on_cancel_result=functools.partial(_record_provider_use_after_cancel, cst),
            )
            _require_usable_nonstream_provider_result(cst.llm_response)
            await _bounded_daemon.await_owned_worker(
                _record_provider_use(cst, cst.selected_provider)
            )
        except Exception as future_error:  # noqa: BLE001 - queue/provider trust boundary
            cst.bounded_error = _bound_provider_invocation_exception(future_error)
            _exceptions.raise_detached_error(cst.bounded_error)
        cst.metrics_recorded = True
    else:
        # Execute provided LLM call function in a worker to avoid blocking the loop.
        # llm_call_func is a sync callable (partial of perform_chat_api_call or a mock).
        try:
            cst.llm_response = await _bounded_daemon.await_owned_worker(
                _bounded_daemon.await_bounded_sync_call(
                    functools.partial(_invoke_non_stream_provider, cst),
                    pool=_bounded_daemon.SYNC_ADAPTER_CALL_POOL,
                    exhaustion_message="Provider adapter capacity is exhausted",
                ),
                on_cancel_result=functools.partial(_record_provider_use_after_cancel, cst),
            )
            _require_usable_nonstream_provider_result(cst.llm_response)
            await _bounded_daemon.await_owned_worker(
                _record_provider_use(cst, cst.selected_provider)
            )
        except Exception as provider_error:  # noqa: BLE001 - adapter trust boundary
            cst.provider_failure_type = type(provider_error).__name__
            cst.bounded_error = _bound_provider_invocation_exception(provider_error)
            _exceptions.raise_detached_error(cst.bounded_error)


async def run_non_stream_call(cst: "NonStreamCall") -> dict[str, Any]:
    """Run one non-streaming chat completion: queue, failover, moderation and persistence."""

    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _CHAT_PROVIDER_REFRESH_EXCEPTIONS,
        _bound_provider_http_exception,
        _bound_provider_invocation_exception,
        _check_fallback_prompt_cost,
        _emit_chat_run_first_completion_metric,
        _emit_chat_run_first_rollout_metrics,
        _is_trusted_local_chat_http_exception,
        _prepare_chat_fallback_request,
        _prepare_chat_request,
        _require_usable_nonstream_provider_result,
        _select_chat_fallback_provider,
        queue_is_active,
        should_run_legacy_tool_autoexec,
    )

    cst.llm_start_time = _time.time()
    cst.structured_metadata: dict[str, Any] | None = None
    cst.normalized_continuation_metadata = (
        dict(cst.continuation_metadata)
        if isinstance(cst.continuation_metadata, dict) and cst.continuation_metadata
        else None
    )
    cst.run_first_metric_context = _emit_chat_run_first_rollout_metrics(
        cst.metrics,
        cleaned_args=cst.cleaned_args,
        provider=cst.selected_provider,
        model=cst.model,
        streaming=False,
    )
    cst.llm_response = None
    cst.provider_attempt = _provider_manager.ProviderAttempt(cst.provider_manager)
    cst.metrics_recorded = False
    cst.queue_failure_recorded = False
    cst.queue_enabled = False
    cst.provider_use_recorded = False
    cst.provider_use_lock = asyncio.Lock()
    cst.provider_failure_type: str | None = None
    cst.pending_assistant_payload: dict[str, Any] | None = None
    cst.pending_tool_messages: list[dict[str, Any]] = []
    cst.prompt_guardrail_decision: _prompt_cost_guardrails.PromptCostGuardrailDecision | None = None

    try:
        cst.prompt_guardrail_decision = _prepare_chat_request(cst, streaming=False)
        cst.queue_for_exec = None
        try:
            cst.queue_for_exec = _request_queue.get_request_queue()
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            cst.queue_for_exec = None
        cst.queue_enabled = (
            cst.queue_execution_enabled
            and cst.queue_for_exec is not None
            and queue_is_active(cst.queue_for_exec)
        )

        await call_non_stream_provider(cst)
        llm_latency = _time.time() - cst.llm_start_time
        if not cst.metrics_recorded:
            cst.metrics.track_llm_call(cst.selected_provider, cst.model, llm_latency, success=True)
            if cst.provider_manager:
                cst.provider_attempt.record_success(cst.selected_provider, llm_latency)
            if cst.selected_provider != cst.provider:
                with contextlib.suppress(_CHAT_NONCRITICAL_EXCEPTIONS):
                    cst.metrics.track_provider_fallback_success(
                        requested_provider=cst.provider,
                        selected_provider=cst.selected_provider,
                        streaming=False,
                        queued=False,
                    )
    except _fastapi.HTTPException as he:
        _emit_chat_run_first_completion_metric(
            cst.metrics,
            context=cst.run_first_metric_context,
            outcome="error",
        )
        if _is_trusted_local_chat_http_exception(he):
            raise
        _exceptions.raise_detached_error(_streaming_utils.sanitized_provider_stream_exception(he))
    except _CHAT_NONCRITICAL_EXCEPTIONS as e:
        llm_latency = _time.time() - cst.llm_start_time
        if not cst.queue_failure_recorded:
            cst.metrics.track_llm_call(
                cst.selected_provider,
                cst.model,
                llm_latency,
                success=False,
                error_type=cst.provider_failure_type or type(e).__name__,
            )
            if cst.provider_manager and not isinstance(e, _provider_manager.ProviderBusyError):
                cst.provider_attempt.record_failure(
                    cst.selected_provider,
                    _streaming_utils.sanitized_provider_stream_exception(e),
                )

        cst.fallback_provider = _select_chat_fallback_provider(cst, e)
        if not cst.fallback_provider:
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            raise

        _loguru.logger.warning(f"Trying fallback provider {cst.fallback_provider} after {cst.selected_provider} failed")
        try:
            refreshed = cst.refresh_provider_params(cst.fallback_provider)
            if hasattr(refreshed, "__await__"):
                refreshed_args, refreshed_model = await refreshed  # type: ignore[misc]
            else:
                refreshed_args, refreshed_model = refreshed
            _prepare_chat_fallback_request(cst, cst.fallback_provider, refreshed_args)
        except _CHAT_PROVIDER_REFRESH_EXCEPTIONS as refresh_error:
            if not isinstance(refresh_error, _byok_runtime.ByokResolutionError):
                cst.provider_manager.record_failure(
                    cst.fallback_provider,
                    _streaming_utils.sanitized_provider_stream_exception(refresh_error),
                )
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            cst.bounded_error = _bound_provider_http_exception(refresh_error)
            _exceptions.raise_detached_error(cst.bounded_error)
        try:
            _check_fallback_prompt_cost(refreshed_args, cst.fallback_provider, refreshed_model or cst.model, streaming=False)
            _tool_execution_service.ensure_tool_autoexec_supports_request(
                cleaned_args=refreshed_args,
                should_run_tool_autoexec=should_run_legacy_tool_autoexec,
            )
        except _fastapi.HTTPException:
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            raise
        cst.cleaned_args = refreshed_args
        cst.model = refreshed_model or cst.model
        fallback_start_time = _time.time()

        try:
            with cst.provider_attempt.reserve(cst.fallback_provider):
                cst.llm_response = await _bounded_daemon.await_owned_worker(
                    _gateway.perform_chat_api_call_async(**cst.cleaned_args, llm_surface="chat.completions"),
                    on_cancel_result=functools.partial(_record_fallback_use_after_cancel, cst),
                )
                _require_usable_nonstream_provider_result(cst.llm_response)
            await _bounded_daemon.await_owned_worker(
                _record_provider_use(cst, cst.fallback_provider)
            )
            fallback_latency = _time.time() - fallback_start_time
            cst.provider_attempt.record_success(cst.fallback_provider, fallback_latency)
            cst.metrics.track_llm_call(cst.fallback_provider, cst.model, fallback_latency, success=True)
            cst.selected_provider = cst.fallback_provider
            cst.run_first_metric_context = _emit_chat_run_first_rollout_metrics(
                cst.metrics,
                cleaned_args=cst.cleaned_args,
                provider=cst.selected_provider,
                model=cst.model,
                streaming=False,
            )
            cst.metrics_recorded = True
            with contextlib.suppress(_CHAT_NONCRITICAL_EXCEPTIONS):
                cst.metrics.track_provider_fallback_success(
                    requested_provider=cst.provider,
                    selected_provider=cst.fallback_provider,
                    streaming=False,
                    queued=False,
                )
        except (_exceptions.LLMQuotaExceededError, _exceptions.LLMPolicyRefusal):
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            raise  # the user's refusal, not the fallback provider's health (TASK-13955)
        except Exception as fallback_error:  # noqa: BLE001 - adapter trust boundary
            fallback_latency = _time.time() - fallback_start_time
            cst.bounded_error = _bound_provider_invocation_exception(
                fallback_error
            )
            cst.metrics.track_llm_call(
                cst.fallback_provider,
                cst.model,
                fallback_latency,
                success=False,
                error_type=type(cst.bounded_error).__name__,
            )
            if not isinstance(fallback_error, _provider_manager.ProviderBusyError):
                cst.provider_attempt.record_failure(
                    cst.fallback_provider,
                    _streaming_utils.sanitized_provider_stream_exception(cst.bounded_error),
                )
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )
            _exceptions.raise_detached_error(cst.bounded_error)

    await _response_processor.collect_non_stream_reply(cst)

    _apply_output_safety_to_current_choices = functools.partial(_response_processor._apply_output_safety_to_current_choices, cst)

    await _apply_output_safety_to_current_choices()

    await _persistence_service.save_first_non_stream_reply(cst)

    await _tool_execution_service.run_non_stream_tool_autoexec(cst)

    await _persistence_service.flush_deferred_non_stream_persistence(cst)

    await _response_processor.encode_non_stream_payload(cst)

    # Audit success
    if cst.audit_service and cst.audit_context:
        with contextlib.suppress(_CHAT_NONCRITICAL_EXCEPTIONS):
            await cst.audit_service.log_event(
                event_type=_unified_audit_service.AuditEventType.API_RESPONSE,
                context=cst.audit_context,
                action="chat_completion_success",
                result="success",
                metadata={
                    "conversation_id": cst.final_conversation_id,
                    "provider": cst.selected_provider,
                    "model": cst.model,
                    "streaming": False,
                },
            )

    # Retry best-effort accounting if an earlier touch failed transiently.
    await _record_provider_use(cst, cst.selected_provider)

    return cst.encoded_payload


# late imports: moved code reads these at call time (TASK-13950.25 R5)
from tldw_Server_API.app.core.Chat import persistence_service as _persistence_service
from tldw_Server_API.app.core.Chat import response_processor as _response_processor
from tldw_Server_API.app.core.Chat import tool_execution_service as _tool_execution_service
