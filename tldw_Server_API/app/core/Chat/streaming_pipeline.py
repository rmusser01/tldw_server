# streaming_pipeline.py
# Description: Thin streaming response assembly wrapper for Chat completions.
"""
Compatibility wrapper for constructing Chat streaming responses.

The streaming implementation remains in ``streaming_utils``. This module gives
``chat_service`` a narrower assembly boundary without changing SSE behavior.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import time as _time
import uuid as _uuid
from collections.abc import AsyncIterator, Awaitable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable

import fastapi as _fastapi
import loguru as _loguru
import starlette.responses as _responses

import tldw_Server_API.app.core.Audit.unified_audit_service as _unified_audit_service
import tldw_Server_API.app.core.Chat.chat_exceptions as _chat_exceptions
import tldw_Server_API.app.core.Chat.generation_metadata as _generation_metadata
import tldw_Server_API.app.core.Chat.knowledge_save as _knowledge_save
import tldw_Server_API.app.core.Chat.persistence_service as _persistence_service
import tldw_Server_API.app.core.Chat.provider_manager as _provider_manager
import tldw_Server_API.app.core.Chat.request_queue as _request_queue
import tldw_Server_API.app.core.Chat.streaming_utils as _streaming_utils
import tldw_Server_API.app.core.Chat.sync_outbox_arming as _sync_outbox_arming
import tldw_Server_API.app.core.Chat.tool_auto_exec as _tool_auto_exec
import tldw_Server_API.app.core.Chat.tool_execution_service as _tool_execution_service
import tldw_Server_API.app.core.exceptions as _exceptions
import tldw_Server_API.app.core.LLM_Calls.gateway as _gateway
import tldw_Server_API.app.core.LLM_Calls.sse as _sse
import tldw_Server_API.app.core.LLM_Calls.streaming as _streaming
import tldw_Server_API.app.core.LLM_Calls.structured_generation as _structured_generation
import tldw_Server_API.app.core.LLM_Calls.usage_accounting as _usage_accounting
import tldw_Server_API.app.core.Moderation.moderation_service as _moderation_service
import tldw_Server_API.app.core.Provider_Credentials.byok_runtime as _byok_runtime
import tldw_Server_API.app.core.testing as _testing
import tldw_Server_API.app.core.Usage.llm_accounting as _llm_accounting
import tldw_Server_API.app.core.Usage.llm_call_context as _llm_call_context
from tldw_Server_API.app.core.Chat.streaming_utils import StopStreamWithError
from tldw_Server_API.app.core.Chat.visual_state_tool import VisualCalls, VisualTurn, has_visible_answer
from tldw_Server_API.app.core.exception_types import ModerationExecutionError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chat.call_state import StreamCall


@dataclass(frozen=True)
class StreamingPipelineRequest:
    """Inputs needed to construct the Chat SSE stream."""

    stream: Any
    conversation_id: str
    model_name: str
    save_callback: Callable[..., Any] | None = None
    finalize_callback: Callable[..., Any] | None = None
    on_first_output: Callable[..., Any] | None = None
    idle_timeout: float | None = None
    heartbeat_interval: float | None = None
    text_transform: Callable[[str], str | Awaitable[str]] | None = None
    before_success_callback: Callable[..., Any] | None = None
    system_message_id: str | None = None
    continuation_metadata: dict[str, Any] | None = None
    history_persistence_ack: bool | None = None
    user_message_id: str | None = None
    partial_save_callback: Callable[..., Any] | None = None
    forward_usage_chunk: bool | None = None
    capture_provider_reasoning: bool | None = None
    retain_reasoning: bool | None = None
    selected_text_event_is_supported: Callable[[Any], bool] | None = None
    defer_provider_finish: bool | None = None
    visual_calls: VisualCalls | None = None


def create_chat_streaming_response(
    *,
    request: StreamingPipelineRequest,
    stream_factory: Callable[..., Any],
) -> Any:
    """Create a streaming response through the injected stream factory."""
    factory_kwargs: dict[str, Any] = {
        "stream": request.stream,
        "conversation_id": request.conversation_id,
        "model_name": request.model_name,
    }
    optional_kwargs = {
        "save_callback": request.save_callback,
        "finalize_callback": request.finalize_callback,
        "on_first_output": request.on_first_output,
        "idle_timeout": request.idle_timeout,
        "heartbeat_interval": request.heartbeat_interval,
        "text_transform": request.text_transform,
        "before_success_callback": request.before_success_callback,
        "system_message_id": request.system_message_id,
        "user_message_id": request.user_message_id,
        "continuation_metadata": request.continuation_metadata,
        "history_persistence_ack": request.history_persistence_ack,
        "partial_save_callback": request.partial_save_callback,
        "forward_usage_chunk": request.forward_usage_chunk,
        "capture_provider_reasoning": request.capture_provider_reasoning,
        "retain_reasoning": request.retain_reasoning,
        "selected_text_event_is_supported": request.selected_text_event_is_supported,
        "defer_provider_finish": request.defer_provider_finish,
        "visual_calls": request.visual_calls,
    }
    factory_kwargs.update(
        {
            key: value
            for key, value in optional_kwargs.items()
            if value is not None
        }
    )
    return stream_factory(**factory_kwargs)


__all__ = [
    "StreamingPipelineRequest",
    "create_chat_streaming_response",
]


def _emit_with_holdback(cst: StreamCall, text: str) -> str:
    if cst.stream_buffer_limit <= 0:
        cst.stream_holdback = ""
        return text
    if not text:
        return ""
    if len(text) <= cst.stream_buffer_limit:
        cst.stream_holdback = text
        return ""
    emit = text[:-cst.stream_buffer_limit]
    cst.stream_holdback = text[-cst.stream_buffer_limit:]
    return emit


def _flush_holdback(cst: StreamCall) -> str:
    if not cst.stream_holdback:
        return ""
    out = cst.stream_holdback
    cst.stream_holdback = ""
    return out


class _ChoiceTransform:
    """Share moderation decisions and audit work, but isolate each choice's pending text."""

    def __init__(self, cst: StreamCall) -> None:
        self.state = cst
        self.alternatives: dict[int, str] = {}

    async def __call__(self, text: str) -> str:
        return await _moderation_pipeline._out_transform(self.state, text)

    async def alternative(self, index: int, text: str) -> str:
        # The stream invokes transforms serially. Only the primary tail can
        # participate in partial settlement on interruption.
        primary = self.state.stream_holdback
        self.state.stream_holdback = self.alternatives.pop(index, "")
        try:
            result = await self(text)
            if self.state.stream_holdback:
                self.alternatives[index] = self.state.stream_holdback
            return result
        finally:
            self.state.stream_holdback = primary

    def flush(self) -> str:
        return _flush_holdback(self.state)


async def _await_mandatory_moderation_audits(cst: StreamCall) -> None:
    pending_tasks = list(cst.mandatory_moderation_audit_tasks)
    cst.mandatory_moderation_audit_tasks.clear()
    failures: list[BaseException] = []
    if pending_tasks:
        results = await asyncio.gather(
            *pending_tasks,
            return_exceptions=True,
        )
        failures = [result for result in results if isinstance(result, BaseException)]
    if failures:
        for failure in failures:
            _loguru.logger.error(
                "Mandatory moderation audit task failed for {} error_type={}",
                cst.final_conversation_id,
                type(failure).__name__,
            )
        raise StopStreamWithError(
            message="Mandatory audit persistence unavailable",
            error_type="audit_persistence_failure",
        ) from failures[0]
    pending_stopper = cst.stream_mod_state.pop("pending_stop_error", None)
    if pending_stopper is not None:
        raise pending_stopper


async def _record_provider_output_once(cst: StreamCall) -> bool:
    """Record validated provider output once, retaining a clean-end retry."""

    from tldw_Server_API.app.core.Chat.chat_service import _CHAT_NONCRITICAL_EXCEPTIONS

    if not callable(cst.on_provider_output):
        return False
    async with cst.provider_output_lock:
        if cst.provider_output_recorded:
            return True
        try:
            persisted = await cst.on_provider_output(cst.selected_provider)
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            return False
        if persisted is not False:
            cst.provider_output_recorded = True
        return cst.provider_output_recorded


async def _record_clean_success_once(cst: StreamCall) -> bool:
    """Invoke the clean-completion callback at most once per stream."""

    from tldw_Server_API.app.core.Chat.chat_service import _CHAT_NONCRITICAL_EXCEPTIONS

    if not callable(cst.on_success):
        return False
    async with cst.clean_success_lock:
        if cst.clean_success_recorded:
            return True
        try:
            persisted = await cst.on_success(cst.selected_provider)
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            return False
        if persisted is not False:
            cst.clean_success_recorded = True
        return cst.clean_success_recorded


def _retain_stream_reasoning(cst: StreamCall) -> bool:
    return cst.keep_partial_replies and cst.native_persistence == "retain_reasoning" and cst.structured_request_context is None


async def partial_save_callback(cst: StreamCall, full_reply: str, *, generation: dict[str, Any]) -> str | None:
    """Keep an unfinished reply after a disconnect, stop or provider failure (D7 S3-1).

        Only the text is kept: partial tool calls are incomplete, and tool
        execution, success accounting and audit success belong to complete
        replies. A reply blocked by output policy is never saved.
        """
    from tldw_Server_API.app.core.Chat.chat_service import _stream_generation_metadata

    if not cst.keep_partial_replies or not cst.final_conversation_id:
        return None
    if cst.stream_mod_state.get("pending_stop_error") is not None:
        return None
    full_reply_to_save, post_stream_blocked, _ = await _moderation_pipeline.prepare_saved_stream_reply(
        full_reply, functools.partial(_moderation_pipeline._apply_stream_output_policies, cst), retain_reasoning=_retain_stream_reasoning(cst),
    )
    if post_stream_blocked or not isinstance(full_reply_to_save, str) or not full_reply_to_save.strip():
        return None
    message_payload = _persistence_service.build_assistant_message_payload(
        character_card_for_context=cst.character_card_for_context,
        assistant_parent_message_id=cst.assistant_parent_message_id,
        content=full_reply_to_save,
        tool_calls=None,
        function_call=None,
        generation_metadata=_stream_generation_metadata(generation, model=cst.model, provider=cst.selected_provider),
    )
    return await _persistence_service.save_assistant_message(
        chat_db=cst.chat_db,
        conversation_id=cst.final_conversation_id,
        save_message_fn=cst.save_message_fn,
        payload=message_payload,
    )


def _stream_usage_recorder(
    cst: StreamCall,
    stream_usage: _usage_accounting._StreamUsage | None, full_reply: str = ""
) -> Callable[[], Awaitable[None]] | None:
    """The write of this stream's one usage row and token commit, or None once it is claimed (TASK-13953)."""
    from tldw_Server_API.app.core.Chat.chat_service import _record_stream_usage

    if cst.stream_usage_recorded:
        return None
    cst.stream_usage_recorded = True
    return partial(
        _record_stream_usage,
        request=cst.request,
        provider=cst.selected_provider,
        model=cst.model,
        templated_llm_payload=cst.templated_llm_payload,
        conversation_id=cst.final_conversation_id,
        llm_start_time=cst.llm_start_time,
        credential_source=cst.usage_credential_source,
        stream_usage=stream_usage,
        full_reply=full_reply,
        rg_commit_cb=cst.rg_commit_cb,
    )


async def _publish_stream_usage(
    cst: StreamCall, stream_usage: _usage_accounting._StreamUsage | None, full_reply: str = "", *, wait: bool
) -> None:
    record = _stream_usage_recorder(cst, stream_usage, full_reply)
    if record is not None and cst.native_persistence == "selected_durable_text":
        # Use the accounting loop's existing owner; a disconnected response cannot cancel this write.
        loop = asyncio.get_running_loop()
        done = loop.create_future()
        cst.stream_usage_done = done

        async def record_and_notify():
            try:
                await record()
            finally:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(done.set_result, None)

        if _llm_accounting.submit_accounting(record_and_notify):
            if cst.on_usage_claimed is not None:
                cst.on_usage_claimed()
        else:
            done.set_result(None)
    elif record is not None:
        _llm_accounting.submit_accounting(record)
    if wait and cst.stream_usage_done is not None:
        await asyncio.shield(cst.stream_usage_done)


def _selected_result_unverified() -> StopStreamWithError:
    return StopStreamWithError(
        message="Selected durable result could not be verified.",
        error_type="history_result_error",
        code="selected_durable_result_unverified",
    )


async def save_callback(
    cst: StreamCall,
    full_reply: str,
    tool_calls: list[dict[str, Any]] | None,
    function_call: dict[str, Any] | None,
    *,
    generation: dict[str, Any] | None = None,
    stream_usage: _usage_accounting._StreamUsage | None = None,
    provider_reasoning: str | None = None,
    visual_calls: VisualCalls | None = None,
):
    # The usage row and the token commit, once per stream, detached: a client drop or a failure during the
    # save below must not lose it (an early end records in _finalize_stream)
    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _emit_chat_run_first_completion_metric,
        _emit_chat_run_first_tool_path_metrics,
        _resolve_chat_autoexec_allow_catalog,
        _stream_generation_metadata,
        _structured_error_detail,
        get_chat_tool_timeout_ms,
        resolve_chat_max_tool_calls,
        should_attach_tool_idempotency,
        should_run_legacy_tool_autoexec,
        validate_structured_response,
    )

    selected = cst.native_persistence == "selected_durable_text"
    await _publish_stream_usage(cst, stream_usage, full_reply, wait=selected)
    saved_message_id: str | None = None
    tool_execution_payload: list[dict[str, Any]] | None = None
    structured_events: list[dict[str, Any]] = []
    if selected:
        if (
            not generation or generation.get("generation_status") not in {"complete", "length"}
            or generation.get("finish_reason") not in {None, "stop", "length"}
            or tool_calls or function_call or not full_reply
        ):
            raise _selected_result_unverified()
        full_reply_to_save, post_stream_blocked = await _moderation_pipeline._apply_stream_output_policies(
            cst, full_reply, enforce_resolved_action=True,
        )
        await _await_mandatory_moderation_audits(cst)
        if post_stream_blocked:
            raise StopStreamWithError(message="Output violates moderation policy", error_type="output_moderation_block")
        moonshot_reasoning = None
    else:
        full_reply_to_save, post_stream_blocked, moonshot_reasoning = await _moderation_pipeline.prepare_saved_stream_reply(
            full_reply, functools.partial(_moderation_pipeline._apply_stream_output_policies, cst), retain_reasoning=_retain_stream_reasoning(cst),
            provider_reasoning=provider_reasoning
            if provider_reasoning and _gateway.official_moonshot_chat_base_url(cst.selected_provider, cst.cleaned_args) else None,
        )

    scope = visual_calls.turn.scope if visual_calls and visual_calls.turn else None
    visible = False
    if scope and visual_calls and visual_calls.calls and not post_stream_blocked:
        visible = has_visible_answer(full_reply_to_save)
        if not visible and not tool_calls and not function_call:
            raise StopStreamWithError(message="Incomplete assistant response", error_type="incomplete_response")

    if cst.structured_request_context is not None:
        try:
            structured_metadata = validate_structured_response(
                raw_text=full_reply_to_save,
                structured_request_context=cst.structured_request_context,
            )
            structured_events.append(
                {
                    "event": "structured_result",
                    "data": structured_metadata,
                }
            )
        except (
            _structured_generation.StructuredGenerationCapabilityError,
            _structured_generation.StructuredGenerationParseError,
            _structured_generation.StructuredGenerationSchemaError,
        ) as structured_exc:
            structured_events.append(
                {
                    "event": "structured_error",
                    "data": _structured_error_detail(structured_exc),
                }
            )

    if callable(cst.on_stream_full_reply):
        try:
            maybe_result = cst.on_stream_full_reply(_knowledge_save.strip_reasoning_blocks(full_reply))
            if hasattr(maybe_result, "__await__"):
                await maybe_result
        except _CHAT_NONCRITICAL_EXCEPTIONS as stream_callback_err:
            _loguru.logger.debug(
                "on_stream_full_reply callback skipped error_type={}",
                type(stream_callback_err).__name__,
            )

    if not cst.stream_metrics_recorded:
        try:
            latency = _time.time() - cst.llm_start_time
            cst.metrics.track_llm_call(cst.selected_provider, cst.model, latency, success=True)
            if cst.provider_manager:
                cst.provider_attempt.record_success(cst.selected_provider, latency)
            cst.stream_metrics_recorded = True
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            pass

    _emit_chat_run_first_tool_path_metrics(
        cst.metrics,
        context=cst.run_first_metric_context,
        tool_calls=tool_calls,
        function_call=function_call,
    )
    _emit_chat_run_first_completion_metric(
        cst.metrics,
        context=cst.run_first_metric_context,
        outcome="blocked" if post_stream_blocked else "success",
    )

    if moonshot_reasoning and cst.client_moonshot_history:
        structured_events.append(_generation_metadata.moonshot_reasoning_event(moonshot_reasoning))

    if cst.should_persist and cst.final_conversation_id and not post_stream_blocked and (
        full_reply_to_save or tool_calls or function_call
    ):
        message_payload = _persistence_service.build_assistant_message_payload(
            character_card_for_context=cst.character_card_for_context,
            assistant_parent_message_id=cst.assistant_parent_message_id,
            content=full_reply_to_save,
            tool_calls=tool_calls,
            function_call=function_call,
            generation_metadata=_stream_generation_metadata(generation, model=cst.model, provider=cst.selected_provider),
            moonshot_reasoning=moonshot_reasoning,
        )
        try:
            saved_message_id = await _persistence_service.save_assistant_message(
                chat_db=cst.chat_db,
                conversation_id=cst.final_conversation_id,
                save_message_fn=cst.save_message_fn,
                payload=message_payload,
            )
        except Exception as error:
            if selected:
                raise _selected_result_unverified() from error
            raise
    if selected and not saved_message_id:
        raise _selected_result_unverified()

    if (
        not selected and not post_stream_blocked
        and should_run_legacy_tool_autoexec(cst.cleaned_args)
        and isinstance(tool_calls, list)
        and tool_calls
    ):
        try:
            req_user_id = None
            try:
                if cst.request is not None and hasattr(cst.request, "state"):
                    req_user_id = getattr(cst.request.state, "user_id", None)
            except _CHAT_NONCRITICAL_EXCEPTIONS:
                req_user_id = None

            requested_max_tool_calls = (
                cst.cleaned_args.get("_chat_max_tool_calls") if isinstance(cst.cleaned_args, dict) else None
            )
            autoexec_result = await _tool_auto_exec.execute_assistant_tool_calls(
                tool_calls=tool_calls,
                user_id=str(req_user_id) if req_user_id is not None else None,
                client_id=cst.client_id,
                max_tool_calls=resolve_chat_max_tool_calls(requested_max_tool_calls),
                timeout_ms=get_chat_tool_timeout_ms(),
                allow_catalog=_resolve_chat_autoexec_allow_catalog(cst.cleaned_args),
                attach_idempotency=should_attach_tool_idempotency(),
                idempotency_seed=str(cst.final_conversation_id) if cst.final_conversation_id else None,
            )
            tool_execution_payload = autoexec_result.event_payload().get("tool_results", [])

            if cst.should_persist and cst.final_conversation_id:
                await _persistence_service.save_tool_messages(
                    chat_db=cst.chat_db,
                    conversation_id=cst.final_conversation_id,
                    save_message_fn=cst.save_message_fn,
                    tool_messages=autoexec_result.tool_messages(),
                )
        except _CHAT_NONCRITICAL_EXCEPTIONS as autoexec_err:
            _loguru.logger.warning(
                "Streaming chat tool auto-execution skipped error_type={}",
                type(autoexec_err).__name__,
            )
    # The reply and its tool rows are the stream's last saves: publish the turn now (#3182). Bounded, never fails.
    await _sync_outbox_arming.drain_after_completion_save(cst.chat_db)
    # Audit success
    try:
        if cst.audit_service and cst.audit_context:
            await cst.audit_service.log_event(
                event_type=_unified_audit_service.AuditEventType.API_RESPONSE,
                context=cst.audit_context,
                action="chat_completion_success",
                result="success",
                metadata={
                    "conversation_id": cst.final_conversation_id,
                    "provider": cst.selected_provider,
                    "model": cst.model,
                    "streaming": True,
                },
            )
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        pass
    # Retry any failed first-output accounting at the last clean boundary,
    # then notify consumers that the complete stream succeeded.
    try:
        await _record_provider_output_once(cst)
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        await _record_clean_success_once(cst)
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        pass
    events: list[dict[str, Any]] = list(structured_events)
    if tool_execution_payload is not None:
        events.append(
            {
                "event": "tool_results",
                "data": {"tool_results": tool_execution_payload},
            }
        )
        if cst.loop_compat_enabled:
            seq = 1
            events.append(
                {
                    "event": "run_started",
                    "data": {"run_id": cst.loop_compat_run_id, "seq": seq},
                }
            )
            seq += 1
            if isinstance(tool_calls, list) and tool_calls:
                events.append(
                    {
                        "event": "tool_proposed",
                        "data": {"run_id": cst.loop_compat_run_id, "seq": seq, "tool_calls": tool_calls},
                    }
                )
                seq += 1
            events.append(
                {
                    "event": "tool_finished",
                    "data": {"run_id": cst.loop_compat_run_id, "seq": seq, "tool_results": tool_execution_payload},
                }
            )
            seq += 1
            events.append(
                {
                    "event": "run_complete",
                    "data": {"run_id": cst.loop_compat_run_id, "seq": seq},
                }
            )
    elif cst.loop_compat_enabled:
        events.extend(
            [
                {
                    "event": "run_started",
                    "data": {"run_id": cst.loop_compat_run_id, "seq": 1},
                },
                {
                    "event": "run_complete",
                    "data": {"run_id": cst.loop_compat_run_id, "seq": 2},
                },
            ]
        )

    if saved_message_id and visible and scope and visual_calls:
        # The native writer already checked the admitted input revision. Re-read the actor before release.
        from tldw_Server_API.app.core.Chat.completion_errors import _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS

        try:
            current = await asyncio.to_thread(cst.chat_db.conversation_store.get_conversation_by_id, cst.final_conversation_id)
            visual_calls.settled = (
                scope.owner_id == cst.client_id and scope.input_id == cst.assistant_parent_message_id
                and scope.owner_key == _persistence_service.native_history_owner_key(cst.request, cst.client_id)
                and scope.matches(current)
            )
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            _loguru.logger.debug("No verified visual binding at chat settlement")

    if events:
        return {
            "saved_message_id": saved_message_id,
            "events": events,
        }
    return saved_message_id


async def tracked_streaming_generator(cst: StreamCall):
    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _maybe_refund_streaming_rg,
        _selected_durable_stream_event_is_text,
    )

    async with cst.metrics.track_streaming(cst.final_conversation_id) as stream_tracker:
        _get_mod = cst.moderation_getter or _moderation_service.get_moderation_service
        cst.moderation = _get_mod()
        cst.req_user_id = None
        try:
            if cst.request is not None and hasattr(cst.request, "state"):
                cst.req_user_id = getattr(cst.request.state, "user_id", None)
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            cst.req_user_id = None
        cst.eff_policy = cst.moderation.get_effective_policy(str(cst.req_user_id) if cst.req_user_id is not None else cst.client_id, surface="chat.completions")

        cst.mandatory_moderation_audit_tasks = []
        cst.stream_id = _uuid.uuid4().hex
        cst.chunk_seq = 0

        cst.stream_holdback = ""
        visual_calls = None
        if cst.visual_turn:
            turn = cst.visual_turn
            if cst.selected_provider != cst.provider:
                turn = VisualTurn(turn.offer, None)
            yield _sse.sse_data(turn.mode_frame())
            visual_calls = VisualCalls(turn)
        if _streaming_utils.CHAT_STREAM_INCLUDE_METADATA and cst.final_conversation_id:
            metadata_payload = {
                "event": "tldw_metadata",
                "conversation_id": cst.final_conversation_id,
                "tldw_conversation_id": cst.final_conversation_id,
            }
            if cst.user_message_id:
                metadata_payload["tldw_user_message_id"] = cst.user_message_id
            if cst.system_message_id:
                metadata_payload["tldw_system_message_id"] = cst.system_message_id
            if cst.normalized_continuation_metadata:
                metadata_payload["tldw_continuation"] = cst.normalized_continuation_metadata
            yield _sse.sse_data(metadata_payload)
        try:
            cst.stream_buffer_limit = int(os.getenv("MODERATION_STREAM_BUFFER_CHARS", "1024"))
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            cst.stream_buffer_limit = 1024
        if cst.stream_buffer_limit < 0:
            cst.stream_buffer_limit = 0

        _out_transform = _ChoiceTransform(cst)

        async def _finalize_stream(
            *, success: bool, cancelled: bool, error: bool, stream_usage: _usage_accounting._StreamUsage | None = None
        ) -> None:
            if not success and not cst.stream_failure_recorded and not cst.stream_metrics_recorded:
                try:
                    latency = _time.time() - cst.llm_start_time
                    error_type = "stream_cancelled" if cancelled else "stream_error" if error else "stream_incomplete"
                    cst.metrics.track_llm_call(
                        cst.selected_provider,
                        cst.model,
                        latency,
                        success=False,
                        error_type=error_type,
                    )
                    if (
                        cst.provider_manager and error and not cancelled
                        and not isinstance(cst.stream_mod_state.get("pending_stop_error"), ModerationExecutionError)
                    ):
                        cst.provider_attempt.record_failure(cst.selected_provider, RuntimeError(error_type))
                    cst.stream_failure_recorded = True
                except _CHAT_NONCRITICAL_EXCEPTIONS:
                    pass
            if success:
                return
            if not (stream_usage and (stream_usage.usage is not None or stream_usage.chars)):
                # Nothing came back (the endpoint may be retrying this attempt): refund, as before (TASK-13953)
                await _maybe_refund_streaming_rg(cst.rg_refund_cb, cancelled=cancelled, error=error)
                return
            # Recorded and committed, never refunded: the stream was read (TASK-13953). Detached, because a
            # cancelled stream's teardown may cut any await here.
            await _publish_stream_usage(cst, stream_usage, wait=not cancelled and cst.native_persistence == "selected_durable_text")

        generator = create_chat_streaming_response(
            request=StreamingPipelineRequest(
                stream=cst.raw_stream_iter,
                conversation_id=cst.final_conversation_id,
                model_name=cst.model,
                visual_calls=visual_calls,
                save_callback=functools.partial(save_callback, cst, visual_calls=visual_calls),
                partial_save_callback=functools.partial(partial_save_callback, cst) if cst.keep_partial_replies else None,
                finalize_callback=_finalize_stream,
                on_first_output=functools.partial(_record_provider_output_once, cst),
                idle_timeout=_streaming_utils.STREAMING_IDLE_TIMEOUT,
                heartbeat_interval=_streaming_utils.HEARTBEAT_INTERVAL,
                text_transform=_out_transform,
                before_success_callback=functools.partial(_await_mandatory_moderation_audits, cst),
                system_message_id=cst.system_message_id,
                user_message_id=cst.user_message_id,
                continuation_metadata=cst.normalized_continuation_metadata,
                history_persistence_ack=bool(cst.native_persistence) or None,
                forward_usage_chunk=cst.forward_usage_chunk,
                capture_provider_reasoning=cst.capture_moonshot_reasoning or None,
                retain_reasoning=_retain_stream_reasoning(cst) or None,
                selected_text_event_is_supported=(
                    _selected_durable_stream_event_is_text if cst.native_persistence == "selected_durable_text" else None
                ),
                defer_provider_finish=True,
            ),
            stream_factory=_streaming_utils.create_streaming_response_with_timeout,
        )
        try:
            async with contextlib.aclosing(generator) as outgoing:
                async for chunk in outgoing:
                    if "heartbeat" in chunk:
                        stream_tracker.add_heartbeat()
                    else:
                        stream_tracker.add_chunk()
                    yield chunk
        finally:
            if cst.mandatory_moderation_audit_tasks:
                await asyncio.gather(*cst.mandatory_moderation_audit_tasks, return_exceptions=True)


def _remaining_provider_factory_timeout(cst: StreamCall) -> float:
    from tldw_Server_API.app.core.Chat.chat_service import _provider_factory_monotonic

    now = _provider_factory_monotonic()
    if cst.provider_factory_deadline is None:
        cst.provider_factory_deadline = now + cst.factory_budget_seconds
    return max(0.0, cst.provider_factory_deadline - now)


def _public_stream_error_payload(cst: StreamCall, value: Any) -> dict[str, Any]:
    if isinstance(value, _tool_execution_service.UnsupportedMultiChoiceToolAutoexecError):
        payload: dict[str, Any] = {
            "error": {
                "code": value.error_code,
                "type": value.error_code,
                "message": value.public_message,
            }
        }
    else:
        payload = _streaming_utils.provider_stream_error_payload(value)
    if _streaming_utils.CHAT_STREAM_INCLUDE_METADATA and cst.final_conversation_id:
        payload["conversation_id"] = cst.final_conversation_id
        payload["tldw_conversation_id"] = cst.final_conversation_id
        if cst.user_message_id:
            payload["tldw_user_message_id"] = cst.user_message_id
        if cst.system_message_id:
            payload["tldw_system_message_id"] = cst.system_message_id
        if cst.normalized_continuation_metadata:
            payload["tldw_continuation"] = cst.normalized_continuation_metadata
    return payload


async def _terminal_stream_error(cst: StreamCall, payload: dict[str, Any]) -> AsyncIterator[str]:
    yield _sse.sse_data(payload)
    yield _sse.sse_done()


def _refresh_params_sync(cst: StreamCall, target_provider: str) -> tuple[dict[str, Any], str | None]:
    """Resolve provider params inside a sync queue processor."""
    from tldw_Server_API.app.core.Chat.chat_service import _refresh_provider_params_bounded_sync

    refreshed: tuple[dict[str, Any], str | None] = _refresh_provider_params_bounded_sync(
        cst.refresh_provider_params,
        target_provider,
        functools.partial(_remaining_provider_factory_timeout, cst),
        cst.current_loop,
    )
    return refreshed


class _ProbeStream:
    """Own a half-open slot across the factory-to-consumer handoff."""

    def __init__(self, stream: Any, reservation: contextlib.ExitStack, upstream: _ProbeStream | None = None) -> None:
        self._upstream = upstream
        self._stream = stream
        self._reservation = reservation
        self._closed = False
        self._iterator: AsyncIterator[Any] | None = None

    def bind_body(self, body: AsyncIterator[str]) -> _ProbeStream:
        """Allow a response closed before its first read to return the same slot."""
        return _ProbeStream(body, self._reservation, upstream=self)

    def __aiter__(self) -> _ProbeStream:
        return self

    async def __anext__(self) -> Any:
        try:
            if self._iterator is None:
                self._iterator = (
                    self._stream.__aiter__()
                    if hasattr(self._stream, "__aiter__")
                    else _streaming.wrap_sync_stream(self._stream)
                )
            return await self._iterator.__anext__()
        except BaseException:
            self._reservation.close()
            raise

    async def aclose(self) -> None:
        """Release even when a late factory result is closed before its first read."""
        if self._closed:
            return
        self._closed = True
        try:
            source = self._iterator if self._iterator is not None else self._stream
            close = getattr(source, "aclose", None) or getattr(source, "close", None)
            if callable(close):
                await _streaming_utils.invoke_stream_close_bounded(close)
        finally:
            self._reservation.close()
            if self._upstream is not None:
                await self._upstream.aclose()


def _dispatch_stream(attempt: _provider_manager.ProviderAttempt, provider: str, factory: Callable[[], Any]) -> Any:
    """Reserve in the worker, including for a queued or fallback stream."""
    with attempt.reserve(provider) as reservation:
        stream = factory()
        if reservation is None:
            return stream
        if not hasattr(stream, "__aiter__") and not hasattr(stream, "__iter__"):
            return stream
        return _ProbeStream(stream, reservation.pop_all())


def _queued_processor(cst: StreamCall):
    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _CHAT_PROVIDER_REFRESH_EXCEPTIONS,
        _bound_provider_http_exception,
        _bound_provider_invocation_exception,
        _call_stream_factory_from_isolated_worker,
        _check_fallback_prompt_cost,
        _prepare_chat_fallback_request,
        _select_chat_fallback_provider,
        should_run_legacy_tool_autoexec,
    )

    local_start = _time.time()
    try:
        result = _call_stream_factory_from_isolated_worker(
            functools.partial(_dispatch_stream, cst.provider_attempt, cst.selected_provider, cst.llm_call_func),
            functools.partial(_remaining_provider_factory_timeout, cst),
        )
        if not hasattr(result, "__aiter__") and hasattr(result, "__iter__"):
            result = _streaming.wrap_sync_stream(result)
        if cst.selected_provider != cst.provider:
            with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
                cst.metrics.track_provider_fallback_success(
                    requested_provider=cst.provider,
                    selected_provider=cst.selected_provider,
                    streaming=True,
                    queued=True,
                )
        return result
    except (_exceptions.LLMQuotaExceededError, _exceptions.LLMPolicyRefusal):
        raise  # the user's limit or a policy refusal, not the provider's health: no failure, no fallback
    except Exception as proc_error:  # noqa: BLE001 - adapter trust boundary
        latency = _time.time() - local_start
        cst.metrics.track_llm_call(
            cst.selected_provider,
            cst.model,
            latency,
            success=False,
            error_type=type(proc_error).__name__,
        )
        cst.stream_failure_recorded = True
        if cst.provider_manager:
            if not isinstance(proc_error, _provider_manager.ProviderBusyError):
                cst.provider_attempt.record_failure(
                    cst.selected_provider,
                    _streaming_utils.sanitized_provider_stream_exception(proc_error),
                )
            fallback_provider = _select_chat_fallback_provider(cst, proc_error)
            if fallback_provider:
                _loguru.logger.warning(
                    f"Trying fallback provider {fallback_provider} after {cst.selected_provider} failed (queued)"
                )
                try:
                    refreshed_args, refreshed_model = _refresh_params_sync(cst, fallback_provider)
                    _prepare_chat_fallback_request(cst, fallback_provider, refreshed_args)
                except _CHAT_PROVIDER_REFRESH_EXCEPTIONS as refresh_error:
                    if not isinstance(refresh_error, _byok_runtime.ByokResolutionError):
                        cst.provider_manager.record_failure(
                            fallback_provider,
                            _streaming_utils.sanitized_provider_stream_exception(refresh_error),
                        )
                    _exceptions.raise_detached_error(
                        _bound_provider_http_exception(refresh_error)
                    )
                # The queue emits a trusted tool rejection before evaluating fallback cost.
                try:
                    _tool_execution_service.ensure_tool_autoexec_supports_request(
                        cleaned_args=refreshed_args,
                        should_run_tool_autoexec=should_run_legacy_tool_autoexec,
                    )
                except _tool_execution_service.UnsupportedMultiChoiceToolAutoexecError as guard_error:
                    return iter(
                        [
                            _streaming_utils.trusted_local_stream_error_frame(
                                guard_error.error_code
                            )
                        ]
                    )
                _check_fallback_prompt_cost(refreshed_args, fallback_provider, refreshed_model or cst.model, streaming=True)
                cst.model = refreshed_model or cst.model
                def llm_call_func_fb():
                    return _gateway.perform_chat_api_call(**refreshed_args, llm_surface="chat.completions")
                try:
                    result = _call_stream_factory_from_isolated_worker(
                        functools.partial(_dispatch_stream, cst.provider_attempt, fallback_provider, llm_call_func_fb),
                        functools.partial(_remaining_provider_factory_timeout, cst),
                    )
                    if not hasattr(result, "__aiter__") and hasattr(result, "__iter__"):
                        result = _streaming.wrap_sync_stream(result)
                    cst.cleaned_args = refreshed_args
                    cst.selected_provider = fallback_provider
                    cst.stream_failure_recorded = False
                    cst.usage_credential_source = _llm_call_context.call_credential_source(refreshed_args)
                    # Update run-first metric context to reflect fallback provider/model
                    if cst.run_first_metric_context is not None:
                        cst.run_first_metric_context["provider"] = str(fallback_provider or "").strip() or "unknown"
                        cst.run_first_metric_context["model"] = str(cst.model or "").strip() or "unknown"
                    cst.llm_call_func = llm_call_func_fb
                    with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
                        cst.metrics.track_provider_fallback_success(
                            requested_provider=cst.provider,
                            selected_provider=fallback_provider,
                            streaming=True,
                            queued=True,
                        )
                    return result
                except (_exceptions.LLMQuotaExceededError, _exceptions.LLMPolicyRefusal):
                    raise  # the user's refusal, not the fallback provider's health (TASK-13955)
                except _CHAT_NONCRITICAL_EXCEPTIONS as fallback_error:
                    if not isinstance(fallback_error, _provider_manager.ProviderBusyError):
                        cst.provider_attempt.record_failure(
                            fallback_provider,
                            _streaming_utils.sanitized_provider_stream_exception(fallback_error),
                        )
                    _exceptions.raise_detached_error(
                        _bound_provider_invocation_exception(fallback_error)
                    )
        _exceptions.raise_detached_error(_bound_provider_invocation_exception(proc_error))


async def _channel_stream(cst: StreamCall):
    from tldw_Server_API.app.core.Chat.chat_service import _CHAT_NONCRITICAL_EXCEPTIONS

    graceful_end = False
    try:
        while True:
            try:
                # Add timeout to prevent indefinite hang if producer crashes
                # without sending the sentinel None value
                item = await asyncio.wait_for(
                    cst.stream_channel.get(),
                    timeout=float(_streaming_utils.STREAMING_IDLE_TIMEOUT)
                )
            except asyncio.TimeoutError:
                _loguru.logger.warning(
                    "Stream channel get timed out after {}s - "
                    "producer may have crashed without sending sentinel",
                    _streaming_utils.STREAMING_IDLE_TIMEOUT
                )
                try:
                    if cst.queue_future is not None and not cst.queue_future.done():
                        cst.queue_future.cancel()
                except _CHAT_NONCRITICAL_EXCEPTIONS:
                    pass
                try:
                    while True:
                        cst.stream_channel.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                yield _sse.sse_data(_public_stream_error_payload(cst, 'provider_unavailable'))
                break
            if item is None:
                graceful_end = True
                break
            if isinstance(item, _request_queue.QueueStreamTerminalError):
                yield (
                    _sse.sse_data(_public_stream_error_payload(cst, item.code))
                )
                yield _sse.sse_done()
                break
            yield item
    except asyncio.CancelledError:
        _loguru.logger.info(
            "Queued stream consumer cancelled for request {}; cancelling queued job",
            cst.queue_request_id,
        )
        raise
    finally:
        # Pragmatic disconnect handling: cancel queued producer immediately so
        # workers do not remain blocked waiting on a full channel.
        if not graceful_end:
            with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
                if cst.queue_future is not None and not cst.queue_future.done():
                    cst.queue_future.cancel()
            with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
                while True:
                    try:
                        cst.stream_channel.get_nowait()
                    except asyncio.QueueEmpty:
                        break


async def _produce(cst: StreamCall):
    from tldw_Server_API.app.core.Chat.chat_service import _CHAT_NONCRITICAL_EXCEPTIONS

    try:
        async for ln in cst.streaming_generator:
            if not ln:
                continue
            if _sse.is_done_line(ln):
                # Suppress provider DONE; emit unified DONE immediately and stop producing
                if not cst.done_seen:
                    await cst.sse_stream.done()
                    cst.done_seen = True
                break
            if _streaming_utils.is_trusted_local_stream_frame(ln):
                # This marker is created only after raw provider frames pass
                # through the adapter sanitizer. Preserve its identity across
                # the unified queue; ASGI encoding removes it before delivery.
                await cst.sse_stream._enqueue(ln)
            else:
                await cst.sse_stream.send_raw_sse_line(ln)
        if not cst.done_seen:
            await cst.sse_stream.done()
    except asyncio.CancelledError:
        raise
    except _CHAT_NONCRITICAL_EXCEPTIONS as e:
        # As a safeguard; tracked_streaming_generator typically yields error frames itself
        normalized_error = _streaming_utils.normalize_provider_stream_error(e)
        code = normalized_error.code if normalized_error else "provider_unavailable"
        await cst.sse_stream.error(
            code,
            _streaming_utils.provider_stream_error_payload(code)["error"]["message"],
            force=True,
        )
    finally:
        await _streaming_utils.invoke_stream_close_bounded(cst.streaming_generator.aclose)


async def _gen(cst: StreamCall):
    prod = asyncio.create_task(_produce(cst))
    try:
        async for line in cst.sse_stream.iter_sse():
            yield line
    finally:
        await _streaming_utils.cancel_stream_tasks_bounded([prod])


async def start_queued_stream(cst: StreamCall) -> None:
    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        _attach_queue_future_logger,
        _mark_trusted_local_chat_signal,
        _queue_token_estimate,
    )

    try:
        _maxsz_raw = os.getenv("CHAT_STREAM_CHANNEL_MAXSIZE")
        if not _maxsz_raw:
            from tldw_Server_API.app.core.config import load_comprehensive_config
            _cp = load_comprehensive_config()
            _maxsz_raw = _cp.get('Chat-Module', 'chat_stream_channel_maxsize', fallback='100') if _cp else '100'
        stream_channel_maxsize = int(str(_maxsz_raw))
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        stream_channel_maxsize = 100
    cst.stream_channel = _request_queue.QueueStreamChannel(
        maxsize=stream_channel_maxsize
    )
    est_tokens_for_queue = _queue_token_estimate(cst.request_json, cst.estimated_request_tokens)

    if cst.queue_for_exec is None:
        raise RuntimeError("Streaming request queue is unavailable")
    cst.queue_request_id = cst.queue_request_id or _chat_exceptions.get_request_id() or "unknown"
    try:
        cst.queue_future = await cst.queue_for_exec.enqueue(
            request_id=cst.queue_request_id,
            request_data={"endpoint": "/api/v1/chat/completions", "mode": "stream"},
            client_id=str(cst.client_id),
            priority=_request_queue.RequestPriority.HIGH,
            estimated_tokens=est_tokens_for_queue,
            processor=functools.partial(_queued_processor, cst),
            processor_args=(),
            processor_kwargs={},
            streaming=True,
            stream_channel=cst.stream_channel,
            stream_factory_timeout=cst.factory_budget_seconds,
        )
        _attach_queue_future_logger(cst.queue_future, cst.queue_request_id)
    except (ValueError, TimeoutError) as admission_error:
        with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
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

    cst.raw_stream_iter = _channel_stream(cst)


def record_stream_http_error(cst: StreamCall, he, local_signal_kind) -> None:
    cst.metrics.track_llm_call(
        cst.selected_provider,
        cst.model,
        _time.time() - cst.llm_start_time,
        success=False,
        error_type=type(he).__name__,
    )
    cst.error_payload = _public_stream_error_payload(cst, he)
    if (
        he.status_code == _fastapi.status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        and local_signal_kind == "prompt_cost_guardrail"
        and isinstance(he.detail, dict)
        and he.detail.get("code") == "prompt_cost_guardrail_block"
        and he.detail.get("type") == "prompt_cost_guardrail_block"
    ):
        cst.error_payload["error"] = {
            "code": "prompt_cost_guardrail_block",
            "type": "prompt_cost_guardrail_block",
            "message": "Prompt cost guardrail blocked request before provider dispatch.",
        }


def build_stream_error_response(cst: StreamCall, he, local_signal_kind) -> None:
    from tldw_Server_API.app.core.Chat.chat_service import _mark_trusted_local_chat_signal

    cst.response = _responses.StreamingResponse(
        _terminal_stream_error(cst, cst.error_payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
    if (
        he.status_code == _fastapi.status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
        and local_signal_kind == "prompt_cost_guardrail"
    ):
        _mark_trusted_local_chat_signal(cst.response, "prompt_cost_guardrail")


async def run_streaming_call(cst: StreamCall) -> _responses.StreamingResponse:
    """Run one streaming call."""

    from tldw_Server_API.app.core.Chat.chat_service import (
        _CHAT_NONCRITICAL_EXCEPTIONS,
        PROVIDER_STREAM_FACTORY_TIMEOUT_SECONDS,
        _bound_provider_http_exception,
        _call_stream_factory_bounded,
        _check_fallback_prompt_cost,
        _emit_chat_run_first_completion_metric,
        _emit_chat_run_first_rollout_metrics,
        _maybe_refund_streaming_rg,
        _prepare_chat_fallback_request,
        _prepare_chat_request,
        _refresh_provider_params_bounded,
        _select_chat_fallback_provider,
        queue_is_active,
        should_run_legacy_tool_autoexec,
        trusted_local_chat_signal_kind,
    )

    cst.llm_start_time = _time.time()
    cst.usage_credential_source = _llm_call_context.call_credential_source(cst.cleaned_args)  # whose key the reply ran on, for the usage row
    cst.factory_budget_seconds = (
        PROVIDER_STREAM_FACTORY_TIMEOUT_SECONDS
        if cst.provider_factory_timeout is None
        else max(0.0, float(cst.provider_factory_timeout))
    )
    cst.provider_factory_deadline = None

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
        streaming=True,
    )
    cst.provider_attempt = _provider_manager.ProviderAttempt(cst.provider_manager)
    cst.stream_metrics_recorded = False
    cst.stream_failure_recorded = False
    cst.stream_usage_recorded = False  # one usage row per stream, however it ends (TASK-13953)
    cst.stream_usage_done = None
    cst.raw_stream_iter = None
    cst.queue_for_exec = None
    cst.queue_future = None
    queue_enabled = False

    try:
        _prepare_chat_request(cst, streaming=True)
        try:
            cst.queue_for_exec = _request_queue.get_request_queue()
        except _CHAT_NONCRITICAL_EXCEPTIONS:
            cst.queue_for_exec = None
        queue_enabled = (
            cst.queue_execution_enabled
            and cst.queue_for_exec is not None
            and queue_is_active(cst.queue_for_exec)
        )

        if queue_enabled:
            # Submit streaming job to the queue and bridge chunks via channel
            # Bounded per-request channel for queued streaming; size is configurable via config.txt
            await start_queued_stream(cst)
        else:
            # Execute provided LLM call function in a worker to avoid blocking the loop.
            # llm_call_func is a sync callable (partial of perform_chat_api_call or a mock).
            cst.raw_stream_iter = await _call_stream_factory_bounded(
                functools.partial(_dispatch_stream, cst.provider_attempt, cst.selected_provider, cst.llm_call_func),
                timeout=_remaining_provider_factory_timeout(cst),
            )
            if cst.selected_provider != cst.provider:
                with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
                    cst.metrics.track_provider_fallback_success(
                        requested_provider=cst.provider,
                        selected_provider=cst.selected_provider,
                        streaming=True,
                        queued=False,
                    )
    except asyncio.CancelledError:
        raise
    except _fastapi.HTTPException as he:
        _emit_chat_run_first_completion_metric(
            cst.metrics,
            context=cst.run_first_metric_context,
            outcome="error",
        )
        local_signal_kind = trusted_local_chat_signal_kind(he)
        if local_signal_kind == "queue_admission":
            raise
        record_stream_http_error(cst, he, local_signal_kind)
        await _maybe_refund_streaming_rg(cst.rg_refund_cb, cancelled=False, error=True)
        if isinstance(he, (_exceptions.LLMQuotaExceededError, _exceptions.LLMPolicyRefusal)):
            raise  # quota (§4b) or policy refusal: the caller gets its 402/400, not a provider-style error frame
        build_stream_error_response(cst, he, local_signal_kind)
        return cst.response
    except _CHAT_NONCRITICAL_EXCEPTIONS as e:
        cst.metrics.track_llm_call(
            cst.selected_provider,
            cst.model,
            _time.time() - cst.llm_start_time,
            success=False,
            error_type=type(e).__name__,
        )
        cst._fallback_stream_ok = False
        if cst.provider_manager and not queue_enabled:
            if not isinstance(e, _provider_manager.ProviderBusyError):
                cst.provider_attempt.record_failure(
                    cst.selected_provider,
                    _streaming_utils.sanitized_provider_stream_exception(e),
                )
            # Only fallback on upstream/server errors; skip fallback for client/config errors
            cst.fallback_provider = _select_chat_fallback_provider(cst, e)
            if cst.fallback_provider:
                _loguru.logger.warning(f"Trying fallback provider {cst.fallback_provider} after {cst.selected_provider} failed")
                try:
                    cst.refreshed_args, cst.refreshed_model = await _refresh_provider_params_bounded(
                        cst.refresh_provider_params,
                        cst.fallback_provider,
                        functools.partial(_remaining_provider_factory_timeout, cst),
                    )
                    _prepare_chat_fallback_request(cst, cst.fallback_provider, cst.refreshed_args)
                except _CHAT_NONCRITICAL_EXCEPTIONS as refresh_error:
                    cst.provider_manager.record_failure(
                        cst.fallback_provider,
                        _streaming_utils.sanitized_provider_stream_exception(refresh_error),
                    )
                    if isinstance(refresh_error, _fastapi.HTTPException):
                        bounded_error = _bound_provider_http_exception(refresh_error)
                        if bounded_error is not refresh_error:
                            _exceptions.raise_detached_error(bounded_error)
                    raise
                try:
                    _check_fallback_prompt_cost(cst.refreshed_args, cst.fallback_provider, cst.refreshed_model or cst.model, streaming=True)
                    _tool_execution_service.ensure_tool_autoexec_supports_request(
                        cleaned_args=cst.refreshed_args,
                        should_run_tool_autoexec=should_run_legacy_tool_autoexec,
                    )
                except _fastapi.HTTPException as guard_error:
                    _emit_chat_run_first_completion_metric(
                        cst.metrics,
                        context=cst.run_first_metric_context,
                        outcome="error",
                    )
                    await _maybe_refund_streaming_rg(cst.rg_refund_cb, cancelled=False, error=True)
                    return _responses.StreamingResponse(
                        _terminal_stream_error(
                            cst,
                            _public_stream_error_payload(cst, guard_error)
                        ),
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache, no-transform",
                            "X-Accel-Buffering": "no",
                        },
                    )
                cst.cleaned_args = cst.refreshed_args
                cst.usage_credential_source = _llm_call_context.call_credential_source(cst.cleaned_args)
                cst.model = cst.refreshed_model or cst.model
                fallback_start_time = _time.time()
                def llm_call_func_fb():
                    return _gateway.perform_chat_api_call(**cst.cleaned_args, llm_surface="chat.completions")
                try:
                    cst.raw_stream_iter = await _call_stream_factory_bounded(
                        functools.partial(
                            _dispatch_stream, cst.provider_attempt, cst.fallback_provider, llm_call_func_fb
                        ),
                        timeout=_remaining_provider_factory_timeout(cst),
                    )
                    fallback_latency = _time.time() - fallback_start_time
                    cst.metrics.track_llm_call(cst.fallback_provider, cst.model, fallback_latency, success=True)
                    cst.selected_provider = cst.fallback_provider
                    cst.run_first_metric_context = _emit_chat_run_first_rollout_metrics(
                        cst.metrics,
                        cleaned_args=cst.cleaned_args,
                        provider=cst.selected_provider,
                        model=cst.model,
                        streaming=True,
                    )
                    cst.llm_call_func = llm_call_func_fb
                    cst._fallback_stream_ok = True
                    # Explicit telemetry for direct (non-queued) streaming fallback success
                    with contextlib.suppress(*_CHAT_NONCRITICAL_EXCEPTIONS):
                        cst.metrics.track_provider_fallback_success(
                            requested_provider=cst.provider,
                            selected_provider=cst.fallback_provider,
                            streaming=True,
                            queued=False,
                        )
                except (_exceptions.LLMQuotaExceededError, _exceptions.LLMPolicyRefusal):
                    raise  # the user's refusal, not the fallback provider's health (TASK-13955)
                except _CHAT_NONCRITICAL_EXCEPTIONS as fallback_error:
                    if not isinstance(fallback_error, _provider_manager.ProviderBusyError):
                        cst.provider_attempt.record_failure(
                            cst.fallback_provider,
                            _streaming_utils.sanitized_provider_stream_exception(fallback_error),
                        )
                    if isinstance(fallback_error, _fastapi.HTTPException):
                        bounded_error = _bound_provider_http_exception(fallback_error)
                        if bounded_error is not fallback_error:
                            _exceptions.raise_detached_error(bounded_error)
                    raise

        if not cst._fallback_stream_ok:
            _emit_chat_run_first_completion_metric(
                cst.metrics,
                context=cst.run_first_metric_context,
                outcome="error",
            )

            cst.error_payload = _public_stream_error_payload(cst, e)
            await _maybe_refund_streaming_rg(cst.rg_refund_cb, cancelled=False, error=True)
            return _responses.StreamingResponse(
                _terminal_stream_error(cst, cst.error_payload),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                },
            )

    if not (hasattr(cst.raw_stream_iter, "__aiter__") or hasattr(cst.raw_stream_iter, "__iter__")):
        raise _fastapi.HTTPException(status_code=_fastapi.status.HTTP_502_BAD_GATEWAY, detail="Provider did not return a valid stream.")

    cst.stream_mod_state = {
        "block_logged": False,
        "redact_logged": False,
        "block_capture_logged": False,
        "redact_capture_logged": False,
        "warn_capture_logged": False,
    }
    cst.provider_output_recorded = False
    cst.provider_output_lock = asyncio.Lock()
    cst.clean_success_recorded = False
    cst.clean_success_lock = asyncio.Lock()

    cst.loop_compat_enabled = False
    cst.loop_compat_run_id = str(cst.final_conversation_id or f"run_{_uuid.uuid4().hex[:12]}")
    try:
        if cst.request is not None:
            cst.loop_compat_enabled = _testing.is_truthy(cst.request.headers.get("X-TLDW-Loop-Compat"))
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        cst.loop_compat_enabled = False

    # Partial replies are kept only for turns admitted through native history
    # selection, where the server owns settlement. Other save_to_db clients
    # retry an unanswered turn with tldw_retry_failed_turn, and that contract
    # needs the failed turn to have no saved reply.
    selected = cst.native_persistence == "selected_durable_text"
    cst.keep_partial_replies = bool(cst.should_persist and cst.native_persistence and not selected)

    cst.client_moonshot_history = not cst.should_persist and cst.cleaned_args.get("_chat_moonshot_reasoning_history") is True
    cst.capture_moonshot_reasoning = not selected and (
        bool(cst.should_persist and cst.final_conversation_id) or cst.client_moonshot_history
    )

    cst.streaming_generator = tracked_streaming_generator(cst)

    # Feature-flagged: route through unified SSE abstraction for pilot
    try:
        use_unified = _testing.is_truthy(os.getenv("STREAMS_UNIFIED", "0"))
    except _CHAT_NONCRITICAL_EXCEPTIONS:
        use_unified = False

    if use_unified:
        # Use SSEStream to standardize lifecycle + metrics; forward lines from the
        # existing tracked generator, filtering provider [DONE] and emitting our own.
        from tldw_Server_API.app.core.Streaming.streams import SSEStream

        cst.sse_stream = SSEStream(
            labels={"component": "chat", "endpoint": "chat_completions_stream"},
            provider_control_passthru=True,
        )
        cst.done_seen = False

        body = _gen(cst)
        return _responses.StreamingResponse(
            cst.raw_stream_iter.bind_body(body) if isinstance(cst.raw_stream_iter, _ProbeStream) else body,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    body = cst.streaming_generator
    return _responses.StreamingResponse(
        cst.raw_stream_iter.bind_body(body) if isinstance(cst.raw_stream_iter, _ProbeStream) else body,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# late imports: moved code reads these at call time (TASK-13950.25 R5)
from tldw_Server_API.app.core.Chat import moderation_pipeline as _moderation_pipeline
