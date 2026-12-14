"""Execution-side helpers of the chat completion use cases (TASK-13950.26)."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
import uuid
from contextlib import aclosing
from functools import partial
from typing import Any, Callable, Protocol

from anyio import CancelScope
from fastapi import HTTPException, Request, status
from loguru import logger
from starlette.responses import JSONResponse, Response

import tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_telemetry as _persona_exemplar_telemetry
import tldw_Server_API.app.core.Chat.chat_service as _chat_service
import tldw_Server_API.app.core.Chat.provider_manager as _provider_manager
import tldw_Server_API.app.core.Chat.request_queue as _request_queue
import tldw_Server_API.app.core.Chat.sync_outbox_arming as _sync_outbox_arming
import tldw_Server_API.app.core.LLM_Calls.gateway as _gateway
import tldw_Server_API.app.core.Metrics.metrics_logger as _metrics_logger
import tldw_Server_API.app.core.Moderation.moderation_service as _moderation_service
import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as _llm_provider_overrides
import tldw_Server_API.app.core.testing as _testing
from tldw_Server_API.app.core.Chat import completion_stream_response as _stream_response
from tldw_Server_API.app.core.Chat.call_state import ChatCompletionCall
from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAuthenticationError,
    ChatConfigurationError,
    ProviderCredentialTerminalError,
)
from tldw_Server_API.app.core.Chat.chat_service import (
    queue_is_active,
    trusted_local_chat_signal_kind,
)
from tldw_Server_API.app.core.Chat.completion_errors import (
    _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS,
    _provider_credential_error_code,
    _provider_credential_http_exception,
    _provider_credential_http_exception_for_code,
)
from tldw_Server_API.app.core.Chat.completion_persona import (
    _build_persona_alias_deprecation_headers,
    _persist_persona_chat_reply_if_enabled,
    _record_persona_telemetry_hooks,
)
from tldw_Server_API.app.core.Chat.persistence_service import native_stream_persistence
from tldw_Server_API.app.core.Chat.request_queue import RequestPriority
from tldw_Server_API.app.core.Chat.streaming_utils import sanitized_provider_stream_exception
from tldw_Server_API.app.core.exceptions import raise_detached_error
from tldw_Server_API.app.core.LLM_Calls.provider_results import normalize_provider_stream_error
from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import (
    extract_latest_user_turn_text as _extract_latest_user_turn_text,
)
from tldw_Server_API.app.core.LLM_Calls.sse import is_done_line, sse_data, sse_done
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import get_llm_provider_overrides_snapshot
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime
from tldw_Server_API.app.core.testing import is_truthy as _shared_is_truthy
from tldw_Server_API.app.core.Usage.llm_call_context import (
    USER_KEY_SOURCE,
    call_credential_source,
    with_llm_call_context,
)

_MEDIA_SOURCE_FIELD = "tldw_media_source_sha256"
_ORIGINAL_PERFORM_CHAT_API_CALL = _gateway.perform_chat_api_call


class _StreamingBillingRecorder(Protocol):
    def record_actual(self, units: int) -> None: ...

    async def settle_actual(self, units: int) -> None: ...


def _build_streaming_commit_cb(
    rg_handle_id: str | None,
    request: Request | None,
    billing_enforcer: _StreamingBillingRecorder | None,
    billing_org_id: int | None,
) -> Callable[[int], Any] | None:
    """Build the rg_commit_cb for streaming chat that handles both RG and billing.

    The callback is invoked by chat_service when the stream finishes with the
    recorded token count: the provider's usage chunk when it sent one, else the
    estimate. The callback and context finalizer share the billing settlement
    so that either may finish first. The caller awaits both the billing write
    and the resource governor commit.
    """
    if not rg_handle_id and not billing_enforcer:
        return None

    def _commit(total: int) -> Any:
        tokens = int(total)

        # Build an async wrapper that performs the durable ledger write
        # and the RG governor commit.  The caller checks for __await__
        # and awaits the result if present.
        rg_coro = None
        if rg_handle_id and request is not None:
            gov = getattr(request.app.state, "rg_governor", None)
            if gov is not None:
                rg_coro = gov.commit(rg_handle_id, actuals={"tokens": tokens})

        needs_durable = (
            billing_enforcer is not None
            and billing_org_id is not None
            and tokens > 0
        )

        if not needs_durable and rg_coro is None:
            return None

        async def _durable_and_rg() -> None:
            # Durable cost-units ledger write so streaming usage persists
            # across cache expiry / server restart.
            if needs_durable and billing_enforcer is not None:
                try:
                    billing_enforcer.record_actual(tokens)
                    await billing_enforcer.settle_actual(tokens)
                except Exception as exc:
                    logger.warning(
                        "Billing streaming durable ledger write failed (fail-open): "
                        "org_id={}, category=LLM_TOKENS_MONTH, tokens={}, error={}",
                        billing_org_id, tokens, exc,
                    )
            if rg_coro is not None:
                await rg_coro

        return _durable_and_rg()

    return _commit


def _extract_text_from_message_content(content: Any) -> str:
    """Extract text content from OpenAI-style message payload content."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    text_val = part.get("text")
                    if isinstance(text_val, str) and text_val.strip():
                        text_parts.append(text_val.strip())
                continue
            part_type = getattr(part, "type", None)
            if part_type == "text":
                text_val = getattr(part, "text", None)
                if isinstance(text_val, str) and text_val.strip():
                    text_parts.append(text_val.strip())
        return "\n".join(text_parts).strip()
    return ""


def _queued_execution_enabled(deps: Any) -> bool:
    """Return whether queued execution is enabled for chat completions."""
    return bool(deps.QUEUED_EXECUTION)


def _build_test_mode_mermaid_response() -> str:
    """Return deterministic Mermaid content for workspace-style mind map prompts."""
    return (
        "mindmap\n"
        "  root((Research Workspace))\n"
        "    Governance\n"
        "      Review Board\n"
        "      Escalation Paths\n"
        "    Evidence Review\n"
        "      Citations\n"
        "      Freshness Checks\n"
        "    Delivery\n"
        "      Milestones\n"
        "      Rollout Plan\n"
    )


def _build_test_mode_markdown_table_response(user_text: str) -> str:
    """Return deterministic markdown table content for workspace table prompts."""
    source_hint = "Program Alpha"
    if "beta" in user_text.lower():
        source_hint = "Program Alpha and Program Beta"
    return (
        "| Topic | Detail | Source |\n"
        "| --- | --- | --- |\n"
        f"| Governance | Review board, named owners, and escalation paths | {source_hint} |\n"
        f"| Evidence | Citations, contradiction checks, and freshness reviews | {source_hint} |\n"
        f"| Delivery | Milestones, staged rollout checkpoints, and operator training | {source_hint} |\n"
    )


def _get_message_role(message: Any) -> Any:
    """Return message role for dict and object payloads."""
    if isinstance(message, dict):
        return message.get("role")
    return getattr(message, "role", None)


def _get_message_content(message: Any) -> Any:
    """Return message content for dict and object payloads."""
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _build_test_mode_chat_response(
    messages_payload: list[Any],
    *,
    system_message: str | None = None,
) -> str:
    """Return deterministic content for test-mode mock provider calls."""
    system_parts: list[str] = []
    if isinstance(system_message, str) and system_message.strip():
        system_parts.append(system_message.strip())
    system_parts.extend(
        _extract_text_from_message_content(_get_message_content(msg))
        for msg in messages_payload
        if _get_message_role(msg) == "system"
    )
    system_text = "\n".join(part for part in system_parts if part).lower()
    user_text = _extract_latest_user_turn_text(messages_payload)

    if "mermaid mindmap syntax" in system_text or "mind map generator" in system_text:
        return _build_test_mode_mermaid_response()

    if "markdown table" in system_text and "pipe delimiters" in system_text:
        return _build_test_mode_markdown_table_response(user_text)

    if user_text:
        return f"Mock response: {user_text}"
    return "Mock response from test mode"


def _extract_assistant_text_from_completion_payload(payload: dict[str, Any]) -> str:
    """Extract first assistant message text from a non-stream completion payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return ""
    message_block = first_choice.get("message")
    if not isinstance(message_block, dict):
        return ""
    return _extract_text_from_message_content(message_block.get("content"))


def _client_asked_for_stream_usage(request_data: Any) -> bool:
    """Whether the client asked for a stream's usage chunk (OpenAI's ``stream_options.include_usage``).

    The OpenAI SDKs send ``stream_options`` at the top level of the body; other clients may put it in ``extra_body``.
    """
    extra_body = getattr(request_data, "extra_body", None)
    for options in (
        (getattr(request_data, "model_extra", None) or {}).get("stream_options"),
        extra_body.get("stream_options") if isinstance(extra_body, dict) else None,
    ):
        if isinstance(options, dict) and options.get("include_usage") is True:
            return True
    return False


async def execute_chat_completion(state: ChatCompletionCall, deps: Any, *, llm_surface: str) -> Response:
    """Run the call: choose the provider, build the LLM call and its hooks, then stream or answer in full."""
    await _select_chat_provider_and_queue(state, deps)
    _build_chat_llm_call(state, llm_surface)
    _build_chat_stream_hooks(state)
    if state.request_data.stream:
        return await _run_chat_stream_branch(state, deps, llm_surface)
    return await _run_chat_non_stream_branch(state, deps, llm_surface)


async def _select_chat_provider_and_queue(state: ChatCompletionCall, deps: Any) -> None:
    """Pick the provider by health, rebuild the call parameters for a fallback, and pass the request queue's admission."""
    rebuild_call_params_for_provider = state.rebuild_call_params_for_provider

    state.provider_manager = _provider_manager.get_provider_manager()
    state.selected_provider = state.provider

    if state.provider_manager:
        disabled_overrides = {
            name
            for name, override in get_llm_provider_overrides_snapshot().items()
            if override.is_enabled is False
        }
        # Check if the requested provider is healthy first
        # Use the circuit breaker check if the provider is registered
        if (
            state.provider in state.provider_manager.circuit_breakers
            and state.provider_manager.circuit_breakers[state.provider].can_attempt_call()
        ):
            state.selected_provider = state.provider
            logger.info(f"Using requested provider {state.selected_provider} (health check passed)")
        elif state.allow_provider_fallback_for_request:
            # Only try alternative providers if fallback is enabled
            healthy_provider = state.provider_manager.get_available_provider(
                exclude=[state.provider, *sorted(disabled_overrides)]
            )
            if healthy_provider:
                state.selected_provider = healthy_provider
                logger.warning(
                    f"Requested provider {state.provider} is unhealthy or not registered, using {state.selected_provider} instead (fallback enabled)"
                )
            else:
                state.selected_provider = state.provider
                logger.warning(f"No healthy providers available, using {state.provider} anyway")
        else:
            # Fallback disabled - use requested provider even if unhealthy
            state.selected_provider = state.provider
            logger.info(
                f"Using requested provider {state.selected_provider} (fallback disabled, health check not performed)"
            )

    # Update provider in cleaned_args
    # Note: chat_api_call expects 'api_endpoint', not 'api_provider'
    # Update the api_endpoint with the selected provider after health check
    state.cleaned_args["api_endpoint"] = state.selected_provider
    if state.selected_provider != state.provider:
        try:
            state.refreshed_args, state.refreshed_model = await rebuild_call_params_for_provider(state.selected_provider)
            state.override_error = _llm_provider_overrides.validate_provider_override(state.selected_provider, state.refreshed_model or state.model, allowlist=call_credential_source(state.refreshed_args) != USER_KEY_SOURCE)
            if state.override_error:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=state.override_error)
            state.cleaned_args = state.refreshed_args
            state.model = state.refreshed_model or state.model
        except HTTPException:
            raise
        except (
            ByokResolutionError,
            ChatAuthenticationError,
            ChatConfigurationError,
        ) as refresh_exc:
            raise_detached_error(_provider_credential_http_exception(refresh_exc))
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as refresh_exc:
            logger.error(
                "Failed to rebuild call params for fallback provider={} error_type={}",
                state.selected_provider,
                type(refresh_exc).__name__,
            )
            raise_detached_error(
                HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Fallback provider initialization failed. Please retry.",
                )
            )

    # Request Queue Integration (Admission control / backpressure)
    # ------------------------------------------------------------------------
    is_test_mode_flag = _testing.is_test_mode()
    try:
        queue_candidate = _request_queue.get_request_queue()
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        queue_candidate = None

    queue = None
    if queue_candidate is not None:
        if is_test_mode_flag:
            allow_queue_env = _shared_is_truthy(os.getenv("FORCE_CHAT_QUEUE_IN_TESTS", ""))
            queue_module = getattr(queue_candidate.__class__, "__module__", "")
            allow_queue_override = getattr(queue_candidate, "allow_in_test_mode", False)
            allow_queue_stub = (
                ".tests." in queue_module
                or queue_module.startswith("tests.")
                or queue_module.startswith("tldw_Server_API.tests.")
                or queue_module.startswith("pytest.")
            )
            try:
                from tldw_Server_API.app.core.Chat.request_queue import (
                    RequestQueue as _RequestQueue,  # type: ignore
                )
            except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:  # pragma: no cover
                _RequestQueue = None
            is_real_queue = bool(_RequestQueue) and isinstance(queue_candidate, _RequestQueue)
            if allow_queue_env or allow_queue_override or allow_queue_stub or not is_real_queue:
                queue = queue_candidate
        else:
            queue = queue_candidate
    if queue is not None and not queue_is_active(queue):
        queue = None
    # Admission-only gating: only apply when queued execution is disabled to
    # avoid double-charging rate limits (execution path will enqueue itself).
    queued_execution_enabled = _queued_execution_enabled(deps)
    admission_queue = queue if (queue is not None and not queued_execution_enabled) else None
    if admission_queue is not None:
        try:
            # Queue gating sizes the request with the estimate admission already made.
            est_tokens_for_queue = state._estimated_request_tokens
            # Use user_id for per-client fairness; HIGH priority for streaming
            priority = RequestPriority.HIGH if bool(state.request_data.stream) else RequestPriority.NORMAL
            # Use request_id generated for this call
            logger.debug(
                'Queue admission: enqueue request_id={} client_id={} priority={} est_tokens={}',
                state.request_id,
                str(state.user_id),
                getattr(priority, "name", str(priority)),
                est_tokens_for_queue,
            )
            q_future = await admission_queue.enqueue(
                request_id=state.request_id,
                request_data={"endpoint": "/api/v1/chat/completions"},
                client_id=str(state.user_id),
                priority=priority,
                estimated_tokens=est_tokens_for_queue,
            )
            # Await admission; if queue times out internally, it will raise
            await q_future
            logger.debug(
                'Queue admission: admitted request_id={}', state.request_id
            )
        except ValueError as e:
            # Queue full or rate limit in queue -> 429
            logger.warning(
                'Queue admission rejected for request_id={}: {}', state.request_id, e
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please retry.",
            ) from e
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as e:
            # Treat unexpected queue errors as service unavailable
            logger.error(
                'Queue admission error for request_id={}: {}', state.request_id, e
            )
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Service busy. Please retry.") from e


def _build_chat_llm_call(state: ChatCompletionCall, llm_surface: str) -> None:
    """Store the LLM call (the test-mode mock or the provider call, with the OpenAI OAuth retry) on the state."""
    rebuild_call_params_for_provider = state.rebuild_call_params_for_provider

    mock_friendly_keys = {"sk-mock-key-12345", "test-openai-key", "mock-openai-key"}
    _force_mock = _shared_is_truthy(os.getenv("CHAT_FORCE_MOCK", ""))
    use_mock_provider = (
        (
            state._test_mode_flag and (
                (state.provider_api_key and state.provider_api_key in mock_friendly_keys)
                or _force_mock
                or (state.target_api_provider in {"openai", "groq", "mistral"})
            )
        )
        and _gateway.perform_chat_api_call is _ORIGINAL_PERFORM_CHAT_API_CALL
    )

    def _mock_chat_call(**kwargs):
        messages_payload = kwargs.get("messages_payload") or []
        streaming_flag = bool(kwargs.get("streaming"))
        model_name = kwargs.get("model") or state.request_data.model or "mock-model"
        content = _build_test_mode_chat_response(
            messages_payload,
            system_message=kwargs.get("system_message"),
        )

        if streaming_flag:
            chunk_text = content

            def _stream_generator():
                data_chunk = {
                    "choices": [
                        {
                            "delta": {"role": "assistant", "content": chunk_text},
                            "finish_reason": None,
                            "index": 0,
                        }
                    ]
                }
                yield sse_data(data_chunk)
                yield sse_done()

            return _stream_generator()

        # Token estimation with reasonable caps to prevent overflow
        # Max tokens capped at 1M to prevent integer overflow issues
        MAX_TOKEN_CAP = 1_000_000
        prompt_tokens = min(MAX_TOKEN_CAP, max(1, len(json.dumps(messages_payload)) // 4))
        completion_tokens = min(MAX_TOKEN_CAP, max(1, len(content) // 4))
        total_tokens = min(MAX_TOKEN_CAP * 2, prompt_tokens + completion_tokens)

        return {
            "id": f"mock-{state.target_api_provider}-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        }

    if use_mock_provider and state.provider in {"openai", "groq", "mistral"}:
        state.llm_call_func = partial(_mock_chat_call, **state.cleaned_args)
    else:
        state.llm_call_func = partial(_gateway.perform_chat_api_call, **state.cleaned_args, llm_surface=llm_surface)

    def _active_provider_uses_openai_oauth() -> bool:
        active_handle = state.active_credential.get("handle")
        return bool(
            state.active_credential.get("provider") == "openai"
            and active_handle is not None
            and active_handle.auth_source == "oauth"
        )
    state._active_provider_uses_openai_oauth = _active_provider_uses_openai_oauth

    def _is_auth_401_error(exc: BaseException) -> bool:
        upstream_status = getattr(exc, "upstream_status_code", None)
        try:
            status_code = int(
                upstream_status
                if upstream_status is not None
                else (getattr(exc, "status_code", 0) or 0)
            )
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            status_code = 0
        return status_code == status.HTTP_401_UNAUTHORIZED
    state._is_auth_401_error = _is_auth_401_error

    def _record_openai_oauth_retry(outcome: str) -> None:
        try:
            _metrics_logger.log_counter(
                "byok_oauth_401_retry_total",
                labels={
                    "provider": "openai",
                    "outcome": outcome,
                },
            )
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            pass
    state._record_openai_oauth_retry = _record_openai_oauth_retry

    state.oauth_retry_state = {"attempted": False}
    if _active_provider_uses_openai_oauth() and not state.request_data.stream:
        base_llm_call_func = state.llm_call_func

        def _run_refresh_on_endpoint_loop() -> tuple[dict[str, Any], str | None]:
            future = asyncio.run_coroutine_threadsafe(
                rebuild_call_params_for_provider(
                    state.selected_provider,
                    force_oauth_refresh=True,
                ),
                state.current_loop,
            )
            return future.result(timeout=20.0)

        def _llm_call_with_openai_oauth_retry():
            try:
                return base_llm_call_func()
            except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as initial_exc:
                if state.oauth_retry_state["attempted"] or not _is_auth_401_error(initial_exc):
                    raise
                state.oauth_retry_state["attempted"] = True
                logger.info("OpenAI OAuth auth failure detected; forcing refresh and retrying once.")
                try:
                    refreshed_args, _ = _run_refresh_on_endpoint_loop()
                except Exception as refresh_exc:
                    refresh_code = _provider_credential_error_code(refresh_exc)
                    if refresh_code is not None:
                        _record_openai_oauth_retry("refresh_failed")
                        raise_detached_error(
                            ProviderCredentialTerminalError(refresh_code)
                        )
                    logger.warning(
                        "OpenAI OAuth forced refresh failed error_type={}",
                        type(refresh_exc).__name__,
                    )
                    _record_openai_oauth_retry("refresh_failed")
                    raise_detached_error(
                        ProviderCredentialTerminalError(
                            "provider_authentication_failed"
                        )
                    )

                refreshed_key = refreshed_args.get("api_key")
                if not isinstance(refreshed_key, str) or not refreshed_key.strip():
                    _record_openai_oauth_retry("refresh_missing_api_key")
                    raise_detached_error(
                        ProviderCredentialTerminalError("missing_provider_credentials")
                    )

                try:
                    # Checked at the call on its own handle. The usage row keeps the first handle's
                    # source, which differs only if the user's OAuth key was deleted mid-request (TASK-13955).
                    refreshed_response = _gateway.perform_chat_api_call(**refreshed_args, llm_surface=llm_surface)
                    _record_openai_oauth_retry("success")
                    return refreshed_response
                except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as retry_exc:
                    if _is_auth_401_error(retry_exc):
                        _record_openai_oauth_retry("retry_auth_failed")
                        raise_detached_error(
                            ProviderCredentialTerminalError(
                                "provider_authentication_failed"
                            )
                        )
                    _record_openai_oauth_retry("retry_failed")
                    raise_detached_error(
                        sanitized_provider_stream_exception(retry_exc)
                    )

        state.llm_call_func = _llm_call_with_openai_oauth_retry


def _build_chat_stream_hooks(state: ChatCompletionCall) -> None:
    """Store the output-moderation getter and the stream-reply telemetry hook on the state."""
    def _get_moderation_with_guardian():
        base = _moderation_service.get_moderation_service()
        if not state._supervised_engine or not state._dep_user_id:
            return base
        try:
            from tldw_Server_API.app.core.Moderation.supervised_policy import GuardianModerationProxy

            return GuardianModerationProxy(
                base,
                state._supervised_engine,
                state._dep_user_id,
                chat_type=state.output_moderation_chat_type,
            )
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            return base
    state._get_moderation_with_guardian = _get_moderation_with_guardian

    async def _on_stream_full_reply_for_persona_telemetry(full_reply: str) -> None:
        assistant_text = str(full_reply or "")
        if state.should_record_persona_telemetry:
            persona_telemetry = _persona_exemplar_telemetry.compute_persona_exemplar_telemetry(
                output_text=assistant_text,
                selected_exemplars=state.persona_selected_exemplars,
            )
            debug_id_for_logs = (
                str(state.persona_debug_meta.get("debug_id"))
                if isinstance(state.persona_debug_meta, dict) and state.persona_debug_meta.get("debug_id")
                else None
            )
            logger.debug(
                "Persona streaming telemetry debug_id={} ioo={} ior={} lcs={}",
                debug_id_for_logs or "n/a",
                persona_telemetry.get("ioo"),
                persona_telemetry.get("ior"),
                persona_telemetry.get("lcs"),
            )
            _record_persona_telemetry_hooks(
                telemetry=persona_telemetry,
                provider=state.provider,
                model=state.model,
                user_id=state.user_id,
                character_id=state.character_db_id_for_context,
                assistant_kind=state.telemetry_assistant_kind,
                assistant_id=state.telemetry_assistant_id,
                debug_id=debug_id_for_logs,
            )

        await _persist_persona_chat_reply_if_enabled(
            assistant_context=state.assistant_context,
            user_id=state.user_id,
            conversation_id=state.final_conversation_id,
            assistant_text=assistant_text,
        )
    state._on_stream_full_reply_for_persona_telemetry = _on_stream_full_reply_for_persona_telemetry


def _prepare_chat_stream_branch(state: ChatCompletionCall, deps: Any) -> None:
    """Define the stream executor and the pre-flight budget guard, and set the stream bookkeeping on the state."""
    rebuild_call_params_for_provider = state.rebuild_call_params_for_provider
    _mark_provider_used = state._mark_provider_used
    _get_moderation_with_guardian = state._get_moderation_with_guardian
    _on_stream_full_reply_for_persona_telemetry = state._on_stream_full_reply_for_persona_telemetry

    def claim_selected_usage() -> None:
        # The accounting loop owns the commit after scheduling, even if the client disconnects.
        state.rg_finalized = True

    async def _execute_stream_response(
        active_call_func: Callable[[], Any],
        error_state: dict[str, Any],
        stream_attempt_index: int,
    ):
        return await with_llm_call_context(deps.execute_streaming_call(
            current_loop=state.current_loop,
            cleaned_args=state.cleaned_args,
            selected_provider=state.selected_provider,
            provider=state.provider,
            model=state.model,
            request_json=state.request_json,
            request=state.request,
            metrics=state.metrics,
            provider_manager=state.provider_manager,
            templated_llm_payload=state.templated_llm_payload,
            should_persist=state.should_persist,
            final_conversation_id=state.final_conversation_id,
            character_card_for_context=state.character_card_for_context,
            chat_db=state.chat_db,
            save_message_fn=state.completion_save_message,
            native_persistence=(
                "selected_durable_text" if state.selected_durable else native_stream_persistence(
                    state.request_data, state.history_admission is not None or state.existing_input_selection is not None
                )
            ),
            system_message_id=state.system_message_id,
            user_message_id=state.continuation_runtime.get("user_message_id"),
            audit_service=state.audit_service,
            audit_context=state.context,
            client_id=state.user_id,
            queue_execution_enabled=_queued_execution_enabled(deps),
            enable_provider_fallback=(state.allow_provider_fallback_for_request and _queued_execution_enabled(deps)),
            llm_call_func=_stream_response._sanitize_provider_stream_call(
                active_call_func,
                error_state,
            ),
            refresh_provider_params=rebuild_call_params_for_provider,
            moderation_getter=_get_moderation_with_guardian,
            on_provider_output=_mark_provider_used,
            on_stream_full_reply=None if state.selected_durable else _on_stream_full_reply_for_persona_telemetry,
            rg_commit_cb=_build_streaming_commit_cb(
                state._rg_handle_id,
                state.request,
                state._billing_enforcer,
                state.billing_org_id,
            ),
            rg_refund_cb=(
                (
                    lambda **_kwargs: (
                        state.request.app.state.rg_governor.commit(state._rg_handle_id, actuals={"tokens": 0})
                        if getattr(state.request.app.state, "rg_governor", None) and state._rg_handle_id
                        else None
                    )
                )
                if state._rg_handle_id and not state.selected_durable
                else None
            ),
            self_monitoring_service=state._self_mon_service,
            assistant_parent_message_id=state.assistant_parent_message_id,
            continuation_metadata=state.continuation_meta,
            queue_request_id=(
                f"{state.request_id}:provider-stream:{stream_attempt_index}"
            ),
            provider_factory_timeout=max(
                0.0,
                _stream_response._provider_stream_prime_remaining(error_state),
            ),
            forward_usage_chunk=_client_asked_for_stream_usage(state.request_data),
            on_usage_claimed=claim_selected_usage if state.selected_durable else None,
            estimated_request_tokens=state._estimated_request_tokens,
        ), records_itself=True)
    state._execute_stream_response = _execute_stream_response

    state.attempted_providers: list[str] = []
    state.stream_attempt_index = 0
    state.trusted_terminal_local_response = False
    stream_execution_started_at = _stream_response._provider_stream_monotonic()
    state.stream_error_state: dict[str, Any] = {
        "prime_started_at": stream_execution_started_at,
        "prime_deadline": (
            stream_execution_started_at
            + _stream_response.PROVIDER_STREAM_PRIME_MAX_ELAPSED_SECONDS
        ),
        "prime_buffered_chunks": 0,
        "prime_buffered_bytes": 0,
    }

    async def _await_in_stream_preflight_budget(awaitable: Any) -> Any:
        remaining_budget = _stream_response._provider_stream_prime_remaining(
            state.stream_error_state
        )
        if remaining_budget <= 0:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise asyncio.TimeoutError
        return await _stream_response._await_provider_stream_operation(
            awaitable,
            remaining_budget,
        )
    state._await_in_stream_preflight_budget = _await_in_stream_preflight_budget


async def _prime_chat_stream_with_failover(state: ChatCompletionCall, llm_surface: str) -> None:
    """Open the provider stream and prime it, retrying the OAuth refresh and failing over to another provider."""
    _execute_stream_response = state._execute_stream_response
    _await_in_stream_preflight_budget = state._await_in_stream_preflight_budget
    _record_openai_oauth_retry = state._record_openai_oauth_retry
    _active_provider_uses_openai_oauth = state._active_provider_uses_openai_oauth
    rebuild_call_params_for_provider = state.rebuild_call_params_for_provider

    while True:
        state.stream_attempt_index += 1
        if state.selected_provider not in state.attempted_providers:
            state.attempted_providers.append(state.selected_provider)
        for transient_key in (
            "code",
            "credential_refresh_retry_certified",
            "output_started",
            "prime_budget_exceeded",
            "prime_raw_counting",
            "raw_frame_observed",
            "replay_certified",
        ):
            state.stream_error_state.pop(transient_key, None)
        state.stream_error_state["prime_active"] = True
        try:
            state.stream_response = await _await_in_stream_preflight_budget(
                _execute_stream_response(
                    state.llm_call_func,
                    state.stream_error_state,
                    state.stream_attempt_index,
                ),
            )
        except asyncio.TimeoutError as stream_factory_timeout:
            state.stream_error_state.update(
                code="provider_unavailable",
                replay_certified=False,
                prime_budget_exceeded=True,
                prime_active=False,
            )
            raise _provider_credential_http_exception_for_code(
                "provider_unavailable"
            ) from stream_factory_timeout

        if (
            trusted_local_chat_signal_kind(state.stream_response)
            == "prompt_cost_guardrail"
        ):
            state.primed_chunks = ()
            state.trusted_terminal_local_response = True
            state.stream_error_state["prime_active"] = False
            break
        (
            state.primed_chunks,
            stream_error_code,
            stream_has_output,
            stream_complete,
        ) = await _stream_response._prime_provider_stream_response(
            state.stream_response,
            state.stream_error_state,
        )
        if stream_error_code is None:
            if stream_complete and not stream_has_output:
                state.stream_error_state.update(
                    code="provider_unavailable",
                    replay_certified=False,
                )
                await _stream_response._close_provider_stream_response(state.stream_response)
                raise _provider_credential_http_exception_for_code(
                    "provider_unavailable"
                )
            if state.oauth_retry_state["attempted"]:
                _record_openai_oauth_retry("success")
            break

        output_started = bool(
            state.stream_error_state.get("output_started") or stream_has_output
        )
        replay_certified = bool(
            state.stream_error_state.get("replay_certified") is True
            and not output_started
        )
        credential_refresh_certified = bool(
            state.stream_error_state.get(
                "credential_refresh_retry_certified"
            )
            is True
            and not output_started
        )
        if output_started:
            # The HTTP response has to remain a stream once the provider has
            # produced anything. The sanitized error is replayed with the
            # primed chunks, without retrying or replaying provider output.
            break

        await _stream_response._close_provider_stream_response(state.stream_response)
        if (
            (replay_certified or credential_refresh_certified)
            and stream_error_code == "provider_authentication_failed"
            and _active_provider_uses_openai_oauth()
            and not state.oauth_retry_state["attempted"]
        ):
            state.oauth_retry_state["attempted"] = True
            logger.info(
                "OpenAI OAuth auth failure detected before stream output; "
                "forcing refresh and retrying once."
            )
            try:
                state.refreshed_args, state.refreshed_model = await _await_in_stream_preflight_budget(
                    rebuild_call_params_for_provider(
                        state.selected_provider,
                        force_oauth_refresh=True,
                    )
                )
            except asyncio.TimeoutError:
                state.stream_error_state.update(
                    code="provider_unavailable",
                    replay_certified=False,
                    prime_budget_exceeded=True,
                    prime_active=False,
                )
                _record_openai_oauth_retry("refresh_failed")
                raise_detached_error(
                    _provider_credential_http_exception_for_code(
                        "provider_unavailable"
                    )
                )
            except Exception as refresh_exc:
                _record_openai_oauth_retry("refresh_failed")
                refresh_code = _provider_credential_error_code(refresh_exc)
                if refresh_code is not None:
                    raise_detached_error(
                        _provider_credential_http_exception_for_code(refresh_code)
                    )
                raise_detached_error(
                    _provider_credential_http_exception_for_code(stream_error_code)
                )
            refreshed_key = state.refreshed_args.get("api_key")
            if not isinstance(refreshed_key, str) or not refreshed_key.strip():
                _record_openai_oauth_retry("refresh_missing_api_key")
                raise _provider_credential_http_exception_for_code("missing_provider_credentials")
            state.cleaned_args = state.refreshed_args
            state.model = state.refreshed_model or state.model
            state.llm_call_func = partial(_gateway.perform_chat_api_call, **state.cleaned_args, llm_surface=llm_surface)
            continue

        if replay_certified and stream_error_code == "provider_unavailable":
            fallback_provider = None
            if state.allow_provider_fallback_for_request and state.provider_manager is not None:
                fallback_provider = state.provider_manager.get_available_provider(
                    exclude=list(state.attempted_providers)
                )
                if fallback_provider in state.attempted_providers:
                    fallback_provider = None
            if fallback_provider:
                try:
                    state.refreshed_args, state.refreshed_model = await _await_in_stream_preflight_budget(
                        rebuild_call_params_for_provider(
                            fallback_provider
                        )
                    )
                except asyncio.TimeoutError as fallback_timeout:
                    state.stream_error_state.update(
                        code="provider_unavailable",
                        replay_certified=False,
                        prime_budget_exceeded=True,
                        prime_active=False,
                    )
                    raise _provider_credential_http_exception_for_code(
                        "provider_unavailable"
                    ) from fallback_timeout
                except (
                    ByokResolutionError,
                    ChatAuthenticationError,
                    ChatConfigurationError,
                ) as fallback_refresh_error:
                    raise _provider_credential_http_exception(
                        fallback_refresh_error
                    ) from fallback_refresh_error
                state.cleaned_args = state.refreshed_args
                state.model = state.refreshed_model or state.model
                state.selected_provider = fallback_provider
                state.llm_call_func = partial(_gateway.perform_chat_api_call, **state.cleaned_args, llm_surface=llm_surface)
                continue

        if state.oauth_retry_state["attempted"]:
            _record_openai_oauth_retry("retry_auth_failed")
        raise _provider_credential_http_exception_for_code(
            stream_error_code, state.stream_error_state.get("model_not_available_message"),
        )


def _selected_durable_response_payload(
    payload: dict[str, Any], cid: str, admission: dict[str, Any], runtime: dict[str, Any],
) -> dict[str, Any]:
    """Replace provider identity and receipt claims with server-owned values."""
    owned = {"tldw_message_id", "tldw_user_message_id", "tldw_conversation_id", "tldw_system_message_id",
        "tldw_history_admission_v1", "tldw_history_result_v1", "tldw_history_recovery_v1", "conversation_id"}
    cleaned = {key: value for key, value in payload.items() if key not in owned}
    cleaned.update(tldw_conversation_id=cid, tldw_user_message_id=admission["input_message_id"],
        tldw_history_admission_v1=admission)
    result = runtime.get("tldw_history_result_v1")
    if result is not None:
        cleaned.update(tldw_message_id=result["result_message_id"], tldw_history_result_v1=result)
    return cleaned


async def _settle_rejected_projection(state: ChatCompletionCall, total: int) -> None:
    """Settle consumed tokens without treating the rejected turn as a success."""
    if state._rg_handle_id and not state.rg_finalized:
        # Claim before awaiting: the endpoint must not refund on a commit failure.
        state.rg_finalized = True
        try:
            governor = getattr(state.request.app.state, "rg_governor", None)
            if governor is not None:
                await governor.commit(state._rg_handle_id, actuals={"tokens": total})
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Rejected projection governor commit failed: {}", type(exc).__name__)

    if state._billing_enforcer is not None and state._billing_enforcer_entered:
        from tldw_Server_API.app.core.Billing import enforcement

        # LimitEnforcer.__aexit__ skips settlement when propagating the 409.
        try:
            if enforcement.enforcement_enabled():
                await state._billing_enforcer.settle_actual(total)
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Rejected projection billing failed: {}", type(exc).__name__)


async def _run_chat_non_stream_branch(state: ChatCompletionCall, deps: Any, llm_surface: str) -> Response:
    """Run the non-streaming call, record telemetry, governor and billing usage, and build the JSON response."""
    _mark_provider_used = state._mark_provider_used
    rebuild_call_params_for_provider = state.rebuild_call_params_for_provider
    _get_moderation_with_guardian = state._get_moderation_with_guardian
    _active_provider_uses_openai_oauth = state._active_provider_uses_openai_oauth
    _is_auth_401_error = state._is_auth_401_error

    async def _execute_non_stream_response():
        return await with_llm_call_context(_chat_service.execute_non_stream_call(
            current_loop=state.current_loop,
            cleaned_args=state.cleaned_args,
            selected_provider=state.selected_provider,
            provider=state.provider,
            model=state.model,
            request_json=state.request_json,
            request=state.request,
            metrics=state.metrics,
            provider_manager=state.provider_manager,
            templated_llm_payload=state.templated_llm_payload,
            should_persist=state.should_persist,
            final_conversation_id=state.final_conversation_id,
            character_card_for_context=state.character_card_for_context,
            chat_db=state.chat_db,
            save_message_fn=state.completion_save_message,
            system_message_id=state.system_message_id,
            user_message_id=state.continuation_runtime.get("user_message_id"),
            audit_service=state.audit_service,
            audit_context=state.context,
            client_id=state.user_id,
            queue_execution_enabled=_queued_execution_enabled(deps),
            enable_provider_fallback=state.allow_provider_fallback_for_request,
            llm_call_func=state.llm_call_func,
            refresh_provider_params=rebuild_call_params_for_provider,
            moderation_getter=_get_moderation_with_guardian,
            on_success=_mark_provider_used,
            self_monitoring_service=state._self_mon_service,
            assistant_parent_message_id=state.assistant_parent_message_id,
            continuation_metadata=state.continuation_meta,
            selected_durable_text_only=state.selected_durable,
            on_projection_rejected=partial(_settle_rejected_projection, state) if state.selected_durable else None,
            normalize_string_response=state.media_analysis_id is not None,
            estimated_request_tokens=state._estimated_request_tokens,
        ), records_itself=True)

    while True:
        try:
            encoded_payload = await _execute_non_stream_response()
            break
        except ChatAuthenticationError as fallback_auth_error:
            if (
                state.oauth_retry_state["attempted"]
                or not _active_provider_uses_openai_oauth()
                or not _is_auth_401_error(fallback_auth_error)
            ):
                raise
            state.oauth_retry_state["attempted"] = True
            try:
                state.refreshed_args, state.refreshed_model = await rebuild_call_params_for_provider(
                    state.selected_provider,
                    force_oauth_refresh=True,
                )
            except Exception as refresh_exc:
                refresh_code = _provider_credential_error_code(refresh_exc)
                if refresh_code is not None:
                    raise_detached_error(
                        ProviderCredentialTerminalError(refresh_code)
                    )
                raise_detached_error(
                    ProviderCredentialTerminalError(
                        "provider_authentication_failed"
                    )
                )
            refreshed_key = state.refreshed_args.get("api_key")
            if not isinstance(refreshed_key, str) or not refreshed_key.strip():
                raise_detached_error(
                    ProviderCredentialTerminalError("missing_provider_credentials")
                )
            state.cleaned_args = state.refreshed_args
            state.model = state.refreshed_model or state.model
            state.llm_call_func = partial(_gateway.perform_chat_api_call, **state.cleaned_args, llm_surface=llm_surface)
    # The reply and the tool loop have saved their rows: publish the turn now (#3182). Bounded, never fails the reply.
    await _sync_outbox_arming.drain_after_completion_save(state.chat_db)
    persona_telemetry: dict[str, Any] | None = None
    assistant_reply_text = (
        _extract_assistant_text_from_completion_payload(encoded_payload)
        if isinstance(encoded_payload, dict)
        else ""
    )
    if isinstance(encoded_payload, dict) and state.should_record_persona_telemetry:
        persona_telemetry = _persona_exemplar_telemetry.compute_persona_exemplar_telemetry(
            output_text=assistant_reply_text,
            selected_exemplars=state.persona_selected_exemplars,
        )
        debug_id_for_logs = (
            str(state.persona_debug_meta.get("debug_id"))
            if isinstance(state.persona_debug_meta, dict) and state.persona_debug_meta.get("debug_id")
            else None
        )
        try:
            logger.debug(
                "Persona telemetry debug_id={} ioo={} ior={} lcs={}",
                debug_id_for_logs or "n/a",
                persona_telemetry.get("ioo"),
                persona_telemetry.get("ior"),
                persona_telemetry.get("lcs"),
            )
            _record_persona_telemetry_hooks(
                telemetry=persona_telemetry,
                provider=state.provider,
                model=state.model,
                user_id=state.user_id,
                character_id=state.character_db_id_for_context,
                assistant_kind=state.telemetry_assistant_kind,
                assistant_id=state.telemetry_assistant_id,
                debug_id=debug_id_for_logs,
            )
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            pass

    if (
        state.persona_debug_requested
        and state.persona_debug_meta is not None
        and isinstance(encoded_payload, dict)
    ):
        if persona_telemetry is None:
            persona_telemetry = _persona_exemplar_telemetry.compute_persona_exemplar_telemetry(
                output_text="",
                selected_exemplars=state.persona_selected_exemplars,
            )
        state.persona_debug_meta["telemetry"] = persona_telemetry
        meta_payload = encoded_payload.get("meta")
        if not isinstance(meta_payload, dict):
            meta_payload = {}
            encoded_payload["meta"] = meta_payload
        meta_payload["persona"] = state.persona_debug_meta

    if isinstance(encoded_payload, dict) and not state.selected_durable:
        await _persist_persona_chat_reply_if_enabled(
            assistant_context=state.assistant_context,
            user_id=state.user_id,
            conversation_id=state.final_conversation_id,
            assistant_text=assistant_reply_text,
        )
    # Track response size and return
    if isinstance(encoded_payload, dict):
        response_size = len(json.dumps(encoded_payload))
        state.metrics.metrics.response_size_bytes.record(
            response_size,
            {
                "provider": state.provider,
                "model": state.model,
                "streaming": "false",
            },
        )
    # Resource Governor: commit actual tokens if reserved
    try:
        gov = getattr(state.request.app.state, "rg_governor", None) if state.request is not None else None
        if gov is not None and state._rg_handle_id:
            actual = None
            try:
                usage = (encoded_payload or {}).get("usage") if isinstance(encoded_payload, dict) else None
                total = int((usage or {}).get("total_tokens") or 0) if usage else 0
                if total > 0:
                    actual = {"tokens": total}
            except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                actual = None
            await gov.commit(state._rg_handle_id, actuals=actual)
            state.rg_finalized = True
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as _rg_commit_err:
        logger.debug(f"RG tokens commit skipped/failed: {_rg_commit_err}")
    # Billing: record actual token usage for non-streaming
    if state._billing_enforcer is not None:
        try:
            usage = (encoded_payload or {}).get("usage") if isinstance(encoded_payload, dict) else None
            total = int((usage or {}).get("total_tokens") or 0) if usage else 0
            if total > 0:
                state._billing_enforcer.record_actual(total)
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as _billing_err:
            logger.debug(f"Billing token recording failed: {_billing_err}")
    alias_headers = _build_persona_alias_deprecation_headers(state.persona_alias_used)
    if state.analyzed_source_sha256 is not None:
        if not isinstance(encoded_payload, dict):
            raise HTTPException(502, detail="Invalid media analysis response.")
        encoded_payload[_MEDIA_SOURCE_FIELD] = state.analyzed_source_sha256
    elif state.selected_durable:
        result = state.continuation_runtime.get("tldw_history_result_v1")
        if not result or not isinstance(encoded_payload, dict) or not state.history_admission:
            raise HTTPException(409, detail={"code": "unverified_history_result"})
        encoded_payload = _selected_durable_response_payload(
            encoded_payload, state.final_conversation_id, state.history_admission, state.continuation_runtime
        )
    elif state.history_admission is not None:
        encoded_payload["tldw_history_admission_v1"] = state.history_admission
    return JSONResponse(content=encoded_payload, headers=alias_headers or None)


def _attach_credential_runtime_cleanup(
    response: Any,
    runtime: ProviderCredentialRuntime,
    initial_chunks: tuple[Any, ...] = (),
    stream_error_state: dict[str, Any] | None = None,
    *,
    sanitize_provider_errors: bool = True,
    decorate_body: Callable[[Any], Any] | None = None,
    on_close: Callable[[], Any] | None = None,
    close_iterator: Callable[[Any], Any],
) -> Any:
    """Keep credentials alive through streaming and release them on termination."""
    body_iterator = response.body_iterator
    closed = False

    async def close_once():
        nonlocal closed
        if closed:
            return
        closed = True
        with CancelScope(shield=True):
            try:
                await close_iterator(body_iterator)
            finally:
                try:
                    if on_close is not None:
                        await on_close()
                finally:
                    await runtime.close()

    async def replay():
        if not sanitize_provider_errors:
            async for chunk in body_iterator:
                yield chunk
            return

        error_emitted = False

        async def emit(chunk: Any):
            nonlocal error_emitted
            if _stream_response.is_trusted_local_stream_frame(chunk):
                # Provenance is process-local only; strip the subclass before
                # handing the frame to Starlette/ASGI or any later consumer.
                yield str(chunk)
                return
            error_code, _, _ = _stream_response._inspect_provider_stream_chunk(chunk)
            pending_code = (stream_error_state or {}).get("code")
            if (
                error_emitted
                and error_code is not None
                and error_code == pending_code
            ):
                return
            error_emitted = error_emitted or error_code is not None
            yield _stream_response._provider_stream_error_frame_for_code(error_code) if error_code else chunk

        for chunk in initial_chunks:
            async for emitted_chunk in emit(chunk):
                yield emitted_chunk
        async for chunk in body_iterator:
            async for emitted_chunk in emit(chunk):
                yield emitted_chunk

    async def owned_body():
        replayed = replay()
        outgoing = decorate_body(replayed) if decorate_body is not None else replayed
        try:
            async for chunk in outgoing:
                yield chunk
        finally:
            try:
                await outgoing.aclose()
            finally:
                await close_once()

    response.body_iterator = owned_body()
    stream_response = response.stream_response

    async def stream_with_cleanup(send):
        try:
            await stream_response(send)
        finally:
            # Send can fail while the generator is suspended at its first yield.
            with CancelScope(shield=True):
                try:
                    await response.body_iterator.aclose()
                finally:
                    await close_once()

    response.stream_response = stream_with_cleanup
    return response


async def _with_history_admission(body, *, admission: dict[str, Any]):
    yield sse_data({"tldw_history_admission_v1": admission})
    async for chunk in body:
        yield chunk


async def _chat_sse_frames(body):
    pending = ""
    async for chunk in body:
        pending += chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        pending = pending.replace("\r\n", "\n")
        while "\n\n" in pending:
            frame, pending = pending.split("\n\n", 1)
            lines = frame.split("\n")
            data = "\n".join(line[5:].removeprefix(" ") for line in lines if line.startswith("data:"))
            yield frame, lines, data
    if pending.strip():
        raise HTTPException(502, detail="Incomplete chat stream payload.")


async def _with_media_source(body, *, source_sha256: str):
    """Emit the saved source once and remove provider copies from replayed frames."""
    yield sse_data({_MEDIA_SOURCE_FIELD: source_sha256})
    async with aclosing(_chat_sse_frames(body)) as frames:
        async for frame, lines, data in frames:
            if data and not is_done_line("data: " + data):
                payload = json.loads(data)
                if isinstance(payload, dict) and _MEDIA_SOURCE_FIELD in payload:
                    del payload[_MEDIA_SOURCE_FIELD]
                    control = "\n".join(line for line in lines if not line.startswith("data:"))
                    yield (control + "\n" if control else "") + sse_data(payload)
                    continue
            yield frame + "\n\n"


async def _with_selected_durable_receipts(body, *, cid: str, admission: dict[str, Any], runtime: dict[str, Any]):
    """Replay sanitized output without borrowing a result from a later buffered frame."""
    yield sse_data(_selected_durable_response_payload({}, cid, admission, {}))
    result_emitted = False
    terminal_error = False
    async with aclosing(_chat_sse_frames(body)) as frames:
        async for frame, lines, data in frames:
            if not data:
                yield frame + "\n\n"
                continue
            result = runtime.get("tldw_history_result_v1")
            if is_done_line("data: " + data):
                if result and not result_emitted and not terminal_error:
                    yield sse_data(_selected_durable_response_payload({}, cid, admission, runtime))
                yield sse_done()
                return
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise HTTPException(502, detail="Invalid selected durable stream payload.")
            terminal_error = terminal_error or normalize_provider_stream_error(payload) is not None
            saved_ack = bool(result and payload.get("tldw_message_id") == result["result_message_id"])
            publish_result = saved_ack and not terminal_error and not result_emitted
            cleaned = _selected_durable_response_payload(payload, cid, admission, runtime if publish_result else {})
            result_emitted = result_emitted or publish_result
            if not saved_ack or terminal_error:
                cleaned.pop("success", None)
                for choice in cleaned.get("choices") or ():
                    if isinstance(choice, dict):
                        choice.pop("finish_reason", None)
            control = "\n".join(line for line in lines if not line.startswith("data:"))
            yield (control + "\n" if control else "") + sse_data(cleaned)


async def _refund_unused_selected_stream(state: ChatCompletionCall) -> None:
    if state.rg_finalized or not state._rg_handle_id:
        return
    governor = getattr(state.request.app.state, "rg_governor", None)
    if governor is not None:
        state.rg_finalized = True
        try:
            await governor.commit(state._rg_handle_id, actuals={"tokens": 0})
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Selected stream reservation release failed: {}", type(exc).__name__)


async def _run_chat_stream_branch(state: ChatCompletionCall, deps: Any, llm_surface: str) -> Response:
    """Prepare and prime the stream, then attach its headers and credential cleanup and return the response."""
    _prepare_chat_stream_branch(state, deps)
    await _prime_chat_stream_with_failover(state, llm_surface)

    if state.persona_debug_requested and state.persona_debug_meta and state.persona_debug_meta.get("debug_id"):
        try:
            state.stream_response.headers["X-TLDW-Persona-Debug-ID"] = str(state.persona_debug_meta["debug_id"])
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            pass
    alias_headers = _build_persona_alias_deprecation_headers(state.persona_alias_used)
    for header_key, header_value in alias_headers.items():
        state.stream_response.headers[header_key] = header_value
    decorate_body = None
    if state.analyzed_source_sha256 is not None:
        decorate_body = partial(_with_media_source, source_sha256=state.analyzed_source_sha256)
    elif state.history_admission is not None:
        if state.selected_durable:
            decorate_body = partial(
                _with_selected_durable_receipts, cid=state.final_conversation_id,
                admission=state.history_admission, runtime=state.continuation_runtime,
            )
        else:
            decorate_body = partial(_with_history_admission, admission=state.history_admission)
    deps._attach_credential_runtime_cleanup(
        state.stream_response,
        state.credential_runtime,
        state.primed_chunks,
        state.stream_error_state,
        sanitize_provider_errors=(
            not state.trusted_terminal_local_response
        ),
        decorate_body=decorate_body,
        on_close=partial(_refund_unused_selected_stream, state) if state.selected_durable else None,
    )
    state.credential_runtime_owned_by_stream = True
    return state.stream_response
