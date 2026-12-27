"""Per-call state for the chat executors (TASK-13950.25 R6).

``NonStreamCall`` holds every parameter and every local of ``_execute_non_stream_call_impl`` that crosses a
function boundary once the executor is decomposed; ``StreamCall`` does the same for ``execute_streaming_call``.
The executor reads and writes them as ``cst.<name>``.

Stdlib only. An unset slot raises ``UnboundLocalError``, as the local it replaces does; that is not in
``chat_service._CHAT_NONCRITICAL_EXCEPTIONS``, whereas a plain ``AttributeError`` is and would be swallowed.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, TypeVar

if TYPE_CHECKING:
    from pathlib import Path
    from types import TracebackType

    from fastapi import HTTPException
    from starlette.responses import StreamingResponse

    from tldw_Server_API.app.core.Audit.unified_audit_service import AuditContext
    from tldw_Server_API.app.core.Chat.chat_metrics import ChatMetricsCollector
    from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest
    from tldw_Server_API.app.core.Chat.completion_execution import _StreamingBillingRecorder
    from tldw_Server_API.app.core.Chat.conversation_scope import ConversationScopeParams
    from tldw_Server_API.app.core.Chat.history_selection_schemas import HistorySelectionV1
    from tldw_Server_API.app.core.Chat.prompt_cost_guardrails import PromptCostGuardrailDecision
    from tldw_Server_API.app.core.Chat.provider_manager import ProviderManager
    from tldw_Server_API.app.core.Chat.request_queue import QueueStreamChannel, RateLimitedQueue
    from tldw_Server_API.app.core.Chat.response_processor import NonStreamChoice
    from tldw_Server_API.app.core.LLM_Calls.routing.models import RoutingDecision
    from tldw_Server_API.app.core.Moderation.models import ModerationPolicy
    from tldw_Server_API.app.core.Moderation.moderation_service import ModerationService
    from tldw_Server_API.app.core.Moderation.supervised_policy import GuardianModerationProxy, SupervisedPolicyEngine
    from tldw_Server_API.app.core.Monitoring.self_monitoring_service import SelfMonitoringService
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        ProviderCallCredentials,
        ProviderCredentialRuntime,
    )
    from tldw_Server_API.app.core.Streaming.streams import SSEStream

PARAMS: tuple[str, ...] = (
    "current_loop",
    "cleaned_args",
    "selected_provider",
    "provider",
    "model",
    "request_json",
    "request",
    "metrics",
    "provider_manager",
    "templated_llm_payload",
    "should_persist",
    "final_conversation_id",
    "character_card_for_context",
    "chat_db",
    "save_message_fn",
    "system_message_id",
    "user_message_id",
    "audit_service",
    "audit_context",
    "client_id",
    "queue_execution_enabled",
    "enable_provider_fallback",
    "llm_call_func",
    "refresh_provider_params",
    "structured_request_context",
    "moderation_getter",
    "on_success",
    "self_monitoring_service",
    "assistant_parent_message_id",
    "continuation_metadata",
    "selected_durable_text_only",
    "on_projection_rejected",
    "normalize_string_response",
    "estimated_request_tokens",
)

LOCALS: tuple[str, ...] = (
    "assistant_message_id",
    "bounded_error",
    "content_text_for_usage",
    "content_to_save",
    "defer_structured_persistence",
    "encoded_payload",
    "fallback_provider",
    "first_choice",
    "first_turn_function_call",
    "first_turn_tool_calls",
    "function_call_to_save",
    "llm_response",
    "llm_start_time",
    "metrics_recorded",
    "provider_attempt",
    "normalized_continuation_metadata",
    "pending_assistant_payload",
    "pending_tool_messages",
    "processed_choices",
    "prompt_guardrail_decision",
    "provider_failure_type",
    "provider_use_lock",
    "provider_use_recorded",
    "queue_enabled",
    "queue_failure_recorded",
    "queue_for_exec",
    "run_first_metric_context",
    "structured_metadata",
    "tool_auto_continue_meta",
    "tool_calls_to_save",
    "tool_execution_payload",
)


class NonStreamCall:
    """The state of one non-streaming chat call: one slot per name, no defaults."""

    cleaned_args: dict[str, Any]
    selected_provider: str
    model: str
    assistant_message_id: str | None
    bounded_error: BaseException
    content_text_for_usage: str
    content_to_save: object
    defer_structured_persistence: bool
    encoded_payload: dict[str, Any]
    fallback_provider: str | None
    first_choice: NonStreamChoice | None
    first_turn_function_call: dict[str, Any] | None
    first_turn_tool_calls: list[dict[str, Any]] | None
    function_call_to_save: dict[str, Any] | None
    llm_response: object
    llm_start_time: float
    metrics_recorded: bool
    normalized_continuation_metadata: dict[str, Any] | None
    pending_assistant_payload: dict[str, Any] | None
    pending_tool_messages: list[dict[str, Any]]
    processed_choices: list[NonStreamChoice]
    prompt_guardrail_decision: PromptCostGuardrailDecision | None
    provider_failure_type: str | None
    provider_use_lock: asyncio.Lock
    provider_use_recorded: bool
    queue_enabled: bool
    queue_failure_recorded: bool
    queue_for_exec: RateLimitedQueue | None
    run_first_metric_context: dict[str, Any] | None
    structured_metadata: dict[str, Any] | None
    tool_auto_continue_meta: dict[str, bool] | None
    tool_calls_to_save: list[dict[str, Any]] | None
    tool_execution_payload: list[dict[str, Any]] | None

    PARAMS = PARAMS
    LOCALS = LOCALS
    __slots__ = (*PARAMS, *LOCALS, "__weakref__")
    provider_attempt: Any

    @classmethod
    def from_call_locals(cls, values: Mapping[str, Any], /) -> NonStreamCall:
        """Build the state from the executor's ``locals()``, taken as its first statement (parameters only)."""
        self = cls()
        for name in PARAMS:
            setattr(self, name, values[name])
        return self

    def __getattr__(self, name: str) -> Any:
        if name in type(self).__slots__:
            raise UnboundLocalError(f"cannot access local variable '{name}' where it is not associated with a value")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


STREAM_PARAMS: tuple[str, ...] = (
    "current_loop",
    "cleaned_args",
    "selected_provider",
    "provider",
    "model",
    "request_json",
    "request",
    "metrics",
    "provider_manager",
    "templated_llm_payload",
    "should_persist",
    "final_conversation_id",
    "character_card_for_context",
    "chat_db",
    "save_message_fn",
    "system_message_id",
    "user_message_id",
    "audit_service",
    "audit_context",
    "client_id",
    "queue_execution_enabled",
    "enable_provider_fallback",
    "llm_call_func",
    "refresh_provider_params",
    "structured_request_context",
    "moderation_getter",
    "rg_commit_cb",
    "rg_refund_cb",
    "on_success",
    "on_provider_output",
    "self_monitoring_service",
    "on_stream_full_reply",
    "assistant_parent_message_id",
    "continuation_metadata",
    "queue_request_id",
    "provider_factory_timeout",
    "native_persistence",
    "forward_usage_chunk",
    "on_usage_claimed",
    "estimated_request_tokens",
    "visual_turn",
)

STREAM_LOCALS: tuple[str, ...] = (
    "_fallback_stream_ok",
    "capture_moonshot_reasoning",
    "chunk_seq",
    "clean_success_lock",
    "clean_success_recorded",
    "client_moonshot_history",
    "done_seen",
    "eff_policy",
    "error_payload",
    "factory_budget_seconds",
    "fallback_provider",
    "keep_partial_replies",
    "llm_start_time",
    "loop_compat_enabled",
    "loop_compat_run_id",
    "mandatory_moderation_audit_tasks",
    "moderation",
    "normalized_continuation_metadata",
    "provider_factory_deadline",
    "provider_output_lock",
    "provider_output_recorded",
    "queue_for_exec",
    "queue_future",
    "raw_stream_iter",
    "refreshed_args",
    "refreshed_model",
    "req_user_id",
    "response",
    "run_first_metric_context",
    "sse_stream",
    "stream_buffer_limit",
    "stream_channel",
    "stream_failure_recorded",
    "provider_attempt",
    "stream_holdback",
    "stream_id",
    "stream_metrics_recorded",
    "stream_mod_state",
    "stream_usage_recorded",
    "stream_usage_done",
    "streaming_generator",
    "usage_credential_source",
)


class StreamCall:
    """The state of one streaming chat call: one slot per name, no defaults."""

    cleaned_args: dict[str, Any]
    selected_provider: str
    model: str
    llm_call_func: Callable[[], object]
    queue_request_id: str | None
    _fallback_stream_ok: bool
    capture_moonshot_reasoning: bool
    chunk_seq: int
    clean_success_lock: asyncio.Lock
    clean_success_recorded: bool
    client_moonshot_history: bool
    done_seen: bool
    eff_policy: ModerationPolicy
    error_payload: dict[str, Any]
    factory_budget_seconds: float
    fallback_provider: str | None
    keep_partial_replies: bool
    llm_start_time: float
    loop_compat_enabled: bool
    loop_compat_run_id: str
    mandatory_moderation_audit_tasks: list[asyncio.Task[Any]]
    moderation: ModerationService
    normalized_continuation_metadata: dict[str, Any] | None
    provider_factory_deadline: float | None
    provider_output_lock: asyncio.Lock
    provider_output_recorded: bool
    queue_for_exec: RateLimitedQueue | None
    queue_future: asyncio.Future[Any] | None
    raw_stream_iter: AsyncIterator[str] | Iterator[str] | None
    refreshed_args: dict[str, Any]
    refreshed_model: str | None
    req_user_id: str | int | None
    response: StreamingResponse
    run_first_metric_context: dict[str, Any] | None
    sse_stream: SSEStream
    stream_buffer_limit: int
    stream_channel: QueueStreamChannel
    stream_failure_recorded: bool
    stream_holdback: str
    stream_id: str
    stream_metrics_recorded: bool
    stream_mod_state: dict[str, Any]
    stream_usage_recorded: bool
    stream_usage_done: asyncio.Future[None] | None
    streaming_generator: AsyncGenerator[str, None]
    usage_credential_source: str | None

    PARAMS = STREAM_PARAMS
    LOCALS = STREAM_LOCALS
    __slots__ = (*STREAM_PARAMS, *STREAM_LOCALS, "__weakref__")
    provider_attempt: Any

    @classmethod
    def from_call_locals(cls, values: Mapping[str, Any], /) -> StreamCall:
        """Build the state from the executor's ``locals()``, taken as its first statement (parameters only)."""
        self = cls()
        for name in STREAM_PARAMS:
            setattr(self, name, values[name])
        return self

    def __getattr__(self, name: str) -> Any:
        if name in type(self).__slots__:
            raise UnboundLocalError(f"cannot access local variable '{name}' where it is not associated with a value")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


CHAT_COMPLETION_PARAMS: tuple[str, ...] = (
    "request",
    "request_data",
    "scope_type",
    "workspace_id",
    "chat_db",
    "current_user",
    "audit_service",
    "usage_log",
    "billing_org_id",
    "job_manager",
)

CHAT_COMPLETION_LOCALS: tuple[str, ...] = (
    "_active_provider_uses_openai_oauth",
    "_await_in_stream_preflight_budget",
    "_billing_enforcer",
    "_billing_enforcer_entered",
    "_dep_user_id",
    "_estimated_request_tokens",
    "_execute_stream_response",
    "_get_moderation_with_guardian",
    "_is_auth_401_error",
    "_mark_provider_used",
    "_on_stream_full_reply_for_persona_telemetry",
    "_record_openai_oauth_retry",
    "_rg_handle_id",
    "_self_mon_service",
    "_supervised_engine",
    "_track_request_cm",
    "active_credential",
    "allow_provider_fallback_for_request",
    "analyzed_source_sha256",
    "app_config_override",
    "assistant_context",
    "assistant_parent_message_id",
    "attempted_providers",
    "character_card_for_context",
    "character_db_id_for_context",
    "chat_macro_intent",
    "cleaned_args",
    "client_id",
    "completion_save_message",
    "context",
    "continuation_meta",
    "continuation_runtime",
    "conversation_scope",
    "credential_handle",
    "credential_handles",
    "credential_runtime",
    "credential_runtime_owned_by_stream",
    "current_loop",
    "enforce_image_size",
    "existing_input_selection",
    "explicit_model_requested",
    "explicit_provider_requested",
    "final_conversation_id",
    "final_system_message",
    "history_admission",
    "initial_provider",
    "input_moderation_chat_type",
    "llm_call_func",
    "max_image_bytes",
    "media_analysis_id",
    "metrics",
    "model",
    "native_history_selection",
    "native_stream_failure",
    "oauth_retry_state",
    "output_moderation_chat_type",
    "override_error",
    "persona_alias_used",
    "persona_budget_adjustment_reason",
    "persona_budget_auto_adjusted",
    "persona_budget_tokens_used",
    "persona_debug_meta",
    "persona_debug_requested",
    "persona_selected_exemplars",
    "primed_chunks",
    "provider",
    "provider_api_key",
    "provider_auth_is_resolved",
    "provider_manager",
    "provider_requires_api_key",
    "raw_api_provider_input",
    "raw_model_input",
    "rebuild_call_params_for_provider",
    "refreshed_args",
    "refreshed_model",
    "request_id",
    "request_json",
    "request_model_was_explicit",
    "rg_finalized",
    "routing_decision",
    "selected_durable",
    "selected_model",
    "selected_provider",
    "selected_request_digest",
    "should_persist",
    "should_record_persona_telemetry",
    "stream_attempt_index",
    "stream_error_state",
    "stream_response",
    "strict_model_selection",
    "system_message_id",
    "target_api_provider",
    "telemetry_assistant_id",
    "telemetry_assistant_kind",
    "templated_llm_payload",
    "trusted_terminal_local_response",
    "user_base_dir",
    "user_id",
    "validation_request_data",
)

# The slots whose closures capture the state: the handler's nested functions close over it and these slots store them,
# a reference cycle (state -> closure -> state). ``release`` drops exactly these. Plain data stays set: a stream body
# and the callbacks it runs read it after the handler has returned.
CHAT_COMPLETION_CLOSURE_SLOTS: tuple[str, ...] = (
    "_active_provider_uses_openai_oauth",
    "_await_in_stream_preflight_budget",
    "_execute_stream_response",
    "_get_moderation_with_guardian",
    "_is_auth_401_error",
    "_mark_provider_used",
    "_on_stream_full_reply_for_persona_telemetry",
    "_record_openai_oauth_retry",
    "completion_save_message",
    "llm_call_func",
    "rebuild_call_params_for_provider",
    "stream_response",
)


if TYPE_CHECKING:
    _T = TypeVar("_T")

    class _PreflightBudget(Protocol):
        async def __call__(self, awaitable: Awaitable[_T]) -> _T: ...

    class _CompletionBilling(_StreamingBillingRecorder, Protocol):
        async def __aexit__(
            self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None,
        ) -> None: ...

    class _ActiveCredential(TypedDict):
        provider: str
        handle: ProviderCallCredentials


class ChatCompletionCall:
    """The state of one ``create_chat_completion`` call (TASK-13950.26 PR F): one slot per name, no defaults.

    The handler reads and writes them as ``state.<name>``. ``ChatCompletionCall()`` starts empty; the handler's
    prologue builds it with ``from_call_locals(locals())``, which copies only parameters read by the pipeline.
    """

    _active_provider_uses_openai_oauth: Callable[[], bool]
    _await_in_stream_preflight_budget: _PreflightBudget
    _billing_enforcer: _CompletionBilling | None
    _billing_enforcer_entered: bool
    _dep_user_id: str | None
    _estimated_request_tokens: int
    _execute_stream_response: Callable[[Callable[[], object], dict[str, Any], int], Awaitable[StreamingResponse]]
    _get_moderation_with_guardian: Callable[[], ModerationService | GuardianModerationProxy]
    _is_auth_401_error: Callable[[BaseException], bool]
    _mark_provider_used: Callable[[str], Awaitable[bool]]
    _on_stream_full_reply_for_persona_telemetry: Callable[[str], Awaitable[None]]
    _record_openai_oauth_retry: Callable[[str], None]
    _rg_handle_id: str | None
    _self_mon_service: SelfMonitoringService | None
    _supervised_engine: SupervisedPolicyEngine | None
    _track_request_cm: contextlib.AbstractAsyncContextManager[object]
    analyzed_source_sha256: str | None
    client_id: str
    credential_runtime: ProviderCredentialRuntime
    current_loop: asyncio.AbstractEventLoop
    enforce_image_size: bool
    explicit_model_requested: bool
    explicit_provider_requested: bool
    max_image_bytes: int | None
    media_analysis_id: int | None
    metrics: ChatMetricsCollector
    raw_model_input: str | None
    request_id: str
    routing_decision: RoutingDecision | None
    strict_model_selection: bool
    user_base_dir: Path | None
    active_credential: _ActiveCredential
    app_config_override: dict[str, Any] | None
    assistant_context: dict[str, Any] | None
    assistant_parent_message_id: str | None
    attempted_providers: list[str]
    character_card_for_context: dict[str, Any] | None
    character_db_id_for_context: int | None
    chat_macro_intent: dict[str, Any] | None
    cleaned_args: dict[str, Any]
    completion_save_message: Callable[..., Awaitable[str | None]]
    context: AuditContext | None
    continuation_meta: dict[str, Any] | None
    continuation_runtime: dict[str, Any]
    conversation_scope: ConversationScopeParams
    credential_handle: ProviderCallCredentials
    credential_handles: dict[str, ProviderCallCredentials]
    credential_runtime_owned_by_stream: bool
    existing_input_selection: dict[str, Any] | None
    final_conversation_id: str | None
    final_system_message: str | None
    history_admission: dict[str, Any] | None
    initial_provider: str
    input_moderation_chat_type: str | None
    llm_call_func: Callable[[], object]
    model: str | None
    native_history_selection: HistorySelectionV1 | None
    native_stream_failure: HTTPException | None
    oauth_retry_state: dict[str, bool]
    output_moderation_chat_type: str | None
    override_error: dict[str, str] | None
    persona_alias_used: bool
    persona_budget_adjustment_reason: str | None
    persona_budget_auto_adjusted: bool
    persona_budget_tokens_used: int
    persona_debug_meta: dict[str, Any] | None
    persona_debug_requested: bool
    persona_selected_exemplars: list[dict[str, Any]]
    primed_chunks: tuple[object, ...]
    provider: str
    provider_api_key: str | None
    provider_auth_is_resolved: Callable[..., bool]
    provider_manager: ProviderManager | None
    provider_requires_api_key: Callable[[str], bool]
    rebuild_call_params_for_provider: Callable[..., Coroutine[Any, Any, tuple[dict[str, Any], str | None]]]
    refreshed_args: dict[str, Any]
    refreshed_model: str | None
    request_json: str
    request_model_was_explicit: bool
    selected_model: str | None
    selected_provider: str
    should_persist: bool
    should_record_persona_telemetry: bool
    stream_attempt_index: int
    stream_error_state: dict[str, Any]
    stream_response: StreamingResponse
    system_message_id: str | None
    target_api_provider: str
    telemetry_assistant_id: str
    telemetry_assistant_kind: str
    templated_llm_payload: list[dict[str, Any]]
    trusted_terminal_local_response: bool
    user_id: str
    validation_request_data: ChatCompletionRequest
    selected_durable: bool
    selected_request_digest: str | None
    allow_provider_fallback_for_request: bool
    raw_api_provider_input: str | None
    rg_finalized: bool

    PARAMS = CHAT_COMPLETION_PARAMS
    LOCALS = CHAT_COMPLETION_LOCALS
    __slots__ = (*CHAT_COMPLETION_PARAMS, *CHAT_COMPLETION_LOCALS, "__weakref__")

    @classmethod
    def from_call_locals(cls, values: Mapping[str, Any], /) -> ChatCompletionCall:
        """Copy the pipeline's parameters from the handler's initial ``locals()``."""
        self = cls()
        for name in CHAT_COMPLETION_PARAMS:
            setattr(self, name, values[name])
        return self

    def __getattr__(self, name: str) -> Any:
        if name in type(self).__slots__:
            raise UnboundLocalError(f"cannot access local variable '{name}' where it is not associated with a value")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def release(self) -> None:
        """Drop the slots that hold closures, partials and the response, breaking the state <-> closure cycle.

        Without it a finished request's DB handle, request body and credentials stay alive until a cyclic GC.
        Only those slots go: a streaming body runs after the handler returns and reads plain data slots such as
        ``history_admission``, whereas no late reader reads a closure slot (the closures are passed to their
        callers directly). Safe to call twice, and on a state with unset slots.
        """
        for name in CHAT_COMPLETION_CLOSURE_SLOTS:
            with contextlib.suppress(AttributeError):
                delattr(self, name)
