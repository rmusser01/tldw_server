# Server_API/app/api/v1/endpoints/chat.py
# Description: This code provides a FastAPI endpoint for all Chat-related functionalities.
#
# Imports
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import inspect
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Awaitable
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache, partial, wraps
from typing import Any, Callable, Literal, ParamSpec, TypeVar

from fastapi import (
    APIRouter,
    Body,
    Depends,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    status,
)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import tldw_Server_API.app.api.v1.API_Deps.DB_Deps as _db_deps
import tldw_Server_API.app.api.v1.utils.media_analysis as _media_analysis
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    TokenScopeGuard,
    User,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
    require_expected_user,
    resolve_user_id_for_request,
)
from tldw_Server_API.app.api.v1.schemas.history_selection_schemas import (
    HistoryCaptureRequestV1,
    HistoryCaptureResultV1,
    LegacyHistoryProjectionV1,
    LegacyProjectionConfirmEnvelopeV1,
)
from tldw_Server_API.app.api.v1.utils.media_analysis import (
    media_source_sha256,
    prepare_analysis_text,
)
from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    apply_llm_provider_overrides_to_listing,
    capture_provider_override_call_snapshot,
    get_llm_provider_override,
    get_llm_provider_overrides_snapshot,
    get_override_model_priority,
)
from tldw_Server_API.app.core.Utils.base64url import SignatureMismatchError, verify_signed_token
from tldw_Server_API.app.core.Utils.image_validation import (
    get_max_base64_bytes,
)

# Import new modules for integration


def is_authentication_required() -> bool:
    """Legacy shim used by tests to toggle auth enforcement.

    Production code relies on AuthNZ middleware and settings; tests patch this
    function on the chat module to simulate authentication-disabled scenarios.
    """
    return True


from loguru import logger
from pydantic import BaseModel, Field

from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import get_audit_service_for_user
from tldw_Server_API.app.api.v1.API_Deps.billing_deps import (
    LimitEnforcer,
    get_billing_org_id,
    require_within_limit,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.document_chat_scope import (
    DocumentChatQuery,
    document_chat_unavailable,
    require_linked_document_chat,
)
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import try_get_job_manager
from tldw_Server_API.app.api.v1.API_Deps.llm_routing_deps import (
    get_request_routing_decision_store,
)
from tldw_Server_API.app.api.v1.API_Deps.personalization_deps import (
    UsageEventLogger,
    get_usage_event_logger,
)
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import (
    enforce_llm_quota,
    enforce_llm_quota_if_the_router_was_refused,
)
from tldw_Server_API.app.api.v1.schemas.chat_commands_schemas import ChatCommandInfo, ChatCommandsListResponse
from tldw_Server_API.app.api.v1.schemas.chat_conversation_schemas import (
    ChatAnalyticsBucket,
    ChatAnalyticsPagination,
    ChatAnalyticsResponse,
    ConversationListItem,
    ConversationListPagination,
    ConversationListResponse,
    ConversationMetadata,
    ConversationScopeParams,
    ConversationTreeNode,
    ConversationTreePagination,
    ConversationTreeResponse,
    ConversationUpdateRequest,
)
from tldw_Server_API.app.api.v1.schemas.chat_dictionary_schemas import (
    ValidateDictionaryRequest,
    ValidateDictionaryResponse,
    ValidationIssue,
)
from tldw_Server_API.app.api.v1.schemas.chat_knowledge_schemas import (
    KnowledgeSaveRequest,
    KnowledgeSaveResponse,
)
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    RagContext,
    SavedMediaAnalysisResponse,
)
from tldw_Server_API.app.api.v1.utils import chat_http_errors as _chat_http_errors
from tldw_Server_API.app.api.v1.utils.chat_http_errors import (  # noqa: F401 - re-exported, moved by TASK-13950.26
    _PROVIDER_CREDENTIAL_MESSAGES,
    _build_chat_error_audit_metadata,
    _model_not_available_detail,
    _provider_credential_error_code,
    _provider_credential_http_exception,
    _provider_credential_http_exception_for_code,
)
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.notes_sync_errors import (
    NOTES_SYNC_EXCEPTIONS,
    notes_sync_http_error,
)
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ, SYSTEM_LOGS
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import (
    ChatSettingsSizeError,
)
from tldw_Server_API.app.core.Character_Chat.modules.character_utils import (
    map_sender_to_role,
)
from tldw_Server_API.app.core.Chat import command_router
from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAuthenticationError,
    ChatConfigurationError,
)
from tldw_Server_API.app.core.Chat.chat_exceptions import (
    set_request_id,
)
from tldw_Server_API.app.core.Chat.chat_metrics import get_chat_metrics as get_chat_metrics
from tldw_Server_API.app.core.Chat.chat_service import (
    build_call_params_from_request as build_call_params_from_request,
)
from tldw_Server_API.app.core.Chat.chat_service import (
    estimate_tokens_from_json,  # noqa: F401 - read by tests and the completion modules
    execute_streaming_call,  # noqa: F401 - read through _CHAT_COMPLETION_DEPS
    resolve_provider_api_key,  # noqa: F401 - read through _CHAT_COMPLETION_DEPS
)
from tldw_Server_API.app.core.Chat.chat_service import (
    resolve_provider_and_model as resolve_provider_and_model,
)
from tldw_Server_API.app.core.Chat.chat_target_resolution import (
    config_default_llm_provider,
    get_default_model_for_provider,
    get_default_provider,
)
from tldw_Server_API.app.core.Chat.command_authorization import (
    authorize_command,
    build_command_authorization_context,
)
from tldw_Server_API.app.core.Chat.completion_admission import (  # noqa: F401 - re-exported, moved by TASK-13950.26
    _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.Chat.completion_execution import (  # noqa: F401 - re-exported, moved by TASK-13950.26
    _build_test_mode_chat_response,
)
from tldw_Server_API.app.core.Chat.completion_preparation import (  # noqa: F401 - re-exported, moved by TASK-13950.26
    _assemble_persona_runtime_guidance,
    _derive_endpoint_provenance,
    _format_persona_exemplar_guidance,
    _persist_system_message_if_needed,
    _system_message_guard,
    _system_message_locks,
)
from tldw_Server_API.app.core.Chat.conversation_scope import (
    _resolve_conversation_scope,
    _scoped_conversation_fields,
    _verify_conversation_ownership,
)
from tldw_Server_API.app.core.Chat.knowledge_save import (
    KnowledgeFlashcardError,
    resolve_knowledge_flashcard,
)
from tldw_Server_API.app.core.Chat.persistence_service import (
    _process_content_for_db_sync as _process_content_for_db_sync,
)
from tldw_Server_API.app.core.Chat.persistence_service import (
    _save_message_turn_to_db as _save_message_turn_to_db,
)
from tldw_Server_API.app.core.Chat.streaming_utils import (
    provider_result_contains_error,
    sanitized_provider_stream_exception,
)
from tldw_Server_API.app.core.Chat.validate_dictionary import validate_dictionary as _validate_dictionary
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.transaction_utils import sync_db_transaction
from tldw_Server_API.app.core.exceptions import (
    LLMPolicyRefusal,
    LLMQuotaExceededError,
    raise_detached_error,
)
from tldw_Server_API.app.core.LLM_Calls.routing import (
    InMemoryRoutingDecisionStore,
    RouterRequest,
    RoutingUsageContext,
    extract_router_choice,  # noqa: F401 - legacy tests patch/use this endpoint symbol
    extract_router_usage,
    route_model,
)
from tldw_Server_API.app.core.LLM_Calls.routing import auto_select as _auto_select
from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import (
    extract_latest_user_turn_text as _extract_latest_user_turn_text,
)
from tldw_Server_API.app.core.Notes.organization_capture import (
    active_coordinator,
    capture_note_upsert,
    conversation_keyword_update,
    replace_conversation_keywords,
    stable_note_id,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_helpers import (
    derive_trusted_credential_scope,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionError,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCredentialRuntime,
)
from tldw_Server_API.app.core.testing import (
    env_flag_enabled as _shared_env_flag_enabled,
)
from tldw_Server_API.app.core.testing import (
    is_truthy as _shared_is_truthy,
)
from tldw_Server_API.app.core.Usage.llm_budget_guard import enforce_llm_budget
from tldw_Server_API.app.core.Usage.llm_call_context import (
    llm_call_context,
)
from tldw_Server_API.app.core.Workspaces.assistant_defaults import (
    project_assistant_startup,
)

from . import chat_dictionaries, chat_documents, chat_grammars
from .llm_providers import get_configured_providers


async def _own_key_before_the_hosted_plan(current_user: Any, provider: str, billing_org_id: Any) -> bool | None:
    """Whether the user's own key serves ``provider``; None when the hosted plan does not check this request.

    Asked once per request: ``enforce_llm_quota`` reuses the answer (ADR-083).
    """
    if not _enforcement.enforcement_enabled() or billing_org_id is None:
        return None
    return await _usage_quota_deps.users_own_key_serves(getattr(current_user, "id", None), provider)


async def _override_error_before_the_key(
    provider: str, model: str | None, user_id: Any, *, macro: bool
) -> dict[str, str] | None:
    """Chat's first admin-override check, made before input moderation and before the call's key is resolved.

    A disabled provider and a denied model are refused on every key. A model off ``allowed_models`` is refused unless
    the user's own key serves the provider (``users_own_key_serves``, asked only then), so a request the server's key
    would refuse is refused before moderation runs. A macro runs later as a job on the server's key, so it is always
    held to the list (TASK-15582, TASK-15615). ``credential_runtime.resolve`` checks the list again on the key it
    resolves. Raises ``ByokResolutionError("credential_store_unavailable")`` when the store cannot be read.
    """
    error = _llm_provider_overrides.validate_provider_override(provider, model)
    if (
        error is not None
        and error.get("error_code") == "model_not_allowed"
        and not macro
        and await _usage_quota_deps.users_own_key_serves(user_id, provider)
    ):
        return None
    return error


async def _enter_the_hosted_plans_enforcer(billing_org_id: Any, estimated_tokens: int, request_id: str) -> LimitEnforcer | None:
    """Enter the hosted plan's LLM-token enforcer for this request; None when its lookup fails (fail-open).

    Raises the plan's 402 or 429 when the org is over its plan.
    """
    try:
        enforcer = _billing_deps.LimitEnforcer(
            billing_org_id, LimitCategory.LLM_TOKENS_MONTH, estimated_units=max(1, estimated_tokens),
            op_id=f"chat:{request_id}:tokens",
        )
        await enforcer.__aenter__()
        return enforcer
    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as billing_err:
        logger.debug(f"Billing token pre-check failed (fail-open): {billing_err}")
        return None


async def _the_hosted_plan_refuses(billing_org_id: Any, estimated_tokens: int) -> bool:
    """Whether the hosted plan would refuse a server-key call of this size for the org now (TASK-15481).

    The pre-check's own answer, so an own-key request learns it without being checked or counted: the
    enforcer entered here records nothing and is dropped. A billing data-source failure follows
    ``BILLING_ENFORCEMENT_FAILURE_MODE`` inside the enforcer, as for the server-key pre-check (open: the plan
    admits; closed: it refuses). Any other error from the check answers True: the request still runs on the
    user's key, only its failover is withheld.
    """
    try:
        await _billing_deps.LimitEnforcer(
            billing_org_id, LimitCategory.LLM_TOKENS_MONTH, estimated_units=max(1, estimated_tokens),
        ).__aenter__()
    except HTTPException:
        return True
    except Exception as billing_err:  # noqa: BLE001 - asking about a failover must never fail an own-key request
        logger.warning(f"Hosted plan check for a failover failed; failover withheld: {type(billing_err).__name__}")
        return True
    return False


#######################################################################################################################
#
# ---------------------------------------------------------------------------
# Constants & helpers
# ---------------------------------------------------------------------------
router = APIRouter()
conversations_alias_router = APIRouter()

router.include_router(chat_dictionaries.router)
router.include_router(chat_documents.router)
router.include_router(chat_grammars.router)

# Backward-compatible endpoint re-exports for unit tests and legacy imports
# that still reference dictionary handlers from this module.
create_chat_dictionary = chat_dictionaries.create_chat_dictionary
list_chat_dictionaries = chat_dictionaries.list_chat_dictionaries
get_chat_dictionary = chat_dictionaries.get_chat_dictionary
update_chat_dictionary = chat_dictionaries.update_chat_dictionary
delete_chat_dictionary = chat_dictionaries.delete_chat_dictionary
add_dictionary_entry = chat_dictionaries.add_dictionary_entry
list_dictionary_entries = chat_dictionaries.list_dictionary_entries
update_dictionary_entry = chat_dictionaries.update_dictionary_entry
delete_dictionary_entry = chat_dictionaries.delete_dictionary_entry
bulk_dictionary_entry_operations = chat_dictionaries.bulk_dictionary_entry_operations
reorder_dictionary_entries = chat_dictionaries.reorder_dictionary_entries
process_text_with_dictionaries = chat_dictionaries.process_text_with_dictionaries
import_dictionary = chat_dictionaries.import_dictionary
export_dictionary = chat_dictionaries.export_dictionary
export_dictionary_json = chat_dictionaries.export_dictionary_json
import_dictionary_json = chat_dictionaries.import_dictionary_json
list_dictionary_activity = chat_dictionaries.list_dictionary_activity
list_dictionary_versions = chat_dictionaries.list_dictionary_versions
get_dictionary_version = chat_dictionaries.get_dictionary_version
revert_dictionary_version = chat_dictionaries.revert_dictionary_version
get_dictionary_statistics = chat_dictionaries.get_dictionary_statistics
create_chat_grammar = chat_grammars.create_chat_grammar
list_chat_grammars = chat_grammars.list_chat_grammars
get_chat_grammar = chat_grammars.get_chat_grammar
update_chat_grammar = chat_grammars.update_chat_grammar
delete_chat_grammar = chat_grammars.delete_chat_grammar


def _chat_connectors_enabled() -> bool:
    """Feature flag for chat connectors v2 (email/issue/wiki exports)."""
    return _shared_env_flag_enabled("CHAT_CONNECTORS_V2_ENABLED")


# Load configuration values from config
import tldw_Server_API.app.api.v1.API_Deps.billing_deps as _billing_deps
import tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps as _ChaCha_Notes_DB_Deps
import tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps as _usage_quota_deps
import tldw_Server_API.app.core.AuthNZ.crypto_utils as _crypto_utils
import tldw_Server_API.app.core.AuthNZ.rbac as _rbac
import tldw_Server_API.app.core.Billing.enforcement as _enforcement
import tldw_Server_API.app.core.Character_Chat.chat_settings_validation as _chat_settings_validation
import tldw_Server_API.app.core.Chat.chat_metrics as _chat_metrics
import tldw_Server_API.app.core.Chat.chat_service as _chat_service
import tldw_Server_API.app.core.Chat.completion_admission as _completion_admission
import tldw_Server_API.app.core.Chat.completion_execution as _completion_execution
import tldw_Server_API.app.core.Chat.completion_preparation as _completion_preparation
import tldw_Server_API.app.core.Chat.provider_manager as _provider_manager
import tldw_Server_API.app.core.Chat.request_queue as _request_queue
import tldw_Server_API.app.core.config as __config
import tldw_Server_API.app.core.LLM_Calls.gateway as _gateway
import tldw_Server_API.app.core.LLM_Calls.routing as _routing
import tldw_Server_API.app.core.Metrics.metrics_manager as _metrics_manager
import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as _llm_provider_overrides
import tldw_Server_API.app.core.testing as _testing
from tldw_Server_API.app.core.Chat import call_state as _call_state
from tldw_Server_API.app.core.Chat import completion_settings as _completion_settings
from tldw_Server_API.app.core.Chat.completion_settings import DEFAULT_SAVE_TO_DB as DEFAULT_SAVE_TO_DB
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.config_sections.auth import load_auth_config, resolve_jwt_secret_key
from tldw_Server_API.app.core.config_sections.chat import parse_chat_integer, provider_fallback_enabled_env

_config = _completion_settings.CONFIG
_chat_config = _completion_settings.CHAT_CONFIG
_chat_commands_config = {}
if _config and _config.has_section('Chat-Commands'):
    try:
        _chat_commands_config = dict(_config.items('Chat-Commands'))
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        _chat_commands_config = {}

# Use centralized image limits/utilities (config-aware)
# Back-compat for tests expecting a constant from this module
MAX_BASE64_BYTES: int = get_max_base64_bytes()
# Provider fallback setting - disabled by default for production stability
ENABLE_PROVIDER_FALLBACK: bool = _chat_config.get('enable_provider_fallback', 'False').lower() == 'true'


def _cfg_float(key: str, fallback: float) -> float:
    try:
        raw = _chat_config.get(key)
        return float(raw) if raw is not None else fallback
    except (TypeError, ValueError):
        return fallback


RECENCY_HALF_LIFE_DAYS: float = _cfg_float("half_life_days", 14.0)
CHAT_BM25_WEIGHT: float = _cfg_float("w_bm25", 0.65)
CHAT_RECENCY_WEIGHT: float = _cfg_float("w_recency", 0.35)
ANALYTICS_MAX_RANGE_DAYS: int = _completion_settings.chat_limit("analytics_max_range_days", 180)
TREE_MESSAGE_CAP_MAX: int = _completion_settings.chat_limit("tree_message_cap_max", 500)
TREE_MESSAGE_CAP_DEFAULT: int = _completion_settings.chat_limit(
    "tree_message_cap_default", 200, maximum=TREE_MESSAGE_CAP_MAX
)


# Chat-Commands feature toggles (env overrides take priority)
def _cfg_bool_cmds(env_name: str, cfg_key: str, fallback: bool) -> bool:
    v = os.getenv(env_name)
    if isinstance(v, str) and v.strip():
        return _shared_is_truthy(v)
    try:
        raw = _chat_commands_config.get(cfg_key) if _chat_commands_config else None
        return _shared_is_truthy(raw) if raw is not None else fallback
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return fallback


# Feature flag: queued execution of chat calls via workers (default disabled)
try:
    QUEUED_EXECUTION: bool = __config.chat_queued_execution_enabled(_config)
except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
    QUEUED_EXECUTION = False


def _to_bool(val: str) -> bool:
    return _shared_is_truthy(val)


def _resolve_base64_image_limit_enforcement() -> bool:
    """Return True when base64 image size enforcement should run at ingress."""
    env_val = os.getenv("CHAT_ENFORCE_BASE64_IMAGE_LIMIT")
    if isinstance(env_val, str) and env_val.strip():
        return _to_bool(env_val)
    cfg_val = _chat_config.get("enforce_base64_image_limit") if _chat_config else None
    if cfg_val is None:
        # Default to enforcing base64 image limits unless explicitly disabled.
        return True
    return _to_bool(cfg_val)


# Optional flag: allow auto-switch from 'local-llm' to 'openai' when an
# OpenAI key is present. Intended primarily for tests; disabled by default.
_env_autoswitch = os.getenv("ALLOW_AUTOSWITCH_TO_OPENAI")
if _env_autoswitch is not None:
    ALLOW_AUTOSWITCH_TO_OPENAI: bool = _to_bool(_env_autoswitch)
else:
    _cfg_autoswitch = _chat_config.get("allow_autoswitch_to_openai") if _chat_config else None
    ALLOW_AUTOSWITCH_TO_OPENAI = _to_bool(_cfg_autoswitch) if _cfg_autoswitch is not None else False

def _schedule_audit_background_task(awaitable: Any, *, task_name: str) -> asyncio.Task[Any] | None:
    """Schedule audit work and observe failures to avoid silent task exceptions."""
    try:
        task = asyncio.create_task(awaitable)
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Failed to schedule audit task {} error_type={}",
            task_name,
            type(exc).__name__,
        )
        return None

    def _consume(completed: asyncio.Task[Any]) -> None:
        if completed.cancelled():
            return
        try:
            exc = completed.exception()
        except asyncio.CancelledError:
            return
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as observe_exc:
            logger.debug(
                "Audit task {} observation failed error_type={}",
                task_name,
                type(observe_exc).__name__,
            )
            return
        if exc is not None:
            logger.debug(
                "Audit task {} failed error_type={}",
                task_name,
                type(exc).__name__,
            )

    task.add_done_callback(_consume)
    return task


async def _build_context_and_messages_compat(
    *,
    chat_db: Any,
    request_data: Any,
    loop: asyncio.AbstractEventLoop,
    metrics: Any,
    default_save_to_db: bool,
    final_conversation_id: str | None,
    save_message_fn: Callable[..., Any],
    runtime_state: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Call build_context_and_messages with backward-compatible kwargs.

    Some tests still monkeypatch the older helper signature that predates the
    optional runtime_state parameter. Retry without that kwarg when needed so
    legacy test doubles continue to work.
    """
    call_kwargs = {
        "chat_db": chat_db,
        "request_data": request_data,
        "loop": loop,
        "metrics": metrics,
        "default_save_to_db": default_save_to_db,
        "final_conversation_id": final_conversation_id,
        "save_message_fn": save_message_fn,
    }
    try:
        signature = inspect.signature(_chat_service.build_context_and_messages)
    except (TypeError, ValueError):
        signature = None

    if signature is None or "runtime_state" in signature.parameters:
        return await _chat_service.build_context_and_messages(
            **call_kwargs,
            runtime_state=runtime_state,
        )

    return await _chat_service.build_context_and_messages(**call_kwargs)




_trusted_credential_runtime_scope = derive_trusted_credential_scope


async def _select_auto_chat_llm_router_choice(
    *,
    router_request: RouterRequest,
    policy: Any,
    candidates: list[dict[str, Any]],
    provider_listing: dict[str, Any],
    request: Request,
    current_user: User | None,
    request_id: str | None,
    credential_runtime: ProviderCredentialRuntime,
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    try:
        request_state = getattr(request, "state", None)
        user_id = getattr(request_state, "user_id", None)
        api_key_id = getattr(request_state, "api_key_id", None)
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        user_id = None
        api_key_id = None

    terminal_credential_error: BaseException | None = None
    router_credential_handle: Any | None = None
    router_use_recorded = False
    router_mark_retryable = False
    router_use_lock = asyncio.Lock()

    def _router_result_is_usable(response: Any) -> bool:
        # Router output is a constrained JSON control response, so retain its
        # legacy textual error-prefix rejection while normal Chat preserves
        # assistant-authored strings verbatim.
        return _chat_service._nonstream_provider_result_is_usable(response) and not (
            provider_result_contains_error(response, legacy_error_prefix=True)
        )

    async def _record_router_use_once(handle: Any) -> bool:
        """Record request-local router use, retaining an explicit-false retry."""

        nonlocal router_mark_retryable, router_use_recorded
        async with router_use_lock:
            if router_use_recorded:
                return True
            persisted = await credential_runtime.mark_used(handle)
            if persisted is False:
                router_mark_retryable = True
                return False
            router_mark_retryable = False
            router_use_recorded = True
            return True

    async def _execute_router_call(router_model, router_messages):
        nonlocal router_credential_handle, terminal_credential_error
        try:
            handle = await credential_runtime.resolve(
                router_model.provider,
                model=router_model.model,
            )
            router_credential_handle = handle
        except (ByokResolutionError, ChatAuthenticationError, ChatConfigurationError) as exc:
            terminal_credential_error = exc
            raise

        metrics = _chat_metrics.get_chat_metrics()
        provider_manager = _provider_manager.get_provider_manager()
        router_started_at = time.time()

        async def _mark_late_router_choice(response: Any) -> None:
            if _router_result_is_usable(response):
                await _record_router_use_once(handle)

        try:
            with llm_call_context(records_itself=True):
                response = await await_owned_worker(
                    _gateway.perform_chat_api_call_async(
                        api_endpoint=router_model.provider,
                        messages_payload=router_messages,
                        api_key=handle.api_key,
                        model=router_model.model,
                        max_tokens=64,
                        streaming=False,
                        user_identifier=str(getattr(current_user, "id", "auto-router")),
                        llm_surface="chat.completions.router",
                        app_config=handle.app_config,
                        credentials_resolved=handle.credentials_resolved,
                        _endpoint_provenance=_derive_endpoint_provenance(
                            handle,
                            request_override=False,
                        ),
                        **{PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: handle},
                    ),
                    on_cancel_result=_mark_late_router_choice,
                )
            if not _router_result_is_usable(response):
                raise_detached_error(
                    sanitized_provider_stream_exception("provider_unavailable")
                )
        except (ByokResolutionError, ChatAuthenticationError, ChatConfigurationError) as exc:
            terminal_credential_error = exc
            raise
        except asyncio.CancelledError:
            raise
        except LLMPolicyRefusal:
            # A moderation block of the router prompt: the caller's 400, not a router provider failure.
            raise
        except LLMQuotaExceededError:
            # The user's limit, not the router provider's health: no failure recorded. The routing
            # runtime falls back to rules routing, and the boundary check below returns the 402.
            raise
        except Exception as router_error:  # noqa: BLE001 - provider trust boundary
            latency = time.time() - router_started_at
            bounded_error = sanitized_provider_stream_exception(router_error)
            metrics.track_llm_call(
                router_model.provider,
                router_model.model,
                latency,
                success=False,
                error_type=type(bounded_error).__name__,
            )
            if provider_manager:
                provider_manager.record_failure(
                    router_model.provider,
                    bounded_error,
                )
            raise_detached_error(bounded_error)

        try:
            await await_owned_worker(_record_router_use_once(handle))
        except asyncio.CancelledError:
            raise
        except Exception as mark_error:  # noqa: BLE001 - usage persistence is best effort
            logger.debug(
                "Auto chat router credential mark skipped error_type={}",
                type(mark_error).__name__,
            )

        latency = time.time() - router_started_at
        metrics.track_llm_call(
            router_model.provider,
            router_model.model,
            latency,
            success=True,
        )
        if provider_manager:
            provider_manager.record_success(router_model.provider, latency)
        usage = extract_router_usage(response)
        metrics.track_tokens(
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            model=router_model.model,
            provider=router_model.provider,
        )
        return response

    async def _log_router_usage(router_model, usage, latency_ms):
        try:
            await await_owned_worker(
                _routing.log_model_router_usage(
                    context=RoutingUsageContext(
                        surface="chat",
                        endpoint="POST:/api/v1/chat/completions",
                        user_id=user_id,
                        key_id=api_key_id,
                        request_id=request_id,
                        conversation_id=router_request.scope,
                    ),
                    provider=router_model.provider,
                    model=router_model.model,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    total_tokens=usage["total_tokens"],
                    latency_ms=latency_ms,
                    estimated=usage["total_tokens"] == 0,
                    credential_source=getattr(router_credential_handle, "credential_source", None),
                )
            )
        except asyncio.CancelledError:
            raise
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Auto chat router usage logging skipped error_type={}",
                type(exc).__name__,
            )

    try:
        result = await _routing.select_llm_router_choice(
            router_request=router_request,
            policy=policy,
            candidates=candidates,
            provider_listing=provider_listing,
            execute_router_call=_execute_router_call,
            log_router_usage=_log_router_usage,
        )
        if (
            router_mark_retryable
            and not router_use_recorded
            and router_credential_handle is not None
        ):
            try:
                await await_owned_worker(
                    _record_router_use_once(router_credential_handle)
                )
            except asyncio.CancelledError:
                raise
            except Exception as mark_error:  # noqa: BLE001 - best-effort retry
                logger.debug(
                    "Auto chat router credential mark retry skipped error_type={}",
                    type(mark_error).__name__,
                )
        if terminal_credential_error is not None:
            raise terminal_credential_error
        return result
    except (ByokResolutionError, ChatAuthenticationError, ChatConfigurationError, LLMPolicyRefusal):
        raise
    except asyncio.CancelledError:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Auto chat LLM router call failed: {}", exc)
        return None, {"error": type(exc).__name__}


async def _resolve_auto_chat_routing_decision(
    request_data: ChatCompletionRequest,
    *,
    request: Request,
    sticky_store: InMemoryRoutingDecisionStore,
    current_user: User | None,
    request_id: str | None,
    credential_runtime: ProviderCredentialRuntime,
) -> tuple[Any | None, dict[str, Any]]:
    """Resolve `model='auto'` into a canonical provider/model pair."""
    provider_overrides = get_llm_provider_overrides_snapshot()
    provider_listing = apply_llm_provider_overrides_to_listing(
        await asyncio.to_thread(get_configured_providers),
        overrides=provider_overrides,
    )
    default_provider = str(
        provider_listing.get("default_provider") or _get_default_provider()
    ).strip().lower() or _get_default_provider()
    return await _auto_select.select_auto_route(
        surface="chat",
        request_model=str(getattr(request_data, "model", "") or ""),
        explicit_provider=getattr(request_data, "api_provider", None),
        routing_override=getattr(request_data, "routing", None),
        provider_listing=provider_listing,
        server_default_provider=default_provider,
        priority_resolver=partial(
            get_override_model_priority,
            overrides=provider_overrides,
        ),
        requested_capabilities=_auto_select.extract_routing_requested_capabilities(request_data),
        latest_user_turn=_extract_latest_user_turn_text(getattr(request_data, "messages", [])),
        scope=getattr(request_data, "conversation_id", None),
        routing_context={
            "stream": bool(getattr(request_data, "stream", False)),
            "response_format": bool(getattr(request_data, "response_format", None)),
        },
        sticky_store=sticky_store,
        select_choice=partial(
            _select_auto_chat_llm_router_choice,
            request=request,
            current_user=current_user,
            request_id=request_id,
            credential_runtime=credential_runtime,
        ),
        route_model_fn=route_model,
    )


# ------------------------------------------------------------------------------------
# New Endpoints: Chat Commands discovery and Dictionary Validation
# ------------------------------------------------------------------------------------


@router.get(
    "/commands",
    response_model=ChatCommandsListResponse,
    summary="List available slash commands",
    description=(
        "Returns available chat slash commands with their descriptions."
        " Commands requiring a permission are filtered by the current user's privileges."
    ),
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.commands.list")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.commands.list")),
    ],
)
async def list_chat_commands(
    current_user: User = Depends(get_request_user),
):
    def _as_chat_command_from_spec(name: str, spec: Any) -> ChatCommandInfo:
        return ChatCommandInfo(
            name=name,
            description=getattr(spec, "description", name),
            required_permission=getattr(spec, "required_permission", None),
            usage=getattr(spec, "usage", None),
            args=list(getattr(spec, "args", []) or []),
            requires_api_key=bool(getattr(spec, "requires_api_key", True)),
            rate_limit=(
                getattr(spec, "rate_limit", None)
                or command_router.default_rate_limit_display()
            ),
            rbac_required=bool(
                getattr(
                    spec,
                    "rbac_required",
                    bool(getattr(spec, "required_permission", None)),
                )
            ),
        )

    def _current_auth_user_id(user: User) -> int | None:
        raw_user_id = getattr(user, "id", None)
        if raw_user_id is None:
            return None
        try:
            return int(raw_user_id)
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            return None

    # If commands are globally disabled, return empty list for discoverability
    if not command_router.commands_enabled():
        return ChatCommandsListResponse(commands=[])

    items: list[ChatCommandInfo] = []
    try:
        reg = getattr(command_router, "_registry", {})
        if not isinstance(reg, dict) or not reg:
            return ChatCommandsListResponse(commands=[])
        command_ctx = command_router.CommandContext(
            user_id=str(getattr(current_user, "id", "anonymous")),
            auth_user_id=_current_auth_user_id(current_user),
            request_meta={
                "permissions": list(getattr(current_user, "permissions", []) or []),
                "roles": list(getattr(current_user, "roles", []) or []),
                "is_admin": bool(getattr(current_user, "is_admin", False)),
                "auth_mode": load_auth_config().mode,
                "is_single_user_owner": bool(
                    getattr(current_user, "is_single_user_owner", False)
                ),
            },
        )
        auth_context = build_command_authorization_context(command_ctx)
        for name, spec in reg.items():  # type: ignore
            decision = authorize_command(
                spec=spec,
                context=auth_context,
                permission_checker=_rbac.user_has_permission,
            )
            if decision.allowed:
                items.append(_as_chat_command_from_spec(name, spec))
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return ChatCommandsListResponse(commands=[])

    return ChatCommandsListResponse(commands=items)


@router.post(
    "/dictionaries/validate",
    response_model=ValidateDictionaryResponse,
    summary="Validate a chat dictionary payload",
    description=(
        "Validates a chat dictionary JSON payload and returns a structured report"
        " including errors, warnings, and basic entry statistics."
    ),
    tags=["chat"],
    responses={
        status.HTTP_200_OK: {"description": "Validation report produced successfully"},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"description": "Invalid request schema"},
    },
    dependencies=[
        Depends(rbac_rate_limit("chat.dictionaries.validate")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.dictionaries.validate")),
        Depends(get_request_user),
    ],
)
async def validate_chat_dictionary(
    req: ValidateDictionaryRequest = Body(...),
):
    """Run server-side validation for a chat dictionary, returning taxonomy-aligned results."""
    result = _validate_dictionary(req.data, schema_version=req.schema_version, strict=req.strict)
    return ValidateDictionaryResponse(
        ok=result.ok,
        schema_version=result.schema_version,
        errors=[ValidationIssue(**e) for e in result.errors],
        warnings=[ValidationIssue(**w) for w in result.warnings],
        entry_stats=result.entry_stats,
        suggested_fixes=result.suggested_fixes,
        partial=result.partial,
        partial_reason=result.partial_reason,
    )


# --- Helper Functions ---


@lru_cache(maxsize=1)
def _config_default_llm_provider() -> str | None:
    """Compatibility wrapper for tests patching the endpoint config loader."""
    return config_default_llm_provider(__config.load_and_log_configs())


def _get_default_provider() -> str:
    """Compatibility wrapper for tests patching ordinary chat defaults."""
    return get_default_provider(
        config_resolver=_config_default_llm_provider,
        test_mode_resolver=_testing.is_test_mode,
    )


def _get_default_model_for_provider_name(target_provider: str) -> str | None:
    """Compatibility wrapper for ordinary chat's patchable override helpers."""
    return get_default_model_for_provider(
        target_provider,
        override_default_resolver=_llm_provider_overrides.get_override_default_model,
        override_resolver=get_llm_provider_override,
        config_loader=lambda: _config,
    )


def _should_enforce_strict_model_selection() -> bool:
    """Return whether explicit model/provider requests should be strictly enforced."""
    raw = os.getenv("CHAT_ENFORCE_STRICT_MODEL_SELECTION")
    if raw is not None:
        return _shared_is_truthy(raw)
    return not _testing.is_test_mode()


def _validate_explicit_model_availability(
    provider: str, model: str, *, api_key: str | None = None,
    app_config: dict[str, Any] | None = None, credentials_resolved: bool = False,
    endpoint_provenance: str | None = None,
) -> dict[str, Any] | None:
    """Validate explicit model selection against known provider inventory when available."""
    provider_name = (provider or "").strip()
    model_name = (model or "").strip()
    if not provider_name or not model_name:
        return None

    try:
        if credentials_resolved:
            availability = _chat_service.is_model_known_for_provider(
                provider_name, model_name, api_key=api_key,
                app_config=app_config, credentials_resolved=True,
                endpoint_provenance=endpoint_provenance,
            )
        else:
            availability = _chat_service.is_model_known_for_provider(provider_name, model_name)
    except (ChatAuthenticationError, ChatConfigurationError):
        # The model list could not be read. Dispatch repeats the authoritative check inside the credential
        # refresh-and-retry path, so a rejected OAuth token still refreshes (review I3).
        return None
    if availability is None or availability:
        return None

    return _model_not_available_detail(provider_name, model_name)


def _active_message_sync_service(current_user: Any, scope: Any) -> Any:
    """Look ``character_messages._active_message_sync_service`` up at call time (tests patch it there; core must not import the api layer)."""
    from tldw_Server_API.app.api.v1.endpoints import character_messages as _character_messages

    return _character_messages._active_message_sync_service(current_user, scope)


_THIS_MODULE = sys.modules[__name__]


class _ChatCompletionDeps:
    """Call-time access to the remaining endpoint-patched completion dependencies."""

    __slots__ = ()
    NAMES: frozenset[str] = frozenset(
        {
            "_get_default_provider",
            "ALLOW_AUTOSWITCH_TO_OPENAI",
            "_build_context_and_messages_compat",
            "_validate_explicit_model_availability",
            "resolve_provider_api_key",
            "QUEUED_EXECUTION",
            "execute_streaming_call",
        }
    )

    def __getattr__(self, name: str) -> Any:
        if name not in self.NAMES:
            raise AttributeError(name)
        return getattr(_THIS_MODULE, name)


_CHAT_COMPLETION_DEPS = _ChatCompletionDeps()


_verify_selected_durable_wire = _completion_admission.verify_selected_durable_wire


_settle_selected_durable_result = _completion_preparation._settle_selected_durable_result


def _is_provider_fallback_enabled() -> bool:
    """Return whether provider fallback is enabled, honoring an env override."""
    env_val = provider_fallback_enabled_env()
    if env_val is not None:
        return _shared_is_truthy(env_val)
    return ENABLE_PROVIDER_FALLBACK


async def _prepare_saved_media_analysis(state: _call_state.ChatCompletionCall) -> None:
    """Load the owner's saved text after validating the client-supplied payload."""
    if state.media_analysis_id is None:
        raise HTTPException(400, "A saved media ID is required for media analysis.")
    message = state.request_data.messages[-1]
    if message.role != "user" or not isinstance(message.content, str):
        raise HTTPException(400, "Media analysis requires a plain-text user message.")
    if not state.request_model_was_explicit:
        try:
            default_model = _get_default_model_for_provider_name(state.selected_provider)
        except ByokResolutionError as exc:
            raise_detached_error(_provider_credential_http_exception(exc))
        if default_model:
            state.selected_model = default_model
            state.request_data.model = default_model
    media_db_dependency = _db_deps.get_media_db_for_user
    media_db_dep = state.request.app.dependency_overrides.get(
        media_db_dependency, media_db_dependency
    )
    async with asynccontextmanager(media_db_dep)(state.request, state.current_user) as media_db:
        text = await asyncio.to_thread(
            _media_analysis.read_saved_media_text, media_db, state.media_analysis_id, owner_user_id=state.current_user.id,
        )
    message.content = prepare_analysis_text(message.content, text)
    state.analyzed_source_sha256 = media_source_sha256(text)
    state.request_json = json.dumps(state.request_data.model_dump(), ensure_ascii=False)
    media_estimated_tokens = _chat_service.estimate_tokens_from_json(state.request_json)
    state._estimated_request_tokens = media_estimated_tokens
    context_window = _chat_service.resolve_model_context_window(state.selected_provider, state.selected_model or "")
    completion_cap = state.request_data.max_completion_tokens or state.request_data.max_tokens or 0
    if isinstance(context_window, int) and context_window > 0 and (
        media_estimated_tokens + completion_cap > context_window
    ):
        raise HTTPException(413, detail={
            "code": "media_analysis_context_too_large",
            "message": "This item is too large for the selected model. Choose a larger context window or split the item.",
        })


def _chat_completion_dependencies(endpoint_id: str) -> list:
    """Share chat admission dependencies while scoping each endpoint separately."""
    return [
        Depends(require_expected_user),
        Depends(rbac_rate_limit("chat.create")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id=endpoint_id, count_as="call")),
        Depends(get_auth_principal),
        Depends(enforce_llm_budget),
        Depends(require_within_limit(LimitCategory.API_CALLS_DAY, 1)),
    ]


@router.post(
    "/completions/media/{media_analysis_id:int}",
    response_model=SavedMediaAnalysisResponse,
    summary="Analyze a saved media item",
    responses={200: {
        "description": "Analysis and source digest as JSON, or an SSE stream starting with the source digest.",
        "content": {"text/event-stream": {}},
    }},
    tags=["chat"],
    dependencies=_chat_completion_dependencies("media.analysis"),
    openapi_extra={"parameters": [
        {"name": "media_analysis_id", "in": "path", "required": True, "schema": {"type": "integer", "minimum": 1}},
    ]},
)
@router.post(
    "/completions",
    response_model=ChatCompletionResponse,
    openapi_extra={
        "x-tldw-selected-durable-turn": {
            "version": 1,
            "history": "h1_single_input_v1",
            "result": "rag_source_v1",
            "request_digest": "history_context_wire_v1",
            "recovery_read": "protected_live_v1",
            "inference_guarantee": "multiple_results_possible",
        }
    },
    summary="Create chat completion (OpenAI-compatible)",
    description=(
        "Generates an assistant response using the configured LLM provider. "
        "Supports OpenAI-compatible request schema, optional SSE streaming via `stream=true`, "
        "character/world book context, and chat dictionaries. Non-stream responses include "
        "`tldw_conversation_id` for client state. "
        "Authentication headers are validated via dependencies (AuthNZ); the declared header "
        "parameters are included for OpenAPI documentation clarity."
    ),
    tags=["chat"],
    responses={
        status.HTTP_200_OK: {
            "description": "OpenAI-compatible chat completion JSON response or SSE stream.",
            "content": {
                "application/json": {},
                "text/event-stream": {},
            },
        },
        status.HTTP_400_BAD_REQUEST: {"description": "Invalid request (e.g., empty messages, text too long, bad parameters)."},
        status.HTTP_401_UNAUTHORIZED: {"description": "Invalid authentication token."},
        status.HTTP_404_NOT_FOUND: {"description": "Resource not found (e.g., character)."},
        status.HTTP_409_CONFLICT: {
            "description": (
                "Data conflict (e.g., version mismatch during DB operation, or a stale "
                "`tldw_history_selection_v1`). With `tldw_history_branch: false`, a selection whose "
                "last message already has a live child is refused before any provider call with "
                "`detail.code` `history_branch_changed` and the current `leaf_ids`."
            )
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {"description": "Request payload too large (e.g., too many messages, too many images)."},
        status.HTTP_402_PAYMENT_REQUIRED: {"description": "Billing limit exceeded. Upgrade plan to continue."},
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "Rate limit exceeded."},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"description": "Internal server error."},
        status.HTTP_502_BAD_GATEWAY: {"description": "Error received from an upstream LLM provider."},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Service temporarily unavailable or misconfigured (e.g., provider API key issue)."},
        status.HTTP_504_GATEWAY_TIMEOUT: {"description": "Upstream LLM provider timed out."},
    },
    dependencies=_chat_completion_dependencies("chat.completions"),
)
async def create_chat_completion(
    request: Request,  # Request object for audit logging, rate limiting, and provider state access
    request_data: ChatCompletionRequest = Body(...),
    scope_type: Literal["global", "workspace"] | None = Query(None),
    workspace_id: str | None = Query(None),
    chat_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    routing_decision_store: InMemoryRoutingDecisionStore = Depends(get_request_routing_decision_store),
    current_user: User = Depends(get_request_user),
    Authorization: str = Header(None, alias="Authorization", description="Bearer token for authentication."),
    Token: str = Header(None, alias="Token", description="Alternate bearer token header for backward compatibility."),
    X_API_KEY: str = Header(None, alias="X-API-KEY", description="Direct API key header for single-user mode."),
    audit_service=Depends(get_audit_service_for_user),
    usage_log: UsageEventLogger = Depends(get_usage_event_logger),
    billing_org_id: int | None = Depends(get_billing_org_id),
    job_manager: Any = Depends(try_get_job_manager),
    # background_tasks: BackgroundTasks = Depends(), # Replaced by starlette.background.BackgroundTask for StreamingResponse
):
    """
    Handle an incoming chat completion request: validate input, enforce budget and rate limits, run moderation, build conversation context, call the selected LLM provider (with optional provider fallback or mock in test mode), persist conversation turns as needed, and return either a streaming or non-streaming completion response.

    Parameters:
        request_data (ChatCompletionRequest): The incoming chat completion payload (messages, model, streaming flag, tools, etc.).
        request (Request | None): Optional FastAPI request object used for audit logging, IP extraction, and rate-limiting context.

    Returns:
        Response: A StreamingResponse (for streaming requests) or JSONResponse containing the LLM completion payload or an error body; raises HTTPException for client/server errors.
    """
    state = _call_state.ChatCompletionCall.from_call_locals(locals())
    state.media_analysis_id = request.path_params.get("media_analysis_id")
    state.analyzed_source_sha256 = None
    if state.media_analysis_id is not None:
        if not 1 <= state.media_analysis_id <= 2**63 - 1:
            raise HTTPException(404, "Media item not found.")
        await RequirePermission(MEDIA_READ)(await get_auth_principal(request))
        if (
            request_data.conversation_id
            or request_data.character_id
            or request_data.tldw_turn is not None
            or request_data.tldw_continuation is not None
            or request_data.tldw_history_selection_v1
            or request_data.tldw_history_server_existing_input_v1
            or scope_type == "workspace"
            or workspace_id is not None
        ):
            raise HTTPException(400, "Media analysis requires a standalone completion.")
        if (
            str(request_data.model or "").strip().lower() == "auto"
            or "models" in (request_data.extra_body or {})
        ):
            raise HTTPException(
                400,
                detail={
                    "code": "media_analysis_explicit_model_required",
                    "message": "Choose one model without fallbacks for saved-media analysis.",
                },
            )
        request_data.save_to_db = False
        if request_data.max_tokens is None and request_data.max_completion_tokens is None:
            request_data.max_tokens = 4096

    state.current_loop = asyncio.get_running_loop()

    # Generate unique request ID for tracking and set it in context
    state.request_id = set_request_id()

    # Database is provided via dependency; async wrapper not needed here

    # Initialize metrics collector
    state.metrics = _chat_metrics.get_chat_metrics()

    # Budget enforcement is handled by the dependency and/or middleware.
    # Avoid duplicating authorization logic in the handler to prevent drift.

    # Optional ingress enforcement for base64 image payload sizes (off by default).
    state.enforce_image_size = _resolve_base64_image_limit_enforcement()
    state.max_image_bytes = get_max_base64_bytes() if state.enforce_image_size else None

    # Capture raw model/provider input before any normalization for later decisions
    state.raw_model_input = state.request_data.model
    state.raw_api_provider_input = getattr(state.request_data, "api_provider", None)
    state.explicit_provider_requested = bool(str(state.raw_api_provider_input or "").strip())
    auto_model_requested = str(state.raw_model_input or "").strip().lower() == "auto"
    state.explicit_model_requested = bool(str(state.raw_model_input or "").strip()) and not auto_model_requested
    state.strict_model_selection = _should_enforce_strict_model_selection()
    state.allow_provider_fallback_for_request = (
        _is_provider_fallback_enabled()
        and state.media_analysis_id is None
        and not (state.strict_model_selection and state.explicit_model_requested)
    )
    state.routing_decision = None
    routing_debug: dict[str, Any] | None = None

    state.client_id = getattr(state.chat_db, 'client_id', 'unknown_client')

    # Get user ID for rate limiting and audit (use authenticated user)
    state.user_id = str(state.current_user.id) if state.current_user and getattr(state.current_user, 'id', None) is not None else state.client_id
    state.user_base_dir = None
    if state.current_user and getattr(state.current_user, "id", None) is not None:
        try:
            state.user_base_dir = DatabasePaths.get_user_base_directory(state.current_user.id)
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            state.user_base_dir = None

    await _completion_admission.validate_chat_completion_request(state, _CHAT_COMPLETION_DEPS)

    try:
        runtime_user_id, runtime_team_ids, runtime_org_ids, trusted_base_url_override = (
            _trusted_credential_runtime_scope(state.request, state.current_user)
        )
    except ByokResolutionError as exc:
        raise_detached_error(_provider_credential_http_exception(exc))
    state.credential_runtime = ProviderCredentialRuntime(
        user_id=runtime_user_id,
        team_ids=runtime_team_ids,
        org_ids=runtime_org_ids,
        trusted_base_url_override=trusted_base_url_override,
        override_snapshot_resolver=capture_provider_override_call_snapshot,
    )
    state.credential_runtime_owned_by_stream = False

    try:
        if auto_model_requested:
            try:
                state.routing_decision, routing_debug = await _resolve_auto_chat_routing_decision(
                    state.request_data,
                    request=state.request,
                    sticky_store=routing_decision_store,
                    current_user=state.current_user,
                    request_id=state.request_id,
                    credential_runtime=state.credential_runtime,
                )
            except BaseException as exc:
                if isinstance(
                    exc,
                    (ByokResolutionError, ChatAuthenticationError, ChatConfigurationError),
                ):
                    raise_detached_error(_provider_credential_http_exception(exc))
                raise
            if state.routing_decision is None:
                candidate_count = int((routing_debug or {}).get("candidate_count") or 0)
                if candidate_count > 0:
                    await enforce_llm_quota_if_the_router_was_refused(getattr(state.current_user, "id", None), routing_debug)
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={
                            "error_code": "auto_routing_failed",
                            "message": (
                                "Auto-routing failed and the current routing policy did not allow "
                                "deterministic fallback."
                            ),
                            "routing": routing_debug or {},
                        },
                    )
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={
                        "error_code": "auto_routing_no_candidates",
                        "message": "No eligible models matched the current auto-routing constraints.",
                        "routing": routing_debug or {},
                    },
                )
            if str((routing_debug or {}).get("policy", {}).get("boundary_mode") or "").strip().lower() == "pinned_provider":
                state.allow_provider_fallback_for_request = False

        await _completion_admission.resolve_chat_completion_target(state, _CHAT_COMPLETION_DEPS)
        try:
            # Authentication is enforced via get_request_user dependency (JWT or X-API-KEY).
            # If it fails, FastAPI raises 401 before reaching here. No further checks needed.

            # Slash command handling: compute, moderate, then optionally inject
            await _completion_admission.admit_chat_completion_request(
                state,
                prepare_saved_media_analysis=_prepare_saved_media_analysis,
                resolve_rate_limit_user_id=partial(
                    resolve_user_id_for_request, state.current_user,
                    error_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
                ),
            )

            # Reuse admission's estimate, which excludes persistence-only envelopes.
            _estimated_request_tokens = state._estimated_request_tokens

            # Billing: LLM token enforcement via context manager (tracks actual usage). A request whose
            # provider runs on the user's own key is neither checked nor counted as plan usage (ADR-083),
            # and fails over to another key only while its org is within the plan (TASK-15481).
            own_key = await _own_key_before_the_hosted_plan(state.current_user, state.selected_provider, state.billing_org_id)
            if own_key is False and not state._billing_enforcer_entered:
                state._billing_enforcer = await _enter_the_hosted_plans_enforcer(
                    state.billing_org_id, _estimated_request_tokens, state.request_id,
                )
                state._billing_enforcer_entered = state._billing_enforcer is not None
            elif own_key and state.allow_provider_fallback_for_request:
                state.allow_provider_fallback_for_request = not await _the_hosted_plan_refuses(
                    state.billing_org_id, _estimated_request_tokens
                )

            # Usage quotas (LLM usage accounting spec §4a): monthly LLM tokens, and daily and monthly LLM spend.
            await enforce_llm_quota(
                getattr(state.current_user, "id", None), max(1, _estimated_request_tokens), provider=state.selected_provider,
                own_key=own_key,
            )

            # Resolve one effective model before either durable macro creation or direct dispatch.
            state.provider = state.selected_provider
            state.model = state.selected_model

            try:
                if not state.request_model_was_explicit and state.media_analysis_id is None:
                    default_model_for_provider = _get_default_model_for_provider_name(state.provider)
                    if default_model_for_provider:
                        state.model = default_model_for_provider
                        state.request_data.model = default_model_for_provider
                state.override_error = await _override_error_before_the_key(
                    state.provider, state.model, runtime_user_id, macro=state.chat_macro_intent is not None
                )
            except ByokResolutionError as credential_error:
                raise_detached_error(
                    _provider_credential_http_exception(credential_error)
                )
            if not state.model:
                # Fail fast with a clear client error instead of cascading into a 500
                # when downstream provider adapters require an explicit model.
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        f"Model is required for provider '{state.provider}'. Please select a model in the WebUI "
                        f"or configure a default via environment variable 'DEFAULT_MODEL_{state.provider.replace('.', '_').replace('-', '_').upper()}'"
                    ),
                )

            if state.override_error:
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=state.override_error)

            state.selected_model = state.model

            if (
                early := await _completion_admission.finish_chat_completion_admission(state)
            ) is not None:
                return early

            try:
                await _completion_preparation.prepare_chat_completion_call(
                    state, _CHAT_COMPLETION_DEPS, active_message_sync_service=_active_message_sync_service,
                )

                return await _completion_execution.execute_chat_completion(
                    state, _CHAT_COMPLETION_DEPS, llm_surface="chat.completions"
                )

            # --- Exception Handling --- Improved with structured error handling

            # Important: preserve HTTPException status codes raised from deeper layers
            # before a broad Exception handler can catch and normalize them.
            except Exception as exc:
                return await _chat_http_errors.chat_completion_error_response(exc, state)

        finally:
            try:
                exc_type, exc_value, exc_tb = sys.exc_info()
                if exc_type is None and state.native_stream_failure is not None:
                    # Returning a receipt-bearing error stream still exits as a failed request.
                    exc_type, exc_value, exc_tb = HTTPException, state.native_stream_failure, None
                if exc_type is not None and state._rg_handle_id and not state.rg_finalized:
                    try:
                        gov = getattr(state.request.app.state, "rg_governor", None) if state.request is not None else None
                        if gov is not None:
                            await gov.commit(state._rg_handle_id, actuals={"tokens": 0})
                            state.rg_finalized = True
                    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as _rg_refund_err:
                        logger.debug(f"RG tokens refund skipped/failed: {_rg_refund_err}")
                # Billing: finalize the LimitEnforcer context manager.
                # For streaming: the callback handles recording via apply_usage_delta
                # directly, so __aexit__ only needs to run for non-streaming paths
                # (where record_actual was called before __aexit__).
                if state._billing_enforcer is not None and state._billing_enforcer_entered and not state.request_data.stream:
                    try:
                        await state._billing_enforcer.__aexit__(exc_type, exc_value, exc_tb)
                    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as _billing_exit_err:
                        logger.debug(f"Billing enforcer exit failed: {_billing_exit_err}")
                await state._track_request_cm.__aexit__(exc_type, exc_value, exc_tb)
            except BaseException:
                state.credential_runtime_owned_by_stream = False
                raise
    finally:
        try:
            if not state.credential_runtime_owned_by_stream:
                await state.credential_runtime.close()
        finally:
            state.release()


# End of chat.py
#######################################################################################################################
@router.get(
    "/queue/status",
    summary="Chat request queue status",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.queue.status")),
        Depends(RequirePermission(SYSTEM_LOGS)),
    ],
)
async def get_chat_queue_status():
    """Expose raw chat request queue metrics for diagnostics."""
    try:
        queue = _request_queue.get_request_queue()
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        queue = None
    if queue is None:
        return {"enabled": False, "message": "Queue not initialized in this context"}
    try:
        queue_status = queue.get_queue_status()
        return {"enabled": True, **queue_status}
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.exception("Chat queue status inspection failed")
        return {"enabled": True, "error": "Queue status unavailable"}


@router.get(
    "/queue/activity",
    summary="Recent chat queue activity",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.queue.activity")),
        Depends(RequirePermission(SYSTEM_LOGS)),
    ],
)
async def get_chat_queue_activity(
    limit: int = 50,
):
    """Expose a rolling sample of recent queue activity (last N jobs)."""
    try:
        limit = int(limit)
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="limit must be an integer") from None
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="limit must be between 1 and 1000")
    try:
        queue = _request_queue.get_request_queue()
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        queue = None
    if queue is None:
        return {"enabled": False, "message": "Queue not initialized in this context"}
    try:
        activity = queue.get_recent_activity(limit=limit)
        return {"enabled": True, "limit": limit, "activity": activity}
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        logger.exception("Chat queue activity inspection failed")
        return {"enabled": True, "error": "Queue activity unavailable"}


def _coerce_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_iso_datetime(value: str, field_name: str) -> datetime:
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"{field_name} must be ISO-8601 timestamp",
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_weights(w_bm25: float, w_recency: float) -> tuple[float, float]:
    total = (w_bm25 or 0.0) + (w_recency or 0.0)
    if total <= 0:
        return 0.65, 0.35
    return (w_bm25 / total), (w_recency / total)


def _calculate_recency(dt_value: datetime | None, half_life_days: float) -> float:
    if dt_value is None or half_life_days <= 0:
        return 0.0
    now = datetime.now(timezone.utc)
    age_days = max(0.0, (now - dt_value).total_seconds() / 86400.0)
    return math.exp(-age_days / half_life_days)






def _conversation_assistant_identity_fields(
    conversation: dict[str, Any], *, db: CharactersRAGDB, user_id: str,
    workspace_visibility_cache: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Project identity and independently authorized local startup history."""
    return {
        "assistant_startup": project_assistant_startup(
            db, raw=conversation.get("assistant_startup_json"), user_id=user_id,
            workspace_visibility_cache=workspace_visibility_cache,
        ),
        "character_id": conversation.get("character_id"),
        "assistant_kind": conversation.get("assistant_kind"),
        "assistant_id": conversation.get("assistant_id"),
        "persona_memory_mode": conversation.get("persona_memory_mode"),
    }


def _conversation_search_deleted_scope(include_deleted: bool, deleted_only: bool) -> str:
    if deleted_only:
        return "deleted_only"
    if include_deleted:
        return "include_deleted"
    return "active"


def _conversation_search_query_strategy(
    query: str | None,
    *,
    include_deleted: bool,
    deleted_only: bool,
    search_in: str | None = None,
) -> str:
    if not (query or "").strip():
        return "none"
    if include_deleted or deleted_only:
        return "deleted_text"
    if "content" in {field.strip().lower() for field in (search_in or "").split(",")}:
        return "fts_content"
    return "fts"


def _conversation_search_metric_labels(
    query: str | None,
    *,
    order_by: str,
    include_deleted: bool,
    deleted_only: bool,
    outcome: str,
    search_in: str | None = None,
) -> dict[str, str]:
    return {
        "query_strategy": _conversation_search_query_strategy(
            query,
            include_deleted=include_deleted,
            deleted_only=deleted_only,
            search_in=search_in,
        ),
        "order_by": order_by,
        "deleted_scope": _conversation_search_deleted_scope(include_deleted, deleted_only),
        "outcome": outcome,
    }




def _verify_message_ownership(
    db: CharactersRAGDB,
    message_id: str,
    current_user: User,
    scope: ConversationScopeParams | None = None,
    *,
    include_content: bool = True,
) -> dict[str, Any]:
    """Load snippet content only for callers that use the returned message."""
    if include_content:
        message = db.get_message_by_id(message_id)
    else:
        message = {"conversation_id": db.get_message_conversation_id(message_id)}
    conversation_id = message.get("conversation_id") if message else None
    if not message or not conversation_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Message {message_id} not found",
        )
    _verify_conversation_ownership(db, str(conversation_id), current_user, scope)
    return message


def _replace_conversation_keywords(
    db: CharactersRAGDB,
    conversation_id: str,
    keywords: list[str],
    *,
    owner_user_id: int | str,
) -> None:
    coordinator = active_coordinator(db, user_id=owner_user_id)
    replace_conversation_keywords(
        db, conversation_id, keywords, coordinator=coordinator, source="chat-api",
    )


_KNOWLEDGE_QA_SHARE_LINKS_SETTINGS_KEY = "knowledge_qa_share_links"
_KNOWLEDGE_QA_SHARE_TOKEN_VERSION = 1
_KNOWLEDGE_QA_SHARE_MAX_TTL_SECONDS = parse_chat_integer(
    os.getenv("KNOWLEDGE_QA_SHARE_LINK_MAX_TTL_SECONDS"),
    2592000,
    minimum=300,
    setting="KNOWLEDGE_QA_SHARE_LINK_MAX_TTL_SECONDS",
)
_KNOWLEDGE_QA_SHARE_DEFAULT_TTL_SECONDS = parse_chat_integer(
    os.getenv("KNOWLEDGE_QA_SHARE_LINK_DEFAULT_TTL_SECONDS"),
    604800,
    minimum=300,
    maximum=_KNOWLEDGE_QA_SHARE_MAX_TTL_SECONDS,
    setting="KNOWLEDGE_QA_SHARE_LINK_DEFAULT_TTL_SECONDS",
)


@lru_cache(maxsize=1)
def _get_knowledge_qa_share_signing_key() -> bytes:
    explicit = (os.getenv("KNOWLEDGE_QA_SHARE_LINK_SECRET") or "").strip()
    if explicit:
        return explicit.encode("utf-8")
    try:
        return _crypto_utils.derive_hmac_key()
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        # Fall back only to a real deployment secret. This previously ended with
        # `or "knowledge_qa_share_link_default"` -- a constant published in this
        # open-source repository -- so any deployment that reached this branch signed
        # every share token with a key anybody could read. Fail closed instead. Note
        # lru_cache does not memoize exceptions, so a transient derivation failure is
        # retried on the next call rather than pinned for the process lifetime.
        fallback = str(resolve_jwt_secret_key(load_comprehensive_config()).value or "").strip()
        if not fallback:
            raise RuntimeError(
                "Cannot sign knowledge-QA share links: key derivation failed and "
                "neither KNOWLEDGE_QA_SHARE_LINK_SECRET nor JWT_SECRET_KEY is set."
            ) from None
        return fallback.encode("utf-8")


def _share_signing_key_or_503() -> bytes:
    """The share-link key, or HTTP 503 when no real secret is configured."""
    try:
        return _get_knowledge_qa_share_signing_key()
    except RuntimeError as exc:
        logger.error("Knowledge-QA share-link signing key unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Share links are unavailable: signing key is not configured",
        ) from exc


def _urlsafe_b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("utf-8").rstrip("=")


def _build_knowledge_qa_share_token(payload: dict[str, Any]) -> str:
    encoded_payload = _urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signature = hmac.new(
        _share_signing_key_or_503(),
        encoded_payload.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    encoded_signature = _urlsafe_b64encode(signature)
    return f"{encoded_payload}.{encoded_signature}"


def _decode_knowledge_qa_share_token(token: str) -> dict[str, Any]:
    # A SHA-256 digest has 43 unpadded base64url characters. Check the size
    # before verification so a truncated signature is a malformed link (400).
    separator = token.rfind(".") if isinstance(token, str) else -1
    if separator <= 0 or len(token) - separator - 1 != 43:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Malformed share token")

    try:
        raw_payload = verify_signed_token(
            token,
            _share_signing_key_or_503(),
            sign_encoded_payload=True,
        )
    except SignatureMismatchError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid share token") from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Malformed share token") from exc

    try:
        payload = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Malformed share token payload") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid share token payload")
    return payload


def _normalize_knowledge_qa_share_links(raw_links: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_links, list):
        return []
    normalized: list[dict[str, Any]] = []
    for raw in raw_links:
        if not isinstance(raw, dict):
            continue
        share_id = str(raw.get("id") or "").strip()
        if not share_id:
            continue
        permission = str(raw.get("permission") or "view").strip().lower()
        if permission != "view":
            permission = "view"
        created_at = str(raw.get("created_at") or "").strip() or datetime.now(
            timezone.utc
        ).isoformat()
        expires_at = str(raw.get("expires_at") or "").strip()
        if not expires_at:
            continue
        normalized.append(
            {
                "id": share_id,
                "permission": permission,
                "created_at": created_at,
                "expires_at": expires_at,
                "revoked_at": raw.get("revoked_at"),
                "created_by_user_id": str(raw.get("created_by_user_id") or "").strip(),
                "label": str(raw.get("label") or "").strip() or None,
            }
        )
    return normalized


def _load_knowledge_qa_share_links(
    db: CharactersRAGDB, conversation_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]], int | None]:
    settings_row = db.get_conversation_settings(conversation_id) or {}
    settings = settings_row.get("settings") if isinstance(settings_row, dict) else {}
    settings_payload: dict[str, Any] = dict(settings) if isinstance(settings, dict) else {}
    links = _normalize_knowledge_qa_share_links(
        settings_payload.get(_KNOWLEDGE_QA_SHARE_LINKS_SETTINGS_KEY)
    )
    settings_version = settings_row.get("settings_version")
    if not isinstance(settings_version, int):
        settings_version = 0
    return settings_payload, links, settings_version


def _persist_knowledge_qa_share_links(
    db: CharactersRAGDB,
    conversation_id: str,
    links: list[dict[str, Any]],
    *,
    conversation: dict[str, Any],
    expected_settings_version: int | None,
) -> None:
    try:
        with db.transaction() as conn:
            resume_state = db.conversation_resume_store.get_roleplay_resume_state(
                conversation_id,
                conn=conn,
                lock_for_update=True,
                owner_client_id=str(conversation.get("client_id") or ""),
            )
            authoritative_conversation = resume_state.get("conversation")
            if not isinstance(authoritative_conversation, dict):
                raise InputError("Conversation resume state is incomplete.")
            final_settings = dict(resume_state.get("settings") or {})
            final_settings[_KNOWLEDGE_QA_SHARE_LINKS_SETTINGS_KEY] = links
            snapshot = resume_state.get("behavior_snapshot")
            snapshot_valid = (
                isinstance(snapshot, dict) and snapshot.get("status") == "valid"
            )
            final_settings = _chat_settings_validation.validate_chat_settings_storage(
                final_settings,
                reject_credentials=snapshot_valid,
                allow_internal=True,
                behavior_snapshot=snapshot,
                conversation=authoritative_conversation,
            )
            updated = db.upsert_conversation_settings(
                conversation_id,
                final_settings,
                conn=conn,
                expected_settings_version=expected_settings_version,
            )
    except ChatSettingsSizeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except InputError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except ConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Conversation settings changed; retry the request",
        ) from exc
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist share link settings",
        )


def _prune_knowledge_qa_share_links(links: list[dict[str, Any]]) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    pruned: list[dict[str, Any]] = []
    for link in links:
        expires_at = _coerce_datetime(link.get("expires_at"))
        revoked_at = _coerce_datetime(link.get("revoked_at"))
        if revoked_at and (now - revoked_at) > timedelta(days=30):
            continue
        if expires_at and (now - expires_at) > timedelta(days=30):
            continue
        pruned.append(link)
    return pruned


class ConversationShareLinkCreateRequest(BaseModel):
    permission: Literal["view"] = Field("view", description="Share permission")
    ttl_seconds: int | None = Field(
        None,
        ge=300,
        le=_KNOWLEDGE_QA_SHARE_MAX_TTL_SECONDS,
        description="Token lifetime in seconds",
    )
    label: str | None = Field(
        None,
        max_length=80,
        description="Optional human-readable label",
    )


class ConversationShareLinkResponse(BaseModel):
    share_id: str
    permission: Literal["view"]
    created_at: datetime
    expires_at: datetime
    token: str
    share_path: str


class ConversationShareLinkListItem(BaseModel):
    id: str
    permission: Literal["view"]
    created_at: datetime
    expires_at: datetime
    revoked_at: datetime | None = None
    label: str | None = None
    share_path: str | None = None
    token: str | None = None


class ConversationShareLinksResponse(BaseModel):
    conversation_id: str
    links: list[ConversationShareLinkListItem]


class ConversationShareLinkRevokeResponse(BaseModel):
    success: bool
    share_id: str


class SharedConversationResolveResponse(BaseModel):
    conversation_id: str
    title: str | None = None
    source: str | None = None
    permission: Literal["view"]
    shared_by_user_id: str
    expires_at: datetime
    messages: list[dict[str, Any]]


@router.post(
    "/knowledge/save",
    response_model=KnowledgeSaveResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Save a chat snippet to Notes/Flashcards with backlinks",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.knowledge.save")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.knowledge.save")),
    ],
)
def save_chat_knowledge(
    payload: KnowledgeSaveRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> KnowledgeSaveResponse:
    """Persist a snippet from a conversation into Notes (and optional Flashcard)."""
    # Sync route runs the snippet and optional flashcard DB work on one request-scoped worker.
    try:
        scope = _resolve_conversation_scope(payload.scope_type, payload.workspace_id)
        conversation = _verify_conversation_ownership(
            db,
            payload.conversation_id,
            current_user,
            scope,
        )

        message = None
        if payload.message_id:
            message = _verify_message_ownership(
                db,
                payload.message_id,
                current_user,
                scope,
            )
            if message.get("conversation_id") != payload.conversation_id:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Message is not in conversation")

        flashcard_front = payload.flashcard_front
        flashcard_back = payload.flashcard_back
        if payload.make_flashcard:
            parent = None
            if flashcard_front is None and flashcard_back is None and message and message.get("parent_message_id"):
                parent = _verify_message_ownership(
                    db,
                    str(message["parent_message_id"]),
                    current_user,
                    scope,
                )
            try:
                flashcard_front, flashcard_back = resolve_knowledge_flashcard(
                    snippet=payload.snippet,
                    front=flashcard_front,
                    back=flashcard_back,
                    message=message,
                    parent=parent,
                )
            except KnowledgeFlashcardError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

        export_status = "not_requested"
        if payload.export_to != "none":
            export_status = "unavailable" if _chat_connectors_enabled() else "skipped_disabled"

        conv_title = conversation.get("title") or f"Conversation {payload.conversation_id}"
        safe_title = conv_title[:200]
        note_title = f"Snippet: {safe_title}" if not safe_title.lower().startswith("snippet") else safe_title

        note_id: str | None = None
        flashcard_id: str | None = None

        coordinator = active_coordinator(db, user_id=current_user.id)
        if coordinator is not None:
            key = coordinator.request_fingerprint(
                "chat.knowledge.save",
                {
                    "conversation_id": payload.conversation_id,
                    "message_id": payload.message_id,
                    "title": note_title,
                    "snippet": payload.snippet,
                    "tags": payload.tags,
                },
            )
            note_id = stable_note_id("chat-knowledge", key)
            capture_note_upsert(
                coordinator,
                note_id=note_id,
                title=note_title,
                content=payload.snippet,
                conversation_id=payload.conversation_id,
                message_id=payload.message_id,
                keywords=payload.tags,
                source="chat-knowledge",
                key=key,
            )
            if payload.make_flashcard:
                flashcard_id = db.flashcard_store.add_flashcard(
                    {
                        "front": flashcard_front,
                        "back": flashcard_back,
                        "notes": f"From {safe_title}",
                        "source_ref_type": "note",
                        "source_ref_id": note_id,
                        "conversation_id": payload.conversation_id,
                        "message_id": payload.message_id,
                        "model_type": "basic",
                    }
                )
        else:
            # Preserve the pre-Sync transaction contract when the dataset is inactive.
            with sync_db_transaction(db):
                note_id = db.add_note(
                    title=note_title,
                    content=payload.snippet,
                    conversation_id=payload.conversation_id,
                    message_id=payload.message_id,
                )

                if payload.tags:
                    failed_tags = 0
                    for tag in payload.tags:
                        try:
                            kw = db.get_keyword_by_text(tag)
                            if not kw:
                                kw_id = db.add_keyword(tag)
                                kw = db.get_keyword_by_id(kw_id) if kw_id is not None else None
                            if kw and kw.get("id") is not None and note_id is not None:
                                db.link_note_to_keyword(note_id, int(kw["id"]))
                        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
                            failed_tags += 1
                    if failed_tags:
                        logger.warning("Could not attach {} chat knowledge tags", failed_tags)

                if payload.make_flashcard:
                    flashcard_id = db.flashcard_store.add_flashcard(
                        {
                            "front": flashcard_front,
                            "back": flashcard_back,
                            "notes": f"From {safe_title}",
                            "source_ref_type": "note",
                            "source_ref_id": note_id,
                            "conversation_id": payload.conversation_id,
                            "message_id": payload.message_id,
                            "model_type": "basic",
                        }
                    )

        return KnowledgeSaveResponse(
            note_id=note_id,
            flashcard_id=flashcard_id,
            conversation_id=payload.conversation_id,
            message_id=payload.message_id,
            export_status=export_status,
        )
    except HTTPException:
        raise
    except NOTES_SYNC_EXCEPTIONS as exc:
        raise notes_sync_http_error(exc) from exc
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error("Failed to save chat knowledge snippet ({})", type(exc).__name__)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to save snippet") from None


_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")


def _conversation_db_worker(
    handler: Callable[_Params, _Result],
) -> Callable[_Params, Awaitable[_Result]]:
    """Keep a route's sequential ChaCha work together in its HTTP operation (ADR-080)."""
    @wraps(handler)
    async def run(*args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        # Carry the request context into one thread and drain it before cancellation
        # can return a still-in-use checkout to the pool.
        return await await_owned_worker(asyncio.to_thread(handler, *args, **kwargs))

    return run


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List/search conversations with filters and ranking",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.list")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.list")),
    ],
)
@conversations_alias_router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List/search conversations with filters and ranking [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.list")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.list")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def list_chat_conversations(
    query: str | None = Query(
        None,
        description=(
            "Search term, matched against the fields named by search_in (the title by default). Plain text "
            "matches every word in any order and form, the last word as a prefix while it is being typed, "
            "and quoted text exactly. FTS syntax (OR, AND, NOT, NEAR, title:word, word*) keeps its meaning; syntax the index cannot parse is searched as text."
        ),
    ),
    search_in: str | None = Query(
        None,
        max_length=64,
        description=(
            "Comma-separated fields the query is matched against: 'title' (default) and/or 'content' "
            "(the text of live messages). With 'content', title matches rank first and each item reports "
            "matched_in, match_snippet and match_message_id. Trash views (include_deleted/deleted_only) "
            "always search title, topic and state only."
        ),
    ),
    state: str | None = Query(None, description="Conversation state"),
    topic_label: str | None = Query(None, description="Topic label filter (use * for prefix)"),
    keywords: list[str] | None = Query(None, description="Keyword filters (repeatable)"),
    cluster_id: str | None = Query(None, description="Cluster ID filter"),
    character_id: int | None = Query(None, description="Character ID filter"),
    character_scope: str | None = Query(None, description="Character scope filter: all, character, or non_character"),
    include_deleted: bool = Query(False, description="Include deleted conversations in results"),
    deleted_only: bool = Query(False, description="Only return deleted conversations"),
    start_date: str | None = Query(None, description="ISO-8601 start date"),
    end_date: str | None = Query(None, description="ISO-8601 end date"),
    date_field: Literal["last_modified", "created_at"] = Query("last_modified", description="Date field for filtering"),
    order_by: Literal["bm25", "recency", "hybrid", "topic"] = Query("recency", description="Ranking mode"),
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Offset"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Scope filter: 'global' or 'workspace'"),
    workspace_id: str | None = Query(None, description="Workspace ID (required when scope_type='workspace')"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    started_at = time.perf_counter()
    effective_include_deleted = include_deleted or deleted_only
    normalized_character_scope = character_scope.strip().lower() if character_scope and character_scope.strip() else None

    def _record_search_outcome(outcome: str) -> dict[str, str]:
        labels = _conversation_search_metric_labels(
            query,
            order_by=order_by,
            include_deleted=effective_include_deleted,
            deleted_only=deleted_only,
            outcome=outcome,
            search_in=search_in,
        )
        duration_seconds = max(time.perf_counter() - started_at, 0.0)
        registry = _metrics_manager.get_metrics_registry()
        registry.increment("chat_conversation_search_requests_total", labels=labels)
        registry.observe("chat_conversation_search_duration_seconds", duration_seconds, labels=labels)
        return labels

    try:
        if normalized_character_scope == "non_character" and character_id is not None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="character_scope=non_character cannot be combined with character_id",
            )

        topic_filter = topic_label.strip() if topic_label else None
        topic_prefix = False
        if topic_filter and topic_filter.endswith("*"):
            topic_prefix = True
            topic_filter = topic_filter[:-1]
        if topic_filter is not None and topic_filter.strip() == "":
            topic_filter = None

        kw_list = [k.strip() for k in (keywords or []) if k and k.strip()] or None

        start_iso = _parse_iso_datetime(start_date, "start_date").isoformat() if start_date else None
        end_iso = _parse_iso_datetime(end_date, "end_date").isoformat() if end_date else None
        resolved_scope = _resolve_conversation_scope(scope_type, workspace_id)
        search_as_of = datetime.now(timezone.utc)
        # Title-only callers keep the exact call they always made; the store validates search_in.
        search_field_kwargs: dict[str, Any] = {"search_in": search_in} if search_in and search_in.strip() else {}

        page_rows, total, _max_bm25 = db.search_conversations_page(
            query,
            **search_field_kwargs,
            client_id=str(current_user.id),
            include_deleted=effective_include_deleted,
            deleted_only=deleted_only,
            character_id=character_id,
            character_scope=normalized_character_scope,
            state=state,
            topic_label=topic_filter,
            topic_prefix=topic_prefix,
            cluster_id=cluster_id,
            keywords=kw_list,
            start_date=start_iso,
            end_date=end_iso,
            date_field=date_field,
            order_by=order_by,
            limit=limit,
            offset=offset,
            as_of=search_as_of,
            half_life_days=RECENCY_HALF_LIFE_DAYS,
            bm25_weight=CHAT_BM25_WEIGHT,
            recency_weight=CHAT_RECENCY_WEIGHT,
            scope_type=resolved_scope.scope_type,
            workspace_id=resolved_scope.workspace_id,
        )
        conv_ids = [row["id"] for row in page_rows if row.get("id")]
        keyword_map = db.get_keywords_for_conversations(conv_ids) if conv_ids else {}
        message_counts = (
            db.count_messages_for_conversations(conv_ids, include_deleted=effective_include_deleted)
            if conv_ids
            else {}
        )
        items: list[ConversationListItem] = []
        workspace_visibility_cache: dict[str, bool] = {}
        for row in page_rows:
            conv_id = row.get("id") or ""
            keyword_rows = keyword_map.get(conv_id, [])
            keywords_list = [k["keyword"] for k in keyword_rows if k.get("keyword")]
            message_count = message_counts.get(conv_id, 0)

            bm25_norm = row.get("bm25_norm") if order_by in {"bm25", "hybrid"} else None
            items.append(
                ConversationListItem(
                    id=conv_id,
                    **_scoped_conversation_fields(row),
                    **_conversation_assistant_identity_fields(
                        row, db=db, user_id=str(current_user.id),
                        workspace_visibility_cache=workspace_visibility_cache,
                    ),
                    title=row.get("title"),
                    state=row.get("state") or "in-progress",
                    topic_label=row.get("topic_label"),
                    bm25_norm=bm25_norm,
                    last_modified=_coerce_datetime(row.get("last_modified")) or datetime.now(timezone.utc),
                    created_at=_coerce_datetime(row.get("created_at")) or datetime.now(timezone.utc),
                    message_count=message_count,
                    keywords=keywords_list,
                    cluster_id=row.get("cluster_id"),
                    source=row.get("source"),
                    external_ref=row.get("external_ref"),
                    version=row.get("version") or 1,
                    matched_in=row.get("matched_in"),
                    match_snippet=row.get("match_snippet"),
                    match_message_id=row.get("match_message_id"),
                )
            )

        pagination = ConversationListPagination(
            limit=limit,
            offset=offset,
            total=total,
            has_more=(offset + limit) < total,
        )
        success_labels = _record_search_outcome("success")
        logger.debug(
            "Conversation search completed: {}",
            {
                "query_strategy": success_labels["query_strategy"],
                "order_by": success_labels["order_by"],
                "deleted_scope": success_labels["deleted_scope"],
                "returned": len(items),
                "total": total,
                "limit": limit,
                "offset": offset,
            },
        )
        return ConversationListResponse(items=items, pagination=pagination)
    except InputError as exc:
        _record_search_outcome("validation")
        raise map_db_error_to_http(exc) from exc
    except HTTPException as exc:
        if 400 <= exc.status_code < 500:
            _record_search_outcome("validation")
        else:
            error_labels = _record_search_outcome("server_error")
            logger.error(
                "Conversation list failed: {}",
                {
                    "query_strategy": error_labels["query_strategy"],
                    "order_by": error_labels["order_by"],
                    "deleted_scope": error_labels["deleted_scope"],
                    "outcome": error_labels["outcome"],
                },
                exc_info=True,
            )
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        error_labels = _record_search_outcome("server_error")
        logger.error(
            "Conversation list failed: {}",
            {
                "query_strategy": error_labels["query_strategy"],
                "order_by": error_labels["order_by"],
                "deleted_scope": error_labels["deleted_scope"],
                "outcome": error_labels["outcome"],
            },
            exc_info=True,
        )
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to list conversations") from exc


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationListItem,
    summary="Get conversation metadata",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.list")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.list")),
    ],
)
@conversations_alias_router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationListItem,
    summary="Get conversation metadata [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.list")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.list")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def get_chat_conversation(
    conversation_id: str = Path(..., description="Conversation ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    try:
        scope = _resolve_conversation_scope(scope_type, workspace_id)
        conversation = _verify_conversation_ownership(db, conversation_id, current_user, scope)
        keyword_rows = db.get_keywords_for_conversation(conversation_id)
        keywords_list = [k["keyword"] for k in keyword_rows if k.get("keyword")]
        try:
            message_count = db.count_messages_for_conversation(conversation_id)
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            message_count = 0

        return ConversationListItem(
            id=conversation.get("id") or conversation_id,
            **_scoped_conversation_fields(conversation),
            **_conversation_assistant_identity_fields(conversation, db=db, user_id=str(current_user.id)),
            title=conversation.get("title"),
            state=conversation.get("state") or "in-progress",
            topic_label=conversation.get("topic_label"),
            bm25_norm=None,
            last_modified=_coerce_datetime(conversation.get("last_modified")) or datetime.now(timezone.utc),
            created_at=_coerce_datetime(conversation.get("created_at")) or datetime.now(timezone.utc),
            message_count=message_count,
            keywords=keywords_list,
            cluster_id=conversation.get("cluster_id"),
            source=conversation.get("source"),
            external_ref=conversation.get("external_ref"),
            version=conversation.get("version") or 1,
        )
    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Conversation get failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load conversation",
        ) from exc


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationListItem,
    summary="Update conversation metadata",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.update")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.update")),
    ],
)
@conversations_alias_router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationListItem,
    summary="Update conversation metadata [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.update")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.update")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def update_chat_conversation(
    payload: ConversationUpdateRequest,
    conversation_id: str = Path(..., description="Conversation ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    try:
        scope = _resolve_conversation_scope(scope_type, workspace_id)
        conversation = _verify_conversation_ownership(db, conversation_id, current_user, scope)
        if conversation.get("version", 1) != payload.version:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Version mismatch. Expected {payload.version}, found {conversation.get('version', 1)}",
            )

        update_fields = payload.model_dump(exclude_unset=True)
        keywords_payload = update_fields.pop("keywords", None)
        update_fields.pop("version", None)

        topic_label_changed = "topic_label" in payload.model_fields_set
        if topic_label_changed:
            raw_label = update_fields.get("topic_label")
            normalized_label = str(raw_label).strip() if raw_label is not None else ""
            latest_message = db.get_latest_message_for_conversation(conversation_id)
            latest_message_id = latest_message.get("id") if latest_message else None
            if normalized_label:
                update_fields["topic_label"] = normalized_label
                update_fields["topic_label_source"] = "manual"
                update_fields["topic_last_tagged_at"] = datetime.now(timezone.utc).isoformat()
                update_fields["topic_last_tagged_message_id"] = latest_message_id
            else:
                update_fields["topic_label"] = None
                update_fields["topic_label_source"] = None
                update_fields["topic_last_tagged_at"] = None
                update_fields["topic_last_tagged_message_id"] = None

        allowed_fields = {
            "state",
            "topic_label",
            "topic_label_source",
            "topic_last_tagged_at",
            "topic_last_tagged_message_id",
            "cluster_id",
            "external_ref",
            "source",
        }
        update_data = {k: v for k, v in update_fields.items() if k in allowed_fields}
        if "keywords" in payload.model_fields_set:
            with conversation_keyword_update(
                db, conversation_id, update_data, payload.version, keywords_payload or [],
                owner_user_id=current_user.id, source="chat-api",
            ):
                updated = db.get_conversation_by_id(conversation_id) or conversation
                keyword_rows = db.get_keywords_for_conversation(conversation_id)
        else:
            db.update_conversation(conversation_id, update_data, payload.version)
            updated = db.get_conversation_by_id(conversation_id) or conversation
            keyword_rows = db.get_keywords_for_conversation(conversation_id)

        if topic_label_changed:
            try:
                from tldw_Server_API.app.core.Chat.conversation_enrichment import schedule_conversation_clustering

                schedule_conversation_clustering(db)
            except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Conversation clustering skipped after manual topic update: {}", exc)

        keywords_list = [k["keyword"] for k in keyword_rows if k.get("keyword")]
        try:
            message_count = db.count_messages_for_conversation(conversation_id)
        except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
            message_count = 0

        return ConversationListItem(
            id=updated.get("id") or conversation_id,
            **_scoped_conversation_fields(updated),
            **_conversation_assistant_identity_fields(updated, db=db, user_id=str(current_user.id)),
            title=updated.get("title"),
            state=updated.get("state") or "in-progress",
            topic_label=updated.get("topic_label"),
            bm25_norm=None,
            last_modified=_coerce_datetime(updated.get("last_modified")) or datetime.now(timezone.utc),
            created_at=_coerce_datetime(updated.get("created_at")) or datetime.now(timezone.utc),
            message_count=message_count,
            keywords=keywords_list,
            cluster_id=updated.get("cluster_id"),
            source=updated.get("source"),
            external_ref=updated.get("external_ref"),
            version=updated.get("version") or payload.version + 1,
        )
    except (ConflictError, InputError) as exc:
        raise map_db_error_to_http(exc) from exc
    except NOTES_SYNC_EXCEPTIONS as exc:
        raise notes_sync_http_error(exc) from exc
    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Conversation update failed: {exc}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to update conversation") from exc


@router.get(
    "/conversations/{conversation_id}/tree",
    response_model=ConversationTreeResponse,
    summary="Get conversation message tree",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.tree")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.tree")),
    ],
)
@conversations_alias_router.get(
    "/conversations/{conversation_id}/tree",
    response_model=ConversationTreeResponse,
    summary="Get conversation message tree [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.tree")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.tree")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def get_conversation_tree(
    conversation_id: str = Path(..., description="Conversation ID"),
    limit: int = Query(50, ge=1, le=200, description="Root threads per page"),
    offset: int = Query(0, ge=0, description="Root thread offset"),
    max_depth: int = Query(4, ge=1, le=20, description="Max depth for the tree"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    try:
        scope = _resolve_conversation_scope(scope_type, workspace_id)
        conversation = _verify_conversation_ownership(db, conversation_id, current_user, scope)
        character_name = None
        if character_id := conversation.get("character_id"):
            card = db.get_character_card_by_id(int(character_id))
            character_name = card.get("name") if card else None

        total_root_threads = db.count_root_messages_for_conversation(conversation_id)
        root_rows = db.get_root_messages_for_conversation(
            conversation_id,
            limit=limit,
            offset=offset,
            order_by_timestamp="ASC",
        )

        nodes: dict[str, ConversationTreeNode] = {}
        roots: list[ConversationTreeNode] = []
        node_depths: dict[str, int] = {}

        for msg in root_rows:
            msg_id = msg.get("id")
            if not msg_id:
                continue
            created_at = _coerce_datetime(msg.get("timestamp")) or datetime.now(timezone.utc)
            node = ConversationTreeNode(
                id=msg_id,
                role=map_sender_to_role(msg.get("sender"), character_name),
                content=msg.get("content") or "",
                created_at=created_at,
                children=[],
                truncated=False,
            )
            nodes[msg_id] = node
            roots.append(node)
            node_depths[msg_id] = 1

        # BFS over child messages up to max_depth
        current_parent_ids = [msg["id"] for msg in root_rows if msg.get("id")]
        current_depth = 1
        while current_parent_ids and current_depth < max_depth:
            children = db.get_messages_for_conversation_by_parent_ids(
                conversation_id,
                current_parent_ids,
                order_by_timestamp="ASC",
            )
            if not children:
                break
            next_parent_ids: list[str] = []
            next_depth = current_depth + 1
            for child in children:
                child_id = child.get("id")
                if not child_id or child_id in nodes:
                    continue
                created_at = _coerce_datetime(child.get("timestamp")) or datetime.now(timezone.utc)
                node = ConversationTreeNode(
                    id=child_id,
                    role=map_sender_to_role(child.get("sender"), character_name),
                    content=child.get("content") or "",
                    created_at=created_at,
                    children=[],
                    truncated=False,
                )
                nodes[child_id] = node
                node_depths[child_id] = next_depth
                parent_id = child.get("parent_message_id")
                if parent_id and parent_id in nodes:
                    nodes[parent_id].children.append(node)
                next_parent_ids.append(child_id)
            current_parent_ids = next_parent_ids
            current_depth = next_depth

        # Mark nodes at max_depth as truncated if they have undisplayed children.
        parents_at_max_depth = [mid for mid, depth in node_depths.items() if depth == max_depth]
        if parents_at_max_depth:
            extra_children = db.get_messages_for_conversation_by_parent_ids(
                conversation_id,
                parents_at_max_depth,
                order_by_timestamp="ASC",
            )
            parents_with_more = {
                parent_id
                for child in extra_children
                if (parent_id := child.get("parent_message_id"))
            }
            for parent_id in parents_with_more:
                parent_node = nodes.get(parent_id)
                if parent_node is not None:
                    parent_node.truncated = True

        root_page = roots

        message_cap = min(max(TREE_MESSAGE_CAP_DEFAULT, 1), TREE_MESSAGE_CAP_MAX)
        count = 0

        def prune_node(node: ConversationTreeNode, depth: int) -> ConversationTreeNode | None:
            nonlocal count
            if count >= message_cap:
                return None
            count += 1
            if depth >= max_depth:
                if node.children:
                    node.truncated = True
                    node.children = []
                elif node.truncated:
                    node.children = []
                return node
            pruned_children: list[ConversationTreeNode] = []
            for child in node.children:
                if count >= message_cap:
                    node.truncated = True
                    break
                pruned = prune_node(child, depth + 1)
                if pruned:
                    pruned_children.append(pruned)
                else:
                    node.truncated = True
                    break
            if len(pruned_children) < len(node.children):
                node.truncated = True
            node.children = pruned_children
            return node

        pruned_roots: list[ConversationTreeNode] = []
        for root in root_page:
            if count >= message_cap:
                break
            pruned = prune_node(root, 1)
            if pruned:
                pruned_roots.append(pruned)

        pagination = ConversationTreePagination(
            limit=limit,
            offset=offset,
            total_root_threads=total_root_threads,
            has_more=(offset + len(pruned_roots)) < total_root_threads,
        )

        metadata = ConversationMetadata(
            id=conversation.get("id") or conversation_id,
            **_scoped_conversation_fields(conversation),
            **_conversation_assistant_identity_fields(conversation, db=db, user_id=str(current_user.id)),
            title=conversation.get("title"),
            state=conversation.get("state") or "in-progress",
            topic_label=conversation.get("topic_label"),
            last_modified=_coerce_datetime(conversation.get("last_modified")) or datetime.now(timezone.utc),
        )

        return ConversationTreeResponse(
            conversation=metadata,
            root_threads=pruned_roots,
            pagination=pagination,
            depth_cap=max_depth,
        )
    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Conversation tree failed: {exc}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to load conversation tree") from exc


@router.post(
    "/conversations/{conversation_id}/share-links",
    response_model=ConversationShareLinkResponse,
    summary="Create a tokenized share link for a conversation",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.share_links")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.share_links")),
    ],
)
@conversations_alias_router.post(
    "/conversations/{conversation_id}/share-links",
    response_model=ConversationShareLinkResponse,
    summary="Create a tokenized share link for a conversation [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.share_links")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.share_links")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def create_conversation_share_link(
    request_body: ConversationShareLinkCreateRequest,
    conversation_id: str = Path(..., description="Conversation ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    scope = _resolve_conversation_scope(scope_type, workspace_id)
    conversation = _verify_conversation_ownership(db, conversation_id, current_user, scope)
    now = datetime.now(timezone.utc)
    ttl_seconds = request_body.ttl_seconds or _KNOWLEDGE_QA_SHARE_DEFAULT_TTL_SECONDS
    ttl_seconds = max(300, min(ttl_seconds, _KNOWLEDGE_QA_SHARE_MAX_TTL_SECONDS))
    expires_at = now + timedelta(seconds=ttl_seconds)

    _settings_payload, existing_links, settings_version = _load_knowledge_qa_share_links(
        db, conversation_id
    )
    links = _prune_knowledge_qa_share_links(existing_links)

    share_id = str(uuid.uuid4())
    link_entry = {
        "id": share_id,
        "permission": "view",
        "created_at": now.isoformat(),
        "expires_at": expires_at.isoformat(),
        "revoked_at": None,
        "created_by_user_id": str(current_user.id),
        "label": request_body.label.strip() if isinstance(request_body.label, str) and request_body.label.strip() else None,
    }
    token_payload = {
        "v": _KNOWLEDGE_QA_SHARE_TOKEN_VERSION,
        "conversation_id": conversation.get("id") or conversation_id,
        "share_id": share_id,
        "shared_by_user_id": str(current_user.id),
        "permission": "view",
        "exp": int(expires_at.timestamp()),
    }
    token = _build_knowledge_qa_share_token(token_payload)

    # Do not register a link unless its token can be issued.
    links.append(link_entry)
    _persist_knowledge_qa_share_links(
        db,
        conversation_id,
        links,
        conversation=conversation,
        expected_settings_version=settings_version,
    )

    share_path = f"/knowledge/shared/{token}"

    return ConversationShareLinkResponse(
        share_id=share_id,
        permission="view",
        created_at=now,
        expires_at=expires_at,
        token=token,
        share_path=share_path,
    )


@router.get(
    "/conversations/{conversation_id}/share-links",
    response_model=ConversationShareLinksResponse,
    summary="List tokenized share links for a conversation",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.share_links")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.share_links")),
    ],
)
@conversations_alias_router.get(
    "/conversations/{conversation_id}/share-links",
    response_model=ConversationShareLinksResponse,
    summary="List tokenized share links for a conversation [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.share_links")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.share_links")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def list_conversation_share_links(
    conversation_id: str = Path(..., description="Conversation ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    scope = _resolve_conversation_scope(scope_type, workspace_id)
    conversation = _verify_conversation_ownership(db, conversation_id, current_user, scope)
    _settings_payload, existing_links, settings_version = _load_knowledge_qa_share_links(
        db, conversation_id
    )
    links = _prune_knowledge_qa_share_links(existing_links)
    if links != existing_links:
        _persist_knowledge_qa_share_links(
            db,
            conversation_id,
            links,
            conversation=conversation,
            expected_settings_version=settings_version,
        )

    now = datetime.now(timezone.utc)
    response_links: list[ConversationShareLinkListItem] = []
    for link in links:
        expires_at_dt = _coerce_datetime(link.get("expires_at"))
        if not expires_at_dt:
            continue
        revoked_at_dt = _coerce_datetime(link.get("revoked_at"))
        token: str | None = None
        share_path: str | None = None
        if revoked_at_dt is None and expires_at_dt > now:
            token_payload = {
                "v": _KNOWLEDGE_QA_SHARE_TOKEN_VERSION,
                "conversation_id": conversation.get("id") or conversation_id,
                "share_id": link.get("id"),
                "shared_by_user_id": str(link.get("created_by_user_id") or current_user.id),
                "permission": "view",
                "exp": int(expires_at_dt.timestamp()),
            }
            token = _build_knowledge_qa_share_token(token_payload)
            share_path = f"/knowledge/shared/{token}"
        created_at_dt = _coerce_datetime(link.get("created_at")) or now
        response_links.append(
            ConversationShareLinkListItem(
                id=str(link.get("id") or ""),
                permission="view",
                created_at=created_at_dt,
                expires_at=expires_at_dt,
                revoked_at=revoked_at_dt,
                label=link.get("label"),
                share_path=share_path,
                token=token,
            )
        )

    return ConversationShareLinksResponse(
        conversation_id=conversation.get("id") or conversation_id,
        links=response_links,
    )


@router.delete(
    "/conversations/{conversation_id}/share-links/{share_id}",
    response_model=ConversationShareLinkRevokeResponse,
    summary="Revoke a tokenized share link",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.share_links")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.share_links")),
    ],
)
@conversations_alias_router.delete(
    "/conversations/{conversation_id}/share-links/{share_id}",
    response_model=ConversationShareLinkRevokeResponse,
    summary="Revoke a tokenized share link [alias]",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.share_links")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.share_links")),
    ],
    include_in_schema=False,
)
@_conversation_db_worker
def revoke_conversation_share_link(
    conversation_id: str = Path(..., description="Conversation ID"),
    share_id: str = Path(..., description="Share link ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    scope = _resolve_conversation_scope(scope_type, workspace_id)
    conversation = _verify_conversation_ownership(
        db,
        conversation_id,
        current_user,
        scope,
    )
    _settings_payload, existing_links, settings_version = _load_knowledge_qa_share_links(
        db, conversation_id
    )
    links = _prune_knowledge_qa_share_links(existing_links)

    share_found = False
    now_iso = datetime.now(timezone.utc).isoformat()
    for link in links:
        if str(link.get("id")) != share_id:
            continue
        share_found = True
        if not link.get("revoked_at"):
            link["revoked_at"] = now_iso
        break

    if not share_found:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Share link not found")

    _persist_knowledge_qa_share_links(
        db,
        conversation_id,
        links,
        conversation=conversation,
        expected_settings_version=settings_version,
    )
    return ConversationShareLinkRevokeResponse(success=True, share_id=share_id)


@router.get(
    "/shared/conversations/{share_token}",
    response_model=SharedConversationResolveResponse,
    summary="Resolve a public share token to conversation content",
    tags=["chat"],
)
@conversations_alias_router.get(
    "/shared/conversations/{share_token}",
    response_model=SharedConversationResolveResponse,
    summary="Resolve a public share token to conversation content [alias]",
    tags=["chat"],
    include_in_schema=False,
)
async def resolve_conversation_share_token(
    share_token: str = Path(..., description="Share token"),
    limit: int = Query(200, ge=1, le=500, description="Maximum messages to return"),
):
    payload = _decode_knowledge_qa_share_token(share_token)
    if int(payload.get("v") or 0) != _KNOWLEDGE_QA_SHARE_TOKEN_VERSION:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported share token version")

    conversation_id = str(payload.get("conversation_id") or "").strip()
    share_id = str(payload.get("share_id") or "").strip()
    shared_by_user_id = str(payload.get("shared_by_user_id") or "").strip()
    permission = str(payload.get("permission") or "").strip().lower()
    exp_raw = payload.get("exp")
    if not conversation_id or not share_id or not shared_by_user_id or permission != "view":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Malformed share token payload")
    if not isinstance(exp_raw, (int, float)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Malformed share token expiry")

    expires_at = datetime.fromtimestamp(int(exp_raw), tz=timezone.utc)
    if datetime.now(timezone.utc) > expires_at:
        raise HTTPException(status_code=status.HTTP_410_GONE, detail="Share link expired")

    try:
        owner_user_id = int(shared_by_user_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid share link owner") from exc

    db = await _ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id(owner_user_id, str(owner_user_id))
    return await _read_shared_conversation(db, conversation_id, share_id, shared_by_user_id, limit)


@_conversation_db_worker
def _read_shared_conversation(
    db: CharactersRAGDB,
    conversation_id: str,
    share_id: str,
    shared_by_user_id: str,
    limit: int,
) -> SharedConversationResolveResponse:
    """Check the stored grant and load messages after asynchronous owner resolution."""
    conversation = db.get_conversation_by_id(conversation_id)
    if not conversation or conversation.get("deleted"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    _, links, _ = _load_knowledge_qa_share_links(db, conversation_id)
    share_link = next((entry for entry in links if str(entry.get("id")) == share_id), None)
    if not share_link:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Share link not found")
    if share_link.get("revoked_at"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Share link revoked")

    link_expires_at = _coerce_datetime(share_link.get("expires_at"))
    if link_expires_at is None or datetime.now(timezone.utc) > link_expires_at:
        raise HTTPException(status_code=status.HTTP_410_GONE, detail="Share link expired")

    messages = db.get_messages_with_rag_context(
        conversation_id,
        limit=limit,
        offset=0,
        include_rag_context=True,
    )
    safe_messages = messages if isinstance(messages, list) else []

    return SharedConversationResolveResponse(
        conversation_id=conversation_id,
        title=conversation.get("title"),
        source=conversation.get("source"),
        permission="view",
        shared_by_user_id=shared_by_user_id,
        expires_at=link_expires_at,
        messages=safe_messages,
    )


@router.get(
    "/analytics",
    response_model=ChatAnalyticsResponse,
    summary="Conversation analytics histogram",
    tags=["chat"],
    dependencies=[
        Depends(rbac_rate_limit("chat.analytics")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.analytics")),
    ],
)
@_conversation_db_worker
def get_chat_analytics(
    start_date: str = Query(..., description="ISO-8601 start date"),
    end_date: str = Query(..., description="ISO-8601 end date"),
    bucket_granularity: Literal["day", "week"] = Query("day", description="Bucket granularity"),
    limit: int = Query(100, ge=1, le=1000, description="Buckets per page"),
    offset: int = Query(0, ge=0, description="Bucket offset"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    try:
        start_dt = _parse_iso_datetime(start_date, "start_date")
        end_dt = _parse_iso_datetime(end_date, "end_date")
        if end_dt < start_dt:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="end_date must be >= start_date")
        if (end_dt - start_dt).days > ANALYTICS_MAX_RANGE_DAYS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Date range exceeds maximum of {ANALYTICS_MAX_RANGE_DAYS} days",
            )

        grouped_rows, total = await await_owned_worker(
            asyncio.to_thread(
                db.conversation_store.get_conversation_analytics_page,
                client_id=str(current_user.id),
                start_date=start_dt.isoformat(),
                end_date=end_dt.isoformat(),
                group_expr=bucket_granularity,
                limit=limit,
                offset=offset,
            )
        )
        bucket_items = [
            ChatAnalyticsBucket(
                bucket_start=datetime.combine(
                    date.fromisoformat(row["bucket_date"]),
                    datetime.min.time(),
                    tzinfo=timezone.utc,
                ),
                topic_label=row["topic_label"],
                state=row["state"],
                count=row["cnt"],
            )
            for row in grouped_rows
        ]

        pagination = ChatAnalyticsPagination(
            limit=limit,
            offset=offset,
            total=total,
            has_more=(offset + limit) < total,
        )
        return ChatAnalyticsResponse(
            buckets=bucket_items,
            pagination=pagination,
            bucket_granularity=bucket_granularity,
        )
    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Chat analytics failed: {exc}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch analytics") from exc


# ---------------------------------------------------------------------------
# RAG Context Persistence Endpoints
# ---------------------------------------------------------------------------


class RagContextPersistRequest(BaseModel):
    """Request body for persisting RAG context with a message."""

    message_id: str = Field(..., description="The message ID to attach RAG context to")
    rag_context: RagContext = Field(..., description="The RAG context to persist")


class RagContextPersistResponse(BaseModel):
    """Response for RAG context persistence."""

    success: bool = Field(..., description="Whether the operation succeeded")
    message_id: str = Field(..., description="The message ID that was updated")
    error: str | None = Field(None, description="Error message if operation failed")


class MessageWithRagContextResponse(BaseModel):
    """Response containing a message with its RAG context."""

    id: str
    conversation_id: str
    sender: str
    content: str | None = None
    timestamp: str | None = None
    rag_context: dict[str, Any] | None = None


class ConversationCitationsResponse(BaseModel):
    """Response containing all citations from a conversation."""

    conversation_id: str
    citations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="All unique citations from the conversation"
    )
    total_count: int = Field(0, description="Total number of unique citations")


@router.post(
    "/messages/{message_id}/rag-context",
    response_model=RagContextPersistResponse,
    summary="Persist RAG context with a message",
    description="""
    Store RAG search results, citations, and settings with a message.

    This endpoint allows the frontend to persist RAG context after a search
    is performed, enabling citation persistence for Knowledge QA conversations.

    The RAG context includes:
    - Search query and mode used
    - Retrieved documents with scores and excerpts
    - Generated answer (if any)
    - Citation metadata
    - Settings snapshot for reproducibility
    """,
    tags=["chat", "rag"],
    dependencies=[
        Depends(rbac_rate_limit("chat.messages.rag_context")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.messages.rag_context")),
    ],
)
@_conversation_db_worker
def persist_rag_context(
    message_id: str = Path(..., description="The message ID to attach RAG context to"),
    request_body: RagContextPersistRequest = Body(...),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Persist RAG context (citations, retrieved documents, settings) with a message."""
    try:
        scope = _resolve_conversation_scope(scope_type, workspace_id)
        _verify_message_ownership(db, message_id, current_user, scope, include_content=False)

        if request_body.message_id != message_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Body message_id must match the path message_id",
            )

        # Convert RagContext to dict for storage
        rag_context_dict = request_body.rag_context.model_dump(exclude_none=True)

        # Add timestamp if not provided
        if 'timestamp' not in rag_context_dict:
            rag_context_dict['timestamp'] = datetime.now(timezone.utc).isoformat()

        # Persist the RAG context
        success = db.set_message_rag_context(message_id, rag_context_dict)

        if not success:
            return RagContextPersistResponse(
                success=False,
                message_id=message_id,
                error="Failed to persist RAG context"
            )

        return RagContextPersistResponse(
            success=True,
            message_id=message_id
        )

    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to persist RAG context for message {message_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist RAG context"
        ) from exc


@router.get(
    "/messages/{message_id}/rag-context",
    response_model=dict[str, Any],
    summary="Get RAG context for a message",
    description="Retrieve the RAG context stored with a message, including citations and search settings.",
    tags=["chat", "rag"],
    dependencies=[
        Depends(rbac_rate_limit("chat.messages.rag_context")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.messages.rag_context")),
    ],
)
@_conversation_db_worker
def get_rag_context(
    message_id: str = Path(..., description="The message ID to get RAG context for"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Retrieve RAG context stored with a message."""
    try:
        scope = _resolve_conversation_scope(scope_type, workspace_id)
        _verify_message_ownership(db, message_id, current_user, scope, include_content=False)

        rag_context = db.get_message_rag_context(message_id)
        if not rag_context:
            return {"rag_context": None}

        return {"rag_context": rag_context}

    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to get RAG context for message {message_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve RAG context"
        ) from exc


@router.get(
    "/conversations/{conversation_id}/messages-with-context",
    response_model=list[dict[str, Any]],
    summary="Get conversation messages with RAG context",
    description="""
    Retrieve messages from a conversation with their RAG context attached.

    This is optimized for the Knowledge QA page to load conversation history
    with full citation data for each message.
    """,
    tags=["chat", "rag"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.messages")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.messages")),
    ],
)
@_conversation_db_worker
def get_messages_with_rag_context(
    conversation_id: str = Path(..., description="The conversation ID"),
    limit: int = Query(100, ge=1, le=500, description="Maximum messages to return"),
    offset: int = Query(0, ge=0, description="Number of messages to skip"),
    include_rag_context: bool = Query(True, description="Whether to include RAG context"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Get messages from a conversation with optional RAG context."""
    try:
        scope = _resolve_conversation_scope(scope_type, workspace_id)
        _verify_conversation_ownership(db, conversation_id, current_user, scope)

        messages = db.get_messages_with_rag_context(
            conversation_id,
            limit=limit,
            offset=offset,
            include_rag_context=include_rag_context
        )

        return messages

    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to get messages with RAG context for conversation {conversation_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve messages"
        ) from exc


@router.get(
    "/conversations/{conversation_id}/citations",
    response_model=ConversationCitationsResponse,
    summary="Get all citations from a conversation",
    description="""
    Retrieve all unique citations from a conversation's messages.

    This aggregates all retrieved documents from RAG context across
    all messages, useful for generating a citation bibliography
    or export.
    """,
    tags=["chat", "rag"],
    dependencies=[
        Depends(rbac_rate_limit("chat.conversations.citations")),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="chat.conversations.citations")),
    ],
)
@_conversation_db_worker
def get_conversation_citations(
    conversation_id: str = Path(..., description="The conversation ID"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Get all citations from a conversation."""
    try:
        # Verify conversation exists
        conversation = db.get_conversation_by_id(conversation_id)
        if not conversation:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation {conversation_id} not found"
            )

        citations = db.get_conversation_citations(conversation_id)

        return ConversationCitationsResponse(
            conversation_id=conversation_id,
            citations=citations,
            total_count=len(citations)
        )

    except HTTPException:
        raise
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Failed to get citations for conversation {conversation_id}: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve citations"
        ) from exc


@router.post("/conversations/{conversation_id}/history/selection", response_model=HistoryCaptureResultV1,
             dependencies=[Depends(require_expected_user)])
async def capture_conversation_history(
    request: Request,
    body: HistoryCaptureRequestV1,
    conversation_id: str,
    scope_type: Literal["global", "workspace"] | None = None,
    workspace_id: str | None = None,
    include_native_completion: bool = Query(False, description=(
        "Opt in to selected_history_v1 persistence ownership eligibility on a captured send. "
        "Omitted or false preserves the legacy response; completion admission rechecks ownership."
    )),
    include_reasoning_history_support: bool = Query(False),
    include_existing_input_system_messages_support: bool = Query(False, description=(
        "Opt in to native_completion_v1.existing_input_system_messages_supported: an existing-input completion "
        "may carry system-only current messages. Omitted or false preserves the earlier response."
    )),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    document: DocumentChatQuery = None,
):
    """Capture owner-bound history after one-time valid legacy dictionary binding."""
    from tldw_Server_API.app.core.Chat.history_selection import resolve_history_selection, snapshot_to_wire
    from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key

    scope = _resolve_conversation_scope(scope_type, workspace_id)
    if document:
        if scope.scope_type != "global":
            raise document_chat_unavailable()
        require_linked_document_chat(db, target=document, chat_id=conversation_id, owner_id=str(current_user.id))
    conversation = _verify_conversation_ownership(db, conversation_id, current_user, scope, conceal_foreign=bool(document))
    # Capture normally reads; valid legacy dictionary IDs may first acquire frozen
    # settings authority under owner lock/CAS. It never appends a message. A Sync v2
    # owner passes it for client-managed turns, whose admission and settlement publish
    # their envelopes (character_messages.send_message). A chat bound to a character
    # takes server-settled turns (the server owns its input and result writes), which
    # that owner cannot use yet, so the handshake still refuses it, before any dispatch.
    if (body.required_capability == "tldw_history_server_existing_input_v1"
            or conversation.get("assistant_kind") == "character" or conversation.get("character_id") is not None):
        from tldw_Server_API.app.api.v1.endpoints.character_messages import _active_message_sync_service

        if _active_message_sync_service(current_user, scope) is not None:
            raise HTTPException(409, detail={"status": "unsupported_history_capability", "code": "sync_owner_unsupported"})
    owner = native_history_owner_key(request, current_user.id)
    view = body.view.model_dump(mode="json")
    if view["conversation_id"] != conversation_id or view["owner_key"] not in {None, owner}:
        raise HTTPException(409, detail={"status": "invalid_history", "code": "owner_conversation_mismatch"})
    view["owner_key"] = owner
    capability = ({"acknowledged_capability": body.required_capability}
                  if body.required_capability else {})
    try:
        with db.transaction() as conn:
            if document:
                require_linked_document_chat(
                    db, target=document, chat_id=conversation_id, owner_id=str(current_user.id), conn=conn,
                )
            if body.purpose == "send" and (conversation.get("assistant_kind") == "character" or conversation.get("character_id") is not None):
                from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import (
                    bind_legacy_assigned_dictionaries,
                )

                bind_legacy_assigned_dictionaries(db, conn, conversation_id=conversation_id, owner_user_id=str(current_user.id),
                    owner_key=owner, view=view, scope_type=scope.scope_type, workspace_id=scope.workspace_id)
            snap = db.get_conversation_history_snapshot(conversation_id, owner_client_id=str(current_user.id),
                owner_key=owner, projection_id=view["interpretation"].get("projection_id"), conn=conn)
            wire = snapshot_to_wire(snap)
            result = resolve_history_selection(wire, view, body.purpose, "")
            if result["status"] != "ready":
                return {**result, "snapshot": wire, "view": view, **capability}
            content = db.get_conversation_history_selected_content(conversation_id,
                [row["id"] for row in result["rows"]], snapshot=snap, owner_client_id=str(current_user.id),
                owner_key=owner, conn=conn)
            if include_native_completion and body.purpose == "send":
                from tldw_Server_API.app.api.v1.endpoints.character_messages import _active_message_sync_service

                capability.update({"native_completion_v1": {
                    "policy": "selected_history_v1",
                    "supported": document is None and _active_message_sync_service(current_user, scope) is None,
                    "storage_context_digest": snap.storage_context_digest,
                    **({"reasoning_history_supported": True} if include_reasoning_history_support else {}),
                    **({"existing_input_system_messages_supported": True}
                       if include_existing_input_system_messages_support else {}),
                }})
            proof = {}
            if body.accepted_input_admission is not None:
                proof["validated_admission"] = db.validate_history_admission(
                    conversation_id, body.accepted_input_admission.model_dump(mode="json"), snapshot=snap,
                    owner_client_id=str(current_user.id), owner_key=owner, conn=conn,
                )
            return {"status": "captured", "snapshot": wire, "view": view, "purpose": body.purpose,
                    "rows": result["rows"], "selected_content": content,
                    "storage_context_digest": snap.storage_context_digest, **capability, **proof}
    except HistorySelectionError as exc:
        failure = "unsupported_history_capability" if exc.code.startswith("unsupported_history_context") else "stale_selection"
        raise HTTPException(409, detail={"status": failure, "code": exc.code}) from exc
    except ConflictError as exc:
        raise HTTPException(409, detail={"status": "stale_selection", "code": "stale_settings"}) from exc


@router.post("/conversations/{conversation_id}/history/legacy-projection", dependencies=[Depends(require_expected_user)])
async def confirm_conversation_history_projection(
    request: Request,
    body: LegacyProjectionConfirmEnvelopeV1,
    conversation_id: str,
    scope_type: Literal["global", "workspace"] | None = None,
    workspace_id: str | None = None,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Retain one immutable reviewed interpretation after an authorized source CAS."""
    from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key

    scope = _resolve_conversation_scope(scope_type, workspace_id)
    _verify_conversation_ownership(db, conversation_id, current_user, scope)
    # The projection is this owner's reading of rows that already exist. It changes no
    # message, so a Sync v2 owner records it without an envelope.
    if body.confirmation.conversation_id != conversation_id:
        raise HTTPException(409, detail={"code": "owner_conversation_mismatch"})
    try:
        return LegacyHistoryProjectionV1.model_validate(db.confirm_legacy_history_projection(
            body.confirmation.model_dump(mode="json"), owner_client_id=str(current_user.id),
            owner_key=native_history_owner_key(request, current_user.id)))
    except HistorySelectionError as exc:
        raise HTTPException(409, detail={"status": "stale_selection", "code": exc.code}) from exc
