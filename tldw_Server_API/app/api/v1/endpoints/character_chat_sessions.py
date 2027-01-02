# character_chat_sessions.py
"""
API endpoints for character chat session management.
Provides CRUD operations for chat sessions and character-specific completions.
"""

import asyncio
import contextlib
import hashlib
import inspect
import json
import os
import re
import secrets
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache, partial
from types import SimpleNamespace
from typing import Any, Literal, Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    status,
)
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    get_request_user,
    require_expected_user,
)

# Database and authentication dependencies
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.document_chat_scope import (
    DocumentChatQuery,
    DocumentChatRequest,
    document_chat_unavailable,
    get_document_chat_request,
)
from tldw_Server_API.app.api.v1.API_Deps.llm_routing_deps import (
    get_request_routing_decision_store,
)
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import (
    enforce_llm_quota,
    enforce_llm_quota_if_the_router_was_refused,
)

# Schemas
from tldw_Server_API.app.api.v1.schemas.chat_conversation_schemas import (
    ConversationScopeParams,
)
from tldw_Server_API.app.api.v1.schemas.chat_import_schemas import ChatImportRequest
from tldw_Server_API.app.api.v1.schemas.chat_session_schemas import (
    AssistantOverlaySettings,
    AuthorNoteInfoResponse,
    CharacterChatCompletionPrepRequest,
    CharacterChatCompletionPrepResponse,
    CharacterChatCompletionV2Request,
    CharacterChatCompletionV2Response,
    CharacterChatStreamPersistRequest,
    CharacterChatStreamPersistResponse,
    ChatLinkedResearchRunsListResponse,
    ChatSessionCreate,
    ChatSessionListItem,
    ChatSessionListResponse,
    ChatSessionResponse,
    ChatSessionUpdate,
    ChatSettingsResponse,
    ChatSettingsUpdate,
    DiagnosticTurnEntry,
    GreetingItem,
    GreetingListResponse,
    GreetingSelectRequest,
    GreetingSelectResponse,
    LorebookDiagnosticExportResponse,
    MessageResponse,
    PresetCreate,
    PresetDetail,
    PresetListResponse,
    PresetTokenInfo,
    PresetUpdate,
    PromptPreviewResponse,
)
from tldw_Server_API.app.api.v1.schemas.document_chat_schemas import validate_document_chat_citations
from tldw_Server_API.app.api.v1.schemas.workspace_chat_startup_schemas import (
    STARTUP_IDEMPOTENCY_KEY_PATTERN,
    WorkspaceChatStartupRequest,
)
from tldw_Server_API.app.api.v1.utils.chat_import_transport import ChatImportRoute
from tldw_Server_API.app.api.v1.utils.chat_message_images import (
    _complete_message_images,
    _detect_image_mime_type,
    format_message_content,
    message_image_pixel_count,
)
from tldw_Server_API.app.api.v1.utils.deprecation import build_deprecation_headers
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta, build_page_pagination_meta
from tldw_Server_API.app.api.v1.utils.workspace_chat_startup_transport import WorkspaceStartupRoute

# Character chat helpers
from tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade import (
    map_sender_to_role,
    replace_placeholders,
)
from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import (
    PENDING_GREETING_SETTINGS_KEY,
    PROMPT_COMPLETION_SETTING_CLASSIFICATION,
    build_pending_greeting_authority,
    collect_character_greeting_texts,
    create_character_conversation,
    load_character_greeting_source,
    materialize_roleplay_behavior_settings,
    reject_resumable_behavior_credentials,
    validate_resumable_behavior_boole,
)

# Rate limiting
from tldw_Server_API.app.core.Character_Chat.character_rate_limiter import (
    CharacterRateLimiter,
    get_character_rate_limiter,
)
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import (
    INTERNAL_CHAT_SETTINGS_KEYS,
    ChatSettingsSizeError,
)

# Import shared constants
from tldw_Server_API.app.core.Character_Chat.constants import (
    MAX_MESSAGE_IMAGE_BYTES,
    MAX_PERSIST_CONTENT_LENGTH,
    MAX_TOOL_CALLS_COUNT,
    MAX_TOOL_CALLS_SIZE,
    THROTTLE_CACHE_MAX_KEYS,
    THROTTLE_STALE_SECONDS,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _extract_character_default_author_note as _extract_character_default_author_note,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _extract_character_memory_note as _extract_character_memory_note,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _inject_author_note_from_settings as _inject_author_note_from_settings,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _insert_author_note_at_depth as _insert_author_note_at_depth,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _insert_author_note_message as _insert_author_note_message,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _normalize_memory_scope as _normalize_memory_scope,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _normalize_note_text as _normalize_note_text,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _resolve_author_note_position as _resolve_author_note_position,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    _resolve_author_note_text as _resolve_author_note_text,
)
from tldw_Server_API.app.core.Character_Chat.roleplay_prompt_effects import (
    inject_character_memory_rows,
    insert_character_greeting,
)
from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
    apply_world_book_prompt_context,
    build_world_book_prompt_context,
)
from tldw_Server_API.app.core.config_llm_providers import get_default_provider
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError, raise_detached_error
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionError,
    record_byok_missing_credentials,
)
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    apply_llm_provider_overrides_to_listing,
    capture_provider_override_call_snapshot,
    get_llm_provider_overrides_snapshot,
    get_override_model_priority,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCredentialRuntime,
)

MAX_STREAM_PERSIST_USAGE_BYTES = 4_096
import tldw_Server_API.app.api.v1.utils.chat_message_images as _chat_message_images
import tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade as _Character_Chat_Lib_facade
import tldw_Server_API.app.core.Character_Chat.chat_settings_validation as _chat_settings_validation
import tldw_Server_API.app.core.Character_Chat.constants as _constants
import tldw_Server_API.app.core.Chat.chat_service as _chat_service
import tldw_Server_API.app.core.Chat.prompt_cost_guardrails as _prompt_cost_guardrails
import tldw_Server_API.app.core.Chat.streaming_utils as _streaming_utils
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.LLM_Calls.bounded_daemon as _bounded_daemon
import tldw_Server_API.app.core.LLM_Calls.provider_metadata as _provider_metadata
import tldw_Server_API.app.core.LLM_Calls.routing as _routing
import tldw_Server_API.app.core.Provider_Credentials.byok_helpers as _byok_helpers
import tldw_Server_API.app.core.Utils.common as _common
import tldw_Server_API.app.core.Workspaces.chat_startup as _chat_startup
from tldw_Server_API.app.core.Character_Chat.emote_directives import (
    CharacterEmoteEvent,
    append_character_emote_prompt_instruction,
    resolve_character_emote_completion,
    validate_emote_events_for_text,
)
from tldw_Server_API.app.core.Character_Chat.modules.character_chat import _content_length_for_guardrails
from tldw_Server_API.app.core.Character_Chat.modules.character_generation_presets import (
    resolve_character_generation_settings,
)
from tldw_Server_API.app.core.Character_Chat.modules.character_prompt_presets import (
    DEFAULT_PROMPT_PRESET,
    build_character_system_prompt,
    build_custom_system_prompt,
    resolve_character_prompt_preset,
)
from tldw_Server_API.app.core.Character_Chat.modules.character_utils import (
    sanitize_sender_name,
)
from tldw_Server_API.app.core.Chat import conversation_import
from tldw_Server_API.app.core.Chat.bounded_daemon import (
    STREAM_CLEANUP_DAEMON_POOL,
    await_owned_worker,
)
from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError

# Chat helpers and utilities
# For chat completions
from tldw_Server_API.app.core.Chat.conversation_create_idempotency import (
    CHAT_DELETED,
    CHAT_ID_CONFLICT,
    ClientChatIdError,
    conversation_create_fingerprint,
    resolve_client_chat_replay,
)
from tldw_Server_API.app.core.Chat.prompt_cost_envelope import build_prompt_cost_envelope
from tldw_Server_API.app.core.Chat.streaming_utils import (
    StreamTaskCapacityError,
    await_bounded_owned_operation,
    invoke_stream_close_bounded,
    is_empty_choices_usage_chunk,
    normalize_provider_stream_error,
    provider_stream_error_payload,
    sanitized_provider_stream_exception,
)
from tldw_Server_API.app.core.config import settings as app_settings
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.chacha.message_store import MAX_CHAT_ATTACHMENT_READ_BYTES
from tldw_Server_API.app.core.DB_Management.chacha.workspace_chat_startup_store import WorkspaceStartupError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import provider_auth_is_resolved
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
from tldw_Server_API.app.core.LLM_Calls.routing import (
    InMemoryRoutingDecisionStore,
    RouterRequest,
    RoutingDecision,
    RoutingPolicy,
    RoutingUsageContext,
    extract_router_choice,
    route_model,
)
from tldw_Server_API.app.core.LLM_Calls.routing import auto_select as _auto_select
from tldw_Server_API.app.core.LLM_Calls.sse import (
    ensure_sse_line,
    is_done_line,
    normalize_provider_line,
    sse_data,
    sse_done,
)
from tldw_Server_API.app.core.Persona.conversation_admission import require_current_persona
from tldw_Server_API.app.core.Persona.exemplar_prompt_assembly import (
    PersonaExemplarPromptAssembly,
    assemble_persona_exemplar_prompt,
)
from tldw_Server_API.app.core.Research.service import ResearchService

# Completion schemas centralized in schemas/chat_session_schemas.py
from tldw_Server_API.app.core.Streaming.streams import SSEStream
from tldw_Server_API.app.core.Sync.v2.chat_first_link import conversation_payload as _conversation_sync_payload
from tldw_Server_API.app.core.Sync.v2.chat_payloads import (
    conversation_tombstone_payload,
)
from tldw_Server_API.app.core.Sync.v2.chat_payloads import (
    message_tombstone_payload as _message_tombstone_payload,
)
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreError
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    AppliedServerOriginObject,
    SyncServerOriginIdempotencyConflictError,
    SyncServerOriginMaterializationError,
    SyncServerOriginMutationNotSupportedError,
    capture_applied_server_origin_write,
    capture_server_origin_mutation,
    delete_unenrolled_server_origin_objects,
    server_origin_object_id,
    server_origin_stable_key,
)
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    get_active_chat_server_origin_sync_service_for_user as get_active_server_origin_sync_service_for_user,
)
from tldw_Server_API.app.core.Sync.v2.service import SyncV2Service
from tldw_Server_API.app.core.testing import is_test_context, is_truthy
from tldw_Server_API.app.core.Usage.llm_call_context import llm_call_context
from tldw_Server_API.app.core.Utils.image_validation import MAX_IMAGE_PIXELS
from tldw_Server_API.app.core.Visual_Identities.service import VisualIdentityService
from tldw_Server_API.app.core.Workspaces.assistant_defaults import project_assistant_startup

from .llm_providers import get_configured_providers

_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS = (
    ChatAPIError,
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    json.JSONDecodeError,
    HTTPException,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)

CHARACTER_PROVIDER_CALL_TIMEOUT_SECONDS = 300.0
CHARACTER_STREAM_ITERATOR_TIMEOUT_SECONDS = 5.0
CHARACTER_STREAM_NEXT_TIMEOUT_SECONDS = 300.0
CHARACTER_STREAM_CLOSE_TIMEOUT_SECONDS = 5.0

THROTTLE_WINDOW_SIZE = 100
MAX_AUTHOR_NOTE_CHARS = 20_000
MAX_ASSISTANT_OVERLAY_TEXT_CHARS = MAX_AUTHOR_NOTE_CHARS
DEFAULT_AUTO_SUMMARY_THRESHOLD_MESSAGES = 40
DEFAULT_AUTO_SUMMARY_WINDOW_MESSAGES = 12
MAX_AUTO_SUMMARY_LINES = 24
MAX_AUTO_SUMMARY_LINE_CHARS = 220
MAX_AUTO_SUMMARY_CONTENT_CHARS = 8_000


def _character_credential_http_exception(exc: ByokResolutionError) -> HTTPException:
    """Map typed credential failures to bounded character-chat responses."""
    code = getattr(exc, "policy_code", exc.code)
    if code in ADMIN_POLICY_CODES | {"credential_scope_revoked"}:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": code,
                "message": (
                    "The active credential scope is no longer available."
                    if code == "credential_scope_revoked"
                    else "The selected provider or model is disabled by administrator policy."
                ),
            },
        )
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "error_code": code,
            "message": "Provider credentials are temporarily unavailable.",
        },
    )


def _new_character_credential_runtime(
    request: Request | None,
    current_user: User | None,
) -> ProviderCredentialRuntime:
    """Build one credential runtime from trusted authenticated request state."""
    user_id, team_ids, org_ids, trusted_base_url_override = (
        _byok_helpers.derive_trusted_credential_scope(request, current_user)
    )
    return ProviderCredentialRuntime(
        user_id=user_id,
        team_ids=team_ids,
        org_ids=org_ids,
        trusted_base_url_override=trusted_base_url_override,
        override_snapshot_resolver=capture_provider_override_call_snapshot,
    )


def _is_character_lazy_stream(value: Any) -> bool:
    """Return whether *value* is a provider iterator requiring deferred cleanup."""
    return hasattr(value, "__aiter__") or (
        hasattr(value, "__iter__")
        and not isinstance(value, (str, bytes, bytearray, dict, list, tuple))
    )


def _character_response_has_nonempty_content(value: Any) -> bool:
    """Return whether a non-stream response is successful and has text content."""
    if normalize_provider_stream_error(value) is not None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (bytes, bytearray)):
        return bool(value.decode("utf-8", errors="replace").strip())
    if not isinstance(value, dict):
        return False
    choices = value.get("choices")
    content: Any = None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            content = message.get("content")
    if content is None:
        content = value.get("text")
    return isinstance(content, str) and bool(content.strip())


def _character_stream_line_has_semantic_output(line: str) -> bool:
    """Return whether an SSE line contains usable assistant text or a tool call."""

    def content_is_usable(content: Any) -> bool:
        if isinstance(content, str):
            return bool(content.strip())
        if not isinstance(content, list):
            return False
        for part in content:
            if isinstance(part, str) and part.strip():
                return True
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                return True
            if str(part.get("type") or "").strip().lower() == "tool_use":
                name = part.get("name")
                if isinstance(name, str) and name.strip():
                    return True
        return False

    def message_is_usable(message: Any) -> bool:
        if not isinstance(message, dict):
            return False
        if content_is_usable(message.get("content")):
            return True
        text = message.get("text")
        if isinstance(text, str) and text.strip():
            return True
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                name = function.get("name") if isinstance(function, dict) else None
                if isinstance(name, str) and name.strip():
                    return True
        function_call = message.get("function_call")
        if isinstance(function_call, dict):
            name = function_call.get("name")
            if isinstance(name, str) and name.strip():
                return True
        return False

    for raw_line in line.splitlines():
        stripped = raw_line.strip()
        if not stripped.lower().startswith("data:"):
            continue
        payload_text = stripped.partition(":")[2].strip()
        if not payload_text or is_done_line(stripped):
            continue
        try:
            payload = json.loads(payload_text)
        except (TypeError, ValueError, json.JSONDecodeError):
            return bool(payload_text)
        if isinstance(payload, str):
            if payload.strip():
                return True
            continue
        if not isinstance(payload, dict):
            continue
        choices = payload.get("choices")
        if isinstance(choices, list) and any(
            isinstance(choice, dict)
            and (
                message_is_usable(choice.get("delta"))
                or message_is_usable(choice.get("message"))
                or (
                    isinstance(choice.get("text"), str)
                    and bool(choice["text"].strip())
                )
            )
            for choice in choices
        ):
            return True
        if message_is_usable(payload):
            return True
        if message_is_usable(payload.get("delta")):
            return True
        if message_is_usable(payload.get("content_block")):
            return True
    return False


def _next_character_stream_chunk(iterator: Any) -> tuple[bool, Any]:
    """Read one sync chunk without allowing StopIteration across asyncio."""
    try:
        return False, next(iterator)
    except StopIteration:
        return True, None


async def _run_bounded_character_sync_call(
    call: Callable[[], Any],
    *,
    name: str,
    timeout_seconds: float,
    cleanup: bool = False,
    on_cancel_success: Callable[[], Awaitable[None] | None] | None = None,
    on_cancel_result: Callable[[Any], Awaitable[None] | None] | None = None,
    on_abandoned: Callable[[], Any] | None = None,
    cleanup_claimed: threading.Event | None = None,
) -> Any:
    """Run one blocking character adapter operation with capacity and a deadline."""
    pool = STREAM_CLEANUP_DAEMON_POOL if cleanup else _bounded_daemon.STREAM_DAEMON_POOL
    worker_released = threading.Event()
    return await await_bounded_owned_operation(
        _bounded_daemon.await_bounded_daemon_with_timeout(
            call,
            pool=pool,
            name=name,
            timeout_seconds=timeout_seconds,
            timeout_message=f"{name} timed out",
            released_event=worker_released,
            retain_result_after_timeout=True,
        ),
        timeout_seconds=timeout_seconds,
        timeout_message=f"{name} timed out",
        on_abandoned=on_abandoned or (lambda: None),
        released_event=worker_released,
        cleanup_claimed=cleanup_claimed,
        on_cancel_success=on_cancel_success,
        on_cancel_result=on_cancel_result,
    )


async def _execute_character_provider_call(
    call: Callable[[], Any],
    *,
    credential_runtime: ProviderCredentialRuntime,
    provider_credentials: Any,
    credential_runtime_cleanup_claimed: threading.Event,
) -> Any:
    """Run the real adapter with the shared deadline and late-result ownership."""
    try:
        provider_result_holder: dict[str, Any] = {}
        late_cleanup_lock = asyncio.Lock()
        late_cleanup_done = False

        def _invoke_provider_call() -> Any:
            result = call()
            provider_result_holder["value"] = result
            return result

        async def _cleanup_abandoned_provider() -> None:
            nonlocal late_cleanup_done
            async with late_cleanup_lock:
                if late_cleanup_done:
                    return
                completed_result = provider_result_holder.get("value")
                try:
                    if _is_character_lazy_stream(completed_result):
                        await _close_character_provider_stream(
                            completed_result,
                            owned_cleanup=True,
                        )
                    elif _character_response_has_nonempty_content(completed_result):
                        await credential_runtime.mark_used(provider_credentials)
                finally:
                    await credential_runtime.close()
                    late_cleanup_done = True

        async def _await_and_store(candidate: Any) -> Any:
            result = await candidate
            provider_result_holder["value"] = result
            return result

        async def _execute_provider_call() -> Any:
            result = await _run_bounded_character_sync_call(
                _invoke_provider_call,
                name="character-provider-call",
                timeout_seconds=CHARACTER_PROVIDER_CALL_TIMEOUT_SECONDS,
                on_abandoned=_cleanup_abandoned_provider,
                cleanup_claimed=credential_runtime_cleanup_claimed,
            )
            if inspect.isawaitable(result):
                result = await await_bounded_owned_operation(
                    _await_and_store(result),
                    timeout_seconds=CHARACTER_PROVIDER_CALL_TIMEOUT_SECONDS,
                    timeout_message="character-provider-call timed out",
                    on_abandoned=_cleanup_abandoned_provider,
                    cleanup_claimed=credential_runtime_cleanup_claimed,
                )
            return result

        return await _execute_provider_call()
    except asyncio.CancelledError:
        raise
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise  # the user's limit (402) or a moderation refusal (400), refused at the call
    except ChatAPIError as e:
        logger.error(
            "Character chat provider call failed error_type={}",
            type(e).__name__,
        )
        try:
            provider_status_code = int(getattr(e, "status_code", status.HTTP_502_BAD_GATEWAY))
        except (TypeError, ValueError):
            provider_status_code = status.HTTP_502_BAD_GATEWAY
        if not 400 <= provider_status_code <= 599:
            provider_status_code = status.HTTP_502_BAD_GATEWAY
        raise_detached_error(
            HTTPException(
                status_code=provider_status_code,
                detail=provider_stream_error_payload(e),
            )
        )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(
            "Character chat provider call failed error_type={}",
            type(e).__name__,
        )
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Chat provider error",
            )
        )


async def _iterate_character_provider_stream(
    source: Any,
    *,
    resource_holder: dict[str, Any],
    success_state: dict[str, bool],
    on_abandoned: Callable[[], Any],
    cleanup_claimed: threading.Event,
    classify_cancelled_chunk_success: Callable[[Any], bool | None] | None = None,
):
    """Iterate async or sync provider streams without blocking the event loop."""

    def record_cancelled_chunk(chunk: Any) -> None:
        if classify_cancelled_chunk_success is None:
            return
        outcome = classify_cancelled_chunk_success(chunk)
        if outcome is not None:
            success_state["successful"] = outcome

    def record_cancelled_sync_result(result: Any) -> None:
        if not isinstance(result, tuple) or len(result) != 2:
            return
        finished, chunk = result
        if not finished:
            record_cancelled_chunk(chunk)

    if hasattr(source, "__aiter__"):
        iterator = source.__aiter__()
        resource_holder["iterator"] = iterator
        while True:
            try:
                chunk = await await_bounded_owned_operation(
                    iterator.__anext__(),
                    timeout_seconds=CHARACTER_STREAM_NEXT_TIMEOUT_SECONDS,
                    timeout_message="character-stream-next timed out",
                    on_abandoned=on_abandoned,
                    cleanup_claimed=cleanup_claimed,
                    on_cancel_result=record_cancelled_chunk,
                )
            except StopAsyncIteration:
                return
            yield chunk

    iterator = await _run_bounded_character_sync_call(
        lambda: iter(source),
        name="character-stream-iterator",
        timeout_seconds=CHARACTER_STREAM_ITERATOR_TIMEOUT_SECONDS,
        on_abandoned=on_abandoned,
        cleanup_claimed=cleanup_claimed,
    )
    resource_holder["iterator"] = iterator
    while True:
        finished, chunk = await _run_bounded_character_sync_call(
            lambda: _next_character_stream_chunk(iterator),
            name="character-stream-next",
            timeout_seconds=CHARACTER_STREAM_NEXT_TIMEOUT_SECONDS,
            on_cancel_result=record_cancelled_sync_result,
            on_abandoned=on_abandoned,
            cleanup_claimed=cleanup_claimed,
        )
        if finished:
            return
        yield chunk


async def _close_character_provider_stream(
    source: Any,
    resource_holder: Mapping[str, Any] | None = None,
    *,
    owned_cleanup: bool = False,
) -> None:
    """Close a provider iterator before releasing its credential runtime."""
    iterator = (resource_holder or {}).get("iterator")
    candidates = (iterator, source) if iterator is not source else (source,)
    for candidate in candidates:
        if candidate is None:
            continue
        close = getattr(candidate, "aclose", None)
        if not callable(close):
            close = getattr(candidate, "close", None)
        if not callable(close):
            continue
        try:
            if owned_cleanup:
                await _streaming_utils.invoke_owned_stream_close(
                    close,
                    timeout=CHARACTER_STREAM_CLOSE_TIMEOUT_SECONDS,
                )
            else:
                await invoke_stream_close_bounded(
                    close,
                    timeout=CHARACTER_STREAM_CLOSE_TIMEOUT_SECONDS,
                )
        except asyncio.CancelledError:
            current_task = asyncio.current_task()
            if current_task is not None and current_task.cancelling():
                raise
            logger.debug("Character provider child cleanup cancelled")
        except Exception as exc:  # noqa: BLE001 - cleanup must remain fail-safe
            logger.debug(
                "Character provider stream cleanup failed error_type={}",
                type(exc).__name__,
            )


def _build_character_stream_cleanup(
    *,
    runtime: ProviderCredentialRuntime,
    credentials: Any,
    source: Any,
    resource_holder: dict[str, Any],
    success_state: dict[str, bool],
    cleanup_claimed: threading.Event | None = None,
):
    """Return idempotent stream cleanup with strict resource ordering."""
    lock = asyncio.Lock()
    cleanup_done = False

    async def cleanup_once() -> None:
        nonlocal cleanup_done
        async with lock:
            if cleanup_done:
                return
            try:
                if success_state.get("successful"):
                    try:
                        await runtime.mark_used(credentials)
                    except Exception as exc:  # noqa: BLE001 - usage tracking is best effort
                        logger.debug(
                            "Character credential usage tracking failed error_type={}",
                            type(exc).__name__,
                        )
            finally:
                try:
                    await _close_character_provider_stream(
                        source,
                        resource_holder,
                        owned_cleanup=True,
                    )
                finally:
                    await runtime.close()
                    cleanup_done = True

    async def cleanup(*, after_release: bool = False) -> None:
        if (
            cleanup_claimed is not None
            and cleanup_claimed.is_set()
            and not after_release
        ):
            return
        if after_release:
            await await_owned_worker(cleanup_once())
            return
        try:
            await await_bounded_owned_operation(
                cleanup_once(),
                timeout_seconds=CHARACTER_STREAM_CLOSE_TIMEOUT_SECONDS,
                timeout_message="character-stream-close timed out",
                on_abandoned=lambda: None,
                cleanup_claimed=cleanup_claimed,
            )
        except TimeoutError:
            logger.debug("Character provider stream cleanup exceeded its deadline")
        except StreamTaskCapacityError:
            logger.warning(
                "Character cleanup task capacity exhausted; draining inline"
            )
            await await_owned_worker(cleanup_once())

    return cleanup


# Preserve the legacy patch point used by greeting tests without routing selection
# through the insecure stdlib PRNG.
_greeting_random = SimpleNamespace(choice=secrets.choice)
random = _greeting_random


@lru_cache(maxsize=1)
def _config_default_llm_provider() -> str | None:
    """Read default provider from config sections used by chat endpoints."""
    cfg = _config.load_and_log_configs()
    if not isinstance(cfg, dict):
        return None

    def _extract(section: str) -> str | None:
        section_data = cfg.get(section)
        if not isinstance(section_data, dict):
            return None
        default_api = section_data.get("default_api")
        if not isinstance(default_api, str):
            return None
        value = default_api.strip()
        return value or None

    return _extract("llm_api_settings") or _extract("API")


def _get_default_provider() -> str:
    """Resolve default provider: config, then env, then test fallback, then get_default_provider()."""
    cfg_default = _config_default_llm_provider()
    if cfg_default:
        return cfg_default

    env_default = os.getenv("DEFAULT_LLM_PROVIDER")
    if isinstance(env_default, str) and env_default.strip():
        return env_default.strip()

    if is_test_context():
        return "local-llm"

    return get_default_provider()


def _should_enforce_char_chat_strict_model_selection() -> bool:
    """Return whether explicit model/provider requests should be strictly enforced."""
    raw = os.getenv("CHAT_ENFORCE_STRICT_MODEL_SELECTION")
    if raw is not None:
        return is_truthy(raw)
    return not is_test_context()


def _safe_replace_placeholders(value: Any, char_name: str, user_name: str) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    if not text:
        return ""
    try:
        return replace_placeholders(text, char_name, user_name)
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Placeholder replacement failed: {}", exc)
        return text


def _chat_sync_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, SyncServerOriginIdempotencyConflictError):
        envelope = exc.envelope
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": "sync_server_origin_idempotency_conflict",
                "message": "The idempotency key was already used for a different chat change.",
                "server_cursor": envelope.server_cursor,
                "apply_status": envelope.apply_status,
            },
        )
    if isinstance(exc, SyncServerOriginMaterializationError):
        envelope = exc.envelope
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "sync_server_origin_materialization_failed",
                "message": "Sync accepted the server-origin chat change but projection apply failed.",
                "server_cursor": envelope.server_cursor,
                "apply_status": envelope.apply_status,
                "apply_error_code": envelope.apply_error_code,
                "apply_error_message": envelope.apply_error_message,
            },
        )
    if isinstance(exc, SyncServerOriginMutationNotSupportedError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "error_code": exc.error_code,
                "message": str(exc),
                "dataset_id": exc.dataset.dataset_id,
                "domain": exc.domain,
            },
        )
    if isinstance(exc, SyncStoreError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "sync_server_origin_append_failed",
                "message": "Sync could not record the server-origin chat change.",
            },
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail={
            "error_code": "sync_server_origin_failed",
            "message": "Sync failed while recording the server-origin chat change.",
        },
    )


def _active_chat_sync_service(
    current_user: User,
    scope: ConversationScopeParams,
) -> SyncV2Service | None:
    if scope.scope_type == "workspace":
        return None
    return get_active_server_origin_sync_service_for_user(str(current_user.id))


def _chat_completion_persist_sync_unsupported_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={
            "error_code": "sync_v2_chat_completion_persist_not_supported",
            "message": "Sync v2 M1 does not support persisting chat completion flows through this endpoint.",
        },
    )


def _chat_restore_sync_unsupported_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={
            "error_code": "sync_v2_chat_restore_not_supported",
            "message": "Sync v2 M1 does not support restoring chat conversations through this endpoint.",
        },
    )


def _chat_hard_delete_sync_unsupported_error() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={
            "error_code": "sync_v2_chat_hard_delete_not_supported",
            "message": "Sync v2 M1 does not support permanently deleting chat conversations through this endpoint.",
        },
    )


def _extract_character_latest_user_turn_text(
    messages: list[dict[str, Any]],
    *,
    appended_user_message: str | None = None,
) -> str:
    """Return the latest user turn text for auto-routing decisions."""
    if isinstance(appended_user_message, str) and appended_user_message.strip():
        return appended_user_message.strip()

    for message in reversed(messages or []):
        if str(message.get("role") or "").strip().lower() != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            text_parts: list[str] = []
            for part in content:
                if not isinstance(part, Mapping):
                    continue
                if str(part.get("type") or "").strip().lower() != "text":
                    continue
                text = str(part.get("text") or "").strip()
                if text:
                    text_parts.append(text)
            if text_parts:
                return "\n".join(text_parts)
    return ""


def _character_request_uses_vision_input(messages: list[dict[str, Any]]) -> bool:
    """Return True when the completion payload includes image parts."""
    for message in messages or []:
        content = message.get("content")
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            if str(part.get("type") or "").strip().lower() == "image_url":
                return True
    return False


def _extract_character_routing_requested_capabilities(
    *,
    body: CharacterChatCompletionV2Request,
    formatted_messages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Derive hard routing capability filters from a character-chat request."""
    return {
        "tools": bool(body.tools),
        "vision": _character_request_uses_vision_input(formatted_messages),
        "json_mode": False,
        "reasoning": False,
    }


def _extract_semantic_character_router_choice(result: Any) -> dict[str, str] | None:
    """Return a route only when no normal or in-band provider error is present."""
    if normalize_provider_stream_error(result) is not None:
        return None

    text_candidates: list[str] = []
    if isinstance(result, (bytes, bytearray)):
        text_candidates.append(result.decode("utf-8", errors="replace"))
    elif isinstance(result, str):
        text_candidates.append(result)
    elif isinstance(result, Mapping):
        choices = result.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, Mapping):
                    continue
                message = choice.get("message")
                if isinstance(message, Mapping):
                    content = message.get("content")
                    if isinstance(content, str):
                        text_candidates.append(content)
                    elif isinstance(content, list):
                        text_candidates.extend(
                            str(part.get("text"))
                            for part in content
                            if isinstance(part, Mapping)
                            and isinstance(part.get("text"), str)
                        )
                if isinstance(choice.get("text"), str):
                    text_candidates.append(str(choice["text"]))
        for field in ("content", "output_text"):
            value = result.get(field)
            if isinstance(value, str):
                text_candidates.append(value)
            elif isinstance(value, list):
                text_candidates.extend(
                    str(part.get("text"))
                    for part in value
                    if isinstance(part, Mapping)
                    and isinstance(part.get("text"), str)
                )

    if any(
        text.lstrip().lower().startswith("error:")
        or normalize_provider_stream_error(text) is not None
        for text in text_candidates
    ):
        return None
    return extract_router_choice(result)


async def _select_auto_character_llm_router_choice(
    *,
    router_request: RouterRequest,
    policy: RoutingPolicy,
    candidates: list[dict[str, Any]],
    provider_listing: dict[str, Any],
    current_user: User | None,
    credential_runtime: ProviderCredentialRuntime | None = None,
) -> tuple[dict[str, str] | None, dict[str, Any]]:
    """Select a concrete router-model choice for character-chat auto routing."""

    user_id_int: Optional[int] = None
    if hasattr(current_user, "id_int"):
        user_id_int = current_user.id_int
    elif hasattr(current_user, "id"):
        with contextlib.suppress(TypeError, ValueError):
            user_id_int = int(current_user.id)

    owns_credential_runtime = credential_runtime is None
    if credential_runtime is None:
        credential_runtime = ProviderCredentialRuntime(
            user_id=user_id_int,
            team_ids=None,
            org_ids=None,
            trusted_base_url_override=False,
            override_snapshot_resolver=capture_provider_override_call_snapshot,
        )
    router_credential_source: Optional[str] = None  # whose key the router call used, for its usage row

    async def _execute_router_call(router_model, router_messages):
        nonlocal router_credential_source
        provider_credentials = await credential_runtime.resolve(
            router_model.provider,
            model=router_model.model,
        )
        router_credential_source = getattr(provider_credentials, "credential_source", None)

        async def _mark_late_router_choice(result: Any) -> None:
            if _extract_semantic_character_router_choice(result) is not None:
                await credential_runtime.mark_used(provider_credentials)

        with llm_call_context(records_itself=True):
            result = await await_owned_worker(
                _chat_service.perform_chat_api_call_async(
                    api_endpoint=router_model.provider,
                    messages_payload=router_messages,
                    api_key=provider_credentials.api_key,
                    model=router_model.model,
                    max_tokens=64,
                    streaming=False,
                    llm_surface="character.router",
                    user_identifier=str(getattr(current_user, "id", "auto-router")),
                    app_config=provider_credentials.app_config,
                    credentials_resolved=provider_credentials.credentials_resolved,
                    **{
                        PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials,
                    },
                ),
                on_cancel_result=_mark_late_router_choice,
            )
        if _extract_semantic_character_router_choice(result) is None:
            raise sanitized_provider_stream_exception(result)
        await await_owned_worker(credential_runtime.mark_used(provider_credentials))
        return result

    async def _log_router_usage(router_model, usage, latency_ms):
        try:
            await _routing.log_model_router_usage(
                context=RoutingUsageContext(
                    surface="character_chat",
                    endpoint="POST:/api/v1/chats/{chat_id}/complete-v2",
                    user_id=user_id_int,
                    conversation_id=router_request.scope,
                ),
                provider=router_model.provider,
                model=router_model.model,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                total_tokens=usage["total_tokens"],
                latency_ms=latency_ms,
                estimated=usage["total_tokens"] == 0,
                credential_source=router_credential_source,
            )
        except asyncio.CancelledError:
            raise
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Auto character-chat router usage logging skipped error_type={}",
                type(exc).__name__,
            )

    try:
        try:
            return await _routing.select_llm_router_choice(
                router_request=router_request,
                policy=policy,
                candidates=candidates,
                provider_listing=provider_listing,
                execute_router_call=_execute_router_call,
                log_router_usage=_log_router_usage,
            )
        except asyncio.CancelledError:
            raise
        except LLMPolicyRefusal:
            raise  # a moderation block of the router prompt: the caller's 400, not "router failed"
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Auto character-chat LLM router call failed error_type={}",
                type(exc).__name__,
            )
            return None, {"error": type(exc).__name__}
    finally:
        if owns_credential_runtime:
            await await_owned_worker(credential_runtime.close())


async def _resolve_auto_character_chat_routing_decision(
    *,
    chat_id: str,
    body: CharacterChatCompletionV2Request,
    raw_provider: str | None,
    formatted_messages: list[dict[str, Any]],
    sticky_store: InMemoryRoutingDecisionStore,
    current_user: User | None,
    credential_runtime: ProviderCredentialRuntime,
) -> tuple[RoutingDecision | None, dict[str, Any]]:
    """Resolve `model='auto'` into a canonical provider/model pair for character chat."""
    provider_overrides = get_llm_provider_overrides_snapshot()
    provider_listing = apply_llm_provider_overrides_to_listing(
        await asyncio.to_thread(get_configured_providers),
        overrides=provider_overrides,
    )
    default_provider = str(
        provider_listing.get("default_provider") or _get_default_provider()
    ).strip().lower() or _get_default_provider()
    return await _auto_select.select_auto_route(
        surface="character_chat",
        request_model=str(body.model or ""),
        explicit_provider=raw_provider,
        routing_override=body.routing,
        provider_listing=provider_listing,
        server_default_provider=default_provider,
        priority_resolver=partial(
            get_override_model_priority,
            overrides=provider_overrides,
        ),
        requested_capabilities=_extract_character_routing_requested_capabilities(
            body=body,
            formatted_messages=formatted_messages,
        ),
        latest_user_turn=_extract_character_latest_user_turn_text(
            formatted_messages,
            appended_user_message=body.append_user_message,
        ),
        scope=chat_id,
        routing_context={
            "stream": bool(body.stream),
            "include_character_context": bool(body.include_character_context),
            "directed_character_id": body.directed_character_id,
        },
        sticky_store=sticky_store,
        select_choice=partial(
            _select_auto_character_llm_router_choice,
            current_user=current_user,
            credential_runtime=credential_runtime,
        ),
        route_model_fn=route_model,
    )


def _validate_and_truncate_tool_calls(tool_calls: Any) -> Optional[list]:
    """
    Validate and truncate tool_calls to prevent unbounded storage.

    Args:
        tool_calls: Tool calls data from LLM response

    Returns:
        Validated and potentially truncated tool_calls, or None if invalid
    """
    if tool_calls is None:
        return None

    if not isinstance(tool_calls, list):
        logger.warning("tool_calls is not a list, discarding")
        return None

    # Limit number of tool calls
    if len(tool_calls) > MAX_TOOL_CALLS_COUNT:
        logger.warning(f"Truncating tool_calls from {len(tool_calls)} to {MAX_TOOL_CALLS_COUNT}")
        tool_calls = tool_calls[:MAX_TOOL_CALLS_COUNT]

    # Check total serialized size
    try:
        serialized = json.dumps(tool_calls)
        if len(serialized) > MAX_TOOL_CALLS_SIZE:
            logger.warning(f"tool_calls exceeds size limit ({len(serialized)} > {MAX_TOOL_CALLS_SIZE}), truncating")
            # Progressively remove tool calls until within size limit
            while tool_calls and len(serialized) > MAX_TOOL_CALLS_SIZE:
                tool_calls = tool_calls[:-1]
                serialized = json.dumps(tool_calls)
            if not tool_calls:
                return None
    except (TypeError, ValueError) as e:
        logger.warning(f"tool_calls not JSON serializable: {e}")
        return None

    return tool_calls


def _validate_character_answer(assistant_text: str, assistant_tool_calls: Any) -> Optional[list]:
    """Reject empty provider answers before any conversation writes."""
    validated_tool_calls = (
        _validate_and_truncate_tool_calls(assistant_tool_calls)
        if assistant_tool_calls
        else None
    )
    has_usable_tool_call = any(
        isinstance(call, dict)
        and isinstance(call.get("function"), dict)
        and isinstance(call["function"].get("name"), str)
        and call["function"]["name"].strip()
        for call in validated_tool_calls or []
    )
    if not assistant_text.strip() and not has_usable_tool_call:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "error_code": "empty_provider_response",
                "message": "The provider returned no usable answer. No new messages were saved; please retry.",
            },
        )
    return validated_tool_calls


def _build_stream_persist_fingerprint(
    chat_id: str,
    assistant_content: str,
    user_message_id: str | None,
    speaker_character_id: int | None,
    ranking: int | None,
) -> str:
    """Build a deterministic fingerprint for streamed persist retries."""
    payload = {
        "chat_id": chat_id,
        "assistant_content": assistant_content.strip(),
        "user_message_id": user_message_id,
        "speaker_character_id": speaker_character_id,
        "ranking": ranking,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _load_existing_stream_persist_message_by_id(
    db: CharactersRAGDB,
    chat_id: str,
    assistant_message_id: str,
    *,
    assistant_content: str,
    parent_message_id: str | None,
    speaker_name: str,
    persist_fingerprint: str | None = None,
    ranking: int | None = None,
    speaker_character_id: int | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Return an existing persisted assistant message by stable message id."""
    message = db.get_message_by_id(assistant_message_id)
    if not message:
        return None
    if str(message.get("conversation_id") or "").strip() != str(chat_id).strip():
        raise ConflictError("assistant_message_id already exists in another conversation")
    if message.get("deleted"):
        raise ConflictError("assistant_message_id references a deleted message")
    existing_sender = str(message.get("sender") or "").strip()
    if existing_sender and existing_sender != speaker_name:
        raise ConflictError("assistant_message_id already exists for a different speaker")
    existing_content = str(message.get("content") or "")
    if persist_fingerprint is not None:
        # Fallback fingerprints normalize surrounding whitespace. Explicit IDs
        # retain their existing exact-content and ranking-independent contract.
        existing_content = existing_content.strip()
        assistant_content = assistant_content.strip()
        if message.get("ranking") != ranking:
            raise ConflictError("assistant_message_id already exists for a different ranking")
    if existing_content != assistant_content:
        raise ConflictError("assistant_message_id already exists for different content")
    existing_parent_message_id = str(message.get("parent_message_id") or "").strip() or None
    expected_parent_message_id = str(parent_message_id or "").strip() or None
    if existing_parent_message_id != expected_parent_message_id:
        raise ConflictError("assistant_message_id already exists for a different parent message")
    metadata = db.get_message_metadata(assistant_message_id) or {}
    extra = metadata.get("extra") or {}
    if persist_fingerprint is not None:
        if extra.get("stream_persist_fingerprint", persist_fingerprint) != persist_fingerprint:
            raise ConflictError("assistant_message_id already exists for a different turn")
        if extra.get("speaker_character_id", speaker_character_id) != speaker_character_id:
            raise ConflictError("assistant_message_id already exists for a different speaker")
    return assistant_message_id, extra


def _find_existing_stream_persist_message(
    db: CharactersRAGDB,
    chat_id: str,
    fingerprint: str,
    *,
    parent_message_id: str,
) -> tuple[str, dict[str, Any]] | None:
    """Find a legacy random-ID reply regardless of newer conversation history."""
    candidate_messages = [
        message
        for message in db.message_store.get_messages_for_conversation_by_parent_ids(
            chat_id, [parent_message_id], order_by_timestamp="DESC"
        )
        if not message.get("deleted") and message.get("sender") != "user"
    ]
    if not candidate_messages:
        return None

    message_ids = [str(message["id"]) for message in candidate_messages]
    load_metadata_map = getattr(db, "get_message_metadata_map", None)
    metadata_by_message_id = (
        load_metadata_map(message_ids)
        if callable(load_metadata_map)
        else {}
    ) or {}

    for message in candidate_messages:
        message_id = str(message["id"])
        metadata = metadata_by_message_id.get(message_id)
        if metadata is None:
            metadata = db.get_message_metadata(message_id) or {}
        extra = metadata.get("extra") or {}
        if extra.get("stream_persist_fingerprint") == fingerprint:
            return message_id, extra
    return None


def _build_persist_validation_degraded_detail(assistant_message_id: str) -> dict[str, Any]:
    """Build the structured 503 detail used when persistence succeeds but validation degrades."""
    return {
        "code": "persist_validation_degraded",
        "saved": True,
        "assistant_message_id": assistant_message_id,
    }


def _optional_int_metadata(value: Any) -> int | None:
    """Return an integer metadata value when the stored field is numeric."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_text_metadata(value: Any) -> str | None:
    """Return a stripped text metadata value or None when the field is empty."""
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def _read_visual_identity_value(source: Any, *field_names: str) -> Any:
    if source is None:
        return None
    if isinstance(source, Mapping):
        for field_name in field_names:
            if field_name in source:
                return source[field_name]
        return None
    for field_name in field_names:
        if hasattr(source, field_name):
            return getattr(source, field_name)
    return None


def _visual_identity_metadata_extra(visual_identity: Any | None) -> dict[str, Any]:
    """Normalize resolved visual identity data into persisted scalar metadata fields."""
    if visual_identity is None:
        return {}

    metadata: dict[str, Any] = {}
    actor_kind = _optional_text_metadata(
        _read_visual_identity_value(visual_identity, "visual_actor_kind", "actor_kind")
    )
    if actor_kind:
        metadata["visual_actor_kind"] = actor_kind

    actor_id = _read_visual_identity_value(visual_identity, "visual_actor_id", "actor_id")
    if isinstance(actor_id, bool):
        actor_id = None
    if isinstance(actor_id, int):
        metadata["visual_actor_id"] = actor_id
    elif isinstance(actor_id, str) and actor_id.strip():
        metadata["visual_actor_id"] = actor_id.strip()

    for output_key, source_key in (
        ("visual_pack_id", "pack_id"),
        ("visual_pack_version_id", "pack_version_id"),
        ("visual_asset_id", "asset_id"),
    ):
        value = _optional_int_metadata(
            _read_visual_identity_value(visual_identity, output_key, source_key)
        )
        if value is not None:
            metadata[output_key] = value

    for output_key, source_key in (
        ("visual_expression_key", "expression_key"),
        ("visual_fallback_reason", "fallback_reason"),
    ):
        text_value = _optional_text_metadata(
            _read_visual_identity_value(visual_identity, output_key, source_key)
        )
        if text_value is not None:
            metadata[output_key] = text_value

    return metadata


def _current_user_id_int_or_none(current_user: User) -> int | None:
    user_id = getattr(current_user, "id_int", None)
    if user_id is not None:
        return int(user_id)
    with contextlib.suppress(TypeError, ValueError):
        return int(getattr(current_user, "id", ""))
    return None


def resolve_character_visual_identity(
    *,
    db: CharactersRAGDB,
    owner_user_id: int,
    actor_id: int | None,
    mood_label: str | None,
) -> dict[str, Any] | None:
    """Resolve visual identity metadata for a character chat assistant turn."""
    if actor_id is None:
        return None
    service = VisualIdentityService(db, owner_user_id=owner_user_id)
    resolved = service.resolve_expression_asset(
        actor_kind="character",
        actor_id=actor_id,
        requested_expression_key="",
        mood_expression_key=mood_label,
    )
    if (
        resolved.fallback_reason == "placeholder"
        or (
            resolved.pack_id is None
            and resolved.asset_id is None
            and resolved.expression_key is None
        )
    ):
        return None
    metadata = _visual_identity_metadata_extra(resolved)
    return metadata or None


def _safe_resolve_character_visual_identity(
    *,
    db: CharactersRAGDB,
    current_user: User,
    actor_id: int | None,
    mood_label: str | None,
) -> dict[str, Any] | None:
    owner_user_id = _current_user_id_int_or_none(current_user)
    if owner_user_id is None or actor_id is None:
        return None
    try:
        return resolve_character_visual_identity(
            db=db,
            owner_user_id=owner_user_id,
            actor_id=actor_id,
            mood_label=mood_label,
        )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Non-fatal: failed to resolve character visual identity for actor_id={}: {}",
            actor_id,
            exc,
        )
        return None


def _build_stream_persist_metadata_extra(
    *,
    speaker_character_id: int | None,
    speaker_character_name: str,
    turn_taking_mode: str,
    validation_degraded: bool,
    persist_fingerprint: str | None,
    mood_label: str | None,
    mood_confidence: float | None,
    mood_topic: str | None,
    emote_events: list[CharacterEmoteEvent] | None = None,
    usage: dict[str, Any] | None,
    visual_identity: Any | None = None,
) -> dict[str, Any]:
    metadata_extra: dict[str, Any] = {
        "speaker_character_id": speaker_character_id,
        "speaker_character_name": speaker_character_name,
        "turn_taking_mode": turn_taking_mode,
        "persist_validation_degraded": validation_degraded,
    }
    if persist_fingerprint:
        metadata_extra["stream_persist_fingerprint"] = persist_fingerprint
    if emote_events:
        metadata_extra["mood_label"] = emote_events[-1].state
        metadata_extra["emote_events"] = [event.model_dump() for event in emote_events]
    else:
        if isinstance(mood_label, str):
            trimmed_label = mood_label.strip()
            if trimmed_label:
                metadata_extra["mood_label"] = trimmed_label
        if mood_confidence is not None:
            metadata_extra["mood_confidence"] = float(mood_confidence)
        if isinstance(mood_topic, str):
            trimmed_topic = mood_topic.strip()
            if trimmed_topic:
                metadata_extra["mood_topic"] = trimmed_topic
    if usage is not None:
        metadata_extra["usage"] = usage
    metadata_extra.update(_visual_identity_metadata_extra(visual_identity))
    return metadata_extra


def _validate_stream_persist_usage(usage: Any) -> dict[str, int] | None:
    """Validate and normalize persisted usage metadata."""
    if usage is None:
        return None
    if not isinstance(usage, Mapping):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid usage. Expected object",
        )

    normalized: dict[str, int] = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
    ):
        value = usage.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid usage.{key}. Expected non-negative integer",
            )
        normalized[key] = value

    encoded = json.dumps(normalized, sort_keys=True).encode("utf-8")
    if len(encoded) > MAX_STREAM_PERSIST_USAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"usage exceeds {MAX_STREAM_PERSIST_USAGE_BYTES} bytes",
        )
    return normalized or None


def _try_store_stream_persist_metadata(
    db: CharactersRAGDB,
    *,
    assistant_message_id: str,
    tool_calls: Any,
    metadata_extra: dict[str, Any],
) -> None:
    try:
        validated_tool_calls = _validate_and_truncate_tool_calls(tool_calls)
        stored = db.add_message_metadata(
            assistant_message_id,
            tool_calls=validated_tool_calls,
            extra=metadata_extra,
        )
        if not stored:
            logger.debug(
                "Non-fatal: failed to persist metadata for message {}",
                assistant_message_id,
            )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Non-fatal: failed to persist metadata for message {}: {}",
            assistant_message_id,
            exc,
        )


def _update_chat_rating_after_stream_persist(
    db: CharactersRAGDB,
    *,
    chat_id: str,
    chat_rating: int | float | None,
) -> None:
    if chat_rating is None:
        return
    try:
        conv_for_update = db.get_conversation_by_id(chat_id)
        if conv_for_update:
            db.update_conversation(
                chat_id,
                {"rating": chat_rating},
                conv_for_update.get('version', 1),
            )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Failed to update chat rating for chat_id={} rating={} error={}",
            chat_id,
            chat_rating,
            exc,
            exc_info=True,
        )


def _apply_stream_persist_side_effects(
    db: CharactersRAGDB,
    *,
    chat_id: str,
    assistant_message_id: str,
    tool_calls: Any,
    metadata_extra: dict[str, Any],
    chat_rating: int | float | None,
) -> None:
    _try_store_stream_persist_metadata(
        db,
        assistant_message_id=assistant_message_id,
        tool_calls=tool_calls,
        metadata_extra=metadata_extra,
    )
    _update_chat_rating_after_stream_persist(
        db,
        chat_id=chat_id,
        chat_rating=chat_rating,
    )


# Legacy local SSE helpers removed — unified streams handle normalization


def _verify_chat_ownership(
    conversation: Optional[dict[str, Any]],
    user_id: Any,
    chat_id: str,
    scope: ConversationScopeParams | None = None,
) -> dict[str, Any]:
    """Verify that the user owns the chat session.

    Args:
        conversation: The conversation dict from database (may be None)
        user_id: The current user's ID
        chat_id: The chat session ID (for error messages)

    Raises:
        HTTPException: 404 if conversation not found, 403 if not owner
    """
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {chat_id} not found"
        )

    # Normalize both IDs to strings and strip whitespace for consistent comparison
    # This handles cases where client_id might have different formatting
    stored_client_id = str(conversation.get('client_id', '')).strip()
    request_user_id = str(user_id).strip()

    if stored_client_id != request_user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this chat session"
        )
    expected_scope = scope or ConversationScopeParams()
    conversation_scope = conversation.get("scope_type") or "global"
    conversation_workspace_id = conversation.get("workspace_id")
    if conversation_scope != expected_scope.scope_type:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {chat_id} not found",
        )
    if (
        expected_scope.scope_type == "workspace"
        and conversation_workspace_id != expected_scope.workspace_id
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session {chat_id} not found",
        )
    return conversation


def _resolve_chat_scope(
    scope_type: Literal["global", "workspace"] | None,
    workspace_id: str | None,
) -> ConversationScopeParams:
    try:
        return ConversationScopeParams(
            scope_type=scope_type or "global",
            workspace_id=workspace_id,
        )
    except ValidationError as exc:
        detail = exc.errors()[0].get("msg") if exc.errors() else str(exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=detail,
        ) from exc


router = APIRouter()


def _get_research_service() -> ResearchService:
    """Return the default deep research service for chat-linked status reads."""
    return ResearchService(research_db_path=None, outputs_dir=None, job_manager=None)


# Simple per-chat throttle used for legacy /complete endpoint in tests (TEST_MODE only)
# Bounded to prevent unbounded memory growth - uses constants from Character_Chat.constants
class _BoundedThrottleCache:
    """Bounded cache for throttle windows with automatic stale entry cleanup.

    Concurrency-safe implementation using asyncio.Lock for async context protection.
    """

    def __init__(self):
        self._data: dict[str, deque] = {}
        self._last_access: dict[str, float] = {}
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop: Optional[asyncio.AbstractEventLoop] = None

    async def get(self, key: str) -> deque:
        """Concurrency-safe access to throttle window for a given key."""
        current_loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not current_loop:
            self._lock = asyncio.Lock()
            self._lock_loop = current_loop
        async with self._lock:
            now = time.time()
            # Cleanup if too many keys
            if len(self._data) > THROTTLE_CACHE_MAX_KEYS:
                self._cleanup(now)
            # Create or get entry
            if key not in self._data:
                self._data[key] = deque(maxlen=THROTTLE_WINDOW_SIZE)
            self._last_access[key] = now
            return self._data[key]

    async def check_and_record(self, key: str, max_hits: int, window_seconds: float) -> bool:
        """Atomically enforce windowed limit and record a hit if allowed."""
        current_loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not current_loop:
            self._lock = asyncio.Lock()
            self._lock_loop = current_loop
        async with self._lock:
            now = time.time()
            if len(self._data) > THROTTLE_CACHE_MAX_KEYS:
                self._cleanup(now)
            window = self._data.get(key)
            if window is None:
                window = deque(maxlen=THROTTLE_WINDOW_SIZE)
                self._data[key] = window
            while window and (now - window[0]) > window_seconds:
                window.popleft()
            if len(window) >= max_hits:
                self._last_access[key] = now
                return False
            window.append(now)
            self._last_access[key] = now
            return True

    def _cleanup(self, now: float) -> None:
        """Remove entries not accessed recently."""
        stale_keys = [
            k for k, last in self._last_access.items()
            if (now - last) > THROTTLE_STALE_SECONDS
        ]
        for k in stale_keys:
            self._data.pop(k, None)
            self._last_access.pop(k, None)
        # If still over limit, evict oldest-accessed entries.
        if len(self._data) > THROTTLE_CACHE_MAX_KEYS:
            sorted_by_access = sorted(self._last_access.items(), key=lambda item: item[1])
            excess = len(self._data) - THROTTLE_CACHE_MAX_KEYS
            for k, _ in sorted_by_access[:excess]:
                self._data.pop(k, None)
                self._last_access.pop(k, None)


_complete_windows = _BoundedThrottleCache()

_MAX_DEEP_RESEARCH_ATTACHMENT_CLAIMS = 5
_MAX_DEEP_RESEARCH_ATTACHMENT_UNRESOLVED_QUESTIONS = 5
_MAX_DEEP_RESEARCH_ATTACHMENT_HISTORY = 3
_DEEP_RESEARCH_ATTACHMENT_ALLOWED_KEYS = {
    "run_id",
    "query",
    "question",
    "outline",
    "key_claims",
    "unresolved_questions",
    "verification_summary",
    "source_trust_summary",
    "research_url",
    "attached_at",
    "updatedAt",
}


def reset_complete_windows() -> None:
    """Reset legacy /complete throttle cache (useful in tests)."""
    global _complete_windows
    _complete_windows = _BoundedThrottleCache()


# ========================================================================
# Helper Functions
# ========================================================================


def _conversation_list_item_fields(
    conv_data: dict[str, Any],
    *,
    db: CharactersRAGDB,
    user_id: str,
    workspace_visibility_cache: dict[str, bool] | None = None,
    settings: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build fields shared by list and detail conversation responses."""
    character_id = conv_data.get('character_id')
    assistant_kind = conv_data.get('assistant_kind')
    assistant_id = conv_data.get('assistant_id')
    if assistant_id is None and assistant_kind == "character" and character_id is not None:
        assistant_id = str(character_id)
    return {
        "id": conv_data.get('id', ''),
        "assistant_startup": project_assistant_startup(
            db, raw=conv_data.get("assistant_startup_json"), user_id=user_id,
            workspace_visibility_cache=workspace_visibility_cache,
        ),
        "scope_type": conv_data.get("scope_type") or "global",
        "workspace_id": conv_data.get("workspace_id"),
        "character_id": character_id,
        "character_name": conv_data.get('character_name'),
        "assistant_kind": assistant_kind,
        "assistant_id": assistant_id,
        "assistant_name": conv_data.get('assistant_name'),
        "persona_memory_mode": conv_data.get('persona_memory_mode'),
        "title": conv_data.get('title'),
        "rating": conv_data.get('rating'),
        "state": conv_data.get('state', 'in-progress'),
        "topic_label": conv_data.get('topic_label'),
        "cluster_id": conv_data.get('cluster_id'),
        "source": conv_data.get('source'),
        "external_ref": conv_data.get('external_ref'),
        "created_at": conv_data.get('created_at', datetime.now(timezone.utc)),
        "last_modified": conv_data.get('last_modified', datetime.now(timezone.utc)),
        "version": conv_data.get('version', 1),
        "parent_conversation_id": conv_data.get('parent_conversation_id'),
        "root_id": conv_data.get('root_id'),
        "forked_from_message_id": conv_data.get('forked_from_message_id'),
        "settings": settings,
        "message_count": conv_data.get('message_count', 0),
    }


def _convert_db_conversation_to_response(
    conv_data: dict[str, Any],
    *,
    db: CharactersRAGDB,
    user_id: str,
    settings: Optional[dict[str, Any]] = None,
    resume_state: Optional[dict[str, Any]] = None,
    include_document_record: bool = False,
) -> ChatSessionResponse:
    """Convert database conversation to detail response model."""
    state = resume_state or {}
    snapshot = state.get("behavior_snapshot") or {"status": "missing"}
    tail = state.get("tail") or {"message_id": None, "message_version": None}
    detail_fields = _conversation_list_item_fields(conv_data, db=db, user_id=user_id, settings=settings)
    detail_fields["message_count"] = state.get(
        "message_count",
        conv_data.get('message_count', 0),
    )
    participants = ((state.get("materialized_settings") or {}).get("values") or {}).get(
        "participants", (snapshot.get("payload") or {}).get("participants")
    )
    if snapshot.get("status") == "valid" and isinstance(participants, list) and len(participants) == 1:
        name = participants[0]["identity"]["name"]
        detail_fields["character_name"] = name
        detail_fields["assistant_name"] = name
    effective = state.get("effective_completion")
    return ChatSessionResponse(
        **detail_fields,
        document_chat_record=db.conversation_store.document_chat_record(conv_data) if include_document_record else None,
        resume_completion=(
            {"provider": effective["provider"], "model": effective["model"]}
            if state.get("resume_eligible") is True and isinstance(effective, dict)
            else None
        ),
        behavior_snapshot={
            "status": snapshot.get("status", "missing"),
            "schema_version": snapshot.get("schema_version"),
            "digest": snapshot.get("digest"),
        },
        resume_eligible=bool(state.get("resume_eligible", False)),
        resume_ineligible_reason=state.get(
            "resume_ineligible_reason", "behavior_snapshot_missing"
        ),
        settings_version=state.get("settings_version"),
        history_version=state.get("history_version"),
        tail=tail,
    )


def _convert_db_conversation_to_list_item(
    conv_data: dict[str, Any],
    *,
    db: CharactersRAGDB,
    user_id: str,
    workspace_visibility_cache: dict[str, bool] | None = None,
    settings: Optional[dict[str, Any]] = None,
) -> ChatSessionListItem:
    """Convert a conversation without materializing detail-only resume authority."""
    return ChatSessionListItem(**_conversation_list_item_fields(
        conv_data, db=db, user_id=user_id, settings=settings,
        workspace_visibility_cache=workspace_visibility_cache,
    ))


def _assistant_display_name(record: Mapping[str, Any] | None) -> str | None:
    """Return a normalized display name from an assistant identity row."""
    if not isinstance(record, Mapping):
        return None
    name = record.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


def _conversation_character_lookup_id(conv_data: Mapping[str, Any]) -> int | None:
    """Return the character card ID used to label a character-backed conversation."""
    character_id = conv_data.get("character_id")
    assistant_kind = conv_data.get("assistant_kind") or (
        "character" if character_id is not None else None
    )
    if assistant_kind != "character" and character_id is None:
        return None

    raw_character_id = character_id if character_id is not None else conv_data.get("assistant_id")
    try:
        return int(raw_character_id)
    except (TypeError, ValueError):
        return None


def _conversation_persona_lookup_id(conv_data: Mapping[str, Any]) -> str | None:
    """Return the persona profile ID used to label a persona-backed conversation."""
    if conv_data.get("assistant_kind") != "persona":
        return None
    assistant_id = conv_data.get("assistant_id")
    if isinstance(assistant_id, str) and assistant_id.strip():
        return assistant_id.strip()
    return None


def _conversation_assistant_names(
    db: CharactersRAGDB,
    conv_data: Mapping[str, Any],
    user_id: str,
) -> tuple[str | None, str | None]:
    """Resolve display names for a conversation's assistant identity."""
    resolved_character_id = _conversation_character_lookup_id(conv_data)
    if resolved_character_id is not None:
        character = db.get_character_card_by_id(resolved_character_id)
        display_name = _assistant_display_name(character)
        if display_name is not None:
            return display_name, display_name
        return None, None

    persona_id = _conversation_persona_lookup_id(conv_data)
    if persona_id is not None:
        persona_profile = db.get_persona_profile(persona_id, user_id=user_id)
        display_name = _assistant_display_name(persona_profile)
        if display_name is not None:
            return None, display_name

    return None, None


def _conversation_assistant_name_lookups(
    db: CharactersRAGDB,
    conversations: list[Mapping[str, Any]],
    user_id: str,
) -> tuple[dict[int, str], dict[str, str]]:
    """Resolve assistant display names for a list of conversations in bulk."""
    character_ids: list[int] = []
    persona_ids: list[str] = []
    seen_character_ids: set[int] = set()
    seen_persona_ids: set[str] = set()

    for conv_data in conversations:
        character_id = _conversation_character_lookup_id(conv_data)
        if character_id is not None and character_id not in seen_character_ids:
            character_ids.append(character_id)
            seen_character_ids.add(character_id)
            continue

        persona_id = _conversation_persona_lookup_id(conv_data)
        if persona_id is not None and persona_id not in seen_persona_ids:
            persona_ids.append(persona_id)
            seen_persona_ids.add(persona_id)

    character_names: dict[int, str] = {}
    if character_ids:
        try:
            characters = db.get_character_cards_by_ids(character_ids)
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Failed to bulk resolve character display names: {}", exc)
            characters = {}
        for character_id, character in characters.items():
            display_name = _assistant_display_name(character)
            if display_name is not None:
                character_names[int(character_id)] = display_name

    persona_names: dict[str, str] = {}
    if persona_ids:
        try:
            persona_profiles = db.get_persona_profiles_by_ids(
                user_id=user_id,
                persona_ids=persona_ids,
            )
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Failed to bulk resolve persona display names: {}", exc)
            persona_profiles = {}
        for persona_id, persona_profile in persona_profiles.items():
            display_name = _assistant_display_name(persona_profile)
            if display_name is not None:
                persona_names[str(persona_id)] = display_name

    return character_names, persona_names


def _attach_conversation_assistant_names_from_lookups(
    conv_data: dict[str, Any],
    *,
    character_names: Mapping[int, str],
    persona_names: Mapping[str, str],
) -> dict[str, Any]:
    """Add pre-resolved assistant display names to a conversation response row."""
    character_id = _conversation_character_lookup_id(conv_data)
    if character_id is not None:
        character_name = character_names.get(character_id)
        if character_name is not None:
            conv_data["character_name"] = character_name
            conv_data["assistant_name"] = character_name
        return conv_data

    persona_id = _conversation_persona_lookup_id(conv_data)
    if persona_id is not None:
        assistant_name = persona_names.get(persona_id)
        if assistant_name is not None:
            conv_data["assistant_name"] = assistant_name
    return conv_data


def _attach_conversation_assistant_names(
    db: CharactersRAGDB,
    conv_data: dict[str, Any],
    user_id: str,
) -> dict[str, Any]:
    """Add best-effort assistant display names to a conversation response row."""
    try:
        character_name, assistant_name = _conversation_assistant_names(
            db,
            conv_data,
            user_id,
        )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Failed to resolve assistant display name for chat {}: {}",
            conv_data.get("id"),
            exc,
        )
        return conv_data

    if character_name is not None:
        conv_data["character_name"] = character_name
    if assistant_name is not None:
        conv_data["assistant_name"] = assistant_name
    return conv_data


def _convert_db_message_to_response(msg_data: dict[str, Any]) -> MessageResponse:
    """Convert database message to response model."""
    return MessageResponse(
        id=msg_data.get('id', ''),
        conversation_id=msg_data.get('conversation_id', ''),
        parent_message_id=msg_data.get('parent_message_id'),
        sender=msg_data.get('sender', ''),
        content=msg_data.get('content') or '',
        timestamp=msg_data.get('timestamp', datetime.now(timezone.utc)),
        ranking=msg_data.get('ranking'),
        has_image=bool(msg_data.get('image_data')),
        version=msg_data.get('version', 1)
    )


def _validate_chat_settings_payload(
    settings: dict[str, Any],
    *,
    owner_user_id: str | None = None,
    strip_invalid_deep_research: bool = False,
) -> dict[str, Any]:
    """Validate settings payload size, shape, and known enum fields."""
    try:
        settings = _chat_settings_validation.validate_chat_settings_storage(settings)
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

    try:
        validate_resumable_behavior_boole(settings)
    except InputError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    author_note = settings.get("authorNote")
    if isinstance(author_note, str) and len(author_note) > MAX_AUTHOR_NOTE_CHARS:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"authorNote exceeds {MAX_AUTHOR_NOTE_CHARS} characters"
        )

    known_enum_fields = {
        "greetingScope": {"chat", "character"},
        "presetScope": {"chat", "character"},
        "memoryScope": {"shared", "character", "both"},
    }
    for key, allowed_values in known_enum_fields.items():
        value = settings.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or value.strip().lower() not in allowed_values:
            allowed_display = ", ".join(sorted(allowed_values))
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {key}. Allowed values: {allowed_display}"
            )

    chat_preset_override = settings.get("chatPresetOverrideId")
    if chat_preset_override is not None and not isinstance(chat_preset_override, str):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid chatPresetOverrideId. Expected string or null",
        )

    schema_version = settings.get("schemaVersion")
    if schema_version is not None and (not isinstance(schema_version, int) or isinstance(schema_version, bool) or schema_version < 1):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid schemaVersion. Expected integer >= 1"
        )

    updated_at = settings.get("updatedAt")
    if updated_at is not None and _parse_iso_timestamp(updated_at) is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid updatedAt. Expected ISO timestamp string"
        )

    settings = _normalize_chat_settings_deep_research_fields(
        settings,
        owner_user_id=owner_user_id,
        strip_invalid_reference=strip_invalid_deep_research,
    )

    assistant_overlay = settings.get("assistantOverlay")
    if assistant_overlay is not None:
        try:
            validated_overlay = AssistantOverlaySettings.model_validate(
                assistant_overlay
            )
        except ValidationError as exc:
            errors = exc.errors()
            if any(error.get("type") == "model_type" for error in errors):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Invalid assistantOverlay. Expected object or null",
                ) from exc

            unknown_keys = sorted(
                str(error["loc"][0])
                for error in errors
                if error.get("type") == "extra_forbidden" and error.get("loc")
            )
            if unknown_keys:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        "Invalid assistantOverlay. Unknown keys: "
                        + ", ".join(unknown_keys)
                    ),
                ) from exc

            first_error = errors[0] if errors else {}
            error_loc = first_error.get("loc") or ()
            field_name = str(error_loc[0]) if error_loc else ""
            error_type = str(first_error.get("type") or "")

            if field_name == "kind":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Invalid assistantOverlay.kind. Allowed values: character, persona",
                ) from exc

            if field_name in {"id", "name"}:
                if error_type == "string_too_long":
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            f"assistantOverlay.{field_name} exceeds "
                            f"{MAX_ASSISTANT_OVERLAY_TEXT_CHARS} characters"
                        ),
                    ) from exc
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid assistantOverlay.{field_name}. Expected non-empty string",
                ) from exc

            if field_name in {"avatar_url", "system_prompt_snapshot"}:
                if error_type == "string_too_long":
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=(
                            f"assistantOverlay.{field_name} exceeds "
                            f"{MAX_ASSISTANT_OVERLAY_TEXT_CHARS} characters"
                        ),
                    ) from exc
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid assistantOverlay.{field_name}. Expected string or null",
                ) from exc

            if field_name == "updatedAt":
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Invalid assistantOverlay.updatedAt. Expected ISO timestamp string",
                ) from exc

            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid assistantOverlay",
            ) from exc

        settings["assistantOverlay"] = validated_overlay.model_dump(
            exclude_unset=True
        )

    memory_by_id = settings.get("characterMemoryById")
    if memory_by_id is not None:
        if not isinstance(memory_by_id, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid characterMemoryById. Expected object map"
            )
        for character_id, entry in memory_by_id.items():
            if isinstance(entry, dict):
                note = entry.get("note")
                if note is not None and not isinstance(note, str):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=f"Invalid characterMemoryById.{character_id}.note. Expected string"
                    )
                if isinstance(note, str) and len(note) > MAX_AUTHOR_NOTE_CHARS:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"characterMemoryById.{character_id}.note exceeds {MAX_AUTHOR_NOTE_CHARS} characters"
                    )
                entry_updated_at = entry.get("updatedAt")
                if entry_updated_at is not None and _parse_iso_timestamp(entry_updated_at) is None:
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=f"Invalid characterMemoryById.{character_id}.updatedAt. Expected ISO timestamp string"
                    )
                continue
            if isinstance(entry, str):
                if len(entry) > MAX_AUTHOR_NOTE_CHARS:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"characterMemoryById.{character_id} exceeds {MAX_AUTHOR_NOTE_CHARS} characters"
                    )
                continue
            if entry is None:
                continue
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid characterMemoryById.{character_id}. Expected object, string, or null"
            )

    def _validate_generation_override_object(value: Any, key_name: str) -> None:
        if value is None:
            return
        if not isinstance(value, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {key_name}. Expected object",
            )

        enabled = value.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {key_name}.enabled. Expected boolean",
            )

        numeric_fields: tuple[tuple[str, float, float], ...] = (
            ("temperature", 0.0, 2.0),
            ("top_p", 0.0, 1.0),
            ("repetition_penalty", 0.0, 3.0),
        )
        for numeric_key, min_value, max_value in numeric_fields:
            numeric_value = value.get(numeric_key)
            if numeric_value is None:
                continue
            if isinstance(numeric_value, bool) or not isinstance(numeric_value, (int, float)):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Invalid {key_name}.{numeric_key}. "
                        f"Expected number between {min_value} and {max_value}"
                    ),
                )
            if numeric_value < min_value or numeric_value > max_value:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Invalid {key_name}.{numeric_key}. "
                        f"Expected number between {min_value} and {max_value}"
                    ),
                )

        stop = value.get("stop")
        if stop is not None and (not isinstance(stop, list) or any(not isinstance(item, str) for item in stop)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {key_name}.stop. Expected array of strings",
            )

        override_updated_at = value.get("updatedAt")
        if override_updated_at is not None and _parse_iso_timestamp(override_updated_at) is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {key_name}.updatedAt. Expected ISO timestamp string",
            )

    _validate_generation_override_object(settings.get("chatGenerationOverride"), "chatGenerationOverride")
    # Backward-compat: accept prior key spelling while clients migrate.
    _validate_generation_override_object(settings.get("generationOverrides"), "generationOverrides")

    summary_settings = settings.get("summary")
    if summary_settings is not None:
        if not isinstance(summary_settings, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid summary. Expected object"
            )
        source_range = summary_settings.get("sourceRange")
        if source_range is not None and not isinstance(source_range, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid summary.sourceRange. Expected object"
            )
        summary_updated_at = summary_settings.get("updatedAt")
        if summary_updated_at is not None and _parse_iso_timestamp(summary_updated_at) is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid summary.updatedAt. Expected ISO timestamp string"
            )
    try:
        return _chat_settings_validation.validate_chat_settings_storage(settings)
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


def _parse_iso_timestamp(value: Any) -> Optional[float]:
    """Parse ISO timestamp and return epoch seconds, or None when invalid."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _build_canonical_research_attachment_url(run_id: str) -> str:
    return f"/research?run={run_id}"


def _load_owned_research_attachment_run(
    *,
    owner_user_id: str,
    run_id: str,
) -> Any | None:
    try:
        db = ResearchSessionsDB.for_user(owner_user_id)
        session = db.get_session(run_id)
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return None
    if session is None or str(session.owner_user_id) != str(owner_user_id):
        return None
    return session


def _validate_deep_research_attachment(
    value: Any,
    *,
    detail_prefix: str,
    owner_user_id: str | None = None,
    strip_invalid_reference: bool = False,
) -> Optional[dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid {detail_prefix}. Expected object or null",
        )

    unknown_keys = sorted(set(value.keys()) - _DEEP_RESEARCH_ATTACHMENT_ALLOWED_KEYS)
    if unknown_keys:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid {detail_prefix}. Unknown keys: "
                + ", ".join(unknown_keys)
            ),
        )

    normalized: dict[str, Any] = {}
    required_string_fields = ("run_id", "query", "question", "research_url")
    for key in required_string_fields:
        raw = value.get(key)
        if not isinstance(raw, str) or not raw.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {detail_prefix}.{key}. Expected non-empty string",
            )
        normalized[key] = raw.strip()

    for timestamp_key in ("attached_at", "updatedAt"):
        raw = value.get(timestamp_key)
        if not isinstance(raw, str) or _parse_iso_timestamp(raw) is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.{timestamp_key}. "
                    "Expected ISO timestamp string"
                ),
            )
        normalized[timestamp_key] = raw

    outline = value.get("outline")
    if not isinstance(outline, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid {detail_prefix}.outline. Expected array",
        )
    normalized_outline: list[dict[str, str]] = []
    for index, section in enumerate(outline):
        if not isinstance(section, dict) or set(section.keys()) != {"title"}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.outline[{index}]. "
                    "Expected object with title"
                ),
            )
        title = section.get("title")
        if not isinstance(title, str) or not title.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.outline[{index}].title. "
                    "Expected non-empty string"
                ),
            )
        normalized_outline.append({"title": title.strip()})
    normalized["outline"] = normalized_outline

    key_claims = value.get("key_claims")
    if not isinstance(key_claims, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid {detail_prefix}.key_claims. Expected array",
        )
    if len(key_claims) > _MAX_DEEP_RESEARCH_ATTACHMENT_CLAIMS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid {detail_prefix}.key_claims. "
                f"Maximum {_MAX_DEEP_RESEARCH_ATTACHMENT_CLAIMS} entries"
            ),
        )
    normalized_key_claims: list[dict[str, str]] = []
    for index, claim in enumerate(key_claims):
        if not isinstance(claim, dict) or set(claim.keys()) != {"text"}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.key_claims[{index}]. "
                    "Expected object with text"
                ),
            )
        text = claim.get("text")
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.key_claims[{index}].text. "
                    "Expected non-empty string"
                ),
            )
        normalized_key_claims.append({"text": text.strip()})
    normalized["key_claims"] = normalized_key_claims

    unresolved_questions = value.get("unresolved_questions")
    if not isinstance(unresolved_questions, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid {detail_prefix}.unresolved_questions. Expected array",
        )
    if len(unresolved_questions) > _MAX_DEEP_RESEARCH_ATTACHMENT_UNRESOLVED_QUESTIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"Invalid {detail_prefix}.unresolved_questions. "
                f"Maximum {_MAX_DEEP_RESEARCH_ATTACHMENT_UNRESOLVED_QUESTIONS} entries"
            ),
        )
    normalized_unresolved_questions: list[str] = []
    for index, question in enumerate(unresolved_questions):
        if not isinstance(question, str) or not question.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.unresolved_questions[{index}]. "
                    "Expected non-empty string"
                ),
            )
        normalized_unresolved_questions.append(question.strip())
    normalized["unresolved_questions"] = normalized_unresolved_questions

    verification_summary = value.get("verification_summary")
    if verification_summary is not None:
        if not isinstance(verification_summary, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {detail_prefix}.verification_summary. Expected object",
            )
        if set(verification_summary.keys()) - {"unsupported_claim_count"}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.verification_summary. "
                    "Unsupported keys present"
                ),
            )
        unsupported_claim_count = verification_summary.get("unsupported_claim_count")
        if unsupported_claim_count is not None and (
            isinstance(unsupported_claim_count, bool)
            or not isinstance(unsupported_claim_count, int)
            or unsupported_claim_count < 0
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.verification_summary"
                    ".unsupported_claim_count. Expected non-negative integer"
                ),
            )
        normalized["verification_summary"] = (
            {"unsupported_claim_count": unsupported_claim_count}
            if unsupported_claim_count is not None
            else {}
        )
    else:
        normalized["verification_summary"] = None

    source_trust_summary = value.get("source_trust_summary")
    if source_trust_summary is not None:
        if not isinstance(source_trust_summary, dict):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid {detail_prefix}.source_trust_summary. Expected object",
            )
        if set(source_trust_summary.keys()) - {"high_trust_count"}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.source_trust_summary. "
                    "Unsupported keys present"
                ),
            )
        high_trust_count = source_trust_summary.get("high_trust_count")
        if high_trust_count is not None and (
            isinstance(high_trust_count, bool)
            or not isinstance(high_trust_count, int)
            or high_trust_count < 0
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.source_trust_summary"
                    ".high_trust_count. Expected non-negative integer"
                ),
            )
        normalized["source_trust_summary"] = (
            {"high_trust_count": high_trust_count}
            if high_trust_count is not None
            else {}
        )
    else:
        normalized["source_trust_summary"] = None

    if owner_user_id is not None:
        session = _load_owned_research_attachment_run(
            owner_user_id=str(owner_user_id),
            run_id=normalized["run_id"],
        )
        if session is None:
            if strip_invalid_reference:
                return None
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.run_id. "
                    "Expected an owned completed deep research run"
                ),
            )
        if str(session.status) != "completed":
            if strip_invalid_reference:
                return None
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Invalid {detail_prefix}.run_id. "
                    "Attachment must reference a completed deep research run"
                ),
            )

    normalized["research_url"] = _build_canonical_research_attachment_url(normalized["run_id"])
    return normalized


def _validate_deep_research_attachment_history(
    value: Any,
    *,
    owner_user_id: str | None = None,
    strip_invalid_reference: bool = False,
) -> Optional[list[dict[str, Any]]]:
    if value is None:
        return None
    if not isinstance(value, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid deepResearchAttachmentHistory. Expected array or null",
        )
    if len(value) > _MAX_DEEP_RESEARCH_ATTACHMENT_HISTORY:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Invalid deepResearchAttachmentHistory. "
                f"Maximum {_MAX_DEEP_RESEARCH_ATTACHMENT_HISTORY} entries"
            ),
        )
    normalized_history: list[dict[str, Any]] = []
    for index, entry in enumerate(value):
        normalized_entry = _validate_deep_research_attachment(
            entry,
            detail_prefix=f"deepResearchAttachmentHistory[{index}]",
            owner_user_id=owner_user_id,
            strip_invalid_reference=strip_invalid_reference,
        )
        if normalized_entry is not None:
            normalized_history.append(normalized_entry)
    return normalized_history


def _normalize_chat_settings_deep_research_fields(
    settings: dict[str, Any],
    *,
    owner_user_id: str | None = None,
    strip_invalid_reference: bool = False,
) -> dict[str, Any]:
    normalized = dict(settings)

    active_present = "deepResearchAttachment" in normalized
    active_raw = normalized.get("deepResearchAttachment")
    active_attachment = (
        _validate_deep_research_attachment(
            active_raw,
            detail_prefix="deepResearchAttachment",
            owner_user_id=owner_user_id,
            strip_invalid_reference=strip_invalid_reference,
        )
        if active_present
        else None
    )
    if active_present:
        if active_raw is None:
            normalized["deepResearchAttachment"] = None
        elif active_attachment is None:
            normalized.pop("deepResearchAttachment", None)
        else:
            normalized["deepResearchAttachment"] = active_attachment

    pinned_present = "deepResearchPinnedAttachment" in normalized
    pinned_raw = normalized.get("deepResearchPinnedAttachment")
    pinned_attachment = (
        _validate_deep_research_attachment(
            pinned_raw,
            detail_prefix="deepResearchPinnedAttachment",
            owner_user_id=owner_user_id,
            strip_invalid_reference=strip_invalid_reference,
        )
        if pinned_present
        else None
    )
    if pinned_present:
        if pinned_raw is None:
            normalized["deepResearchPinnedAttachment"] = None
        elif pinned_attachment is None:
            normalized.pop("deepResearchPinnedAttachment", None)
        else:
            normalized["deepResearchPinnedAttachment"] = pinned_attachment

    history_present = "deepResearchAttachmentHistory" in normalized
    history_raw = normalized.get("deepResearchAttachmentHistory")
    history_entries = (
        _validate_deep_research_attachment_history(
            history_raw,
            owner_user_id=owner_user_id,
            strip_invalid_reference=strip_invalid_reference,
        )
        if history_present
        else None
    )
    if history_present:
        if history_raw is None:
            normalized["deepResearchAttachmentHistory"] = None
            return normalized
        excluded_run_ids = {
            run_id
            for run_id in (
                active_attachment.get("run_id") if isinstance(active_attachment, dict) else None,
                pinned_attachment.get("run_id") if isinstance(pinned_attachment, dict) else None,
            )
            if isinstance(run_id, str) and run_id
        }
        deduped_history: list[dict[str, Any]] = []
        seen_run_ids: set[str] = set()
        for entry in history_entries or []:
            run_id = str(entry.get("run_id") or "")
            if not run_id or run_id in excluded_run_ids or run_id in seen_run_ids:
                continue
            seen_run_ids.add(run_id)
            deduped_history.append(entry)
        if deduped_history:
            normalized["deepResearchAttachmentHistory"] = deduped_history
        else:
            normalized.pop("deepResearchAttachmentHistory", None)

    return normalized


def _merge_deep_research_attachment_history(
    server_history_raw: Any,
    incoming_history_raw: Any,
    *,
    excluded_run_ids: set[str] | None,
) -> Optional[list[dict[str, Any]]]:
    if not isinstance(server_history_raw, list) and not isinstance(incoming_history_raw, list):
        return None

    merged_by_run_id: dict[str, tuple[float, dict[str, Any]]] = {}
    for history in (
        server_history_raw if isinstance(server_history_raw, list) else [],
        incoming_history_raw if isinstance(incoming_history_raw, list) else [],
    ):
        for entry in history:
            if not isinstance(entry, dict):
                continue
            run_id = entry.get("run_id")
            if not isinstance(run_id, str) or not run_id.strip():
                continue
            if excluded_run_ids and run_id in excluded_run_ids:
                continue
            entry_updated_at = _parse_iso_timestamp(entry.get("updatedAt")) or 0.0
            existing = merged_by_run_id.get(run_id)
            if existing is None or entry_updated_at > existing[0]:
                merged_by_run_id[run_id] = (entry_updated_at, entry)

    if not merged_by_run_id:
        return None

    ordered_entries = sorted(
        merged_by_run_id.values(),
        key=lambda item: item[0],
        reverse=True,
    )
    return [
        entry
        for _timestamp, entry in ordered_entries[:_MAX_DEEP_RESEARCH_ATTACHMENT_HISTORY]
    ]


def _normalize_memory_entry(entry: Any) -> Optional[dict[str, Any]]:
    """Normalize a characterMemoryById entry while preserving extra fields."""
    if entry is None:
        return None
    if isinstance(entry, dict):
        normalized = dict(entry)
        note = normalized.get("note")
        if note is None:
            normalized["note"] = ""
        elif not isinstance(note, str):
            normalized["note"] = str(note)
        return normalized
    if isinstance(entry, str):
        return {"note": entry}
    return None


def _merge_character_memory_by_id(
    server_map_raw: Any,
    incoming_map_raw: Any,
    *,
    server_updated_at_epoch: float,
    incoming_updated_at_epoch: float,
) -> Optional[dict[str, Any]]:
    """Merge memory map by entry updatedAt with server-wins tie-breaks."""
    if not isinstance(server_map_raw, dict) and not isinstance(incoming_map_raw, dict):
        return None

    server_map = server_map_raw if isinstance(server_map_raw, dict) else {}
    incoming_map = incoming_map_raw if isinstance(incoming_map_raw, dict) else {}

    merged: dict[str, Any] = {}
    keys = set(server_map.keys()) | set(incoming_map.keys())
    for key in keys:
        server_entry = _normalize_memory_entry(server_map.get(key))
        incoming_entry = _normalize_memory_entry(incoming_map.get(key))

        if server_entry is None and incoming_entry is None:
            continue
        if server_entry is None:
            merged[str(key)] = incoming_entry
            continue
        if incoming_entry is None:
            merged[str(key)] = server_entry
            continue

        server_entry_updated_at = _parse_iso_timestamp(server_entry.get("updatedAt")) or server_updated_at_epoch
        incoming_entry_updated_at = _parse_iso_timestamp(incoming_entry.get("updatedAt")) or incoming_updated_at_epoch
        if incoming_entry_updated_at > server_entry_updated_at:
            merged[str(key)] = incoming_entry
        else:
            merged[str(key)] = server_entry

    return merged


def _incoming_settings_timestamp_wins(
    server_updated_at_epoch: float | None,
    incoming_updated_at_epoch: float | None,
) -> bool:
    """Reuse top-level settings LWW, including intentional untimestamped patches."""
    if incoming_updated_at_epoch is not None and server_updated_at_epoch is not None:
        return incoming_updated_at_epoch > server_updated_at_epoch
    return True


def _merge_conversation_settings(
    server_settings_raw: Any,
    incoming_settings_raw: Any,
) -> dict[str, Any]:
    """Merge settings with timestamp-aware conflict rules and per-entry memory reconciliation.

    Rules:
    - If incoming and server both provide valid ``updatedAt`` values, apply LWW with
      server-wins ties.
    - If incoming omits ``updatedAt``, treat it as an intentional patch update so
      incoming fields apply without client-managed timestamps.
    """
    server_settings = server_settings_raw if isinstance(server_settings_raw, dict) else {}
    incoming_settings = incoming_settings_raw if isinstance(incoming_settings_raw, dict) else {}

    server_updated_at_epoch = _parse_iso_timestamp(server_settings.get("updatedAt"))
    incoming_updated_at_epoch = _parse_iso_timestamp(incoming_settings.get("updatedAt"))
    server_has_updated_at = isinstance(server_settings.get("updatedAt"), str) and server_updated_at_epoch is not None
    incoming_has_updated_at = isinstance(incoming_settings.get("updatedAt"), str) and incoming_updated_at_epoch is not None

    incoming_wins = _incoming_settings_timestamp_wins(
        server_updated_at_epoch, incoming_updated_at_epoch,
    )

    if incoming_wins:
        merged = {**server_settings, **incoming_settings}
    else:
        # Server-backed ties resolve to server settings.
        merged = {**incoming_settings, **server_settings}

    server_memory_fallback_epoch = server_updated_at_epoch if server_updated_at_epoch is not None else 0.0
    if incoming_updated_at_epoch is not None:
        incoming_memory_fallback_epoch = incoming_updated_at_epoch
    else:
        incoming_memory_fallback_epoch = server_memory_fallback_epoch + 1.0

    merged_memory = _merge_character_memory_by_id(
        server_settings.get("characterMemoryById"),
        incoming_settings.get("characterMemoryById"),
        server_updated_at_epoch=server_memory_fallback_epoch,
        incoming_updated_at_epoch=incoming_memory_fallback_epoch,
    )
    if merged_memory is not None:
        merged["characterMemoryById"] = merged_memory

    if "deepResearchAttachment" in incoming_settings and incoming_settings.get("deepResearchAttachment") is None:
        merged.pop("deepResearchAttachment", None)
    else:
        server_attachment = server_settings.get("deepResearchAttachment")
        incoming_attachment = incoming_settings.get("deepResearchAttachment")
        if isinstance(server_attachment, dict) or isinstance(incoming_attachment, dict):
            if not isinstance(server_attachment, dict):
                merged["deepResearchAttachment"] = incoming_attachment
            elif not isinstance(incoming_attachment, dict):
                merged["deepResearchAttachment"] = server_attachment
            else:
                server_attachment_updated_at = _parse_iso_timestamp(server_attachment.get("updatedAt")) or 0.0
                incoming_attachment_updated_at = _parse_iso_timestamp(incoming_attachment.get("updatedAt")) or 0.0
                if incoming_attachment_updated_at > server_attachment_updated_at:
                    merged["deepResearchAttachment"] = incoming_attachment
                else:
                    merged["deepResearchAttachment"] = server_attachment

    if "deepResearchPinnedAttachment" in incoming_settings and incoming_settings.get("deepResearchPinnedAttachment") is None:
        merged.pop("deepResearchPinnedAttachment", None)
    else:
        server_pinned_attachment = server_settings.get("deepResearchPinnedAttachment")
        incoming_pinned_attachment = incoming_settings.get("deepResearchPinnedAttachment")
        if isinstance(server_pinned_attachment, dict) or isinstance(incoming_pinned_attachment, dict):
            if not isinstance(server_pinned_attachment, dict):
                merged["deepResearchPinnedAttachment"] = incoming_pinned_attachment
            elif not isinstance(incoming_pinned_attachment, dict):
                merged["deepResearchPinnedAttachment"] = server_pinned_attachment
            else:
                server_pinned_updated_at = _parse_iso_timestamp(server_pinned_attachment.get("updatedAt")) or 0.0
                incoming_pinned_updated_at = _parse_iso_timestamp(incoming_pinned_attachment.get("updatedAt")) or 0.0
                if incoming_pinned_updated_at > server_pinned_updated_at:
                    merged["deepResearchPinnedAttachment"] = incoming_pinned_attachment
                else:
                    merged["deepResearchPinnedAttachment"] = server_pinned_attachment

    active_attachment = merged.get("deepResearchAttachment")
    active_run_id = active_attachment.get("run_id") if isinstance(active_attachment, dict) else None
    pinned_attachment = merged.get("deepResearchPinnedAttachment")
    pinned_run_id = pinned_attachment.get("run_id") if isinstance(pinned_attachment, dict) else None
    excluded_run_ids = {
        run_id
        for run_id in (active_run_id, pinned_run_id)
        if isinstance(run_id, str) and run_id
    }

    if "deepResearchAttachmentHistory" in incoming_settings and incoming_settings.get("deepResearchAttachmentHistory") is None:
        merged.pop("deepResearchAttachmentHistory", None)
    else:
        merged_history = _merge_deep_research_attachment_history(
            server_settings.get("deepResearchAttachmentHistory"),
            incoming_settings.get("deepResearchAttachmentHistory"),
            excluded_run_ids=excluded_run_ids or None,
        )
        if merged_history:
            merged["deepResearchAttachmentHistory"] = merged_history
        else:
            merged.pop("deepResearchAttachmentHistory", None)

    schema_version = merged.get("schemaVersion")
    if not isinstance(schema_version, int) or isinstance(schema_version, bool) or schema_version < 1:
        merged["schemaVersion"] = 2

    if incoming_wins and incoming_has_updated_at:
        merged["updatedAt"] = incoming_settings["updatedAt"]
    elif not incoming_has_updated_at:
        merged["updatedAt"] = datetime.now(timezone.utc).isoformat()
    elif server_has_updated_at:
        merged["updatedAt"] = server_settings["updatedAt"]
    else:
        merged["updatedAt"] = datetime.now(timezone.utc).isoformat()

    return merged


_INTERNAL_CHAT_SETTINGS_KEYS = INTERNAL_CHAT_SETTINGS_KEYS
_BEHAVIOR_SETTING_KEYS = frozenset(
    key
    for key, classification in PROMPT_COMPLETION_SETTING_CLASSIFICATION.items()
    if classification == "behavior"
)


def _public_chat_settings(settings: Any) -> dict[str, Any]:
    """Return a detached settings payload without internal resume-contract state."""
    public = dict(settings) if isinstance(settings, Mapping) else {}
    for key in _INTERNAL_CHAT_SETTINGS_KEYS:
        public.pop(key, None)
    return public


def _validate_final_chat_settings_storage(
    settings: Mapping[str, Any],
    *,
    resume_state: Mapping[str, Any],
    conversation: Mapping[str, Any],
) -> dict[str, Any]:
    snapshot = resume_state.get("behavior_snapshot")
    snapshot_valid = isinstance(snapshot, Mapping) and snapshot.get("status") == "valid"
    try:
        return _chat_settings_validation.validate_chat_settings_storage(
            settings,
            reject_credentials=snapshot_valid,
            allow_internal=True,
            behavior_snapshot=snapshot,
            conversation=conversation,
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


def _normalize_greeting_scope(settings: dict[str, Any]) -> str:
    scope_raw = settings.get("greetingScope")
    if isinstance(scope_raw, str) and scope_raw.strip().lower() == "character":
        return "character"
    return "chat"


def _normalize_preset_scope(settings: dict[str, Any]) -> str:
    scope_raw = settings.get("presetScope")
    if isinstance(scope_raw, str) and scope_raw.strip().lower() == "chat":
        return "chat"
    return "character"


def _normalize_turn_taking_mode(settings: dict[str, Any]) -> str:
    mode_raw = settings.get("turnTakingMode")
    mode = str(mode_raw).strip().lower() if isinstance(mode_raw, str) else ""
    if mode in {"round_robin", "round-robin", "round robin"}:
        return "round_robin"
    return "single"


def _normalize_character_id(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        normalized = int(str(value).strip())
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return None
    if normalized <= 0:
        return None
    return normalized


def _normalize_participant_character_ids(
    settings: dict[str, Any],
    primary_character_id: Any,
) -> list[int]:
    raw_ids = settings.get("participantCharacterIds")
    if raw_ids is None:
        raw_ids = settings.get("participant_character_ids")

    parsed_ids: list[Any]
    if isinstance(raw_ids, list):
        parsed_ids = raw_ids
    elif isinstance(raw_ids, str):
        text = raw_ids.strip()
        parsed_ids = []
        if text:
            try:
                loaded = json.loads(text)
                parsed_ids = loaded if isinstance(loaded, list) else []
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                parsed_ids = [part.strip() for part in text.split(",")]
    else:
        parsed_ids = []

    ordered_ids: list[int] = []
    seen_ids: set[int] = set()

    primary_id = _normalize_character_id(primary_character_id)
    if primary_id is not None:
        ordered_ids.append(primary_id)
        seen_ids.add(primary_id)

    for value in parsed_ids:
        normalized = _normalize_character_id(value)
        if normalized is None or normalized in seen_ids:
            continue
        ordered_ids.append(normalized)
        seen_ids.add(normalized)

    return ordered_ids


def _extract_settings(settings_row: Any) -> dict[str, Any]:
    if isinstance(settings_row, dict):
        settings = settings_row.get("settings")
        if isinstance(settings, dict):
            return settings
    return {}


def _resolve_effective_prompt_preset(
    settings: dict[str, Any],
    character: dict[str, Any],
    *,
    request_preset: Any = None,
    db: Optional[CharactersRAGDB] = None,
) -> str:
    """Resolve prompt formatting preset with scope-aware precedence.

    Precedence:
    1) request override (single-turn)
    2) chat override when presetScope=chat
    3) character preset when presetScope=character
    4) global default
    """

    def _coerce_preset_id(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        preset = value.strip()
        if not preset:
            return None
        return preset

    request_override = _coerce_preset_id(request_preset)
    if request_override:
        return request_override

    scope = _normalize_preset_scope(settings)
    chat_override = (
        _coerce_preset_id(settings.get("chatPresetOverrideId"))
        or _coerce_preset_id(settings.get("promptPreset"))
        or _coerce_preset_id(settings.get("prompt_preset"))
    )

    if scope == "chat":
        if chat_override in {"default", "st_default"}:
            return chat_override
        if chat_override and db is not None:
            try:
                if isinstance(db.get_prompt_preset(chat_override), dict):
                    return chat_override
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                pass
        return DEFAULT_PROMPT_PRESET

    character_preset = _coerce_preset_id(resolve_character_prompt_preset(character))
    return character_preset or DEFAULT_PROMPT_PRESET


def _build_system_prompt_for_preset(
    db: CharactersRAGDB,
    character: dict[str, Any],
    char_name: str,
    user_name: str,
    preset_id: Optional[str],
) -> str:
    preset = str(preset_id or "").strip()
    if not preset:
        preset = DEFAULT_PROMPT_PRESET

    if preset in {"default", "st_default"}:
        return build_character_system_prompt(character, char_name, user_name, preset=preset)

    try:
        custom_preset = db.get_prompt_preset(preset)
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Non-fatal: failed to fetch custom preset '{}': {}", preset, exc)
        custom_preset = None

    if isinstance(custom_preset, dict):
        raw_order = custom_preset.get("section_order")
        raw_templates = custom_preset.get("section_templates")
        section_order = [item for item in raw_order if isinstance(item, str)] if isinstance(raw_order, list) else []
        section_templates = (
            {key: value for key, value in raw_templates.items() if isinstance(key, str) and isinstance(value, str)}
            if isinstance(raw_templates, dict)
            else {}
        )
        return build_custom_system_prompt(
            character=character,
            char_name=char_name,
            user_name=user_name,
            section_order=section_order,
            section_templates=section_templates,
        )

    return build_character_system_prompt(character, char_name, user_name, preset=DEFAULT_PROMPT_PRESET)


def _resolve_effective_generation_settings(
    settings: dict[str, Any],
    character: dict[str, Any],
) -> dict[str, Any]:
    """Resolve generation parameters: chat override > character > None."""
    base = resolve_character_generation_settings(character)
    overrides = settings.get("chatGenerationOverride")
    if not isinstance(overrides, dict):
        # Backward-compat for earlier key spelling.
        overrides = settings.get("generationOverrides")
    if not isinstance(overrides, dict):
        return base
    if overrides.get("enabled") is False:
        return base
    for key in ("temperature", "top_p", "repetition_penalty", "stop"):
        if key in overrides and overrides[key] is not None:
            base[key] = overrides[key]
    return base


def _normalize_sender_aliases(names: list[str]) -> set[str]:
    aliases: set[str] = set()
    for name in names:
        if not isinstance(name, str):
            continue
        raw = name.strip().lower()
        if raw:
            aliases.add(raw)
        try:
            sanitized = sanitize_sender_name(name).strip().lower()
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            sanitized = ""
        if sanitized:
            aliases.add(sanitized)
    return aliases


def _map_sender_to_role_with_participants(
    sender: Any,
    primary_character_name: Optional[str],
    participant_aliases: set[str],
) -> str:
    role = map_sender_to_role(
        sender if isinstance(sender, str) else None,
        primary_character_name,
        default_role="user",
    )
    if role != "user":
        return role

    if not isinstance(sender, str):
        return "user"
    sender_raw = sender.strip().lower()
    if sender_raw in participant_aliases:
        return "assistant"
    try:
        sender_sanitized = sanitize_sender_name(sender).strip().lower()
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        sender_sanitized = ""
    if sender_sanitized and sender_sanitized in participant_aliases:
        return "assistant"
    return "user"


def _resolve_chat_turn_context(
    db: CharactersRAGDB,
    conversation: dict[str, Any],
    settings_row: Any,
    history_messages: list[dict[str, Any]],
    directed_character_id: Any = None,
) -> dict[str, Any]:
    settings = _extract_settings(settings_row)
    primary_character_id = conversation.get("character_id")
    participant_ids = _normalize_participant_character_ids(settings, primary_character_id)
    participants: list[dict[str, Any]] = []
    for participant_id in participant_ids:
        card = db.get_character_card_by_id(participant_id)
        if not isinstance(card, dict):
            continue
        name = str(card.get("name") or f"Character {participant_id}").strip()
        if not name:
            name = f"Character {participant_id}"
        participants.append(
            {"id": participant_id, "character": card, "name": name}
        )

    if not participants:
        fallback_card = db.get_character_card_by_id(primary_character_id) or {}
        fallback_id = _normalize_character_id(
            fallback_card.get("id") or primary_character_id
        ) or 0
        fallback_name = str(fallback_card.get("name") or "Assistant").strip() or "Assistant"
        participants = [
            {"id": fallback_id, "character": fallback_card, "name": fallback_name}
        ]

    turn_taking_mode = _normalize_turn_taking_mode(settings)
    if len(participants) <= 1:
        turn_taking_mode = "single"

    participant_aliases = _normalize_sender_aliases(
        [participant.get("name", "") for participant in participants]
    )
    participant_alias_to_index: dict[str, int] = {}
    for idx, participant in enumerate(participants):
        aliases = _normalize_sender_aliases([participant.get("name", "")])
        for alias in aliases:
            participant_alias_to_index.setdefault(alias, idx)
    primary_name = str(participants[0].get("name") or "Assistant")
    active_participant = participants[0]
    directed_id = _normalize_character_id(directed_character_id)
    directed_applied = False
    if directed_id is not None:
        directed_participant = next(
            (participant for participant in participants if participant.get("id") == directed_id),
            None,
        )
        if directed_participant is not None:
            active_participant = directed_participant
            directed_applied = True

    if turn_taking_mode == "round_robin" and not directed_applied:
        last_assistant_index: Optional[int] = None
        for message in reversed(history_messages):
            role = _map_sender_to_role_with_participants(
                message.get("sender"),
                primary_name,
                participant_aliases,
            )
            if role != "assistant":
                continue
            sender = message.get("sender")
            if isinstance(sender, str):
                sender_raw = sender.strip().lower()
                if sender_raw == "assistant":
                    last_assistant_index = 0
                else:
                    sender_sanitized = ""
                    try:
                        sender_sanitized = sanitize_sender_name(sender).strip().lower()
                    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                        sender_sanitized = ""
                    last_assistant_index = participant_alias_to_index.get(sender_raw)
                    if last_assistant_index is None and sender_sanitized:
                        last_assistant_index = participant_alias_to_index.get(sender_sanitized)
            if last_assistant_index is None:
                # Legacy messages may only store "assistant"; default to primary.
                last_assistant_index = 0
            break
        if last_assistant_index is not None:
            active_participant = participants[(last_assistant_index + 1) % len(participants)]

    return {
        "settings": settings,
        "participants": participants,
        "participant_aliases": participant_aliases,
        "primary_character_name": primary_name,
        "active_character_id": active_participant.get("id"),
        "active_character_name": str(active_participant.get("name") or "Assistant"),
        "active_character": active_participant.get("character") or {},
        "turn_taking_mode": turn_taking_mode,
        "directed_character_applied": directed_applied,
        "directed_character_id": directed_id if directed_applied else None,
    }


def _collect_character_greeting_texts(character: dict[str, Any]) -> list[str]:
    return collect_character_greeting_texts(character)


def _compute_greetings_checksum(character: dict[str, Any]) -> str:
    """Compute a stable checksum over all greeting texts for staleness detection."""
    greetings = _collect_character_greeting_texts(character)
    joined = "\n---\n".join(greetings)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _refresh_created_chat_greetings(
    db: CharactersRAGDB, chat_id: str, conversation: dict[str, Any], character: dict[str, Any],
) -> dict[str, Any]:
    """Persist the greeting checksum and return the updated conversation version."""
    try:
        checksum = _compute_greetings_checksum(character)
        updated = db.upsert_conversation_settings(chat_id, {"greetingsChecksum": checksum})
        if updated:
            latest = db.get_conversation_by_id(chat_id)
            if isinstance(latest, dict):
                return latest
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        logger.debug("Could not record the greeting checksum for chat {}", chat_id)
    return conversation


def _check_greeting_staleness(
    settings: dict[str, Any],
    character: dict[str, Any],
) -> Optional[str]:
    """Return a staleness warning if character greetings changed since chat creation.

    Returns ``None`` when no staleness is detected or when no checksum was
    persisted (pre-existing chats).
    """
    stored = settings.get("greetingsChecksum")
    if not isinstance(stored, str) or not stored:
        return None
    current = _compute_greetings_checksum(character)
    if current != stored:
        return (
            "Character greetings have changed since this chat was created. "
            "The stored greeting selection may be stale."
        )
    return None


def _parse_greeting_selection_index(selection_id: Any) -> Optional[int]:
    if not isinstance(selection_id, str):
        return None
    parts = selection_id.strip().split(":")
    if len(parts) < 3 or parts[0] != "greeting":
        return None
    try:
        index = int(parts[1])
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return None
    if index < 0:
        return None
    return index


def _resolve_character_scoped_greeting(
    settings: dict[str, Any],
    character: dict[str, Any],
    char_name: str,
    user_name: str,
) -> str:
    greetings = _collect_character_greeting_texts(character)
    if not greetings:
        return ""

    selected_index = _parse_greeting_selection_index(settings.get("greetingSelectionId"))
    use_character_default = bool(settings.get("useCharacterDefault"))

    selected_greeting = ""
    if selected_index is not None and selected_index < len(greetings):
        selected_greeting = greetings[selected_index]
    elif use_character_default:
        selected_greeting = greetings[0]
    else:
        # Deterministic fallback to avoid per-request prompt drift.
        selected_greeting = greetings[0]

    return _safe_replace_placeholders(selected_greeting, char_name, user_name).strip()


def _message_sender_matches_character(
    sender: Any,
    active_character_name: str,
    primary_character_name: str,
) -> bool:
    if not isinstance(sender, str):
        return False

    active_aliases = _normalize_sender_aliases([active_character_name])
    sender_raw = sender.strip().lower()

    if sender_raw == "assistant":
        # Legacy assistant sender maps to the primary character.
        primary_aliases = _normalize_sender_aliases([primary_character_name])
        return bool(active_aliases.intersection(primary_aliases))

    if sender_raw in active_aliases:
        return True

    try:
        sender_sanitized = sanitize_sender_name(sender).strip().lower()
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        sender_sanitized = ""
    return bool(sender_sanitized and sender_sanitized in active_aliases)


def _has_prior_assistant_reply(
    history_messages: list[dict[str, Any]],
    primary_character_name: str,
    participant_aliases: set[str],
) -> bool:
    for message in history_messages:
        role = _map_sender_to_role_with_participants(
            message.get("sender"),
            primary_character_name,
            participant_aliases,
        )
        if role == "assistant":
            return True
    return False


def _has_prior_assistant_reply_for_character(
    history_messages: list[dict[str, Any]],
    active_character_name: str,
    primary_character_name: str,
    participant_aliases: set[str],
) -> bool:
    for message in history_messages:
        role = _map_sender_to_role_with_participants(
            message.get("sender"),
            primary_character_name,
            participant_aliases,
        )
        if role != "assistant":
            continue
        if _message_sender_matches_character(
            message.get("sender"),
            active_character_name,
            primary_character_name,
        ):
            return True
    return False


def _should_inject_character_scoped_greeting(
    settings: dict[str, Any],
    turn_context: dict[str, Any],
    history_messages: list[dict[str, Any]],
) -> bool:
    """Decide whether a greeting should be injected for the active turn.

    Scope behavior:
    - chat: inject once for the conversation (first assistant turn)
    - character: inject on each speaking character's first assistant turn
    """
    if settings.get("greetingEnabled") is False:
        return False

    greeting_scope = _normalize_greeting_scope(settings)
    primary_character_name = str(turn_context.get("primary_character_name") or "")
    active_character_name = str(turn_context.get("active_character_name") or "")
    participant_aliases = turn_context.get("participant_aliases") or set()
    participants = turn_context.get("participants") or []

    # Chat scope always behaves as chat-first regardless of participant count.
    if greeting_scope == "chat":
        return not _has_prior_assistant_reply(
            history_messages=history_messages,
            primary_character_name=primary_character_name,
            participant_aliases=participant_aliases,
        )

    if len(participants) <= 1:
        # Edge-case rule: one participant should behave like chat-first.
        return not _has_prior_assistant_reply(
            history_messages=history_messages,
            primary_character_name=primary_character_name,
            participant_aliases=participant_aliases,
        )

    return not _has_prior_assistant_reply_for_character(
        history_messages=history_messages,
        active_character_name=active_character_name,
        primary_character_name=primary_character_name,
        participant_aliases=participant_aliases,
    )


def _inject_character_scoped_greeting_from_settings(
    messages: list[dict[str, Any]],
    settings_row: Any,
    turn_context: dict[str, Any],
    history_messages: list[dict[str, Any]],
    user_name: str,
) -> list[dict[str, Any]]:
    if not isinstance(settings_row, dict):
        return messages

    settings = _extract_settings(settings_row)
    if not settings:
        return messages

    if not _should_inject_character_scoped_greeting(
        settings=settings,
        turn_context=turn_context,
        history_messages=history_messages,
    ):
        return messages

    character = turn_context.get("active_character") or {}
    char_name = str(turn_context.get("active_character_name") or "Assistant")
    greeting_text = _resolve_character_scoped_greeting(
        settings=settings,
        character=character,
        char_name=char_name,
        user_name=user_name,
    )
    if not greeting_text:
        return messages

    return insert_character_greeting(messages, greeting_text)


# ---------------------------------------------------------------------------
# Cross-session character memory injection
# ---------------------------------------------------------------------------

_TOKEN_BUDGET_CHARACTER_MEMORY = 300  # approximate token cap for injected memory block


def _inject_character_memory_from_db(
    messages: list[dict[str, Any]],
    db: Any,
    user_id: str,
    character_id: str,
    char_name: str,
    user_name: str,
    token_budget: int = _TOKEN_BUDGET_CHARACTER_MEMORY,
) -> list[dict[str, Any]]:
    """Inject cross-session character memories as a system message.

    Queries ``persona_memory_entries`` for this user+character, groups by
    category, and appends a structured block after author note injection.
    Truncates to *token_budget* (approximate: 1 token ~ 4 chars).
    """
    from tldw_Server_API.app.api.v1.endpoints.character_memory import _persona_id_for_character

    try:
        rows = db.list_persona_memory_entries(
            user_id=user_id,
            persona_id=_persona_id_for_character(character_id),
            include_character_aliases=True,
            include_archived=False,
            include_deleted=False,
            limit=200,
        )
    except Exception as exc:
        logger.debug("Character memory injection skipped (DB error): {}", exc)
        return messages

    if not rows:
        return messages

    return inject_character_memory_rows(messages, rows, user_name, token_budget)


# In-memory counters for extraction trigger (avoids extra DB write per message)
_extraction_message_counters: dict[str, int] = {}


async def _enforce_character_reply_quota(user_id: Any, provider: str, settings_row: Any, will_persist: bool) -> None:
    """The LLM quota check, once the reply's provider is known (LLM usage accounting spec §4a, TASK-13956).

    An over-limit user whose reply runs on their own key is let through unmarked, so each call is
    checked where its key is known. Not when the turn may start memory extraction (a saved reply in
    a chat that has it on): extraction runs on the server's key, so the check refuses as before.
    """
    settings = (settings_row.get("settings") or {}) if isinstance(settings_row, dict) else {}
    extraction = settings.get("characterMemoryExtraction") if isinstance(settings, dict) else None
    extracts = will_persist and isinstance(extraction, dict) and bool(extraction.get("enabled"))
    # ponytail: refuses every turn of such a chat, not only the turns that reach the extraction interval.
    await enforce_llm_quota(user_id, provider=None if extracts else provider)


def _maybe_trigger_character_memory_extraction(
    *,
    background_tasks: Any,
    db: Any,
    chat_id: str,
    settings_row: Any,
    conversation: dict[str, Any],
    character_id: str,
    char_name: str,
    user_id: str,
) -> None:
    """Check extraction settings and trigger background extraction if threshold met."""
    if background_tasks is None:
        return

    settings = {}
    if isinstance(settings_row, dict):
        settings = settings_row.get("settings", {}) or {}
    extraction_cfg = settings.get("characterMemoryExtraction")
    if not isinstance(extraction_cfg, dict) or not extraction_cfg.get("enabled"):
        return

    interval = int(extraction_cfg.get("intervalMessages", 10))
    if interval < 1:
        interval = 10

    counter_key = f"{user_id}:{chat_id}"
    count = _extraction_message_counters.get(counter_key, 0) + 1
    _extraction_message_counters[counter_key] = count

    if count < interval:
        return

    # Reset counter and trigger
    _extraction_message_counters[counter_key] = 0
    user_name = conversation.get("user_name", "User")
    provider = extraction_cfg.get("provider") or "openai"
    model = extraction_cfg.get("model")

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import owns_chacha_checkouts

    @owns_chacha_checkouts(independent=True)
    def _run_extraction() -> None:
        from tldw_Server_API.app.api.v1.endpoints.character_memory import (
            get_or_create_character_persona_profile,
        )
        from tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction import (
            extract_character_memories,
            persist_extracted_memories,
        )

        try:
            persona_id = get_or_create_character_persona_profile(db, character_id, char_name, user_id)
            existing = db.list_persona_memory_entries(
                user_id=user_id,
                persona_id=persona_id,
                include_character_aliases=True,
                include_archived=True,
                include_deleted=False,
                limit=1000,
            )
            messages = db.message_store.get_recent_memory_messages(chat_id, 50, conversation_client_id=conversation["client_id"])
            if not messages:
                return

            extraction = extract_character_memories(
                messages=messages,
                char_name=char_name,
                user_name=user_name,
                existing_memories=existing,
                api_endpoint=provider,
                model=model,
            )
            saved = persist_extracted_memories(
                db, extraction.unique, user_id=user_id, persona_id=persona_id, chat_id=chat_id,
            )
            if saved:
                logger.info("Auto-extracted {} character memories for chat {} (char={})", len(saved), chat_id, char_name)
        except Exception as exc:
            logger.warning("Background character memory extraction failed ({})", type(exc).__name__)

    background_tasks.add_task(_run_extraction)


def _coerce_truthy_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if is_truthy(normalized):
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return default


def _coerce_positive_int(
    value: Any,
    default: int,
    *,
    min_value: int = 1,
    max_value: int = 10_000,
) -> int:
    try:
        parsed = int(value)
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return default
    if parsed < min_value:
        return min_value
    if parsed > max_value:
        return max_value
    return parsed


def _resolve_auto_summary_config(settings: dict[str, Any]) -> tuple[bool, int, int]:
    summary_block = settings.get("summary")
    summary_block = summary_block if isinstance(summary_block, dict) else {}

    enabled = _coerce_truthy_bool(
        settings.get(
            "autoSummaryEnabled",
            summary_block.get("enabled", False),
        ),
        default=False,
    )

    threshold_raw = settings.get("autoSummaryThresholdMessages")
    if threshold_raw is None:
        threshold_raw = settings.get("autoSummaryMessageThreshold")
    if threshold_raw is None:
        threshold_raw = summary_block.get("thresholdMessages")
    if threshold_raw is None:
        threshold_raw = summary_block.get("messageThreshold")
    threshold = _coerce_positive_int(
        threshold_raw if threshold_raw is not None else DEFAULT_AUTO_SUMMARY_THRESHOLD_MESSAGES,
        DEFAULT_AUTO_SUMMARY_THRESHOLD_MESSAGES,
        min_value=2,
        max_value=5_000,
    )

    window_raw = settings.get("autoSummaryWindowMessages")
    if window_raw is None:
        window_raw = settings.get("autoSummaryRecentWindow")
    if window_raw is None:
        window_raw = summary_block.get("windowMessages")
    if window_raw is None:
        window_raw = summary_block.get("recentWindowMessages")
    window = _coerce_positive_int(
        window_raw if window_raw is not None else DEFAULT_AUTO_SUMMARY_WINDOW_MESSAGES,
        DEFAULT_AUTO_SUMMARY_WINDOW_MESSAGES,
        min_value=1,
        max_value=2_000,
    )

    if window >= threshold:
        window = max(1, threshold - 1)

    return enabled, threshold, window


def _collect_pinned_message_ids(
    db: CharactersRAGDB,
    settings: dict[str, Any],
    prompt_messages: list[dict[str, Any]],
) -> set[str]:
    pinned_ids: set[str] = set()

    raw_pinned_ids = settings.get("pinnedMessageIds")
    if isinstance(raw_pinned_ids, list):
        for entry in raw_pinned_ids:
            if entry is None:
                continue
            text = str(entry).strip()
            if text:
                pinned_ids.add(text)

    for message in prompt_messages:
        message_id_raw = message.get("id")
        if message_id_raw is None:
            continue
        message_id = str(message_id_raw).strip()
        if not message_id:
            continue
        try:
            metadata = db.get_message_metadata(message_id) or {}
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            continue
        extra = metadata.get("extra")
        if not isinstance(extra, dict):
            continue
        if _coerce_truthy_bool(extra.get("pinned"), default=False):
            pinned_ids.add(message_id)
    return pinned_ids


def _build_deterministic_conversation_summary(
    messages_to_summarize: list[dict[str, Any]],
    primary_character_name: str,
    participant_aliases: set[str],
    char_name: str,
    user_name: str,
) -> str:
    lines: list[str] = []
    for message in messages_to_summarize:
        role = _map_sender_to_role_with_participants(
            message.get("sender"),
            primary_character_name,
            participant_aliases,
        )
        content = _safe_replace_placeholders(
            message.get("content"),
            char_name,
            user_name,
        )
        content = " ".join(content.split()).strip()
        if not content:
            continue
        if len(content) > MAX_AUTO_SUMMARY_LINE_CHARS:
            content = f"{content[: MAX_AUTO_SUMMARY_LINE_CHARS - 3].rstrip()}..."
        lines.append(f"- {role}: {content}")
        if len(lines) >= MAX_AUTO_SUMMARY_LINES:
            break

    if not lines:
        return ""

    summary_content = "\n".join(lines)
    if len(summary_content) > MAX_AUTO_SUMMARY_CONTENT_CHARS:
        summary_content = summary_content[:MAX_AUTO_SUMMARY_CONTENT_CHARS].rstrip()
    return summary_content


def _summary_matches_existing(
    existing_summary: Any,
    content: str,
    source_from_id: str,
    source_to_id: str,
    threshold: int,
    window: int,
    compressed_count: int,
) -> bool:
    def _safe_int(value: Any) -> Optional[int]:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(str(value).strip())
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            return None

    if not isinstance(existing_summary, dict):
        return False
    if existing_summary.get("content") != content:
        return False
    source_range = existing_summary.get("sourceRange")
    if not isinstance(source_range, dict):
        return False
    if str(source_range.get("fromMessageId") or "") != source_from_id:
        return False
    if str(source_range.get("toMessageId") or "") != source_to_id:
        return False
    if _safe_int(existing_summary.get("thresholdMessages")) != threshold:
        return False
    if _safe_int(existing_summary.get("windowMessages")) != window:
        return False
    return _safe_int(existing_summary.get("compressedCount")) == compressed_count


def _get_completion_settings_row(
    db: CharactersRAGDB,
    chat_id: str,
    *,
    owner_user_id: str,
) -> dict[str, Any] | None:
    """Read settings with the history fence observed before prompt derivation."""
    if not callable(getattr(getattr(db, "conversation_resume_store", None), "get_roleplay_resume_state", None)):
        return db.get_conversation_settings(chat_id)
    state = db.conversation_resume_store.get_roleplay_resume_state(
        chat_id,
        owner_client_id=owner_user_id,
    )
    return {
        "settings": dict(state.get("settings") or {}),
        "settings_version": state.get("settings_version") or 0,
        "history_version": state.get("history_version") or 0,
    }


def _persist_auto_summary_to_settings(
    db: CharactersRAGDB,
    chat_id: str,
    settings: dict[str, Any],
    content: str,
    source_from_id: str,
    source_to_id: str,
    threshold: int,
    window: int,
    compressed_count: int,
    expected_settings_version: int | None = None,
    expected_history_version: int | None = None,
) -> None:
    existing_summary = settings.get("summary")
    if _summary_matches_existing(
        existing_summary,
        content=content,
        source_from_id=source_from_id,
        source_to_id=source_to_id,
        threshold=threshold,
        window=window,
        compressed_count=compressed_count,
    ):
        return

    now_iso = datetime.now(timezone.utc).isoformat()
    merged_settings = dict(settings)
    merged_settings["summary"] = {
        "enabled": True,
        "content": content,
        "sourceRange": {
            "fromMessageId": source_from_id,
            "toMessageId": source_to_id,
        },
        "thresholdMessages": threshold,
        "windowMessages": window,
        "compressedCount": compressed_count,
        "updatedAt": now_iso,
    }
    merged_settings["schemaVersion"] = int(merged_settings.get("schemaVersion") or 2)
    merged_settings["updatedAt"] = now_iso

    try:
        # The caller-supplied summary fields are public settings. Existing
        # roleplay authority is server-owned and is validated coherently below
        # after locking the resume state.
        _validate_chat_settings_payload(_public_chat_settings(merged_settings))
        if callable(getattr(getattr(db, "conversation_resume_store", None), "get_roleplay_resume_state", None)) and callable(
            getattr(db, "transaction", None)
        ):
            with db.transaction() as conn:
                resume_state = db.conversation_resume_store.get_roleplay_resume_state(
                    chat_id,
                    conn=conn,
                    lock_for_update=True,
                    owner_client_id=str(getattr(db, "client_id", "") or ""),
                )
                conversation = resume_state.get("conversation")
                if not isinstance(conversation, Mapping):
                    return
                if expected_settings_version is None or expected_history_version is None:
                    return
                if int(resume_state.get("settings_version") or 0) != int(
                    expected_settings_version
                ):
                    return
                if int(resume_state.get("history_version") or 0) != int(
                    expected_history_version
                ):
                    return
                current_settings = dict(resume_state.get("settings") or {})
                if _summary_matches_existing(
                    current_settings.get("summary"),
                    content=content,
                    source_from_id=source_from_id,
                    source_to_id=source_to_id,
                    threshold=threshold,
                    window=window,
                    compressed_count=compressed_count,
                ):
                    return
                current_settings["summary"] = merged_settings["summary"]
                current_settings["schemaVersion"] = merged_settings["schemaVersion"]
                current_settings["updatedAt"] = merged_settings["updatedAt"]
                snapshot = resume_state.get("behavior_snapshot")
                if isinstance(snapshot, Mapping) and snapshot.get("status") == "valid":
                    materialized = materialize_roleplay_behavior_settings(
                        conn,
                        conversation=conversation,
                        resume_state=resume_state,
                        merged_settings=current_settings,
                        owner_user_id=str(conversation.get("client_id") or ""),
                        changed_keys={"summary"},
                    )
                    if materialized is not None:
                        current_settings["roleplayBehaviorV1"] = materialized
                        current_settings["roleplayResumeV1"] = {
                            "resumeEligible": True,
                            "resumeIneligibleReason": None,
                            "effectiveCompletion": materialized["values"][
                                "effective_completion"
                            ],
                        }
                current_settings = _chat_settings_validation.validate_chat_settings_storage(
                    current_settings,
                    reject_credentials=(
                        isinstance(resume_state.get("behavior_snapshot"), Mapping)
                        and resume_state["behavior_snapshot"].get("status") == "valid"
                    ),
                    allow_internal=True,
                    behavior_snapshot=resume_state.get("behavior_snapshot"),
                    conversation=conversation,
                )
                db.upsert_conversation_settings(
                    chat_id,
                    current_settings,
                    conn=conn,
                    expected_settings_version=resume_state["settings_version"] or 0,
                )
        else:
            db.upsert_conversation_settings(
                chat_id,
                merged_settings,
                expected_settings_version=expected_settings_version,
            )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Non-fatal: failed to persist auto-summary settings for chat {}: {}",
            chat_id,
            exc,
        )


def _apply_auto_summary_to_prompt_messages(
    db: CharactersRAGDB,
    chat_id: str,
    settings_row: Any,
    prompt_messages: list[dict[str, Any]],
    *,
    offset: int,
    primary_character_name: str,
    participant_aliases: set[str],
    char_name: str,
    user_name: str,
) -> tuple[list[dict[str, Any]], str]:
    if offset != 0 or not prompt_messages:
        return prompt_messages, ""
    settings = _extract_settings(settings_row)
    if not settings:
        return prompt_messages, ""

    enabled, threshold, window = _resolve_auto_summary_config(settings)
    if not enabled:
        return prompt_messages, ""
    if len(prompt_messages) <= threshold:
        return prompt_messages, ""
    if len(prompt_messages) <= window:
        return prompt_messages, ""

    older_messages = prompt_messages[:-window]
    if not older_messages:
        return prompt_messages, ""

    pinned_ids = _collect_pinned_message_ids(
        db=db,
        settings=settings,
        prompt_messages=prompt_messages,
    )

    compressible: list[dict[str, Any]] = []
    compressible_ids: set[str] = set()
    compressible_object_ids: set[int] = set()
    for message in older_messages:
        message_id_raw = message.get("id")
        message_id = str(message_id_raw).strip() if message_id_raw is not None else ""
        if message_id and message_id in pinned_ids:
            continue
        compressible.append(message)
        if message_id:
            compressible_ids.add(message_id)
        else:
            compressible_object_ids.add(id(message))

    if not compressible:
        return prompt_messages, ""

    summary_content = _build_deterministic_conversation_summary(
        messages_to_summarize=compressible,
        primary_character_name=primary_character_name,
        participant_aliases=participant_aliases,
        char_name=char_name,
        user_name=user_name,
    )
    if not summary_content:
        return prompt_messages, ""

    summarized_messages: list[dict[str, Any]] = []
    for message in prompt_messages:
        message_id_raw = message.get("id")
        message_id = str(message_id_raw).strip() if message_id_raw is not None else ""
        if message_id and message_id in compressible_ids:
            continue
        if not message_id and id(message) in compressible_object_ids:
            continue
        summarized_messages.append(message)

    first_id_raw = compressible[0].get("id")
    last_id_raw = compressible[-1].get("id")
    source_from_id = str(first_id_raw).strip() if first_id_raw is not None else ""
    source_to_id = str(last_id_raw).strip() if last_id_raw is not None else ""
    if source_from_id and source_to_id:
        _persist_auto_summary_to_settings(
            db=db,
            chat_id=chat_id,
            settings=settings,
            content=summary_content,
            source_from_id=source_from_id,
            source_to_id=source_to_id,
            threshold=threshold,
            window=window,
            compressed_count=len(compressible),
            expected_settings_version=(
                (settings_row or {}).get("settings_version") or 0
            )
            if isinstance(settings_row, Mapping)
            else 0,
            expected_history_version=(
                (settings_row or {}).get("history_version") or 0
            )
            if isinstance(settings_row, Mapping)
            else 0,
        )

    return summarized_messages, summary_content


def _resolve_message_steering_flags(
    continue_as_user: Any,
    impersonate_user: Any,
    force_narrate: Any,
) -> tuple[bool, bool, bool, bool]:
    continue_flag = bool(continue_as_user)
    impersonate_flag = bool(impersonate_user)
    narrate_flag = bool(force_narrate)
    had_conflict = continue_flag and impersonate_flag
    if had_conflict:
        # PRD precedence: impersonate wins when both are selected.
        continue_flag = False
        impersonate_flag = True
    return continue_flag, impersonate_flag, narrate_flag, had_conflict


_DEFAULT_CONTINUE_AS_USER_PROMPT = (
    "Continue the user's current thought in the same voice and perspective."
)
_DEFAULT_IMPERSONATE_USER_PROMPT = (
    "Write this reply as if it is authored by the user, in first person, while preserving the user's intent."
)
_DEFAULT_FORCE_NARRATE_PROMPT = "Use narrative prose style for this reply."


def _normalize_message_steering_prompt_overrides(
    prompt_overrides: Any,
) -> dict[str, str]:
    raw_overrides: Mapping[str, Any] | dict[str, Any] = {}
    if hasattr(prompt_overrides, "model_dump"):
        try:
            raw_overrides = prompt_overrides.model_dump(exclude_none=True)
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            raw_overrides = {}
    elif isinstance(prompt_overrides, Mapping):
        raw_overrides = dict(prompt_overrides)

    def _resolve_prompt(raw_value: Any, fallback: str) -> str:
        if not isinstance(raw_value, str):
            return fallback
        normalized = raw_value.strip()
        return normalized or fallback

    return {
        "continue_as_user": _resolve_prompt(
            raw_overrides.get("continue_as_user"),
            _DEFAULT_CONTINUE_AS_USER_PROMPT,
        ),
        "impersonate_user": _resolve_prompt(
            raw_overrides.get("impersonate_user"),
            _DEFAULT_IMPERSONATE_USER_PROMPT,
        ),
        "force_narrate": _resolve_prompt(
            raw_overrides.get("force_narrate"),
            _DEFAULT_FORCE_NARRATE_PROMPT,
        ),
    }


def _build_message_steering_instruction(
    continue_as_user: bool,
    impersonate_user: bool,
    force_narrate: bool,
    prompt_overrides: Any = None,
) -> str:
    prompt_templates = _normalize_message_steering_prompt_overrides(
        prompt_overrides
    )
    instructions: list[str] = []
    if impersonate_user:
        instructions.append(prompt_templates["impersonate_user"])
    elif continue_as_user:
        instructions.append(prompt_templates["continue_as_user"])
    if force_narrate:
        instructions.append(prompt_templates["force_narrate"])
    if not instructions:
        return ""
    return f"Steering instruction (single response): {' '.join(instructions)}"


def _inject_message_steering_instruction(
    messages: list[dict[str, Any]],
    continue_as_user: Any,
    impersonate_user: Any,
    force_narrate: Any,
    prompt_overrides: Any = None,
) -> tuple[list[dict[str, Any]], bool]:
    continue_flag, impersonate_flag, narrate_flag, had_conflict = (
        _resolve_message_steering_flags(
            continue_as_user=continue_as_user,
            impersonate_user=impersonate_user,
            force_narrate=force_narrate,
        )
    )
    instruction = _build_message_steering_instruction(
        continue_as_user=continue_flag,
        impersonate_user=impersonate_flag,
        force_narrate=narrate_flag,
        prompt_overrides=prompt_overrides,
    )
    if not instruction:
        return messages, had_conflict

    steering_message = {"role": "system", "content": instruction}

    # Keep steering scoped to the upcoming turn by inserting before the latest user message.
    for idx in range(len(messages) - 1, -1, -1):
        role = str(messages[idx].get("role", "")).strip().lower()
        if role == "user":
            return [*messages[:idx], steering_message, *messages[idx:]], had_conflict

    return [*messages, steering_message], had_conflict


"""Role mapping provided by Character_Chat utility: map_sender_to_role"""

# ========================================================================
# Chat Session Endpoints
# ========================================================================


async def create_workspace_chat_startup(
    session_data: WorkspaceChatStartupRequest,
    response: Response,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    idempotency_key: str = Header(
        alias="Idempotency-Key", min_length=1, max_length=128, pattern=f"^{STARTUP_IDEMPOTENCY_KEY_PATTERN}$",
    ),
) -> ChatSessionResponse:
    """Accept or replay one committed Workspace chat without legacy/Sync/greeting effects.

    Args:
        session_data: Closed Workspace selection and metadata contract.
        response: Receives 201 for acceptance or 200 and a replay header.
        db: Authenticated owner's ChaCha store; startup owns its idle transaction.
        current_user: Authenticated owner, not mutable writer/device attribution.
        idempotency_key: Bounded retry key; only its owner-bound digest is retained.

    Returns:
        Current chat metadata projected after acceptance has committed.

    Raises:
        HTTPException: Authentication/rate-limit, input, current-access/Persona,
            version/capacity/lifecycle, configuration or storage rejection.
    """
    rate_limiter = get_character_rate_limiter()
    await rate_limiter.check_rate_limit(current_user.id, "chat_create")
    try:
        receipt_limit = int(os.getenv("WORKSPACE_CHAT_STARTUP_RECEIPT_LIMIT_PER_USER", "10000"))
    except ValueError:
        raise HTTPException(503, {"code": "workspace_chat_startup_configuration_invalid"}) from None
    owner_id = str(current_user.id)

    def start_and_project() -> tuple[ChatSessionResponse, bool]:
        """Keep synchronous acceptance and post-commit reads on the same worker."""
        result = _chat_startup.start_workspace_chat(
            db, owner_id=owner_id, request=session_data, idempotency_key=idempotency_key,
            receipt_limit=receipt_limit, chat_limit=rate_limiter._limits.max_chats_per_user,
            title_timestamp=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        )
        # Settle projection-only reads too: cached PostgreSQL handles must be
        # idle before a later startup can own its acceptance transaction.
        with db.transaction():
            projected = _convert_db_conversation_to_response(
                _attach_conversation_assistant_names(db, dict(result.conversation), owner_id),
                resume_state=db.conversation_resume_store.get_roleplay_resume_state(result.conversation["id"]), db=db, user_id=owner_id,
            )
        return projected, result.replayed

    try:
        projected, replayed = await run_in_threadpool(start_and_project)
    except WorkspaceStartupError as error:
        detail = {"code": error.code}
        if error.reason is not None:
            detail["reason"] = error.reason
        raise HTTPException(error.status_code, detail) from None
    except (CharactersRAGDBError, BackendDatabaseError) as error:
        # Driver messages and traceback locals may contain private receipt inputs.
        logger.error("Workspace chat startup database failure")
        raise map_db_error_to_http(
            error, default_detail="Workspace chat startup failed", input_detail="Invalid Workspace chat startup",
            conflict_detail="Workspace chat startup conflict", log_error=False,
        ) from error
    response.status_code = 200 if replayed else 201
    if replayed:
        response.headers["Idempotency-Replayed"] = "true"
    return projected


router.add_api_route(
    "/workspace-startup", create_workspace_chat_startup, methods=["POST"], response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED, summary="Start a Workspace chat with strict retry semantics",
    tags=["Chat Sessions"], dependencies=[Depends(require_expected_user)], route_class_override=WorkspaceStartupRoute,
    responses={200: {
        "description": "Matching accepted replay", "model": ChatSessionResponse,
        "headers": {"Idempotency-Replayed": {"schema": {"type": "string", "enum": ["true"]}}},
    }, 409: {"description": "Startup or replay rejected by current version, binding, admission or lifetime capacity"},
    410: {"description": "The accepted conversation is deleted; the key remains consumed"},
    413: {"description": "Raw startup body exceeds 65536 bytes"},
    429: {"description": "Creation rate limit or Workspace live-chat quota exceeded"}},
)


_CLIENT_CHAT_ID_MESSAGES = {
    CHAT_ID_CONFLICT: "This chat id is already in use. Retry with the original request, or use a new id.",
    CHAT_DELETED: "The chat created with this id is in trash. Restore it, or start a new chat with a new id.",
}


def _client_chat_id_http_error(code: str, status_code: int) -> HTTPException:
    """Describe a refused client chat id without any detail of the existing chat."""
    return HTTPException(
        status_code=status_code,
        detail={"error_code": code, "message": _CLIENT_CHAT_ID_MESSAGES[code]},
    )


def _applied_conversation_object(db: CharactersRAGDB, chat_id: str) -> AppliedServerOriginObject:
    """Describe a stored chat as the ``chat.conversation`` upsert other devices receive."""
    row = db.get_conversation_by_id(chat_id)
    if row is None:
        raise CharactersRAGDBError(f"Chat session {chat_id} is unavailable for Sync capture.")
    return AppliedServerOriginObject(
        domain="chat.conversation",
        operation="upsert",
        object_id=chat_id,
        payload=_conversation_sync_payload(row),
    )


def _publish_client_chat(
    sync_service: SyncV2Service,
    db: CharactersRAGDB,
    *,
    owner_id: str,
    chat_id: str,
    create: Callable[[], str],
) -> str:
    """Run a client-id chat create inside the Sync projection fence and publish the chat.

    The conversation INSERT stays the single place that claims the id and stores
    the create fingerprint, so replay, 409 and 410 mean the same with and without
    Sync v2. The stored chat then reaches other devices as an applied
    ``chat.conversation`` upsert. A chat that is already published is left alone.
    """
    return capture_applied_server_origin_write(
        sync_service,
        user_id=owner_id,
        source="server_api",
        claims=[("chat.conversation", chat_id)],
        write=create,
        describe=lambda created_id: [_applied_conversation_object(db, created_id)],
    )


async def _replay_client_chat(
    db: CharactersRAGDB,
    sync_service: SyncV2Service | None,
    conversation: dict[str, Any],
    owner_id: str,
    response: Response,
    *,
    include_document_record: bool = False,
) -> ChatSessionResponse:
    """Answer a repeated client-id create, first publishing a chat whose Sync capture was lost."""
    if sync_service is not None:
        chat_id = str(conversation["id"])
        try:
            await run_in_threadpool(
                _publish_client_chat, sync_service, db, owner_id=owner_id, chat_id=chat_id, create=lambda: chat_id,
            )
        except SyncStoreError as sync_exc:
            raise _chat_sync_http_error(sync_exc) from sync_exc
    return _client_chat_replay_response(
        db, conversation, owner_id, response, include_document_record=include_document_record,
    )


def _find_client_chat_replay(
    db: CharactersRAGDB, chat_id: str, owner_id: str, fingerprint: str,
) -> dict[str, Any] | None:
    """Return the caller's matching chat for this client id, None if the id is free, or raise 409/410."""
    existing = db.get_conversation_by_id(chat_id, include_deleted=True)
    try:
        replay = resolve_client_chat_replay(existing, owner_id=owner_id, fingerprint=fingerprint)
    except ClientChatIdError as error:
        raise _client_chat_id_http_error(error.code, error.status_code) from None
    return dict(replay) if replay is not None else None


def _client_chat_replay_response(
    db: CharactersRAGDB, conversation: dict[str, Any], owner_id: str, response: Response,
    *, include_document_record: bool = False,
) -> ChatSessionResponse:
    """Return the current state of an already created chat as a 200 replay."""
    response.status_code = status.HTTP_200_OK
    response.headers["Idempotency-Replayed"] = "true"
    logger.debug("Replayed chat session {} for user {}", conversation["id"], owner_id)
    return _convert_db_conversation_to_response(
        _attach_conversation_assistant_names(db, conversation, owner_id),
        resume_state=db.conversation_resume_store.get_roleplay_resume_state(conversation["id"]),
        db=db, user_id=owner_id,
        include_document_record=include_document_record,
    )


@router.post("/", response_model=ChatSessionResponse, status_code=status.HTTP_201_CREATED,
             summary="Create a new chat session", tags=["Chat Sessions"],
             dependencies=[Depends(require_expected_user)],
             responses={
                 200: {
                     "description": "Replay: the same owner repeated a create with this client id and request",
                     "model": ChatSessionResponse,
                     "headers": {"Idempotency-Replayed": {"schema": {"type": "string", "enum": ["true"]}}},
                 },
                 409: {"description": "The client id is taken by a different request or chat"},
                 410: {"description": "The chat created with this client id is in trash; the id stays taken"},
             })
async def create_chat_session(
    session_data: ChatSessionCreate,
    response: Response,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    chat_request: DocumentChatRequest = Depends(get_document_chat_request),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    seed_first_message: bool = Query(False, description="If true, seed the chat with an initial assistant greeting"),
    greeting_strategy: Literal["default", "alternate_random", "alternate_index"] = Query("default", description="How to choose the initial assistant greeting when seeding"),
    alternate_index: Optional[int] = Query(None, ge=0, description="Index for alternate greeting when greeting_strategy=alternate_index"),
):
    """
    Create a new chat session, optionally with a tracked character or persona identity.

    Args:
        session_data: Chat session creation data
        db: Database instance
        chat_request: Authenticated user and optional document target

    Notes:
        This API does not automatically create a first assistant message. Clients
        should POST a first user/assistant message after chat creation. The library
        helper `start_new_chat_session` can seed a first message when used directly.

        With a client ``id`` (D7 P3) the chat is created under that id. The
        same owner repeating the same request (body fields as sent, plus the
        seeding query options) gets the existing chat back with 200 and
        ``Idempotency-Replayed: true``; any other use of the id is 409, and a
        repeat after the chat was trashed is 410. The conversation primary key
        keeps concurrent duplicates to one chat. With an active Sync v2 profile
        the same rules hold, and the new chat is published to the other devices.

    Returns:
        Created chat session details

    Raises:
        HTTPException: 404 if character not found, 409/410 for an unavailable
            client id, 429 if rate limited
    """
    current_user, document = chat_request.user, chat_request.document
    owner_id = str(current_user.id)
    client_chat_id = session_data.id
    create_fingerprint: str | None = None
    sync_service: SyncV2Service | None = None
    try:
        scope = _resolve_chat_scope(session_data.scope_type, session_data.workspace_id)
        if document and scope.scope_type != "global":
            raise document_chat_unavailable()
        from tldw_Server_API.app.core.Chat.assistant_startup import AssistantStartup
        from tldw_Server_API.app.core.Workspaces.assistant_defaults import (
            create_workspace_persona_conversation,
            require_workspace_for_chat_creation,
        )

        if scope.scope_type == "workspace":
            await run_in_threadpool(require_workspace_for_chat_creation, db, scope.workspace_id)
        # Check rate limits
        rate_limiter = get_character_rate_limiter()
        await rate_limiter.check_rate_limit(current_user.id, "chat_create")
        sync_service = _active_chat_sync_service(current_user, scope)
        if document and sync_service is not None:
            raise HTTPException(409, detail={"code": "sync_owner_unsupported", "message": "Document chats cannot be saved with this Sync v2 profile."})
        if client_chat_id is not None:
            create_fingerprint = conversation_create_fingerprint(
                session_data.model_dump(mode="json", exclude_unset=True, exclude={"id"}),
                {
                    "seed_first_message": seed_first_message,
                    "greeting_strategy": greeting_strategy,
                    "alternate_index": alternate_index,
                    **({"document_media_uuid": str(document.media_uuid)} if document else {}),
                },
            )
            # A replay is answered before quota checks: it creates nothing.
            existing = _find_client_chat_replay(db, client_chat_id, owner_id, create_fingerprint)
            if existing is not None:
                return await _replay_client_chat(
                    db, sync_service, existing, owner_id, response, include_document_record=document is not None,
                )
        # Enforce per-user chat count limit (approximate by scanning conversations per character)
        try:
            # Use DB-layer count for efficiency/accuracy. The helper expects
            # the current count (before this create) and rejects when
            # current_chat_count >= max_chats_per_user.
            user_chat_count = db.count_conversations_for_user(
                str(current_user.id),
                scope_type=scope.scope_type,
                workspace_id=scope.workspace_id,
            )
            await rate_limiter.check_chat_limit(current_user.id, user_chat_count)
        except HTTPException:
            # Propagate enforcement failures
            raise
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
            # Fail closed: quota enforcement must work to prevent resource exhaustion
            logger.error("Chat limit enforcement failed, denying request: {}", e)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Quota enforcement unavailable. Please try again later."
            ) from e

        character: dict[str, Any] | None = None
        persona_profile: dict[str, Any] | None = None
        assistant_display_name = "Assistant"

        if session_data.assistant_kind == "persona":
            persona_profile = db.get_persona_profile(session_data.assistant_id or "", user_id=str(current_user.id))
            if not persona_profile:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Persona with ID {session_data.assistant_id} not found",
                )
            assistant_display_name = persona_profile.get("name") or assistant_display_name
        elif session_data.assistant_kind == "character":
            character = db.get_character_card_by_id(session_data.character_id)
            if not character:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Character with ID {session_data.character_id} not found"
                )
            assistant_display_name = character.get("name") or assistant_display_name

        # Validate parent conversation (if any) for ownership and root lineage
        parent_conversation = None
        validated_parent_id: Optional[str] = None
        parent_root_id: Optional[str] = None
        validated_forked_from_message_id: Optional[str] = None
        if session_data.parent_conversation_id:
            parent_conversation = db.get_conversation_by_id(session_data.parent_conversation_id)
            _verify_chat_ownership(
                parent_conversation,
                current_user.id,
                session_data.parent_conversation_id,
                scope,
            )
            if parent_conversation:
                validated_parent_id = parent_conversation.get("id") or session_data.parent_conversation_id
                parent_root_id = parent_conversation.get("root_id") or parent_conversation.get("id")
            # Cross-character forks are intentionally supported; do not enforce a character_id match.

        if session_data.forked_from_message_id:
            if not validated_parent_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="forked_from_message_id requires parent_conversation_id",
                )
            source_message = db.get_message_by_id(session_data.forked_from_message_id)
            if not source_message or source_message.get("conversation_id") != validated_parent_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="forked_from_message_id must belong to parent_conversation_id",
                )
            validated_forked_from_message_id = (
                source_message.get("id") or session_data.forked_from_message_id
            )

        stable_key = server_origin_stable_key(
            source="server_api",
            domain="chat.conversation",
            operation="upsert",
            idempotency_key=idempotency_key,
        )

        # Generate chat ID and title
        chat_id = client_chat_id or (
            server_origin_object_id("chat.conversation", idempotency_key)
            if sync_service is not None
            else None
        ) or str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        if session_data.title:
            title = session_data.title
        elif sync_service is not None and idempotency_key:
            title = f"{assistant_display_name} Chat ({chat_id[-12:]})"
        elif session_data.assistant_kind in {"character", "persona"}:
            title = f"{assistant_display_name} Chat ({timestamp})"
        else:
            title = f"Chat ({timestamp})"

        # Create conversation data
        conv_data = {
            'id': chat_id,
            'character_id': session_data.character_id,
            'assistant_kind': session_data.assistant_kind,
            'assistant_id': session_data.assistant_id,
            'persona_memory_mode': session_data.persona_memory_mode,
            'title': title,
            'root_id': parent_root_id or chat_id,  # Inherit root for forks
            'parent_conversation_id': validated_parent_id,
            'forked_from_message_id': validated_forked_from_message_id,
            'client_id': str(current_user.id),
            'version': 1,
            'state': session_data.state,
            'topic_label': session_data.topic_label,
            'cluster_id': session_data.cluster_id,
            'source': session_data.source,
            'external_ref': session_data.external_ref,
            'scope_type': session_data.scope_type or 'global',
            'workspace_id': session_data.workspace_id,
        }

        created_with_factory = False
        seed_status: Optional[str] = None
        if sync_service is not None and create_fingerprint is not None:
            # A client id is claimed by the conversation INSERT, which also stores the
            # fingerprint. The Sync materializer cannot do either, so the row is
            # written here, inside the Sync fence, and published as an applied envelope.
            def _create_client_chat() -> str:
                native_id = db.add_conversation(conv_data, create_request_fingerprint=create_fingerprint)
                if not native_id:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="Failed to create chat session"
                    )
                return native_id

            try:
                created_id = await run_in_threadpool(
                    _publish_client_chat, sync_service, db,
                    owner_id=owner_id, chat_id=chat_id, create=_create_client_chat,
                )
            except SyncStoreError as sync_exc:
                raise _chat_sync_http_error(sync_exc) from sync_exc
        elif sync_service is not None:
            try:
                capture_server_origin_mutation(
                    sync_service,
                    user_id=str(current_user.id),
                    domain="chat.conversation",
                    operation="upsert",
                    object_id=chat_id,
                    payload=_conversation_sync_payload(conv_data),
                    source="server_api",
                    stable_key=stable_key,
                )
            except Exception as sync_exc:
                raise _chat_sync_http_error(sync_exc) from sync_exc
            created_id = chat_id
        elif character is not None:
            created_id = create_character_conversation(
                db,
                conversation_data=conv_data,
                participant_character_ids=session_data.participant_character_ids,
                prompt_preset_id=session_data.prompt_preset_id,
                memory_by_character_id=session_data.memory_by_character_id,
                provider=session_data.provider,
                model=session_data.model,
                sampling={
                    field: getattr(session_data, field)
                    for field in (
                        "temperature",
                        "top_p",
                        "repetition_penalty",
                        "stop",
                    )
                    if field in session_data.model_fields_set
                }
                or None,
                seed_first_message=seed_first_message,
                greeting_strategy=greeting_strategy,
                greeting_alternate_index=alternate_index,
                assistant_startup=(
                    AssistantStartup(source="fork" if validated_parent_id else "explicit")
                    if scope.scope_type == "workspace" else None
                ),
                create_request_fingerprint=create_fingerprint,
            )
            if seed_first_message:
                created_state = db.conversation_resume_store.get_roleplay_resume_state(created_id)
                snapshot_payload = (
                    (created_state.get("behavior_snapshot") or {}).get("payload")
                    or {}
                )
                snapshot_participants = snapshot_payload.get("participants") or []
                accepted_greeting = (
                    snapshot_participants[0].get("greeting")
                    if snapshot_participants
                    else {}
                )
                seed_status = (
                    "ok"
                    if str((accepted_greeting or {}).get("content") or "").strip()
                    else "no_greeting"
                )
            created_with_factory = True
        elif scope.scope_type == "workspace":
            created_id = create_workspace_persona_conversation(
                db, user_id=str(current_user.id), request=session_data,
                conversation_data=conv_data, title_timestamp=timestamp,
                create_request_fingerprint=create_fingerprint,
            )
        else:
            # Add to database
            new_id = db.add_conversation(conv_data, create_request_fingerprint=create_fingerprint)
            if not new_id:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to create chat session"
                )
            created_id = new_id

        # Retrieve created conversation
        created_conv = db.get_conversation_by_id(created_id)
        if not created_conv:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to retrieve created chat session"
            )

        # Optionally seed the chat with a greeting (first_message or alternate)
        if (
            seed_first_message
            and character is not None
            and sync_service is None
            and not created_with_factory
        ):
            try:
                raw_name = character.get('name') or 'Assistant'
                choice_text: Optional[str] = None
                if greeting_strategy in {"alternate_random", "alternate_index"}:
                    ag = character.get('alternate_greetings')
                    if isinstance(ag, list) and ag:
                        if greeting_strategy == "alternate_random":
                            choice_text = _greeting_random.choice(ag)
                        elif greeting_strategy == "alternate_index" and isinstance(alternate_index, int) and 0 <= alternate_index < len(ag):
                            choice_text = ag[alternate_index]
                if not choice_text:
                    fm = character.get('first_message')
                    if isinstance(fm, str) and fm.strip():
                        choice_text = fm
                if isinstance(choice_text, str) and choice_text.strip():
                    content = choice_text
                    _Character_Chat_Lib_facade.post_message_to_conversation(
                        db=db,
                        conversation_id=created_id,
                        character_name=raw_name,
                        message_content=content,
                        is_user_message=False,
                        owner_user_id=current_user.id,
                    )
                    # Update in-memory message count (best-effort)
                    with contextlib.suppress(_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS):
                        created_conv['message_count'] = (created_conv.get('message_count') or 0) + 1
                    seed_status = "ok"
                else:
                    seed_status = "no_greeting"
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as _seed_err:
                seed_status = "failed"
                logger.warning(f"Failed to seed first message for chat {created_id}: {_seed_err}")
        elif seed_first_message:
            seed_status = "no_greeting"

        if character is not None and sync_service is None and not created_with_factory:
            created_conv = _refresh_created_chat_greetings(db, created_id, created_conv, character)

        if response is not None and seed_status is not None:
            try:
                response.headers["X-Chat-Seed-Status"] = seed_status
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Failed to set X-Chat-Seed-Status header: {}", exc)

        # Log creation
        logger.info(
            "Created chat session {} for {} {} by user {}",
            created_id,
            session_data.assistant_kind,
            session_data.assistant_id,
            current_user.id,
        )

        return _convert_db_conversation_to_response(
            _attach_conversation_assistant_names(
                db,
                created_conv,
                str(current_user.id),
            ),
            resume_state=db.conversation_resume_store.get_roleplay_resume_state(created_id),
            db=db, user_id=str(current_user.id),
            include_document_record=document is not None,
        )

    except HTTPException:
        raise
    except ConflictError as e:
        if (
            create_fingerprint is None
            or getattr(e, "entity", None) != "conversations"
            or getattr(e, "entity_id", None) != client_chat_id
        ):
            logger.error(f"Error creating chat session: {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred while creating chat session"
            ) from e
        # Another request inserted this id after our read. The primary key decided the
        # winner and this creation rolled back, so answer as a replay or a conflict.
        existing = _find_client_chat_replay(db, client_chat_id, owner_id, create_fingerprint)
        if existing is None:
            # Taken by a row the caller cannot see, such as another owner's under PostgreSQL RLS.
            raise _client_chat_id_http_error(CHAT_ID_CONFLICT, status.HTTP_409_CONFLICT) from None
        return await _replay_client_chat(
            db, sync_service, existing, owner_id, response, include_document_record=document is not None,
        )
    except InputError as e:
        logger.warning("Invalid chat-session creation input: {}", e)
        raise map_db_error_to_http(e) from e
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error creating chat session: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while creating chat session"
        ) from e


# ========================================================================
# Local chat import (D7 P8)
# ========================================================================

ChatImportError = conversation_import.ChatImportError
PreparedChatImport = conversation_import.PreparedChatImport

# One import may carry as many image bytes as one message page or one history
# capture can read back, so an imported chat can always be loaded.
MAX_CHAT_IMPORT_IMAGE_BYTES = MAX_CHAT_ATTACHMENT_READ_BYTES
# Every image is decoded once on import. A small file can hold a very large
# picture, so the decoding work is bounded as well: 32 pictures of the largest
# size the message API accepts.
MAX_CHAT_IMPORT_IMAGE_PIXELS = 32 * MAX_IMAGE_PIXELS


def _chat_import_setting(name: str, default: int) -> int:
    """Read a positive integer limit from settings, falling back to its default."""
    try:
        configured = int(app_settings.get(name, default))
    except (TypeError, ValueError):
        return default
    return configured if configured > 0 else default


def _chat_import_limits() -> conversation_import.ChatImportLimits:
    """Apply the limits ordinary message creation applies, plus the import image budget."""
    return conversation_import.ChatImportLimits(
        max_content_chars=_chat_import_setting("MAX_PERSIST_CONTENT_LENGTH", MAX_PERSIST_CONTENT_LENGTH),
        max_image_bytes=_chat_import_setting("MAX_MESSAGE_IMAGE_BYTES", MAX_MESSAGE_IMAGE_BYTES),
        max_total_image_bytes=MAX_CHAT_IMPORT_IMAGE_BYTES,
    )


def _chat_import_image_inspector() -> Callable[[bytes], str]:
    """Return a check for one import that accepts only images the message API can serve back.

    The message API refuses to return a chat page that holds a damaged image, so
    an import runs the same checks up front: one bad image would otherwise make
    the saved chat unreadable. The returned function keeps a running pixel
    total, read from each header before the picture is decoded.
    """
    pixels = 0

    def inspect(data: bytes) -> str:
        """Return the image's MIME type, or refuse it."""
        nonlocal pixels
        mime = _detect_image_mime_type(data)
        if mime is None:
            raise ChatImportError(
                "invalid_image", 422, "An image is not in a supported format (PNG, JPEG, GIF, WebP, BMP or ICO)."
            )
        try:
            pixels += message_image_pixel_count(data)
            if pixels > MAX_CHAT_IMPORT_IMAGE_PIXELS:
                raise ChatImportError(
                    "images_too_large",
                    413,
                    "The pictures in this chat are larger in total than one import may carry.",
                    limit_pixels=MAX_CHAT_IMPORT_IMAGE_PIXELS,
                )
            _complete_message_images({"images": [{"image_data": data, "image_mime_type": mime}]})
        except HTTPException as error:
            if error.status_code == status.HTTP_413_CONTENT_TOO_LARGE:
                raise ChatImportError("image_too_large", 413, "An image is larger than the server allows.") from None
            raise ChatImportError("invalid_image", 422, "An image is damaged or cannot be decoded.") from None
        return mime

    return inspect


def _find_chat_import_replay(
    db: CharactersRAGDB, prepared: PreparedChatImport, owner_id: str,
) -> dict[str, Any] | None:
    """Return the caller's matching imported chat, None if the id is free, or raise 409/410."""
    existing, stored_fingerprint = db.chat_imports.get_import_state(prepared.conversation_id)
    replay = conversation_import.resolve_import_replay(
        existing, owner_id=owner_id, stored_fingerprint=stored_fingerprint, fingerprint=prepared.fingerprint
    )
    return dict(replay) if replay is not None else None


def _resolve_chat_import_lineage(
    db: CharactersRAGDB, prepared: PreparedChatImport, owner_id: str,
) -> dict[str, Any]:
    """Check the assistant binding and fork lineage against the caller's own data.

    A parent that is missing, in trash or owned by someone else is reported the
    same way, so the answer says nothing about other accounts.
    """
    conversation = prepared.conversation
    kind = conversation["assistant_kind"]
    if kind == "persona" and not db.get_persona_profile(conversation["assistant_id"] or "", user_id=owner_id):
        raise ChatImportError("persona_not_found", 404, "The persona this chat is bound to was not found.")
    if kind == "character" and not db.get_character_card_by_id(conversation["character_id"]):
        raise ChatImportError("character_not_found", 404, "The character this chat is bound to was not found.")

    lineage: dict[str, Any] = {
        "root_id": prepared.conversation_id,
        "parent_conversation_id": None,
        "forked_from_message_id": None,
    }
    parent_id = conversation["parent_conversation_id"]
    if parent_id is None:
        return lineage
    parent = db.get_conversation_by_id(parent_id)
    if (
        not parent
        or str(parent.get("client_id") or "").strip() != owner_id
        or (parent.get("scope_type") or "global") != "global"
    ):
        raise ChatImportError(
            "parent_conversation_not_found",
            404,
            "The chat this one was forked from is not on the server. Save that chat first, or import without it.",
        )
    lineage.update(root_id=parent.get("root_id") or parent["id"], parent_conversation_id=parent["id"])
    fork_message_id = conversation["forked_from_message_id"]
    if fork_message_id is not None:
        source = db.get_message_by_id(fork_message_id)
        if not source or source.get("conversation_id") != parent["id"]:
            raise ChatImportError(
                "invalid_fork_source", 422, "forked_from_message_id must be a message of the parent chat."
            )
        lineage["forked_from_message_id"] = source["id"]
    return lineage


def _project_imported_chat(
    db: CharactersRAGDB, conversation_id: str, owner_id: str, include_document_record: bool = False,
) -> ChatSessionResponse:
    """Return the current state of an imported chat."""
    conversation = db.get_conversation_by_id(conversation_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve imported chat session",
        )
    return _convert_db_conversation_to_response(
        _attach_conversation_assistant_names(db, dict(conversation), owner_id),
        resume_state=db.conversation_resume_store.get_roleplay_resume_state(conversation_id),
        db=db, user_id=owner_id,
        include_document_record=include_document_record,
    )


async def import_chat_session(
    import_data: ChatImportRequest,
    response: Response,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    document: DocumentChatQuery = None,
) -> ChatSessionResponse:
    """Save a chat that exists only on a device to the signed-in account, losslessly (D7 P8).

    The body is one conversation and its whole message graph. Conversation and
    message ids, parent links, roles, text, timestamps and images are stored as
    sent, in one transaction: either the whole chat is imported or nothing is.
    Timestamps are never replaced with the time of the import. The result is an
    ordinary server chat that can be read, branched and continued.

    Ownership: the chat always goes to the authenticated account, in the global
    chat scope. The body has no owner, scope, version or deleted field, and any
    unknown field is refused.

    Idempotency: the same owner repeating the same import gets the existing
    chat back with 200 and ``Idempotency-Replayed: true``, even after the chat
    was renamed, edited or continued. Any other use of the id is 409
    ``chat_id_conflict``; a repeat after the chat was trashed is 410
    ``chat_deleted``; a message id already used on the server is 409
    ``message_id_conflict``.

    Compared with sending the messages one by one:

    * Text, role, per-message size and image limits are the same as
      ``POST /chats/{chat_id}/messages``. Images are additionally decoded once,
      as the message API does when it returns them, and one import is limited
      in total image bytes and total image pixels.
    * Moderation is not run, as on that route: it applies to generation.
    * One import counts once against the chat-creation rate limit, not once per
      message. The per-chat message limit applies and is checked before
      anything is decoded; the chat count quota applies to new imports.
    * No greeting is seeded, no auto-tagging is scheduled and no character
      behavior snapshot is taken: the import is exactly the messages sent.
    * Generation metadata is accepted only for assistant messages and only the
      allow-listed keys; an empty message is refused.

    Sync v2: refused with 409 ``sync_chat_import_unsupported`` while a Sync v2
    profile is active. Sync envelopes are written one mutation at a time and
    carry no images or generation metadata, so an import through them would be
    neither atomic nor lossless.

    Args:
        import_data: The conversation and its messages.
        response: Receives 200 and the replay header for a repeated import.
        db: The authenticated owner's ChaCha store.
        current_user: The authenticated owner of the imported chat.

    Returns:
        The imported chat, or the existing chat on a replay.

    Raises:
        HTTPException: 403 for the message or chat quota, 404 for an unknown
            character, persona or fork parent, 409/410 as above, 413 for a
            message, image or image total that is too large, 422 for an invalid
            graph, metadata, timestamp or image, 429 when rate limited.
    """
    owner_id = str(current_user.id)
    rate_limiter = get_character_rate_limiter()
    await rate_limiter.check_rate_limit(current_user.id, "chat_create")
    try:
        if _active_chat_sync_service(current_user, ConversationScopeParams()) is not None:
            raise ChatImportError(
                "sync_chat_import_unsupported",
                409,
                "Saving a local chat to the server is not supported while Sync v2 is active.",
            )
        limits = rate_limiter._limits
        # Checked on the count alone, before any text or image is examined.
        try:
            await rate_limiter.check_message_limit(import_data.id, len(import_data.messages))
        except HTTPException as error:
            raise ChatImportError(
                "message_limit_exceeded", error.status_code, str(error.detail), limit=limits.max_messages_per_chat
            ) from None
        request_body = import_data.model_dump()
        for source, message in zip(import_data.messages, request_body["messages"], strict=True):
            if source.document_chat_sources_v1 is None:
                continue
            if document is None or source.role != "assistant":
                raise ChatImportError(
                    "invalid_document_chat_sources", 422, "Document sources require a document-scoped assistant reply."
                )
            try:
                message["document_chat_sources_v1"] = validate_document_chat_citations(
                    source.document_chat_sources_v1, document.media_uuid,
                )
            except ValueError as error:
                raise ChatImportError("invalid_document_chat_sources", 422, str(error)) from None
        prepared = await run_in_threadpool(
            conversation_import.prepare_chat_import,
            request_body,
            limits=_chat_import_limits(),
            now=datetime.now(timezone.utc),
            inspect_image=_chat_import_image_inspector(),
            content_length=_content_length_for_guardrails,
            **({"document_media_uuid": str(document.media_uuid)} if document else {}),
        )
        chat_id = prepared.conversation_id

        # A replay is answered before the chat quota is checked: it creates nothing.
        if await run_in_threadpool(_find_chat_import_replay, db, prepared, owner_id) is not None:
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotency-Replayed"] = "true"
            logger.debug("Replayed chat import {} for user {}", chat_id, owner_id)
            return await run_in_threadpool(_project_imported_chat, db, chat_id, owner_id, document is not None)

        try:
            chat_count = await run_in_threadpool(
                db.count_conversations_for_user, owner_id, scope_type="global", workspace_id=None
            )
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as error:
            # Fail closed: quota enforcement must work to prevent resource exhaustion.
            logger.error("Chat limit enforcement failed, denying import: {}", error)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Quota enforcement unavailable. Please try again later.",
            ) from error
        try:
            await rate_limiter.check_chat_limit(current_user.id, chat_count)
        except HTTPException as error:
            raise ChatImportError(
                "chat_limit_exceeded", error.status_code, str(error.detail), limit=limits.max_chats_per_user
            ) from None

        lineage = await run_in_threadpool(_resolve_chat_import_lineage, db, prepared, owner_id)
        try:
            await run_in_threadpool(
                db.chat_imports.import_conversation,
                {**prepared.conversation, **lineage, "id": chat_id},
                prepared.messages,
                owner_client_id=owner_id,
                request_fingerprint=prepared.fingerprint,
            )
        except ConflictError as error:
            if getattr(error, "entity", None) == "messages":
                raise ChatImportError(
                    conversation_import.MESSAGE_ID_CONFLICT,
                    409,
                    "A message id in this chat is already in use on the server.",
                    message_id=getattr(error, "entity_id", None),
                ) from None
            # Another request imported this id after our read, or a chat the caller cannot see
            # holds it. The primary key decided, and this import rolled back.
            if await run_in_threadpool(_find_chat_import_replay, db, prepared, owner_id) is None:
                raise conversation_import.chat_id_conflict() from None
            response.status_code = status.HTTP_200_OK
            response.headers["Idempotency-Replayed"] = "true"
            return await run_in_threadpool(_project_imported_chat, db, chat_id, owner_id, document is not None)

        logger.info(
            "Imported chat session {} with {} messages for user {}", chat_id, len(prepared.messages), owner_id
        )
        return await run_in_threadpool(_project_imported_chat, db, chat_id, owner_id, document is not None)
    except ChatImportError as error:
        raise HTTPException(status_code=error.status_code, detail=error.detail()) from None
    except HTTPException:
        raise
    except InputError as e:
        logger.warning("Invalid chat import input: {}", e)
        raise map_db_error_to_http(e) from e
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error importing chat session: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while importing chat session"
        ) from e


router.add_api_route(
    "/import", import_chat_session, methods=["POST"], response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED, summary="Import a local chat with its whole message graph",
    tags=["Chat Sessions"], dependencies=[Depends(require_expected_user)], route_class_override=ChatImportRoute,
    responses={
        200: {
            "description": "Replay: the same owner repeated this import",
            "model": ChatSessionResponse,
            "headers": {"Idempotency-Replayed": {"schema": {"type": "string", "enum": ["true"]}}},
        },
        403: {"description": "The chat has more messages than a chat may hold, or the chat quota is used up"},
        404: {"description": "The character, persona or fork parent named by the import was not found"},
        409: {"description": "The chat id or a message id is already in use, or Sync v2 is active"},
        410: {"description": "The chat imported with this id is in trash; the id stays taken"},
        413: {"description": "The body, a message, an image or the images in total are too large"},
        422: {"description": "The message graph, metadata, a timestamp or an image is not valid"},
        429: {"description": "Chat creation rate limit exceeded"},
    },
)


# ========================================================================
# Preset Editor Endpoints (PRD 2 Stage B2)
# NOTE: These must be registered BEFORE /{chat_id} to avoid path capture.
# ========================================================================

# Template tokens available in custom presets
_PRESET_TEMPLATE_TOKENS = [
    PresetTokenInfo(token="{{char}}", description="Character name"),  # nosec B106
    PresetTokenInfo(token="{{user}}", description="User/player name"),  # nosec B106
    PresetTokenInfo(token="{{description}}", description="Character description field"),  # nosec B106
    PresetTokenInfo(token="{{personality}}", description="Character personality field"),  # nosec B106
    PresetTokenInfo(token="{{scenario}}", description="Character scenario field"),  # nosec B106
    PresetTokenInfo(token="{{system_prompt}}", description="Character system prompt field"),  # nosec B106
    PresetTokenInfo(token="{{message_example}}", description="Character example messages"),  # nosec B106
    PresetTokenInfo(token="{{post_history}}", description="Post-history instructions"),  # nosec B106
]

# Built-in preset metadata (non-deletable)
_BUILTIN_PRESETS = [
    PresetDetail(
        preset_id="default",
        name="Default",
        builtin=True,
        section_order=["identity", "description", "personality", "scenario", "system_prompt"],
        section_templates={
            "identity": "You are {{char}}.",
            "description": "{{description}}",
            "personality": "{{personality}}",
            "scenario": "{{scenario}}",
            "system_prompt": "{{system_prompt}}",
        },
    ),
    PresetDetail(
        preset_id="st_default",
        name="SillyTavern Default",
        builtin=True,
        section_order=["identity", "system_prompt", "description", "personality", "scenario", "message_example", "post_history"],
        section_templates={
            "identity": "You are {{char}}.",
            "system_prompt": "{{system_prompt}}",
            "description": "Description:\n{{description}}",
            "personality": "Personality:\n{{personality}}",
            "scenario": "Scenario:\n{{scenario}}",
            "message_example": "Example dialogue:\n{{message_example}}",
            "post_history": "Post-history instructions:\n{{post_history}}",
        },
    ),
]


@router.get(
    "/presets/tokens",
    summary="List available template tokens for custom presets",
    tags=["Presets"],
)
async def list_preset_tokens(
    current_user: User = Depends(get_request_user),
):
    """Return the list of template tokens that can be used in custom preset templates."""
    return {"tokens": _PRESET_TEMPLATE_TOKENS}


@router.get(
    "/presets",
    response_model=PresetListResponse,
    summary="List prompt presets",
    tags=["Presets"],
)
async def list_presets(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Return built-in and user-defined prompt presets."""
    all_presets: list[PresetDetail] = list(_BUILTIN_PRESETS)

    # Load user-defined presets from DB
    try:
        rows = db.list_prompt_presets()
        for row in rows:
            all_presets.append(PresetDetail(
                preset_id=row["preset_id"],
                name=row["name"],
                builtin=False,
                section_order=row.get("section_order", []),
                section_templates=row.get("section_templates", {}),
                created_at=row.get("created_at"),
                updated_at=row.get("updated_at"),
            ))
    except Exception as exc:
        logger.debug("Could not load user presets (table may not exist yet): {}", exc)

    return PresetListResponse(presets=all_presets)


@router.post(
    "/presets",
    response_model=PresetDetail,
    status_code=status.HTTP_201_CREATED,
    summary="Create a custom prompt preset",
    responses={409: {"description": "An active or deleted custom preset already uses this ID."}},
    tags=["Presets"],
)
async def create_preset(
    body: PresetCreate = Body(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Create a custom preset. Deleted preset IDs remain reserved."""
    try:
        created = db.upsert_prompt_preset(
            preset_id=body.preset_id,
            name=body.name,
            section_order=body.section_order,
            section_templates=body.section_templates,
            create_only=True,
        )
    except ConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Preset ID is already in use") from exc
    if not created:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create prompt preset",
        )
    return PresetDetail(
        preset_id=body.preset_id,
        name=body.name,
        builtin=False,
        section_order=body.section_order,
        section_templates=body.section_templates,
    )


@router.put(
    "/presets/{preset_id}",
    response_model=PresetDetail,
    summary="Update a custom prompt preset",
    tags=["Presets"],
)
async def update_preset(
    preset_id: str = Path(..., description="Preset identifier"),
    body: PresetUpdate = Body(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Update an existing user-defined prompt preset. Cannot modify built-in presets."""
    if preset_id in ("default", "st_default"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Cannot modify built-in presets",
        )

    existing = db.get_prompt_preset(preset_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{preset_id}' not found",
        )

    name = body.name if body.name is not None else existing["name"]
    section_order = body.section_order if body.section_order is not None else existing.get("section_order", [])
    section_templates = body.section_templates if body.section_templates is not None else existing.get("section_templates", {})

    updated_ok = db.upsert_prompt_preset(
        preset_id=preset_id,
        name=name,
        section_order=section_order,
        section_templates=section_templates,
    )
    if not updated_ok:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update preset '{preset_id}'",  # nosec B608
        )
    updated = db.get_prompt_preset(preset_id)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load updated preset '{preset_id}'",
        )
    return PresetDetail(
        preset_id=preset_id,
        name=updated["name"],
        builtin=False,
        section_order=updated.get("section_order", []),
        section_templates=updated.get("section_templates", {}),
        created_at=updated.get("created_at"),
        updated_at=updated.get("updated_at"),
    )


@router.delete(
    "/presets/{preset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a custom prompt preset",
    tags=["Presets"],
)
async def delete_preset(
    preset_id: str = Path(..., description="Preset identifier"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Delete a user-defined preset. Cannot delete built-in presets."""
    if preset_id in ("default", "st_default"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Cannot delete built-in presets",
        )

    existing = db.get_prompt_preset(preset_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Preset '{preset_id}' not found",
        )

    deleted = db.delete_prompt_preset(preset_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete preset '{preset_id}'",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ========================================================================
# Chat Session Detail Endpoints
# ========================================================================


@router.get("/{chat_id}", response_model=ChatSessionResponse,
            summary="Get chat session details", tags=["Chat Sessions"],
            dependencies=[Depends(require_expected_user)])
async def get_chat_session(
    chat_id: str = Path(..., description="Chat session ID"),
    include_settings: bool = Query(
        False,
        description="Include per-chat settings payload in the response.",
    ),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    document: DocumentChatQuery = None,
):
    """
    Get details of a specific chat session.

    Args:
        chat_id: Chat session ID
        db: Database instance
        current_user: Authenticated user

    Returns:
        Chat session details

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized
    """
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        conversation = db.get_conversation_by_id(chat_id)
        if document and (
            not conversation or str(conversation["client_id"]) != str(current_user.id)
            or conversation["scope_type"] != "global" or scope.scope_type != "global"
        ):
            raise document_chat_unavailable()
        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)
        resume_state = db.conversation_resume_store.get_roleplay_resume_state(chat_id)

        settings_payload: Optional[dict[str, Any]] = None
        if include_settings:
            settings_payload = _public_chat_settings(
                resume_state.get("settings")
            )

        return _convert_db_conversation_to_response(
            _attach_conversation_assistant_names(
                db,
                conversation,
                str(current_user.id),
            ),
            settings=settings_payload,
            resume_state=resume_state,
            db=db, user_id=str(current_user.id),
            include_document_record=document is not None,
        )

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error getting chat session {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving chat session"
        ) from e


@router.get(
    "/{chat_id}/research-runs",
    response_model=ChatLinkedResearchRunsListResponse,
    summary="List deep research runs linked to a chat session",
    tags=["Chat Sessions"],
)
async def list_chat_linked_research_runs(
    chat_id: str = Path(..., description="Chat session ID"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    research_service: ResearchService = Depends(_get_research_service),
):
    """Return compact deep research run status rows linked to the chat thread."""
    try:
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id)

        runs = research_service.list_chat_linked_runs(
            owner_user_id=str(current_user.id),
            chat_id=chat_id,
            terminal_limit=10,
        )
        return ChatLinkedResearchRunsListResponse(runs=runs)

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error listing linked research runs for chat {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while retrieving linked research runs",
        ) from e


@router.get("/{chat_id}/context", summary="Get chat context for completions", tags=["Chat Sessions"])
async def get_chat_context(
    chat_id: str = Path(..., description="Chat session ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """Return chat context formatted for chat completions."""
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        conversation = db.get_conversation_by_id(chat_id)
        if not conversation:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Chat session {chat_id} not found")

        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

        settings_row = db.get_conversation_settings(chat_id)
        history_messages, attachment_urls = await run_in_threadpool(
            _chat_message_images.read_messages_with_images, db, chat_id, limit=1000, for_completions=True,
        )
        history_messages = [m for m in history_messages if not m.get('deleted')]
        turn_context = _resolve_chat_turn_context(
            db=db,
            conversation=conversation,
            settings_row=settings_row,
            history_messages=history_messages,
        )
        character = turn_context.get("active_character") or {}
        char_name = turn_context.get("active_character_name") or "Unknown"
        participant_aliases = turn_context.get("participant_aliases") or set()
        primary_character_name = turn_context.get("primary_character_name")
        user_name = conversation.get('user_name', 'User')

        messages = history_messages
        # Map DB messages to chat-completions messages with normalized roles
        formatted = []
        for m in messages:
            role = _map_sender_to_role_with_participants(
                m.get('sender'),
                primary_character_name,
                participant_aliases,
            )
            content = _safe_replace_placeholders(m.get('content'), char_name, user_name)
            formatted.append({"role": role, "content": format_message_content(content, attachment_urls.get(m["id"], []), m.get("image_details"))})

        # If no messages, include first_message as an initial assistant message (with placeholders resolved)
        if not formatted and character.get('first_message'):
            fm = _safe_replace_placeholders(character.get('first_message'), char_name, user_name)
            formatted.append({"role": "assistant", "content": fm})

        return {"character_name": char_name, "messages": formatted}

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error getting chat context for {chat_id}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An unexpected error occurred while retrieving chat context") from e


@router.post(
    "/{chat_id}/complete",
    summary="Legacy completion endpoint with simple rate limit",
    tags=["Chat Sessions"],
    deprecated=True,
    description=(
        "DEPRECATED: The request body for this endpoint is ignored and will be rejected in a future release. "
        "Call this endpoint without a body. Prefer /{chat_id}/completions or /{chat_id}/complete-v2."
    ),
)
async def complete_chat_legacy(
    chat_id: str = Path(..., description="Chat session ID"),
    body: Optional[dict[str, Any]] = Body(
        default=None,
        description=(
            "DEPRECATED: Request body is ignored. This parameter will be removed and non-empty bodies will be rejected (422) in a future release."
        ),
    ),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    response: Response = None,
):
    """Legacy completion endpoint used by tests to validate rate limiting.

    Applies a very small per-conversation throttle when TEST_MODE=true so that
    burst requests trigger HTTP 429 as expected by tests.
    """
    try:
        # Validate chat ownership
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id)

        # Per-minute completion limiter (global per-user)
        rate_limiter = get_character_rate_limiter()
        await rate_limiter.check_chat_completion_rate(current_user.id)

        # Deprecation headers for clients; also used if we reject a non-empty body.
        dep_headers = build_deprecation_headers(
            f"/api/v1/chats/{chat_id}/complete-v2",
            default_sunset_days=90,
        )
        try:
            if response is not None:
                for k, v in dep_headers.items():
                    response.headers[k] = v
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Non-fatal: failed to set deprecation headers for chat {}: {}",
                chat_id,
                exc,
            )

        # If a non-empty body was provided, reject with 422 and include deprecation headers
        if isinstance(body, dict) and body:
            logger.warning("Legacy /complete rejected non-empty body; clients must omit the request body.")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Request body is deprecated and must be omitted. Use /{chat_id}/complete-v2 or /{chat_id}/completions.",
                headers=dep_headers,
            )

        # Test-mode throttle: 5 requests per second per (user, chat)
        key = f"{current_user.id}:{chat_id}"
        allowed = await _complete_windows.check_and_record(
            key,
            max_hits=5,
            window_seconds=1.0,
        )
        if not allowed:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded for chat completion")

        # Return a minimal success payload
        return {"status": "ok", "chat_id": chat_id}

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error in legacy complete for {chat_id}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An unexpected error occurred during completion") from e


def _reject_session_workspace_scope(request: Request) -> None:
    """Allow the global client form, rejecting unsupported or ambiguous scope."""
    if request.query_params.getlist("scope_type") not in ([], ["global"]) or "workspace_id" in request.query_params:
        raise HTTPException(status_code=422, detail={"code": "session_scope_unsupported"})


@router.post("/{chat_id}/completions", response_model=CharacterChatCompletionPrepResponse,
             summary="Prepare messages for chat completion (rate-limited)", tags=["Chat Sessions"],
             dependencies=[Depends(_reject_session_workspace_scope)])
async def prepare_chat_completion(
    chat_id: str = Path(..., description="Chat session ID"),
    body: CharacterChatCompletionPrepRequest = None,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """Prepare chat messages for use with the main Chat API, enforcing per-minute completion limits.

    This endpoint does not call an LLM. It returns messages formatted for
    POST /api/v1/chat/completions and applies the per-minute completion limiter.
    """
    try:
        body = body or CharacterChatCompletionPrepRequest()

        # Validate chat ownership
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id)

        if require_current_persona(db, owner_id=str(current_user.id), conversation=conversation) is not None:
            raise HTTPException(status_code=409, detail={"code": "persona_session_generation_unsupported"})

        # Per-minute completion limiter (global per-user)
        rate_limiter = get_character_rate_limiter()
        await rate_limiter.check_chat_completion_rate(current_user.id)

        # Build messages
        user_name = conversation.get('user_name', 'User')
        include_ctx = bool(body.include_character_context)
        # Fields are validated by Pydantic; avoid redundant int() casting
        limit = body.limit
        offset = body.offset
        settings_row = _get_completion_settings_row(
            db,
            chat_id,
            owner_user_id=str(current_user.id),
        )

        messages, attachment_urls = await run_in_threadpool(
            _chat_message_images.read_messages_with_images, db, chat_id, limit=limit, offset=offset, for_completions=True,
        )
        # Filter deleted
        messages = [m for m in messages if not m.get('deleted')]
        paginated = messages
        history_messages = db.get_messages_for_conversation(chat_id, limit=1000, offset=0) or []
        history_messages = [m for m in history_messages if not m.get('deleted')]

        turn_context = _resolve_chat_turn_context(
            db=db,
            conversation=conversation,
            settings_row=settings_row,
            history_messages=history_messages,
            directed_character_id=body.directed_character_id,
        )
        if (
            body.directed_character_id is not None
            and not turn_context.get("directed_character_applied")
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="directed_character_id must reference a selected participant in this chat",
            )
        character = turn_context.get("active_character") or {}
        character_name = turn_context.get("active_character_name")
        char_label = character_name or "Assistant"
        participant_aliases = turn_context.get("participant_aliases") or set()
        primary_character_name = turn_context.get("primary_character_name")
        summary_content = ""
        paginated, summary_content = _apply_auto_summary_to_prompt_messages(
            db=db,
            chat_id=chat_id,
            settings_row=settings_row,
            prompt_messages=paginated,
            offset=offset,
            primary_character_name=primary_character_name or "",
            participant_aliases=participant_aliases,
            char_name=char_label,
            user_name=user_name,
        )

        prep_settings = _extract_settings(settings_row)
        effective_preset = _resolve_effective_prompt_preset(
            prep_settings,
            character,
            request_preset=body.prompt_preset,
            db=db,
        )

        formatted: list[dict[str, Any]] = []
        if include_ctx and character and offset == 0:
            sys_text = _build_system_prompt_for_preset(
                db=db,
                character=character,
                char_name=char_label,
                user_name=user_name,
                preset_id=effective_preset,
            )
            sys_text = append_character_emote_prompt_instruction(sys_text, character)
            if sys_text.strip():
                formatted.append({"role": "system", "content": sys_text.strip()})
        if summary_content:
            formatted.append(
                {"role": "system", "content": f"Conversation summary:\n{summary_content}"}
            )

        for msg in paginated:
            formatted.append({
                "role": _map_sender_to_role_with_participants(
                    msg.get('sender'),
                    primary_character_name,
                    participant_aliases,
                ),
                "content": format_message_content(
                    _safe_replace_placeholders(msg.get('content'), char_label, user_name),
                    attachment_urls.get(msg["id"], []),
                    msg.get("image_details"),
                )
            })

        if body.append_user_message:
            formatted.append({"role": "user", "content": body.append_user_message})

        formatted = _inject_character_scoped_greeting_from_settings(
            formatted,
            settings_row=settings_row,
            turn_context=turn_context,
            history_messages=history_messages,
            user_name=user_name,
        )
        formatted = _inject_author_note_from_settings(
            formatted,
            settings_row=settings_row,
            character=character,
            char_name=char_label,
            user_name=user_name,
        )
        formatted = _inject_character_memory_from_db(
            formatted,
            db=db,
            user_id=str(current_user.id),
            character_id=str(turn_context.get("active_character_id") or conversation.get("character_id", "")),
            char_name=char_label,
            user_name=user_name,
        )
        formatted, steering_conflict = _inject_message_steering_instruction(
            formatted,
            continue_as_user=body.continue_as_user,
            impersonate_user=body.impersonate_user,
            force_narrate=body.force_narrate,
            prompt_overrides=body.message_steering_prompts,
        )
        if steering_conflict:
            logger.debug(
                "Steering conflict resolved for chat {} in /completions prep: impersonate_user overrides continue_as_user",
                chat_id,
            )

        return CharacterChatCompletionPrepResponse(
            chat_id=chat_id,
            character_id=turn_context.get("active_character_id") or conversation['character_id'],
            character_name=character_name,
            messages=formatted,
            total=len(messages)
        )

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error preparing completion for {chat_id}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An unexpected error occurred while preparing completion") from e


# ── Token budget constants for supplemental prompt sections ──────────
_TOKEN_BUDGET_TOTAL = 1200
_TOKEN_BUDGET_GREETING = 120
_TOKEN_BUDGET_AUTHOR_NOTE = 240
_TOKEN_BUDGET_PRESET = 180
_TOKEN_BUDGET_STEERING = 120
_TOKEN_BUDGET_LOREBOOK = 420
_TOKEN_BUDGET_WORLD_BOOK = 240
_PERSONA_PREVIEW_MAX_ID_CHARS = 128
_PERSONA_PREVIEW_MAX_TEXT_CHARS = 160
_PERSONA_PREVIEW_MAX_ITEMS = 20
_PERSONA_PREVIEW_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")

# Priority order for truncation (highest priority first)
_TRUNCATION_PRIORITY = [
    "preset",
    "author_note",
    "message_steering",
    "lorebook",
    "world_book",
    "greeting",
]

_PREVIEW_CONFLICT_EXAMPLES = [
    "Preset sets temperature=0.7; later section sets temperature=0.2 -> effective temperature=0.2.",
    'Preset directive "Speak tersely"; later directive "Be verbose" -> later directive replaces earlier.',
    "Appendable source blocks concatenate only when both sides are appendable.",
]

_CONTRADICTORY_DIRECTIVE_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("speak tersely", "be verbose", "Conflicting directives detected (terse vs verbose)."),
    ("concise", "detailed", "Conflicting directives detected (concise vs detailed)."),
    ("formal", "casual", "Conflicting directives detected (formal vs casual)."),
)


def _normalize_persona_preview_id(value: Any, *, default: str = "none") -> str:
    """Return a bounded identifier for persona prompt-preview diagnostics."""
    raw_value = str(value or "").strip()
    if not raw_value:
        return default
    if (
        len(raw_value) <= _PERSONA_PREVIEW_MAX_ID_CHARS
        and _PERSONA_PREVIEW_SAFE_ID_RE.fullmatch(raw_value)
    ):
        return raw_value
    digest = hashlib.sha256(raw_value.encode("utf-8")).hexdigest()[:16]
    return f"hash:{digest}"


def _truncate_persona_preview_text(value: Any) -> str:
    """Return a compact text preview for prompt-preview diagnostics."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= _PERSONA_PREVIEW_MAX_TEXT_CHARS:
        return text
    return f"{text[:_PERSONA_PREVIEW_MAX_TEXT_CHARS].rstrip()}..."


def _selected_persona_preview_reason(exemplar: dict[str, Any]) -> str:
    """Return a bounded reason for a selected persona exemplar."""
    bucket = _normalize_persona_preview_id(
        exemplar.get("selection_bucket") or exemplar.get("kind"),
        default="selected",
    )
    if bucket == "selected":
        return bucket
    return _normalize_persona_preview_id(f"{bucket}_selected")


def _build_persona_preview_assembly(
    *,
    conversation: dict[str, Any],
    exemplars: list[dict[str, Any]],
    requested_scenario_tags: list[str] | None = None,
    requested_tone: str | None = None,
    current_turn_text: str | None = None,
    conflicting_capability_tags: list[str] | None = None,
) -> PersonaExemplarPromptAssembly | None:
    """Build shared persona exemplar preview assembly for persona-backed chats."""
    if conversation.get("assistant_kind") != "persona":
        return None

    persona_id = str(conversation.get("assistant_id") or "").strip()
    if not persona_id:
        return None

    return assemble_persona_exemplar_prompt(
        persona_id=persona_id,
        exemplars=exemplars,
        requested_scenario_tags=requested_scenario_tags,
        requested_tone=requested_tone,
        current_turn_text=current_turn_text,
        conflicting_capability_tags=conflicting_capability_tags,
    )


def _build_persona_preview_sections(
    *,
    conversation: dict[str, Any],
    exemplars: list[dict[str, Any]],
    requested_scenario_tags: list[str] | None = None,
    requested_tone: str | None = None,
    current_turn_text: str | None = None,
    conflicting_capability_tags: list[str] | None = None,
) -> list[tuple[str, str, int]]:
    """Build persona exemplar preview sections using the shared assembly helper."""
    assembly = _build_persona_preview_assembly(
        conversation=conversation,
        exemplars=exemplars,
        requested_scenario_tags=requested_scenario_tags,
        requested_tone=requested_tone,
        current_turn_text=current_turn_text,
        conflicting_capability_tags=conflicting_capability_tags,
    )
    if assembly is None:
        return []
    return assembly.sections


def _build_persona_preview_context(
    *,
    conversation: dict[str, Any],
    assembly: PersonaExemplarPromptAssembly | None,
    current_turn_source: str,
    current_turn_text: str | None,
) -> dict[str, Any]:
    """Build a bounded effective-context preview for persona-backed prompt assembly."""
    if conversation.get("assistant_kind") != "persona":
        return {"active": False, "reason": "not_persona_chat"}

    persona_id = str(conversation.get("assistant_id") or "").strip()
    if not persona_id:
        return {"active": False, "reason": "missing_persona_id"}

    selected_exemplar_ids: list[str] = []
    selected_exemplars: list[dict[str, str]] = []
    rejected_exemplars: list[dict[str, str]] = []
    section_names: list[str] = []
    if assembly is not None:
        section_names = [
            _normalize_persona_preview_id(name)
            for name, _, _ in assembly.sections[:_PERSONA_PREVIEW_MAX_ITEMS]
        ]
        selected_exemplar_ids = [
            _normalize_persona_preview_id(item.get("id"))
            for item in assembly.selected_exemplars[:_PERSONA_PREVIEW_MAX_ITEMS]
            if item.get("id")
        ]
        selected_exemplars = [
            {
                "id": _normalize_persona_preview_id(item.get("id")),
                "reason": _selected_persona_preview_reason(item),
            }
            for item in assembly.selected_exemplars[:_PERSONA_PREVIEW_MAX_ITEMS]
            if item.get("id")
        ]
        rejected_exemplars = [
            {
                "id": _normalize_persona_preview_id(item.get("id")),
                "reason": _normalize_persona_preview_id(item.get("reason"), default="unspecified"),
            }
            for item in assembly.rejected_exemplars[:_PERSONA_PREVIEW_MAX_ITEMS]
            if item.get("id")
        ]

    applied = bool(section_names)
    return {
        "active": True,
        "assistant_kind": "persona",
        "assistant_id": _normalize_persona_preview_id(persona_id),
        "persona_memory_mode": _normalize_persona_preview_id(
            conversation.get("persona_memory_mode"),
            default="read_only",
        ),
        "applied": applied,
        "reason": "selected" if applied else "no_exemplars_selected",
        "section_names": section_names,
        "selected_exemplar_ids": selected_exemplar_ids,
        "selected_exemplars": selected_exemplars,
        "rejected_exemplars": rejected_exemplars,
        "current_turn": {
            "source": _normalize_persona_preview_id(current_turn_source),
            "has_text": bool(str(current_turn_text or "").strip()),
            "preview": _truncate_persona_preview_text(current_turn_text),
        },
    }


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _truncate_to_budget(text: str, token_budget: int) -> str:
    """Truncate text to fit within a token budget (approximate)."""
    if not text:
        return text
    estimated = _estimate_tokens(text)
    if estimated <= token_budget:
        return text
    # Rough truncation: 4 chars per token
    max_chars = token_budget * 4
    return text[:max_chars] + "..."


def _extract_scalar_conflicts(texts: list[str]) -> list[dict[str, str]]:
    by_key: dict[str, set[str]] = {}
    pattern = re.compile(
        r"\b(temperature|top_p|top[\s-]?p|repetition_penalty|repetition[\s-]?penalty)\b\s*[:=]\s*(-?\d+(?:\.\d+)?)",
        re.IGNORECASE,
    )
    for text in texts:
        for match in pattern.finditer(text or ""):
            raw_key = (match.group(1) or "").lower()
            key = "top_p" if "top" in raw_key else raw_key.replace(" ", "_").replace("-", "_")
            value = match.group(2) or ""
            by_key.setdefault(key, set()).add(value)

    conflicts: list[dict[str, str]] = []
    for key, values in by_key.items():
        if len(values) <= 1:
            continue
        joined_values = ", ".join(sorted(values))
        conflicts.append(
            {
                "type": "scalar_conflict",
                "message": f"Overlapping values detected for {key}: {joined_values}",
            }
        )
    return conflicts


def _extract_directive_conflicts(text: str) -> list[dict[str, str]]:
    lower = (text or "").lower()
    conflicts: list[dict[str, str]] = []
    for left, right, message in _CONTRADICTORY_DIRECTIVE_PAIRS:
        if left in lower and right in lower:
            conflicts.append({"type": "directive_conflict", "message": message})
    return conflicts


def _saved_native_lore_preview(
    chat_id: str,
    body: CharacterChatCompletionPrepRequest,
    db: CharactersRAGDB,
    owner_id: str,
) -> dict[str, Any]:
    """Preview only faithful saved lore; never turn a refused native read into live context."""
    from tldw_Server_API.app.core.Character_Chat.Character_Chat_Lib_facade import replace_placeholders
    from tldw_Server_API.app.core.Character_Chat.frozen_dictionary_context import transform_frozen_user_content
    from tldw_Server_API.app.core.Character_Chat.modules.character_utils import map_sender_to_role
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        WorldBookPromptContext,
        build_frozen_world_book_prompt_context,
    )
    from tldw_Server_API.app.core.Chat.history_context import project_history_context
    from tldw_Server_API.app.core.Chat.history_selection import (
        HistorySelectionError,
        resolve_history_selection,
        snapshot_to_wire,
    )

    try:
        if (
            body.offset
            or not body.include_character_context
            or body.prompt_preset is not None
            or body.continue_as_user
            or body.impersonate_user
            or body.force_narrate
            or body.message_steering_prompts is not None
        ):
            raise HistorySelectionError("unsupported_history_context_preview_controls")
        with db.transaction() as conn:
            snapshot = db.get_conversation_history_snapshot(
                chat_id,
                owner_client_id=owner_id,
                conn=conn,
                lock_for_update=True,
            )
            state = db.conversation_resume_store.get_roleplay_resume_state(chat_id, owner_client_id=owner_id, conn=conn)
            _verify_chat_ownership(state["conversation"], owner_id, chat_id)
            if snapshot.interpretation_status.get("kind") != "parent_graph_v1":
                raise HistorySelectionError("unsupported_history_context_preview_interpretation")
            parents = {row["parent_id"] for row in snapshot.nodes if row["parent_id"] is not None}
            leaves = [row["id"] for row in snapshot.nodes if row["id"] not in parents]
            if snapshot.nodes and len(leaves) != 1:
                raise HistorySelectionError("unsupported_history_context_preview_partial_history")
            tail = leaves[0] if leaves else None
            view = {
                "owner_key": snapshot.owner_key,
                "conversation_id": chat_id,
                "interpretation": {"kind": "parent_graph_v1"},
                "selection_revision": 1,
                "cursor": {"kind": "after_message", "message_id": tail} if tail else {"kind": "empty"},
            }
            captured = snapshot_to_wire(snapshot)
            resolved = resolve_history_selection(captured, view, "send", "")
            if resolved["status"] != "ready":
                raise HistorySelectionError(resolved["code"])
            if len(resolved["rows"]) != len(snapshot.nodes) or len(snapshot.nodes) > body.limit:
                raise HistorySelectionError("unsupported_history_context_preview_partial_history")
            character, character_id, context = project_history_context(
                state,
                character_override=str(body.directed_character_id) if body.directed_character_id else None,
            )
            plan = context.get("history_world_book_plan")
            if character is None or character_id is None:
                raise HistorySelectionError("unsupported_history_context_preview_character")
            selected = db.get_conversation_history_selected_content(
                chat_id,
                [row["id"] for row in resolved["rows"]],
                snapshot=snapshot,
                owner_client_id=owner_id,
                conn=conn,
            )
        nodes = {row["id"]: row for row in snapshot.nodes}
        messages = []
        for item in selected:
            extra = item.get("extra_metadata") or {}
            role = extra.get("sender_role") or map_sender_to_role(nodes[item["id"]]["role"], character.get("name"))
            if (
                item["images"]
                or item.get("tool_calls") is not None
                or role not in {"user", "assistant", "system"}
                or any(extra.get(key) is not None for key in ("function_call", "tool_call_id"))
                or extra.get("content_placeholder_reason") in {"tool_calls", "function_call"}
            ):
                raise HistorySelectionError("unsupported_history_context_preview_media_or_tools")
            text = item["message"]
            if text:
                text = replace_placeholders(text, character.get("name", "Char"), "User")
            messages.append({"role": role, "content": text})
        if body.append_user_message:
            current = {"role": "user", "content": body.append_user_message}
            dictionary_plan = context.get("history_dictionary_plan")
            if dictionary_plan is not None:
                if any(
                    entry["enabled"] and (entry["probability"] != 1.0 or any(entry["timed_effects"].values()))
                    for step in dictionary_plan["passes"]
                    for entry in step["entries"]
                ):
                    raise HistorySelectionError("unsupported_history_context_preview_nondeterministic_dictionary")
                try:
                    current["content"] = transform_frozen_user_content([current], dictionary_plan)[0]
                except InputError as exc:
                    raise HistorySelectionError("unsupported_history_context_dictionaries") from exc
            messages.append(current)
        lore = build_frozen_world_book_prompt_context(messages, plan) if plan is not None else WorldBookPromptContext()
    except HistorySelectionError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "status": "unsupported_history_capability"
                if exc.code.startswith("unsupported_")
                else "stale_selection",
                "code": exc.code,
            },
        ) from exc
    text = lore.text
    bounded = _truncate_to_budget(text, _TOKEN_BUDGET_LOREBOOK) if text else ""
    estimated = _estimate_tokens(text)
    effective = _estimate_tokens(bounded)
    return {
        "chat_id": chat_id,
        "character_id": character_id,
        "character_name": character.get("name"),
        "sections": [
            {
                "name": "lorebook",
                "content": bounded,
                "tokens_estimated": estimated,
                "tokens_effective": effective,
                "budget": _TOKEN_BUDGET_LOREBOOK,
                "truncated": bounded != text,
                "diagnostics": list(lore.legacy_diagnostics),
            }
        ],
        "total_supplemental_tokens": estimated,
        "total_supplemental_effective_tokens": effective,
        "supplemental_budget": _TOKEN_BUDGET_LOREBOOK,
        "budget_status": "caution" if bounded != text else "ok",
        "message_tokens_estimated": sum(_estimate_tokens(message["content"]) for message in messages),
        "message_count": len(messages),
        "saved_native_lore_fences": captured["fences"],
        "warnings": ["Saved native lore only; other prompt sections are not included."],
        "conflicts": None,
        "examples": [],
    }


@router.post(
    "/{chat_id}/prompt-preview",
    response_model=PromptPreviewResponse,
    response_model_exclude_unset=True,
    summary="Preview assembled prompt with token budget breakdown",
    tags=["Chat Sessions"],
    dependencies=[Depends(_reject_session_workspace_scope)],
)
async def prompt_assembly_preview(
    chat_id: str = Path(..., description="Chat session ID"),
    body: CharacterChatCompletionPrepRequest = None,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Preview the full assembled prompt for a chat, including per-section token counts
    and budget enforcement.

    Returns the prompt sections (system prompt, greeting, author note, lorebook entries)
    with token estimates, budget caps, and truncation warnings.
    """
    try:
        body = body or CharacterChatCompletionPrepRequest()

        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id)
        require_current_persona(db, owner_id=str(current_user.id), conversation=conversation)
        if body.saved_native_lore:
            return _saved_native_lore_preview(chat_id, body, db, str(current_user.id))


        user_name = conversation.get("user_name", "User")
        include_ctx = bool(body.include_character_context)
        settings_row = _get_completion_settings_row(
            db,
            chat_id,
            owner_user_id=str(current_user.id),
        )
        settings = _extract_settings(settings_row) if isinstance(settings_row, dict) else {}

        messages = db.get_messages_for_conversation(chat_id, limit=body.limit, offset=body.offset) or []
        messages = [m for m in messages if not m.get("deleted")]
        history_messages = db.get_messages_for_conversation(chat_id, limit=1000, offset=0) or []
        history_messages = [m for m in history_messages if not m.get("deleted")]

        turn_context = _resolve_chat_turn_context(
            db=db,
            conversation=conversation,
            settings_row=settings_row,
            history_messages=history_messages,
            directed_character_id=body.directed_character_id,
        )
        if (
            body.directed_character_id is not None
            and not turn_context.get("directed_character_applied")
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="directed_character_id must reference a selected participant in this chat",
            )
        character = turn_context.get("active_character") or {}
        char_name = str(turn_context.get("active_character_name") or "Assistant")
        participant_aliases = turn_context.get("participant_aliases") or set()
        primary_character_name = str(turn_context.get("primary_character_name") or "")

        paginated = messages
        summary_content = ""
        paginated, summary_content = _apply_auto_summary_to_prompt_messages(
            db=db,
            chat_id=chat_id,
            settings_row=settings_row,
            prompt_messages=paginated,
            offset=body.offset,
            primary_character_name=primary_character_name,
            participant_aliases=participant_aliases,
            char_name=char_name,
            user_name=user_name,
        )

        preview_preset = _resolve_effective_prompt_preset(
            settings,
            character,
            request_preset=body.prompt_preset,
            db=db,
        )

        # Assemble prompt in the same order as completion-v2.
        formatted: list[dict[str, Any]] = []
        sys_text = ""
        if include_ctx and character and body.offset == 0:
            sys_text = _build_system_prompt_for_preset(
                db=db,
                character=character,
                char_name=char_name,
                user_name=user_name,
                preset_id=preview_preset,
            )
            sys_text = append_character_emote_prompt_instruction(sys_text, character)
            if sys_text.strip():
                formatted.append({"role": "system", "content": sys_text.strip()})
        if summary_content:
            formatted.append({"role": "system", "content": f"Conversation summary:\n{summary_content}"})

        for msg in paginated:
            formatted.append({
                "role": _map_sender_to_role_with_participants(
                    msg.get("sender"),
                    primary_character_name,
                    participant_aliases,
                ),
                "content": _safe_replace_placeholders(msg.get("content"), char_name, user_name),
            })

        if body.append_user_message:
            formatted.append({"role": "user", "content": body.append_user_message})

        greeting_text = ""
        if _should_inject_character_scoped_greeting(
            settings=settings,
            turn_context=turn_context,
            history_messages=history_messages,
        ):
            greeting_text = _resolve_character_scoped_greeting(
                settings=settings,
                character=character,
                char_name=char_name,
                user_name=user_name,
            )
        formatted = _inject_character_scoped_greeting_from_settings(
            formatted,
            settings_row=settings_row,
            turn_context=turn_context,
            history_messages=history_messages,
            user_name=user_name,
        )

        note_text = _resolve_author_note_text(settings, character)
        if note_text:
            note_text = _safe_replace_placeholders(note_text, char_name, user_name).strip()
        author_note_text = f"Author's note:\n{note_text}" if note_text else ""
        formatted = _inject_author_note_from_settings(
            formatted,
            settings_row=settings_row,
            character=character,
            char_name=char_name,
            user_name=user_name,
        )
        formatted = _inject_character_memory_from_db(
            formatted,
            db=db,
            user_id=str(current_user.id),
            character_id=str(turn_context.get("active_character_id") or conversation.get("character_id", "")),
            char_name=char_name,
            user_name=user_name,
        )

        continue_flag, impersonate_flag, narrate_flag, steering_conflict = (
            _resolve_message_steering_flags(
                continue_as_user=body.continue_as_user,
                impersonate_user=body.impersonate_user,
                force_narrate=body.force_narrate,
            )
        )
        steering_text = _build_message_steering_instruction(
            continue_as_user=continue_flag,
            impersonate_user=impersonate_flag,
            force_narrate=narrate_flag,
            prompt_overrides=body.message_steering_prompts,
        )
        formatted, _ = _inject_message_steering_instruction(
            formatted,
            continue_as_user=body.continue_as_user,
            impersonate_user=body.impersonate_user,
            force_narrate=body.force_narrate,
            prompt_overrides=body.message_steering_prompts,
        )

        lorebook_text = ""
        lorebook_diagnostics: list[dict[str, Any]] = []
        lorebook_cost_diagnostics: dict[str, Any] = {}
        try:
            world_book_context = build_world_book_prompt_context(
                formatted,
                db=db,
                character_id=(
                    turn_context.get("active_character_id")
                    or conversation.get("character_id")
                ),
            )
            formatted = apply_world_book_prompt_context(formatted, world_book_context)
            lorebook_text = world_book_context.text
            lorebook_diagnostics = list(world_book_context.legacy_diagnostics)
            lorebook_cost_diagnostics = dict(world_book_context.diagnostics) if lorebook_text else {}
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            pass

        persona_preview_sections: list[tuple[str, str, int]] = []
        persona_preview_context: dict[str, Any] | None = None
        if conversation.get("assistant_kind") == "persona" and conversation.get("assistant_id"):
            stripped_append_user_message = str(body.append_user_message or "").strip()
            persona_current_turn_text = stripped_append_user_message or next(
                (
                    str(message.get("content") or "").strip()
                    for message in reversed(formatted)
                    if str(message.get("role") or "").strip().lower() == "user"
                    and str(message.get("content") or "").strip()
                ),
                "",
            )
            persona_current_turn_source = (
                "append_user_message"
                if stripped_append_user_message
                else ("history" if persona_current_turn_text else "none")
            )
            persona_exemplars = db.list_persona_exemplars(
                user_id=str(current_user.id),
                persona_id=str(conversation.get("assistant_id")),
                include_disabled=False,
                include_deleted=False,
                limit=50,
                offset=0,
            )
            persona_preview_assembly = _build_persona_preview_assembly(
                conversation=conversation,
                exemplars=persona_exemplars,
                current_turn_text=persona_current_turn_text,
            )
            if persona_preview_assembly is not None:
                persona_preview_sections = persona_preview_assembly.sections
            persona_preview_context = _build_persona_preview_context(
                conversation=conversation,
                assembly=persona_preview_assembly,
                current_turn_source=persona_current_turn_source,
                current_turn_text=persona_current_turn_text,
            )

        sections_raw: list[tuple[str, str, int]] = [
            ("preset", sys_text, _TOKEN_BUDGET_PRESET),
            ("author_note", author_note_text, _TOKEN_BUDGET_AUTHOR_NOTE),
            ("message_steering", steering_text, _TOKEN_BUDGET_STEERING),
            ("greeting", greeting_text, _TOKEN_BUDGET_GREETING),
            ("lorebook", lorebook_text, _TOKEN_BUDGET_LOREBOOK),
        ]
        sections_raw.extend(persona_preview_sections)
        sections: list[dict[str, Any]] = []
        total_supplemental_tokens = 0
        total_supplemental_effective_tokens = 0
        for name, content, budget in sections_raw:
            text = str(content or "").strip()
            estimated_tokens = _estimate_tokens(text)
            truncated_text = _truncate_to_budget(text, budget) if text else ""
            effective_tokens = _estimate_tokens(truncated_text)
            total_supplemental_tokens += estimated_tokens
            total_supplemental_effective_tokens += effective_tokens
            section_payload: dict[str, Any] = {
                "name": name,
                "content": truncated_text,
                "tokens_estimated": estimated_tokens,
                "tokens_effective": effective_tokens,
                "budget": budget,
                "truncated": bool(text) and truncated_text != text,
            }
            if name == "lorebook" and lorebook_diagnostics:
                section_payload["diagnostics"] = lorebook_diagnostics
            if name == "lorebook" and lorebook_cost_diagnostics:
                section_payload["cost_diagnostics"] = lorebook_cost_diagnostics
            sections.append(section_payload)

        message_tokens = sum(_estimate_tokens(str(m.get("content", ""))) for m in messages)
        warnings: list[str] = []
        budget_status = "ok"
        if total_supplemental_effective_tokens > _TOKEN_BUDGET_TOTAL:
            budget_status = "error"
            warnings.append(
                f"Total supplemental tokens ({total_supplemental_effective_tokens}) exceed budget ({_TOKEN_BUDGET_TOTAL}). "
                f"Sections may be truncated in priority order: {', '.join(_TRUNCATION_PRIORITY)}."
            )
        elif total_supplemental_effective_tokens > int(_TOKEN_BUDGET_TOTAL * 0.9):
            budget_status = "caution"
            warnings.append(
                f"Total supplemental tokens ({total_supplemental_effective_tokens}) are at "
                f"{total_supplemental_effective_tokens * 100 // _TOKEN_BUDGET_TOTAL}% of budget ({_TOKEN_BUDGET_TOTAL})."
            )

        staleness = _check_greeting_staleness(settings, character)
        if staleness:
            warnings.append(staleness)
        if steering_conflict:
            warnings.append(
                "Steering conflict resolved: impersonate_user overrides continue_as_user."
            )

        conflict_source_sections = [str(content or "") for _, content, _ in sections_raw if str(content or "").strip()]
        conflict_text = "\n".join(conflict_source_sections)
        conflicts = _extract_scalar_conflicts(conflict_source_sections)
        conflicts.extend(_extract_directive_conflicts(conflict_text))

        response_payload = {
            "chat_id": chat_id,
            "character_id": turn_context.get("active_character_id") or conversation.get("character_id"),
            "character_name": char_name,
            "sections": sections,
            "total_supplemental_tokens": total_supplemental_tokens,
            "total_supplemental_effective_tokens": total_supplemental_effective_tokens,
            "supplemental_budget": _TOKEN_BUDGET_TOTAL,
            "budget_status": budget_status,
            "message_tokens_estimated": message_tokens,
            "message_count": len(messages),
            "warnings": warnings or None,
            "conflicts": conflicts or None,
            "examples": _PREVIEW_CONFLICT_EXAMPLES,
        }
        if persona_preview_context is not None:
            response_payload["persona_context"] = persona_preview_context
        return response_payload

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error generating prompt preview for {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while generating prompt preview",
        ) from e


def _roleplay_nonstream_text(result: Any) -> str | None:
    """Accept actual provider text, never stringify errors or unknown payloads."""
    if normalize_provider_stream_error(result) is not None:
        return None
    if isinstance(result, (bytes, bytearray)):
        try:
            result = result.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(result, dict):
        choices = result.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if not isinstance(message, dict) or message.get("tool_calls") or message.get("function_call"):
                return None
            result = message.get("content")
        else:
            result = result.get("text")
    return result if isinstance(result, str) and result.strip() else None


def _confirmed_roleplay_receipt(
    receipt: Any, *, chat_id: str, generation: dict[str, Any], content: str
) -> CharacterChatCompletionV2Response:
    """Accept only the acknowledgement for this reply and the exact next history revision."""
    expected = generation["expected"]
    post_fence = {
        **expected,
        "history_version": expected["history_version"] + 1,
        "tail": {"message_id": generation["assistant_message_id"], "message_version": 1},
    }
    result = CharacterChatCompletionV2Response.model_validate(receipt, strict=True)
    detail = result.tldw_roleplay_resume_v1
    if (
        not result.saved
        or result.chat_id != chat_id
        or result.assistant_message_id != generation["assistant_message_id"]
        or result.user_message_id != generation["input_message_id"]
        or result.assistant_content != content
        or detail is None
        or detail.model_dump(mode="json") != {
            **generation,
            "assistant_message_version": 1,
            "fence": post_fence,
            "unsaved_reason": None,
        }
    ):
        raise ValueError("Unconfirmed protected completion receipt")
    return result


def _roleplay_stream_response(
    source: Any, *, owner: str, chat_id: str, generation: dict[str, Any],
    authority: dict[str, str], runtime: ProviderCredentialRuntime, credentials: Any,
    cleanup_claimed: threading.Event,
) -> StreamingResponse:
    """Forward only text from the provider. Only this server may emit a persistence proof."""
    from tldw_Server_API.app.core.Character_Chat.roleplay_stream_grant import content_digest, issue_grant

    resources: dict[str, Any] = {}
    success = {"successful": False}
    cleanup = _build_character_stream_cleanup(
        runtime=runtime, credentials=credentials, source=source, resource_holder=resources,
        success_state=success, cleanup_claimed=cleanup_claimed,
    )

    async def events() -> AsyncIterator[str]:
        """Close the iterator and credential runtime even after a disconnect."""
        try:
            yield sse_data({"tldw_roleplay_resume_v1": generation})
            pieces: list[str] = []
            stopped = False
            size = count = 0
            async for chunk in _iterate_character_provider_stream(
                source, resource_holder=resources, success_state=success,
                on_abandoned=partial(cleanup, after_release=True), cleanup_claimed=cleanup_claimed,
            ):
                count += 1
                if isinstance(chunk, (bytes, bytearray)):
                    chunk = chunk.decode("utf-8")
                raw = chunk if isinstance(chunk, str) else json.dumps(chunk)
                size += len(raw.encode())
                if count > _constants.MAX_STREAMING_CHUNKS or size > _constants.MAX_STREAMING_BYTES:
                    raise ValueError("Stream limit exceeded")
                raw_frames = raw.splitlines() if isinstance(chunk, str) else [raw]
                done = False
                for line in raw_frames:
                    frame = line.strip()
                    if not frame or frame.startswith(":"):
                        continue
                    lower_frame = frame.lower()
                    if lower_frame.startswith("event:"):
                        if lower_frame.removeprefix("event:").strip() == "error":
                            raise ValueError("Invalid provider frame")
                        continue
                    if lower_frame.startswith(("id:", "retry:")):
                        continue
                    data = frame.removeprefix("data:").strip()
                    if data == "[DONE]":
                        # Adapters synthesize this delimiter even on early EOF.
                        # Only the provider's successful finish authorizes a save.
                        done = True
                        break
                    payload = json.loads(data) if isinstance(chunk, str) else chunk
                    if not isinstance(payload, dict) or normalize_provider_stream_error(payload) is not None:
                        raise ValueError("Invalid provider frame")
                    if is_empty_choices_usage_chunk(payload):
                        continue
                    choices = payload.get("choices")
                    if not isinstance(choices, list) or len(choices) != 1 or stopped:
                        raise ValueError("Expected one assistant response")
                    choice = choices[0]
                    raw_delta = choice.get("delta") if isinstance(choice, dict) else None
                    if not isinstance(choice, dict) or (raw_delta is not None and not isinstance(raw_delta, dict)):
                        raise ValueError("Invalid provider choice")
                    delta = raw_delta or {}
                    if (
                        choice.get("index") not in (None, 0)
                        or choice.get("finish_reason") not in (None, "stop")
                        or delta.get("tool_calls") or delta.get("function_call") or delta.get("refusal")
                        or delta.get("role") not in (None, "assistant")
                    ):
                        raise ValueError("Incomplete assistant response")
                    stopped = choice.get("finish_reason") == "stop"
                    text = delta.get("content")
                    if text is not None and not isinstance(text, str):
                        raise ValueError("Invalid assistant text")
                    if text:
                        pieces.append(text)
                        yield sse_data({"choices": [{"delta": {"content": text}}]})
                if done:
                    break
            completion = resolve_character_emote_completion("".join(pieces))
            content = completion.clean_text
            if not stopped or not content.strip() or len(content) > MAX_PERSIST_CONTENT_LENGTH:
                raise ValueError("No complete assistant reply")
            grant = issue_grant(
                owner=owner, chat_id=chat_id, generation=generation, content=content,
                authority=authority, events=[event.model_dump(mode="json") for event in completion.emote_events],
            )
            success["successful"] = True
            yield sse_data({"persist": {
                "user_message_id": generation["input_message_id"],
                "assistant_message_id": generation["assistant_message_id"],
                "assistant_content": content,
                "tldw_roleplay_resume_v1": {
                    "generation": generation, "content_sha256": content_digest(content), "grant": grant,
                },
            }})
        except Exception as exc:  # noqa: BLE001 - never forward provider errors or authorize a partial reply
            logger.warning("Protected Resume stream incomplete error_type={}", type(exc).__name__)
            yield sse_data({"saved": False, "code": "stream_incomplete"})
        finally:
            await cleanup()
        yield sse_done()

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"},
        background=BackgroundTask(cleanup),
    )


async def _complete_roleplay_resume(
    chat_id: str,
    body: CharacterChatCompletionV2Request,
    db: CharactersRAGDB,
    current_user: User,
    http_request: Request | None,
    http_response: Response | None,
) -> CharacterChatCompletionV2Response | StreamingResponse:
    """Dispatch saved behavior, then retain the reply even when its commit is refused."""
    from tldw_Server_API.app.core.Character_Chat.roleplay_resume_contract import (
        RoleplayResumeConflictError,
    )
    from tldw_Server_API.app.core.Character_Chat.roleplay_resume_prompt import (
        prepare_roleplay_resume,
    )
    from tldw_Server_API.app.core.LLM_Calls.capability_registry import (
        ProviderCallPolicy,
    )

    streaming = bool(body.stream)
    if streaming:
        from tldw_Server_API.app.core.Character_Chat.roleplay_stream_grant import signing_keys

        if not signing_keys():
            raise HTTPException(status_code=422, detail={"code": "stream_persist_unavailable"})
    contract = body.tldw_roleplay_resume_v1.model_dump(mode="json")
    try:
        prepared = await run_in_threadpool(
            prepare_roleplay_resume,
            db,
            chat_id,
            contract,
            owner_client_id=str(current_user.id),
        )
        if "completed" in prepared:
            if http_response is not None:
                http_response.headers["Idempotency-Replayed"] = "true"
            return CharacterChatCompletionV2Response.model_validate(prepared["completed"])
        if _active_chat_sync_service(current_user, ConversationScopeParams()) is not None:
            raise RoleplayResumeConflictError("resume_sync_unsupported")
    except RoleplayResumeConflictError as exc:
        raise HTTPException(status_code=409, detail=exc.to_detail()) from exc

    effective = prepared["effective_completion"]
    provider, model = effective["provider"], effective["model"]
    # An over-limit user whose saved provider runs on their own key is let through unmarked (TASK-13956).
    await enforce_llm_quota(current_user.id, provider=provider)
    limiter = get_character_rate_limiter()
    current_count = await run_in_threadpool(db.count_messages_for_conversation, chat_id)
    await limiter.check_message_limit(chat_id, current_count + 1)
    provider_arguments = prepared["context"]["provider_arguments"]
    try:
        guardrail_config = _prompt_cost_guardrails.load_prompt_cost_guardrail_config()
        if guardrail_config.enabled:
            decision = _prompt_cost_guardrails.evaluate_prompt_cost_guardrails(
                build_prompt_cost_envelope(
                    prepared["context"]["guardrail_messages"],
                    world_book_text=prepared["context"]["world_book_text"],
                ),
                request_options={"max_tokens": None, "streaming": streaming},
                config=guardrail_config,
            )
            if decision.action == "block":
                raise HTTPException(
                    status_code=413,
                    detail={
                        "type": "prompt_cost_guardrail_block",
                        "message": "Prompt cost guardrail blocked request before provider dispatch.",
                        "prompt_guardrails": decision.to_response_metadata(),
                    },
                )
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        raise HTTPException(
            status_code=500,
            detail={
                "type": "prompt_cost_guardrail_error",
                "message": "Prompt cost guardrail evaluation failed before provider dispatch.",
            },
        ) from exc

    runtime: ProviderCredentialRuntime | None = None
    cleanup_claimed = threading.Event()
    try:
        runtime = _new_character_credential_runtime(http_request, current_user)
        credentials = await runtime.resolve(provider, model=model)
        provider_key = canonical_provider_name(provider)
        if _provider_metadata.provider_requires_api_key(provider_key) and not provider_auth_is_resolved(
            provider_key,
            api_key=credentials.api_key,
            app_config=credentials.app_config,
            credentials_resolved=credentials.credentials_resolved,
        ):
            record_byok_missing_credentials(provider_key, operation="character_chat")
            raise HTTPException(
                status_code=503,
                detail={
                    "error_code": "missing_provider_credentials",
                    "message": "The saved provider requires credentials.",
                },
            )
        await limiter.check_chat_completion_rate(current_user.id)
        result = await _execute_character_provider_call(
            partial(
                _chat_service.perform_chat_api_call,
                api_endpoint=provider, llm_surface="character.roleplay_resume",
                **provider_arguments,
                api_key=credentials.api_key,
                call_policy=ProviderCallPolicy(
                    allow_streaming=streaming,
                    allow_tools=False,
                    allow_response_format=False,
                    allow_sampling_modifiers=False,
                    candidate_count=1,
                ),
                model=model,
                streaming=streaming,
                user_identifier=str(current_user.id),
                app_config=credentials.app_config,
                credentials_resolved=credentials.credentials_resolved,
                timeout=CHARACTER_PROVIDER_CALL_TIMEOUT_SECONDS,
                **{PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: credentials},
            ),
            credential_runtime=runtime,
            provider_credentials=credentials,
            credential_runtime_cleanup_claimed=cleanup_claimed,
        )
        if streaming:
            if not _is_character_lazy_stream(result):
                raise HTTPException(status_code=502, detail={"code": "stream_unavailable"})
            stream = _roleplay_stream_response(
                result, owner=str(current_user.id), chat_id=chat_id, generation=contract,
                authority=prepared["history_authority"], runtime=runtime, credentials=credentials,
                cleanup_claimed=cleanup_claimed,
            )
            runtime = None  # The response now owns the iterator and credential runtime.
            return stream
        if _is_character_lazy_stream(result):
            await _close_character_provider_stream(result, owned_cleanup=True)
        completion = resolve_character_emote_completion(_roleplay_nonstream_text(result) or "")
        content = completion.clean_text
        if not content.strip():
            raise HTTPException(
                status_code=502,
                detail="The provider returned no usable assistant text.",
            )
        try:
            await await_owned_worker(runtime.mark_used(credentials))
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "Character credential usage tracking failed error_type={}",
                type(exc).__name__,
            )

        def validate_persist(count: int) -> None:
            if _active_chat_sync_service(current_user, ConversationScopeParams()) is not None:
                raise RoleplayResumeConflictError("resume_sync_unsupported")
            limiter.validate_message_limit(chat_id, count)

        unsaved_reason = "reply_too_large" if len(content) > MAX_PERSIST_CONTENT_LENGTH else None
        if unsaved_reason is None:
            try:
                receipt, replayed = await await_owned_worker(
                    run_in_threadpool(
                        db.conversation_resume_store.commit_roleplay_resume_generation,
                        chat_id,
                        prepared,
                        content,
                        owner_client_id=str(current_user.id),
                        validate_message_count=validate_persist,
                        emote_events=completion.emote_events,
                    )
                )
                confirmed = _confirmed_roleplay_receipt(
                    receipt, chat_id=chat_id, generation=contract, content=content
                )
            except RoleplayResumeConflictError as exc:
                unsaved_reason = exc.code
            except HTTPException as exc:
                unsaved_reason = "message_limit_reached" if exc.status_code == 403 else "persistence_unavailable"
            except (
                BackendDatabaseError,
                NotFoundError,
                *_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS,
            ) as exc:
                logger.warning(
                    "Roleplay reply acknowledgement unavailable error_type={}",
                    type(exc).__name__,
                )
                # A failed response does not prove a rollback. Read the original
                # owner-bound receipt under the history lock without re-dispatch.
                try:
                    observed = await run_in_threadpool(
                        db.conversation_resume_store.prepare_roleplay_resume_generation,
                        chat_id,
                        contract,
                        owner_client_id=str(current_user.id),
                    )
                    if "completed" in observed:
                        recovered = _confirmed_roleplay_receipt(
                            observed["completed"], chat_id=chat_id, generation=contract, content=content
                        )
                        if http_response is not None:
                            http_response.headers["Idempotency-Replayed"] = "true"
                        return recovered
                except RoleplayResumeConflictError as conflict_error:
                    unsaved_reason = conflict_error.code
                except (BackendDatabaseError, NotFoundError, *_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS) as read_error:
                    raise HTTPException(
                        status_code=503, detail={"saved": None, "code": "persistence_unknown"}
                    ) from read_error
                else:
                    unsaved_reason = "persistence_unavailable"
            else:
                if http_response is not None:
                    http_response.headers["Idempotency-Replayed"] = "true" if replayed else "false"
                return confirmed
        context = prepared["context"]
        return CharacterChatCompletionV2Response.model_validate(
            {
                "chat_id": chat_id,
                "character_id": context["character_id"],
                "provider": provider,
                "model": model,
                "saved": False,
                "user_message_id": contract["input_message_id"],
                "assistant_message_id": None,
                "assistant_content": content,
                "mood_label": completion.mood_label,
                "speaker_character_id": context["character_id"],
                "speaker_character_name": context["card"]["name"],
                "lorebook_diagnostics": context.get("lorebook_diagnostics"),
                "tldw_roleplay_resume_v1": {
                    **contract,
                    "unsaved_reason": unsaved_reason,
                },
            }
        )
    finally:
        if runtime is not None and not cleanup_claimed.is_set():
            await await_owned_worker(runtime.close())


@dataclass(frozen=True)
class _CharacterCompletionPrompt:
    """Owned conversation, messages, sampling settings and diagnostics for one turn."""

    rate_limiter: CharacterRateLimiter
    conversation: dict[str, Any]
    settings_row: dict[str, Any] | None
    active_character_id: int | None
    char_label: str
    turn_context: dict[str, Any]
    will_persist: bool
    resolved_temperature: float | None
    resolved_top_p: float | None
    resolved_repetition_penalty: float | None
    resolved_stop: str | list[str] | None
    formatted: list[dict[str, Any]]
    pre_world_book_formatted_for_guardrails: list[dict[str, Any]]
    turn_lorebook_diagnostics: list[dict[str, Any]] | None
    turn_lorebook_cost_diagnostics: dict[str, Any] | None
    turn_lorebook_text_for_guardrails: str | None


async def _prepare_character_completion_prompt(
    chat_id: str, body: CharacterChatCompletionV2Request, db: CharactersRAGDB, current_user: User,
) -> _CharacterCompletionPrompt:
    """Verify ownership and build the effective prompt before routing or provider access."""
    # Validate and ownership
    conversation = db.get_conversation_by_id(chat_id)
    _verify_chat_ownership(conversation, current_user.id, chat_id)

    if require_current_persona(db, owner_id=str(current_user.id), conversation=conversation) is not None:
        raise HTTPException(status_code=409, detail={"code": "persona_session_generation_unsupported"})

    # Prepare rate limiter
    rate_limiter = get_character_rate_limiter()

    # Gather character and context
    user_name = conversation.get("user_name", "User")
    include_ctx = bool(body.include_character_context)
    limit = body.limit
    offset = body.offset
    stream_requested = bool(body.stream)
    save_to_db = body.save_to_db
    settings_row = _get_completion_settings_row(
        db,
        chat_id,
        owner_user_id=str(current_user.id),
    )
    history_messages = db.get_messages_for_conversation(chat_id, limit=1000, offset=0) or []
    history_messages = [m for m in history_messages if not m.get("deleted")]
    turn_context = _resolve_chat_turn_context(
        db=db,
        conversation=conversation,
        settings_row=settings_row,
        history_messages=history_messages,
        directed_character_id=body.directed_character_id,
    )
    if (
        body.directed_character_id is not None
        and not turn_context.get("directed_character_applied")
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="directed_character_id must reference a selected participant in this chat",
        )
    character = turn_context.get("active_character") or {}
    active_character_id = turn_context.get("active_character_id")
    active_character_name = turn_context.get("active_character_name")
    char_label = active_character_name or "Assistant"
    participant_aliases = turn_context.get("participant_aliases") or set()
    primary_character_name = turn_context.get("primary_character_name")
    completion_settings = _extract_settings(settings_row)
    character_generation_settings = _resolve_effective_generation_settings(completion_settings, character)
    resolved_temperature = (
        body.temperature
        if body.temperature is not None
        else character_generation_settings.get("temperature")
    )
    resolved_top_p = (
        body.top_p
        if body.top_p is not None
        else character_generation_settings.get("top_p")
    )
    resolved_repetition_penalty = (
        body.repetition_penalty
        if body.repetition_penalty is not None
        else character_generation_settings.get("repetition_penalty")
    )
    # Creation snapshots include 1.0 even for adapters without this optional
    # sampler. Neutral repetition must not turn a valid completion into 400.
    if resolved_repetition_penalty == 1.0:
        resolved_repetition_penalty = None
    resolved_stop = (
        body.stop
        if body.stop is not None
        else character_generation_settings.get("stop")
    )
    if save_to_db is None:
        # Default from Chat API settings when not specified explicitly.
        try:
            from tldw_Server_API.app.api.v1.endpoints.chat import DEFAULT_SAVE_TO_DB as CHAT_DEFAULT_SAVE
            save_to_db = CHAT_DEFAULT_SAVE
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            save_to_db = False
    will_persist = bool(save_to_db) and not stream_requested
    if will_persist:
        conversation_scope = _resolve_chat_scope(
            conversation.get("scope_type"),
            conversation.get("workspace_id"),
        )
        if _active_chat_sync_service(current_user, conversation_scope) is not None:
            raise _chat_completion_persist_sync_unsupported_error()

    messages, attachment_urls = await run_in_threadpool(
        _chat_message_images.read_messages_with_images, db, chat_id, limit=limit, offset=offset, for_completions=True,
    )
    messages = [m for m in messages if not m.get("deleted")]
    paginated = messages
    summary_content = ""
    paginated, summary_content = _apply_auto_summary_to_prompt_messages(
        db=db,
        chat_id=chat_id,
        settings_row=settings_row,
        prompt_messages=paginated,
        offset=offset,
        primary_character_name=primary_character_name or "",
        participant_aliases=participant_aliases,
        char_name=char_label,
        user_name=user_name,
    )

    completion_preset = _resolve_effective_prompt_preset(
        completion_settings,
        character,
        request_preset=body.prompt_preset,
        db=db,
    )

    formatted: list[dict[str, Any]] = []
    if include_ctx and character and offset == 0:
        sys_text = _build_system_prompt_for_preset(
            db=db,
            character=character,
            char_name=char_label,
            user_name=user_name,
            preset_id=completion_preset,
        )
        sys_text = append_character_emote_prompt_instruction(sys_text, character)
        if sys_text.strip():
            formatted.append({"role": "system", "content": sys_text.strip()})
    if summary_content:
        formatted.append(
            {
                "role": "system",
                "content": f"Conversation summary:\n{summary_content}",
            }
        )

    for msg in paginated:
        formatted.append({
            "role": _map_sender_to_role_with_participants(
                msg.get('sender'),
                primary_character_name,
                participant_aliases,
            ),
            "content": format_message_content(
                _safe_replace_placeholders(msg.get('content'), char_label, user_name),
                attachment_urls.get(msg["id"], []),
                msg.get("image_details"),
            )
        })

    # Optional appended user message
    if body.append_user_message:
        formatted.append({"role": "user", "content": body.append_user_message})

    formatted = _inject_character_scoped_greeting_from_settings(
        formatted,
        settings_row=settings_row,
        turn_context=turn_context,
        history_messages=history_messages,
        user_name=user_name,
    )
    formatted = _inject_author_note_from_settings(
        formatted,
        settings_row=settings_row,
        character=character,
        char_name=char_label,
        user_name=user_name,
    )
    formatted = _inject_character_memory_from_db(
        formatted,
        db=db,
        user_id=str(current_user.id),
        character_id=str(turn_context.get("active_character_id") or conversation.get("character_id", "")),
        char_name=char_label,
        user_name=user_name,
    )
    formatted, steering_conflict = _inject_message_steering_instruction(
        formatted,
        continue_as_user=body.continue_as_user,
        impersonate_user=body.impersonate_user,
        force_narrate=body.force_narrate,
        prompt_overrides=body.message_steering_prompts,
    )
    if steering_conflict:
        logger.debug(
            "Steering conflict resolved for chat {} in /complete-v2: impersonate_user overrides continue_as_user",
            chat_id,
        )

    # Inject world book context and capture diagnostics for this turn.
    pre_world_book_formatted_for_guardrails = [dict(message) for message in formatted]
    turn_lorebook_diagnostics: Optional[list[dict[str, Any]]] = None
    turn_lorebook_cost_diagnostics: Optional[dict[str, Any]] = None
    turn_lorebook_text_for_guardrails: Optional[str] = None
    try:
        world_book_context = build_world_book_prompt_context(
            formatted,
            db=db,
            character_id=(
                active_character_id
                or conversation.get("character_id")
            ),
        )
        formatted = apply_world_book_prompt_context(formatted, world_book_context)
        turn_lorebook_text_for_guardrails = world_book_context.text or None
        turn_lorebook_diagnostics = (
            list(world_book_context.legacy_diagnostics)
            if world_book_context.legacy_diagnostics
            else None
        )
        turn_lorebook_cost_diagnostics = (
            dict(world_book_context.diagnostics)
            if world_book_context.text
            else None
        )
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        pass  # world book injection is best-effort
    return _CharacterCompletionPrompt(
        rate_limiter=rate_limiter,
        conversation=conversation,
        settings_row=settings_row,
        active_character_id=active_character_id,
        char_label=char_label,
        turn_context=turn_context,
        will_persist=will_persist,
        resolved_temperature=resolved_temperature,
        resolved_top_p=resolved_top_p,
        resolved_repetition_penalty=resolved_repetition_penalty,
        resolved_stop=resolved_stop,
        formatted=formatted,
        pre_world_book_formatted_for_guardrails=pre_world_book_formatted_for_guardrails,
        turn_lorebook_diagnostics=turn_lorebook_diagnostics,
        turn_lorebook_cost_diagnostics=turn_lorebook_cost_diagnostics,
        turn_lorebook_text_for_guardrails=turn_lorebook_text_for_guardrails,
    )


async def _require_character_auto_route(
    chat_id: str,
    body: CharacterChatCompletionV2Request,
    raw_provider: str | None,
    formatted: list[dict[str, Any]],
    routing_decision_store: InMemoryRoutingDecisionStore,
    current_user: User,
    credential_runtime: ProviderCredentialRuntime,
) -> RoutingDecision:
    """Resolve automatic routing and map quota refusal or missing candidates."""
    routing_decision, routing_debug = await _resolve_auto_character_chat_routing_decision(
        chat_id=chat_id,
        body=body,
        raw_provider=raw_provider,
        formatted_messages=formatted,
        sticky_store=routing_decision_store,
        current_user=current_user,
        credential_runtime=credential_runtime,
    )
    if routing_decision is None:
        candidate_count = int((routing_debug or {}).get("candidate_count") or 0)
        if candidate_count > 0:
            await enforce_llm_quota_if_the_router_was_refused(current_user.id, routing_debug)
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
                "routing": routing_debug,
            },
        )
    return routing_decision


async def _check_character_completion_limits(
    chat_id: str, body: CharacterChatCompletionV2Request, db: CharactersRAGDB,
    prompt: _CharacterCompletionPrompt, current_user: User, provider: str, model: str,
    *, validate_model: bool,
) -> None:
    """Check reply quota, model availability and the persisted or transient message cap."""
    settings_row = prompt.settings_row
    will_persist = prompt.will_persist
    rate_limiter = prompt.rate_limiter
    await _enforce_character_reply_quota(current_user.id, provider, settings_row, will_persist)

    if validate_model:
        availability = _chat_service.is_model_known_for_provider(provider, model)
        if availability is False:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error_code": "model_not_available",
                    "message": (
                        f"Model '{model}' is not available for provider '{provider}'. "
                        "Select one of the server-advertised models for this provider."
                    ),
                    "provider": provider,
                    "model": model,
                },
            )

    # If we will persist, ensure message cap won't be exceeded.
    # Otherwise enforce a soft cap for non-persisted completions.
    try:
        current_count = db.count_messages_for_conversation(chat_id)
        if will_persist:
            will_add = 1 if body.append_user_message else 0
            will_add += 1  # assistant reply
            await rate_limiter.check_message_limit(chat_id, current_count + will_add)
        else:
            await rate_limiter.check_soft_message_limit(chat_id, current_count)
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        logger.debug("Non-fatal: message cap pre-check skipped")


def _check_character_prompt_cost(
    prompt: _CharacterCompletionPrompt, body: CharacterChatCompletionV2Request, provider: str, model: str,
) -> dict[str, Any] | None:
    """Evaluate the effective prompt and preserve fail-closed behavior for enabled guardrails."""
    pre_world_book_formatted_for_guardrails = prompt.pre_world_book_formatted_for_guardrails
    turn_lorebook_text_for_guardrails = prompt.turn_lorebook_text_for_guardrails
    formatted = prompt.formatted
    turn_prompt_guardrail_diagnostics: Optional[dict[str, Any]] = None
    prompt_guardrails_enabled = False
    try:
        prompt_guardrail_config = _prompt_cost_guardrails.load_prompt_cost_guardrail_config()
        prompt_guardrails_enabled = prompt_guardrail_config.enabled
        if prompt_guardrail_config.enabled:
            prompt_guardrail_envelope = build_prompt_cost_envelope(
                (
                    pre_world_book_formatted_for_guardrails
                    if turn_lorebook_text_for_guardrails
                    else formatted
                ),
                world_book_text=turn_lorebook_text_for_guardrails,
            )
            prompt_guardrail_decision = _prompt_cost_guardrails.evaluate_prompt_cost_guardrails(
                prompt_guardrail_envelope,
                request_options={"max_tokens": body.max_tokens, "streaming": bool(body.stream)},
                config=prompt_guardrail_config,
            )
            if prompt_guardrail_decision.action != "allow":
                turn_prompt_guardrail_diagnostics = prompt_guardrail_decision.to_response_metadata()
                log_metadata = {
                    "provider": provider,
                    "model": model,
                    "streaming": bool(body.stream),
                    "decision": turn_prompt_guardrail_diagnostics,
                }
                if prompt_guardrail_decision.action == "block":
                    logger.warning(
                        "Character chat prompt cost guardrail blocked request: {}",
                        log_metadata,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail={
                            "type": "prompt_cost_guardrail_block",
                            "message": "Prompt cost guardrail blocked request before provider dispatch.",
                            "prompt_guardrails": turn_prompt_guardrail_diagnostics,
                        },
                    )
                logger.warning(
                    "Character chat prompt cost guardrail warnings: {}",
                    log_metadata,
                )
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Character chat prompt cost guardrail evaluation failed due to {}",
            type(exc).__name__,
        )
        if prompt_guardrails_enabled:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "type": "prompt_cost_guardrail_error",
                    "message": "Prompt cost guardrail evaluation failed before provider dispatch.",
                },
            ) from exc
    return turn_prompt_guardrail_diagnostics


def _coerce_sse_line(chunk: Any) -> tuple[Optional[str], bool]:
    """Return one safe SSE line and whether it is a terminal error.

    Prefer provider iterator output (already normalized). If chunk is not a
    string, attempt normalization. Provider-declared errors are rewritten
    to the bounded public envelope before they cross the route boundary.
    """
    try:
        if chunk is None:
            return None, False
        if isinstance(chunk, (bytes, bytearray)):
            text = chunk.decode("utf-8", errors="replace")
        elif isinstance(chunk, str):
            text = chunk
        else:
            # As a fallback, stringify and normalize
            text = str(chunk)
        if not text:
            return None, False

        stripped = text.strip()
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        normalized_error = normalize_provider_stream_error(text)
        if normalized_error is not None or stripped.lower().startswith("error:"):
            payload = provider_stream_error_payload(
                normalized_error or "provider_unavailable"
            )
            return sse_data(payload), True
        if any(
            line.lower().startswith("event:")
            and line.partition(":")[2].strip().lower() == "error"
            for line in lines
        ):
            payload = provider_stream_error_payload("provider_unavailable")
            return sse_data(payload), True

        for line in lines:
            if not line.lower().startswith("data:"):
                continue
            payload_text = line.partition(":")[2].strip()
            if not payload_text or is_done_line(line):
                continue
            if payload_text.lower().startswith("error:"):
                payload = provider_stream_error_payload("provider_unavailable")
                return sse_data(payload), True
            try:
                decoded = json.loads(payload_text)
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(decoded, dict):
                continue
            if decoded.get("error") is None and str(
                decoded.get("type") or decoded.get("event") or ""
            ).strip().lower() != "error":
                continue
            payload = provider_stream_error_payload(decoded)
            return sse_data(payload), True

        # If line looks like SSE control or data, keep as-is; otherwise normalize
        lower = stripped.lower()
        if lower.startswith("data:") or lower.startswith("event:") or lower.startswith("id:") or lower.startswith("retry:") or lower.startswith(":"):
            return ensure_sse_line(stripped), False
        normalized = normalize_provider_line(text)
        return normalized, False
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return None, False


def _classify_cancelled_character_chunk_success(
    chunk: Any,
) -> bool | None:
    """Return success, terminal failure, or neutral for one late chunk."""
    line, terminal_error = _coerce_sse_line(chunk)
    if terminal_error:
        return False
    if line and _character_stream_line_has_semantic_output(line):
        return True
    return None


def _extract_text(resp: Any) -> str:
    if resp is None:
        return ""
    if isinstance(resp, str):
        return resp
    if isinstance(resp, (bytes, bytearray)):
        return resp.decode("utf-8", errors="replace")
    if isinstance(resp, dict):
        # OpenAI-style
        try:
            return resp.get("choices", [{}])[0].get("message", {}).get("content", "") or resp.get("text", "")
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            return resp.get("text", "")
    try:
        return str(resp)
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
        return ""


def _chunk_text(text: str, size: int = 2000) -> list[str]:
    if not text:
        return []
    return [text[i : i + size] for i in range(0, len(text), size)]


def _stream_text_as_sse(text: str, model: str, sse_headers: dict[str, str]) -> StreamingResponse:
    async def _stream_text():
        try:
            created_ts = int(time.time())
            stream_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            model_id = model or "local-test"

            head = {
                "id": stream_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_id,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                ],
            }
            yield sse_data(head)

            for chunk in _chunk_text(text):
                data = {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_id,
                    "choices": [
                        {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                    ],
                }
                yield sse_data(data)

            tail = {
                "id": stream_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_id,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}
                ],
            }
            yield sse_data(tail)
            yield sse_done()
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(
                "Character buffered stream failure error_type={}",
                type(e).__name__,
            )
            yield sse_data({'error': 'An internal error has occurred.'})
            yield sse_done()

    return StreamingResponse(_stream_text(), media_type="text/event-stream", headers=sse_headers)



def _character_provider_stream_response(
    llm_resp: Any,
    streams_unified: bool,
    stream_cleanup: Callable[..., Awaitable[None]],
    stream_resource_holder: dict[str, Any],
    stream_success_state: dict[str, bool],
    credential_runtime_cleanup_claimed: threading.Event,
    sse_headers: dict[str, str],
) -> StreamingResponse:
    """Build the lazy provider stream with shared success tracking and cleanup on abandonment."""
    async def _cleanup_abandoned_stream() -> None:
        await stream_cleanup(after_release=True)

    if streams_unified:
        stream = SSEStream(
            labels={"component": "chat", "endpoint": "character_chat_stream"}
        )
        with contextlib.suppress(_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS):
            logger.debug(
                "Unified SSE enabled: interval={} mode={}",
                stream.heartbeat_interval_s,
                stream.heartbeat_mode,
            )

        chunk_count = 0
        total_bytes = 0

        async def _emit_stream_limit_error(message: str) -> None:
            payload = {"error": message}
            await stream.send_raw_sse_line(f"data: {json.dumps(payload)}")
            await stream.done()

        async def _handle_chunk(chunk: Any) -> bool:
            nonlocal chunk_count, total_bytes
            chunk_count += 1
            if chunk_count > _constants.MAX_STREAMING_CHUNKS:
                stream_success_state["successful"] = False
                logger.warning(
                    "Streaming chunk limit exceeded ({})",
                    _constants.MAX_STREAMING_CHUNKS,
                )
                await _emit_stream_limit_error("Streaming limit exceeded.")
                return False

            line, terminal_error = _coerce_sse_line(chunk)
            if not line:
                return True

            total_bytes += len(line.encode("utf-8"))
            if total_bytes > _constants.MAX_STREAMING_BYTES:
                stream_success_state["successful"] = False
                logger.warning(
                    "Streaming byte limit exceeded ({})",
                    _constants.MAX_STREAMING_BYTES,
                )
                await _emit_stream_limit_error("Streaming size limit exceeded.")
                return False

            if terminal_error:
                stream_success_state["successful"] = False
                await stream.send_raw_sse_line(line)
                await stream.done()
                return False

            if is_done_line(line):
                await stream.done()
                return False

            if is_empty_choices_usage_chunk(line):
                # OpenAI's usage chunk, which this request cannot ask for: not sent (TASK-13951).
                return True

            if _character_stream_line_has_semantic_output(line):
                stream_success_state["successful"] = True

            await stream.send_raw_sse_line(line)
            return True

        async def _produce_async() -> None:
            try:
                async for chunk in _iterate_character_provider_stream(
                    llm_resp,
                    resource_holder=stream_resource_holder,
                    success_state=stream_success_state,
                    on_abandoned=_cleanup_abandoned_stream,
                    cleanup_claimed=credential_runtime_cleanup_claimed,
                    classify_cancelled_chunk_success=(
                        _classify_cancelled_character_chunk_success
                    ),
                ):
                    if not await _handle_chunk(chunk):
                        return
                await stream.done()
            except asyncio.CancelledError:
                raise
            except ChatAPIError as exc:
                stream_success_state["successful"] = False
                logger.debug(
                    "Character stream provider failure error_type={}",
                    type(exc).__name__,
                )
                payload = provider_stream_error_payload(exc)
                await stream.send_json(payload)
                await stream.done()
            except Exception as exc:  # noqa: BLE001 - lazy adapter failures are terminal frames
                stream_success_state["successful"] = False
                logger.debug(
                    "Character stream failure error_type={}",
                    type(exc).__name__,
                )
                await stream.error("internal_error", "An internal error has occurred.")

        async def _generator():
            producer = asyncio.create_task(_produce_async())
            try:
                async for line in stream.iter_sse():
                    yield line
                if not producer.done():
                    await producer
                if not getattr(stream, "_done_enqueued", False):
                    yield sse_done()
            finally:
                if not producer.done():
                    producer.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer
                await stream_cleanup()

        response = StreamingResponse(
            _generator(),
            media_type="text/event-stream",
            headers=sse_headers,
            background=BackgroundTask(stream_cleanup),
        )
        return response

    async def _sse_provider():
        done_sent = False
        chunk_count = 0
        total_bytes = 0
        try:
            async for chunk in _iterate_character_provider_stream(
                llm_resp,
                resource_holder=stream_resource_holder,
                success_state=stream_success_state,
                on_abandoned=_cleanup_abandoned_stream,
                cleanup_claimed=credential_runtime_cleanup_claimed,
                classify_cancelled_chunk_success=(
                    _classify_cancelled_character_chunk_success
                ),
            ):
                chunk_count += 1
                if chunk_count > _constants.MAX_STREAMING_CHUNKS:
                    stream_success_state["successful"] = False
                    logger.warning(
                        "Streaming chunk limit exceeded ({})",
                        _constants.MAX_STREAMING_CHUNKS,
                    )
                    yield sse_data({'error': 'Streaming limit exceeded.'})
                    break

                line, terminal_error = _coerce_sse_line(chunk)
                if not line:
                    continue

                total_bytes += len(line.encode("utf-8"))
                if total_bytes > _constants.MAX_STREAMING_BYTES:
                    stream_success_state["successful"] = False
                    logger.warning(
                        "Streaming byte limit exceeded ({})",
                        _constants.MAX_STREAMING_BYTES,
                    )
                    yield sse_data({'error': 'Streaming size limit exceeded.'})
                    break

                if terminal_error:
                    stream_success_state["successful"] = False
                    yield ensure_sse_line(line)
                    break

                if is_done_line(line):
                    done_sent = True
                    yield sse_done()
                    break
                if is_empty_choices_usage_chunk(line):
                    # OpenAI's usage chunk, which this request cannot ask for: not sent (TASK-13951).
                    continue
                if _character_stream_line_has_semantic_output(line):
                    stream_success_state["successful"] = True
                yield ensure_sse_line(line)
        except asyncio.CancelledError:
            raise
        except ChatAPIError as exc:
            stream_success_state["successful"] = False
            logger.debug(
                "Character stream provider failure error_type={}",
                type(exc).__name__,
            )
            yield sse_data(provider_stream_error_payload(exc))
        except Exception as exc:  # noqa: BLE001 - lazy adapter failures are terminal frames
            stream_success_state["successful"] = False
            logger.debug(
                "Character stream failure error_type={}",
                type(exc).__name__,
            )
            yield sse_data({'error': 'An internal error has occurred.'})
        finally:
            await stream_cleanup()
        if not done_sent:
            yield sse_done()

    response = StreamingResponse(
        _sse_provider(),
        media_type="text/event-stream",
        headers=sse_headers,
        background=BackgroundTask(stream_cleanup),
    )
    return response


def _finish_character_completion(
    chat_id: str, body: CharacterChatCompletionV2Request, db: CharactersRAGDB, current_user: User,
    background_tasks: BackgroundTasks | None, prompt: _CharacterCompletionPrompt, provider: str, model: str,
    assistant_text: str, assistant_tool_calls: list[Any], turn_prompt_guardrail_diagnostics: dict[str, Any] | None,
) -> CharacterChatCompletionV2Response:
    """Validate the answer, persist the requested messages and return the effective speaker."""
    appended_user_id: Optional[str] = None
    active_character_id = prompt.active_character_id
    char_label = prompt.char_label
    turn_context = prompt.turn_context
    settings_row = prompt.settings_row
    conversation = prompt.conversation
    will_persist = prompt.will_persist
    turn_lorebook_diagnostics = prompt.turn_lorebook_diagnostics
    turn_lorebook_cost_diagnostics = prompt.turn_lorebook_cost_diagnostics
    if not assistant_text:
        assistant_text = ""

    resolved_mood_label = (
        body.mood_label.strip()
        if isinstance(body.mood_label, str) and body.mood_label.strip()
        else None
    )
    resolved_mood_confidence = (
        float(body.mood_confidence) if body.mood_confidence is not None else None
    )
    resolved_mood_topic = (
        body.mood_topic.strip()
        if isinstance(body.mood_topic, str) and body.mood_topic.strip()
        else None
    )
    resolved_emotes = resolve_character_emote_completion(
        assistant_text,
        fallback_mood_label=resolved_mood_label,
        fallback_mood_confidence=resolved_mood_confidence,
        fallback_mood_topic=resolved_mood_topic,
    )
    assistant_text = resolved_emotes.clean_text
    validated_tool_calls = _validate_character_answer(assistant_text, assistant_tool_calls)
    resolved_mood_label = resolved_emotes.mood_label
    resolved_mood_confidence = resolved_emotes.mood_confidence
    resolved_mood_topic = resolved_emotes.mood_topic

    saved = False
    assistant_msg_id: Optional[str] = None
    if will_persist:
        visual_identity_metadata = _safe_resolve_character_visual_identity(
            db=db,
            current_user=current_user,
            actor_id=active_character_id,
            mood_label=resolved_mood_label,
        )
        # Persist appended user message first, if any
        if body.append_user_message:
            appended_user_id = _Character_Chat_Lib_facade.post_message_to_conversation(
                db=db,
                conversation_id=chat_id,
                character_name=char_label,
                message_content=body.append_user_message,
                is_user_message=True,
                sender_override="user",
                owner_user_id=current_user.id,
            )
            if not appended_user_id:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to persist appended user message"
                )

        # Persist assistant response (tool_calls stored in metadata only)
        assistant_content_for_storage = assistant_text if assistant_text else " "
        assistant_msg_id = _Character_Chat_Lib_facade.post_message_to_conversation(
            db=db,
            conversation_id=chat_id,
            character_name=char_label,
            message_content=assistant_content_for_storage,
            is_user_message=False,
            parent_message_id=appended_user_id,
            owner_user_id=current_user.id,
        )
        if not assistant_msg_id:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to persist assistant message"
            )
        metadata_extra: dict[str, Any] = {
            "speaker_character_id": active_character_id,
            "speaker_character_name": char_label,
            "turn_taking_mode": turn_context.get("turn_taking_mode", "single"),
        }
        if resolved_mood_label:
            metadata_extra["mood_label"] = resolved_mood_label
        if resolved_mood_confidence is not None:
            metadata_extra["mood_confidence"] = resolved_mood_confidence
        if resolved_mood_topic:
            metadata_extra["mood_topic"] = resolved_mood_topic
        if resolved_emotes.emote_events:
            metadata_extra["emote_events"] = [
                event.model_dump() for event in resolved_emotes.emote_events
            ]
        if turn_lorebook_diagnostics:
            metadata_extra["lorebook_diagnostics"] = turn_lorebook_diagnostics
        if turn_lorebook_cost_diagnostics:
            metadata_extra["lorebook_cost_diagnostics"] = turn_lorebook_cost_diagnostics
        if turn_prompt_guardrail_diagnostics:
            metadata_extra["prompt_guardrails"] = turn_prompt_guardrail_diagnostics
        if visual_identity_metadata:
            metadata_extra.update(visual_identity_metadata)
        try:
            db.add_message_metadata(
                assistant_msg_id,
                tool_calls=validated_tool_calls,
                extra=metadata_extra,
            )
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"Non-fatal: failed to persist assistant metadata: {exc}")
        saved = True

        # --- Character memory extraction trigger (opt-in) ---
        _maybe_trigger_character_memory_extraction(
            background_tasks=background_tasks,
            db=db,
            chat_id=chat_id,
            settings_row=settings_row,
            conversation=conversation,
            character_id=str(active_character_id or conversation.get("character_id", "")),
            char_name=char_label,
            user_id=str(current_user.id),
        )

    return CharacterChatCompletionV2Response(
        chat_id=chat_id,
        character_id=active_character_id or conversation['character_id'],
        provider=provider,
        model=model,
        saved=saved,
        user_message_id=appended_user_id,
        assistant_message_id=assistant_msg_id,
        assistant_content=assistant_text,
        speaker_character_id=active_character_id,
        speaker_character_name=char_label,
        mood_label=resolved_mood_label,
        mood_confidence=resolved_mood_confidence,
        mood_topic=resolved_mood_topic,
        lorebook_diagnostics=turn_lorebook_diagnostics,
    )


@router.post(
    "/{chat_id}/complete-v2",
    response_model=CharacterChatCompletionV2Response,
    summary="Character Chat completion (operational, rate-limited)",
    description=(
        "Builds context from the chat and calls a provider.\n\n"
        "Streaming: when stream=true, response is sent as SSE and assistant content is NOT persisted,"
        " even if save_to_db=true. Use non-streaming to persist, or persist manually after streaming."
    ),
    responses={
        200: {
            "description": "Character chat completion response or SSE stream.",
            "content": {"text/event-stream": {}},
        },
    },
    tags=["Chat Sessions"],
    dependencies=[Depends(_reject_session_workspace_scope)],
)
async def character_chat_completion(
    chat_id: str = Path(..., description="Chat session ID"),
    body: CharacterChatCompletionV2Request = None,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    routing_decision_store: InMemoryRoutingDecisionStore = Depends(get_request_routing_decision_store),
    current_user: User = Depends(get_request_user),
    background_tasks: BackgroundTasks = None,
    http_request: Request = None,
    http_response: Response = None,
):
    """Perform a character chat completion using configured providers and persist results optionally.

    Behavior:
    - Enforces per-minute completion limiter (per-user)
    - Builds message context from the chat (and optional appended user message)
    - Calls provider via unified chat function
    - Persists appended user message and assistant reply when save_to_db is true

    Streaming behavior:
    - When `stream=True`, the response is returned as SSE and the assistant
      content is not persisted even if `save_to_db=True`. Use non-streaming
      mode to persist or persist separately after streaming completes.
    """
    credential_runtime: ProviderCredentialRuntime | None = None
    credential_runtime_owned_by_stream = False
    credential_runtime_cleanup_claimed = threading.Event()
    stream_cleanup: Any = None
    try:
        import os

        body = body or CharacterChatCompletionV2Request()

        if body.tldw_roleplay_resume_v1 is not None:
            return await _complete_roleplay_resume(
                chat_id,
                body,
                db,
                current_user,
                http_request,
                http_response,
            )

        prompt = await _prepare_character_completion_prompt(chat_id, body, db, current_user)
        formatted = prompt.formatted

        # Determine provider/model with shared normalization and safe defaults.
        default_provider = _get_default_provider().strip()
        raw_model_input = str(body.model or "").strip()
        auto_model_requested = raw_model_input.lower() == "auto"
        explicit_model_requested = bool(raw_model_input) and not auto_model_requested
        strict_model_selection = _should_enforce_char_chat_strict_model_selection()
        raw_provider = (
            body.provider
            or os.getenv("CHAR_CHAT_PROVIDER")
            or None
        )
        if isinstance(raw_provider, str):
            raw_provider = raw_provider.strip() or None
        raw_model = (body.model or os.getenv("CHAR_CHAT_MODEL") or "local-test").strip()

        class _ProviderModelResolutionRequest:
            def __init__(self, provider_value: Optional[str], model_value: str):
                self.api_provider = provider_value
                self.model = model_value

        provider = (raw_provider or default_provider).strip()
        model = raw_model or "local-test"
        routing_decision = None
        if auto_model_requested:
            try:
                credential_runtime = _new_character_credential_runtime(
                    http_request,
                    current_user,
                )
            except ByokResolutionError as exc:
                raise_detached_error(_character_credential_http_exception(exc))
            routing_decision = await _require_character_auto_route(
                chat_id, body, raw_provider, formatted, routing_decision_store, current_user, credential_runtime,
            )
        try:
            resolution_req = _ProviderModelResolutionRequest(raw_provider, raw_model)
            (
                _metrics_provider,
                _metrics_model,
                selected_provider,
                selected_model,
                provider_debug,
            ) = _chat_service.resolve_provider_and_model(
                request_data=resolution_req,
                metrics_default_provider=default_provider,
                normalize_default_provider=default_provider,
                routing_decision=routing_decision,
            )
            provider = canonical_provider_name(selected_provider or provider)
            model = (selected_model or model).strip()
            logger.debug("Character provider/model resolution: {}", provider_debug)
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.exception("Character provider/model resolution failed")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "error_code": "provider_model_resolution_failed",
                    "message": "Failed to resolve provider and model for character chat completion.",
                },
            ) from exc
        await _check_character_completion_limits(
            chat_id, body, db, prompt, current_user, provider, model,
            validate_model=strict_model_selection and explicit_model_requested,
        )

        # Attempt provider call; allow offline simulation for local-llm in test/dev.
        # Offline simulation toggle (supports new flags for clarity, backward compatible with ALLOW_LOCAL_LLM_CALLS)
        enable_local_llm = _common.parse_boolean(os.getenv("ENABLE_LOCAL_LLM_PROVIDER"))
        disable_offline_sim = _common.parse_boolean(os.getenv("DISABLE_OFFLINE_SIM"))
        legacy_allow_local = _common.parse_boolean(os.getenv("ALLOW_LOCAL_LLM_CALLS"))
        offline_sim = provider == "local-llm" and not (enable_local_llm or disable_offline_sim or legacy_allow_local)
        streams_unified = str(os.getenv("STREAMS_UNIFIED", "0")).strip().lower() in {"1", "true", "on", "yes"}
        turn_prompt_guardrail_diagnostics = _check_character_prompt_cost(prompt, body, provider, model)
        llm_resp = None
        provider_credentials: Any = None
        stream_resource_holder: dict[str, Any] = {}
        stream_success_state = {"successful": False}
        if not offline_sim:
            if credential_runtime is None:
                try:
                    credential_runtime = _new_character_credential_runtime(
                        http_request,
                        current_user,
                    )
                except ByokResolutionError as exc:
                    raise_detached_error(_character_credential_http_exception(exc))
            try:
                provider_credentials = await credential_runtime.resolve(
                    provider,
                    model=model,
                )
                provider_key = canonical_provider_name(provider)
                if _provider_metadata.provider_requires_api_key(provider_key) and not provider_auth_is_resolved(
                    provider_key,
                    api_key=provider_credentials.api_key,
                    app_config=provider_credentials.app_config,
                    credentials_resolved=provider_credentials.credentials_resolved,
                ):
                    record_byok_missing_credentials(provider_key, operation="character_chat")
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail={
                            "error_code": "missing_provider_credentials",
                            "message": f"Provider '{provider}' requires an API key.",
                        },
                    )

                # Enforce per-minute completion rate only for real provider calls.
                await prompt.rate_limiter.check_chat_completion_rate(current_user.id)
                llm_resp = await _execute_character_provider_call(
                    partial(
                        _chat_service.perform_chat_api_call,
                        api_endpoint=provider, llm_surface="character.completion",
                        messages_payload=formatted,
                        api_key=provider_credentials.api_key,
                        temp=prompt.resolved_temperature,
                        top_p=prompt.resolved_top_p,
                        repetition_penalty=prompt.resolved_repetition_penalty,
                        stop=prompt.resolved_stop,
                        model=model,
                        max_tokens=body.max_tokens,
                        tools=body.tools,
                        tool_choice=body.tool_choice,
                        billing_prompt_cache_intent=body.billing_prompt_cache_intent,
                        inference_prefix_cache_intent=body.inference_prefix_cache_intent,
                        streaming=bool(body.stream),
                        user_identifier=str(current_user.id),
                        app_config=provider_credentials.app_config,
                        credentials_resolved=provider_credentials.credentials_resolved,
                        timeout=CHARACTER_PROVIDER_CALL_TIMEOUT_SECONDS,
                        **{
                            PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials,
                        },
                    ),
                    credential_runtime=credential_runtime,
                    provider_credentials=provider_credentials,
                    credential_runtime_cleanup_claimed=credential_runtime_cleanup_claimed,
                )
                if bool(body.stream) and _is_character_lazy_stream(llm_resp):
                    stream_cleanup = _build_character_stream_cleanup(
                        runtime=credential_runtime,
                        credentials=provider_credentials,
                        source=llm_resp,
                        resource_holder=stream_resource_holder,
                        success_state=stream_success_state,
                        cleanup_claimed=credential_runtime_cleanup_claimed,
                    )
            except ByokResolutionError as exc:
                raise_detached_error(_character_credential_http_exception(exc))

        # Intermediaries must deliver SSE frames without compression buffering.
        sse_headers = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}

        # Initialize assistant_text to avoid potential UnboundLocalError in edge cases
        assistant_text = ""

        if offline_sim:
            # Simple deterministic response for tests/offline dev
            last_user = None
            for m in reversed(formatted):
                if m.get("role") == "user":
                    last_user = _extract_character_latest_user_turn_text([m])
                    break
            assistant_text = (last_user or "OK").strip()
            assistant_tool_calls = []
            # Streaming stub for offline-sim: emit SSE with plain text chunks and [DONE]
            if bool(body.stream):
                return _stream_text_as_sse(assistant_text or "OK", model, sse_headers)
        else:
            # For streaming, assistant text is not finalized here; skip extraction.
            assistant_tool_calls = []
            if not bool(body.stream):
                assistant_text = _extract_text(llm_resp).strip()
                if _character_response_has_nonempty_content(llm_resp):
                    await credential_runtime.mark_used(provider_credentials)
                # Try to extract tool calls if present (OpenAI-like shape)
                try:
                    if isinstance(llm_resp, dict):
                        tool_calls = llm_resp.get("choices", [{}])[0].get("message", {}).get("tool_calls")
                        if isinstance(tool_calls, list):
                            assistant_tool_calls = tool_calls
                except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                    pass

        # If streaming requested and we have a generator, stream SSE (real providers)
        if not offline_sim and bool(body.stream):
            if not _is_character_lazy_stream(llm_resp):
                assistant_text_fallback = _extract_text(llm_resp).strip()
                if _character_response_has_nonempty_content(llm_resp):
                    await credential_runtime.mark_used(provider_credentials)
                return _stream_text_as_sse(assistant_text_fallback, model, sse_headers)

            if stream_cleanup is None:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Character stream setup failed",
                )

            response = _character_provider_stream_response(
                llm_resp, streams_unified, stream_cleanup, stream_resource_holder, stream_success_state,
                credential_runtime_cleanup_claimed, sse_headers,
            )
            credential_runtime_owned_by_stream = True
            return response

        return _finish_character_completion(
            chat_id, body, db, current_user, background_tasks, prompt, provider, model,
            assistant_text, assistant_tool_calls, turn_prompt_guardrail_diagnostics,
        )

    except asyncio.CancelledError:
        raise
    except ByokResolutionError as exc:
        raise_detached_error(_character_credential_http_exception(exc))
    except HTTPException:
        raise
    except InputError as e:
        logger.warning(f"Input error in character chat completion for {chat_id}: {e}")
        raise map_db_error_to_http(
            e,
            payload_too_large_substrings=("exceeds maximum",),
        ) from e
    except ConflictError as e:
        logger.warning(f"Conflict in character chat completion for {chat_id}: {e}")
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as e:
        logger.error(f"DB error in character chat completion for {chat_id}: {e}")
        raise map_db_error_to_http(e, default_detail="Failed to complete character chat") from e
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error in character chat completion for {chat_id}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="An unexpected error occurred during character chat completion") from e
    finally:
        if (
            credential_runtime is not None
            and not credential_runtime_owned_by_stream
            and not credential_runtime_cleanup_claimed.is_set()
        ):
            if stream_cleanup is not None:
                await stream_cleanup()
            else:
                await await_owned_worker(credential_runtime.close())


@router.get("/", response_model=ChatSessionListResponse,
            summary="List user's chat sessions", tags=["Chat Sessions"])
async def list_chat_sessions(
    character_id: Optional[int] = Query(None, description="Filter by character ID"),
    character_scope: Literal["all", "character", "non_character"] = Query(
        "all",
        description="Filter chats by whether they are character-backed or not",
    ),
    limit: int = Query(50, ge=1, le=200, description="Number of items to return"),
    offset: int = Query(0, ge=0, description="Number of items to skip"),
    include_deleted: bool = Query(False, description="Include soft-deleted chats"),
    deleted_only: bool = Query(False, description="Return only soft-deleted chats"),
    include_settings: bool = Query(
        False,
        description="Include per-chat settings payload for each returned chat.",
    ),
    scope_type: Optional[Literal["global", "workspace"]] = Query(None, description="Scope filter: 'global' or 'workspace'"),
    workspace_id: Optional[str] = Query(None, description="Workspace ID (required when scope_type='workspace')"),
    include_message_counts: bool = Query(
        True,
        description="Include message counts for each returned chat.",
    ),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    List all chat sessions for the current user.

    Args:
        character_id: Optional character ID filter
        limit: Maximum number of items to return
        offset: Number of items to skip
        db: Database instance
        current_user: Authenticated user

    Returns:
        List of chat sessions with pagination info
    """
    try:
        user_id_str = str(current_user.id)
        include_deleted_effective = include_deleted or deleted_only
        scope = _resolve_chat_scope(scope_type, workspace_id)
        if character_id is not None and character_scope == "non_character":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="character_scope=non_character cannot be combined with character_id",
            )

        if character_id is not None:
            # Get conversations for specific character scoped to current user
            conversations = db.get_conversations_for_user_and_character(
                user_id_str,
                character_id,
                limit=limit,
                offset=offset,
                include_deleted=include_deleted_effective,
                deleted_only=deleted_only,
                scope_type=scope.scope_type,
                workspace_id=scope.workspace_id,
            )
            try:
                total_count = db.count_conversations_for_user_by_character(
                    user_id_str,
                    character_id,
                    include_deleted=include_deleted_effective,
                    deleted_only=deleted_only,
                    scope_type=scope.scope_type,
                    workspace_id=scope.workspace_id,
                )
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                # Fallback: filter by client_id in-memory if efficient count isn't available
                total_count = len([c for c in conversations if c.get('client_id') == user_id_str])
        else:
            # Efficient path: list conversations for this user directly
            conversations = db.get_conversations_for_user(
                user_id_str,
                limit=limit,
                offset=offset,
                include_deleted=include_deleted_effective,
                deleted_only=deleted_only,
                scope_type=scope.scope_type,
                workspace_id=scope.workspace_id,
                character_scope=character_scope,
            )
            try:
                total_count = db.count_conversations_for_user(
                    user_id_str,
                    include_deleted=include_deleted_effective,
                    deleted_only=deleted_only,
                    character_scope=character_scope,
                    scope_type=scope.scope_type,
                    workspace_id=scope.workspace_id,
                )
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                total_count = len(conversations)

        # Filter by client_id for security (redundant in happy path, kept defensively)
        user_conversations = [conv for conv in conversations if conv.get('client_id') == user_id_str]

        # Sort by last_modified descending
        user_conversations.sort(key=lambda x: x.get('last_modified', ''), reverse=True)

        # Note: pagination was already applied at DB level, no need to slice again

        if include_message_counts:
            message_counts: dict[str, int] = {}
            countable_conversation_ids = [
                str(conv["id"])
                for conv in user_conversations
                if conv.get("id") and not conv.get("deleted")
            ]
            if countable_conversation_ids:
                try:
                    message_counts = db.count_messages_for_conversations(countable_conversation_ids)
                except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                    message_counts = {}

            for conv in user_conversations:
                if conv.get("deleted"):
                    conv["message_count"] = 0
                    continue

                conv_id = conv.get("id")
                if conv_id in message_counts:
                    conv["message_count"] = message_counts.get(conv_id, 0)
                    continue

                # Bounded fallback: a per-conversation COUNT(*) — never
                # materialize message rows just to count them.
                try:
                    conv["message_count"] = db.count_messages_for_conversation(conv_id)
                except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                    conv["message_count"] = 0
        else:
            for conv in user_conversations:
                conv["message_count"] = None

        character_names, persona_names = _conversation_assistant_name_lookups(
            db,
            user_conversations,
            user_id_str,
        )
        chats: list[ChatSessionListItem] = []
        workspace_visibility_cache: dict[str, bool] = {}
        settings_map: dict[str, dict[str, Any]] = {}
        if include_settings:
            settings_ids = [str(conv["id"]) for conv in user_conversations if conv.get("id")]
            if settings_ids:
                if hasattr(db, "get_conversation_settings_for_ids"):
                    settings_map = db.get_conversation_settings_for_ids(settings_ids)
                else:
                    # Compatibility fallback for DB objects exposing only the
                    # per-conversation API.
                    settings_map = {
                        conv_id: row
                        for conv_id in settings_ids
                        if (row := db.get_conversation_settings(conv_id)) is not None
                    }
        for conv in user_conversations:
            settings_payload: Optional[dict[str, Any]] = None
            if include_settings:
                settings_row = settings_map.get(str(conv['id']))
                stored_settings = (settings_row or {}).get("settings")
                settings_payload = _public_chat_settings(stored_settings)
            chats.append(
                _convert_db_conversation_to_list_item(
                    _attach_conversation_assistant_names_from_lookups(
                        conv,
                        character_names=character_names,
                        persona_names=persona_names,
                    ),
                    settings=settings_payload,
                    db=db, user_id=user_id_str,
                    workspace_visibility_cache=workspace_visibility_cache,
                )
            )

        return ChatSessionListResponse(
            chats=chats,
            total=total_count,
            limit=limit,
            offset=offset,
            pagination=build_offset_pagination_meta(
                total=total_count,
                limit=limit,
                offset=offset,
                count=len(chats),
            ),
        )

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error listing chat sessions: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while listing chat sessions"
        ) from e


@router.put("/{chat_id}", response_model=ChatSessionResponse,
            summary="Update chat session", tags=["Chat Sessions"])
async def update_chat_session(
    update_data: ChatSessionUpdate,
    chat_id: str = Path(..., description="Chat session ID"),
    expected_version: int = Query(..., description="Expected version for optimistic locking"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    Update a chat session's metadata.

    Args:
        chat_id: Chat session ID
        update_data: Update data
        expected_version: Expected version for optimistic locking
        db: Database instance
        current_user: Authenticated user

    Returns:
        Updated chat session details

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized, 409 if version conflict
    """
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        # Get current conversation
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

        # Check version
        if conversation.get('version', 1) != expected_version:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Version mismatch. Expected {expected_version}, found {conversation.get('version', 1)}"
            )

        # Update fields via DB abstraction with optimistic locking
        update_fields = update_data.model_dump(exclude_unset=True)
        # Only allow supported fields
        allowed_update = {
            k: v
            for k, v in update_fields.items()
            if k in {"title", "rating", "state", "topic_label", "cluster_id", "source", "external_ref"}
        }
        sync_service = _active_chat_sync_service(current_user, scope)
        if sync_service is not None:
            projected = dict(conversation)
            projected.update(allowed_update)
            try:
                capture_server_origin_mutation(
                    sync_service,
                    user_id=str(current_user.id),
                    domain="chat.conversation",
                    operation="upsert",
                    object_id=chat_id,
                    payload=_conversation_sync_payload(projected),
                    source="server_api",
                )
            except Exception as sync_exc:
                raise _chat_sync_http_error(sync_exc) from sync_exc
        else:
            # db.update_conversation updates metadata and bumps version even if payload is empty
            db.update_conversation(chat_id, allowed_update, expected_version)

        # Retrieve updated conversation
        updated_conv = db.get_conversation_by_id(chat_id)
        if updated_conv:
            messages = db.get_messages_for_conversation(chat_id, limit=1000)
            updated_conv['message_count'] = len(messages) if messages else 0

        return _convert_db_conversation_to_response(
            _attach_conversation_assistant_names(
                db,
                updated_conv,
                str(current_user.id),
            ),
            resume_state=db.conversation_resume_store.get_roleplay_resume_state(chat_id),
            db=db, user_id=str(current_user.id),
        )

    except ConflictError as e:
        # Optimistic locking or state conflicts
        logger.warning(f"Conflict updating chat session {chat_id}: {e}")
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as e:
        logger.error(f"DB error updating chat session {chat_id}: {e}", exc_info=True)
        raise map_db_error_to_http(e, default_detail="Failed to update chat session") from e
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error updating chat session {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while updating chat session"
        ) from e


@router.get(
    "/{chat_id}/settings",
    response_model=ChatSettingsResponse,
    summary="Get chat settings",
    dependencies=[Depends(require_expected_user)],
    tags=["Chat Sessions"],
)
async def get_chat_settings(
    chat_id: str = Path(..., description="Chat session ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    return await run_in_threadpool(_get_chat_settings_sync, chat_id, scope_type, workspace_id, db, current_user)


def _get_chat_settings_sync(
    chat_id: str,
    scope_type: Literal["global", "workspace"] | None,
    workspace_id: str | None,
    db: CharactersRAGDB,
    current_user: User,
) -> ChatSettingsResponse:
    """Keep attachment lookups and the settings operation on one worker thread."""
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

        settings_row = db.get_conversation_settings(chat_id)
        settings = _public_chat_settings(
            (settings_row.get("settings") or {}) if settings_row else {}
        )
        # Internal bootstrap metadata alone should not count as user-visible settings.
        if settings and set(settings.keys()) <= {"greetingsChecksum"}:
            settings = {}

        settings = _validate_chat_settings_payload(
            settings,
            owner_user_id=str(current_user.id),
            strip_invalid_deep_research=True,
        )

        # Normalize stored enum values so the client always gets valid scopes.
        _SCOPE_DEFAULTS = {
            "greetingScope": ("chat", {"chat", "character"}),
            "presetScope": ("character", {"chat", "character"}),
            "memoryScope": ("shared", {"shared", "character", "both"}),
        }
        for scope_key, (default_val, allowed) in _SCOPE_DEFAULTS.items():
            raw = settings.get(scope_key)
            if raw is not None:
                normalized = raw.strip().lower() if isinstance(raw, str) else None
                if normalized not in allowed:
                    settings[scope_key] = default_val

        # Normalize characterMemoryById string entries to dicts on read.
        mem_by_id = settings.get("characterMemoryById")
        if isinstance(mem_by_id, dict):
            for cid, entry in mem_by_id.items():
                if isinstance(entry, str):
                    mem_by_id[cid] = {"note": entry}

        # Check for greeting staleness if a character is associated.
        warnings: list[str] = []
        char_id = conversation.get("character_id") if conversation else None
        if char_id is not None:
            try:
                character = db.get_character_card_by_id(char_id)
                if character:
                    staleness_warning = _check_greeting_staleness(settings, character)
                    if staleness_warning:
                        warnings.append(staleness_warning)
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                pass  # best-effort

        return ChatSettingsResponse(
            conversation_id=chat_id,
            settings=settings,
            last_modified=(settings_row or {}).get("last_modified") or datetime.now(timezone.utc),
            warnings=warnings or None,
        )
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Error fetching chat settings for {chat_id}: {exc}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to fetch chat settings") from exc


@router.put(
    "/{chat_id}/settings",
    response_model=ChatSettingsResponse,
    summary="Update chat settings",
    dependencies=[Depends(require_expected_user)],
    tags=["Chat Sessions"],
)
async def update_chat_settings(
    payload: ChatSettingsUpdate,
    chat_id: str = Path(..., description="Chat session ID"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    return await run_in_threadpool(_update_chat_settings_sync, payload, chat_id, scope_type, workspace_id, db, current_user)


def _update_chat_settings_sync(
    payload: ChatSettingsUpdate,
    chat_id: str,
    scope_type: Literal["global", "workspace"] | None,
    workspace_id: str | None,
    db: CharactersRAGDB,
    current_user: User,
) -> ChatSettingsResponse:
    """Keep attachment lookups and the settings operation on one worker thread."""
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

        reserved_keys = _INTERNAL_CHAT_SETTINGS_KEYS.intersection(
            (payload.settings or {}).keys()
        )
        if reserved_keys:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"{sorted(reserved_keys)[0]} is reserved resume-contract state",
            )

        incoming_settings = _validate_chat_settings_payload(
            payload.settings or {},
            owner_user_id=str(current_user.id),
        )

        with db.transaction() as conn:
            resume_state = db.conversation_resume_store.get_roleplay_resume_state(
                chat_id,
                conn=conn,
                lock_for_update=True,
                owner_client_id=str(current_user.id),
            )
            conversation = _verify_chat_ownership(resume_state.get("conversation"), current_user.id, chat_id, scope)
            existing_settings = resume_state.get("settings") or {}
            merged_settings = _merge_conversation_settings(
                existing_settings,
                incoming_settings,
            )
            internal_settings = {
                key: existing_settings[key]
                for key in _INTERNAL_CHAT_SETTINGS_KEYS
                if key in existing_settings
            }
            merged_settings = _validate_chat_settings_payload(
                _public_chat_settings(merged_settings),
                owner_user_id=str(current_user.id),
            )
            merged_settings.update(internal_settings)

            snapshot = resume_state.get("behavior_snapshot")
            snapshot_valid = (
                isinstance(snapshot, Mapping) and snapshot.get("status") == "valid"
            )
            if snapshot_valid:
                reject_resumable_behavior_credentials(incoming_settings)
            if snapshot_valid and _BEHAVIOR_SETTING_KEYS.intersection(incoming_settings):
                materialization_keys = set(incoming_settings)
                if not _incoming_settings_timestamp_wins(
                    _parse_iso_timestamp(existing_settings.get("updatedAt")),
                    _parse_iso_timestamp(incoming_settings.get("updatedAt")),
                ):
                    # A discarded assignment cannot refresh frozen catalog content.
                    # Previously absent fields still survive the existing merge.
                    materialization_keys.difference_update(
                        {"chat_dictionary_id", "chat_dictionary_ids", "conversationContext"}.intersection(existing_settings)
                    )
                materialized = materialize_roleplay_behavior_settings(
                    conn,
                    conversation=conversation,
                    resume_state=resume_state,
                    merged_settings=merged_settings,
                    owner_user_id=str(current_user.id),
                    changed_keys=materialization_keys,
                )
                if materialized is not None:
                    merged_settings["roleplayBehaviorV1"] = materialized
                    merged_settings.pop(PENDING_GREETING_SETTINGS_KEY, None)
                    merged_settings["roleplayResumeV1"] = {
                        "resumeEligible": True,
                        "resumeIneligibleReason": None,
                        "effectiveCompletion": materialized["values"][
                            "effective_completion"
                        ],
                    }
                elif "greetingSelectionId" in incoming_settings or (
                    incoming_settings.get("useCharacterDefault") is True
                ):
                    selection_id = merged_settings.get("greetingSelectionId")
                    if (
                        incoming_settings.get("useCharacterDefault") is True
                        and "greetingSelectionId" not in incoming_settings
                    ):
                        selection_id = None
                        merged_settings["greetingSelectionId"] = None
                    if isinstance(selection_id, str) and selection_id.strip():
                        pending_greeting = build_pending_greeting_authority(
                            conn,
                            conversation=conversation,
                            resume_state=resume_state,
                            selection_id=selection_id,
                        )
                        merged_settings[PENDING_GREETING_SETTINGS_KEY] = pending_greeting
                        merged_settings["greetingsChecksum"] = pending_greeting["values"][
                            "greetings_checksum"
                        ]
                    else:
                        merged_settings.pop(PENDING_GREETING_SETTINGS_KEY, None)

            merged_settings = _validate_final_chat_settings_storage(
                merged_settings,
                resume_state=resume_state,
                conversation=conversation,
            )

            if not db.upsert_conversation_settings(
                chat_id,
                merged_settings,
                conn=conn,
                expected_settings_version=resume_state["settings_version"] or 0,
            ):
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to update chat settings",
                )

        settings_row = db.get_conversation_settings(chat_id)

        return ChatSettingsResponse(
            conversation_id=chat_id,
            settings=_public_chat_settings(
                (settings_row or {}).get("settings") or merged_settings
            ),
            last_modified=(settings_row or {}).get("last_modified") or datetime.now(timezone.utc),
        )
    except HTTPException:
        raise
    except ConflictError as exc:
        logger.warning(f"Concurrent settings update for {chat_id}: {exc}")
        raise map_db_error_to_http(exc) from exc
    except InputError as exc:
        logger.warning(f"Invalid behavior settings for {chat_id}: {exc}")
        raise map_db_error_to_http(exc) from exc
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Error updating chat settings for {chat_id}: {exc}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to update chat settings") from exc


@router.delete(
    "/{chat_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete chat session",
    tags=["Chat Sessions"],
)
async def delete_chat_session(
    chat_id: str = Path(..., description="Chat session ID"),
    expected_version: Optional[int] = Query(None, description="Expected version for optimistic locking"),
    hard_delete: bool = Query(False, description="Permanently delete a chat already in trash"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
) -> Response:
    """
    Soft delete a chat session (move it to Trash), or permanently delete a trashed one.

    Moving a chat to Trash only marks the conversation row deleted. Its messages
    are left untouched: every message read joins on the conversation's
    ``deleted`` flag, so they are hidden while the chat is in Trash, and
    ``POST /{chat_id}/restore`` brings the transcript back exactly as it was.
    Messages the user deleted individually before trashing stay deleted.

    Args:
        chat_id: Chat session ID
        expected_version: Expected version for optimistic locking
        db: Database instance
        current_user: Authenticated user

    Raises:
        HTTPException: 404 if not found, 403 if unauthorized, 409 if version conflict
    """
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        # Get current conversation. Hard-delete may target already deleted rows.
        conversation = db.get_conversation_by_id(chat_id, include_deleted=hard_delete)
        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

        if hard_delete:
            if not conversation.get("deleted"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Chat must be in trash before permanent delete.",
                )

            if expected_version is not None and conversation.get('version', 1) != expected_version:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Version mismatch. Expected {expected_version}, found {conversation.get('version', 1)}"
                )

            if _active_chat_sync_service(current_user, scope) is not None:
                raise _chat_hard_delete_sync_unsupported_error()

            deleted_ok = db.hard_delete_conversation(chat_id)
            if not deleted_ok:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Chat session {chat_id} not found",
                )
            logger.info(f"Hard deleted chat session {chat_id} by user {current_user.id}")
            return Response(status_code=status.HTTP_204_NO_CONTENT)

        # Check version if provided
        if expected_version is not None and conversation.get('version', 1) != expected_version:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Version mismatch. Expected {expected_version}, found {conversation.get('version', 1)}"
            )

        sync_service = _active_chat_sync_service(current_user, scope)
        if sync_service is not None:
            try:
                child_messages: list[dict[str, Any]] = []
                fetch_offset = 0
                fetch_limit = 100
                while True:
                    batch = db.get_messages_for_conversation(
                        chat_id,
                        limit=fetch_limit,
                        offset=fetch_offset,
                    )
                    if not batch:
                        break
                    child_messages.extend(batch)
                    if len(batch) < fetch_limit:
                        break
                    fetch_offset += fetch_limit

                # Rows Sync never saw (the chat predates the profile, or a message was saved
                # by a path that publishes nothing) are deleted directly, as without a
                # profile (#3181), and then published by id, so a device that kept a copy
                # outside Sync deletes it too (Q8). Published rows are tombstoned as before.
                # Either way every message goes first, then the chat.
                message_versions = {
                    str(message["id"]): message.get("version", 1) for message in child_messages if message.get("id")
                }
                chat_object = ("chat.conversation", chat_id)
                owner = str(current_user.id)

                def message_tombstone_payload(message_id: str) -> dict[str, object]:
                    return _message_tombstone_payload(message_id, chat_id, owner)

                chat_tombstone_payload = conversation_tombstone_payload(chat_id, owner)

                # Each direct delete records its id-only tombstones in its own transaction
                # (owner decision 35). Whether Sync takes them is known only after it commits:
                # if the dataset is blocked or Sync fails, the outbox drain publishes them
                # later, messages before the chat; if they are published at once, the drain
                # finds them and drops the records.
                def delete_messages_directly(unpublished: Sequence[tuple[str, str]]) -> None:
                    # The chat is in the list when it is unpublished too. It goes last, below.
                    with db.transaction() as conn:
                        for domain, message_id in unpublished:
                            if domain == "chat.message":
                                db.soft_delete_message(message_id, message_versions[message_id], conn=conn)
                                db.sync_outbox.enqueue(
                                    conn,
                                    owner_id=owner,
                                    domain="chat.message",
                                    object_id=message_id,
                                    conversation_id=chat_id,
                                    tombstone_payload=message_tombstone_payload(message_id),
                                )

                def delete_chat_directly(_unpublished: Sequence[tuple[str, str]]) -> None:
                    with db.transaction() as conn:
                        db.soft_delete_conversation(
                            chat_id,
                            expected_version if expected_version is not None else conversation.get('version', 1),
                        )
                        db.sync_outbox.enqueue(
                            conn,
                            owner_id=owner,
                            domain="chat.conversation",
                            object_id=chat_id,
                            tombstone_payload=chat_tombstone_payload,
                        )

                # One check covers the whole chat, so a dataset that cannot take a needed
                # tombstone refuses the request before anything is deleted.
                published = await run_in_threadpool(
                    delete_unenrolled_server_origin_objects,
                    sync_service,
                    user_id=owner,
                    objects=[*(("chat.message", message_id) for message_id in message_versions), chat_object],
                    delete=delete_messages_directly,
                    # The chat is not deleted by this call, so only its messages are published here.
                    tombstones=[
                        AppliedServerOriginObject(
                            domain="chat.message",
                            operation="tombstone",
                            object_id=message_id,
                            parent_id=chat_id,
                            payload=message_tombstone_payload(message_id),
                        )
                        for message_id in message_versions
                    ],
                    source="server_api",
                )
                for domain, message_id in published:
                    if domain != "chat.message":
                        continue
                    capture_server_origin_mutation(
                        sync_service,
                        user_id=owner,
                        domain="chat.message",
                        operation="tombstone",
                        object_id=message_id,
                        parent_id=chat_id,
                        payload=message_tombstone_payload(message_id),
                        source="server_api",
                    )
                chat_is_published = chat_object in published
                if not chat_is_published:
                    # Checked again under the fence: the chat is deleted directly only if it
                    # still has no Sync history.
                    chat_is_published = bool(
                        await run_in_threadpool(
                            delete_unenrolled_server_origin_objects,
                            sync_service,
                            user_id=owner,
                            objects=[chat_object],
                            delete=delete_chat_directly,
                            tombstones=[
                                AppliedServerOriginObject(
                                    domain="chat.conversation",
                                    operation="tombstone",
                                    object_id=chat_id,
                                    payload=chat_tombstone_payload,
                                )
                            ],
                            source="server_api",
                        )
                    )
                if chat_is_published:
                    capture_server_origin_mutation(
                        sync_service,
                        user_id=owner,
                        domain="chat.conversation",
                        operation="tombstone",
                        object_id=chat_id,
                        payload=chat_tombstone_payload,
                        source="server_api",
                    )
            except (ConflictError, CharactersRAGDBError, InputError):
                # A refused direct delete, or its outbox record, is the owner database's answer,
                # not a Sync failure. ChaChaNotes' InputError is a ValueError, not a CharactersRAGDBError.
                raise
            except Exception as sync_exc:
                raise _chat_sync_http_error(sync_exc) from sync_exc
            logger.info(f"Soft deleted chat session {chat_id} by user {current_user.id}")
            return Response(status_code=status.HTTP_204_NO_CONTENT)

        # Trash only the conversation row. Its messages stay as they are, hidden by
        # the conversation's deleted flag, so restore returns the same transcript
        # and never resurrects messages that were deleted individually beforehand
        # (CS-N2, #3104).
        exp_ver = expected_version if expected_version is not None else conversation.get('version', 1)
        db.soft_delete_conversation(chat_id, exp_ver)

        logger.info(f"Soft deleted chat session {chat_id} by user {current_user.id}")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    except ConflictError as e:
        logger.warning(f"Conflict deleting chat session {chat_id}: {e}")
        raise map_db_error_to_http(e) from e
    except (CharactersRAGDBError, InputError) as e:
        logger.error(f"DB error deleting chat session {chat_id}: {e}", exc_info=True)
        # An InputError here comes from the server's own outbox write, not from the request.
        raise map_db_error_to_http(
            e,
            default_detail="Failed to delete chat session",
            input_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            input_detail="Failed to delete chat session",
        ) from e
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error deleting chat session {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while deleting chat session"
        ) from e


@router.post(
    "/{chat_id}/restore",
    response_model=ChatSessionResponse,
    summary="Restore chat session from trash",
    tags=["Chat Sessions"],
)
async def restore_chat_session(
    chat_id: str = Path(..., description="Chat session ID"),
    expected_version: Optional[int] = Query(None, description="Expected version for optimistic locking"),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    try:
        scope = _resolve_chat_scope(scope_type, workspace_id)
        conversation = db.get_conversation_by_id(chat_id, include_deleted=True)
        _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

        # Already active: return current state as idempotent success.
        if not conversation.get("deleted"):
            db.restore_conversation(
                chat_id,
                expected_version if expected_version is not None else conversation.get("version", 1),
                require_already_active=True,
            )
            try:
                conversation['message_count'] = db.count_messages_for_conversation(chat_id)
            except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                conversation['message_count'] = 0
            return _convert_db_conversation_to_response(
                _attach_conversation_assistant_names(
                    db,
                    conversation,
                    str(current_user.id),
                ),
                resume_state=db.conversation_resume_store.get_roleplay_resume_state(chat_id),
                db=db, user_id=str(current_user.id),
            )

        if _active_chat_sync_service(current_user, scope) is not None:
            raise _chat_restore_sync_unsupported_error()

        exp_ver = expected_version if expected_version is not None else conversation.get("version", 1)
        db.restore_conversation(chat_id, exp_ver)

        restored = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(restored, current_user.id, chat_id, scope)
        try:
            restored['message_count'] = db.count_messages_for_conversation(chat_id)
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            restored['message_count'] = 0
        return _convert_db_conversation_to_response(
            _attach_conversation_assistant_names(
                db,
                restored,
                str(current_user.id),
            ),
            resume_state=db.conversation_resume_store.get_roleplay_resume_state(chat_id),
            db=db, user_id=str(current_user.id),
        )

    except ConflictError as e:
        logger.warning(f"Conflict restoring chat session {chat_id}: {e}")
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as e:
        logger.error(f"DB error restoring chat session {chat_id}: {e}", exc_info=True)
        raise map_db_error_to_http(e, default_detail="Failed to restore chat session") from e
    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error restoring chat session {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while restoring chat session",
        ) from e


# ========================================================================
# Note: Character chat completions should use the main /api/v1/chat/completions endpoint
# To get messages formatted for completions, use:
# GET /api/v1/chats/{chat_id}/messages?format_for_completions=true&include_character_context=true
# ========================================================================


# ========================================================================
# Chat Export Endpoint
# ========================================================================

# Maximum messages per export page to prevent DoS
MAX_EXPORT_PAGE_SIZE = 5000
DEFAULT_EXPORT_PAGE_SIZE = 1000


@router.get("/{chat_id}/export",
            summary="Export chat history", tags=["Chat Export"])
async def export_chat_history(
    chat_id: str = Path(..., description="Chat session ID"),
    format: str = Query("json", description="Export format (json, markdown, text)"),
    include_metadata: bool = Query(True, description="Include chat metadata"),
    include_character: bool = Query(True, description="Include character info"),
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(DEFAULT_EXPORT_PAGE_SIZE, ge=1, le=MAX_EXPORT_PAGE_SIZE,
                          description=f"Messages per page (max {MAX_EXPORT_PAGE_SIZE})"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user)
):
    """
    Export chat history in various formats with pagination support.

    Args:
        chat_id: Chat session ID to export
        format: Export format (json, markdown, text)
        include_metadata: Whether to include metadata
        include_character: Whether to include character info
        page: Page number (1-indexed, default 1)
        page_size: Number of messages per page (default 1000, max 5000)
        db: Database instance
        current_user: Authenticated user

    Returns:
        Chat history in requested format with pagination info

    Raises:
        HTTPException: 404 if chat not found, 403 if unauthorized
    """
    try:
        # Get conversation
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id)

        settings_row = db.get_conversation_settings(chat_id)
        history_messages = db.get_messages_for_conversation(chat_id, limit=1000, offset=0) or []
        history_messages = [m for m in history_messages if not m.get("deleted")]
        turn_context = _resolve_chat_turn_context(
            db=db,
            conversation=conversation,
            settings_row=settings_row,
            history_messages=history_messages,
        )
        participant_aliases = turn_context.get("participant_aliases") or set()
        primary_character_name = turn_context.get("primary_character_name")

        # Get character info if requested
        character = None
        if include_character:
            character = db.get_character_card_by_id(conversation['character_id'])

        # Get total message count for pagination info
        try:
            total_messages = db.count_messages_for_conversation(chat_id)
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
            # Fallback if count method not available
            total_messages = None

        # Calculate offset for pagination
        offset = (page - 1) * page_size

        # Get messages with pagination
        messages = db.get_messages_for_conversation(chat_id, limit=page_size, offset=offset)

        # Calculate pagination metadata
        total_pages = None
        has_more = False
        if total_messages is not None:
            total_pages = (total_messages + page_size - 1) // page_size
            has_more = page < total_pages

        # Format based on requested type
        if format == "markdown":
            # Markdown format
            lines = []
            if include_metadata:
                lines.append(f"# Chat Export: {conversation.get('title', 'Untitled')}")
                if character:
                    lines.append(f"**Character**: {character.get('name', 'Unknown')}")
                lines.append(f"**Date**: {conversation.get('created_at', '')}")
                if total_messages is not None:
                    lines.append(f"**Messages**: {len(messages)} of {total_messages} (page {page})")
                else:
                    lines.append(f"**Messages**: {len(messages)}")
                lines.append("\n---\n")

            for msg in messages:
                if msg.get('deleted'):
                    continue
                sender = msg.get('sender', 'unknown')
                content = msg.get('content') or ''
                timestamp = msg.get('timestamp', '')
                lines.append(f"**{sender.title()}** ({timestamp}):")
                lines.append(f"{content}\n")

            return {"content": "\n".join(lines), "format": "markdown"}

        elif format == "text":
            # Plain text format
            lines = []
            if include_metadata:
                lines.append(f"Chat: {conversation.get('title', 'Untitled')}")
                if character:
                    lines.append(f"Character: {character.get('name', 'Unknown')}")
                lines.append(f"Date: {conversation.get('created_at', '')}")
                lines.append("-" * 40)

            for msg in messages:
                if msg.get('deleted'):
                    continue
                sender = msg.get('sender', 'unknown')
                content = msg.get('content') or ''
                lines.append(f"{sender}: {content}")

            return {"content": "\n".join(lines), "format": "text"}

        else:
            # JSON format (default)
            export_data = {
                "chat_id": chat_id,
                "character_name": character.get('name', 'Unknown') if character else 'Unknown',
                "character_id": conversation['character_id'],
                "title": conversation.get('title'),
                "created_at": str(conversation.get('created_at', '')),
                "messages": []
            }
            message_metadata_extra: dict[str, Any] = {}
            # Build messages with optional tool_calls per message
            for msg in messages:
                if msg.get('deleted'):
                    continue
                item = {
                    "id": msg.get('id'),
                    "role": msg.get('sender'),
                    "content": msg.get('content') or '',
                    "timestamp": str(msg.get('timestamp', '')),
                    "has_image": bool(msg.get('image_data'))
                }
                try:
                    md = db.get_message_metadata(msg.get('id'))
                except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                    md = None
                role_for_tool_calls = _map_sender_to_role_with_participants(
                    msg.get('sender'),
                    primary_character_name,
                    participant_aliases,
                )
                if md and md.get('tool_calls') is not None:
                    item["tool_calls"] = md.get('tool_calls')
                elif role_for_tool_calls == 'assistant':
                    # Fallback: parse inline suffix [tool_calls]: <json>
                    try:
                        import json as _json
                        import re as _re
                        m = _re.search(r"\[tool_calls\]\s*:\s*(\{.*|\[.*)$", (msg.get('content') or ''), _re.DOTALL)
                        if m:
                            parsed = _json.loads(m.group(1).strip())
                            if isinstance(parsed, dict) and 'tool_calls' in parsed:
                                tc_list = parsed.get('tool_calls')
                            else:
                                tc_list = parsed
                            if isinstance(tc_list, list):
                                item["tool_calls"] = tc_list
                    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS:
                        pass
                export_data["messages"].append(item)
                if include_metadata and md and md.get('extra') is not None and msg.get('id'):
                    message_metadata_extra[msg.get('id')] = md.get('extra')

            if include_metadata:
                export_data["metadata"] = {
                    "total_messages": total_messages if total_messages is not None else len(messages),
                    "rating": conversation.get('rating'),
                    "last_modified": str(conversation.get('last_modified', ''))
                }
                if message_metadata_extra:
                    export_data["message_metadata_extra"] = message_metadata_extra

            # Add pagination info to JSON export
            if total_messages is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Unable to compute canonical pagination metadata for export",
                )
            export_data["pagination"] = {
                "mode": "page",
                "page": page,
                "per_page": page_size,
                "total": total_messages,
                "page_size": page_size,
                "total_pages": total_pages,
                "total_messages": total_messages,
                "has_more": has_more,
                "messages_in_page": len(messages)
            }

            return export_data

    except HTTPException:
        raise
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error exporting chat {chat_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while exporting chat history"
        ) from e


# ========================================================================
# Persist streamed assistant content
# ========================================================================


async def _persist_roleplay_resume_stream(
    chat_id: str, body: CharacterChatStreamPersistRequest, db: CharactersRAGDB,
    current_user: User,
) -> JSONResponse:
    """Verify the exact reply first, then reuse the non-streaming owner lock and generation CAS."""
    from tldw_Server_API.app.core.Character_Chat.roleplay_resume_contract import RoleplayResumeConflictError
    from tldw_Server_API.app.core.Character_Chat.roleplay_resume_prompt import prepare_roleplay_resume
    from tldw_Server_API.app.core.Character_Chat.roleplay_stream_grant import GrantDenied, content_digest, verify_grant

    proof = body.tldw_roleplay_resume_v1
    if proof is None:
        raise HTTPException(status_code=422, detail="Missing protected persist request")
    owner = str(current_user.id)
    generation = proof.generation.model_dump(mode="json")
    content = body.assistant_content
    try:
        if proof.content_sha256 != content_digest(content):
            raise GrantDenied
        authority, events = verify_grant(
            proof.grant, owner=owner, chat_id=chat_id, generation=generation, content=content,
        )
    except GrantDenied as exc:
        raise HTTPException(status_code=403, detail={"saved": False, "code": "invalid_persist_grant"}) from exc

    def validate_persist(count: int) -> None:
        if _active_chat_sync_service(current_user, ConversationScopeParams()) is not None:
            raise RoleplayResumeConflictError("resume_sync_unsupported")
        get_character_rate_limiter().validate_message_limit(chat_id, count)

    try:
        prepared = await run_in_threadpool(prepare_roleplay_resume, db, chat_id, generation, owner_client_id=owner)
    except RoleplayResumeConflictError as exc:
        code = exc.code
        if code in {"history_fence_changed", "snapshot_changed", "settings_changed"}:
            code = "generation_fence_changed"
        raise HTTPException(status_code=409, detail={"saved": False, "code": code}) from exc
    except NotFoundError as exc:
        raise map_db_error_to_http(exc) from exc
    except (BackendDatabaseError, *_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS) as exc:
        logger.warning("Protected Resume pre-commit lookup unavailable error_type={}", type(exc).__name__)
        raise HTTPException(status_code=503, detail={"saved": None, "code": "persistence_unknown"}) from exc

    try:
        if "completed" in prepared:
            receipt, replayed = prepared["completed"], True
            if receipt["assistant_content"] != content:
                raise RoleplayResumeConflictError("idempotency_conflict")
        else:
            if prepared["history_authority"] != authority:
                raise RoleplayResumeConflictError("history_fence_changed")
            receipt, replayed = await await_owned_worker(
                run_in_threadpool(
                    db.conversation_resume_store.commit_roleplay_resume_generation,
                    chat_id, prepared, content, owner_client_id=owner, validate_message_count=validate_persist,
                    emote_events=[CharacterEmoteEvent.model_validate(event) for event in events],
                )
            )
        confirmed = _confirmed_roleplay_receipt(receipt, chat_id=chat_id, generation=generation, content=content)
    except RoleplayResumeConflictError as exc:
        code = exc.code
        if code in {"history_fence_changed", "snapshot_changed", "settings_changed"}:
            code = "generation_fence_changed"
        raise HTTPException(status_code=409, detail={"saved": False, "code": code}) from exc
    except HTTPException as exc:
        if exc.status_code != 403:
            raise
        raise HTTPException(status_code=403, detail={"saved": False, "code": "message_limit_reached"}) from exc
    except (BackendDatabaseError, NotFoundError, *_CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS) as exc:
        logger.warning("Protected Resume persistence unavailable error_type={}", type(exc).__name__)
        raise HTTPException(status_code=503, detail={"saved": None, "code": "persistence_unknown"}) from exc
    result = CharacterChatStreamPersistResponse(
        chat_id=confirmed.chat_id, user_message_id=confirmed.user_message_id,
        assistant_message_id=confirmed.assistant_message_id, saved=confirmed.saved,
    )
    return JSONResponse(
        content=result.model_dump(mode="json"),
        headers={"Idempotency-Replayed": "true" if replayed else "false", "Cache-Control": "no-store"},
    )


@router.post(
    "/{chat_id}/completions/persist",
    response_model=CharacterChatStreamPersistResponse,
    response_model_exclude_unset=True,
    summary="Persist streamed assistant content",
    description=(
        "Persist an assistant message after a streamed completion. "
        "Optionally links to a prior user_message_id and stores tool_calls metadata."
    ),
    tags=["Chat Sessions"],
)
async def persist_streamed_assistant_message(
    request: Request,
    chat_id: str = Path(..., description="Chat session ID"),
    body: CharacterChatStreamPersistRequest = Body(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    if body.tldw_roleplay_resume_v1 is not None:
        _reject_session_workspace_scope(request)
        return await _persist_roleplay_resume_stream(chat_id, body, db, current_user)
    try:
        conversation = db.get_conversation_by_id(chat_id)
        _verify_chat_ownership(conversation, current_user.id, chat_id)
        conversation_scope = _resolve_chat_scope(
            conversation.get("scope_type"),
            conversation.get("workspace_id"),
        )
        if _active_chat_sync_service(current_user, conversation_scope) is not None:
            raise _chat_completion_persist_sync_unsupported_error()

        if body.tldw_history_admission_v1 is not None:
            # Client-composed result provenance is stable across later branch,
            # participant, and live-card changes. These are display metadata,
            # never an authorization or conversation-selection authority.
            resolved_speaker_id = body.speaker_character_id
            resolved_speaker_name = (body.speaker_character_name or "").strip() or "Assistant"
            resolved_turn_mode = "single"
        else:
            settings_row = db.get_conversation_settings(chat_id)
            history_messages = db.get_messages_for_conversation(chat_id, limit=1000, offset=0) or []
            history_messages = [m for m in history_messages if not m.get("deleted")]

            turn_context = _resolve_chat_turn_context(
                db=db,
                conversation=conversation,
                settings_row=settings_row,
                history_messages=history_messages,
                directed_character_id=body.speaker_character_id,
            )
            if (
                body.speaker_character_id is not None
                and not turn_context.get("directed_character_applied")
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="speaker_character_id must reference a selected participant in this chat",
                )

            participants = turn_context.get("participants") or []
            participants_by_alias: dict[str, dict[str, Any]] = {}
            for participant in participants:
                aliases = _normalize_sender_aliases([participant.get("name", "")])
                for alias in aliases:
                    participants_by_alias.setdefault(alias, participant)

            resolved_participant: Optional[dict[str, Any]] = None
            requested_speaker_name = (
                body.speaker_character_name.strip()
                if isinstance(body.speaker_character_name, str)
                else ""
            )

            if body.speaker_character_id is not None:
                requested_id = _normalize_character_id(body.speaker_character_id)
                resolved_participant = next(
                    (
                        participant
                        for participant in participants
                        if _normalize_character_id(participant.get("id")) == requested_id
                    ),
                    None,
                )

            if requested_speaker_name:
                requested_aliases = _normalize_sender_aliases([requested_speaker_name])
                matched_by_name = next(
                    (
                        participants_by_alias.get(alias)
                        for alias in requested_aliases
                        if alias in participants_by_alias
                    ),
                    None,
                )
                if matched_by_name is None:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="speaker_character_name must reference a selected participant in this chat",
                    )
                if (
                    resolved_participant is not None
                    and _normalize_character_id(matched_by_name.get("id"))
                    != _normalize_character_id(resolved_participant.get("id"))
                ):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="speaker_character_id and speaker_character_name must reference the same participant",
                    )
                resolved_participant = matched_by_name

            if resolved_participant is None:
                active_character_id = _normalize_character_id(turn_context.get("active_character_id"))
                resolved_participant = next(
                    (
                        participant
                        for participant in participants
                        if _normalize_character_id(participant.get("id")) == active_character_id
                    ),
                    None,
                )
            if resolved_participant is None and participants:
                resolved_participant = participants[0]

            resolved_speaker_id = (
                _normalize_character_id(resolved_participant.get("id"))
                if isinstance(resolved_participant, dict)
                else _normalize_character_id(turn_context.get("active_character_id"))
            )
            resolved_speaker_name = (
                str((resolved_participant or {}).get("name") or turn_context.get("active_character_name") or "").strip()
            )
            if not resolved_speaker_name:
                char_card = db.get_character_card_by_id(conversation.get("character_id")) or {}
                resolved_speaker_name = str(char_card.get("name") or "Assistant").strip() or "Assistant"
            resolved_turn_mode = str(turn_context.get("turn_taking_mode") or "single").strip() or "single"
        resolved_emotes = resolve_character_emote_completion(
            body.assistant_content,
            fallback_mood_label=body.mood_label,
            fallback_mood_confidence=body.mood_confidence,
            fallback_mood_topic=body.mood_topic,
        )
        assistant_content = resolved_emotes.clean_text
        try:
            emote_events = (
                validate_emote_events_for_text(body.emote_events, assistant_content)
                if body.emote_events
                else resolved_emotes.emote_events
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        resolved_visual_mood = (
            emote_events[-1].state if emote_events else resolved_emotes.mood_label
        )
        visual_identity_metadata = None
        if body.tldw_history_admission_v1 is None:
            visual_identity_metadata = _safe_resolve_character_visual_identity(
                db=db,
                current_user=current_user,
                actor_id=resolved_speaker_id,
                mood_label=_optional_text_metadata(resolved_visual_mood),
            )
        persist_message_id = body.assistant_message_id
        persist_fingerprint = None
        if body.user_message_id:
            parent_msg = db.get_message_by_id(body.user_message_id)
            if not parent_msg:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Parent message not found")
            if parent_msg.get("conversation_id") != chat_id:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Parent message must belong to the same conversation",
                )
            if not persist_message_id:
                persist_fingerprint = _build_stream_persist_fingerprint(
                    chat_id, assistant_content, body.user_message_id, resolved_speaker_id, body.ranking
                )
                # The primary key guards retries even when delivery stops before
                # the best-effort metadata write. The fingerprint includes chat_id.
                persist_message_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"tldw:stream-persist:v1:{persist_fingerprint}")
                )

        load_existing = partial(
            _load_existing_stream_persist_message_by_id,
            db,
            chat_id,
            assistant_content=assistant_content,
            parent_message_id=body.user_message_id,
            speaker_name=resolved_speaker_name,
            persist_fingerprint=persist_fingerprint,
            ranking=body.ranking,
            speaker_character_id=resolved_speaker_id,
        )
        existing_persist = None
        if persist_message_id and body.tldw_history_admission_v1 is None:
            existing_persist = load_existing(persist_message_id)
        if existing_persist is None and persist_fingerprint is not None and body.user_message_id:
            legacy = _find_existing_stream_persist_message(
                db, chat_id, persist_fingerprint, parent_message_id=body.user_message_id
            )
            if legacy is not None:
                existing_persist = load_existing(legacy[0])
        if existing_persist is not None:
            existing_id, existing_extra = existing_persist
            _apply_stream_persist_side_effects(
                db,
                chat_id=chat_id,
                assistant_message_id=existing_id,
                tool_calls=getattr(body, "tool_calls", None),
                metadata_extra=_build_stream_persist_metadata_extra(
                    speaker_character_id=resolved_speaker_id,
                    speaker_character_name=resolved_speaker_name,
                    turn_taking_mode=resolved_turn_mode,
                    validation_degraded=existing_extra.get("persist_validation_degraded") is True,
                    persist_fingerprint=persist_fingerprint,
                    mood_label=resolved_emotes.mood_label,
                    mood_confidence=resolved_emotes.mood_confidence,
                    mood_topic=resolved_emotes.mood_topic,
                    emote_events=emote_events,
                    usage=_validate_stream_persist_usage(getattr(body, "usage", None)),
                    visual_identity=visual_identity_metadata,
                ),
                chat_rating=getattr(body, "chat_rating", None),
            )
            if existing_extra.get("persist_validation_degraded"):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=_build_persist_validation_degraded_detail(existing_id),
                )
            return CharacterChatStreamPersistResponse(
                chat_id=chat_id,
                assistant_message_id=existing_id,
                saved=True,
            )

        # Enforce message cap (+1 assistant)
        validation_degraded: Exception | None = None
        try:
            current_count = db.count_messages_for_conversation(chat_id)
            limiter = get_character_rate_limiter()
            await limiter.check_message_limit(chat_id, current_count + 1)
        except HTTPException:
            raise
        except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as exc:
            validation_degraded = exc
            logger.debug("Non-fatal: message cap check degraded in persist endpoint: {}", exc)

        metadata_extra = _build_stream_persist_metadata_extra(
            speaker_character_id=resolved_speaker_id,
            speaker_character_name=resolved_speaker_name,
            turn_taking_mode=resolved_turn_mode,
            validation_degraded=validation_degraded is not None,
            persist_fingerprint=persist_fingerprint,
            mood_label=resolved_emotes.mood_label,
            mood_confidence=resolved_emotes.mood_confidence,
            mood_topic=resolved_emotes.mood_topic,
            emote_events=emote_events,
            usage=_validate_stream_persist_usage(getattr(body, "usage", None)),
            visual_identity=visual_identity_metadata,
        )

        if body.tldw_history_admission_v1 is not None:
            from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
            from tldw_Server_API.app.core.Chat.persistence_service import native_history_owner_key
            normalized_tool_calls = _validate_and_truncate_tool_calls(body.tool_calls)
            payload = {
                "id": persist_message_id,
                "sender": "assistant",
                "content": assistant_content,
                "tool_calls": normalized_tool_calls,
                "extra_metadata": metadata_extra,
                "ranking": body.ranking,
            }
            if "user_message_id" in body.model_fields_set:
                payload["parent_message_id"] = body.user_message_id
            try:
                assistant_msg_id = db.settle_history_admission(
                    chat_id,
                    body.tldw_history_admission_v1.model_dump(mode="json"),
                    payload,
                    owner_client_id=str(current_user.id),
                    owner_key=native_history_owner_key(request, current_user.id),
                )
            except HistorySelectionError as exc:
                raise HTTPException(409, detail={"status": "stale_selection", "code": exc.code}) from exc
            # Metadata is normalized and protected in the settlement transaction.
            # Only the independent conversation rating remains a later side effect.
            _update_chat_rating_after_stream_persist(
                db,
                chat_id=chat_id,
                chat_rating=body.chat_rating,
            )
            return CharacterChatStreamPersistResponse(chat_id=chat_id, assistant_message_id=assistant_msg_id, saved=True)

        # Persist assistant response via Character_Chat guardrails
        try:
            assistant_msg_id = _Character_Chat_Lib_facade.post_message_to_conversation(
                db=db,
                conversation_id=chat_id,
                character_name=resolved_speaker_name,
                message_content=assistant_content,
                is_user_message=False,
                message_id=persist_message_id,
                parent_message_id=body.user_message_id,
                ranking=body.ranking,
                owner_user_id=current_user.id,
            )
        except ConflictError:
            if not persist_message_id:
                raise
            existing_persist = load_existing(persist_message_id)
            if existing_persist is None:
                raise
            existing_id, existing_extra = existing_persist
            metadata_extra["persist_validation_degraded"] = existing_extra.get("persist_validation_degraded") is True
            _apply_stream_persist_side_effects(
                db,
                chat_id=chat_id,
                assistant_message_id=existing_id,
                tool_calls=getattr(body, "tool_calls", None),
                metadata_extra=metadata_extra,
                chat_rating=getattr(body, "chat_rating", None),
            )
            if existing_extra.get("persist_validation_degraded"):
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=_build_persist_validation_degraded_detail(existing_id),
                ) from None
            return CharacterChatStreamPersistResponse(
                chat_id=chat_id,
                assistant_message_id=existing_id,
                saved=True,
            )
        if not assistant_msg_id:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to persist assistant message"
            )
        _apply_stream_persist_side_effects(
            db,
            chat_id=chat_id,
            assistant_message_id=assistant_msg_id,
            tool_calls=getattr(body, "tool_calls", None),
            metadata_extra=metadata_extra,
            chat_rating=getattr(body, "chat_rating", None),
        )

        if validation_degraded is not None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_build_persist_validation_degraded_detail(assistant_msg_id),
            )

        return CharacterChatStreamPersistResponse(chat_id=chat_id, assistant_message_id=assistant_msg_id, saved=True)
    except HTTPException:
        raise
    except InputError as e:
        logger.warning(f"Input error persisting streamed assistant message for {chat_id}: {e}")
        raise map_db_error_to_http(
            e,
            payload_too_large_substrings=("exceeds maximum",),
        ) from e
    except ConflictError as e:
        logger.warning(f"Conflict persisting streamed assistant message for {chat_id}: {e}")
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as e:
        logger.error(f"DB error persisting streamed assistant message for {chat_id}: {e}")
        raise map_db_error_to_http(e, default_detail="Failed to persist assistant message") from e
    except _CHAR_CHAT_SESSIONS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Error persisting streamed assistant message for {chat_id}: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to persist assistant message") from e


# ========================================================================
# Greeting List Picker Endpoints (PRD 1 Stage A2)
# ========================================================================


@router.get(
    "/{chat_id}/greetings",
    response_model=GreetingListResponse,
    summary="List character greetings for this chat",
    tags=["Chat Sessions"],
)
async def list_greetings(
    chat_id: str = Path(..., description="Chat session ID"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Return all available greetings from the character card, current selection, and staleness info."""
    conversation = db.get_conversation_by_id(chat_id)
    _verify_chat_ownership(conversation, current_user.id, chat_id)

    character_id = conversation.get("character_id")
    character = db.get_character_card_by_id(character_id) if character_id else {}
    if not character:
        character = {}

    greetings_texts = _collect_character_greeting_texts(character)
    greetings = [
        GreetingItem(
            index=i,
            text=t,
            preview=t[:120],
        )
        for i, t in enumerate(greetings_texts)
    ]

    settings_row = db.get_conversation_settings(chat_id)
    settings = (settings_row or {}).get("settings") or {}
    current_selection = _parse_greeting_selection_index(settings.get("greetingSelectionId"))
    staleness = _check_greeting_staleness(settings, character)

    return GreetingListResponse(
        chat_id=chat_id,
        character_id=str(character_id) if character_id is not None else None,
        character_name=character.get("name"),
        greetings=greetings,
        current_selection=current_selection,
        staleness_warning=staleness,
    )


@router.put(
    "/{chat_id}/greetings/select",
    response_model=GreetingSelectResponse,
    summary="Select a greeting for this chat",
    tags=["Chat Sessions"],
)
async def select_greeting(
    chat_id: str = Path(..., description="Chat session ID"),
    body: GreetingSelectRequest = Body(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Select a specific greeting by index and update the chat settings."""
    conversation = db.get_conversation_by_id(chat_id)
    _verify_chat_ownership(conversation, current_user.id, chat_id)
    selected_greeting_text = ""
    try:
        if callable(getattr(getattr(db, "conversation_resume_store", None), "get_roleplay_resume_state", None)) and callable(
            getattr(db, "transaction", None)
        ):
            with db.transaction() as conn:
                resume_state = db.conversation_resume_store.get_roleplay_resume_state(
                    chat_id,
                    conn=conn,
                    lock_for_update=True,
                    owner_client_id=str(current_user.id),
                )
                conversation = _verify_chat_ownership(resume_state.get("conversation"), current_user.id, chat_id)
                character_id = conversation.get("character_id")
                if character_id is None:
                    raise InputError("Conversation has no primary character.")
                character = load_character_greeting_source(
                    conn,
                    character_id=int(character_id),
                    lock_for_update=True,
                )
                greetings_texts = _collect_character_greeting_texts(character)
                if body.index < 0 or body.index >= len(greetings_texts):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            f"Greeting index {body.index} out of range "
                            f"(0..{len(greetings_texts) - 1})"
                        ),
                    )
                selected_greeting_text = greetings_texts[body.index]
                checksum = _compute_greetings_checksum(character)
                settings = dict(resume_state.get("settings") or {})
                settings["greetingSelectionId"] = f"greeting:{body.index}:selected"
                settings["greetingsChecksum"] = checksum
                snapshot = resume_state.get("behavior_snapshot")
                if isinstance(snapshot, Mapping) and snapshot.get("status") == "valid":
                    materialized = materialize_roleplay_behavior_settings(
                        conn,
                        conversation=conversation,
                        resume_state=resume_state,
                        merged_settings=settings,
                        owner_user_id=str(current_user.id),
                        changed_keys={"greetingSelectionId", "greetingsChecksum"},
                    )
                    if materialized is not None:
                        settings["roleplayBehaviorV1"] = materialized
                        settings.pop(PENDING_GREETING_SETTINGS_KEY, None)
                        stored_greeting = materialized["values"].get("greeting")
                        if isinstance(stored_greeting, Mapping):
                            selected_greeting_text = str(
                                stored_greeting.get("content") or selected_greeting_text
                            )
                        settings["roleplayResumeV1"] = {
                            "resumeEligible": True,
                            "resumeIneligibleReason": None,
                            "effectiveCompletion": materialized["values"][
                                "effective_completion"
                            ],
                        }
                    else:
                        pending_greeting = build_pending_greeting_authority(
                            conn,
                            conversation=conversation,
                            resume_state=resume_state,
                            selection_id=settings["greetingSelectionId"],
                        )
                        settings[PENDING_GREETING_SETTINGS_KEY] = pending_greeting
                        pending_value = pending_greeting["values"].get("greeting")
                        if isinstance(pending_value, Mapping):
                            selected_greeting_text = str(
                                pending_value.get("content") or selected_greeting_text
                            )
                        settings["greetingsChecksum"] = pending_greeting["values"][
                            "greetings_checksum"
                        ]
                settings = _validate_final_chat_settings_storage(
                    settings,
                    resume_state=resume_state,
                    conversation=conversation,
                )
                updated = db.upsert_conversation_settings(
                    chat_id,
                    settings,
                    conn=conn,
                    expected_settings_version=resume_state["settings_version"] or 0,
                )
        else:
            character_id = conversation.get("character_id")
            character = db.get_character_card_by_id(character_id) if character_id else {}
            if not character:
                character = {}
            greetings_texts = _collect_character_greeting_texts(character)
            if body.index < 0 or body.index >= len(greetings_texts):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"Greeting index {body.index} out of range "
                        f"(0..{len(greetings_texts) - 1})"
                    ),
                )
            selected_greeting_text = greetings_texts[body.index]
            checksum = _compute_greetings_checksum(character)
            settings_row = db.get_conversation_settings(chat_id)
            settings = dict((settings_row or {}).get("settings") or {})
            settings["greetingSelectionId"] = f"greeting:{body.index}:selected"
            settings["greetingsChecksum"] = checksum
            updated = db.upsert_conversation_settings(
                chat_id,
                settings,
                expected_settings_version=(settings_row or {}).get(
                    "settings_version"
                )
                or 0,
            )
    except ConflictError as exc:
        raise map_db_error_to_http(exc) from exc
    except InputError as exc:
        raise map_db_error_to_http(exc) from exc
    except (CharactersRAGDBError, NotFoundError) as exc:
        raise map_db_error_to_http(exc) from exc
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist greeting selection",
        )

    return GreetingSelectResponse(
        chat_id=chat_id,
        selected_index=body.index,
        greeting_preview=selected_greeting_text[:120],
        checksum_updated=True,
    )


# ========================================================================
# Author Note Info Endpoint (PRD 4 Stage D2)
# ========================================================================


@router.get(
    "/{chat_id}/author-note/info",
    response_model=AuthorNoteInfoResponse,
    summary="Get author note token info",
    tags=["Chat Sessions"],
)
async def get_author_note_info(
    chat_id: str = Path(..., description="Chat session ID"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Return author note text, token estimates, budget, and toggle states."""
    conversation = db.get_conversation_by_id(chat_id)
    _verify_chat_ownership(conversation, current_user.id, chat_id)

    character_id = conversation.get("character_id")
    character = db.get_character_card_by_id(character_id) if character_id else {}
    if not character:
        character = {}

    settings_row = db.get_conversation_settings(chat_id)
    settings = (settings_row or {}).get("settings") or {}

    text_display = _resolve_author_note_text(settings, character, for_prompt=False)
    text_prompt = _resolve_author_note_text(settings, character, for_prompt=True)

    tokens_display = _estimate_tokens(text_display)
    tokens_prompt = _estimate_tokens(text_prompt)

    enabled = settings.get("authorNoteEnabled") is not False
    gm_only = settings.get("authorNoteGmOnly") is True
    exclude_from_prompt = settings.get("authorNoteExcludeFromPrompt") is True
    scope = _normalize_memory_scope(settings)

    # Determine source
    shared_note = settings.get("authorNote")
    has_settings_note = isinstance(shared_note, str) and shared_note.strip()
    if has_settings_note:
        source = "settings"
    elif text_display:
        source = "character_default"
    else:
        source = "none"

    truncated = tokens_display > _TOKEN_BUDGET_AUTHOR_NOTE

    warnings: list[str] = []
    if truncated:
        warnings.append(
            f"Author note exceeds budget ({tokens_display} tokens > {_TOKEN_BUDGET_AUTHOR_NOTE} budget)"
        )
    if gm_only:
        warnings.append("Note is GM-only: visible in UI but excluded from LLM prompt")

    return AuthorNoteInfoResponse(
        chat_id=chat_id,
        text=text_display,
        text_for_prompt=text_prompt,
        tokens_estimated=tokens_display,
        tokens_for_prompt=tokens_prompt,
        budget=_TOKEN_BUDGET_AUTHOR_NOTE,
        truncated=truncated,
        enabled=enabled,
        gm_only=gm_only,
        exclude_from_prompt=exclude_from_prompt,
        scope=scope,
        source=source,
        warnings=warnings,
    )


# ========================================================================
# Lorebook Diagnostic Export Endpoint (PRD 6 Stage F2)
# ========================================================================


@router.get(
    "/{chat_id}/diagnostics/lorebook",
    response_model=LorebookDiagnosticExportResponse,
    summary="Export lorebook diagnostics across turns",
    tags=["Chat Sessions"],
)
async def export_lorebook_diagnostics(
    chat_id: str = Path(..., description="Chat session ID"),
    page: int = Query(1, ge=1, description="Page number"),
    size: int = Query(50, ge=1, le=200, description="Page size"),
    order: Literal["asc", "desc"] = Query(
        "asc",
        description="Sort order for turns by assistant turn number",
    ),
    scope_type: Literal["global", "workspace"] | None = Query(None, description="Conversation scope type"),
    workspace_id: str | None = Query(None, description="Workspace ID when scope_type='workspace'"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
):
    """Iterate assistant messages and collect lorebook_diagnostics from message metadata."""
    scope = _resolve_chat_scope(scope_type, workspace_id)
    conversation = db.get_conversation_by_id(chat_id)
    _verify_chat_ownership(conversation, current_user.id, chat_id, scope)

    character_id = conversation.get("character_id")
    settings_row = db.get_conversation_settings(chat_id)

    # Fetch all messages ordered by timestamp
    messages = db.get_messages_for_conversation(chat_id, limit=10000, order_by_timestamp="ASC")
    history_messages = [msg for msg in messages if not msg.get("deleted")]
    turn_context = _resolve_chat_turn_context(
        db=db,
        conversation=conversation,
        settings_row=settings_row,
        history_messages=history_messages,
    )
    participant_aliases = turn_context.get("participant_aliases") or set()
    primary_character_name = str(turn_context.get("primary_character_name") or "")

    # Filter assistant messages that have lorebook diagnostics
    turns_with_diags: list[DiagnosticTurnEntry] = []
    turn_counter = 0
    for msg in messages:
        role = _map_sender_to_role_with_participants(
            msg.get("sender"),
            primary_character_name,
            participant_aliases,
        )
        if role != "assistant":
            continue
        turn_counter += 1

        meta = db.get_message_metadata(msg["id"])
        if not meta:
            continue
        extra = meta.get("extra")
        if not isinstance(extra, dict):
            continue
        diags = extra.get("lorebook_diagnostics")
        if not diags or not isinstance(diags, list):
            continue

        content = msg.get("content") or ""
        timestamp = msg.get("timestamp")
        if isinstance(timestamp, datetime):
            timestamp = timestamp.isoformat()
        turns_with_diags.append(DiagnosticTurnEntry(
            message_id=msg["id"],
            timestamp=timestamp,
            turn_number=turn_counter,
            message_preview=content[:120],
            diagnostics=diags,
        ))

    # Pagination (allow newest-first retrieval without changing default behavior).
    ordered_turns = turns_with_diags if order == "asc" else list(reversed(turns_with_diags))
    total = len(turns_with_diags)
    start = (page - 1) * size
    page_items = ordered_turns[start:start + size]

    return LorebookDiagnosticExportResponse(
        chat_id=chat_id,
        character_id=str(character_id) if character_id is not None else None,
        total_turns_with_diagnostics=total,
        turns=page_items,
        page=page,
        size=size,
        pagination=build_page_pagination_meta(
            page=page,
            per_page=size,
            total=total,
            total_pages=(total + size - 1) // size,
        ),
    )


#
# End of character_chat_sessions.py
######################################################################################################################
