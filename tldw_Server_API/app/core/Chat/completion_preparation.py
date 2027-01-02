"""Preparation-side helpers of the chat completion use cases (TASK-13950.26)."""

from __future__ import annotations

import asyncio
import os
import re
import threading
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Callable
from weakref import WeakKeyDictionary

from fastapi import HTTPException, status
from loguru import logger
from pydantic import ValidationError

import tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_embeddings as _persona_exemplar_embeddings
import tldw_Server_API.app.core.Chat.chat_service as _chat_service
import tldw_Server_API.app.core.config_llm_providers as _config_llm_providers
import tldw_Server_API.app.core.Skills.context_integration as _context_integration
import tldw_Server_API.app.core.testing as _testing
from tldw_Server_API.app.core.Character_Chat.emote_directives import append_character_emote_prompt_instruction
from tldw_Server_API.app.core.Character_Chat.modules.persona_exemplar_selector import (
    PersonaExemplarSelectorConfig,
    select_character_exemplars,
)
from tldw_Server_API.app.core.Chat import completion_settings
from tldw_Server_API.app.core.Chat.call_state import ChatCompletionCall
from tldw_Server_API.app.core.Chat.Chat_Deps import ChatBadRequestError, ChatConfigurationError
from tldw_Server_API.app.core.Chat.chat_service import inject_research_context_into_prompt, resolve_moderation_chat_type
from tldw_Server_API.app.core.Chat.completion_errors import (
    _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS,
    _provider_credential_http_exception_for_code,
)
from tldw_Server_API.app.core.Chat.completion_persona import (
    _PERSONA_EXEMPLAR_DEFAULT_BUDGET,
    _resolve_effective_persona_budget_tokens,
)
from tldw_Server_API.app.core.Chat.conversation_scope import _resolve_conversation_scope, _verify_conversation_ownership
from tldw_Server_API.app.core.Chat.generation_metadata import sanitize_generation_metadata
from tldw_Server_API.app.core.Chat.history_selection import HistorySelectionError
from tldw_Server_API.app.core.Chat.persistence_service import (
    _process_content_for_db_sync,
    _save_message_turn_to_db,
    assistant_generation_extra,
    save_workspace_chat_model_selection,
)
from tldw_Server_API.app.core.Chat.sync_outbox_arming import (
    arm_completion_save,
    current_sync_outbox_arming,
    record_existing_conversation,
)
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.LLM_Calls.routing.auto_select import (
    extract_latest_user_turn_text as _extract_latest_user_turn_text,
)
from tldw_Server_API.app.core.Persona.exemplar_prompt_assembly import assemble_persona_exemplar_prompt
from tldw_Server_API.app.core.Persona.exemplar_runtime import append_persona_exemplar_sections
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import record_byok_missing_credentials
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCallCredentials,
    configured_provider_model_from_snapshot,
    mark_provider_credential_used,
)
from tldw_Server_API.app.core.testing import is_truthy as _shared_is_truthy


def _any_cloud_provider_has_key() -> bool:
    """Return True if at least one cloud LLM provider has an API key configured.

    This is used to distinguish "no providers configured at all" (new install)
    from "this specific provider's key is missing."
    """
    try:
        from tldw_Server_API.app.core.LLM_Calls.provider_metadata import PROVIDER_REQUIRES_KEY
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        # If we can't import the metadata, assume providers might be configured
        return True

    try:
        all_keys = _config_llm_providers.get_api_keys() or {}
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:
        return True  # If key loading fails, don't block with a misleading error

    for provider_name, requires_key in PROVIDER_REQUIRES_KEY.items():
        if not requires_key:
            continue
        key_val = all_keys.get(provider_name)
        if key_val and str(key_val).strip():
            return True
    return False


def _derive_endpoint_provenance(
    credentials: ProviderCallCredentials,
    *,
    request_override: bool,
) -> str:
    """Return the URL-free ownership class for a resolved provider endpoint."""
    if request_override:
        return "request_override"
    return credentials.endpoint_provenance


def _request_has_endpoint_override(request_data: Any) -> bool:
    """Return whether parsed request data contains an explicit endpoint override."""
    return any(
        isinstance(value := getattr(request_data, field, None), str) and bool(value.strip())
        for field in ("base_url", "api_base_url")
    )


_PERSONA_EXEMPLAR_MAX_CHARS_PER_EXEMPLAR = 280


@dataclass
class _SystemMessageLockEntry:
    lock: asyncio.Lock
    ref_count: int = 0


_system_message_locks: WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[str, _SystemMessageLockEntry],
] = WeakKeyDictionary()
_system_message_guard = threading.Lock()


def _get_system_message_lock(conversation_id: str) -> asyncio.Lock:
    """Return an asyncio.Lock scoped to the current loop + conversation_id.

    Callers must pair this with `_release_system_message_lock` once done.
    """
    loop = asyncio.get_running_loop()
    with _system_message_guard:
        per_loop = _system_message_locks.get(loop)
        if per_loop is None:
            per_loop = {}
            _system_message_locks[loop] = per_loop
        entry = per_loop.get(conversation_id)
        if entry is None:
            entry = _SystemMessageLockEntry(lock=asyncio.Lock())
            per_loop[conversation_id] = entry
        entry.ref_count += 1
    return entry.lock


def _release_system_message_lock(conversation_id: str) -> None:
    """Release a system-message lock reference and prune cache entries."""
    loop = asyncio.get_running_loop()
    with _system_message_guard:
        per_loop = _system_message_locks.get(loop)
        if not per_loop:
            return
        entry = per_loop.get(conversation_id)
        if entry is None:
            return
        if entry.ref_count > 0:
            entry.ref_count -= 1
        if entry.ref_count == 0 and not entry.lock.locked():
            per_loop.pop(conversation_id, None)
        if not per_loop:
            _system_message_locks.pop(loop, None)


def _normalize_string_list(value: Any) -> list[str]:
    """Normalize mixed payload list/string values into list[str]."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    normalized = str(value).strip()
    return [normalized] if normalized else []


def _format_persona_exemplar_guidance(
    selected_exemplars: list[dict[str, Any]],
    *,
    max_chars_per_exemplar: int = _PERSONA_EXEMPLAR_MAX_CHARS_PER_EXEMPLAR,
) -> str:
    """Build persona exemplar instructions to append to the system layer."""
    if not selected_exemplars:
        return ""

    lines = [
        "[Persona Exemplars]",
        "Use the following exemplars as style anchors for tone and cadence.",
        "Do not copy verbatim. Synthesize the style while following policy and system constraints.",
    ]

    for idx, exemplar in enumerate(selected_exemplars, start=1):
        raw_text = re.sub(r"\s+", " ", str(exemplar.get("text") or "")).strip()
        if not raw_text:
            continue
        if len(raw_text) > max_chars_per_exemplar:
            raw_text = f"{raw_text[:max_chars_per_exemplar].rstrip()}..."

        emotion = str(exemplar.get("emotion") or "other").strip() or "other"
        scenario = str(exemplar.get("scenario") or "other").strip() or "other"
        rhetorical = ", ".join(_normalize_string_list(exemplar.get("rhetorical"))) or "unspecified"
        lines.append(
            f"{idx}. [{scenario} | {emotion} | {rhetorical}] {raw_text}"
        )

    return "\n".join(lines).strip()


def _assemble_persona_runtime_guidance(
    *,
    system_message: str,
    assistant_context: dict[str, Any] | None,
    exemplars: list[dict[str, Any]],
    requested_scenario_tags: list[str] | None = None,
    requested_tone: str | None = None,
    current_turn_text: str | None = None,
    conflicting_capability_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Append shared persona exemplar guidance for persona-backed ordinary chat."""
    if not isinstance(assistant_context, dict):
        return {
            "applied": False,
            "system_message": system_message,
            "sections": [],
            "selected_exemplars": [],
            "rejected_exemplars": [],
        }

    if assistant_context.get("assistant_kind") != "persona":
        return {
            "applied": False,
            "system_message": system_message,
            "sections": [],
            "selected_exemplars": [],
            "rejected_exemplars": [],
        }

    persona_id = str(assistant_context.get("assistant_id") or "").strip()
    if not persona_id:
        return {
            "applied": False,
            "system_message": system_message,
            "sections": [],
            "selected_exemplars": [],
            "rejected_exemplars": [],
        }

    assembly = assemble_persona_exemplar_prompt(
        persona_id=persona_id,
        exemplars=exemplars,
        requested_scenario_tags=requested_scenario_tags,
        requested_tone=requested_tone,
        current_turn_text=current_turn_text,
        conflicting_capability_tags=conflicting_capability_tags,
    )

    return {
        "applied": bool(assembly.sections),
        "system_message": append_persona_exemplar_sections(system_message, assembly.sections),
        "sections": assembly.sections,
        "selected_exemplars": assembly.selected_exemplars,
        "rejected_exemplars": assembly.rejected_exemplars,
    }


def _resolve_persona_strategy(raw_strategy: str | None) -> str:
    """Normalize persona exemplar strategy from request."""
    normalized = (raw_strategy or "default").strip().lower()
    allowed = {"off", "default", "hybrid", "embeddings"}
    if normalized not in allowed:
        return "default"
    return normalized


async def _persist_system_message_if_needed(
    *,
    db: CharactersRAGDB,
    conversation_id: str,
    system_message: str | None,
    save_message_fn: Callable[..., Awaitable[str | None]],
    loop: asyncio.AbstractEventLoop,
) -> str | None:
    if not system_message or not system_message.strip():
        return None
    lock = _get_system_message_lock(conversation_id)
    try:
        async with lock:
            try:
                # Best-effort guard; serialize within a process to avoid duplicates.
                has_system = await loop.run_in_executor(
                    None,
                    chacha_operation()(db.has_system_message_for_conversation),
                    conversation_id,
                )
            except (CharactersRAGDBError, RuntimeError) as exc:
                logger.debug(
                    'System message presence check failed for conv={}: {}',
                    conversation_id,
                    exc,
                )
                has_system = False
            if has_system:
                return None
            try:
                conv_created_at = None
                try:
                    conv = await loop.run_in_executor(
                        None, chacha_operation()(db.get_conversation_by_id), conversation_id
                    )
                    if conv:
                        conv_created_at = conv.get("created_at")
                except (CharactersRAGDBError, RuntimeError):
                    conv_created_at = None
                system_payload: dict[str, Any] = {"role": "system", "content": system_message.strip()}
                if conv_created_at:
                    system_payload["timestamp"] = conv_created_at
                return await save_message_fn(
                    db,
                    conversation_id,
                    system_payload,
                    use_transaction=True,
                )
            except (CharactersRAGDBError, InputError, ConflictError, RuntimeError) as exc:
                logger.warning(
                    'Failed to persist system message for conv={}: {}',
                    conversation_id,
                    exc,
                )
                return None
    finally:
        _release_system_message_lock(conversation_id)


async def prepare_chat_completion_call(
    state: ChatCompletionCall,
    deps: Any,
    *,
    active_message_sync_service: Callable[[Any, Any], Any],
) -> None:
    """Resolve credentials, build the history context, add persona guidance and build the call parameters."""
    await _resolve_chat_credentials(state, deps)
    await _build_chat_history_context(state, deps, active_message_sync_service=active_message_sync_service)
    await _apply_chat_persona_guidance(state)
    _build_chat_call_params(state)


async def _resolve_chat_credentials(state: ChatCompletionCall, deps: Any) -> None:
    """Resolve the provider credential handle and refuse a missing key or an unavailable explicit model."""
    # In TEST_MODE or when explicitly enabled via config/env, allow
    # auto-switching from 'local-llm' to 'openai' if an OpenAI key
    # is present. This is primarily to satisfy integration tests that
    # expect config-driven defaults.
    test_mode = _testing.is_test_mode()
    _autoswitch_enabled = deps.ALLOW_AUTOSWITCH_TO_OPENAI or test_mode
    if (
        _autoswitch_enabled
        and state.media_analysis_id is None
        and state.provider == "local-llm"
        and getattr(state.request_data, "api_provider", None) in (None, "")
    ):
        openai_key, _openai_debug = deps.resolve_provider_api_key(
            "openai",
            prefer_module_keys_in_tests=True,
        )
        if openai_key:
            state.provider = "openai"

    state.target_api_provider = state.provider  # Already determined (possibly adjusted above)
    state.credential_handle = await state.credential_runtime.resolve(
        state.target_api_provider,
        model=state.model,
    )
    state.credential_handles = {
        state.target_api_provider.strip().lower(): state.credential_handle,
    }
    state.active_credential = {
        "provider": state.target_api_provider.strip().lower(),
        "handle": state.credential_handle,
    }
    state.provider_api_key = state.credential_handle.api_key
    state.app_config_override = state.credential_handle.app_config

    async def _mark_provider_used(name: str) -> bool:
        normalized_name = name.strip().lower()
        handle = state.credential_handles.get(normalized_name)
        if handle is None:
            handle = await state.credential_runtime.resolve(name, model=state.model)
            state.credential_handles[normalized_name] = handle
        state.active_credential.update({"provider": normalized_name, "handle": handle})
        return await mark_provider_credential_used(
            state.credential_runtime,
            handle,
        )
    state._mark_provider_used = _mark_provider_used

    # Centralized provider capabilities
    try:
        from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
            provider_auth_is_resolved as _imported_provider_auth_is_resolved,
        )
        from tldw_Server_API.app.core.LLM_Calls.provider_metadata import (
            provider_requires_api_key as _imported_provider_requires_api_key,
        )
        state.provider_auth_is_resolved = _imported_provider_auth_is_resolved
        state.provider_requires_api_key = _imported_provider_requires_api_key
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS:

        def _fallback_provider_requires_api_key(_provider: str) -> bool:
            return True
        state.provider_requires_api_key = _fallback_provider_requires_api_key

        def _fallback_provider_auth_is_resolved(
            _provider: str,
            *,
            api_key,
            app_config,
            credentials_resolved,
        ) -> bool:
            del _provider, app_config, credentials_resolved
            return isinstance(api_key, str) and bool(api_key.strip())
        state.provider_auth_is_resolved = _fallback_provider_auth_is_resolved

    # Allow explicit mock forcing in tests even if provider key is absent
    _force_mock = _shared_is_truthy(os.getenv("CHAT_FORCE_MOCK", ""))
    if (
        state.provider_requires_api_key(state.target_api_provider)
        and not state.provider_auth_is_resolved(
            state.target_api_provider,
            api_key=state.provider_api_key,
            app_config=state.app_config_override,
            credentials_resolved=True,
        )
        and not _force_mock
    ):
        record_byok_missing_credentials(state.target_api_provider, operation="chat")

        # Distinguish "no LLM providers configured at all" (fresh install) from
        # "this specific provider's key is missing" (user picked a provider that
        # lacks credentials).  The former gets a dedicated error code so the
        # frontend can show onboarding-style guidance.
        if not state.explicit_provider_requested and not _any_cloud_provider_has_key():
            logger.error(
                "No LLM provider API keys are configured on this server. "
                "At least one provider key (e.g. OPENAI_API_KEY) must be set."
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "no_provider_configured",
                    "message": (
                        "No LLM provider is configured. "
                        "Contact your administrator or check the provider configuration."
                    ),
                    "docs_url": "/docs#section/LLM-Providers",
                    "admin_url": "/admin/providers",
                },
            )

        logger.error(f"API key for provider '{state.target_api_provider}' is missing or not configured.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "missing_provider_credentials",
                "message": f"Provider '{state.target_api_provider}' requires an API key. Please configure credentials.",
            },
        )
    if state.strict_model_selection and state.explicit_model_requested:
        availability_error = await asyncio.to_thread(
            deps._validate_explicit_model_availability, state.target_api_provider, state.model,
            api_key=state.provider_api_key, app_config=state.app_config_override,
            credentials_resolved=True,
            endpoint_provenance=_derive_endpoint_provenance(
                state.credential_handle, request_override=_request_has_endpoint_override(state.request_data),
            ),
        )
        if availability_error:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=availability_error,
            )
    # Avoid external calls for deterministic invalid-key sentinels in tests.
    if test_mode and state.provider_api_key and state.provider_requires_api_key(state.target_api_provider):
        invalid_patterns = ("invalid-", "test-invalid-", "bad-key-", "dummy-invalid-")
        if any(str(state.provider_api_key).lower().startswith(p) for p in invalid_patterns):
            raise _provider_credential_http_exception_for_code("provider_authentication_failed")

    if state.native_history_selection is None and state.request_data.tldw_turn is None:
        await _persist_explicit_chat_model_selection(state)


async def _persist_explicit_chat_model_selection(state: ChatCompletionCall) -> None:
    if state.model is None:
        return
    await asyncio.to_thread(
        save_workspace_chat_model_selection,
        chat_db=state.chat_db,
        conversation_id=state.final_conversation_id,
        owner_client_id=state.user_id,
        provider=state.target_api_provider,
        model=state.model,
        save_to_db=state.request_data.save_to_db,
        explicit_provider_requested=state.explicit_provider_requested,
        explicit_model_requested=state.explicit_model_requested,
    )


async def _settle_selected_durable_result(
    db: Any, cid: str, payload: dict[str, Any], *, reference: dict[str, Any],
    owner_client_id: str, owner_key: str, scope: dict[str, Any],
    result_metadata: dict[str, Any], runtime: dict[str, Any],
) -> str:
    """Commit the normalized text intent and expose only its live verified receipt."""
    from tldw_Server_API.app.core.Chat.history_selection_schemas import HistoryResultV1

    if (payload.get("role") != "assistant" or not isinstance(payload.get("content"), str)
            or any(payload.get(key) is not None for key in ("tool_calls", "function_call", "images"))):
        raise HTTPException(409, detail={"code": "unsupported_history_result_projection"})
    prepared = {"id": str(uuid.uuid4()), "sender": "assistant", "content": payload["content"],
        "images": [], "tool_calls": None, "extra_metadata": {
            **sanitize_generation_metadata(payload.get("generation_metadata")),
            "sender_role": "assistant", "history_result_v1": result_metadata},
        "parent_message_id": reference["input_message_id"]}
    try:
        mid: str = await asyncio.to_thread(
            lambda: db.message_store.settle_history_admission(
                cid, reference, prepared, owner_client_id=owner_client_id, owner_key=owner_key,
            ),
        )
        rows, _ = await asyncio.to_thread(
            lambda: db.message_store.read_history_recovery_messages(
                cid, owner_client_id=owner_client_id, owner_key=owner_key, scope=scope, message_id=mid,
            ),
        )
        proof = rows[0].get("tldw_history_recovery_v1") if len(rows) == 1 else None
        if not isinstance(proof, dict) or proof.get("status") != "result_verified" or proof.get("scope") != scope:
            raise HistorySelectionError("unverified_history_result")
        result = HistoryResultV1.model_validate(proof["result"]).model_dump(mode="json", exclude_none=True)
        if (result["result_message_id"] != mid or result["admission"] != reference
                or any(result[key] != result_metadata[key] for key in ("version", "request_context_digest", "sources"))):
            raise HistorySelectionError("unverified_history_result")
    except (HistorySelectionError, ValidationError, KeyError) as exc:
        raise HTTPException(409, detail={"code": "unverified_history_result"}) from exc
    runtime["tldw_history_result_v1"] = result
    return mid


async def _arm_sync_outbox(state: ChatCompletionCall, active_message_sync_service: Callable[[Any, Any], Any]) -> None:
    """Decide, before the first write, whether this request's saves go into the Sync v2 outbox (#3182).

    See ``sync_outbox_arming``. The context build starts from the requested persistence and may still turn it off
    (no compatible assistant); then nothing is saved, so nothing is enqueued.
    """
    try:
        scope = state.conversation_scope
    except UnboundLocalError:
        # No conversation_id: the save creates a global chat.
        scope = _resolve_conversation_scope("global", None)
    requested = state.request_data.save_to_db
    user_id = getattr(state.current_user, "id", None) if state.current_user else None
    await arm_completion_save(
        owner_id=str(user_id) if user_id is not None else None,
        persists=bool(requested) if requested is not None else bool(completion_settings.DEFAULT_SAVE_TO_DB),
        scope_type=scope.scope_type,
        media_analysis=state.media_analysis_id is not None,
        selected_durable=state.selected_durable,
        lookup_active_profile=lambda: active_message_sync_service(state.current_user, scope),
        tenant_id=getattr(state.chat_db, "client_id", None),
        # A workspace chat the save forks into a new global chat is published as a global save (#3182).
        lookup_global_profile=lambda: active_message_sync_service(
            state.current_user, _resolve_conversation_scope("global", None)
        ),
    )


async def _build_chat_history_context(
    state: ChatCompletionCall,
    deps: Any,
    *,
    active_message_sync_service: Callable[[Any, Any], Any],
) -> None:
    """Build the character and history context, the saver for this turn and the templated prompt."""
    # --- Character/Conversation Context, History, and Current Turn ---
    state.continuation_runtime = {
        "resolved_target_provider": state.target_api_provider,
        "resolved_target_model": state.model,
    }
    if state.native_history_selection is not None or state.selected_durable:
        from tldw_Server_API.app.core.Chat.persistence_service import (
            native_history_owner_key,
            prepare_native_history_message,
        )
        if state.final_conversation_id is None:
            raise HTTPException(409, detail={"code": "missing_authenticated_history_binding"})
        history_scope = state.conversation_scope
        _verify_conversation_ownership(state.chat_db, state.final_conversation_id, state.current_user, history_scope)
        # Durable turns have a separate result ledger, outside the selected-history outbox.
        if state.selected_durable and active_message_sync_service(state.current_user, history_scope) is not None:
            raise HTTPException(409, detail={"code": "sync_owner_unsupported", "status": "unsupported_history_capability"})
        history_owner = native_history_owner_key(state.request, state.current_user.id)
        history_binding = state.native_history_selection
        if state.selected_durable:
            durable_history = state.request_data.tldw_turn.history_v1
            history_binding = (
                durable_history.selection if durable_history.kind == "selection" else durable_history.admission
            )
        if history_binding is None or history_binding.owner_key != history_owner:
            raise HTTPException(409, detail={"code": "owner_conversation_mismatch"})
        from tldw_Server_API.app.core.Chat.history_context import require_history_skill_absence
        if state.user_base_dir is None:
            raise HTTPException(409, detail={"status": "unsupported_history_capability",
                "code": "unsupported_history_context_skills_unresolved"})
        try:
            registry_may_be_visible = await asyncio.to_thread(state.chat_db.history_skills_may_be_visible)
            await asyncio.to_thread(require_history_skill_absence, state.user_base_dir,
                registry_may_be_visible=registry_may_be_visible)
        except HistorySelectionError as exc:
            raise HTTPException(409, detail={"status": "unsupported_history_capability", "code": exc.code}) from exc
        state.continuation_runtime.update(
            history_owner_key=history_owner,
            history_owner_client_id=str(state.current_user.id),
            history_scope=history_scope.model_dump(),
        )
        if not state.selected_durable:
            state.continuation_runtime["history_inputs"] = [
                await prepare_native_history_message(
                    message.model_dump(exclude_none=True), state.final_conversation_id, _process_content_for_db_sync
                )
                for message in state.request_data.messages if message.role != "system"
            ]

    await _arm_sync_outbox(state, active_message_sync_service)
    if state.native_history_selection is not None:
        # Admission may save inputs before normal conversation resolution.
        await record_existing_conversation(state.chat_db, state.final_conversation_id, created=False, persists=True)
    (
        state.character_card_for_context,
        state.character_db_id_for_context,
        state.final_conversation_id,
        conversation_created_this_turn,
        llm_payload_messages,
        state.should_persist,
    ) = await deps._build_context_and_messages_compat(
        chat_db=state.chat_db,
        request_data=state.request_data,
        loop=state.current_loop,
        metrics=state.metrics,
        default_save_to_db=completion_settings.DEFAULT_SAVE_TO_DB,
        final_conversation_id=state.final_conversation_id,
        save_message_fn=_save_message_turn_to_db,
        runtime_state=state.continuation_runtime,
    )
    if state.request_data.tldw_turn is not None and not state.selected_durable:
        await _persist_explicit_chat_model_selection(state)
    state.completion_save_message = _save_message_turn_to_db
    state.history_admission = state.continuation_runtime.get("tldw_history_admission_v1")
    state.existing_input_selection = state.continuation_runtime.get("tldw_history_server_existing_input_v1")
    if state.request_data.tldw_history_server_existing_input_v1 is not None and state.existing_input_selection is None:
        raise HTTPException(409, detail={"code": "unsupported_history_existing_input"})
    state.assistant_context = (
        state.continuation_runtime.get("assistant_context")
        if isinstance(state.continuation_runtime.get("assistant_context"), dict)
        else None
    )
    # A neutral chat also gets a fallback card. Only an admitted character owns emotes.
    native_character = (
        state.native_history_selection is not None
        and (state.assistant_context or {}).get("assistant_kind") == "character"
        and state.character_card_for_context is not None
    )
    if state.history_admission is not None or state.existing_input_selection is not None:
        from tldw_Server_API.app.core.Chat.persistence_service import prepare_native_history_message
        reference = ({key: state.history_admission[key] for key in ("version", "owner_key", "conversation_id",
            "input_message_id", "input_message_revision", "selection_digest")}
            if state.history_admission is not None else None)
        continue_prefix = state.continuation_runtime.get("history_continue_prefix")
        async def _completion_save_message_with_continuation(db, cid, payload, use_transaction=False):
            if payload.get("role") == "system":
                return None
            if state.selected_durable:
                if reference is None:
                    raise HTTPException(409, detail={"code": "unverified_history_result"})
                result_metadata = state.request_data.tldw_turn.result_v1.model_dump(mode="json", exclude_none=True)
                result_metadata["request_context_digest"] = state.selected_request_digest
                return await _settle_selected_durable_result(
                    db,
                    cid,
                    payload,
                    reference=reference,
                    owner_client_id=str(state.current_user.id),
                    owner_key=history_owner,
                    scope=state.continuation_runtime["history_scope"],
                    result_metadata=result_metadata,
                    runtime=state.continuation_runtime,
                )
            prepared = await prepare_native_history_message(
                payload, cid, _process_content_for_db_sync,
                max_assistant_text_length=completion_settings.MAX_TEXT_LENGTH,
                character_emotes=native_character,
                continue_prefix=continue_prefix,
            )
            prepared["extra_metadata"].update(assistant_generation_extra(payload))
            prepared["id"] = str(uuid.uuid4())
            proof = reference if reference is not None else state.existing_input_selection
            if proof is None:
                raise HTTPException(409, detail={"code": "unverified_history_result"})
            prepared["parent_message_id"] = (proof["input_message_id"] if reference is not None
                else proof["messages"][-1]["id"])
            settle: Callable[..., str] = (
                db.settle_history_admission if reference is not None else db.settle_selected_existing_input
            )
            arming = current_sync_outbox_arming.get()

            def settle_and_enqueue() -> str:
                options = {"require_unanswered": True} if reference is None else {}
                with db.transaction() as conn:
                    mid = settle(cid, proof, prepared, conn=conn,
                                 owner_client_id=str(state.current_user.id), owner_key=history_owner, **options)
                    if arming is not None:
                        # The chat could have been attached during generation. Roll back under the settlement lock.
                        if db.conversation_store.has_document_chat_link(cid, owner_id=arming.owner_id, conn=conn):
                            raise HistorySelectionError("sync_owner_unsupported")
                        arming.enqueue_messages(db, conn, cid, [mid])
                    return mid

            try:
                return await asyncio.to_thread(settle_and_enqueue)
            except HistorySelectionError as exc:
                raise HTTPException(409, detail={"code": exc.code}) from exc
        state.completion_save_message = _completion_save_message_with_continuation
        if state.history_admission is not None and not state.selected_durable:
            await _persist_explicit_chat_model_selection(state)
    state.continuation_meta = (
        state.continuation_runtime.get("tldw_continuation")
        if isinstance(state.continuation_runtime.get("tldw_continuation"), dict)
        else None
    )
    state.assistant_parent_message_id = (
        str(state.continuation_runtime.get("assistant_parent_message_id"))
        if state.continuation_runtime.get("assistant_parent_message_id")
        else None
    )
    try:
        state.output_moderation_chat_type = resolve_moderation_chat_type(
            request_data=state.request_data,
            assistant_context=state.assistant_context,
        )
    except _CHAT_ENDPOINT_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("resolve_moderation_chat_type failed; defaulting to None: {}", exc)
        state.output_moderation_chat_type = None

    # --- Prompt Templating (system + content transforms) ---
    state.final_system_message, state.templated_llm_payload = _chat_service.apply_prompt_templating(
        request_data=state.request_data,
        character_card=state.character_card_for_context or {},
        llm_payload_messages=llm_payload_messages,
    )
    if native_character:
        state.final_system_message = append_character_emote_prompt_instruction(
            state.final_system_message or "", state.character_card_for_context,
        )


async def _apply_chat_persona_guidance(state: ChatCompletionCall) -> None:
    """Add persona exemplar guidance to the system message and persist it when the turn is saved."""
    # Persona exemplar augmentation (character chat path)
    persona_strategy = _resolve_persona_strategy(
        getattr(state.request_data, "persona_exemplar_strategy", None)
    )
    if state.persona_debug_requested:
        state.persona_debug_meta = {
            "debug_id": uuid.uuid4().hex,
            "enabled": True,
            "strategy": persona_strategy,
            "selection": {
                "selected_count": 0,
                "selected_exemplar_ids": [],
                "budget_tokens_used": 0,
                "coverage": {
                    "openers": 0,
                    "emphasis": 0,
                    "enders": 0,
                    "catchphrases_used": 0,
                },
            },
            "applied": False,
            "reason": "not_run",
        }

    persona_assistant_id = (
        str(state.assistant_context.get("assistant_id") or "").strip()
        if isinstance(state.assistant_context, dict)
        else ""
    )
    is_persona_backed_chat = (
        isinstance(state.assistant_context, dict)
        and state.assistant_context.get("assistant_kind") == "persona"
        and bool(persona_assistant_id)
    )
    state.telemetry_assistant_kind = (
        str(state.assistant_context.get("assistant_kind") or "").strip()
        if isinstance(state.assistant_context, dict)
        else ""
    )
    telemetry_assistant_id_from_context = (
        str(state.assistant_context.get("assistant_id") or "").strip()
        if isinstance(state.assistant_context, dict)
        else ""
    )
    if is_persona_backed_chat:
        state.telemetry_assistant_id = persona_assistant_id
    elif telemetry_assistant_id_from_context:
        state.telemetry_assistant_id = telemetry_assistant_id_from_context
    elif state.telemetry_assistant_kind != "persona" and state.character_db_id_for_context is not None:
        state.telemetry_assistant_id = str(state.character_db_id_for_context)
    else:
        state.telemetry_assistant_id = ""
    state.should_record_persona_telemetry = (
        is_persona_backed_chat or state.character_db_id_for_context is not None
    )

    uses_versioned_history = state.native_history_selection is not None or state.selected_durable
    if persona_strategy != "off" and is_persona_backed_chat and not state.selected_durable:
        persona_exemplars = await asyncio.to_thread(
            state.chat_db.list_persona_exemplars,
            user_id=str(state.user_id),
            persona_id=persona_assistant_id,
            include_disabled=False,
            include_deleted=False,
            limit=50,
            offset=0,
        )
        runtime_guidance = _assemble_persona_runtime_guidance(
            system_message=state.final_system_message or "",
            assistant_context=state.assistant_context,
            exemplars=persona_exemplars,
            current_turn_text=_extract_latest_user_turn_text(state.templated_llm_payload),
        )
        state.final_system_message = runtime_guidance["system_message"]
        state.persona_selected_exemplars = list(runtime_guidance["selected_exemplars"])

        if state.persona_debug_meta is not None:
            state.persona_debug_meta["source"] = "persona_profile"
            state.persona_debug_meta["applied"] = bool(runtime_guidance["applied"])
            state.persona_debug_meta["reason"] = (
                "selected"
                if runtime_guidance["applied"]
                else ("no_exemplars_selected" if persona_exemplars else "no_enabled_exemplars")
            )
            state.persona_debug_meta["selection"] = {
                "selected_count": len(runtime_guidance["selected_exemplars"]),
                "selected_exemplar_ids": [
                    str(item.get("id"))
                    for item in runtime_guidance["selected_exemplars"]
                    if item.get("id")
                ],
                "budget_tokens_used": sum(int(section[2]) for section in runtime_guidance["sections"]),
                "coverage": {
                    "boundary": sum(
                        1
                        for item in runtime_guidance["selected_exemplars"]
                        if str(item.get("kind") or "") == "boundary"
                    ),
                    "style_like": sum(
                        1
                        for item in runtime_guidance["selected_exemplars"]
                        if str(item.get("kind") or "") != "boundary"
                    ),
                },
            }
            state.persona_debug_meta["assembly_sections"] = [
                str(name) for name, _, _ in runtime_guidance["sections"]
            ]
            state.persona_debug_meta["rejected_exemplars"] = [
                {
                    "id": str(item.get("id") or ""),
                    "reason": str(item.get("reason") or ""),
                }
                for item in runtime_guidance["rejected_exemplars"]
            ]
    elif persona_strategy != "off" and state.character_db_id_for_context is not None and not uses_versioned_history:
        user_turn_text = _extract_latest_user_turn_text(getattr(state.request_data, "messages", []))
        if user_turn_text:
            budget_override = getattr(state.request_data, "persona_exemplar_budget_tokens", None)
            budget_tokens, state.persona_budget_auto_adjusted, state.persona_budget_adjustment_reason = (
                _resolve_effective_persona_budget_tokens(
                    budget_override=budget_override,
                    user_id=state.user_id,
                    character_id=state.character_db_id_for_context,
                )
            )
            state.persona_budget_tokens_used = int(budget_tokens)
            if state.persona_budget_auto_adjusted:
                logger.info(
                    "Persona budget auto-adjust applied user_id={} character_id={} base={} adjusted={} reason={}",
                    str(state.user_id or "unknown"),
                    state.character_db_id_for_context,
                    int(_PERSONA_EXEMPLAR_DEFAULT_BUDGET),
                    int(budget_tokens),
                    state.persona_budget_adjustment_reason or "unspecified",
                )
            selector_config = PersonaExemplarSelectorConfig(
                budget_tokens=max(1, budget_tokens),
                max_exemplar_tokens=120,
                mmr_lambda=0.7,
            )
            embedding_callback = None
            if persona_strategy in {"hybrid", "embeddings"}:

                def _embedding_callback(turn_text: str, candidates: list[dict[str, Any]]) -> dict[str, float]:
                    return _persona_exemplar_embeddings.score_exemplars_with_embeddings(
                        turn_text,
                        candidates,
                        user_id=state.user_id,
                        character_id=state.character_db_id_for_context,
                    )

                embedding_callback = _embedding_callback

            # The embedding callback reaches the runtime's blocking bridge, so the selection runs off the loop.
            selected_result = await _persona_exemplar_embeddings.run_exemplar_worker(
                select_character_exemplars,
                db=state.chat_db,
                character_id=state.character_db_id_for_context,
                user_turn=user_turn_text,
                config=selector_config,
                embedding_score_fn=embedding_callback,
            )
            state.persona_selected_exemplars = list(selected_result.selected)
            persona_guidance_block = _format_persona_exemplar_guidance(selected_result.selected)
            if persona_guidance_block:
                if state.final_system_message and state.final_system_message.strip():
                    state.final_system_message = f"{state.final_system_message.rstrip()}\n\n{persona_guidance_block}"
                else:
                    state.final_system_message = persona_guidance_block

            if state.persona_debug_meta is not None:
                state.persona_debug_meta["applied"] = bool(persona_guidance_block)
                state.persona_debug_meta["reason"] = "selected" if persona_guidance_block else "no_exemplars_selected"
                state.persona_debug_meta["selection"] = {
                    "selected_count": len(selected_result.selected),
                    "selected_exemplar_ids": [
                        str(item.get("id")) for item in selected_result.selected if item.get("id")
                    ],
                    "budget_tokens_used": selected_result.budget_tokens_used,
                    "coverage": selected_result.coverage,
                }
                state.persona_debug_meta["budget_tokens"] = selector_config.budget_tokens
                state.persona_debug_meta["budget_auto_adjusted"] = bool(state.persona_budget_auto_adjusted)
                if state.persona_budget_adjustment_reason:
                    state.persona_debug_meta["budget_adjustment_reason"] = state.persona_budget_adjustment_reason
        elif state.persona_debug_meta is not None:
            state.persona_debug_meta["reason"] = "no_user_turn_text"
    elif state.persona_debug_meta is not None:
        if persona_strategy == "off":
            state.persona_debug_meta["reason"] = "disabled_by_strategy"
        elif state.character_db_id_for_context is None:
            state.persona_debug_meta["reason"] = "character_context_unavailable"

    if state.persona_debug_meta is not None and "budget_tokens" not in state.persona_debug_meta:
        state.persona_debug_meta["budget_tokens"] = int(state.persona_budget_tokens_used)
        state.persona_debug_meta["budget_auto_adjusted"] = bool(state.persona_budget_auto_adjusted)
        if state.persona_budget_adjustment_reason:
            state.persona_debug_meta["budget_adjustment_reason"] = state.persona_budget_adjustment_reason

    if not uses_versioned_history and state.user_base_dir is not None and state.current_user and getattr(state.current_user, "id", None) is not None:
        state.final_system_message = await _context_integration.build_system_message_with_skills_async(
            state.final_system_message,
            state.current_user.id,
            state.user_base_dir,
            db=state.chat_db,
        )

    state.system_message_id = None
    if state.should_persist and state.final_conversation_id and state.request_data.tldw_turn is None:
        state.system_message_id = await _persist_system_message_if_needed(
            db=state.chat_db,
            conversation_id=state.final_conversation_id,
            system_message=state.final_system_message,
            save_message_fn=state.completion_save_message,
            loop=state.current_loop,
        )


def _build_chat_call_params(state: ChatCompletionCall) -> None:
    """Build the provider call parameters and the closure that rebuilds them for a fallback provider."""
    def _resolve_llamacpp_grammar_record(target_provider: str) -> dict[str, Any] | None:
        """Resolve the saved llama.cpp grammar record for the active provider."""
        if target_provider != "llama.cpp" or getattr(state.request_data, "grammar_mode", None) != "library":
            return None
        grammar_id = str(getattr(state.request_data, "grammar_id", "") or "").strip()
        if not grammar_id:
            raise ChatBadRequestError(
                provider=target_provider,
                message="grammar_id is required when grammar_mode is 'library'",
            )
        grammar_record = state.chat_db.get_chat_grammar(grammar_id)
        if not isinstance(grammar_record, dict):
            raise ChatBadRequestError(
                provider=target_provider,
                message="Saved grammar could not be resolved",
            )
        return grammar_record

    llamacpp_grammar_record = _resolve_llamacpp_grammar_record(state.target_api_provider)

    llm_final_system_message, llm_templated_payload = inject_research_context_into_prompt(
        final_system_message=state.final_system_message,
        templated_llm_payload=state.templated_llm_payload,
        research_context=getattr(state.request_data, "research_context", None),
    )

    # --- LLM Call ---
    state.cleaned_args = _chat_service.build_call_params_from_request(
        request_data=state.request_data,
        target_api_provider=state.target_api_provider,
        provider_api_key=state.provider_api_key,
        templated_llm_payload=llm_templated_payload,
        final_system_message=llm_final_system_message,
        app_config=state.app_config_override,
        grammar_record=llamacpp_grammar_record,
        resolved_model=state.model,
    )
    state.cleaned_args["request"] = state.request
    state.cleaned_args["model"] = state.cleaned_args.get("model") or state.model
    state.cleaned_args["credentials_resolved"] = state.credential_handle.credentials_resolved
    state.cleaned_args[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = state.credential_handle
    state.cleaned_args["_endpoint_provenance"] = _derive_endpoint_provenance(
        state.credential_handle,
        request_override=_request_has_endpoint_override(state.request_data),
    )

    async def rebuild_call_params_for_provider(
        target_provider: str,
        *,
        force_oauth_refresh: bool = False,
    ) -> tuple[dict[str, Any], str | None]:
        normalized_provider = target_provider.strip().lower()
        raw_model_str = (state.raw_model_input or "").strip()
        raw_prefix = None
        if raw_model_str and "/" in raw_model_str:
            raw_prefix = raw_model_str.split("/", 1)[0].strip().lower()
        use_target_default = (
            target_provider != state.initial_provider
            and (
                not raw_model_str
                or raw_prefix is None
                or raw_prefix != normalized_provider
            )
        )
        resolution_model = None if use_target_default else state.model
        refreshed_handle = await state.credential_runtime.resolve(
            target_provider,
            model=resolution_model,
            force_refresh=force_oauth_refresh,
        )
        actual_model = resolution_model
        if use_target_default or not actual_model:
            actual_model = configured_provider_model_from_snapshot(
                normalized_provider,
                refreshed_handle.app_config,
            )
            if use_target_default and not actual_model:
                raise ChatConfigurationError(
                    "Fallback provider has no configured default model.",
                    provider=normalized_provider,
                )
        if actual_model and actual_model != resolution_model:
            refreshed_handle = await state.credential_runtime.resolve(
                target_provider,
                model=actual_model,
            )
        state.credential_handles[normalized_provider] = refreshed_handle
        state.active_credential.update({"provider": normalized_provider, "handle": refreshed_handle})
        provider_api_key_new = refreshed_handle.api_key
        if state.provider_requires_api_key(target_provider) and not state.provider_auth_is_resolved(
            target_provider,
            api_key=provider_api_key_new,
            app_config=refreshed_handle.app_config,
            credentials_resolved=True,
        ):
            logger.error(
                f"API key for provider '{target_provider}' is missing or not configured (fallback)."
            )
            record_byok_missing_credentials(target_provider, operation="chat")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error_code": "missing_provider_credentials",
                    "message": f"Provider '{target_provider}' requires an API key. Please configure credentials.",
                },
            )

        refreshed_args = _chat_service.build_call_params_from_request(
            request_data=state.request_data,
            target_api_provider=target_provider,
            provider_api_key=provider_api_key_new,
            templated_llm_payload=llm_templated_payload,
            final_system_message=llm_final_system_message,
            app_config=refreshed_handle.app_config,
            grammar_record=_resolve_llamacpp_grammar_record(target_provider),
            resolved_model=actual_model,
        )
        refreshed_args["request"] = state.request
        refreshed_args["credentials_resolved"] = refreshed_handle.credentials_resolved
        refreshed_args[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = refreshed_handle
        refreshed_args["_endpoint_provenance"] = _derive_endpoint_provenance(
            refreshed_handle,
            request_override=_request_has_endpoint_override(state.request_data),
        )
        refreshed_model = refreshed_args.get("model")

        refreshed_args["api_endpoint"] = target_provider
        state.cleaned_args = refreshed_args
        state.model = refreshed_model or state.model
        state.selected_provider = target_provider
        return refreshed_args, refreshed_model
    state.rebuild_call_params_for_provider = rebuild_call_params_for_provider
