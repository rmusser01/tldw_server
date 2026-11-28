"""Preparation-side helpers of the chat completion use cases (TASK-13950.26)."""

from __future__ import annotations

import asyncio
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable
from weakref import WeakKeyDictionary

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError, InputError
from tldw_Server_API.app.core.Persona.exemplar_prompt_assembly import assemble_persona_exemplar_prompt
from tldw_Server_API.app.core.Persona.exemplar_runtime import append_persona_exemplar_sections
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCallCredentials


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
        isinstance(getattr(request_data, field, None), str)
        and bool(getattr(request_data, field, None).strip())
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
    save_message_fn: Callable[..., Any],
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
                    db.has_system_message_for_conversation,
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
                    conv = await loop.run_in_executor(None, db.get_conversation_by_id, conversation_id)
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
