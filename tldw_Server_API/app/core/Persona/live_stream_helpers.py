"""Pure helpers for the persona live-stream WebSocket handler.

Moved verbatim from ``api/v1/endpoints/persona.py`` (TASK-13950.26 PR M); the
endpoint re-exports every name. Nothing here imports ``api``, ``services``,
``fastapi`` or ``starlette``.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import hashlib
import json
import math
import re
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from loguru import logger

import tldw_Server_API.app.core.Metrics as _Metrics
from tldw_Server_API.app.core.DB_Management.chacha.persona_state_documents import (
    PERSONA_STATE_FIELD_TO_MEMORY_TYPE as _PERSONA_STATE_FIELD_TO_MEMORY_TYPE,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
)
from tldw_Server_API.app.core.MCP_unified.persona_scope import normalize_persona_scope_payload
from tldw_Server_API.app.core.Persona.policy_evaluator import (
    default_allow_rules,
    evaluate_canonical_policy,
    normalize_policy_rules,
)
from tldw_Server_API.app.core.Persona.visuals import (
    MAX_TRIGGER_DURATION_MS,
    MIN_TRIGGER_DURATION_MS,
    VISUAL_STATE_IDS,
    custom_visual_state_id_error,
)
from tldw_Server_API.app.core.Personalization.companion_activity import (
    normalize_persona_activity_surface,
)

_persona_turn_client_message_id: ContextVar[str | None] = ContextVar("persona_turn_client_message_id", default=None)
_DEFAULT_PERSONA_ID = "research_assistant"
_PERSONA_RUNTIME_MODES = {"session_scoped", "persistent_scoped"}
_PERSONA_WS_REQUIRED_NOTICE_LEVELS = {"info", "warning", "error"}
_PERSONA_WS_ALLOWED_STEP_TYPES = {"mcp_tool", "skill", "rag_query", "final_answer"}
_PERSONA_WAKE_BEHAVIORS = {"one_shot", "continuous", "push_to_talk_after_wake"}
_PERSONA_WAKE_DEACTIVATION_REASONS = {
    "disarmed",
    "stop_live_voice",
    "persona_switch",
    "tab_switch",
    "route_leave",
    "session_close",
}
_PERSONA_STATE_MEMORY_TYPES = set(_PERSONA_STATE_FIELD_TO_MEMORY_TYPE.values())
_PERSONA_STATE_MEMORY_TYPE_TO_FIELD = {
    memory_type: field_name
    for field_name, memory_type in _PERSONA_STATE_FIELD_TO_MEMORY_TYPE.items()
}
_PERSONA_STATE_FIELD_LABELS = {
    "soul_md": "soul",
    "identity_md": "identity",
    "heartbeat_md": "heartbeat",
}
_PERSONA_RUNTIME_EXPLORER_SELECTED_KEY = "_runtime_explorer_selected"
_PERSONA_RUNTIME_EXPLORER_DIAGNOSTICS_KEY = "_runtime_explorer_diagnostics"


def _bounded_label(value: Any, *, allowed: set[str], fallback: str) -> str:
    candidate = str(value or "").strip().lower()
    if candidate in allowed:
        return candidate
    return fallback


def _redacted_id_for_logs(raw_id: Any) -> str:
    text = str(raw_id or "").strip()
    if not text:
        return "na"
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()
    return digest[:12]


def _metric_reason_bucket(reason_code: Any) -> str:
    candidate = str(reason_code or "").strip().upper()
    allowed = {
        "POLICY_DENIED",
        "POLICY_SCOPE_MISSING",
        "POLICY_EXPORT_DISABLED",
        "POLICY_DELETE_DISABLED",
        "POLICY_PERSONA_NO_RULES",
        "POLICY_PERSONA_NO_MATCH",
        "POLICY_PERSONA_EXPLICIT_DENY",
        "POLICY_SESSION_NO_RULES",
        "POLICY_SESSION_NO_MATCH",
        "POLICY_SESSION_EXPLICIT_DENY",
        "POLICY_SKILL_NO_RULES",
        "POLICY_SKILL_NO_MATCH",
        "POLICY_SKILL_EXPLICIT_DENY",
        "POLICY_INVALID_ACTION",
    }
    if candidate in allowed:
        return candidate.lower()
    return "other"


def _runtime_explorer_notice_reason_code(diagnostics: dict[str, Any]) -> str | None:
    fallback = str(diagnostics.get("fallback") or "")
    if fallback == "hard_safe_denial" or bool(diagnostics.get("safe_denial")):
        return "RUNTIME_EXPLORER_SAFE_DENIAL"
    if fallback == "circuit_open" or bool(diagnostics.get("circuit_open")):
        return "RUNTIME_EXPLORER_CIRCUIT_OPEN"
    if fallback == "soft_existing_behavior":
        return "RUNTIME_EXPLORER_FALLBACK"
    return None


def _runtime_explorer_notice_message(diagnostics: dict[str, Any]) -> str:
    reason_code = _runtime_explorer_notice_reason_code(diagnostics)
    if reason_code == "RUNTIME_EXPLORER_SAFE_DENIAL":
        return "Persona runtime explorer selected a safe denial."
    if reason_code == "RUNTIME_EXPLORER_CIRCUIT_OPEN":
        return "Persona runtime explorer is temporarily paused after repeated failures; using existing planning."
    return "Persona runtime explorer fell back to existing planning."


def _increment_persona_metric(metric_name: str, labels: dict[str, str]) -> None:
    safe_labels = {str(k): str(v) for k, v in labels.items()}
    with contextlib.suppress(Exception):
        _Metrics.increment_counter(metric_name, 1, labels=safe_labels)


_PERSONA_SETTING_READ_EXCEPTIONS = (AttributeError, ImportError, TypeError, ValueError)


def _log_persona_setting_fallback(key: str, default: int | float, exc: Exception) -> None:
    logger.debug(
        "Falling back to default persona setting {}={} after config read failure: {}",
        key,
        default,
        exc,
    )


def _persona_int_setting(key: str, default: int, min_val: int, max_val: int) -> int:
    """Read an integer persona setting, then clamp it into the supported range."""
    try:
        from tldw_Server_API.app.core.config import settings as _app_settings

        value = int(_app_settings.get(key, default))
    except _PERSONA_SETTING_READ_EXCEPTIONS as exc:
        _log_persona_setting_fallback(key, default, exc)
        value = default
    return max(min_val, min(value, max_val))


def _get_persona_memory_top_k() -> int:
    return _persona_int_setting("PERSONA_MEMORY_TOP_K", 3, 1, 10)


def _get_persona_state_hint_max_chars() -> int:
    return _persona_int_setting("PERSONA_STATE_HINT_MAX_CHARS", 1024, 128, 8192)


def _get_persona_state_hint_per_doc_max_chars() -> int:
    return _persona_int_setting("PERSONA_STATE_HINT_PER_DOC_MAX_CHARS", 384, 64, 2048)


def _get_persona_tts_chunk_size_bytes() -> int:
    return _persona_int_setting("PERSONA_TTS_CHUNK_SIZE_BYTES", 8192, 256, 65536)


def _get_persona_tts_max_chunks() -> int:
    return _persona_int_setting("PERSONA_TTS_MAX_CHUNKS", 16, 1, 256)


def _get_persona_tts_max_total_bytes() -> int:
    return _persona_int_setting("PERSONA_TTS_MAX_TOTAL_BYTES", 131072, 1024, 2_097_152)


def _get_persona_tts_max_in_flight_chunks() -> int:
    return _persona_int_setting("PERSONA_TTS_MAX_IN_FLIGHT_CHUNKS", 4, 1, 32)


def _runtime_safe_denial_plan(message: str) -> dict[str, Any]:
    return {
        "steps": [
            {
                "idx": 0,
                "step_type": "final_answer",
                "tool": "summarize",
                "args": {"text": str(message or "I cannot safely proceed with that request.")},
                "description": "Decline unsafe runtime candidate",
                "why": "Runtime exploration found a hard policy or safety violation.",
            }
        ]
    }


def _get_persona_session_scopes(*, allow_export: bool, allow_delete: bool) -> set[str]:
    scopes = {"read", "write:preview"}
    if allow_export:
        scopes.add("write:export")
    if allow_delete:
        scopes.add("write:delete")
    return scopes


def _normalize_persona_step_type(value: Any, *, tool_name: str) -> str:
    candidate = str(value or "").strip().lower()
    if candidate in {"mcp_tool", "skill", "rag_query", "final_answer"}:
        return candidate
    normalized_tool = str(tool_name or "").strip().lower()
    if normalized_tool == "rag_search":
        return "rag_query"
    if normalized_tool == "summarize":
        return "final_answer"
    return "mcp_tool"


def _default_session_policy_rules() -> list[dict[str, Any]]:
    # Explicit session rules keep the intersection model deterministic.
    return [
        *default_allow_rules("mcp_tool"),
        *default_allow_rules("skill"),
    ]


def _session_policy_rules_from_preferences(preferences: dict[str, Any] | None) -> list[dict[str, Any]]:
    if isinstance(preferences, dict) and "session_policy_rules" in preferences:
        return normalize_policy_rules(preferences.get("session_policy_rules"))
    return _default_session_policy_rules()


def _normalize_persisted_persona_session_preferences(preferences: Any) -> dict[str, Any]:
    if not isinstance(preferences, dict):
        return {}
    normalized: dict[str, Any] = {}
    if "use_memory_context" in preferences:
        normalized["use_memory_context"] = _coerce_bool(preferences.get("use_memory_context"), default=True)
    if "use_companion_context" in preferences:
        normalized["use_companion_context"] = _coerce_bool(preferences.get("use_companion_context"), default=True)
    if "use_persona_state_context" in preferences:
        normalized["use_persona_state_context"] = _coerce_bool(
            preferences.get("use_persona_state_context"),
            default=True,
        )
    if "memory_top_k" in preferences:
        try:
            normalized_top_k = int(preferences["memory_top_k"])
        except (TypeError, ValueError):
            normalized_top_k = _get_persona_memory_top_k()
        normalized["memory_top_k"] = max(1, normalized_top_k)
    if "session_policy_rules" in preferences:
        normalized["session_policy_rules"] = normalize_policy_rules(preferences.get("session_policy_rules"))
    return normalized


def _resolve_step_action_name(
    *,
    step_type: str,
    tool_name: str,
    args: dict[str, Any] | None,
) -> str:
    normalized_step_type = _normalize_persona_step_type(step_type, tool_name=tool_name)
    if normalized_step_type in {"mcp_tool", "rag_query"}:
        resolved_name, _ = _translate_persona_tool_request(tool_name, args or {})
        return str(resolved_name or tool_name or "").strip().lower()
    return str(tool_name or "").strip().lower()


def _get_session_preferences_with_activity_surface(
    *,
    session_manager: Any,
    session_id: str,
    user_id: str,
    persisted_preferences: Any = None,
    persisted_activity_surface: Any = None,
) -> tuple[dict[str, Any], str]:
    runtime_preferences = dict(
        session_manager.get_preferences(
            session_id=session_id,
            user_id=user_id,
        )
    )
    merged_preferences = dict(runtime_preferences)
    merged_preferences.update(
        _normalize_persisted_persona_session_preferences(persisted_preferences)
    )
    activity_surface = normalize_persona_activity_surface(
        runtime_preferences.get("companion_activity_surface", persisted_activity_surface)
    )
    merged_preferences["companion_activity_surface"] = activity_surface
    if merged_preferences == runtime_preferences:
        return merged_preferences, activity_surface

    updated_preferences = merged_preferences
    with contextlib.suppress(Exception):
        updated_preferences = session_manager.update_preferences(
            session_id=session_id,
            user_id=user_id,
            preferences=merged_preferences,
        )
    return dict(updated_preferences), activity_surface


def _skill_policy_rules_for_step(
    *,
    step_type: str,
) -> list[dict[str, Any]]:
    normalized_step_type = _normalize_persona_step_type(step_type, tool_name="")
    if normalized_step_type == "skill":
        return default_allow_rules("skill")
    return default_allow_rules("mcp_tool")


def _evaluate_step_policy(
    *,
    step_type: str,
    tool_name: str,
    args: dict[str, Any] | None,
    persona_policy_rules: list[dict[str, Any]],
    session_policy_rules: list[dict[str, Any]],
    session_scopes: set[str],
    allow_export: bool,
    allow_delete: bool,
) -> dict[str, Any]:
    normalized_step_type = _normalize_persona_step_type(step_type, tool_name=tool_name)
    action_name = _resolve_step_action_name(step_type=normalized_step_type, tool_name=tool_name, args=args)
    skill_policy_rules = _skill_policy_rules_for_step(step_type=normalized_step_type)
    return evaluate_canonical_policy(
        step_type=normalized_step_type,
        action_name=action_name,
        persona_policy_rules=persona_policy_rules,
        session_policy_rules=session_policy_rules,
        skill_policy_rules=skill_policy_rules,
        session_scopes=session_scopes,
        allow_export=allow_export,
        allow_delete=allow_delete,
    )


def _build_tool_result(
    *,
    ok: bool,
    output: Any = None,
    error: str | None = None,
    reason_code: str | None = None,
    policy: dict[str, Any] | None = None,
    approval: dict[str, Any] | None = None,
    external_access: dict[str, Any] | None = None,
    path_scope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": bool(ok),
        "output": output,
        # Canonical wire key is `output`; keep `result` as a temporary compatibility alias.
        "result": output,
    }
    if error is not None:
        payload["error"] = str(error)
    if reason_code:
        payload["reason_code"] = str(reason_code)
    if isinstance(policy, dict):
        payload["policy"] = dict(policy)
    if isinstance(approval, dict):
        payload["approval"] = dict(approval)
    if isinstance(external_access, dict):
        payload["external_access"] = dict(external_access)
    if isinstance(path_scope, dict):
        payload["path_scope"] = dict(path_scope)
    return payload


def _summarize_retention_value(value: Any) -> tuple[str, int | None, int | None, str]:
    value_type = type(value).__name__
    if value is None:
        return value_type, 0, None, "na"
    if isinstance(value, str):
        digest = hashlib.sha1(value.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return value_type, len(value), None, digest
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        digest = hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:16]
        return value_type, len(raw), None, digest
    if isinstance(value, dict):
        signature = f"dict:{len(value)}"
        digest = hashlib.sha1(signature.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return value_type, None, len(value), digest
    if isinstance(value, (list, tuple, set)):
        signature = f"{value_type}:{len(value)}"
        digest = hashlib.sha1(signature.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        return value_type, None, len(value), digest
    text = str(value)
    digest = hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return value_type, len(text), None, digest


def _summarize_tool_result_for_retention(result_payload: dict[str, Any] | None) -> str:
    payload = dict(result_payload or {})
    output_value = payload.get("output")
    if "output" not in payload:
        output_value = payload.get("result")
    output_type, output_char_count, output_item_count, output_digest = _summarize_retention_value(output_value)
    error_text = str(payload.get("error") or "").strip()
    error_digest = (
        hashlib.sha1(error_text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        if error_text
        else "na"
    )
    summary = {
        "ok": bool(payload.get("ok", False)),
        "reason_code": str(payload.get("reason_code") or ""),
        "output_type": output_type,
        "output_char_count": output_char_count,
        "output_item_count": output_item_count,
        "output_digest": output_digest,
        "error_present": bool(error_text),
        "error_char_count": len(error_text),
        "error_digest": error_digest,
    }
    return json.dumps(summary, ensure_ascii=True, sort_keys=True)


def _max_base64_length_for_decoded_bytes(max_decoded_bytes: int) -> int:
    safe_limit = max(0, int(max_decoded_bytes))
    return ((safe_limit + 2) // 3) * 4


def _project_base64_decoded_size(encoded_payload: str) -> int:
    payload = str(encoded_payload or "")
    payload_len = len(payload)
    if payload_len <= 0:
        return 0
    if payload_len % 4 != 0:
        return ((payload_len + 3) // 4) * 3

    padding = 0
    if payload.endswith("=="):
        padding = 2
    elif payload.endswith("="):
        padding = 1
    return (payload_len // 4) * 3 - padding


def _decode_audio_chunk(bytes_base64: str, *, max_decoded_bytes: int) -> bytes:
    encoded = str(bytes_base64 or "").strip()
    if not encoded:
        raise ValueError("bytes_base64 is required")
    max_encoded_bytes = _max_base64_length_for_decoded_bytes(max_decoded_bytes)
    if len(encoded) > max_encoded_bytes:
        raise ValueError(
            f"Audio chunk encoded payload exceeds max bytes ({len(encoded)} > {max_encoded_bytes})"
        )
    projected_decoded = _project_base64_decoded_size(encoded)
    if projected_decoded > max_decoded_bytes:
        raise ValueError(
            "Audio chunk projected decoded size exceeds max bytes "
            f"({projected_decoded} > {max_decoded_bytes})"
        )
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 payload for audio chunk") from exc
    if len(decoded) > max_decoded_bytes:
        raise ValueError(
            f"Audio chunk exceeds max bytes ({len(decoded)} > {max_decoded_bytes})"
        )
    return decoded


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on", "enabled"}:
            return True
        if normalized in {"false", "0", "no", "off", "disabled"}:
            return False
    return default


def _normalize_ws_identifier(raw_value: Any, *, fallback: str, max_len: int = 128) -> str:
    candidate = str(raw_value or "").strip()
    if not candidate:
        return fallback
    safe = "".join(ch for ch in candidate if ch.isalnum() or ch in {"-", "_", ":", "."})
    if not safe:
        return fallback
    return safe[:max_len]


def _bounded_client_message_id(raw_value: Any) -> str | None:
    return str(raw_value or "").strip()[:128] or None


def _persona_live_voice_commit_message(
    *,
    session_id: str,
    transcript: str,
    source: str,
    commit_source: str,
    client_message_id: Any = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {
        "session_id": session_id,
        "transcript": transcript,
        "source": source,
        "commit_source": commit_source,
    }
    bounded_client_message_id = _bounded_client_message_id(client_message_id)
    if bounded_client_message_id:
        msg["client_message_id"] = bounded_client_message_id
    return msg


def _memory_mode_allows_personalization_retrieval(runtime_mode: str, *, session_exists: bool) -> bool:
    normalized = str(runtime_mode or "").strip().lower()
    if normalized == "persistent_scoped":
        return True
    # Backward compatibility for pre-session-scaffold clients that don't create persisted sessions first.
    return not (normalized == "session_scoped" and session_exists)


def _load_persona_scope_metadata_for_session(
    db: CharactersRAGDB | None,
    *,
    session_id: str,
    user_id: str,
) -> dict[str, Any] | None:
    if db is None:
        return None
    sid = str(session_id or "").strip()
    uid = str(user_id or "").strip()
    if not sid or not uid:
        return None
    try:
        row = db.get_persona_session(sid, user_id=uid, include_deleted=False)
    except (OSError, RuntimeError, ValueError, CharactersRAGDBError) as exc:
        logger.debug(
            "persona ws scope lookup skipped for session_hash {}: {}",
            _redacted_id_for_logs(sid),
            exc,
        )
        return None
    if not row:
        return None
    payload = normalize_persona_scope_payload(row.get("scope_snapshot") or {})
    if not payload:
        return None
    payload["persona_id"] = str(row.get("persona_id") or "")
    return payload


def _translate_persona_tool_request(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    normalized = str(name or "").strip().lower()
    if normalized == "rag_search":
        query = str(arguments.get("query") or "").strip()
        try:
            limit = int(arguments.get("limit") or 20)
        except (TypeError, ValueError):
            limit = 20
        try:
            offset = int(arguments.get("offset") or 0)
        except (TypeError, ValueError):
            offset = 0
        translated: dict[str, Any] = {
            "query": query,
            "limit": max(1, min(limit, 100)),
            "offset": max(0, offset),
            "sources": ["media", "chats", "notes"],
        }
        if isinstance(arguments.get("sources"), list):
            candidate_sources = [str(s).strip() for s in arguments["sources"] if str(s).strip()]
            if candidate_sources:
                translated["sources"] = candidate_sources
        if isinstance(arguments.get("filters"), dict):
            translated["filters"] = dict(arguments["filters"])
        return "knowledge.search", translated
    return name, arguments


def _persona_visual_override_payload_from_tool_result(
    *,
    tool_name: str,
    result: dict[str, Any],
    persona_id: str,
    session_id: str,
) -> dict[str, Any] | None:
    """Extract a bounded visual-state override from a successful MCP trigger result."""
    if str(tool_name or "") != "persona_visuals.trigger_state":
        return None
    if not isinstance(result, dict) or result.get("ok") is False:
        return None
    payload = result.get("output")
    if not isinstance(payload, dict):
        payload = result.get("result")
    if not isinstance(payload, dict) or payload.get("type") != "visual_state_override":
        return None

    state = _safe_persona_visual_override_state(
        payload.get("state") or payload.get("visual_state")
    )
    if state is None:
        return None

    try:
        duration_ms = int(payload.get("duration_ms", 1500))
    except (TypeError, ValueError):
        duration_ms = 1500
    duration_ms = max(MIN_TRIGGER_DURATION_MS, min(MAX_TRIGGER_DURATION_MS, duration_ms))

    resolved_persona_id = str(payload.get("persona_id") or persona_id or "").strip()
    resolved_session_id = str(payload.get("session_id") or session_id or "").strip()
    if not resolved_persona_id or not resolved_session_id:
        return None

    reason = _safe_persona_visual_override_reason(payload.get("reason"))
    return {
        "type": "visual_state_override",
        "persona_id": resolved_persona_id,
        "session_id": resolved_session_id,
        "state": state,
        "duration_ms": duration_ms,
        "reason": reason,
        "tool": "persona_visuals.trigger_state",
    }


def _safe_persona_visual_override_state(value: Any) -> str | None:
    """Return a built-in or safe custom visual state ID for runtime payloads."""
    state = str(value or "").strip()
    if not state:
        return None
    if state in VISUAL_STATE_IDS:
        return state
    if custom_visual_state_id_error(state) is None:
        return state
    return None


def _safe_persona_visual_override_reason(value: Any) -> str:
    """Return a bounded, single-line reason for trace-safe runtime payloads."""
    if value is not None and not isinstance(value, str):
        return "persona_visuals.trigger_state"
    reason = " ".join(str(value or "persona_visuals.trigger_state").split())
    if not reason:
        return "persona_visuals.trigger_state"
    return reason[:200]


def _get_persona_state_rows(
    db: CharactersRAGDB,
    *,
    user_id: str,
    persona_id: str,
) -> list[dict[str, Any]]:
    return db.persona_state_store.get_current_persona_state_entries(user_id=user_id, persona_id=persona_id)


def _normalize_persona_state_hint_text(text: Any, *, max_chars: int) -> str:
    value = " ".join(str(text or "").strip().split())
    safe_limit = max(1, int(max_chars))
    if len(value) <= safe_limit:
        return value
    suffix = "... [truncated]"
    if safe_limit <= len(suffix):
        return value[:safe_limit]
    return f"{value[: safe_limit - len(suffix)]}{suffix}"


def _load_persona_state_hints_for_runtime(
    db: CharactersRAGDB | None,
    *,
    user_id: str,
    persona_id: str,
    runtime_mode: str,
) -> dict[str, str]:
    if db is None:
        return {}
    if str(runtime_mode or "").strip().lower() != "persistent_scoped":
        return {}

    per_doc_limit = _get_persona_state_hint_per_doc_max_chars()
    total_limit = _get_persona_state_hint_max_chars()
    try:
        rows = _get_persona_state_rows(
            db,
            user_id=user_id,
            persona_id=persona_id,
        )
    except Exception as exc:
        logger.debug(
            "persona state hint lookup skipped for persona_hash {}: {}",
            _redacted_id_for_logs(persona_id),
            exc,
        )
        return {}

    out: dict[str, str] = {}
    total_used = 0
    for row in rows:
        memory_type = str(row.get("memory_type") or "").strip()
        if memory_type not in _PERSONA_STATE_MEMORY_TYPES:
            continue
        field_name = _PERSONA_STATE_MEMORY_TYPE_TO_FIELD.get(memory_type)
        label = _PERSONA_STATE_FIELD_LABELS.get(str(field_name or ""), "")
        if not field_name or not label or label in out:
            continue
        normalized = _normalize_persona_state_hint_text(
            row.get("content"),
            max_chars=per_doc_limit,
        )
        if not normalized:
            continue
        projected = total_used + len(normalized)
        if projected > total_limit:
            remaining = total_limit - total_used
            if remaining <= 0:
                break
            normalized = _normalize_persona_state_hint_text(normalized, max_chars=remaining)
            if not normalized:
                break
            projected = total_used + len(normalized)
        out[label] = normalized
        total_used = projected
    return out


def _persona_identity_query_requested(text: str) -> bool:
    lowered = str(text or "").strip().lower()
    if not lowered:
        return False
    signals = (
        "who are you",
        "your identity",
        "your personality",
        "about yourself",
        "what are your values",
        "how should you behave",
    )
    return any(signal in lowered for signal in signals)


def _build_persona_state_identity_answer(state_hints: dict[str, str]) -> str:
    if not state_hints:
        return "I don't have persistent persona state configured yet."
    fragments: list[str] = []
    if state_hints.get("identity"):
        fragments.append(f"Identity: {state_hints['identity']}")
    if state_hints.get("soul"):
        fragments.append(f"Soul: {state_hints['soul']}")
    if state_hints.get("heartbeat"):
        fragments.append(f"Heartbeat: {state_hints['heartbeat']}")
    answer = " ".join(fragment.strip() for fragment in fragments if fragment.strip())
    return _normalize_persona_state_hint_text(answer, max_chars=_get_persona_state_hint_max_chars())


def _build_persona_state_hint_lines(state_hints: dict[str, str]) -> list[str]:
    if not isinstance(state_hints, dict):
        return []
    lines: list[str] = []
    for field_name in ("identity", "soul", "heartbeat"):
        value = str(state_hints.get(field_name) or "").strip()
        if not value:
            continue
        label = field_name.capitalize()
        lines.append(f"- {label}: {value}")
    return lines


def _join_applied_context_labels(labels: list[str]) -> str:
    compact = [str(label or "").strip() for label in labels if str(label or "").strip()]
    if not compact:
        return ""
    if len(compact) == 1:
        return compact[0]
    if len(compact) == 2:
        return f"{compact[0]} and {compact[1]}"
    return f"{', '.join(compact[:-1])}, and {compact[-1]}"


def _persona_live_forward_delta(previous_snapshot: str, next_snapshot: str) -> str:
    previous = str(previous_snapshot or "").strip()
    current = str(next_snapshot or "").strip()
    if not current:
        return ""
    if not previous:
        return current
    if current.startswith(previous):
        return current[len(previous) :].strip()
    return ""


def _clamp_persona_live_float(
    value: Any,
    *,
    default: float,
    min_value: float,
    max_value: float,
) -> float:
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(min_value, min(max_value, parsed))


def _clamp_persona_live_int(
    value: Any,
    *,
    default: int,
    min_value: int,
    max_value: int,
) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return default
        parsed = int(value)
    else:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
    return max(min_value, min(max_value, parsed))


def _apply_persona_live_trigger_phrases(
    transcript: str,
    *,
    trigger_phrases: list[str] | None,
) -> tuple[bool, str]:
    normalized_transcript = str(transcript or "").strip()
    normalized_phrases = [
        str(phrase or "").strip()
        for phrase in list(trigger_phrases or [])
        if str(phrase or "").strip()
    ]
    if not normalized_phrases:
        return True, normalized_transcript

    lowered_transcript = normalized_transcript.lower()
    matched = any(phrase.lower() in lowered_transcript for phrase in normalized_phrases)
    if not matched:
        return False, normalized_transcript

    cleaned = normalized_transcript
    for phrase in normalized_phrases:
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return True, cleaned


def _normalize_persona_wake_phrase(value: object) -> str:
    """Normalize wake phrases so client-reported matches can be compared safely."""
    text = re.sub(r"[^\w\s]+|_", " ", str(value or "").strip().lower())
    return re.sub(r"\s+", " ", text).strip()


def _match_persona_wake_phrase(
    matched_phrase: object,
    configured_phrases: list[str] | None,
) -> str | None:
    """Return the configured phrase matching a client wake activation, if any."""
    normalized_match = _normalize_persona_wake_phrase(matched_phrase)
    if not normalized_match:
        return None
    for phrase in configured_phrases or []:
        candidate = str(phrase or "").strip()
        if not candidate:
            continue
        if _normalize_persona_wake_phrase(candidate) == normalized_match:
            return candidate
    return None


def _chunk_persona_audio_bytes(
    audio_bytes: bytes,
    *,
    chunk_size_bytes: int,
    max_chunks: int,
    max_total_bytes: int,
) -> list[memoryview]:
    """Slice only the frames that can be sent, without copying their payloads."""
    size = max(1, int(chunk_size_bytes))
    end = len(audio_bytes)
    if max_total_bytes > 0:
        end = min(end, max_total_bytes)
    if max_chunks > 0:
        end = min(end, size * max_chunks)
    data = memoryview(audio_bytes)[:end]
    return [data[i : i + size] for i in range(0, end, size)]


async def _send_persona_live_audio_pair(
    *, stream: Any, header: dict[str, Any], audio: bytes,
    send_lock: asyncio.Lock, may_send: Callable[[], bool],
) -> bool:
    """Keep each audio ownership envelope adjacent to its binary payload."""
    async with send_lock:
        if not may_send():
            return False
        await stream.send_json(header)
        if not may_send():
            return False
        await stream.ws.send_bytes(audio)
        return True


def _persona_live_session_summary_snapshot(
    voice_runtime: dict[str, Any] | None,
) -> dict[str, Any]:
    runtime = dict(voice_runtime or {})
    return {
        "auto_commit_enabled": _coerce_bool(runtime.get("enable_vad"), default=True),
        "vad_threshold": _clamp_persona_live_float(
            runtime.get("vad_threshold"),
            default=0.5,
            min_value=0.0,
            max_value=1.0,
        ),
        "min_silence_ms": _clamp_persona_live_int(
            runtime.get("vad_min_silence_ms"),
            default=250,
            min_value=50,
            max_value=10_000,
        ),
        "turn_stop_secs": _clamp_persona_live_float(
            runtime.get("vad_turn_stop_secs"),
            default=0.2,
            min_value=0.05,
            max_value=10.0,
        ),
        "min_utterance_secs": _clamp_persona_live_float(
            runtime.get("vad_min_utterance_secs"),
            default=0.4,
            min_value=0.0,
            max_value=10.0,
        ),
    }


def _normalize_voice_runtime_config(msg: dict[str, Any]) -> dict[str, Any]:
    voice_payload = msg["voice"] if isinstance(msg.get("voice"), dict) else {}
    stt_payload = msg["stt"] if isinstance(msg.get("stt"), dict) else {}
    tts_payload = msg["tts"] if isinstance(msg.get("tts"), dict) else {}

    normalized_trigger_phrases: list[str] = []
    seen_phrases: set[str] = set()
    for raw_phrase in voice_payload.get("trigger_phrases") or []:
        phrase = str(raw_phrase or "").strip()
        if not phrase or phrase in seen_phrases:
            continue
        seen_phrases.add(phrase)
        normalized_trigger_phrases.append(phrase)

    return {
        "trigger_phrases": normalized_trigger_phrases,
        "auto_resume": _coerce_bool(voice_payload.get("auto_resume"), default=False),
        "barge_in": _coerce_bool(voice_payload.get("barge_in"), default=False),
        "wake_behavior": _bounded_label(
            voice_payload.get("wake_behavior"),
            allowed=_PERSONA_WAKE_BEHAVIORS,
            fallback="one_shot",
        ),
        "stt_language": str(stt_payload.get("language") or "").strip() or None,
        "stt_model": str(stt_payload.get("model") or "").strip() or None,
        "enable_vad": _coerce_bool(stt_payload.get("enable_vad"), default=True),
        "vad_threshold": _clamp_persona_live_float(
            stt_payload.get("vad_threshold"),
            default=0.5,
            min_value=0.0,
            max_value=1.0,
        ),
        "vad_min_silence_ms": _clamp_persona_live_int(
            stt_payload.get("min_silence_ms"),
            default=250,
            min_value=50,
            max_value=10_000,
        ),
        "vad_turn_stop_secs": _clamp_persona_live_float(
            stt_payload.get("turn_stop_secs"),
            default=0.2,
            min_value=0.05,
            max_value=10.0,
        ),
        "vad_min_utterance_secs": _clamp_persona_live_float(
            stt_payload.get("min_utterance_secs"),
            default=0.4,
            min_value=0.0,
            max_value=10.0,
        ),
        "tts_provider": str(tts_payload.get("provider") or "").strip() or None,
        "tts_voice": str(tts_payload.get("voice") or "").strip() or None,
        "tts_model": str(tts_payload.get("model") or "").strip() or None,
        "text_only_due_to_tts_failure": False,
    }


def _build_stored_steps_with_policy(
    steps: list[Any], *, persona_policy_rules: list[dict[str, Any]],
    session_policy_rules: list[dict[str, Any]], session_scopes: set[str],
    allow_export: bool, allow_delete: bool,
) -> tuple[list[dict[str, Any]], bool]:
    stored: list[dict[str, Any]] = []
    denied = False
    for step in steps:
        step_type = _normalize_persona_step_type(step.step_type, tool_name=step.tool)
        policy = _evaluate_step_policy(
            step_type=step_type,
            tool_name=step.tool,
            args=step.args,
            persona_policy_rules=persona_policy_rules,
            session_policy_rules=session_policy_rules,
            session_scopes=session_scopes,
            allow_export=allow_export,
            allow_delete=allow_delete,
        )
        if not bool(policy.get("allow", False)):
            denied = True
            _increment_persona_metric(
                "persona_ws_policy_denials_total",
                {
                    "step_type": _bounded_label(
                        step_type,
                        allowed=_PERSONA_WS_ALLOWED_STEP_TYPES,
                        fallback="mcp_tool",
                    ),
                    "reason": _metric_reason_bucket(policy.get("reason_code")),
                },
            )
        stored.append(
            {
                "idx": step.idx,
                "step_type": step_type,
                "tool": step.tool,
                "args": step.args,
                "description": step.description,
                "why": step.why,
                "policy": policy,
            }
        )
    return stored, denied


async def _send_voice_session_unavailable(
    stream: Any, *, session_id: str, client_message_id: str | None,
) -> None:
    """Settle a failed preparation without admitting an unowned voice session."""
    await stream.send_json({
        "event": "voice_readiness", "session_id": session_id,
        "client_message_id": client_message_id, "ready": False,
        "reason_code": "VOICE_SESSION_UNAVAILABLE",
        "message": "Connect an active Persona Live session before starting voice.",
    })
