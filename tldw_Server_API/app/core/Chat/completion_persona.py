"""Chat-specific persona alias, exemplar budget, telemetry, and writeback policy."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import threading
from collections import OrderedDict, deque
from datetime import date, datetime, timezone
from functools import partial
from typing import Any

from fastapi import HTTPException, status
from loguru import logger

import tldw_Server_API.app.core.Metrics.metrics_logger as _metrics_logger
from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.core.Chat.completion_settings import CHAT_CONFIG
from tldw_Server_API.app.core.Persona.memory_integration import persist_persona_turn
from tldw_Server_API.app.core.testing import is_truthy as _shared_is_truthy


def _resolve_persona_default_budget_tokens(chat_config: dict[str, Any]) -> int:
    """Resolve default persona exemplar budget from env/config with safe bounds."""
    fallback = 600
    max_budget = 20_000

    env_raw = os.getenv("PERSONA_EXEMPLAR_DEFAULT_BUDGET_TOKENS")
    raw_value: Any = env_raw if isinstance(env_raw, str) and env_raw.strip() else chat_config.get(
        "persona_exemplar_default_budget_tokens"
    )

    if raw_value is None:
        return fallback
    try:
        parsed = int(str(raw_value).strip())
    except (TypeError, ValueError):
        return fallback

    if parsed < 1:
        return 1
    if parsed > max_budget:
        return max_budget
    return parsed


def _resolve_persona_ioo_budget_auto_adjust_enabled(chat_config: dict[str, Any]) -> bool:
    """Resolve whether sustained IOO alerts should auto-adjust persona budget."""
    env_raw = os.getenv("PERSONA_IOO_BUDGET_AUTO_ADJUST_ENABLED")
    if isinstance(env_raw, str) and env_raw.strip():
        return _shared_is_truthy(env_raw)

    cfg_raw = chat_config.get("persona_ioo_budget_auto_adjust_enabled")
    if cfg_raw is None:
        return True
    return _shared_is_truthy(cfg_raw)


def _resolve_persona_ioo_budget_auto_reduction_factor(chat_config: dict[str, Any]) -> float:
    """Resolve multiplier used when sustained IOO alerts trigger budget adjustment."""
    fallback = 0.75
    env_raw = os.getenv("PERSONA_IOO_BUDGET_AUTO_REDUCTION_FACTOR")
    raw_value: Any = env_raw if isinstance(env_raw, str) and env_raw.strip() else chat_config.get(
        "persona_ioo_budget_auto_reduction_factor"
    )
    if raw_value is None:
        return fallback
    try:
        parsed = float(str(raw_value).strip())
    except (TypeError, ValueError):
        return fallback
    return max(0.10, min(0.95, parsed))


def _resolve_persona_ioo_budget_auto_min_tokens(chat_config: dict[str, Any]) -> int:
    """Resolve lower bound for persona budget after auto-adjustment."""
    fallback = 240
    env_raw = os.getenv("PERSONA_IOO_BUDGET_AUTO_MIN_TOKENS")
    raw_value: Any = env_raw if isinstance(env_raw, str) and env_raw.strip() else chat_config.get(
        "persona_ioo_budget_auto_min_tokens"
    )
    if raw_value is None:
        return fallback
    try:
        parsed = int(str(raw_value).strip())
    except (TypeError, ValueError):
        return fallback
    return max(1, min(20_000, parsed))


_PERSONA_EXEMPLAR_DEFAULT_BUDGET = _resolve_persona_default_budget_tokens(CHAT_CONFIG)
_PERSONA_IOO_ALERT_THRESHOLD = 0.30
_PERSONA_IOR_LOW_ALERT_THRESHOLD = 0.10
_PERSONA_IOR_HIGH_ALERT_THRESHOLD = 0.60
_PERSONA_IOO_SUSTAIN_WINDOW = 8
_PERSONA_IOO_SUSTAIN_MIN_HITS = 3
_PERSONA_IOO_WINDOW_MAX_KEYS = 10000
_PERSONA_TELEMETRY_ASSISTANT_ID_MAX_LEN = 128
_PERSONA_TELEMETRY_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_PERSONA_IOO_BUDGET_AUTO_ADJUST_ENABLED = _resolve_persona_ioo_budget_auto_adjust_enabled(CHAT_CONFIG)
_PERSONA_IOO_BUDGET_AUTO_REDUCTION_FACTOR = _resolve_persona_ioo_budget_auto_reduction_factor(CHAT_CONFIG)
_PERSONA_IOO_BUDGET_AUTO_MIN_TOKENS = _resolve_persona_ioo_budget_auto_min_tokens(CHAT_CONFIG)
_persona_ioo_windows: OrderedDict[str, deque[int]] = OrderedDict()
_persona_alert_guard = threading.Lock()
_PERSONA_ID_ALIAS_REMOVAL_DATE = date(2026, 7, 1)


def _build_persona_alias_deprecation_headers(alias_used: bool) -> dict[str, str]:
    """Build response headers for deprecated `persona_id` alias usage."""
    if not alias_used:
        return {}
    return {
        "X-TLDW-Persona-ID-Alias-Deprecated": "true",
        "X-TLDW-Persona-ID-Alias-Sunset-Date": _PERSONA_ID_ALIAS_REMOVAL_DATE.isoformat(),
        "X-TLDW-Persona-ID-Alias-Replacement": "character_id",
    }


def _persona_alias_today() -> date:
    """Return current UTC date for persona alias policy checks."""
    return datetime.now(timezone.utc).date()


def _resolve_character_id_from_persona_alias(request_data: ChatCompletionRequest) -> bool:
    """Best-effort compatibility resolver from legacy persona_id to character_id."""
    character_id = str(getattr(request_data, "character_id", "") or "").strip()
    if character_id:
        return False

    raw_persona_id = getattr(request_data, "persona_id", None)
    if raw_persona_id is None:
        return False

    persona_id = str(raw_persona_id).strip()
    if not persona_id:
        return False

    if _persona_alias_today() >= _PERSONA_ID_ALIAS_REMOVAL_DATE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"persona_id alias was removed on {_PERSONA_ID_ALIAS_REMOVAL_DATE.isoformat()}. "
                "Use character_id explicitly."
            ),
        )

    if not persona_id.isdigit():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="persona_id alias could not be resolved to character_id. Provide character_id explicitly.",
        )

    request_data.character_id = persona_id
    return True


def _normalize_persona_telemetry_assistant_id(value: Any, *, default: str = "none") -> str:
    """Return a bounded, redaction-safe assistant id for telemetry labels."""
    raw_value = str(value or "").strip()
    if not raw_value:
        return default
    if (
        len(raw_value) <= _PERSONA_TELEMETRY_ASSISTANT_ID_MAX_LEN
        and _PERSONA_TELEMETRY_SAFE_ID_RE.fullmatch(raw_value)
    ):
        return raw_value
    digest = hashlib.sha256(raw_value.encode("utf-8")).hexdigest()[:16]
    return f"hash:{digest}"


def _persona_ioo_window_key(
    *,
    user_id: str | None,
    character_id: int | None,
    assistant_kind: str | None = None,
    assistant_id: str | None = None,
) -> str:
    """Return the IOO alert-window key while preserving legacy character keying."""
    normalized_user_id = str(user_id or "unknown")
    normalized_assistant_kind = str(assistant_kind or "").strip().lower()
    if normalized_assistant_kind == "persona":
        safe_assistant_id = _normalize_persona_telemetry_assistant_id(assistant_id)
        return f"{normalized_user_id}:persona:{safe_assistant_id}:{str(character_id or 'none')}"
    return f"{normalized_user_id}:{character_id}"


def _get_persona_ioo_window_locked(window_key: str) -> deque[int]:
    """Return a bounded LRU alert window for ``window_key``."""
    window = _persona_ioo_windows.get(window_key)
    if window is None:
        while len(_persona_ioo_windows) >= max(1, _PERSONA_IOO_WINDOW_MAX_KEYS):
            _persona_ioo_windows.popitem(last=False)
        window = deque(maxlen=_PERSONA_IOO_SUSTAIN_WINDOW)
        _persona_ioo_windows[window_key] = window
    else:
        _persona_ioo_windows.move_to_end(window_key)
    return window


def _has_sustained_persona_ioo_alerts(user_id: str | None, character_id: int | None) -> bool:
    """Return True when the per-user/character IOO window indicates sustained over-copying risk."""
    if not user_id or character_id is None:
        return False
    window_key = _persona_ioo_window_key(user_id=user_id, character_id=character_id)
    with _persona_alert_guard:
        window = _persona_ioo_windows.get(window_key)
        if not window:
            return False
        _persona_ioo_windows.move_to_end(window_key)
        if len(window) < _PERSONA_IOO_SUSTAIN_WINDOW:
            return False
        return sum(window) >= _PERSONA_IOO_SUSTAIN_MIN_HITS


def _resolve_effective_persona_budget_tokens(
    *,
    budget_override: Any,
    user_id: str | None,
    character_id: int | None,
) -> tuple[int, bool, str | None]:
    """
    Resolve effective persona exemplar budget with optional sustained-IOO auto-adjust.

    Returns:
        (effective_budget_tokens, adjusted, adjustment_reason)
    """
    if budget_override is not None:
        parsed = int(budget_override)
        return max(1, parsed), False, "request_override"

    base_budget = int(_PERSONA_EXEMPLAR_DEFAULT_BUDGET)
    if (
        not _PERSONA_IOO_BUDGET_AUTO_ADJUST_ENABLED
        or not _has_sustained_persona_ioo_alerts(user_id, character_id)
    ):
        return max(1, base_budget), False, None

    adjusted_budget = max(
        _PERSONA_IOO_BUDGET_AUTO_MIN_TOKENS,
        int(math.floor(base_budget * _PERSONA_IOO_BUDGET_AUTO_REDUCTION_FACTOR)),
    )
    adjusted_budget = max(1, min(base_budget, adjusted_budget))
    if adjusted_budget < base_budget:
        return adjusted_budget, True, "ioo_sustained_alert_window"
    return max(1, base_budget), False, None


def _persona_memory_write_enabled(assistant_context: dict[str, Any] | None) -> bool:
    if not isinstance(assistant_context, dict):
        return False
    return (
        assistant_context.get("assistant_kind") == "persona"
        and bool(assistant_context.get("assistant_id"))
        and assistant_context.get("persona_memory_mode") == "read_write"
    )


async def _persist_persona_chat_reply_if_enabled(
    *,
    assistant_context: dict[str, Any] | None,
    user_id: str | None,
    conversation_id: str | None,
    assistant_text: str,
) -> bool:
    """Persist assistant replies for persona-backed chats when writeback is enabled."""
    if assistant_context is None or not _persona_memory_write_enabled(assistant_context):
        return False
    if not conversation_id:
        return False
    content = str(assistant_text or "").strip()
    if not content:
        return False

    persona_id = str(assistant_context.get("assistant_id") or "").strip()
    if not persona_id:
        return False

    loop = asyncio.get_running_loop()
    return bool(
        await loop.run_in_executor(
            None,
            partial(
                persist_persona_turn,
                user_id=user_id,
                session_id=conversation_id,
                persona_id=persona_id,
                role="assistant",
                content=content,
                turn_type="assistant_delta",
                metadata={
                    "source": "chat_completions",
                    "conversation_id": conversation_id,
                },
                store_as_memory=True,
            ),
        )
    )


def _record_persona_telemetry_hooks(
    *,
    telemetry: dict[str, Any],
    provider: str,
    model: str | None,
    user_id: str | None,
    character_id: int | None,
    assistant_kind: str | None,
    assistant_id: str | None,
    debug_id: str | None,
) -> None:
    """Emit metric/log hooks for persona telemetry diagnostics."""
    normalized_assistant_kind = str(
        assistant_kind or ""
    ).strip().lower() or "unknown"
    labels = {
        "provider": str(provider or "unknown"),
        "model": str(model or "unknown"),
        "user_id": str(user_id or "unknown"),
        "character_id": str(character_id or "none"),
    }
    if normalized_assistant_kind == "persona":
        labels["assistant_kind"] = "persona"
        labels["assistant_id"] = _normalize_persona_telemetry_assistant_id(assistant_id)

    try:
        ioo = float(telemetry.get("ioo", 0.0))
    except (TypeError, ValueError):
        ioo = 0.0
    try:
        ior = float(telemetry.get("ior", 0.0))
    except (TypeError, ValueError):
        ior = 0.0
    try:
        lcs = float(telemetry.get("lcs", 0.0))
    except (TypeError, ValueError):
        lcs = 0.0

    _metrics_logger.log_histogram("chat_persona_ioo_ratio", max(0.0, min(1.0, ioo)), labels=labels)
    _metrics_logger.log_histogram("chat_persona_ior_ratio", max(0.0, min(1.0, ior)), labels=labels)
    _metrics_logger.log_histogram("chat_persona_lcs_ratio", max(0.0, min(1.0, lcs)), labels=labels)

    safety_flags = telemetry.get("safety_flags")
    if isinstance(safety_flags, list):
        for flag in safety_flags:
            _metrics_logger.log_counter(
                "chat_persona_safety_flag_total",
                labels={**labels, "flag": str(flag)},
            )

    if ioo >= _PERSONA_IOO_ALERT_THRESHOLD:
        _metrics_logger.log_counter("chat_persona_ioo_threshold_exceeded_total", labels=labels)
        if normalized_assistant_kind == "persona":
            logger.warning(
                "Persona telemetry IOO threshold exceeded debug_id={} ioo={} user_id={} character_id={} assistant_kind={} assistant_id={}",
                debug_id or "n/a",
                ioo,
                labels["user_id"],
                labels["character_id"],
                labels["assistant_kind"],
                labels["assistant_id"],
            )
        else:
            logger.warning(
                "Persona telemetry IOO threshold exceeded debug_id={} ioo={} user_id={} character_id={}",
                debug_id or "n/a",
                ioo,
                labels["user_id"],
                labels["character_id"],
            )

    if ior < _PERSONA_IOR_LOW_ALERT_THRESHOLD:
        _metrics_logger.log_counter("chat_persona_ior_out_of_band_total", labels={**labels, "band": "low"})
    elif ior > _PERSONA_IOR_HIGH_ALERT_THRESHOLD:
        _metrics_logger.log_counter("chat_persona_ior_out_of_band_total", labels={**labels, "band": "high"})

    window_key = _persona_ioo_window_key(
        user_id=user_id,
        character_id=character_id,
        assistant_kind=normalized_assistant_kind,
        assistant_id=assistant_id,
    )
    with _persona_alert_guard:
        window = _get_persona_ioo_window_locked(window_key)
        window.append(1 if ioo >= _PERSONA_IOO_ALERT_THRESHOLD else 0)
        if (
            len(window) == window.maxlen
            and sum(window) >= _PERSONA_IOO_SUSTAIN_MIN_HITS
        ):
            _metrics_logger.log_counter("chat_persona_ioo_sustained_alert_total", labels=labels)
