"""Auth revalidation and event emitters of the Persona live WebSocket handler (TASK-13950.26 PR N).

Lifted from the nested defs of ``api/v1/endpoints/persona.py:persona_stream``: each takes the per-call state ``st`` first
(``PersonaLiveStream`` binds them as methods). A name the endpoint's tests patch is read as ``st.deps.<name>``, call
time, through the endpoint's deps proxy. Nothing here imports ``api``, ``services``, ``fastapi`` or ``starlette``; the
state module imports this one, and this one imports it only for type checking.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.api_key_manager import has_scope, normalize_scope
from tldw_Server_API.app.core.Persona import live_conversation
from tldw_Server_API.app.core.Persona.live_stream_helpers import (
    _PERSONA_WS_ALLOWED_STEP_TYPES,
    _PERSONA_WS_REQUIRED_NOTICE_LEVELS,
    _bounded_label,
    _increment_persona_metric,
    _normalize_ws_identifier,
    _persona_turn_client_message_id,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Persona.live_stream_state import PersonaLiveStream


async def _is_stream_auth_valid(st: PersonaLiveStream) -> bool:
    try:
        revalidated_user_id, _credentials_supplied, revalidated_ok = await st.deps._resolve_authenticated_user_id(st.ws)
    except Exception as exc:
        logger.debug("persona stream auth revalidation failed with exception: {}", exc)
        return False
    if not revalidated_ok:
        return False
    return str(revalidated_user_id or "").strip() == st.authenticated_user_id


async def _close_for_auth_revocation(st: PersonaLiveStream) -> None:
    if st.auth_revoked_event is not None and st.auth_revoked_event.is_set():
        return
    if st.auth_revoked_event is not None:
        st.auth_revoked_event.set()
    _increment_persona_metric(
        "persona_ws_auth_revalidation_total",
        {"result": "revoked"},
    )
    with contextlib.suppress(RuntimeError, OSError):
        await st.active_stream.ws.close(code=1008)


async def _auth_revalidation_watchdog(st: PersonaLiveStream) -> None:
    if st.auth_watchdog_stop is None:
        return
    while not st.auth_watchdog_stop.is_set():
        try:
            await asyncio.wait_for(
                st.auth_watchdog_stop.wait(),
                timeout=st.auth_revalidate_interval_s,
            )
            return
        except asyncio.TimeoutError:
            pass
        if not await st._is_stream_auth_valid():
            await st._close_for_auth_revocation()
            return
        _increment_persona_metric(
            "persona_ws_auth_revalidation_total",
            {"result": "ok"},
        )


def _api_key_scope_allows(st: PersonaLiveStream, required_scope: Any) -> bool:
    """Only a scoped API key is checked per tool, as HTTP's require_api_key_scope does."""
    key_scopes = getattr(st.ws.state, "persona_api_key_scopes", None)
    required = str(required_scope or "").strip().lower()
    return key_scopes is None or not required or has_scope(normalize_scope(key_scopes), required)


def _next_ws_event_meta(st: PersonaLiveStream, session_id: str) -> dict[str, Any]:
    sid = _normalize_ws_identifier(session_id, fallback=st.default_session_id)
    # Rejection notices for unknown IDs must not allocate per-session state.
    seq = st.ws_event_seq_by_session.get(sid, 0)
    if sid == st.default_session_id or sid in st.active_sessions:
        st.ws_event_seq_by_session[sid] = seq + 1
    metadata = {
        "session_id": sid,
        "timestamp_ms": int(time.time() * 1000),
        "event_seq": int(seq),
    }
    client_message_id = _persona_turn_client_message_id.get()
    if client_message_id is not None:
        metadata["client_message_id"] = client_message_id
    return metadata


def _ensure_current_turn(st: PersonaLiveStream, session_id: str) -> None:
    task = asyncio.current_task()
    if task in st.owned_turn_tasks and not live_conversation.persona_live_turn_registry.is_current(
        user_id=st.authenticated_user_id, session_id=session_id, task=task,
    ):
        raise asyncio.CancelledError


async def _emit_notice(
    st: PersonaLiveStream,
    *,
    session_id: str,
    level: str = "info",
    message: str,
    reason_code: str | None = None,
    **extra: Any,
) -> None:
    st._ensure_current_turn(session_id)
    payload: dict[str, Any] = {
        "event": "notice",
        **st._next_ws_event_meta(session_id),
        "level": _bounded_label(level, allowed=_PERSONA_WS_REQUIRED_NOTICE_LEVELS, fallback="info"),
        "message": str(message or ""),
        "reason_code": str(reason_code) if reason_code else None,
    }
    payload.update(extra)
    await st.active_stream.send_json(payload)


async def _emit_assistant_delta(
    st: PersonaLiveStream,
    *,
    session_id: str,
    text_delta: str,
    **extra: Any,
) -> None:
    st._ensure_current_turn(session_id)
    st._mark_persona_live_processing_progress(session_id)
    payload: dict[str, Any] = {
        "event": "assistant_delta",
        **st._next_ws_event_meta(session_id),
        "text_delta": str(text_delta or ""),
    }
    payload.update(extra)
    await st.active_stream.send_json(payload)


async def _emit_tool_plan(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    steps: list[dict[str, Any]],
    memory: dict[str, Any],
    companion: dict[str, Any],
    persona_id_value: str,
) -> None:
    st._ensure_current_turn(session_id)
    st._mark_persona_live_processing_progress(session_id)
    payload: dict[str, Any] = {
        "event": "tool_plan",
        **st._next_ws_event_meta(session_id),
        "plan_id": str(plan_id or ""),
        "steps": list(steps),
        "memory": dict(memory or {}),
        "companion": dict(companion or {}),
        "persona_id": str(persona_id_value or ""),
    }
    await st.active_stream.send_json(payload)


async def _emit_tool_call(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    step_type: str,
    tool: str,
    args: dict[str, Any],
    policy: dict[str, Any],
    why: str | None = None,
) -> None:
    st._mark_persona_live_processing_progress(session_id)
    payload: dict[str, Any] = {
        "event": "tool_call",
        **st._next_ws_event_meta(session_id),
        "plan_id": str(plan_id or ""),
        "step_idx": int(step_idx),
        "step_type": _bounded_label(step_type, allowed=_PERSONA_WS_ALLOWED_STEP_TYPES, fallback="mcp_tool"),
        "tool": str(tool or ""),
        "args": dict(args or {}),
        "policy": dict(policy or {}),
        "why": str(why or ""),
    }
    await st.active_stream.send_json(payload)
    st._schedule_persona_live_processing_notice(
        session_id=session_id,
        reason_code="VOICE_TOOL_EXECUTION_PROCESSING",
        message="Tool execution is still in progress.",
        tool=str(tool or ""),
        step_idx=int(step_idx),
        why=str(why or ""),
    )


async def _emit_tool_result(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    step_type: str,
    tool: str,
    result: dict[str, Any],
) -> None:
    st._mark_persona_live_processing_progress(session_id)
    payload: dict[str, Any] = {
        "event": "tool_result",
        **st._next_ws_event_meta(session_id),
        "plan_id": str(plan_id or ""),
        "step_idx": int(step_idx),
        "step_type": _bounded_label(step_type, allowed=_PERSONA_WS_ALLOWED_STEP_TYPES, fallback="mcp_tool"),
        "tool": str(tool or ""),
        **dict(result or {}),
    }
    payload.setdefault("ok", False)
    payload.setdefault("output", None)
    payload.setdefault("result", payload.get("output"))
    payload.setdefault("reason_code", None)
    await st.active_stream.send_json(payload)


def _cancel_persona_live_processing_notice(st: PersonaLiveStream, session_id: str) -> None:
    task = st.persona_live_processing_notice_tasks_by_session.pop(session_id, None)
    if task is None:
        return
    with contextlib.suppress(Exception):
        task.cancel()


def _mark_persona_live_processing_progress(st: PersonaLiveStream, session_id: str) -> None:
    st._cancel_persona_live_processing_notice(session_id)


def _schedule_persona_live_processing_notice(
    st: PersonaLiveStream,
    session_id: str,
    *,
    reason_code: str = "VOICE_TURN_PROCESSING",
    message: str = "Still processing this voice turn.",
    **extra: Any,
) -> None:
    st._cancel_persona_live_processing_notice(session_id)
    notice_extra = dict(extra or {})

    async def _emit_after_delay() -> None:
        current_task = asyncio.current_task()
        try:
            await asyncio.sleep(st.deps._PERSONA_LIVE_PROCESSING_NOTICE_DELAY_S)
            if (
                st.persona_live_processing_notice_tasks_by_session.get(session_id)
                is not current_task
            ):
                return
            await st._emit_notice(
                session_id=session_id,
                level="info",
                reason_code=reason_code,
                message=message,
                **notice_extra,
            )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.debug(
                "persona live processing notice skipped for session {}: {}",
                session_id,
                exc,
            )
        finally:
            if (
                st.persona_live_processing_notice_tasks_by_session.get(session_id)
                is current_task
            ):
                st.persona_live_processing_notice_tasks_by_session.pop(session_id, None)

    st.persona_live_processing_notice_tasks_by_session[session_id] = (
        asyncio.create_task(_emit_after_delay())
    )
