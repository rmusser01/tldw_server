"""Tools and plans of the Persona live WebSocket handler (TASK-13950.26 PR P).

Lifted from the nested defs of ``api/v1/endpoints/persona.py:persona_stream``: each takes the per-call state ``st`` first
(``PersonaLiveStream`` binds them as methods). A name the endpoint's tests patch is read as ``st.deps.<name>``, call
time, through the endpoint's deps proxy. Nothing here imports ``api``, ``services``, ``fastapi`` or ``starlette``; the
state module imports this one, and this one imports it only for type checking.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from loguru import logger

import tldw_Server_API.app.core.MCP_unified as _MCP_unified
import tldw_Server_API.app.core.Persona.memory_integration as _memory_integration
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.feature_flags import is_mcp_hub_policy_enforcement_enabled
from tldw_Server_API.app.core.MCP_unified import MCPRequest
from tldw_Server_API.app.core.Notes_Graph.semantic_publication import run_quiescent_operation
from tldw_Server_API.app.core.Persona.exemplar_runtime import append_persona_exemplar_sections
from tldw_Server_API.app.core.Persona.live_stream_helpers import (
    _DEFAULT_PERSONA_ID,
    _PERSONA_WS_ALLOWED_STEP_TYPES,
    _bounded_label,
    _build_persona_state_hint_lines,
    _build_persona_state_identity_answer,
    _build_tool_result,
    _get_persona_memory_top_k,
    _increment_persona_metric,
    _join_applied_context_labels,
    _load_persona_scope_metadata_for_session,
    _metric_reason_bucket,
    _persona_identity_query_requested,
    _persona_visual_override_payload_from_tool_result,
    _summarize_tool_result_for_retention,
    _translate_persona_tool_request,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Persona.live_stream_state import PersonaLiveStream


async def _admit_persona_tool_session(st: PersonaLiveStream, *, session_id: str, context: dict[str, Any]) -> bool:
    runtime_session = st.session_manager.get(session_id)
    if bool(context.get("session_terminal")):
        await st._emit_notice(
            session_id=session_id, level="error", reason_code="SESSION_TERMINAL", message="Persona session is stopped."
        )
        return False
    try:
        if runtime_session is None or runtime_session.user_id != st.connection_user_id:
            raise ConflictError("Persona runtime is unavailable.")
        bound_persona = str(context.get("persona_id") or _DEFAULT_PERSONA_ID)
        persisted = await run_quiescent_operation(
            asyncio.to_thread(
                chacha_operation(independent=True)(st.active_db.persona_transcript_store.validate_persona_transcript_session),
                session_id=session_id,
                user_id=st.connection_user_id,
                persona_id=bound_persona,
                allow_unpersisted=not runtime_session.persisted,
            )
        )
        st._ensure_current_turn(session_id)
        if not st.session_manager.admit_tool_session(
            runtime_session, user_id=st.connection_user_id, persona_id=bound_persona, persisted=persisted
        ):
            raise ConflictError("Persona runtime changed during review.")
        if persisted != bool(context.get("session_exists")):
            raise ConflictError("Persona session changed during review.")
    except Exception as exc:  # noqa: BLE001 -- Every storage failure denies admission; cancellation still propagates.
        logger.debug("Persona tool admission refused: {}", type(exc).__name__)
        await st._emit_notice(
            session_id=session_id,
            level="error",
            reason_code="SESSION_NOT_FOUND",
            message="This Persona session is unavailable. Reconnect and review a new request.",
        )
        return False
    return True


def _pending_retry_key(st: PersonaLiveStream, *, plan_id: str, step_idx: int, tool_name: str) -> str:
    """Return the stable storage key for a pending approval-backed retry."""
    return f"{str(plan_id or '').strip()}|{int(step_idx)}|{str(tool_name or '').strip()}"


def _load_pending_retry_approvals(st: PersonaLiveStream, session_id: str) -> dict[str, dict[str, Any]]:
    """Load sanitized pending retry approvals from session preferences."""
    preferences = st.session_manager.get_preferences(
        session_id=session_id,
        user_id=st.connection_user_id,
    )
    raw = preferences.get("pending_retry_approvals")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        out[key] = dict(value)
    return out


def _store_pending_retry_approval(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    step_type: str,
    tool_name: str,
    args: dict[str, Any],
    why: str | None,
    description: str | None,
) -> None:
    """Persist approval retry state so the client cannot tamper with retried args."""
    key = st._pending_retry_key(plan_id=plan_id, step_idx=step_idx, tool_name=tool_name)
    entry = {
        "plan_id": str(plan_id or ""),
        "step_idx": int(step_idx),
        "step_type": _bounded_label(
            step_type,
            allowed=_PERSONA_WS_ALLOWED_STEP_TYPES,
            fallback="mcp_tool",
        ),
        "tool": str(tool_name or ""),
        "args": dict(args or {}),
        "why": str(why or ""),
        "description": str(description or ""),
    }
    st.session_manager.put_retry_approval(session_id=session_id, user_id=st.connection_user_id, key=key, approval=entry)


def _consume_pending_retry_approval(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    tool_name: str,
    session_exists: bool,
) -> dict[str, Any] | None:
    key = st._pending_retry_key(plan_id=plan_id, step_idx=step_idx, tool_name=tool_name)
    return st.session_manager.consume_retry_approval(
        session_id=session_id, user_id=st.connection_user_id, key=key, session_exists=session_exists
    )


async def _call_mcp_tool(
    st: PersonaLiveStream,
    name: str,
    arguments: dict,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    policy: dict[str, Any],
    why: str | None = None,
    description: str | None = None,
    allowed_tools: list[str] | None = None,
) -> dict:
    if not st.authenticated_user_id:
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "mcp", "status": "auth_required"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error="Authentication required for tool execution",
            reason_code="AUTH_REQUIRED",
            policy=policy,
        )
    if not bool(policy.get("allow", False)):
        deny_reason = str(policy.get("reason") or f"Tool '{name}' not permitted by policy")
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "mcp", "status": "denied"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=deny_reason,
            reason_code=str(policy.get("reason_code") or "POLICY_DENIED"),
            policy=policy,
        )
    required_scope = str(policy.get("required_scope") or "").strip().lower()
    if not st._api_key_scope_allows(required_scope):
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "mcp", "status": "api_key_scope_denied"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=f"API key missing required scope '{required_scope}'",
            reason_code="API_KEY_SCOPE_MISSING",
            policy=policy,
        )
    resolved_name, resolved_arguments = _translate_persona_tool_request(name, arguments or {})
    req = MCPRequest(method="tools/call", params={"name": resolved_name, "arguments": resolved_arguments})
    server = _MCP_unified.get_mcp_server()
    if not server.initialized:
        await server.initialize()
    audit_metadata = {
        "mcp_policy_context_enabled": is_mcp_hub_policy_enforcement_enabled(),
        "persona_id": st.runtime_persona_id,
        "session_id": session_id,
        "persona_audit": {
            "source": "persona_ws",
            "plan_id": plan_id,
            "step_idx": step_idx,
            "tool": name,
            "mapped_tool": resolved_name,
            "why": str(why or ""),
            "description": str(description or ""),
        },
    }
    allowed_tools_effective = [str(t).strip() for t in (allowed_tools or []) if str(t).strip()]
    if resolved_name and resolved_name not in allowed_tools_effective:
        allowed_tools_effective.append(str(resolved_name))
    if allowed_tools_effective:
        audit_metadata["allowed_tools"] = allowed_tools_effective
    scope_metadata = await asyncio.to_thread(
        chacha_operation(independent=True)(_load_persona_scope_metadata_for_session),
        st.persona_scope_db,
        session_id=session_id,
        user_id=st.authenticated_user_id,
    )
    if scope_metadata:
        audit_metadata["persona_scope"] = scope_metadata
        _increment_persona_metric(
            "persona_ws_scope_resolution_total",
            {"source": "mcp_tool", "result": "hit"},
        )
    else:
        _increment_persona_metric(
            "persona_ws_scope_resolution_total",
            {"source": "mcp_tool", "result": "miss"},
        )
    resp = await st.deps._forward_persona_mcp_request(server, req, st.ws, st.authenticated_user_id, audit_metadata)
    if resp is None:
        logger.warning(
            "Persona MCP tool call returned no response: tool={} mapped_tool={} session_id={} plan_id={}",
            name,
            resolved_name,
            session_id,
            plan_id,
        )
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "mcp", "status": "empty_response"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error="Tool execution returned no response",
            reason_code="TOOL_EXECUTION_EMPTY_RESPONSE",
            policy=policy,
        )
    if resp.error:
        error_data = getattr(resp.error, "data", None)
        approval_payload = (
            dict(error_data.get("approval") or {})
            if isinstance(error_data, dict) and isinstance(error_data.get("approval"), dict)
            else None
        )
        governance_payload = (
            dict(error_data.get("governance") or {})
            if isinstance(error_data, dict) and isinstance(error_data.get("governance"), dict)
            else None
        )
        external_access_payload = (
            dict(governance_payload.get("external_access") or {})
            if isinstance(governance_payload, dict)
            and isinstance(governance_payload.get("external_access"), dict)
            else None
        )
        path_scope_payload = (
            dict(governance_payload.get("path_scope") or {})
            if isinstance(governance_payload, dict)
            and isinstance(governance_payload.get("path_scope"), dict)
            else None
        )
        reason_code = (
            str(governance_payload.get("reason_code") or "").strip()
            if isinstance(governance_payload, dict)
            else ""
        )
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "mcp", "status": "error"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=resp.error.message,
            reason_code=(
                "APPROVAL_REQUIRED"
                if approval_payload
                else reason_code or "TOOL_EXECUTION_ERROR"
            ),
            policy=policy,
            approval=approval_payload,
            external_access=external_access_payload,
            path_scope=path_scope_payload,
        )
    _increment_persona_metric(
        "persona_ws_tool_calls_total",
        {"kind": "mcp", "status": "success"},
    )
    return _build_tool_result(ok=True, output=resp.result, policy=policy)


async def _call_skill(
    st: PersonaLiveStream,
    skill_name: str,
    skill_args: str,
    *,
    policy: dict[str, Any],
) -> dict[str, Any]:
    if not st.authenticated_user_id:
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "skill", "status": "auth_required"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error="Authentication required for skill execution",
            reason_code="AUTH_REQUIRED",
            policy=policy,
        )
    if not bool(policy.get("allow", False)):
        deny_reason = str(policy.get("reason") or f"Skill '{skill_name}' not permitted by policy")
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "skill", "status": "denied"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=deny_reason,
            reason_code=str(policy.get("reason_code") or "POLICY_DENIED"),
            policy=policy,
        )
    required_scope = str(policy.get("required_scope") or "").strip().lower()
    if not st._api_key_scope_allows(required_scope):
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "skill", "status": "api_key_scope_denied"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=f"API key missing required scope '{required_scope}'",
            reason_code="API_KEY_SCOPE_MISSING",
            policy=policy,
        )
    try:
        uid_int = int(str(st.authenticated_user_id))
    except (TypeError, ValueError):
        return _build_tool_result(
            ok=False,
            output=None,
            error="Authenticated persona user must be numeric for skills execution",
            reason_code="SKILL_USER_ID_INVALID",
            policy=policy,
        )
    try:
        skill_result = await st.deps.handle_skill_tool_call(
            skill_name=skill_name,
            args=skill_args,
            user_id=uid_int,
            base_path=DatabasePaths.get_user_base_directory(uid_int),
            db=st.persona_scope_db,
            request_context=None,
        )
    except Exception as exc:
        logger.debug("persona skill execution error for {}: {}", skill_name, exc)
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "skill", "status": "error"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=f"Skill execution failed: {exc}",
            reason_code="SKILL_EXECUTION_ERROR",
            policy=policy,
        )
    if not bool(skill_result.get("success")):
        _increment_persona_metric(
            "persona_ws_tool_calls_total",
            {"kind": "skill", "status": "error"},
        )
        return _build_tool_result(
            ok=False,
            output=None,
            error=str(skill_result.get("error") or f"Skill '{skill_name}' failed"),
            reason_code="SKILL_EXECUTION_ERROR",
            policy=policy,
        )
    _increment_persona_metric(
        "persona_ws_tool_calls_total",
        {"kind": "skill", "status": "success"},
    )
    return _build_tool_result(ok=True, output=skill_result, policy=policy)


async def _emit_and_persist_tool_step_result(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    step_type: str,
    tool_name: str,
    result: dict[str, Any],
    persona_id: str,
    runtime_mode_value: str,
    scope_snapshot_id: str | None,
) -> None:
    """Retain a tool result before acknowledging it to the client."""
    turn = await st._record_turn(
        session_id=session_id,
        role="tool",
        content=_summarize_tool_result_for_retention(result),
        turn_type="tool_result",
        metadata={"tool": tool_name, "step_idx": step_idx, "step_type": step_type},
        persist_as_memory=False,
        persist_personalization=False,
        persona_id_override=persona_id,
        runtime_mode_override=runtime_mode_value,
        scope_snapshot_id_override=scope_snapshot_id,
    )
    await st._emit_tool_result(
        session_id=session_id,
        plan_id=plan_id,
        step_idx=step_idx,
        step_type=step_type,
        tool=tool_name,
        result=result,
    )
    _ = await asyncio.to_thread(
        _memory_integration.persist_tool_outcome,
        turn_id=turn["turn_id"],
        user_id=st.authenticated_user_id,
        session_id=session_id,
        persona_id=persona_id,
        tool_name=tool_name,
        step_idx=step_idx,
        outcome=result,
        store_as_memory=False,
        runtime_mode=runtime_mode_value,
        scope_snapshot_id=scope_snapshot_id,
    )


async def _emit_denied_tool_step(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    step_type: str,
    tool_name: str,
    step_policy: dict[str, Any],
    persona_id: str,
    runtime_mode_value: str,
    scope_snapshot_id: str | None,
) -> dict[str, Any]:
    """Emit, persist, and return a denied tool step result."""
    deny_reason = str(step_policy.get("reason") or f"Tool '{tool_name}' not permitted by policy")
    reason_code = str(step_policy.get("reason_code") or "POLICY_DENIED")
    _increment_persona_metric(
        "persona_ws_policy_denials_total",
        {
            "step_type": _bounded_label(step_type, allowed=_PERSONA_WS_ALLOWED_STEP_TYPES, fallback="mcp_tool"),
            "reason": _metric_reason_bucket(reason_code),
        },
    )
    await st._emit_notice(
        session_id=session_id,
        step_idx=step_idx,
        tool=tool_name,
        step_type=step_type,
        level="warning",
        reason_code=reason_code,
        message=deny_reason,
    )
    result = _build_tool_result(
        ok=False,
        output=None,
        error=deny_reason,
        reason_code=reason_code,
        policy=step_policy,
    )
    await st._emit_and_persist_tool_step_result(
        session_id=session_id,
        plan_id=plan_id,
        step_idx=step_idx,
        step_type=step_type,
        tool_name=tool_name,
        result=result,
        persona_id=persona_id,
        runtime_mode_value=runtime_mode_value,
        scope_snapshot_id=scope_snapshot_id,
    )
    return result


async def _execute_persona_tool_step(
    st: PersonaLiveStream,
    *,
    session_id: str,
    plan_id: str,
    step_idx: int,
    step_type: str,
    tool_name: str,
    step_args: dict[str, Any],
    step_policy: dict[str, Any],
    why: str | None,
    description: str | None,
    persona_id: str,
    runtime_mode_value: str,
    scope_snapshot_id: str | None,
) -> dict[str, Any]:
    """Execute, emit, and persist one non-final persona tool step."""
    await st._emit_tool_call(
        session_id=session_id,
        plan_id=plan_id,
        step_idx=step_idx,
        step_type=step_type,
        tool=tool_name,
        args=step_args,
        why=why,
        policy=step_policy,
    )
    if step_type == "skill":
        result = await st._call_skill(
            tool_name,
            str(step_args.get("args") or ""),
            policy=step_policy,
        )
    else:
        result = await st._call_mcp_tool(
            tool_name,
            step_args,
            session_id=session_id,
            plan_id=plan_id,
            step_idx=step_idx,
            policy=step_policy,
            why=why,
            description=description,
            allowed_tools=step_policy.get("effective_allowed_tools")
            if isinstance(step_policy.get("effective_allowed_tools"), list)
            else None,
        )
    if isinstance(result.get("approval"), dict):
        st._store_pending_retry_approval(
            session_id=session_id,
            plan_id=plan_id,
            step_idx=step_idx,
            step_type=step_type,
            tool_name=tool_name,
            args=step_args,
            why=why,
            description=description,
        )
    visual_override = _persona_visual_override_payload_from_tool_result(
        tool_name=tool_name,
        result=result,
        persona_id=persona_id,
        session_id=session_id,
    )
    if visual_override:
        result["visual_state_override"] = visual_override
        await st.active_stream.send_json(
            {
                "event": "visual_state_override",
                **st._next_ws_event_meta(session_id),
                **visual_override,
            }
        )
    await st._emit_and_persist_tool_step_result(
        session_id=session_id,
        plan_id=plan_id,
        step_idx=step_idx,
        step_type=step_type,
        tool_name=tool_name,
        result=result,
        persona_id=persona_id,
        runtime_mode_value=runtime_mode_value,
        scope_snapshot_id=scope_snapshot_id,
    )
    return result


async def _propose_plan(
    st: PersonaLiveStream,
    text: str,
    memory_context: list[str] | None = None,
    persona_state_hints: dict[str, str] | None = None,
    companion_context: dict[str, Any] | None = None,
    persona_exemplar_sections: list[tuple[str, str, int]] | None = None,
) -> dict:
    steps = []
    text_clean = str(text or "").strip()
    t = text_clean.lower()
    compact_state_hints = {
        str(k).strip().lower(): str(v).strip()
        for k, v in dict(persona_state_hints or {}).items()
        if str(k).strip() and str(v).strip()
    }
    if t.startswith("skill:"):
        payload = text_clean.split(":", 1)[1].strip()
        if payload:
            skill_name, _, skill_args = payload.partition(" ")
            steps.append(
                {
                    "idx": 0,
                    "step_type": "skill",
                    "tool": skill_name.strip().lower(),
                    "args": {"args": skill_args.strip()},
                    "description": f"Execute skill '{skill_name.strip()}'",
                    "why": "Input explicitly requested skill execution.",
                }
            )
            return {"steps": steps}
    if _persona_identity_query_requested(t) and compact_state_hints:
        state_answer = _build_persona_state_identity_answer(compact_state_hints)
        steps.append(
            {
                "idx": 0,
                "step_type": "final_answer",
                "tool": "summarize",
                "args": {"text": state_answer},
                "description": "Answer using persistent persona state docs",
                "why": "Identity/personality question with persistent persona state available.",
            }
        )
        return {"steps": steps}
    if "http" in t or "ingest" in t or "url" in t:
        steps.append(
            {
                "idx": 0,
                "step_type": "mcp_tool",
                "tool": "ingest_url",
                "args": {"url": text},
                "description": "Ingest the provided URL",
                "why": "Input looks like a URL or ingestion request.",
            }
        )
        steps.append(
            {
                "idx": 1,
                "step_type": "final_answer",
                "tool": "summarize",
                "args": {},
                "description": "Summarize the ingested content",
                "why": "User likely wants a concise summary after ingestion.",
            }
        )
    else:
        query_text = text
        compact_memories = [m.strip() for m in (memory_context or []) if str(m or "").strip()]
        compact_state_lines = _build_persona_state_hint_lines(compact_state_hints)
        companion_payload = dict(companion_context or {})
        companion_knowledge_lines = [
            str(line).strip()
            for line in companion_payload.get("knowledge_lines", [])
            if str(line or "").strip()
        ]
        companion_goal_lines = [
            str(line).strip()
            for line in companion_payload.get("goal_lines", [])
            if str(line or "").strip()
        ]
        companion_activity_lines = [
            str(line).strip()
            for line in companion_payload.get("activity_lines", [])
            if str(line or "").strip()
        ]
        if compact_state_lines:
            query_text = f"{query_text}\n\nPersistent persona state hints:\n" + "\n".join(compact_state_lines)
        if compact_memories:
            memory_lines = "\n".join(f"- {m}" for m in compact_memories[: _get_persona_memory_top_k()])
            query_text = f"{query_text}\n\nPersona memory hints:\n{memory_lines}"
        if companion_knowledge_lines:
            query_text = (
                f"{query_text}\n\nCompanion knowledge:\n"
                + "\n".join(companion_knowledge_lines)
            )
        if companion_goal_lines:
            query_text = (
                f"{query_text}\n\nActive companion goals:\n"
                + "\n".join(companion_goal_lines)
            )
        if companion_activity_lines:
            query_text = (
                f"{query_text}\n\nRecent explicit companion activity:\n"
                + "\n".join(companion_activity_lines)
            )
        applied_context_labels: list[str] = []
        if compact_state_lines:
            applied_context_labels.append("persistent persona state")
        if compact_memories:
            applied_context_labels.append("personalization memories")
        if companion_knowledge_lines or companion_goal_lines or companion_activity_lines:
            applied_context_labels.append("companion context")
        query_text = append_persona_exemplar_sections(query_text, persona_exemplar_sections)
        has_exemplar_guidance = any(
            str(content or "").strip()
            for _, content, _ in list(persona_exemplar_sections or [])
        )
        if has_exemplar_guidance:
            applied_context_labels.append("persona exemplar guidance")
        if applied_context_labels:
            why_text = (
                "Input appears to be a knowledge query with applied "
                f"{_join_applied_context_labels(applied_context_labels)}."
            )
        else:
            why_text = "Input appears to be a knowledge query."
        steps.append(
            {
                "idx": 0,
                "step_type": "rag_query",
                "tool": "rag_search",
                "args": {"query": query_text},
                "description": "Search your knowledge base",
                "why": why_text,
            }
        )
    return {"steps": steps}
