"""The live turn of the Persona live WebSocket handler (TASK-13950.26 PR Q).

Lifted whole and verbatim from the nested defs of ``api/v1/endpoints/persona.py:persona_stream``: each takes the
per-call state ``st`` first (``PersonaLiveStream`` binds them as methods). Everything private to one turn stays a local
of its function, because two turns can run at once on one connection. A name the endpoint's tests patch is read as
``st.deps.<name>``, at call time, through the endpoint's deps proxy. Nothing here imports ``api``, ``services``,
``fastapi`` or ``starlette``; the state module imports this one, and this one imports it only for type checking.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import TYPE_CHECKING, Any

from loguru import logger

import tldw_Server_API.app.core.Persona.memory_integration as _memory_integration
import tldw_Server_API.app.core.Personalization.companion_context as _companion_context
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Notes_Graph.semantic_publication import run_quiescent_operation
from tldw_Server_API.app.core.Persona import live_conversation
from tldw_Server_API.app.core.Persona.exemplar_turn_classifier import classify_persona_turn
from tldw_Server_API.app.core.Persona.live_stream_helpers import (
    _DEFAULT_PERSONA_ID,
    _PERSONA_RUNTIME_EXPLORER_DIAGNOSTICS_KEY,
    _PERSONA_RUNTIME_EXPLORER_SELECTED_KEY,
    _PERSONA_RUNTIME_MODES,
    _apply_persona_live_trigger_phrases,
    _bounded_client_message_id,
    _bounded_label,
    _build_stored_steps_with_policy,
    _coerce_bool,
    _get_persona_memory_top_k,
    _get_session_preferences_with_activity_surface,
    _increment_persona_metric,
    _load_persona_state_hints_for_runtime,
    _memory_mode_allows_personalization_retrieval,
    _normalize_ws_identifier,
    _persona_live_voice_commit_message,
    _persona_turn_client_message_id,
    _runtime_explorer_notice_message,
    _runtime_explorer_notice_reason_code,
    _runtime_safe_denial_plan,
    _session_policy_rules_from_preferences,
)
from tldw_Server_API.app.core.Persona.policy_evaluator import normalize_policy_rules

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Persona.live_stream_state import PersonaLiveStream


async def _commit_persona_live_turn(
    st: PersonaLiveStream,
    *,
    session_id: str,
    transcript: str,
    commit_source: str,
    source: str,
    client_message_id: Any = None,
) -> bool:
    state = st.persona_live_stt_state_by_session.get(session_id) or {}
    client_message_id = _bounded_client_message_id(client_message_id) or state.get("client_message_id")
    state["client_message_id"] = client_message_id
    if bool(state.get("current_utterance_committed")):
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="VOICE_COMMIT_IGNORED_ALREADY_COMMITTED",
            client_message_id=client_message_id,
            message="This utterance was already committed.",
            commit_source=str(state.get("current_commit_source") or commit_source),
            transcript=str(state.get("committed_transcript") or "").strip() or None,
        )
        return False

    voice_runtime = state.get("voice_runtime")
    trigger_phrases = (
        list(voice_runtime.get("trigger_phrases") or [])
        if isinstance(voice_runtime, dict)
        else []
    )
    wake_state = st._get_active_persona_live_wake_state(session_id)
    if wake_state:
        trigger_matched = True
        cleaned_transcript = str(transcript or "").strip()
    else:
        trigger_matched, cleaned_transcript = _apply_persona_live_trigger_phrases(
            transcript,
            trigger_phrases=trigger_phrases,
        )
    if not trigger_matched:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="VOICE_TRIGGER_NOT_HEARD",
            client_message_id=client_message_id,
            message="No trigger phrase was heard, so the transcript was ignored.",
        )
        st._reset_persona_live_active_turn(session_id, preserve_after_auto_commit=commit_source == "vad_auto")
        return False
    if not cleaned_transcript:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="VOICE_EMPTY_COMMAND_AFTER_TRIGGER",
            client_message_id=client_message_id,
            message="The trigger phrase was removed, but no spoken command remained.",
        )
        st._reset_persona_live_active_turn(session_id, preserve_after_auto_commit=commit_source == "vad_auto")
        return False

    state["current_utterance_committed"] = True
    state["current_commit_source"] = commit_source
    state["committed_transcript"] = cleaned_transcript
    # Write first, then notify: a client may close on the notice (TASK-13896).
    # One persona-id read serves both writes, so the notice waits on three worker calls, not four.
    # None (no handle, a failed read, or no persona id) skips both writes, as each helper did on dev,
    # without retrying the read.
    commit_persona_id = await st._resolve_persona_live_event_persona_id(session_id)
    if commit_persona_id:
        await st._record_persona_live_voice_event_safe(
            session_id=session_id,
            event_type="commit",
            commit_source=commit_source,
            persona_id=commit_persona_id,
        )
        await st._upsert_persona_live_session_summary_safe(
            session_id=session_id,
            voice_runtime=voice_runtime if isinstance(voice_runtime, dict) else None,
            commit_source=commit_source,
            persona_id=commit_persona_id,
        )
    await st._emit_notice(
        session_id=session_id,
        level="info",
        reason_code="VOICE_TURN_COMMITTED",
        client_message_id=client_message_id,
        message="Voice turn committed.",
        commit_source=commit_source,
        transcript=cleaned_transcript,
    )
    if wake_state and wake_state.get("wake_behavior") in {
        "one_shot",
        "push_to_talk_after_wake",
    }:
        st._clear_persona_live_wake_state(session_id)
    st._reset_persona_live_active_turn(session_id, preserve_after_auto_commit=commit_source == "vad_auto")
    st._start_persona_live_turn(
        msg=_persona_live_voice_commit_message(
            session_id=session_id,
            transcript=cleaned_transcript,
            source=source,
            commit_source=commit_source,
            client_message_id=client_message_id,
        ),
        text=cleaned_transcript,
        turn_type="voice_commit",
        source=source,
    )
    return True


async def _handle_persona_live_turn(
    st: PersonaLiveStream,
    *,
    msg: dict[str, Any],
    text: str,
    turn_type: str = "user_message",
    source: str = "ws",
) -> None:
    normalized_text = str(text or "").strip()
    original_session_id = msg.get("session_id")
    session_id = _normalize_ws_identifier(original_session_id, fallback=st.default_session_id)
    if str(original_session_id or "").strip() and str(original_session_id).strip() != session_id:
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            message="Invalid session_id normalized to a safe identifier.",
            reason_code="SESSION_ID_NORMALIZED",
        )
    forbidden_client_fields = [
        field_name
        for field_name in ("persona_scope", "allowed_tools", "persona_audit", "metadata")
        if field_name in msg
    ]
    if forbidden_client_fields:
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            message="Ignored unsupported client-controlled security fields.",
            reason_code="SECURITY_FIELDS_IGNORED",
            ignored_fields=forbidden_client_fields,
        )

    # Read-then-save of the session's preferences, atomic against confirm_plan's (TASK-13896).
    # Lock order: turn_lock, then this lock; nothing awaited under it takes another lock.
    async with st.preference_locks.setdefault(session_id, asyncio.Lock()):
        runtime_context = await asyncio.to_thread(
            chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
            st.persona_scope_db,
            session_id=session_id,
            user_id=st.authenticated_user_id,
        )
        if bool(runtime_context.get("session_terminal", False)):
            await st._emit_notice(
                session_id=session_id,
                level="error",
                message="Persona session is stopped.",
                reason_code="SESSION_TERMINAL",
            )
            return
        runtime_persona_id = str(runtime_context.get("persona_id") or _DEFAULT_PERSONA_ID).strip() or _DEFAULT_PERSONA_ID
        runtime_mode = _bounded_label(
            runtime_context.get("runtime_mode"),
            allowed=_PERSONA_RUNTIME_MODES,
            fallback="session_scoped",
        )
        runtime_scope_snapshot_id = str(runtime_context.get("scope_snapshot_id") or "").strip() or None
        persona_policy_rules = normalize_policy_rules(runtime_context.get("policy_rules"))
        session_exists = bool(runtime_context.get("session_exists", False))
        _increment_persona_metric(
            "persona_ws_runtime_mode_total",
            {"mode": runtime_mode, "session_exists": "true" if session_exists else "false"},
        )
        _ = st.session_manager.create(
            user_id=st.connection_user_id,
            persona_id=runtime_persona_id,
            resume_session_id=session_id,
            persisted=session_exists,
        )
        st._mark_live_control_stream_connected(session_id)
        existing_preferences, activity_surface = _get_session_preferences_with_activity_surface(
            session_manager=st.session_manager,
            session_id=session_id,
            user_id=st.connection_user_id,
            persisted_preferences=runtime_context.get("preferences"),
            persisted_activity_surface=runtime_context.get("activity_surface"),
        )
        configured_top_k = _get_persona_memory_top_k()
        default_use_memory = _coerce_bool(
            existing_preferences.get("use_memory_context"),
            default=True,
        )
        requested_use_memory_context = _coerce_bool(
            msg.get("use_memory_context"),
            default=default_use_memory,
        )
        use_memory_context = requested_use_memory_context
        default_use_companion_context = _coerce_bool(
            existing_preferences.get("use_companion_context"),
            default=True,
        )
        requested_use_companion_context = _coerce_bool(
            msg.get("use_companion_context"),
            default=default_use_companion_context,
        )
        use_companion_context = requested_use_companion_context
        runtime_persona_state_context_default = _coerce_bool(
            runtime_context.get("persona_state_context_default"),
            default=True,
        )
        default_use_persona_state_context = _coerce_bool(
            existing_preferences.get("use_persona_state_context"),
            default=runtime_persona_state_context_default,
        )
        requested_use_persona_state_context = _coerce_bool(
            msg.get("use_persona_state_context"),
            default=default_use_persona_state_context,
        )
        state_context_override = "use_persona_state_context" in msg
        use_persona_state_context = requested_use_persona_state_context
        memory_allowed_by_mode = _memory_mode_allows_personalization_retrieval(
            runtime_mode,
            session_exists=session_exists,
        )
        if not memory_allowed_by_mode:
            use_memory_context = False
        state_context_allowed_by_mode = runtime_mode == "persistent_scoped"
        if not state_context_allowed_by_mode:
            use_persona_state_context = False
        pref_top_k_raw = existing_preferences.get("memory_top_k", configured_top_k)
        try:
            pref_top_k = int(pref_top_k_raw)
        except (TypeError, ValueError):
            pref_top_k = configured_top_k
        requested_top_k_raw = msg.get("memory_top_k", pref_top_k)
        try:
            memory_top_k = int(requested_top_k_raw)
        except (TypeError, ValueError):
            memory_top_k = pref_top_k
        memory_top_k = max(1, min(memory_top_k, configured_top_k))
        if "session_policy_rules" in msg:
            session_policy_rules = normalize_policy_rules(msg.get("session_policy_rules"))
        else:
            session_policy_rules = _session_policy_rules_from_preferences(existing_preferences)
        preferences_patch: dict[str, Any] = {
            "use_memory_context": use_memory_context,
            "use_companion_context": use_companion_context,
            "use_persona_state_context": use_persona_state_context,
            "memory_top_k": memory_top_k,
        }
        if "session_policy_rules" in msg:
            preferences_patch["session_policy_rules"] = session_policy_rules
        with contextlib.suppress(Exception):
            st.session_manager.update_preferences(
                session_id=session_id,
                user_id=st.connection_user_id,
                preferences=preferences_patch,
            )
        with contextlib.suppress(Exception):
            st.session_manager.update_preferences(
                session_id=session_id,
                user_id=st.connection_user_id,
                preferences={
                    "last_input_source": source,
                    "last_turn_type": turn_type,
                },
            )
        _ = await run_quiescent_operation(asyncio.to_thread(
            chacha_operation(independent=True)(st.deps._persist_persona_session_preferences),
            st.persona_scope_db,
            session_id=session_id,
            user_id=st.authenticated_user_id,
            base_preferences=runtime_context.get("persisted_preferences"),
            patch_preferences=preferences_patch,
        ))
    persona_turn_classifier = classify_persona_turn(normalized_text)
    persona_exemplar_context = await st.deps.resolve_persona_exemplar_runtime_context(
        persona_scope_db=st.persona_scope_db,
        user_id=st.authenticated_user_id,
        persona_id=runtime_persona_id,
        classifier=persona_turn_classifier,
        current_turn_text=normalized_text,
        lookup_limit=50,
    )
    persona_exemplar_assembly = persona_exemplar_context.assembly
    persona_exemplar_selection = persona_exemplar_context.selection_metadata
    client_message_id = _bounded_client_message_id(msg.get("client_message_id"))
    turn_metadata = {
        "source": source,
        "use_memory_context": use_memory_context,
        "use_companion_context": use_companion_context,
        "use_persona_state_context": use_persona_state_context,
        "memory_top_k": memory_top_k,
        "session_policy_rule_count": len(session_policy_rules),
        "runtime_mode": runtime_mode,
        "session_exists": session_exists,
        "persona_exemplar_selection": persona_exemplar_selection,
    }
    if client_message_id:
        turn_metadata["client_message_id"] = client_message_id
    user_turn = await st._record_turn(
        session_id=session_id,
        role="user",
        content=normalized_text,
        turn_type=turn_type,
        metadata=turn_metadata,
        persist_as_memory=False,
        persona_id_override=runtime_persona_id,
        runtime_mode_override=runtime_mode,
        scope_snapshot_id_override=runtime_scope_snapshot_id,
    )
    memory_context: list[str] = []
    if use_memory_context and memory_allowed_by_mode:
        memories = _memory_integration.retrieve_top_memories(
            user_id=st.authenticated_user_id,
            query_text=normalized_text,
            top_k=memory_top_k,
            persona_id=runtime_persona_id,
            runtime_mode=runtime_mode,
            scope_snapshot_id=runtime_scope_snapshot_id,
            session_id=session_id,
        )
        memory_context = [m.content for m in memories]
    companion_context: dict[str, Any] = {
        "knowledge_lines": [],
        "activity_lines": [],
        "card_count": 0,
        "activity_count": 0,
    }
    if use_companion_context:
        companion_context = await asyncio.to_thread(
            _companion_context.load_companion_context,
            user_id=st.authenticated_user_id,
            query=normalized_text,
        )
    persona_state_hints: dict[str, str] = {}
    if use_persona_state_context and state_context_allowed_by_mode:
        persona_state_hints = await asyncio.to_thread(
            chacha_operation(independent=True)(_load_persona_state_hints_for_runtime),
            st.persona_scope_db,
            user_id=st.authenticated_user_id,
            persona_id=runtime_persona_id,
            runtime_mode=runtime_mode,
        )
    persona_state_fields = sorted(persona_state_hints.keys())
    memory_usage = {
        "enabled": use_memory_context,
        "requested_enabled": requested_use_memory_context,
        "requested_top_k": memory_top_k,
        "applied_count": len(memory_context),
        "runtime_mode": runtime_mode,
        "persona_state_enabled": use_persona_state_context,
        "persona_state_requested_enabled": requested_use_persona_state_context,
        "persona_state_profile_default": runtime_persona_state_context_default,
        "persona_state_mode_allowed": state_context_allowed_by_mode,
        "persona_state_applied_count": len(persona_state_fields),
        "persona_state_fields": persona_state_fields,
    }
    companion_usage = {
        "enabled": use_companion_context,
        "requested_enabled": requested_use_companion_context,
        "mode": str(companion_context.get("mode") or "recent_fallback"),
        "applied_card_count": int(companion_context.get("card_count", 0) or 0),
        "applied_goal_count": int(companion_context.get("goal_count", 0) or 0),
        "applied_activity_count": int(companion_context.get("activity_count", 0) or 0),
    }
    if use_memory_context and memory_context:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="MEMORY_CONTEXT_APPLIED",
            message=f"Applied {len(memory_context)} personalization memories",
        )
    elif requested_use_memory_context and not memory_allowed_by_mode:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="MEMORY_CONTEXT_MODE_DISABLED",
            message="Memory context is disabled for session_scoped personas.",
        )
    elif not use_memory_context:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="MEMORY_CONTEXT_DISABLED",
            message="Memory context disabled for this message",
        )
    if use_companion_context and (
        companion_usage["applied_card_count"]
        or companion_usage["applied_goal_count"]
        or companion_usage["applied_activity_count"]
    ):
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="COMPANION_CONTEXT_APPLIED",
            message=(
                "Applied companion context from "
                f"{companion_usage['applied_card_count']} knowledge cards and "
                f"{companion_usage['applied_goal_count']} goals and "
                f"{companion_usage['applied_activity_count']} recent activities"
            ),
        )
    elif not use_companion_context:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="COMPANION_CONTEXT_DISABLED",
            message="Companion context disabled for this message",
        )
    if persona_state_fields:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="PERSONA_STATE_HINTS_APPLIED",
            message=f"Applied {len(persona_state_fields)} persona state docs",
        )
    elif state_context_override and requested_use_persona_state_context and not state_context_allowed_by_mode:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="PERSONA_STATE_MODE_DISABLED",
            message="Persona state context is disabled for session_scoped personas.",
        )
    elif state_context_override and not use_persona_state_context:
        await st._emit_notice(
            session_id=session_id,
            level="info",
            reason_code="PERSONA_STATE_DISABLED",
            message="Persona state context disabled for this message",
        )
    if session_exists and not live_conversation.requires_tool_plan(normalized_text):
        try:
            answer = await live_conversation.complete_persona_turn(
                profile_store=st.persona_scope_db, persona_id=runtime_persona_id,
                user_id=st.authenticated_user_id, app=st.ws.app, headers=st.conversation_headers,
                client=tuple(st.ws.client) if st.ws.client else None,
                turns=st.session_manager.list_turns(
                    session_id=session_id, user_id=st.connection_user_id, limit=24,
                ),
                context_sections=[
                    memory_context, persona_state_hints.values(),
                    companion_context.get("knowledge_lines") or [],
                    companion_context.get("activity_lines") or [],
                    [section[1] for section in persona_exemplar_assembly.sections],
                ],
            )
        except live_conversation.PersonaConversationError as exc:
            await st._emit_notice(
                session_id=session_id, level="error", reason_code="CONVERSATION_UNAVAILABLE",
                message=str(exc),
            )
            return
        if answer is None:
            await st._emit_notice(
                session_id=session_id, level="error", reason_code="SESSION_UNAVAILABLE",
                message="This Persona profile is unavailable. Select an active Persona and retry.",
            )
            return
        st._ensure_current_turn(session_id)
        current_context = await asyncio.to_thread(
            chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session), st.persona_scope_db,
            session_id=session_id, user_id=st.authenticated_user_id,
        )
        if not current_context.get("session_exists") or current_context.get("session_terminal"):
            return
        await st._record_turn(
            session_id=session_id, role="assistant", content=answer, turn_type="assistant_reply",
            metadata={"client_message_id": client_message_id, "source": source},
            persona_id_override=runtime_persona_id, runtime_mode_override=runtime_mode,
            scope_snapshot_id_override=runtime_scope_snapshot_id,
            parent_turn_id=user_turn["turn_id"],
        )
        await st._emit_assistant_delta(session_id=session_id, text_delta=answer, done=True)
        await st._emit_persona_live_tts_for_assistant_text(session_id=session_id, assistant_text=answer)
        return
    plan = await st._propose_plan(
        normalized_text,
        memory_context=memory_context,
        persona_state_hints=persona_state_hints,
        companion_context=companion_context,
        persona_exemplar_sections=persona_exemplar_assembly.sections,
    )
    plan = await asyncio.to_thread(
        st.deps._apply_persona_runtime_explorer_to_plan,
        base_plan=plan,
        user_message=normalized_text,
        session_id=session_id,
        persona_id=runtime_persona_id,
        runtime_mode=runtime_mode,
        memory_context=memory_context,
        persona_state_fields=persona_state_fields,
        companion_usage=companion_usage,
        persona_exemplar_selection=persona_exemplar_selection,
        runtime_explorer_provider=st.runtime_explorer_provider,
        include_diagnostics=True,
    )
    st._ensure_current_turn(session_id)
    runtime_explorer_diagnostics = plan.pop(_PERSONA_RUNTIME_EXPLORER_DIAGNOSTICS_KEY, None)
    runtime_explorer_selected_plan = bool(plan.pop(_PERSONA_RUNTIME_EXPLORER_SELECTED_KEY, False))
    if isinstance(runtime_explorer_diagnostics, dict):
        runtime_notice_reason = _runtime_explorer_notice_reason_code(runtime_explorer_diagnostics)
        if runtime_notice_reason:
            await st._emit_notice(
                session_id=session_id,
                level="warning",
                message=_runtime_explorer_notice_message(runtime_explorer_diagnostics),
                reason_code=runtime_notice_reason,
                runtime_explorer=runtime_explorer_diagnostics,
            )
    plan_id = uuid.uuid4().hex
    max_tool_steps = st.deps._get_persona_max_tool_steps()
    proposed_steps = list(plan.get("steps", []))
    if len(proposed_steps) > max_tool_steps:
        proposed_steps = proposed_steps[:max_tool_steps]
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            message=f"Plan truncated to max_tool_steps={max_tool_steps}",
            reason_code="PLAN_TRUNCATED",
        )
    try:
        pending_plan = st.session_manager.put_plan(
            session_id=session_id,
            user_id=st.connection_user_id,
            persona_id=runtime_persona_id,
            plan_id=plan_id,
            steps=proposed_steps,
            requires_persisted_session=session_exists,
        )
    except ValueError as exc:
        st._cancel_persona_live_processing_notice(session_id)
        await st._emit_notice(
            session_id=session_id,
            level="error",
            message=str(exc),
            reason_code="PLAN_INVALID",
        )
        return

    async def _rewrite_runtime_policy_denial_to_safe_plan() -> list[dict[str, Any]] | None:
        nonlocal pending_plan
        safe_plan = _runtime_safe_denial_plan(st.deps._get_persona_runtime_explorer_config().safe_denial_text)
        try:
            pending_plan = st.session_manager.put_plan(
                session_id=session_id,
                user_id=st.connection_user_id,
                persona_id=runtime_persona_id,
                plan_id=plan_id,
                steps=list(safe_plan.get("steps", [])),
                requires_persisted_session=pending_plan.requires_persisted_session,
            )
        except ValueError as exc:
            st._cancel_persona_live_processing_notice(session_id)
            await st._emit_notice(
                session_id=session_id,
                level="error",
                message=str(exc),
                reason_code="PLAN_INVALID",
            )
            return None
        rewritten_steps, _has_safe_denial_policy_denial = _build_stored_steps_with_policy(
            pending_plan.steps, persona_policy_rules=persona_policy_rules,
            session_policy_rules=session_policy_rules, session_scopes=st.session_scopes,
            allow_export=st.allow_export, allow_delete=st.allow_delete,
        )
        return rewritten_steps

    stored_steps, has_policy_denial = _build_stored_steps_with_policy(
            pending_plan.steps, persona_policy_rules=persona_policy_rules,
            session_policy_rules=session_policy_rules, session_scopes=st.session_scopes,
            allow_export=st.allow_export, allow_delete=st.allow_delete,
        )
    if runtime_explorer_selected_plan and has_policy_denial:
        rewritten_steps = await _rewrite_runtime_policy_denial_to_safe_plan()
        if rewritten_steps is None:
            return
        stored_steps = rewritten_steps
    await st._emit_tool_plan(
        session_id=session_id,
        plan_id=plan_id,
        steps=stored_steps,
        memory=memory_usage,
        companion=companion_usage,
        persona_id_value=runtime_persona_id,
    )


def _start_persona_live_turn(st: PersonaLiveStream, *, msg: dict[str, Any], text: str,
                             turn_type: str = "user_message", source: str = "ws") -> None:
    session_id = _normalize_ws_identifier(msg.get("session_id"), fallback=st.default_session_id)
    turn_lock = st.turn_locks.setdefault(session_id, asyncio.Lock())

    async def run_owned_turn() -> None:
        correlation = _persona_turn_client_message_id.set(_bounded_client_message_id(msg.get("client_message_id")))
        task = asyncio.current_task()
        try:
            async with turn_lock:
                st._ensure_current_turn(session_id)
                st._cancel_persona_live_processing_notice(session_id)
                if turn_type == "voice_commit":
                    st._schedule_persona_live_processing_notice(session_id)
                await st._handle_persona_live_turn(msg=msg, text=text, turn_type=turn_type, source=source)
        except asyncio.CancelledError:
            # The retired owner needs a terminal signal even when a
            # different connection stopped the session. It grants no action.
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await st.active_stream.send_json({
                    "event": "notice", "session_id": session_id,
                    "client_message_id": _bounded_client_message_id(msg.get("client_message_id")),
                    "reason_code": "TURN_CANCELLED", "level": "info",
                    "message": "This turn was cancelled.",
                })
            raise
        except Exception as exc:
            # Provider exceptions may contain credentials or prompt text.
            # Log safe correlation and type, not exception values/locals.
            logger.bind(
                reason_code="USER_TURN_FAILED", session_id=session_id,
                client_message_id=_bounded_client_message_id(msg.get("client_message_id")),
                error_type=type(exc).__name__,
            ).error("Persona owned turn failed")
            # This task boundary reports a terminal notice and releases its
            # owner; propagation would leave an unobserved task exception.
            with contextlib.suppress(Exception):
                await st._emit_notice(session_id=session_id, level="error", reason_code="USER_TURN_FAILED",
                                   message="The Persona turn could not be completed. Retry or check server settings.")
        finally:
            _persona_turn_client_message_id.reset(correlation)
            if task is not None:
                live_conversation.persona_live_turn_registry.release(
                    user_id=st.authenticated_user_id, session_id=session_id, task=task,
                )

    task = asyncio.create_task(run_owned_turn())
    st.owned_turn_tasks[task] = session_id
    task.add_done_callback(st.owned_turn_tasks.pop)
    task.add_done_callback(lambda completed: live_conversation.persona_live_turn_registry.release(
        user_id=st.authenticated_user_id, session_id=session_id, task=completed,
    ))
    live_conversation.persona_live_turn_registry.register(user_id=st.authenticated_user_id, session_id=session_id, task=task)
