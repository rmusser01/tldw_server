"""The message loop of the Persona live WebSocket handler (TASK-13950.26 PR R).

Each ``_on_<frame>`` is one branch of the loop in ``api/v1/endpoints/persona.py:persona_stream``, lifted verbatim: it takes
the per-call state ``st`` first (``PersonaLiveStream`` binds them as methods) and returns ``True`` where the branch
broke out of the loop, ``False`` where it ran on to the next frame (a ``continue`` or the end of the branch). A name the
endpoint's tests patch is read as ``st.deps.<name>``, at call time, through the endpoint's deps proxy. Nothing here
imports ``api``, ``services``, ``fastapi`` or ``starlette``; the state module imports this one, and this one imports it
only for type checking.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Notes_Graph.semantic_publication import run_quiescent_operation
from tldw_Server_API.app.core.Persona import live_conversation
from tldw_Server_API.app.core.Persona.live_stream_helpers import (
    _DEFAULT_PERSONA_ID,
    _PERSONA_RUNTIME_MODES,
    _PERSONA_WAKE_BEHAVIORS,
    _PERSONA_WAKE_DEACTIVATION_REASONS,
    _bounded_client_message_id,
    _bounded_label,
    _decode_audio_chunk,
    _evaluate_step_policy,
    _get_session_preferences_with_activity_surface,
    _match_persona_wake_phrase,
    _normalize_persona_step_type,
    _normalize_voice_runtime_config,
    _normalize_ws_identifier,
    _persona_live_forward_delta,
    _send_voice_session_unavailable,
    _session_policy_rules_from_preferences,
)
from tldw_Server_API.app.core.Persona.live_stt import (
    normalize_persona_live_stt_audio as _normalize_persona_live_stt_audio,
)
from tldw_Server_API.app.core.Persona.live_stt import (
    persona_live_transcript_snapshot as _persona_live_transcript_snapshot,
)
from tldw_Server_API.app.core.Persona.live_voice_runtime import PersonaVoiceInputLimitError, persona_live_voice_registry
from tldw_Server_API.app.core.Persona.policy_evaluator import normalize_policy_rules
from tldw_Server_API.app.core.Persona.session_manager import PlanConfirmationError
from tldw_Server_API.app.core.Personalization.companion_activity import (
    record_persona_session_summarized,
    record_persona_tool_executed,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Persona.live_stream_state import PersonaLiveStream


async def _on_user_message(st: PersonaLiveStream) -> bool:
    st._start_persona_live_turn(msg=st.msg, text=st.msg.get("text") or st.msg.get("message") or "")
    return False


async def _on_voice_prepare_or_stop(st: PersonaLiveStream) -> bool:
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback="")
    client_message_id = _bounded_client_message_id(st.msg.get("client_message_id"))
    runtime_context = await asyncio.to_thread(
        chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session), st.persona_scope_db,
        session_id=session_id, user_id=st.authenticated_user_id,
    )
    if not session_id or not runtime_context.get("session_exists") or runtime_context.get("session_terminal"):
        await _send_voice_session_unavailable(
            st.stream, session_id=session_id, client_message_id=client_message_id,
        )
        return False
    if st.mtype == "voice_prepare" and (
        st.persona_voice_initialization_pending.is_set()
        or any(not task.done() for task in st.persona_voice_prepare_tasks)
        or any(
            getattr(runtime, "recognition_pending", False) is True
            for runtime in st.persona_retired_recognizers
        )
        or any(
            getattr(state.get("transcriber"), "recognition_pending", False) is True
            for state in st.persona_live_stt_state_by_session.values()
        )
    ):
        await st.stream.send_json({
            "event": "voice_readiness", "session_id": session_id,
            "client_message_id": client_message_id, "ready": False,
            "reason_code": "VOICE_PREPARATION_BUSY",
            "message": "A voice model is still loading, recognizing speech or cleaning up on this connection. Wait for it to finish, then retry voice.",
        })
        return False
    key = {"user_id": st.authenticated_user_id, "session_id": session_id, "connection_id": st.voice_connection_id}
    persona_live_voice_registry.clear(**key)
    st._cleanup_persona_live_stt_state(session_id)
    if st.mtype == "voice_stop":
        live_conversation.persona_live_turn_registry.cancel(user_id=st.authenticated_user_id, session_id=session_id)
        st.turn_locks.pop(session_id, None)
        st._cancel_persona_live_processing_notice(session_id)
        st.session_manager.clear_plans(session_id=session_id, user_id=st.connection_user_id)
        st._clear_persona_live_wake_state(session_id)
        await st._emit_notice(
            session_id=session_id, client_message_id=client_message_id,
            reason_code="VOICE_STOPPED", message="Voice recording and playback stopped.",
        )
        return False
    st._mark_live_control_stream_connected(session_id)
    preparation_token = persona_live_voice_registry.begin_preparation(**key)
    preparation = asyncio.create_task(st._prepare_persona_live_voice(
        session_id=session_id, client_message_id=client_message_id, token=preparation_token,
    ))
    st.persona_voice_prepare_tasks.add(preparation)
    preparation.add_done_callback(st.persona_voice_prepare_tasks.discard)
    return False


async def _on_voice_config(st: PersonaLiveStream) -> bool:
    original_session_id = st.msg.get("session_id")
    session_id = _normalize_ws_identifier(original_session_id, fallback="")
    if not session_id:
        await st._emit_notice(
            session_id=st.default_session_id,
            level="error",
            message="session_id is required",
            reason_code="SESSION_ID_REQUIRED",
        )
        return False
    if str(original_session_id or "").strip() != session_id:
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            message="Invalid session_id normalized to a safe identifier.",
            reason_code="SESSION_ID_NORMALIZED",
        )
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
        return False
    st.runtime_persona_id = str(runtime_context.get("persona_id") or _DEFAULT_PERSONA_ID).strip() or _DEFAULT_PERSONA_ID
    _ = st.session_manager.create(
        user_id=st.connection_user_id,
        persona_id=st.runtime_persona_id,
        resume_session_id=session_id,
    )
    st._mark_live_control_stream_connected(session_id)
    voice_runtime = _normalize_voice_runtime_config(st.msg)
    st.persona_live_voice_configs[session_id] = voice_runtime
    persona_live_voice_registry.clear(
        user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id,
    )
    st.session_manager.update_preferences(
        session_id=session_id,
        user_id=st.connection_user_id,
        preferences={"voice_runtime": voice_runtime},
    )
    await st._upsert_persona_live_session_summary_safe(
        session_id=session_id,
        voice_runtime=voice_runtime,
    )
    st._clear_persona_live_wake_state(session_id)
    st._cleanup_persona_live_stt_state(session_id)
    await st._emit_notice(
        session_id=session_id,
        level="info",
        message="Voice runtime updated for this live session.",
        reason_code="VOICE_CONFIG_UPDATED",
    )
    return False


async def _on_wake_activation(st: PersonaLiveStream) -> bool:
    original_session_id = st.msg.get("session_id")
    session_id = _normalize_ws_identifier(original_session_id, fallback="")
    if not session_id:
        await st._emit_notice(
            session_id=st.default_session_id,
            level="error",
            message="session_id is required",
            reason_code="SESSION_ID_REQUIRED",
        )
        return False
    matched_phrase = str(st.msg.get("matched_phrase") or "").strip()
    detector_kind = _bounded_label(
        st.msg.get("detector_kind"),
        allowed={"browser_transcript", "native_companion", "test"},
        fallback="browser_transcript",
    )
    saved_phrases = await st._get_saved_wake_phrases_for_session(session_id)
    runtime_preferences = st.session_manager.get_preferences(
        session_id=session_id,
        user_id=st.connection_user_id,
    )
    voice_runtime = runtime_preferences.get("voice_runtime")
    runtime_phrases = (
        list(voice_runtime.get("trigger_phrases") or [])
        if isinstance(voice_runtime, dict)
        else []
    )
    wake_behavior = _bounded_label(
        voice_runtime.get("wake_behavior")
        if isinstance(voice_runtime, dict)
        else None,
        allowed=_PERSONA_WAKE_BEHAVIORS,
        fallback="one_shot",
    )
    saved_match = _match_persona_wake_phrase(matched_phrase, saved_phrases)
    runtime_match = _match_persona_wake_phrase(matched_phrase, runtime_phrases)
    if not saved_match or not runtime_match:
        wake_rejection_reason = "phrase_not_configured"
        if not saved_match and runtime_match:
            wake_rejection_reason = "not_saved_in_profile"
        elif saved_match and not runtime_match:
            wake_rejection_reason = "missing_from_runtime_config"
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            reason_code="WAKE_ACTIVATION_REJECTED",
            message="Wake activation was rejected for this persona session.",
            wake_rejection_reason=wake_rejection_reason,
        )
        return False

    expires_at: float | None = None
    if wake_behavior in {"one_shot", "push_to_talk_after_wake"}:
        expires_at = time.monotonic() + st.deps._get_persona_wake_no_command_timeout_s()
    st.persona_live_wake_state_by_session[session_id] = {
        "wake_behavior": wake_behavior,
        "matched_phrase": saved_match,
        "detector_kind": detector_kind,
        "expires_at_monotonic": expires_at,
    }
    await st._emit_notice(
        session_id=session_id,
        level="info",
        reason_code="WAKE_ACTIVATION_ACCEPTED",
        message="Wake activation accepted for this live session.",
        wake_behavior=wake_behavior,
        detector_kind=detector_kind,
    )
    return False


async def _on_wake_deactivation(st: PersonaLiveStream) -> bool:
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback="")
    if not session_id:
        await st._emit_notice(
            session_id=st.default_session_id,
            level="error",
            message="session_id is required",
            reason_code="SESSION_ID_REQUIRED",
        )
        return False
    reason = _bounded_label(
        st.msg.get("reason"),
        allowed=_PERSONA_WAKE_DEACTIVATION_REASONS,
        fallback="disarmed",
    )
    st._clear_persona_live_wake_state(session_id)
    await st._emit_notice(
        session_id=session_id,
        level="info",
        reason_code="WAKE_DEACTIVATED",
        message="Wake activation cleared for this live session.",
        reason=reason,
    )
    return False


async def _on_voice_commit(st: PersonaLiveStream) -> bool:
    original_session_id = st.msg.get("session_id")
    client_message_id = _bounded_client_message_id(st.msg.get("client_message_id"))
    session_id = _normalize_ws_identifier(original_session_id, fallback="")
    if not session_id:
        await st._emit_notice(
            session_id=st.default_session_id,
            client_message_id=client_message_id,
            level="error",
            message="session_id is required",
            reason_code="SESSION_ID_REQUIRED",
        )
        return False
    runtime_context = await asyncio.to_thread(
        chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session), st.persona_scope_db,
        session_id=session_id,
        user_id=st.authenticated_user_id,
    )
    if bool(runtime_context.get("session_terminal", False)):
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="error",
            message="Persona session is stopped.",
            reason_code="SESSION_TERMINAL",
        )
        return False
    st._cancel_persona_live_processing_notice(session_id)
    if not persona_live_voice_registry.is_ready(
        user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id,
    ):
        await st._emit_notice(
            session_id=session_id, client_message_id=client_message_id,
            level="error", reason_code="VOICE_NOT_PREPARED",
            message="Start voice to prepare the selected speech services before sending speech.",
        )
        return False
    state = st.persona_live_stt_state_by_session.get(session_id) or {}
    if bool(state.get("current_utterance_committed")) and not st._current_persona_live_transcript(
        session_id
    ):
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="info",
            reason_code="VOICE_COMMIT_IGNORED_ALREADY_COMMITTED",
            message="This utterance was already committed.",
            commit_source=str(state.get("current_commit_source") or "vad_auto"),
            transcript=str(state.get("committed_transcript") or "").strip() or None,
        )
        return False
    transcript = str(st.msg.get("transcript") or st.msg.get("text") or "").strip()
    if not transcript:
        transcript = st._current_persona_live_transcript(session_id)
    if not transcript:
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="error",
            message="transcript is required",
            reason_code="TRANSCRIPT_REQUIRED",
        )
        return False
    await st._commit_persona_live_turn(
        session_id=session_id,
        transcript=transcript,
        commit_source="manual",
        source=str(st.msg.get("source") or "persona_live_voice").strip()
        or "persona_live_voice",
        client_message_id=st.msg.get("client_message_id"),
    )
    return False


async def _on_audio_chunk(st: PersonaLiveStream) -> bool:
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback=st.default_session_id)
    client_message_id = _bounded_client_message_id(st.msg.get("client_message_id"))
    if not persona_live_voice_registry.is_ready(
        user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id,
    ):
        await st._emit_notice(
            session_id=session_id, client_message_id=client_message_id,
            level="error", reason_code="VOICE_NOT_PREPARED",
            message="Start voice to prepare the selected speech services before recording.",
        )
        return False
    runtime_context = await asyncio.to_thread(
        chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
        st.persona_scope_db,
        session_id=session_id,
        user_id=st.authenticated_user_id,
    )
    if bool(runtime_context.get("session_terminal", False)):
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="error",
            message="Persona session is stopped.",
            reason_code="SESSION_TERMINAL",
        )
        return False
    st.runtime_persona_id = str(runtime_context.get("persona_id") or _DEFAULT_PERSONA_ID).strip() or _DEFAULT_PERSONA_ID
    st._mark_live_control_stream_connected(session_id)
    runtime_mode = _bounded_label(  # noqa: F841
        runtime_context.get("runtime_mode"),
        allowed=_PERSONA_RUNTIME_MODES,
        fallback="session_scoped",
    )
    runtime_scope_snapshot_id = str(runtime_context.get("scope_snapshot_id") or "").strip() or None  # noqa: F841
    audio_format = str(st.msg.get("audio_format") or "pcm16").strip().lower()
    if audio_format not in st.allowed_audio_formats:
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="error",
            reason_code="AUDIO_FORMAT_UNSUPPORTED",
            message=f"Unsupported audio_format '{audio_format}'",
        )
        return False

    try:
        audio_bytes = _decode_audio_chunk(
            str(st.msg.get("bytes_base64") or ""),
            max_decoded_bytes=st.audio_chunk_max_bytes,
        )
    except ValueError as exc:
        error_message = str(exc)
        reason_code = "AUDIO_CHUNK_INVALID"
        if (
            "exceeds max bytes" in error_message
            or "projected decoded size exceeds" in error_message
        ):
            reason_code = "AUDIO_CHUNK_TOO_LARGE"
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="error",
            message=error_message,
            reason_code=reason_code,
        )
        return False

    if len(audio_bytes) > st.audio_chunk_max_bytes:
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="error",
            reason_code="AUDIO_CHUNK_TOO_LARGE",
            message=f"Audio chunk exceeds max bytes ({len(audio_bytes)} > {st.audio_chunk_max_bytes})",
        )
        return False

    now_mono = time.monotonic()
    session_window = st.audio_rate_windows[session_id]
    while session_window and (now_mono - session_window[0]) >= 60.0:
        session_window.popleft()
    if len(session_window) >= st.audio_chunks_per_minute:
        await st._emit_notice(
            session_id=session_id,
            client_message_id=client_message_id,
            level="warning",
            reason_code="AUDIO_RATE_LIMITED",
            message=f"Audio chunk rate limit exceeded ({st.audio_chunks_per_minute}/minute)",
        )
        return False
    session_window.append(now_mono)

    timestamp_ms = int(time.time() * 1000)
    transcript_delta = ""
    auto_commit_triggered = False
    buffer_updated_from_snapshot = False
    transcript_snapshot_changed = False
    next_snapshot = ""
    stt_state = st.persona_live_stt_state_by_session.get(session_id)
    if stt_state is None:
        persona_live_voice_registry.clear(
            user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id,
        )
        await st._emit_notice(
            session_id=session_id, client_message_id=client_message_id,
            level="error", reason_code="VOICE_STT_UNAVAILABLE",
            message="Speech transcription stopped. Start voice again to prepare the runtime.",
        )
        return False
    if stt_state is not None:
        stt_state["client_message_id"] = client_message_id
        transcriber = stt_state.get("transcriber")
        turn_detector = stt_state.get("turn_detector")
        try:
            normalized_audio = _normalize_persona_live_stt_audio(
                audio_bytes,
                audio_format=audio_format,
            )
            normalized_audio = stt_state.pop("pending_audio", b"") + normalized_audio
            if turn_detector is None or not bool(getattr(turn_detector, "available", False)):
                await st._ensure_persona_live_manual_mode_notice(session_id, stt_state)
            previous_snapshot = str(
                st.voice_transcript_buffer_by_session.get(session_id) or ""
            ).strip()
            with logger.contextualize(
                persona_session_id=session_id, client_message_id=client_message_id,
            ):
                result = await transcriber.process_audio_chunk(normalized_audio)
            if isinstance(result, dict):
                next_snapshot = _persona_live_transcript_snapshot(
                    transcriber=transcriber,
                    result=result,
                )
            else:
                # No recognition update is not a rollback to the last final.
                next_snapshot = previous_snapshot
            next_snapshot = str(next_snapshot or "").strip()
            if next_snapshot and bool(stt_state.get("current_utterance_committed")):
                st._clear_persona_live_commit_state(stt_state)
            transcript_snapshot_changed = next_snapshot != previous_snapshot
            st.voice_transcript_buffer_by_session[session_id] = next_snapshot
            buffer_updated_from_snapshot = True
            transcript_delta = _persona_live_forward_delta(
                previous_snapshot,
                next_snapshot,
            )
            if turn_detector is not None and bool(getattr(turn_detector, "available", False)):
                if getattr(transcriber, "auto_commit_pending", False) is not True:
                    auto_commit_triggered = bool(turn_detector.observe(normalized_audio))
                if not bool(getattr(turn_detector, "available", False)):
                    stt_state["manual_mode_reason"] = str(
                        getattr(turn_detector, "unavailable_reason", "") or "vad_unavailable"
                    )
                    await st._ensure_persona_live_manual_mode_notice(session_id, stt_state)
                    auto_commit_triggered = False
            request_auto_commit = getattr(transcriber, "request_auto_commit", None)
            if callable(request_auto_commit):
                if auto_commit_triggered:
                    request_auto_commit()
                    stt_state.setdefault("auto_commit_client_message_id", client_message_id)
                auto_commit_triggered = transcriber.auto_commit_ready(result)
        except Exception as exc:
            logger.debug(
                "persona live STT processing failed for session {} (type={})",
                session_id,
                type(exc).__name__,
            )
            st._cleanup_persona_live_stt_state(session_id)
            persona_live_voice_registry.clear(
                user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id,
            )
            await st._emit_notice(
                session_id=session_id, client_message_id=client_message_id,
                level="error", reason_code="VOICE_STT_UNAVAILABLE",
                message=(str(exc) if isinstance(exc, PersonaVoiceInputLimitError) else
                         "Speech transcription failed. Check the selected speech model and start voice again."),
            )
            return False
    if transcript_snapshot_changed:
        transcript_seq = st.transcript_seq_by_session[session_id]
        st.transcript_seq_by_session[session_id] += 1
        if not buffer_updated_from_snapshot:
            existing_buffer = str(
                st.voice_transcript_buffer_by_session.get(session_id) or ""
            ).strip()
            st.voice_transcript_buffer_by_session[session_id] = (
                f"{existing_buffer} {transcript_delta}".strip()
                if existing_buffer
                else transcript_delta
            )
        await st.stream.send_json(
            {
                "event": "partial_transcript",
                "session_id": session_id,
                "client_message_id": client_message_id,
                "text_delta": transcript_delta,
                "transcript": next_snapshot,
                "audio_format": audio_format,
                "seq": transcript_seq,
                "timestamp_ms": timestamp_ms,
            }
        )

    if auto_commit_triggered:
        _ = await st._commit_persona_live_turn(
            session_id=session_id,
            transcript=st._current_persona_live_transcript(session_id),
            commit_source="vad_auto",
            source="persona_live_voice_auto",
            client_message_id=stt_state.get("auto_commit_client_message_id") or st.msg.get("client_message_id"),
        )
    return False


async def _on_confirm_plan(st: PersonaLiveStream) -> bool:
    if not await st._is_stream_auth_valid():
        await st._close_for_auth_revocation()
        return True
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback=st.default_session_id)
    plan_id = _normalize_ws_identifier(st.msg.get("plan_id"), fallback="")
    if not plan_id:
        await st._emit_notice(
            session_id=session_id,
            level="error",
            message="plan_id is required",
            reason_code="PLAN_ID_REQUIRED",
        )
        return False

    approved_steps_raw = st.msg.get("approved_steps", [])
    if not isinstance(approved_steps_raw, list):
        await st._emit_notice(
            session_id=session_id,
            level="error",
            message="approved_steps must be a list",
            reason_code="APPROVED_STEPS_INVALID",
        )
        return False
    approved_step_indices: list[int] = []
    for raw_idx in approved_steps_raw:
        try:
            approved_step_indices.append(int(raw_idx))
        except (TypeError, ValueError):
            continue
    if not approved_step_indices:
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            message="No valid approved steps",
            reason_code="APPROVED_STEPS_EMPTY",
        )
        return False
    max_tool_steps = st.deps._get_persona_max_tool_steps()
    approved_step_indices = sorted(set(approved_step_indices))[:max_tool_steps]

    # The session's preferences are read here and saved below in separate worker calls;
    # the lock keeps a turn's read-then-save from interleaving with this one (TASK-13896).
    async with st.preference_locks.setdefault(session_id, asyncio.Lock()):
        runtime_context = await asyncio.to_thread(
            chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
            st.persona_scope_db,
            session_id=session_id,
            user_id=st.authenticated_user_id,
        )
        reviewed_plan = st.session_manager.get_plan(session_id=session_id, plan_id=plan_id, user_id=st.connection_user_id)
        if reviewed_plan is not None and not await st._admit_persona_tool_session(session_id=session_id, context=runtime_context):
            return False
        try:
            pending_plan = st.session_manager.consume_plan_for_confirmation(
                session_id=session_id,
                plan_id=plan_id,
                user_id=st.connection_user_id,
                session_exists=bool(runtime_context.get("session_exists")),
                session_terminal=bool(runtime_context.get("session_terminal", False)),
            )
        except PlanConfirmationError as exc:
            await st._emit_notice(
                session_id=session_id,
                level="error",
                message=str(exc),
                reason_code=exc.reason_code,
            )
            return False

        st.runtime_persona_id = str(runtime_context.get("persona_id") or _DEFAULT_PERSONA_ID).strip() or _DEFAULT_PERSONA_ID
        runtime_mode = _bounded_label(
            runtime_context.get("runtime_mode"),
            allowed=_PERSONA_RUNTIME_MODES,
            fallback="session_scoped",
        )
        runtime_scope_snapshot_id = str(runtime_context.get("scope_snapshot_id") or "").strip() or None
        persona_policy_rules = normalize_policy_rules(runtime_context.get("policy_rules"))
        current_preferences, activity_surface = _get_session_preferences_with_activity_surface(
            session_manager=st.session_manager,
            session_id=session_id,
            user_id=st.connection_user_id,
            persisted_preferences=runtime_context.get("preferences"),
            persisted_activity_surface=runtime_context.get("activity_surface"),
        )
        if "session_policy_rules" in st.msg:
            session_policy_rules = normalize_policy_rules(st.msg.get("session_policy_rules"))
            with contextlib.suppress(Exception):
                st.session_manager.update_preferences(
                    session_id=session_id,
                    user_id=st.connection_user_id,
                    preferences={"session_policy_rules": session_policy_rules},
                )
            _ = await run_quiescent_operation(asyncio.to_thread(
                chacha_operation(independent=True)(st.deps._persist_persona_session_preferences),
                st.persona_scope_db,
                session_id=session_id,
                user_id=st.authenticated_user_id,
                base_preferences=runtime_context.get("persisted_preferences"),
                patch_preferences={"session_policy_rules": session_policy_rules},
            ))
        else:
            session_policy_rules = _session_policy_rules_from_preferences(current_preferences)

    executed_steps = 0
    for step in pending_plan.steps:
        if step.idx not in approved_step_indices:
            continue
        if not await st._admit_persona_tool_session(session_id=session_id, context=runtime_context):
            break
        step_type = _normalize_persona_step_type(step.step_type, tool_name=step.tool)
        step_policy = _evaluate_step_policy(
            step_type=step_type,
            tool_name=step.tool,
            args=step.args,
            persona_policy_rules=persona_policy_rules,
            session_policy_rules=session_policy_rules,
            session_scopes=st.session_scopes,
            allow_export=st.allow_export,
            allow_delete=st.allow_delete,
        )
        if not bool(step_policy.get("allow", False)):
            await st._emit_denied_tool_step(
                session_id=session_id,
                plan_id=plan_id,
                step_idx=step.idx,
                step_type=step_type,
                tool_name=step.tool,
                step_policy=step_policy,
                persona_id=st.runtime_persona_id,
                runtime_mode_value=runtime_mode,
                scope_snapshot_id=runtime_scope_snapshot_id,
            )
            executed_steps += 1
            continue

        if step_type == "final_answer":
            executed_steps += 1
            assistant_text = str(
                (step.args or {}).get("text")
                or step.description
                or "Final answer step executed."
            )
            _ = await asyncio.to_thread(
                record_persona_session_summarized,
                user_id=st.authenticated_user_id,
                session_id=session_id,
                persona_id=st.runtime_persona_id,
                plan_id=plan_id,
                step_idx=step.idx,
                runtime_mode=runtime_mode,
                scope_snapshot_id=runtime_scope_snapshot_id,
                summary_text=assistant_text,
                surface=activity_surface,
            )
            await st._record_turn(
                session_id=session_id,
                role="assistant",
                content=assistant_text,
                turn_type="assistant_delta",
                metadata={"source": "plan", "step_idx": step.idx, "step_type": step_type},
                persist_as_memory=True,
                persona_id_override=st.runtime_persona_id,
                runtime_mode_override=runtime_mode,
                scope_snapshot_id_override=runtime_scope_snapshot_id,
                memory_kind="summary",
            )
            await st._emit_assistant_delta(
                session_id=session_id,
                step_idx=step.idx,
                text_delta=assistant_text,
            )
            await st._emit_persona_live_tts_for_assistant_text(
                session_id=session_id,
                assistant_text=assistant_text,
            )
            continue

        executed_steps += 1
        result = await st._execute_persona_tool_step(
            session_id=session_id,
            plan_id=plan_id,
            step_idx=step.idx,
            step_type=step_type,
            tool_name=step.tool,
            step_args=step.args or {},
            step_policy=step_policy,
            why=step.why,
            description=step.description,
            persona_id=st.runtime_persona_id,
            runtime_mode_value=runtime_mode,
            scope_snapshot_id=runtime_scope_snapshot_id,
        )
        _ = await asyncio.to_thread(
            record_persona_tool_executed,
            user_id=st.authenticated_user_id,
            session_id=session_id,
            persona_id=st.runtime_persona_id,
            plan_id=plan_id,
            step_idx=step.idx,
            step_type=step_type,
            tool_name=step.tool,
            runtime_mode=runtime_mode,
            scope_snapshot_id=runtime_scope_snapshot_id,
            outcome=result,
            surface=activity_surface,
        )
    if executed_steps == 0:
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            message="No approved steps matched plan",
            reason_code="APPROVED_STEPS_NO_MATCH",
        )
    return False


async def _on_retry_tool_call(st: PersonaLiveStream) -> bool:
    if not await st._is_stream_auth_valid():
        await st._close_for_auth_revocation()
        return True
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback=st.default_session_id)
    plan_id = _normalize_ws_identifier(st.msg.get("plan_id"), fallback="")
    tool_name = str(st.msg.get("tool") or "").strip()
    if not tool_name:
        await st._emit_notice(
            session_id=session_id,
            level="error",
            message="tool is required",
            reason_code="TOOL_REQUIRED",
        )
        return False
    try:
        step_idx = int(st.msg.get("step_idx"))
    except (TypeError, ValueError):
        await st._emit_notice(
            session_id=session_id,
            level="error",
            message="step_idx must be an integer",
            reason_code="STEP_IDX_INVALID",
        )
        return False
    step_type = _normalize_persona_step_type(
        str(st.msg.get("step_type") or "mcp_tool"),
        tool_name=tool_name,
    )
    pending_retry = st._load_pending_retry_approvals(session_id).get(
        st._pending_retry_key(plan_id=plan_id, step_idx=step_idx, tool_name=tool_name))
    if pending_retry is None:
        await st._emit_notice(
            session_id=session_id,
            step_idx=step_idx,
            tool=tool_name,
            step_type=step_type,
            level="warning",
            message="No pending approval retry found for this tool step",
            reason_code="APPROVAL_RETRY_NOT_FOUND",
        )
        return False
    runtime_context = await asyncio.to_thread(
        chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
        st.persona_scope_db, session_id=session_id, user_id=st.authenticated_user_id,
    )
    if not await st._admit_persona_tool_session(session_id=session_id, context=runtime_context):
        return False
    st.runtime_persona_id = str(runtime_context.get("persona_id") or _DEFAULT_PERSONA_ID).strip() or _DEFAULT_PERSONA_ID
    runtime_mode = _bounded_label(runtime_context.get("runtime_mode"), allowed=_PERSONA_RUNTIME_MODES, fallback="session_scoped")
    runtime_scope_snapshot_id = str(runtime_context.get("scope_snapshot_id") or "").strip() or None
    try:
        pending_retry = st._consume_pending_retry_approval(
            session_id=session_id, plan_id=plan_id, step_idx=step_idx, tool_name=tool_name,
            session_exists=bool(runtime_context.get("session_exists")),
        )
    except PlanConfirmationError as exc:
        await st._emit_notice(session_id=session_id, level="error", reason_code=exc.reason_code, message=str(exc))
        return False
    if pending_retry is None:
        await st._emit_notice(
            session_id=session_id,
            step_idx=step_idx,
            tool=tool_name,
            step_type=step_type,
            level="warning",
            message="No pending approval retry found for this tool step",
            reason_code="APPROVAL_RETRY_NOT_FOUND",
        )
        return False
    plan_id = str(pending_retry.get("plan_id") or plan_id)
    step_idx = int(pending_retry.get("step_idx") or step_idx)
    tool_name = str(pending_retry.get("tool") or tool_name)
    step_type = _normalize_persona_step_type(
        pending_retry.get("step_type"),
        tool_name=tool_name,
    )
    step_args = pending_retry.get("args")
    if not isinstance(step_args, dict):
        step_args = {}
    why = str(pending_retry.get("why") or "").strip() or None
    description = str(pending_retry.get("description") or "").strip() or None

    persona_policy_rules = normalize_policy_rules(runtime_context.get("policy_rules"))
    current_preferences = st.session_manager.get_preferences(
        session_id=session_id,
        user_id=st.connection_user_id,
    )
    session_policy_rules = _session_policy_rules_from_preferences(current_preferences)
    step_policy = _evaluate_step_policy(
        step_type=step_type,
        tool_name=tool_name,
        args=step_args,
        persona_policy_rules=persona_policy_rules,
        session_policy_rules=session_policy_rules,
        session_scopes=st.session_scopes,
        allow_export=st.allow_export,
        allow_delete=st.allow_delete,
    )
    if not bool(step_policy.get("allow", False)):
        await st._emit_denied_tool_step(
            session_id=session_id,
            plan_id=plan_id,
            step_idx=step_idx,
            step_type=step_type,
            tool_name=tool_name,
            step_policy=step_policy,
            persona_id=st.runtime_persona_id,
            runtime_mode_value=runtime_mode,
            scope_snapshot_id=runtime_scope_snapshot_id,
        )
        return False

    await st._execute_persona_tool_step(
        session_id=session_id,
        plan_id=plan_id,
        step_idx=step_idx,
        step_type=step_type,
        tool_name=tool_name,
        step_args=step_args,
        step_policy=step_policy,
        why=why,
        description=description,
        persona_id=st.runtime_persona_id,
        runtime_mode_value=runtime_mode,
        scope_snapshot_id=runtime_scope_snapshot_id,
    )
    return False


async def _on_cancel(st: PersonaLiveStream) -> bool:
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback=st.default_session_id)
    reason = str(st.msg.get("reason") or "user_cancelled")
    live_conversation.persona_live_turn_registry.cancel(user_id=st.authenticated_user_id, session_id=session_id)
    # Retire the queue even if dispatched work delays cancellation.
    # A subsequent explicit send must not wait for that old owner.
    st.turn_locks.pop(session_id, None)
    persona_live_voice_registry.clear(user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id)
    st._cleanup_persona_live_stt_state(session_id)
    st._cancel_persona_live_processing_notice(session_id)
    cleared = st.session_manager.clear_plans(session_id=session_id, user_id=st.connection_user_id)
    await st._emit_notice(
        session_id=session_id,
        level="info",
        reason_code="PLAN_CANCELLED",
        message=f"Cancelled pending work ({cleared} plan(s) cleared): {reason}",
    )
    return False


async def _on_other_frame(st: PersonaLiveStream) -> bool:
    session_id = _normalize_ws_identifier(st.msg.get("session_id"), fallback=st.default_session_id)
    runtime_context = await asyncio.to_thread(
        chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
        st.persona_scope_db,
        session_id=session_id,
        user_id=st.authenticated_user_id,
    )
    st.runtime_persona_id = str(runtime_context.get("persona_id") or _DEFAULT_PERSONA_ID).strip() or _DEFAULT_PERSONA_ID
    runtime_mode = _bounded_label(
        runtime_context.get("runtime_mode"),
        allowed=_PERSONA_RUNTIME_MODES,
        fallback="session_scoped",
    )
    runtime_scope_snapshot_id = str(runtime_context.get("scope_snapshot_id") or "").strip() or None
    st.session_manager.create(user_id=st.connection_user_id, persona_id=st.runtime_persona_id,
                           resume_session_id=session_id, persisted=bool(runtime_context.get("session_exists")))
    assistant_text = "(scaffold)"
    await st._record_turn(
        session_id=session_id,
        role="assistant",
        content=assistant_text,
        turn_type="assistant_delta",
        metadata={"echo_type": str(st.mtype)},
        persist_as_memory=False,
        persona_id_override=st.runtime_persona_id,
        runtime_mode_override=runtime_mode,
        scope_snapshot_id_override=runtime_scope_snapshot_id,
    )
    await st._emit_assistant_delta(
        session_id=session_id,
        text_delta=assistant_text,
    )
    await st._emit_notice(
        session_id=session_id,
        level="info",
        reason_code="ECHO_EVENT",
        message=f"echo: {st.mtype}",
    )
    return False
