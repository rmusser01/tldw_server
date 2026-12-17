"""Records and voice runtime of the Persona live WebSocket handler (TASK-13950.26 PR O).

Lifted from the nested defs of ``api/v1/endpoints/persona.py:persona_stream``: each takes the per-call state ``st`` first
(``PersonaLiveStream`` binds them as methods). A name the endpoint's tests patch is read as ``st.deps.<name>``, call
time, through the endpoint's deps proxy. Nothing here imports ``api``, ``services``, ``fastapi`` or ``starlette``; the
state module imports this one, and this one imports it only for type checking.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

from loguru import logger

import tldw_Server_API.app.core.Persona.memory_integration as _memory_integration
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError
from tldw_Server_API.app.core.Notes_Graph.semantic_publication import run_quiescent_operation
from tldw_Server_API.app.core.Persona.live_control import persona_live_stream_registry
from tldw_Server_API.app.core.Persona.live_stream_helpers import (
    _chunk_persona_audio_bytes,
    _coerce_bool,
    _persona_live_session_summary_snapshot,
    _persona_turn_client_message_id,
    _send_persona_live_audio_pair,
)
from tldw_Server_API.app.core.Persona.live_voice_runtime import persona_live_voice_registry
from tldw_Server_API.app.core.VoiceAssistant import record_persona_live_voice_event

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Persona.live_stream_state import PersonaLiveStream


async def _touch_live_session(st: PersonaLiveStream, session_id: str) -> None:
    """Retire idle and least recently used links before dispatching an admitted frame."""
    now = time.monotonic()
    active = st.active_sessions
    while active:
        oldest = next(iter(active))
        expired = now - active[oldest] >= st.session_manager.session_ttl_seconds
        if not expired and (session_id in active or len(active) < st.session_manager.max_sessions_per_user):
            break
        await st._retire_live_session(oldest)
    active.pop(session_id, None)
    active[session_id] = now


async def _retire_live_session(st: PersonaLiveStream, session_id: str) -> None:
    """Release only this connection's resources, never another socket's turn or readiness."""
    if st.active_sessions.pop(session_id, None) is None:
        return
    if session_id in st.observed_live_control_session_ids:
        st.observed_live_control_session_ids.remove(session_id)
        key = {"user_id": st.authenticated_user_id, "session_id": session_id, "connection_id": st.voice_connection_id}
        persona_live_voice_registry.clear(**key)
        persona_live_stream_registry.mark_disconnected(**key)
    turns = [task for task, sid in st.owned_turn_tasks.items() if sid == session_id]
    for task in turns:
        task.cancel()
    try:
        if turns:
            await asyncio.gather(*turns, return_exceptions=True)
    finally:
        # Disconnect can cancel this stop while turns drain. The link has
        # already left active_sessions, so teardown cannot revisit it.
        st._cleanup_persona_live_stt_state(session_id)
        st._clear_persona_live_wake_state(session_id)
        for mapping in (
            st.persona_live_voice_configs, st.audio_rate_windows, st.transcript_seq_by_session,
            st.tts_seq_by_session, st.tts_in_flight_by_session, st.ws_event_seq_by_session,
            st.turn_locks, st.preference_locks,
        ):
            mapping.pop(session_id, None)
        if session_id in st.persona_live_summary_sessions_seen:
            await st._upsert_persona_live_session_summary_safe(session_id=session_id, voice_runtime=None, finalize=True)
            st.persona_live_summary_sessions_seen.discard(session_id)


def _mark_live_control_stream_connected(st: PersonaLiveStream, session_id: str) -> None:
    sid = str(session_id or "").strip()
    if not sid:
        return
    if sid in st.observed_live_control_session_ids:
        return
    st.observed_live_control_session_ids.add(sid)
    loop = asyncio.get_running_loop()

    async def notify_stopped() -> None:
        if sid not in st.observed_live_control_session_ids:
            return
        await st._retire_live_session(sid)
        with contextlib.suppress(Exception):
            await st.stream.send_json({"event": "notice", "session_id": sid,
                                    "reason_code": "SESSION_TERMINAL", "level": "info",
                                    "message": "Persona session stopped."})

    def schedule_stop() -> None:
        task = asyncio.create_task(notify_stopped())
        st.owned_control_tasks.add(task)
        task.add_done_callback(st.owned_control_tasks.discard)

    persona_live_stream_registry.mark_connected(
        user_id=st.authenticated_user_id,
        session_id=sid,
        connection_id=st.voice_connection_id,
        on_stop=lambda: loop.call_soon_threadsafe(schedule_stop),
    )


async def _record_turn(
    st: PersonaLiveStream,
    *,
    session_id: str,
    role: str,
    content: str,
    turn_type: str,
    metadata: dict[str, Any] | None = None,
    persist_as_memory: bool = False,
    persist_personalization: bool = True,
    persona_id_override: str | None = None,
    runtime_mode_override: str | None = None,
    scope_snapshot_id_override: str | None = None,
    memory_kind: str | None = None,
    parent_turn_id: str | None = None,
) -> dict[str, Any]:
    st._ensure_current_turn(session_id)
    effective_persona_id = str(persona_id_override or st.persona_id or "").strip() or st.persona_id
    effective_runtime_mode = str(runtime_mode_override or "session_scoped").strip().lower()
    effective_scope_snapshot_id = str(scope_snapshot_id_override or "").strip() or None
    should_store_memory = bool(
        persist_as_memory
        and effective_runtime_mode == "persistent_scoped"
        and str(memory_kind or "").strip().lower() == "summary"
    )
    prepared = st.session_manager.prepare_turn(
        role=role,
        content=content,
        turn_type=turn_type,
        metadata=metadata,
    )
    runtime_session = st.session_manager.get(session_id)
    allow_unpersisted = bool(
        runtime_session is not None and not runtime_session.persisted and turn_type != "assistant_reply"
    )
    snapshot = await run_quiescent_operation(
        asyncio.to_thread(
            chacha_operation(independent=True)(st.persona_scope_db.persona_transcript_store.append_persona_transcript_turn),
            session_id=session_id,
            user_id=st.connection_user_id,
            persona_id=effective_persona_id,
            turn=prepared,
            parent_turn_id=parent_turn_id,
            allow_unpersisted=allow_unpersisted,
        )
    )
    st._ensure_current_turn(session_id)
    if snapshot is None:
        prepared = st.session_manager.append_turn(
            session_id=session_id,
            user_id=st.connection_user_id,
            persona_id=effective_persona_id,
            role=role,
            content=content,
            turn_type=turn_type,
            metadata=metadata,
            ephemeral_only=True,
        )
    else:
        for retired in snapshot.pop("invalidations", []):
            st.session_manager.publish_transcript(user_id=st.connection_user_id, snapshot=retired)
        if not st.session_manager.publish_transcript(
            user_id=st.connection_user_id, snapshot=snapshot, touch=True, expected_turn=prepared
        ):
            raise ConflictError("Persona runtime retired before transcript publication.")
    if persist_personalization:
        _ = await asyncio.to_thread(
            _memory_integration.persist_persona_turn,
            user_id=st.authenticated_user_id,
            session_id=session_id,
            persona_id=effective_persona_id,
            role=role,
            content=content,
            turn_type=turn_type,
            metadata=metadata,
            store_as_memory=should_store_memory,
            runtime_mode=effective_runtime_mode,
            scope_snapshot_id=effective_scope_snapshot_id,
        )
    return prepared


async def _emit_persona_live_tts_for_assistant_text(
    st: PersonaLiveStream,
    *,
    session_id: str,
    assistant_text: str,
) -> None:
    voice_key = {"user_id": st.authenticated_user_id, "session_id": session_id, "connection_id": st.voice_connection_id}
    if not persona_live_voice_registry.is_ready(**voice_key):
        return
    preferences = st.session_manager.get_preferences(
        session_id=session_id,
        user_id=st.connection_user_id,
    )
    if str(preferences.get("last_turn_type") or "").strip().lower() != "voice_commit":
        return
    state = st.persona_live_stt_state_by_session.get(session_id) or {}
    voice_runtime = state.get("voice_runtime")
    voice_turn_id = _persona_turn_client_message_id.get() or state.get("client_message_id")
    if not isinstance(voice_runtime, dict):
        return
    if bool(voice_runtime.get("text_only_due_to_tts_failure")):
        return

    provider = str(voice_runtime.get("tts_provider") or "").strip().lower()
    voice = str(voice_runtime.get("tts_voice") or "").strip() or None
    if not provider or provider == "browser":
        return

    try:
        audio_bytes, audio_format = await st.deps._generate_persona_live_tts_audio(
            assistant_text,
            provider=provider,
            model=voice_runtime.get("tts_model"),
            voice=voice,
            user_id=int(st.authenticated_user_id),
            auth_request=st.ws,
            response_format="mp3",
        )
        if not audio_bytes:
            raise RuntimeError("TTS returned no audio")
    except Exception as exc:
        updated_voice_runtime = dict(voice_runtime)
        updated_voice_runtime["text_only_due_to_tts_failure"] = True
        state["voice_runtime"] = updated_voice_runtime
        persona_live_voice_registry.clear(
            user_id=st.authenticated_user_id, session_id=session_id, connection_id=st.voice_connection_id,
        )
        with contextlib.suppress(Exception):
            st.session_manager.update_preferences(
                session_id=session_id,
                user_id=st.connection_user_id,
                preferences={"voice_runtime": updated_voice_runtime},
            )
        logger.debug("Persona Live TTS unavailable; error_type={}", type(exc).__name__)
        st._mark_persona_live_processing_progress(session_id)
        await st._upsert_persona_live_session_summary_safe(
            session_id=session_id,
            voice_runtime=updated_voice_runtime,
            text_only_tts_increment=1,
        )
        await st._emit_notice(
            session_id=session_id,
            level="warning",
            reason_code="TTS_UNAVAILABLE_TEXT_ONLY",
            client_message_id=voice_turn_id,
            message="Live TTS unavailable for this session. Continuing in text-only mode.",
        )
        return

    tts_chunks = _chunk_persona_audio_bytes(
        audio_bytes,
        chunk_size_bytes=st.tts_chunk_size_bytes,
        max_chunks=st.tts_max_chunks,
        max_total_bytes=st.tts_max_total_bytes,
    )

    def may_send_audio() -> bool:
        st._ensure_current_turn(session_id)
        return (
            persona_live_voice_registry.is_ready(**voice_key)
            and st.persona_live_stt_state_by_session.get(session_id) is state
            and state.get("client_message_id") == voice_turn_id
        )

    total_chunks = len(tts_chunks)
    for idx, chunk in enumerate(tts_chunks):
        st._ensure_current_turn(session_id)
        if not persona_live_voice_registry.is_ready(**voice_key) or st.persona_live_stt_state_by_session.get(session_id) is not state:
            return
        if st.tts_in_flight_by_session[session_id] >= st.tts_max_in_flight_chunks:
            await st._emit_notice(
                session_id=session_id,
                client_message_id=voice_turn_id,
                level="warning",
                reason_code="TTS_BACKPRESSURE_DROP",
                message=f"Dropping TTS chunk due to in-flight limit ({st.tts_max_in_flight_chunks})",
            )
            break

        chunk_seq = st.tts_seq_by_session[session_id]
        st.tts_seq_by_session[session_id] += 1
        chunk_id = uuid.uuid4().hex
        st.tts_in_flight_by_session[session_id] += 1
        try:
            sent = await _send_persona_live_audio_pair(
                stream=st.stream,
                header={
                    "event": "tts_audio",
                    "session_id": session_id,
                    "client_message_id": voice_turn_id,
                    "audio_format": str(audio_format or "mp3"),
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "chunk_count": total_chunks,
                    "seq": chunk_seq,
                    "timestamp_ms": int(time.time() * 1000),
                },
                audio=chunk, send_lock=st.tts_audio_send_lock, may_send=may_send_audio,
            )
            if not sent:
                return
        except Exception:
            await st._emit_notice(
                session_id=session_id, client_message_id=voice_turn_id,
                level="warning", message="Speech audio delivery failed. Start voice again to retry.",
                reason_code="TTS_SEND_FAILED",
            )
            break
        finally:
            st.tts_in_flight_by_session[session_id] = max(
                0, st.tts_in_flight_by_session[session_id] - 1
            )


def _cleanup_persona_live_stt_state(st: PersonaLiveStream, session_id: str) -> None:
    st._cancel_persona_live_processing_notice(session_id)
    state = st.persona_live_stt_state_by_session.pop(session_id, None)
    transcriber = state.get("transcriber") if isinstance(state, dict) else None
    turn_detector = state.get("turn_detector") if isinstance(state, dict) else None
    if transcriber is not None:
        with contextlib.suppress(Exception):
            transcriber.cleanup()
        st.persona_retired_recognizers[:] = [
            runtime for runtime in st.persona_retired_recognizers
            if getattr(runtime, "recognition_pending", False) is True
        ]
        if getattr(transcriber, "recognition_pending", False) is True:
            st.persona_retired_recognizers.append(transcriber)
    if turn_detector is not None:
        with contextlib.suppress(Exception):
            turn_detector.reset()
    st.voice_transcript_buffer_by_session.pop(session_id, None)


def _clear_persona_live_commit_state(st: PersonaLiveStream, state: dict[str, Any]) -> None:
    state["current_utterance_committed"] = False
    state["current_commit_source"] = None
    state["committed_transcript"] = ""


def _reset_persona_live_active_turn(st: PersonaLiveStream, session_id: str, *, preserve_after_auto_commit: bool = False) -> None:
    state = st.persona_live_stt_state_by_session.get(session_id) or {}
    transcriber = state.get("transcriber")
    turn_detector = state.get("turn_detector")
    carry_audio = getattr(transcriber, "audio_after_auto_commit", None)
    state["pending_audio"] = (
        carry_audio() if preserve_after_auto_commit and callable(carry_audio) else b""
    )
    state.pop("auto_commit_client_message_id", None)
    if transcriber is not None:
        with contextlib.suppress(Exception):
            transcriber.reset()
    if turn_detector is not None:
        with contextlib.suppress(Exception):
            turn_detector.reset()
    st.voice_transcript_buffer_by_session.pop(session_id, None)


def _clear_persona_live_wake_state(st: PersonaLiveStream, session_id: str) -> None:
    st.persona_live_wake_state_by_session.pop(session_id, None)


def _get_active_persona_live_wake_state(st: PersonaLiveStream, session_id: str) -> dict[str, Any] | None:
    state = st.persona_live_wake_state_by_session.get(session_id)
    if not isinstance(state, dict):
        return None
    expires_at = state.get("expires_at_monotonic")
    if isinstance(expires_at, (int, float)) and time.monotonic() > float(expires_at):
        st._clear_persona_live_wake_state(session_id)
        return None
    return state


async def _get_saved_wake_phrases_for_session(st: PersonaLiveStream, session_id: str) -> list[str]:
    runtime_context = await asyncio.to_thread(
        chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
        st.persona_scope_db,
        session_id=session_id,
        user_id=st.authenticated_user_id,
    )
    if not bool(runtime_context.get("session_exists")):
        return []
    runtime_persona_id = str(runtime_context.get("persona_id") or "").strip()
    if not runtime_persona_id or st.persona_scope_db is None:
        return []
    profile = await asyncio.to_thread(
        chacha_operation(independent=True)(st.persona_scope_db.get_persona_profile),
        runtime_persona_id,
        user_id=st.authenticated_user_id,
        include_deleted=False,
    )
    if not isinstance(profile, dict):
        return []
    voice_defaults = profile.get("voice_defaults")
    if not isinstance(voice_defaults, dict):
        return []
    return [
        str(phrase or "").strip()
        for phrase in voice_defaults.get("voice_chat_trigger_phrases") or []
        if str(phrase or "").strip()
    ]


async def _prepare_persona_live_voice(st: PersonaLiveStream, *, session_id: str, client_message_id: str | None, token: str) -> None:
    """Prepare only owned real services; stale worker completion never grants readiness."""
    key = {"user_id": st.authenticated_user_id, "session_id": session_id, "connection_id": st.voice_connection_id}
    transcriber = None
    turn_detector = None
    installed = False
    initialization_cleanup_claimed = threading.Event()
    reason_code = "VOICE_CONVERSATION_UNAVAILABLE"
    message = "Voice requires server-configured credentials for the default Chat provider and model. Configure them in server Chat settings."
    try:
        from tldw_Server_API.app.core.Persona.live_conversation import (
            require_persona_voice_conversation_credentials,
        )

        await asyncio.to_thread(require_persona_voice_conversation_credentials)
        if not persona_live_voice_registry.is_preparing(**key, token=token):
            return
        voice_runtime = st.persona_live_voice_configs.get(session_id)
        if not isinstance(voice_runtime, dict):
            reason_code = "VOICE_CONFIG_REQUIRED"
            message = "Save Persona Live voice settings before starting voice."
            raise ValueError("Voice configuration required")
        reason_code = "VOICE_STT_UNAVAILABLE"
        message = "The selected speech model could not load. Install its local model and dependencies or select another speech model."
        from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
        from tldw_Server_API.app.core.Chat.streaming_utils import await_bounded_owned_operation

        # Construction imports the backend but does not initialize its native model.
        transcriber = await await_owned_worker(
            asyncio.to_thread(st.deps._create_persona_live_stt_transcriber, voice_runtime=voice_runtime),
            on_cancel_result=lambda model: asyncio.to_thread(model.cleanup),
        )
        if not persona_live_voice_registry.is_preparing(**key, token=token):
            return

        async def cleanup_abandoned_initialization() -> None:
            try:
                await asyncio.to_thread(transcriber.cleanup)
            finally:
                st.persona_voice_initialization_pending.clear()

        st.persona_voice_initialization_pending.set()
        try:
            await await_bounded_owned_operation(
                asyncio.to_thread(transcriber.initialize),
                timeout_seconds=st.deps._PERSONA_LIVE_STT_INITIALIZE_TIMEOUT_SECONDS,
                timeout_message="Persona speech model initialization timed out",
                on_abandoned=cleanup_abandoned_initialization,
                cleanup_claimed=initialization_cleanup_claimed,
            )
        finally:
            if not initialization_cleanup_claimed.is_set():
                st.persona_voice_initialization_pending.clear()
        if not persona_live_voice_registry.is_preparing(**key, token=token):
            return
        reason_code = "VOICE_TTS_UNAVAILABLE"
        message = "The selected speech output could not prepare. Check its provider, model, voice, credentials and dependencies in audio settings."
        await st.deps._prepare_persona_live_tts(voice_runtime, user_id=int(st.authenticated_user_id), auth_request=st.ws)
        if not persona_live_voice_registry.is_preparing(**key, token=token):
            return
        try:
            from tldw_Server_API.app.core.Audio.speech_model_lifetime import prepare_speech_resource

            turn_detector = await prepare_speech_resource(
                lambda: st.deps._create_persona_live_turn_detector(voice_runtime=voice_runtime),
                initialize=False,
                timeout=st.deps._PERSONA_LIVE_STT_INITIALIZE_TIMEOUT_SECONDS,
                pending=st.persona_voice_initialization_pending,
            )
        except Exception:
            # Manual Send now remains a real supported speech path without VAD.
            turn_detector = None
        if not persona_live_voice_registry.is_preparing(**key, token=token):
            return
        context = await asyncio.to_thread(
            chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session), st.persona_scope_db,
            session_id=session_id, user_id=st.authenticated_user_id,
        )
        if not context.get("session_exists") or context.get("session_terminal"):
            persona_live_voice_registry.clear(**key)
            return
        if not persona_live_voice_registry.complete_preparation(**key, token=token):
            return
        st._cleanup_persona_live_stt_state(session_id)
        st.persona_live_stt_state_by_session[session_id] = {
            "transcriber": transcriber, "turn_detector": turn_detector,
            "voice_runtime": voice_runtime, "current_utterance_committed": False,
            "current_commit_source": None, "committed_transcript": "",
            "manual_mode_notice_sent": False, "manual_mode_reason": "vad_unavailable",
            "client_message_id": client_message_id,
        }
        installed = True
        await st.stream.send_json({
            "event": "voice_readiness", "session_id": session_id,
            "client_message_id": client_message_id, "ready": True,
            "reason_code": "VOICE_READY", "message": "Voice runtime is ready. Microphone capture may now be started.",
        })
    except asyncio.CancelledError:
        raise
    except Exception:
        # Clear only this attempt; an older failure cannot revoke its replacement.
        if persona_live_voice_registry.fail_preparation(**key, token=token):
            with contextlib.suppress(Exception):
                await st.stream.send_json({
                    "event": "voice_readiness", "session_id": session_id,
                    "client_message_id": client_message_id, "ready": False,
                    "reason_code": reason_code, "message": message,
                })
    finally:
        if turn_detector is not None and not installed:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(turn_detector.reset)
        if transcriber is not None and not installed and not initialization_cleanup_claimed.is_set():
            with contextlib.suppress(Exception):
                await asyncio.to_thread(transcriber.cleanup)


def _current_persona_live_transcript(st: PersonaLiveStream, session_id: str) -> str:
    buffered = str(st.voice_transcript_buffer_by_session.get(session_id) or "").strip()
    if buffered:
        return buffered
    state = st.persona_live_stt_state_by_session.get(session_id) or {}
    transcriber = state.get("transcriber")
    if transcriber is None:
        return ""
    with contextlib.suppress(Exception):
        return str(transcriber.get_full_transcript() or "").strip()
    return ""


async def _resolve_persona_live_event_persona_id(st: PersonaLiveStream, session_id: str) -> str | None:
    if st.persona_scope_db is None or not st.authenticated_user_id:
        return None
    try:
        runtime_context = await asyncio.to_thread(
            chacha_operation(independent=True)(st.deps._load_persona_policy_rules_for_session),
            st.persona_scope_db,
            session_id=session_id,
            user_id=st.authenticated_user_id,
        )
    except Exception as exc:
        logger.debug(
            "persona live analytics persona resolution failed for session {}: {}",
            session_id,
            exc,
        )
        return None
    normalized_persona_id = str(runtime_context.get("persona_id") or "").strip()
    return normalized_persona_id or None


async def _upsert_persona_live_session_summary_safe(
    st: PersonaLiveStream,
    *,
    session_id: str,
    voice_runtime: dict[str, Any] | None = None,
    commit_source: str | None = None,
    manual_mode_required_increment: int = 0,
    text_only_tts_increment: int = 0,
    finalize: bool = False,
    persona_id: str | None = None,
) -> None:
    if st.persona_scope_db is None or not st.authenticated_user_id:
        return
    try:
        user_id_int = int(str(st.authenticated_user_id))
    except (TypeError, ValueError):
        return
    persona_id_value = persona_id or await st._resolve_persona_live_event_persona_id(session_id)
    if not persona_id_value:
        return
    snapshot = (
        _persona_live_session_summary_snapshot(voice_runtime)
        if isinstance(voice_runtime, dict)
        else {}
    )
    st.persona_live_summary_sessions_seen.add(session_id)
    try:
        await run_quiescent_operation(asyncio.to_thread(
            chacha_operation(independent=True)(st.persona_scope_db.upsert_persona_live_voice_session_summary),
            user_id=user_id_int,
            persona_id=persona_id_value,
            session_id=session_id,
            auto_commit_enabled=snapshot.get("auto_commit_enabled"),
            vad_threshold=snapshot.get("vad_threshold"),
            min_silence_ms=snapshot.get("min_silence_ms"),
            turn_stop_secs=snapshot.get("turn_stop_secs"),
            min_utterance_secs=snapshot.get("min_utterance_secs"),
            commit_source=commit_source,
            manual_mode_required_increment=manual_mode_required_increment,
            text_only_tts_increment=text_only_tts_increment,
            finalize=finalize,
        ))
    except Exception as exc:
        logger.debug(
            "persona live session summary update skipped for session {}: {}",
            session_id,
            exc,
        )


async def _record_persona_live_voice_event_safe(
    st: PersonaLiveStream,
    *,
    session_id: str,
    event_type: str,
    commit_source: str | None = None,
    persona_id: str | None = None,
) -> None:
    if st.persona_scope_db is None or not st.authenticated_user_id:
        return
    try:
        user_id_int = int(str(st.authenticated_user_id))
    except (TypeError, ValueError):
        return
    persona_id_value = persona_id or await st._resolve_persona_live_event_persona_id(session_id)
    if not persona_id_value:
        return
    try:
        await run_quiescent_operation(asyncio.to_thread(
            chacha_operation(independent=True)(record_persona_live_voice_event),
            st.persona_scope_db,
            user_id=user_id_int,
            persona_id=persona_id_value,
            session_id=session_id,
            event_type=event_type,
            commit_source=commit_source,
        ))
    except Exception as exc:
        logger.debug(
            "persona live analytics event skipped for session {}: {}",
            session_id,
            exc,
        )


async def _ensure_persona_live_manual_mode_notice(
    st: PersonaLiveStream,
    session_id: str,
    state: dict[str, Any],
) -> None:
    runtime = state.get("voice_runtime") or {}
    if not _coerce_bool(runtime.get("enable_vad"), default=True):
        return
    if bool(state.get("manual_mode_notice_sent")):
        return
    state["manual_mode_notice_sent"] = True
    # Write first, then notify: a client may close on the notice (TASK-13896).
    await st._record_persona_live_voice_event_safe(
        session_id=session_id,
        event_type="manual_mode_required",
    )
    await st._upsert_persona_live_session_summary_safe(
        session_id=session_id,
        voice_runtime=state.get("voice_runtime") if isinstance(state, dict) else None,
        manual_mode_required_increment=1,
    )
    await st._emit_notice(
        session_id=session_id,
        client_message_id=state.get("client_message_id"),
        level="warning",
        reason_code="VOICE_MANUAL_MODE_REQUIRED",
        message="Server VAD unavailable for this live session. Use Send now to commit heard speech manually.",
        details=str(state.get("manual_mode_reason") or "vad_unavailable"),
    )
