"""Per-call state for the Persona live WebSocket handler (TASK-13950.26 PR N).

``PersonaLiveStream`` holds every parameter and every local of ``persona_stream`` that crosses a function boundary
once the handler is decomposed. The handler and the code lifted out of it read and write them as ``st.<name>``.

Stdlib only (D9: no fastapi, no ``api.*``). An unset slot raises ``UnboundLocalError``, as the local it replaces does,
whereas a plain ``AttributeError`` would be taken for a missing attribute.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol


class PersonaSocket(Protocol):
    """What moved code reads off ``ws``."""

    state: Any
    app: Any
    client: Any

    async def close(self, code: int = 1000) -> None: ...


PARAMS: tuple[str, ...] = (
    "ws",
    "runtime_explorer_provider",
)

LOCALS: tuple[str, ...] = (
    "allow_delete",
    "allow_export",
    "allowed_audio_formats",
    "audio_chunk_max_bytes",
    "audio_chunks_per_minute",
    "audio_rate_windows",
    "auth_revalidate_interval_s",
    "auth_revoked_event",
    "auth_watchdog_stop",
    "auth_watchdog_task",
    "authenticated_user_id",
    "connection_user_id",
    "conversation_headers",
    "default_session_id",
    "live_control_stream_user_id",
    "msg",
    "mtype",
    "observed_live_control_session_ids",
    "owned_control_tasks",
    "owned_turn_tasks",
    "persona_id",
    "persona_live_processing_notice_tasks_by_session",
    "persona_live_stt_state_by_session",
    "persona_live_summary_sessions_seen",
    "persona_live_voice_configs",
    "persona_live_wake_state_by_session",
    "persona_retired_recognizers",
    "persona_scope_db",
    "persona_voice_initialization_pending",
    "persona_voice_prepare_tasks",
    "preference_locks",
    "runtime_persona_id",
    "session_manager",
    "session_scopes",
    "stream",
    "transcript_seq_by_session",
    "tts_audio_send_lock",
    "tts_chunk_size_bytes",
    "tts_in_flight_by_session",
    "tts_max_chunks",
    "tts_max_in_flight_chunks",
    "tts_max_total_bytes",
    "tts_seq_by_session",
    "turn_locks",
    "voice_connection_id",
    "voice_transcript_buffer_by_session",
    "ws_event_seq_by_session",
)


class PersonaLiveStream:
    """The state of one ``persona_stream`` call: one slot per name, no defaults.

    ``PersonaLiveStream()`` starts empty; the handler's prologue builds it with ``from_call_locals(locals())``,
    which sets only the parameters. ``deps`` is set by the handler after the prologue (the endpoint's deps proxy).
    """

    PARAMS = PARAMS
    LOCALS = LOCALS
    __slots__ = (*PARAMS, *LOCALS, "deps", "__weakref__")

    @classmethod
    def from_call_locals(cls, values: Mapping[str, Any], /) -> PersonaLiveStream:
        """Build the state from the handler's ``locals()``, taken as its first statement (parameters only)."""
        self = cls()
        for name in PARAMS:
            setattr(self, name, values[name])
        return self

    def __getattr__(self, name: str) -> Any:
        if name in type(self).__slots__:
            raise UnboundLocalError(f"cannot access local variable '{name}' where it is not associated with a value")
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
