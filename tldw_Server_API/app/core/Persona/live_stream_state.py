"""Per-call state for the Persona live WebSocket handler (TASK-13950.26 PR N).

``PersonaLiveStream`` holds every parameter and every local of ``persona_stream`` that crosses a function boundary
once the handler is decomposed. The handler and the code lifted out of it read and write them as ``st.<name>``.

Imports only core modules (D9: no fastapi, no ``api.*``). An unset slot raises ``UnboundLocalError``, as the local it replaces does,
whereas a plain ``AttributeError`` would be taken for a missing attribute.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol

from tldw_Server_API.app.core.Persona import live_stream_dispatch as _dispatch
from tldw_Server_API.app.core.Persona import live_stream_events as _events
from tldw_Server_API.app.core.Persona import live_stream_tools as _tools
from tldw_Server_API.app.core.Persona import live_stream_turn as _turn
from tldw_Server_API.app.core.Persona import live_stream_voice as _voice
from tldw_Server_API.app.core.Persona.live_stream_helpers import (
    _get_persona_session_scopes,
    _get_persona_tts_chunk_size_bytes,
    _get_persona_tts_max_chunks,
    _get_persona_tts_max_in_flight_chunks,
    _get_persona_tts_max_total_bytes,
)

if TYPE_CHECKING:
    import threading

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.Persona.session_manager import SessionManager
    from tldw_Server_API.app.core.Streaming.streams import WebSocketStream

    class _StreamDependencies(Protocol):
        """The endpoint proxy resolves its allowed names at call time."""

        def __getattr__(self, name: str) -> Any: ...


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
    "active_sessions",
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

    active_sessions: dict[str, float]
    owned_turn_tasks: dict[asyncio.Task[Any], str]

    PARAMS = PARAMS
    LOCALS = LOCALS
    __slots__ = (*PARAMS, *LOCALS, "deps", "__weakref__")

    if TYPE_CHECKING:
        allow_delete: bool
        allow_export: bool
        allowed_audio_formats: set[str]
        audio_chunk_max_bytes: int
        audio_chunks_per_minute: int
        audio_rate_windows: dict[str, deque[float]]
        auth_revalidate_interval_s: float
        auth_revoked_event: asyncio.Event | None
        auth_watchdog_stop: asyncio.Event | None
        auth_watchdog_task: asyncio.Task | None
        authenticated_user_id: str
        connection_user_id: str
        conversation_headers: dict[str, str]
        default_session_id: str
        deps: _StreamDependencies
        live_control_stream_user_id: str
        msg: dict[str, Any]
        mtype: str
        observed_live_control_session_ids: set[str]
        owned_control_tasks: set[asyncio.Task]
        owned_turn_tasks: set[asyncio.Task]
        persona_id: str
        persona_live_processing_notice_tasks_by_session: dict[str, asyncio.Task[Any]]
        persona_live_stt_state_by_session: dict[str, dict[str, Any]]
        persona_live_summary_sessions_seen: set[str]
        persona_live_voice_configs: dict[str, dict[str, Any]]
        persona_live_wake_state_by_session: dict[str, dict[str, Any]]
        persona_retired_recognizers: list[Any]
        persona_scope_db: CharactersRAGDB | None
        persona_voice_initialization_pending: threading.Event
        persona_voice_prepare_tasks: set[asyncio.Task[None]]
        preference_locks: dict[str, asyncio.Lock]
        runtime_persona_id: str
        session_manager: SessionManager
        session_scopes: set[str]
        stream: WebSocketStream | None
        transcript_seq_by_session: dict[str, int]
        tts_audio_send_lock: asyncio.Lock
        tts_chunk_size_bytes: int
        tts_in_flight_by_session: dict[str, int]
        tts_max_chunks: int
        tts_max_in_flight_chunks: int
        tts_max_total_bytes: int
        tts_seq_by_session: dict[str, int]
        turn_locks: dict[str, asyncio.Lock]
        voice_connection_id: str
        voice_transcript_buffer_by_session: dict[str, str]
        ws_event_seq_by_session: dict[str, int]

    # Lifted closures: plain functions bound as class attributes, so `st.<name>(...)` passes `st` first and the state
    # holds no closure and no bound method of itself.
    _is_stream_auth_valid = _events._is_stream_auth_valid
    _close_for_auth_revocation = _events._close_for_auth_revocation
    _auth_revalidation_watchdog = _events._auth_revalidation_watchdog
    _api_key_scope_allows = _events._api_key_scope_allows
    _next_ws_event_meta = _events._next_ws_event_meta
    _ensure_current_turn = _events._ensure_current_turn
    _emit_notice = _events._emit_notice
    _emit_assistant_delta = _events._emit_assistant_delta
    _emit_tool_plan = _events._emit_tool_plan
    _emit_tool_call = _events._emit_tool_call
    _emit_tool_result = _events._emit_tool_result
    _cancel_persona_live_processing_notice = _events._cancel_persona_live_processing_notice
    _mark_persona_live_processing_progress = _events._mark_persona_live_processing_progress
    _schedule_persona_live_processing_notice = _events._schedule_persona_live_processing_notice
    _touch_live_session = _voice._touch_live_session
    _retire_live_session = _voice._retire_live_session
    _mark_live_control_stream_connected = _voice._mark_live_control_stream_connected
    _record_turn = _voice._record_turn
    _emit_persona_live_tts_for_assistant_text = _voice._emit_persona_live_tts_for_assistant_text
    _cleanup_persona_live_stt_state = _voice._cleanup_persona_live_stt_state
    _clear_persona_live_commit_state = _voice._clear_persona_live_commit_state
    _reset_persona_live_active_turn = _voice._reset_persona_live_active_turn
    _clear_persona_live_wake_state = _voice._clear_persona_live_wake_state
    _get_active_persona_live_wake_state = _voice._get_active_persona_live_wake_state
    _get_saved_wake_phrases_for_session = _voice._get_saved_wake_phrases_for_session
    _prepare_persona_live_voice = _voice._prepare_persona_live_voice
    _current_persona_live_transcript = _voice._current_persona_live_transcript
    _resolve_persona_live_event_persona_id = _voice._resolve_persona_live_event_persona_id
    _upsert_persona_live_session_summary_safe = _voice._upsert_persona_live_session_summary_safe
    _record_persona_live_voice_event_safe = _voice._record_persona_live_voice_event_safe
    _ensure_persona_live_manual_mode_notice = _voice._ensure_persona_live_manual_mode_notice
    _admit_persona_tool_session = _tools._admit_persona_tool_session
    _pending_retry_key = _tools._pending_retry_key
    _load_pending_retry_approvals = _tools._load_pending_retry_approvals
    _store_pending_retry_approval = _tools._store_pending_retry_approval
    _consume_pending_retry_approval = _tools._consume_pending_retry_approval
    _call_mcp_tool = _tools._call_mcp_tool
    _call_skill = _tools._call_skill
    _emit_and_persist_tool_step_result = _tools._emit_and_persist_tool_step_result
    _emit_denied_tool_step = _tools._emit_denied_tool_step
    _execute_persona_tool_step = _tools._execute_persona_tool_step
    _propose_plan = _tools._propose_plan
    _commit_persona_live_turn = _turn._commit_persona_live_turn
    _handle_persona_live_turn = _turn._handle_persona_live_turn
    _start_persona_live_turn = _turn._start_persona_live_turn
    _on_user_message = _dispatch._on_user_message
    _on_voice_prepare_or_stop = _dispatch._on_voice_prepare_or_stop
    _on_voice_config = _dispatch._on_voice_config
    _on_wake_activation = _dispatch._on_wake_activation
    _on_wake_deactivation = _dispatch._on_wake_deactivation
    _on_voice_commit = _dispatch._on_voice_commit
    _on_audio_chunk = _dispatch._on_audio_chunk
    _on_confirm_plan = _dispatch._on_confirm_plan
    _on_retry_tool_call = _dispatch._on_retry_tool_call
    _on_cancel = _dispatch._on_cancel
    _on_other_frame = _dispatch._on_other_frame

    @property
    def active_stream(self) -> WebSocketStream:
        """Only dispatch frames once the stream has been initialized."""
        if self.stream is None:
            raise RuntimeError("Persona stream is not initialized")
        return self.stream

    @property
    def active_db(self) -> CharactersRAGDB:
        """Transcript operations require the authenticated session's database."""
        if self.persona_scope_db is None:
            raise RuntimeError("Persona session database is not initialized")
        return self.persona_scope_db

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


def read_persona_stream_limits(st: PersonaLiveStream) -> None:
    st.allow_export, st.allow_delete = st.deps._get_persona_rbac_flags()
    st.session_scopes = _get_persona_session_scopes(
        allow_export=st.allow_export,
        allow_delete=st.allow_delete,
    )
    st.allowed_audio_formats = st.deps._get_persona_allowed_audio_formats()
    st.audio_chunk_max_bytes = st.deps._get_persona_audio_chunk_max_bytes()
    st.audio_chunks_per_minute = st.deps._get_persona_audio_chunks_per_minute()
    st.tts_chunk_size_bytes = _get_persona_tts_chunk_size_bytes()
    st.tts_max_chunks = _get_persona_tts_max_chunks()
    st.tts_max_total_bytes = _get_persona_tts_max_total_bytes()
    st.tts_max_in_flight_chunks = _get_persona_tts_max_in_flight_chunks()
    st.audio_rate_windows = defaultdict(deque)
    st.transcript_seq_by_session = defaultdict(int)
    st.voice_transcript_buffer_by_session = defaultdict(str)
    st.tts_seq_by_session = defaultdict(int)
    st.tts_in_flight_by_session = defaultdict(int)
    st.tts_audio_send_lock = asyncio.Lock()
    st.persona_live_processing_notice_tasks_by_session = {}
