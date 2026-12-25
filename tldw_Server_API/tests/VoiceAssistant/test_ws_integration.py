# test_ws_integration.py
# WebSocket integration tests for Voice Assistant endpoint
#
#######################################################################################################################
import asyncio
import base64
import inspect
import json
import struct
import weakref
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional
from unittest.mock import AsyncMock, create_autospec

import pytest
from fastapi import FastAPI, WebSocketException
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketState

from tldw_Server_API.app.api.v1.endpoints import voice_assistant


class DummyWebSocket:
    """In-memory WebSocket stub for Voice Assistant WebSocket tests."""

    def __init__(self, messages: Iterable[Dict[str, Any] | str]) -> None:
        self.headers: Dict[str, str] = {}
        self.query_params: Dict[str, str] = {}
        self.client = SimpleNamespace(host="127.0.0.1")
        self._messages: List[str] = [
            json.dumps(m) if isinstance(m, dict) else m for m in messages
        ]
        self.sent_bytes: List[bytes] = []
        self.sent_json: List[Dict[str, Any]] = []
        self.accepted: bool = False
        self.application_state = WebSocketState.CONNECTING
        self.closed: bool = False
        self.close_code: Optional[int] = None
        self.close_calls: List[int] = []
        self.text_finished = asyncio.Event()
        self.text_finished.set()

    async def accept(self, subprotocol: Optional[str] = None) -> None:
        """Mark the WebSocket as accepted."""
        self.accepted = True
        self.application_state = WebSocketState.CONNECTED

    async def receive_json(self) -> Dict[str, Any]:
        """Return the next queued JSON message, or raise when exhausted."""
        if not self._messages:
            # Scripted clients stay connected until their last text turn finishes.
            await asyncio.wait_for(self.text_finished.wait(), timeout=5)
            from fastapi import WebSocketDisconnect
            raise WebSocketDisconnect(code=1000)
        raw = self._messages[0]
        try:
            next_frame = json.loads(raw)
        except json.JSONDecodeError:
            self._messages.pop(0)
            raise
        if isinstance(next_frame, dict) and next_frame.get("type") == "text" and not self.text_finished.is_set():
            await asyncio.wait_for(self.text_finished.wait(), timeout=5)
        self._messages.pop(0)
        if isinstance(next_frame, dict) and next_frame.get("type") == "text":
            self.text_finished.clear()
        return next_frame

    async def send_bytes(self, data: bytes) -> None:
        """Record bytes sent over the WebSocket."""
        self.sent_bytes.append(data)

    async def send_json(self, payload: Dict[str, Any]) -> None:
        """Record JSON payloads sent over the WebSocket."""
        self.sent_json.append(payload)
        if payload.get("type") == "state_change" and payload.get("state") in {
            "idle",
            "awaiting_confirmation",
            "error",
        }:
            self.text_finished.set()

    async def close(self, code: int = 1000, reason: Optional[str] = None) -> None:
        """Record the close code and mark the WebSocket as closed."""
        self.close_calls.append(code)
        if not self.closed:
            self.close_code = code
        self.closed = True


class DummySessionManager:
    """Session manager stub for testing."""

    MAX_SESSIONS_PER_USER = 5

    def __init__(self) -> None:
        self.sessions: Dict[str, Any] = {}
        self._user_sessions: Dict[int, set] = {}
        self.session_counter = 0

    async def start(self) -> None:
        """No-op start hook to match VoiceSessionManager."""
        return None

    async def create_session(self, user_id: int, metadata: Optional[Dict] = None) -> Any:
        """Create a dummy session."""
        from tldw_Server_API.app.core.VoiceAssistant.schemas import VoiceSessionContext, VoiceSessionState
        from datetime import datetime
        import uuid

        session_id = str(uuid.uuid4())
        session = VoiceSessionContext(
            session_id=session_id,
            user_id=user_id,
            state=VoiceSessionState.IDLE,
            metadata=metadata or {},
            created_at=datetime.now(),
            last_activity=datetime.now(),
        )
        self.sessions[session_id] = session

        if user_id not in self._user_sessions:
            self._user_sessions[user_id] = set()
        self._user_sessions[user_id].add(session_id)

        return session

    async def get_session(self, session_id: str, touch: bool = True) -> Optional[Any]:
        """Get a session by ID."""
        return self.sessions.get(session_id)

    async def get_or_create_session(
        self, session_id: Optional[str], user_id: int, **kwargs
    ) -> tuple[Any, bool]:
        """Get or create a session."""
        if session_id and session_id in self.sessions:
            return self.sessions[session_id], False
        session = await self.create_session(user_id)
        return session, True

    async def update_state(self, session_id: str, state: Any) -> bool:
        """Update session state."""
        if session_id in self.sessions:
            self.sessions[session_id].state = state
            return True
        return False

    async def set_pending_intent(self, session_id: str, intent: Any) -> None:
        """Set pending intent."""
        if session_id in self.sessions:
            self.sessions[session_id].pending_intent = intent

    async def cancel_pending(self, session_id: str, user_id: int, db: Any) -> bool:
        await self.set_pending_intent(session_id, None)
        return True

    async def end_session(self, session_id: str) -> bool:
        """End a session."""
        if session_id in self.sessions:
            session = self.sessions.pop(session_id)
            if session.user_id in self._user_sessions:
                self._user_sessions[session.user_id].discard(session_id)
            return True
        return False


class DummyCommandRouter:
    """Voice command router stub for testing."""

    def __init__(self, session_manager: DummySessionManager) -> None:
        self.session_manager = session_manager
        self.processed_commands: List[str] = []

    async def process_command(
        self,
        text: str,
        user_id: int,
        session_id: str,
        db: Any = None,
        persona_id: Optional[str] = None,
        *,
        on_intent: Any,
        on_action_start: Any,
    ) -> tuple[Any, str]:
        """Process a command and return a dummy result."""
        from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionResult, ActionType, ParsedIntent, VoiceIntent

        self.processed_commands.append(text)
        await on_intent(ParsedIntent(intent=VoiceIntent(action_type=ActionType.LLM_CHAT, raw_text=text)))
        await on_action_start(ActionType.LLM_CHAT)

        result = ActionResult(
            success=True,
            action_type=ActionType.LLM_CHAT,
            response_text=f"Processed: {text}",
            result_data={"echo": text},
            execution_time_ms=10.0,
        )
        return result, session_id

    async def get_workflow_status(self, run_id: str, user_id: int) -> Optional[Dict]:
        """Get workflow status."""
        return None

    async def cancel_workflow(self, run_id: str, user_id: int) -> bool:
        """Cancel a workflow."""
        return False

    async def stream_workflow_progress(
        self, run_id: str, user_id: int, poll_interval: float, timeout_seconds: float
    ) -> AsyncIterator[Any]:
        """Stream workflow progress."""
        return
        yield  # Make it a generator


class DummyRegistry:
    """Voice command registry stub."""

    def load_defaults(self) -> None:
        pass

    def get_all_commands(
        self, user_id: int, include_system: bool = True, include_disabled: bool = False
    ) -> List:
        return []


def _stub_ws_services(monkeypatch: pytest.MonkeyPatch) -> tuple:
    """Substitute session, routing and TTS services for WebSocket tests."""

    # Mock authentication: the first-frame protocol, with "valid-token" as user 1's credential
    async def _auth(websocket, *, required_scope, tokenless_frame) -> SimpleNamespace:
        await websocket.accept()
        frame = await websocket.receive_json()
        if frame.get("type") != "auth":
            raise WebSocketException(code=4400, reason="expected_auth_frame")
        if frame.get("token") != "valid-token":
            raise WebSocketException(code=4401, reason="invalid_token")
        return SimpleNamespace(user_id=1)

    # Create instances
    session_manager = DummySessionManager()
    command_router = DummyCommandRouter(session_manager)
    registry = DummyRegistry()

    # Mock getters
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.websocket_principal.resolve_ws_principal_first_frame", _auth)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.VoiceAssistant.get_voice_session_manager",
        lambda: session_manager,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.VoiceAssistant.get_voice_command_router",
        lambda: command_router,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.VoiceAssistant.get_voice_command_registry",
        lambda: registry,
    )

    async def generate_speech(**kwargs):
        yield b"audio-data"

    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_service_v2.get_tts_service_v2",
        AsyncMock(return_value=SimpleNamespace(generate_speech=generate_speech)),
    )

    return session_manager, command_router


@pytest.fixture
def mock_ws_dependencies(monkeypatch):
    # Mock transcription
    async def _transcribe(audio_bytes, config):
        return "transcribed text"

    monkeypatch.setattr(voice_assistant, "_transcribe_audio", _transcribe)

    return _stub_ws_services(monkeypatch)


@pytest.fixture
def pcm_socket(monkeypatch):
    """Run the mounted audio commit route with only the native STT model substituted."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as stt

    _, router = _stub_ws_services(monkeypatch)
    calls = []
    signature = inspect.signature(stt.transcribe_audio)

    def transcribe(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append({**bound.arguments, "audio_data": bound.arguments["audio_data"].tobytes()})
        return "open notes"

    monkeypatch.setattr(stt, "transcribe_audio", create_autospec(stt.transcribe_audio, side_effect=transcribe))
    monkeypatch.setenv("VOICE_ASSISTANT_MAX_AUDIO_BYTES", "16")
    app = FastAPI()
    app.include_router(voice_assistant.ws_router)
    with TestClient(app) as client, client.websocket_connect("/assistant") as ws:
        ws.send_json({"type": "auth", "token": "valid-token"})
        assert ws.receive_json()["type"] == "auth_ok"
        yield ws, calls, router


def _send_pcm(ws, data):
    ws.send_json({"type": "audio", "data": base64.b64encode(data).decode("ascii")})


def _until_config_ack(ws):
    """Use the next config response as an ordered end marker, also for rejected commits."""
    ws.send_json({"type": "config"})
    messages = []
    while (event := ws.receive_json())["type"] != "config_ack":
        messages.append(event)
    return messages


@pytest.mark.parametrize(("model", "provider", "whisper_model"), [
    ("parakeet", "parakeet", None),
    ("canary", "canary", None),
    ("qwen2audio", "qwen2audio", None),
    ("external:MySpeech", "external:MySpeech", None),
    ("whisper", "faster-whisper", "distil-large-v3"),
    ("whisper-small", "faster-whisper", "small"),
])
def test_mounted_commit_passes_exact_pcm_and_requested_model(pcm_socket, model, provider, whisper_model):
    ws, calls, router = pcm_socket
    ws.send_json({"type": "config", "stt_model": model, "stt_language": "fr", "sample_rate": 22050})
    assert ws.receive_json()["type"] == "config_ack"
    pcm = struct.pack("<ffff", 0.25, -0.5, 0.0, 1.0)
    _send_pcm(ws, pcm[:7])
    _send_pcm(ws, pcm[7:])
    ws.send_json({"type": "commit"})
    events = _until_config_ack(ws)
    assert [e["text"] for e in events if e["type"] == "transcription"] == ["open notes"]
    assert any(e["type"] == "intent" for e in events)
    assert router.processed_commands == ["open notes"]
    call, = calls
    assert (call["audio_data"], call["transcription_provider"], call["sample_rate"], call["speaker_lang"]) == (
        pcm, provider, 22050, "fr"
    )
    if whisper_model is not None:
        assert call["whisper_model"] == whisper_model


@pytest.mark.parametrize("boundary", ["commit", "cancel"])
def test_mounted_overflow_discards_only_the_failed_utterance(pcm_socket, boundary):
    ws, calls, _ = pcm_socket
    _send_pcm(ws, bytes(16))
    _send_pcm(ws, bytes(1))
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": boundary})
    events = _until_config_ack(ws)
    assert any(e["type"] == "error" and e["recoverable"] for e in events)
    assert calls == []
    next_pcm = struct.pack("<f", 0.5)
    _send_pcm(ws, next_pcm)
    ws.send_json({"type": "commit"})
    _until_config_ack(ws)
    assert [c["audio_data"] for c in calls] == [next_pcm]


def test_malformed_frame_discards_the_partial_recording(pcm_socket):
    ws, calls, _ = pcm_socket
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": "audio", "data": "?"})
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": "commit"})
    events = _until_config_ack(ws)
    assert any(e["type"] == "error" and e["recoverable"] for e in events)
    assert calls == []


def test_mounted_unsupported_model_is_recoverable(pcm_socket):
    ws, calls, _ = pcm_socket
    ws.send_json({"type": "config", "stt_model": "not-a-speech-model"})
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": "commit"})
    # Wait for the validation outcome without racing it against cancellation.
    events = []
    while (event := ws.receive_json()).get("state") != "idle":
        events.append(event)
    assert any(e["type"] == "error" and e["recoverable"] and "model" in e["error"].lower() for e in events)
    assert calls == []


def test_null_model_defaults_and_malformed_model_is_recoverable(pcm_socket):
    ws, calls, _ = pcm_socket
    ws.send_json({"type": "config", "stt_model": 0})
    reply = ws.receive_json()
    assert reply["type"] == "error" and reply["recoverable"]
    ws.send_json({"type": "config", "stt_model": None})
    assert ws.receive_json()["stt_model"] == "parakeet"
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": "commit"})
    _until_config_ack(ws)
    assert calls[0]["transcription_provider"] == "parakeet"


def test_commit_transfers_one_buffer_and_releases_it_before_tts(monkeypatch, request):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as stt

    class TrackedPCM(bytearray):
        """Allow a weak reference to the utterance without keeping it alive in the test."""

    monkeypatch.setattr(voice_assistant, "bytearray", TrackedPCM, raising=False)
    ws, _, _ = request.getfixturevalue("pcm_socket")
    owned = []
    released = []

    def transcribe(audio_data, transcription_provider, **kwargs):
        owned.append(weakref.ref(audio_data.base.obj))
        return "open notes"

    async def stream_tts(websocket, text, config, user_id=None):
        released.append(owned[-1]() is None)

    monkeypatch.setattr(stt, "transcribe_audio", transcribe)
    monkeypatch.setattr(voice_assistant, "_stream_tts_response", stream_tts)
    _send_pcm(ws, struct.pack("<f", 0.25))
    _send_pcm(ws, struct.pack("<f", -0.5))
    ws.send_json({"type": "commit"})
    events = _until_config_ack(ws)
    assert [e["text"] for e in events if e["type"] == "transcription"] == ["open notes"]
    assert released == [True]


@pytest.mark.parametrize("sample_rate,pcm", [
    (0, bytes(4)), (7999, bytes(4)), (192001, bytes(4)), (16000, bytes(3)),
])
def test_invalid_pcm_or_rate_is_recoverable(pcm_socket, sample_rate, pcm):
    ws, calls, _ = pcm_socket
    ws.send_json({"type": "config", "sample_rate": sample_rate})
    assert ws.receive_json()["type"] == "config_ack"
    _send_pcm(ws, pcm)
    ws.send_json({"type": "commit"})
    events = _until_config_ack(ws)
    assert any(e["type"] == "error" and e["recoverable"] for e in events)
    assert calls == []


@pytest.mark.parametrize("model_output", [
    "Canary transcription error", "[No transcription produced]", "[No speech detected]", "  ",
])
def test_unsuccessful_transcription_is_never_dispatched_as_an_intent(monkeypatch, pcm_socket, model_output):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as stt

    ws, _, router = pcm_socket
    monkeypatch.setattr(stt, "transcribe_audio", lambda *a, **kw: model_output)
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": "commit"})
    events = _until_config_ack(ws)
    assert any(e["type"] == "error" and e["recoverable"] for e in events)
    assert router.processed_commands == []


def test_rate_change_applies_only_between_recordings(pcm_socket):
    ws, calls, _ = pcm_socket
    _send_pcm(ws, bytes(4))
    assert ws.receive_json()["state"] == "listening"
    ws.send_json({"type": "config", "sample_rate": 22050})
    reply = ws.receive_json()
    assert reply["type"] == "error" and reply["recoverable"]
    ws.send_json({"type": "commit"})
    ws.send_json({"type": "config", "sample_rate": 22050})
    while ws.receive_json()["type"] != "config_ack":
        pass
    _send_pcm(ws, bytes(4))
    ws.send_json({"type": "commit"})
    _until_config_ack(ws)
    assert [call["sample_rate"] for call in calls] == [16000, 22050]


@pytest.mark.asyncio
async def test_idle_socket_releases_each_encoded_frame(monkeypatch, mock_ws_dependencies):
    class EncodedPCM(str):
        pass

    monkeypatch.setenv("VOICE_ASSISTANT_MAX_AUDIO_BYTES", "4")
    ws = DummyWebSocket([{"type": "auth", "token": "valid-token"}])
    original_receive = ws.receive_json
    frames = iter(["AAAAAA==", "AAAA", "AAAA"])
    refs = []

    async def next_message():
        if ws._messages:
            return await original_receive()
        if refs:
            assert refs[-1]() is None
        value = next(frames, None)
        if value is None:
            return await original_receive()
        frame = EncodedPCM(value)
        refs.append(weakref.ref(frame))
        return {"type": "audio", "data": frame}

    monkeypatch.setattr(ws, "receive_json", next_message)
    await voice_assistant.websocket_voice_assistant(ws)
    assert len(refs) == 3


class TestWebSocketAuthentication:
    """Tests for WebSocket authentication."""

    @pytest.mark.asyncio
    async def test_auth_sanitizes_db_init_failure_log(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_ws_dependencies,
    ) -> None:
        """Test DB init failures during auth do not leak backend details to logs."""
        logged_warnings = []

        class LoggerStub:
            def warning(self, message, *args, **kwargs):
                logged_warnings.append((message, args, kwargs))

            def info(self, *args, **kwargs):
                return None

            def error(self, *args, **kwargs):
                return None

        async def _fail_get_db_for_user_id(*args, **kwargs):
            raise RuntimeError("voice db exploded /private/voice.db")

        monkeypatch.setattr(voice_assistant, "logger", LoggerStub())
        monkeypatch.setattr(
            "tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id",
            _fail_get_db_for_user_id,
        )

        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        assert logged_warnings == [("Voice assistant DB init failed", (), {})]

    @pytest.mark.asyncio
    async def test_websocket_outer_error_sanitizes_failure_log(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mock_ws_dependencies,
    ) -> None:
        """Test top-level WebSocket failures do not leak backend details to logs."""
        logged_errors = []

        class LoggerStub:
            def error(self, message, *args, **kwargs):
                logged_errors.append((message, args, kwargs))

            def info(self, *args, **kwargs):
                return None

            def warning(self, *args, **kwargs):
                return None

        def _fail_get_session_manager():
            raise RuntimeError("session manager exploded /private/ws-session.db")

        monkeypatch.setattr(voice_assistant, "logger", LoggerStub())
        monkeypatch.setattr(
            "tldw_Server_API.app.core.VoiceAssistant.get_voice_session_manager",
            _fail_get_session_manager,
        )

        messages = [
            {"type": "auth", "token": "valid-token"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        assert logged_errors == [("Voice assistant WebSocket error", (), {})]

    @pytest.mark.asyncio
    async def test_auth_success(self, mock_ws_dependencies) -> None:
        """Test successful WebSocket authentication."""
        session_manager, _ = mock_ws_dependencies
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
        ]
        ws = DummyWebSocket(messages)

        # Run the websocket handler - it will exit on disconnect
        await voice_assistant.websocket_voice_assistant(ws)

        assert ws.accepted is True
        # Check AUTH_OK was sent
        auth_ok = [m for m in ws.sent_json if m.get("type") == "auth_ok"]
        assert len(auth_ok) == 1
        assert auth_ok[0]["user_id"] == 1
        assert "session_id" in auth_ok[0]

    @pytest.mark.asyncio
    async def test_auth_failure_invalid_token(self, mock_ws_dependencies) -> None:
        """Test WebSocket authentication failure with invalid token."""
        messages = [
            {"type": "auth", "token": "invalid-token"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        assert ws.accepted is True
        # Check AUTH_ERROR was sent
        auth_err = [m for m in ws.sent_json if m.get("type") == "auth_error"]
        assert len(auth_err) == 1
        assert "Invalid credentials" in auth_err[0]["error"]
        assert ws.close_code == 4401

    @pytest.mark.asyncio
    async def test_auth_failure_wrong_message_type(self, mock_ws_dependencies) -> None:
        """Test WebSocket authentication failure with wrong message type."""
        messages = [
            {"type": "config"},  # Should be "auth" first
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        assert ws.accepted is True
        auth_err = [m for m in ws.sent_json if m.get("type") == "auth_error"]
        assert len(auth_err) == 1
        assert "Expected AUTH message" in auth_err[0]["error"]
        assert ws.close_code == 4400

    @pytest.mark.parametrize(
        ("code", "reason", "error"),
        [
            (4403, "insufficient_scope", "Invalid credentials"),
            (1011, "auth_unavailable", "Invalid credentials"),
            (4401, "authentication_timeout", "Authentication timeout"),
        ],
    )
    @pytest.mark.asyncio
    async def test_every_credential_refusal_closes_4401_as_shipped(
        self, monkeypatch: pytest.MonkeyPatch, mock_ws_dependencies, code: int, reason: str, error: str
    ) -> None:
        """The voice protocol answers AUTH_ERROR and 4401 for any refused credential (TASK-13950.7)."""

        async def _refuse(websocket, **kwargs) -> int:
            await websocket.accept()
            raise WebSocketException(code=code, reason=reason)

        monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.websocket_principal.resolve_ws_principal_first_frame", _refuse)
        ws = DummyWebSocket([])

        await voice_assistant.websocket_voice_assistant(ws)  # type: ignore[arg-type]

        assert [m["error"] for m in ws.sent_json if m.get("type") == "auth_error"] == [error]
        assert ws.close_code == 4401

    @pytest.mark.asyncio
    async def test_a_cookie_refused_before_accept_closes_with_its_own_code(
        self, monkeypatch: pytest.MonkeyPatch, mock_ws_dependencies
    ) -> None:
        async def _cross_site(websocket, **kwargs) -> int:
            raise WebSocketException(code=4403, reason="cookie_auth_rejected")

        monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.websocket_principal.resolve_ws_principal_first_frame", _cross_site)
        ws = DummyWebSocket([])

        await voice_assistant.websocket_voice_assistant(ws)  # type: ignore[arg-type]

        assert (ws.accepted, ws.sent_json, ws.close_code) == (False, [], 4403)


class TestWebSocketConfiguration:
    """Tests for WebSocket configuration."""

    @pytest.mark.asyncio
    async def test_config_ack(self, mock_ws_dependencies) -> None:
        """Test configuration acknowledgment."""
        messages = [
            {"type": "auth", "token": "valid-token"},
            {
                "type": "config",
                "stt_model": "parakeet",
                "tts_provider": "kokoro",
                "tts_voice": "af_heart",
            },
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        # Check CONFIG_ACK was sent
        config_ack = [m for m in ws.sent_json if m.get("type") == "config_ack"]
        assert len(config_ack) == 1
        assert config_ack[0]["stt_model"] == "parakeet"
        assert config_ack[0]["tts_provider"] == "kokoro"


class TestWebSocketTextCommands:
    """Tests for text-based voice commands."""

    @pytest.mark.asyncio
    async def test_text_command_processing(self, mock_ws_dependencies) -> None:
        """Test processing a text command via WebSocket."""
        _, command_router = mock_ws_dependencies
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "text", "text": "search for machine learning"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        # Verify command was processed
        assert "search for machine learning" in command_router.processed_commands

        # Check INTENT was sent
        intent_msgs = [m for m in ws.sent_json if m.get("type") == "intent"]
        assert len(intent_msgs) == 1

        # Check ACTION_RESULT was sent
        result_msgs = [m for m in ws.sent_json if m.get("type") == "action_result"]
        assert len(result_msgs) == 1
        assert result_msgs[0]["success"] is True
        assert "Processed:" in result_msgs[0]["response_text"]

        # Check STATE_CHANGE to idle at end
        state_msgs = [m for m in ws.sent_json if m.get("type") == "state_change"]
        assert len(state_msgs) > 0
        # Last state should be idle
        assert state_msgs[-1]["state"] == "idle"


class TestWebSocketAudioCommands:
    """Tests for audio-based voice commands."""

    @pytest.mark.asyncio
    async def test_audio_command_pipeline(self, mock_ws_dependencies) -> None:
        """Test the full audio command pipeline: AUDIO -> COMMIT -> process."""
        _, command_router = mock_ws_dependencies
        audio_data = base64.b64encode(b"fake-audio-data").decode("ascii")
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "audio", "data": audio_data, "sequence": 0},
            {"type": "audio", "data": audio_data, "sequence": 1},
            {"type": "commit"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        # Should have transcription message
        transcription_msgs = [m for m in ws.sent_json if m.get("type") == "transcription"]
        assert len(transcription_msgs) == 1
        assert transcription_msgs[0]["text"] == "transcribed text"
        assert transcription_msgs[0]["is_final"] is True

        # Verify command was processed with transcribed text
        assert "transcribed text" in command_router.processed_commands

    @pytest.mark.asyncio
    async def test_commit_without_audio_returns_error(self, mock_ws_dependencies) -> None:
        """Test that COMMIT without audio returns an error."""
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "commit"},  # No audio sent
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        # Check ERROR was sent
        error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
        assert len(error_msgs) == 1
        assert "No audio data" in error_msgs[0]["error"]
        assert error_msgs[0]["recoverable"] is True


class TestWebSocketCancel:
    """Tests for cancel operation."""

    @pytest.mark.asyncio
    async def test_cancel_clears_audio_buffer(self, mock_ws_dependencies) -> None:
        """Test that CANCEL clears the audio buffer."""
        audio_data = base64.b64encode(b"fake-audio-data").decode("ascii")
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "audio", "data": audio_data},
            {"type": "cancel"},
            {"type": "commit"},  # Should have no audio to process
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        # Cancel should trigger state change to idle
        state_msgs = [m for m in ws.sent_json if m.get("type") == "state_change"]
        idle_states = [m for m in state_msgs if m.get("state") == "idle"]
        assert len(idle_states) > 0

        # Commit after cancel should return error (no audio)
        error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
        assert len(error_msgs) >= 1


class TestWebSocketStateChanges:
    """Tests for state change notifications."""

    @pytest.mark.asyncio
    async def test_state_change_listening_on_audio(self, mock_ws_dependencies) -> None:
        """Test that state changes to LISTENING when receiving audio."""
        audio_data = base64.b64encode(b"fake-audio-data").decode("ascii")
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "audio", "data": audio_data},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        state_msgs = [m for m in ws.sent_json if m.get("type") == "state_change"]
        listening_states = [m for m in state_msgs if m.get("state") == "listening"]
        assert len(listening_states) > 0


class TestWebSocketUnknownMessage:
    """Tests for unknown message handling."""

    @pytest.mark.asyncio
    async def test_unknown_message_type_returns_error(self, mock_ws_dependencies) -> None:
        """Test that unknown message types return an error."""
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "unknown_type"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
        assert len(error_msgs) == 1
        assert "Unknown message type" in error_msgs[0]["error"]
        assert error_msgs[0]["recoverable"] is True


class TestWebSocketWorkflows:
    """Tests for workflow-related WebSocket messages."""

    @pytest.mark.asyncio
    async def test_workflow_cancel_not_found(self, mock_ws_dependencies) -> None:
        """Test canceling a workflow that doesn't exist."""
        messages = [
            {"type": "auth", "token": "valid-token"},
            {"type": "config"},
            {"type": "workflow_cancel", "run_id": "nonexistent-run"},
        ]
        ws = DummyWebSocket(messages)

        await voice_assistant.websocket_voice_assistant(ws)

        # Should return error (workflow not found)
        error_msgs = [m for m in ws.sent_json if m.get("type") == "error"]
        assert len(error_msgs) == 1
        assert error_msgs[0]["recoverable"] is True


#
# End of test_ws_integration.py
#######################################################################################################################
