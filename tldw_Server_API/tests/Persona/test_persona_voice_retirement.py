"""Mounted speech sockets retain only the resources belonging to active links."""

import threading
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import persona
from tldw_Server_API.app.core.Persona import live_conversation, session_manager
from tldw_Server_API.app.core.Persona.live_control import persona_live_stream_registry as links
from tldw_Server_API.app.core.Persona.live_stream_state import PersonaLiveStream
from tldw_Server_API.app.core.Persona.live_voice_runtime import persona_live_voice_registry as voice

pytestmark = pytest.mark.integration


@pytest.fixture
def sockets(monkeypatch):
    """Use two independent active connections over the same small session manager."""
    manager = session_manager.SessionManager(max_sessions_per_user=2)
    monkeypatch.setattr(session_manager, "get_session_manager", lambda: manager)
    monkeypatch.setattr(persona._feature_flags, "is_persona_enabled", lambda: True)
    monkeypatch.setattr(persona, "_resolve_authenticated_user_id", AsyncMock(return_value=("1", True, True)))
    monkeypatch.setattr(persona, "_open_persona_ws_db", lambda *_: None)
    monkeypatch.setattr(persona, "_admit_persona_stream_session_id", lambda *a, **kw: kw["session_id"] != "invalid")
    monkeypatch.setattr(persona, "_load_persona_policy_rules_for_session", lambda *a, **kw: {"session_exists": True})
    monkeypatch.setattr(persona, "_prepare_persona_live_tts", AsyncMock())
    monkeypatch.setattr(live_conversation, "require_persona_voice_conversation_credentials", lambda: object())
    resources, states = [], []

    def create(**kwargs):
        model = Mock(recognition_pending=False)
        resources.append(model)
        return model

    mark = PersonaLiveStream._mark_live_control_stream_connected

    def observe(st, sid):
        if st not in states:
            states.append(st)
        mark(st, sid)

    monkeypatch.setattr(PersonaLiveStream, "_mark_live_control_stream_connected", observe)
    monkeypatch.setattr(persona, "_create_persona_live_stt_transcriber", create)
    monkeypatch.setattr(persona, "_create_persona_live_turn_detector", lambda **kwargs: None)
    app = FastAPI()
    app.include_router(persona.router)
    with TestClient(app) as client:
        yield client, resources, states


def configure(ws, sid):
    ws.send_json({"type": "voice_config", "session_id": sid, "stt": {"model": "tiny"}})
    event = ws.receive_json()
    assert event["reason_code"] == "VOICE_CONFIG_UPDATED"
    return event["event_seq"]


def prepare(ws, sid):
    ws.send_json({"type": "voice_prepare", "session_id": sid})
    return ws.receive_json()


def test_socket_retires_only_its_own_oldest_link(sockets):
    client, models, states = sockets
    with client.websocket_connect("/stream") as other:
        other.receive_json()
        configure(other, "a")
        assert prepare(other, "a")["ready"]
        with client.websocket_connect("/stream") as current:
            current.receive_json()
            for sid in ("a", "b", "c", "d"):
                assert configure(current, sid) == 0
                assert prepare(current, sid)["ready"]
            state = states[1]
            assert state.observed_live_control_session_ids == {"c", "d"}
            assert set(state.persona_live_voice_configs) == {"c", "d"}
            assert set(state.persona_live_stt_state_by_session) == {"c", "d"}
            assert set(state.ws_event_seq_by_session) <= {"c", "d", state.default_session_id}
            assert not links.is_connected(user_id="1", session_id="b")
            assert not voice.is_ready(user_id="1", session_id="a", connection_id=state.voice_connection_id)
            assert [m.cleanup.call_count for m in models] == [0, 1, 1, 0, 0]
            current.send_json({"type": "audio_chunk", "session_id": "invalid"})
            assert current.receive_json()["reason_code"] == "SESSION_ID_UNAVAILABLE"
            assert "invalid" not in state.ws_event_seq_by_session
        assert links.is_connected(user_id="1", session_id="a")
        assert voice.is_ready(user_id="1", session_id="a")
    assert [m.cleanup.call_count for m in models] == [1] * len(models)
    assert not links.is_connected(user_id="1", session_id="a")


def test_stale_detector_result_is_reset_once(sockets, monkeypatch):
    client, models, _ = sockets
    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    detector = Mock()
    detector.reset.side_effect = cleaned.set

    def build(**kwargs):
        started.set()
        release.wait(5)
        return detector

    monkeypatch.setattr(persona, "_create_persona_live_turn_detector", build)
    with client.websocket_connect("/stream") as ws:
        ws.receive_json()
        configure(ws, "a")
        ws.send_json({"type": "voice_prepare", "session_id": "a"})
        try:
            assert started.wait(3)
            assert configure(ws, "a") == 1
        finally:
            release.set()
        assert cleaned.wait(2)
    detector.reset.assert_called_once()
    models[0].cleanup.assert_called_once()


def test_failed_model_does_not_restart_for_chunks_and_can_be_reconfigured(sockets, monkeypatch):
    client, models, _ = sockets
    original = persona._create_persona_live_stt_transcriber

    def fail_first(**kwargs):
        model = original(**kwargs)
        if len(models) == 1:
            model.initialize.side_effect = RuntimeError("simulated loader failure")
        return model

    monkeypatch.setattr(persona, "_create_persona_live_stt_transcriber", fail_first)
    with client.websocket_connect("/stream") as ws:
        ws.receive_json()
        configure(ws, "a")
        assert prepare(ws, "a")["reason_code"] == "VOICE_STT_UNAVAILABLE"
        for _ in range(3):
            ws.send_json({"type": "audio_chunk", "session_id": "a"})
            assert ws.receive_json()["reason_code"] == "VOICE_NOT_PREPARED"
        assert len(models) == 1
        configure(ws, "a")
        assert prepare(ws, "a")["ready"]
    assert [m.cleanup.call_count for m in models] == [1, 1]


def test_active_windows_and_sequences_survive_switching_and_notices_retire(sockets, monkeypatch):
    client, models, states = sockets
    monkeypatch.setattr(persona, "_get_persona_audio_chunks_per_minute", lambda: 1)
    with client.websocket_connect("/stream") as ws:
        ws.receive_json()
        configure(ws, "a")
        assert prepare(ws, "a")["ready"]
        state = states[0]
        models[0].process_audio_chunk = AsyncMock(return_value={"type": "partial", "text": "heard"})
        models[0].get_full_transcript.return_value = ""
        models[0].request_auto_commit = None
        frame = {"type": "audio_chunk", "session_id": "a", "audio_format": "pcm16", "bytes_base64": "AAAAAA=="}
        ws.send_json(frame)
        manual = ws.receive_json()
        assert manual["reason_code"] == "VOICE_MANUAL_MODE_REQUIRED"
        partial = ws.receive_json()
        assert partial["event"] == "partial_transcript"
        configure(ws, "b")
        ws.send_json(frame)
        limited = ws.receive_json()
        assert limited["reason_code"] == "AUDIO_RATE_LIMITED"
        assert partial["seq"] == 0
        assert limited["event_seq"] == manual["event_seq"] + 1
        notice = Mock()
        ws.portal.call(state.persona_live_processing_notice_tasks_by_session.__setitem__, "b", notice)
        configure(ws, "c")
        notice.cancel.assert_called_once()
        assert set(state.active_sessions) == {"a", "c"}
        assert set(state.audio_rate_windows) == {"a"}
        assert not links.is_connected(user_id="1", session_id="b")
        ws.portal.call(
            state.active_sessions.__setitem__,
            "a",
            state.active_sessions["a"] - state.session_manager.session_ttl_seconds - 1,
        )
        configure(ws, "d")
        assert not state.audio_rate_windows
        assert not state.transcript_seq_by_session
        assert not state.voice_transcript_buffer_by_session
        assert not voice.is_ready(user_id="1", session_id="a")
        models[0].cleanup.assert_called_once()
    assert not state.active_sessions
    assert not state.persona_live_processing_notice_tasks_by_session


def test_disconnect_during_detector_creation_cleans_late_result(sockets, monkeypatch):
    client, models, _ = sockets
    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    detector = Mock()
    detector.reset.side_effect = cleaned.set

    def build(**kwargs):
        started.set()
        release.wait(5)
        return detector

    monkeypatch.setattr(persona, "_create_persona_live_turn_detector", build)
    try:
        with client.websocket_connect("/stream") as ws:
            ws.receive_json()
            configure(ws, "a")
            ws.send_json({"type": "voice_prepare", "session_id": "a"})
            assert started.wait(3)
        assert not cleaned.is_set()
    finally:
        release.set()
    assert cleaned.wait(2)
    detector.reset.assert_called_once()
    models[0].cleanup.assert_called_once()


def test_disconnect_while_stop_retirement_awaits_turn_still_cleans_and_finalizes(sockets, monkeypatch):
    import asyncio

    client, models, states = sockets
    turn_cancelling = threading.Event()
    release_turn = threading.Event()
    finalized: list[str] = []

    async def record_summary(self, *, session_id, voice_runtime=None, finalize=False):
        if finalize:
            finalized.append(session_id)

    monkeypatch.setattr(PersonaLiveStream, "_upsert_persona_live_session_summary_safe", record_summary)
    try:
        with client.websocket_connect("/stream") as ws:
            ws.receive_json()
            configure(ws, "a")
            assert prepare(ws, "a")["ready"]
            state = states[0]

            async def _install_turn_and_stop():
                state.persona_live_summary_sessions_seen.add("a")
                state.persona_live_wake_state_by_session["a"] = {"expires_at_monotonic": 1e9}

                async def blocking_turn():
                    try:
                        await asyncio.sleep(60)
                    except asyncio.CancelledError:
                        turn_cancelling.set()
                        await asyncio.to_thread(release_turn.wait, 5)
                        raise

                turn = asyncio.create_task(blocking_turn())
                state.owned_turn_tasks[turn] = "a"
                await asyncio.sleep(0)
                links.stop(user_id="1", session_id="a")

            ws.portal.call(_install_turn_and_stop)
            assert turn_cancelling.wait(3)
            threading.Timer(0.05, release_turn.set).start()
    finally:
        release_turn.set()
    models[0].cleanup.assert_called_once()
    assert finalized == ["a"]
    assert not state.persona_live_stt_state_by_session
    assert not state.persona_live_wake_state_by_session
    assert not state.persona_live_summary_sessions_seen
