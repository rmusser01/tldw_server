"""Speech chat resource bounds and conversation turn atomicity."""

import asyncio
import base64
import io
import json
import threading
from contextlib import nullcontext

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, HTTPException

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Streaming import speech_chat_service as service
from tldw_Server_API.tests.Audio.test_speech_chat_service import (
    _patch_speech_chat_success_path,
    _StubChatDB,
    _StubTTSService,
    _StubUser,
)


def _wav(frames: int = 1600, channels: int = 1) -> bytes:
    """Return a predictable waveform with distinct channel values."""
    data = np.full((frames, channels), 0.5, dtype="float32")
    data[:, 1:] = -0.25
    buf = io.BytesIO()
    sf.write(buf, data, 16000, format="WAV")
    return buf.getvalue()


async def _turn(encoded: str, db, session_id: str | None = None):
    """Run the real orchestration with stub providers."""
    return await service.run_speech_chat_turn(
        request_data=service.SpeechChatRequest(
            session_id=session_id,
            input_audio=encoded,
            input_audio_format="audio/x-wav;codec=pcm",
            llm_config={"model": "gpt-4o-mini", "api_provider": "openai"},
        ),
        current_user=_StubUser(),
        chat_db=db,
        tts_service=_StubTTSService(),
    )


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("payload", ["AAAA    ", "AAAA="])
async def test_encoded_budget_includes_whitespace_and_excess_padding(monkeypatch, payload):
    monkeypatch.setenv("AUDIO_CHAT_MAX_BYTES", "3")
    monkeypatch.setattr(service, "_decode_base64_audio", lambda *_: pytest.fail("decoded"))
    with pytest.raises(HTTPException) as exc:
        await _turn(payload, _StubChatDB())
    assert exc.value.status_code == 413


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["duration", "channels", "samples", "truncated"])
async def test_rejects_invalid_metadata_before_read_or_stt(monkeypatch, case):
    audio = _wav(channels=9 if case == "channels" else 2)
    if case == "duration":
        monkeypatch.setenv("AUDIO_CHAT_MAX_DURATION_SEC", "0.05")
    elif case == "samples":
        monkeypatch.setattr(service, "_MAX_AUDIO_SAMPLES", 3199, raising=False)
    elif case == "truncated":
        audio = audio[:-32]

    def unexpected(*args, **kwargs):
        pytest.fail("Rejected clip reached waveform decode or transcription")

    monkeypatch.setattr(sf.SoundFile, "read", unexpected)
    monkeypatch.setattr(service, "transcribe_audio", unexpected)
    with pytest.raises(HTTPException) as exc:
        await _turn(base64.b64encode(audio).decode(), _StubChatDB())
    assert exc.value.status_code == 400


@pytest.mark.unit
@pytest.mark.parametrize("reported", [1, 2000])
def test_checks_actual_frames_even_with_unreliable_metadata(monkeypatch, reported):
    """Stop at one excess frame, or reject an early EOF on a truncated clip."""
    stream = sf.SoundFile(io.BytesIO(_wav()))
    stream_type = type(stream)
    original_read = stream.read
    consumed = 0

    def read(*args, **kwargs):
        nonlocal consumed
        block = original_read(*args, **kwargs)
        consumed += len(block)
        return block

    monkeypatch.setattr(stream_type, "frames", property(lambda _: reported))
    monkeypatch.setattr(stream, "read", read)
    monkeypatch.setattr(sf, "SoundFile", lambda *args, **kwargs: nullcontext(stream))
    monkeypatch.setenv("AUDIO_CHAT_MAX_DURATION_SEC", "0.05" if reported == 1 else "1")
    with stream, pytest.raises(HTTPException) as exc:
        service._load_audio_to_mono_np(b"stub")
    assert exc.value.status_code == 400
    assert consumed == (801 if reported == 1 else 1600)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("channels", "frames"), [(1, 32000), (2, 32000), (1, 1001)])
async def test_exact_limit_preserves_float32_mono_and_response(monkeypatch, channels, frames):
    _patch_speech_chat_success_path(monkeypatch, service)
    audio = _wav(frames, channels)
    monkeypatch.setenv("AUDIO_CHAT_MAX_BYTES", str(len(audio)))
    monkeypatch.setenv("AUDIO_CHAT_MAX_DURATION_SEC", str(frames / 16000))
    seen = {}

    def transcribe(**kwargs):
        seen.update(kwargs)
        return "hello"

    monkeypatch.setattr(service, "transcribe_audio", transcribe)
    response = await _turn(base64.b64encode(audio).decode(), _StubChatDB())
    assert seen["sample_rate"] == 16000
    assert seen["audio_data"].dtype == np.float32
    np.testing.assert_array_equal(seen["audio_data"], np.full(frames, 0.5 if channels == 1 else 0.125))
    assert response.user_transcript == "hello"
    assert base64.b64decode(response.output_audio) == b"stub-audio"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["decode", "history"])
async def test_slow_turn_work_allows_asgi_progress(monkeypatch, stage):
    """A second request must complete while the decoder or first write is waiting."""
    _patch_speech_chat_success_path(monkeypatch, service)
    db = _StubChatDB()
    owner, name = (service, "_load_audio_to_mono_np") if stage == "decode" else (db, "add_message")
    original = getattr(owner, name)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    resumed = []

    def delayed(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        resumed.append(release.wait(3))
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, delayed)
    app = FastAPI()

    @app.get("/ping")
    async def ping():
        return "ok"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        turn = asyncio.create_task(_turn(base64.b64encode(_wav()).decode(), db))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert (await client.get("/ping")).json() == "ok"
        finally:
            release.set()
            await turn
    assert resumed and all(resumed)


@pytest.fixture(params=["sqlite", "postgres"])
def clients(request, tmp_path):
    """Two independent clients for the same conversation and owner."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    path = tmp_path / "turn.db"
    writer = CharactersRAGDB(path, client_id="1", backend=backend)
    reader = CharactersRAGDB(path, client_id="1", backend=backend)
    try:
        card_id = writer.add_character_card({"name": "Speaker", "description": "Test"})
        session = writer.add_conversation({"character_id": card_id, "title": "Test"})
        yield writer, reader, session
    finally:
        reader.close_connection()
        writer.close_all_connections()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on", ["assistant", "tool", None])
async def test_history_visible_as_one_ordered_turn(monkeypatch, clients, fail_on):
    _patch_speech_chat_success_path(monkeypatch, service)
    writer, reader, session = clients
    result = {"action": "test", "status": "ok", "result": {"n": 1}}

    async def action(**kwargs):
        return result

    monkeypatch.setattr(service, "_maybe_execute_action", action)
    original = writer.add_message
    attempted = []
    visible = []

    def insert(message, **kwargs):
        attempted.append(message["sender"])
        if message["sender"] == fail_on:
            with chacha_operation(independent=True):
                visible.extend(reader.get_messages_for_conversation(session))
            raise RuntimeError("injected insert failure")
        return original(message, **kwargs)

    monkeypatch.setattr(writer, "add_message", insert)
    with chacha_operation(independent=True):
        response = await _turn(base64.b64encode(_wav()).decode(), writer, session)
    assert response.action_result == result
    assert base64.b64decode(response.output_audio) == b"stub-audio"
    assert attempted == (["user", "assistant"] if fail_on == "assistant" else ["user", "assistant", "tool"])
    assert visible == []
    messages = reader.get_messages_for_conversation(session)
    if fail_on:
        assert messages == []
    else:
        assert [(m["sender"], m["content"]) for m in messages] == [
            ("user", "hello from audio"),
            ("assistant", "stub assistant reply"),
            ("tool", json.dumps(result)),
        ]
        assert all(m["conversation_id"] == session and m["client_id"] == "1" for m in messages)
