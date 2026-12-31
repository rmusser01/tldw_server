"""Saved-chat resolution and the speech turn's bounded history, using ChaCha storage."""

import asyncio
import base64
import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    DEFAULT_CHARACTER_NAME,
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Chat.chat_metrics import get_chat_metrics
from tldw_Server_API.app.core.Chat.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.core.Chat.chat_service import build_context_and_messages
from tldw_Server_API.app.core.Streaming import speech_chat_service as speech
from tldw_Server_API.app.core.Streaming.speech_chat_schemas import SpeechChatRequest
from tldw_Server_API.app.api.v1.endpoints.audio.audio_tts import get_tts_service

pytestmark = pytest.mark.integration


@pytest.fixture
def session_id(populated_chacha_db):
    """Make a separate empty conversation using the default speech assistant."""
    card = populated_chacha_db.get_character_card_by_name(DEFAULT_CHARACTER_NAME)
    return populated_chacha_db.add_conversation({"character_id": card["id"], "title": "Saved turn"})


def _delete(db, cid: str) -> None:
    db.soft_delete_conversation(cid, db.get_conversation_by_id(cid)["version"])
    assert db.get_conversation_by_id(cid) is None


@pytest.fixture(params=["absent", "deleted"])
def missing_id(request, populated_chacha_db, session_id):
    if request.param == "absent":
        return str(uuid4())
    _delete(populated_chacha_db, session_id)
    return session_id


async def _context(db, cid: str, save: bool, write: AsyncMock):
    request = ChatCompletionRequest(
        conversation_id=cid, model="gpt-4o-mini", save_to_db=save, messages=[{"role": "user", "content": "Hello"}]
    )
    return await build_context_and_messages(
        chat_db=db,
        request_data=request,
        loop=asyncio.get_running_loop(),
        metrics=get_chat_metrics(),
        default_save_to_db=False,
        final_conversation_id=cid,
        save_message_fn=write,
    )


@pytest.mark.asyncio
async def test_saved_context_rechecks_session_after_admission(populated_chacha_db, missing_id):
    write = AsyncMock()
    with pytest.raises(HTTPException) as error:
        await _context(populated_chacha_db, missing_id, True, write)
    assert error.value.status_code == 404
    assert error.value.detail == "Conversation not found"
    write.assert_not_awaited()


@pytest.mark.asyncio
async def test_ephemeral_context_does_not_require_a_saved_target(populated_chacha_db):
    write = AsyncMock()
    cid = str(uuid4())
    _, _, resolved, _, _, persist = await _context(populated_chacha_db, cid, False, write)
    assert resolved == cid and not persist
    write.assert_not_awaited()


def _audio_body(cid: str) -> dict:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(bytes(3200))
    return {
        "session_id": cid,
        "input_audio": base64.b64encode(buf.getvalue()).decode(),
        "input_audio_format": "wav",
        "llm_config": {"model": "local", "api_provider": "ollama"},
    }


def test_ordinary_and_speech_endpoints_reject_deleted_session(
    credentialed_test_client, auth_headers, populated_chacha_db, session_id, monkeypatch
):
    _delete(populated_chacha_db, session_id)
    monkeypatch.setitem(
        credentialed_test_client.app.dependency_overrides, get_chacha_db_for_user, lambda: populated_chacha_db
    )
    stt_calls: list[dict] = []

    def _stt(**kwargs):
        stt_calls.append(kwargs)
        return "hello"

    async def _unexpected_llm(**kwargs):
        raise AssertionError("unexpected LLM call")

    monkeypatch.setattr(speech, "transcribe_audio", _stt)
    monkeypatch.setattr(speech, "chat_api_call_async", _unexpected_llm)
    payload = {
        "conversation_id": session_id,
        "model": "gpt-4o-mini",
        "save_to_db": True,
        "messages": [{"role": "user", "content": "hello"}],
    }
    chat_response = credentialed_test_client.post("/api/v1/chat/completions", headers=auth_headers, json=payload)
    assert chat_response.status_code == 404, chat_response.text
    assert chat_response.json()["detail"] == "Conversation not found"

    # Chat_NEW uses MINIMAL_TEST_APP=1, so mount the real audio router explicitly
    # to verify the HTTP /api/v1/audio/chat handler rejects deleted sessions.
    audio_app = FastAPI()
    audio_app.include_router(audio_router, prefix="/api/v1/audio")
    audio_app.dependency_overrides[get_chacha_db_for_user] = lambda: populated_chacha_db
    audio_app.dependency_overrides[get_request_user] = lambda: User(id=1, username="single_user")
    audio_app.dependency_overrides[get_tts_service] = lambda: _Voice()
    with TestClient(audio_app) as audio_client:
        audio_response = audio_client.post(
            "/api/v1/audio/chat",
            headers=auth_headers,
            json=_audio_body(session_id),
        )
    assert audio_response.status_code == 404, audio_response.text
    assert audio_response.json()["detail"] == "Conversation not found"
    assert stt_calls == []


class _Voice:
    async def generate_speech(self, *args, **kwargs):
        yield b"audio"


async def _turn(db, cid: str):
    return await speech.run_speech_chat_turn(
        request_data=SpeechChatRequest.model_validate(_audio_body(cid)),
        current_user=SimpleNamespace(id=1),
        chat_db=db,
        tts_service=_Voice(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before", "during"])
async def test_speech_rechecks_session_across_transcription(populated_chacha_db, session_id, monkeypatch, when):
    stt_calls: list[dict] = []

    def transcribe(**kwargs):
        stt_calls.append(kwargs)
        if when == "during":
            _delete(populated_chacha_db, session_id)
        return "new transcript"

    async def _unexpected_llm(**kwargs):
        raise AssertionError("unexpected LLM call")

    monkeypatch.setattr(speech, "transcribe_audio", transcribe)
    monkeypatch.setattr(speech, "chat_api_call_async", _unexpected_llm)
    target_id = session_id if when == "during" else str(uuid4())
    with pytest.raises(HTTPException) as error:
        await _turn(populated_chacha_db, target_id)
    assert error.value.status_code == 404
    assert error.value.detail == "Conversation not found"
    assert len(stt_calls) == int(when == "during")
    assert populated_chacha_db.get_messages_for_conversation(target_id, include_deleted=True) == []


@pytest.mark.asyncio
async def test_speech_sends_latest_twenty_in_stable_order(populated_chacha_db, session_id, monkeypatch):
    for n in range(1, 26):
        populated_chacha_db.add_message(
            {"conversation_id": session_id, "sender": "user", "content": str(n), "timestamp": "2026-01-01T10:00:00Z"}
        )
    dispatch = AsyncMock(return_value={"choices": [{"message": {"role": "assistant", "content": "reply"}}]})
    monkeypatch.setattr(speech, "transcribe_audio", lambda **kwargs: "new transcript")
    monkeypatch.setattr(speech, "chat_api_call_async", dispatch)
    response = await _turn(populated_chacha_db, session_id)
    assert response.session_id == session_id
    messages = dispatch.await_args.kwargs["messages_payload"]
    assert [item["content"] for item in messages] == [str(n) for n in range(6, 26)] + ["new transcript"]
