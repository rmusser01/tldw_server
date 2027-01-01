import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters import index_tts_adapter as index_tts_mod
from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter
from tldw_Server_API.tests.TTS.adapters.test_index_tts_adapter import _make_wav_bytes


@pytest.mark.unit
def test_speech_api_index_references_and_encoder_errors(monkeypatch, bypass_api_limits):
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.audio import audio_tts
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2
    from tldw_Server_API.app.main import app

    adapter = IndexTTS2Adapter()
    adapter._initialized = True
    adapter._engine = MagicMock()
    service = TTSServiceV2(factory=SimpleNamespace(get_best_adapter=AsyncMock(return_value=None)))
    monkeypatch.setattr(service, "_get_adapter", AsyncMock(return_value=adapter))

    async def scoped_credentials(*, current_user, **kwargs):
        return current_user.id, None, None

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.tts_service._resolve_tts_byok", scoped_credentials)
    monkeypatch.setitem(app.dependency_overrides, audio_tts.get_tts_service, lambda: service)
    monkeypatch.setitem(app.dependency_overrides, audio_tts.try_get_media_db_for_user, lambda: None)
    user = User(id=101, username="speaker")
    monkeypatch.setitem(app.dependency_overrides, get_request_user, lambda: user)
    reference = base64.b64encode(_make_wav_bytes(3.2)).decode("ascii")
    stored = {(101, "registered-speaker"): _make_wav_bytes(3.4)}
    lookup = AsyncMock(side_effect=lambda owner, voice: stored.get((owner, voice)))
    voices = SimpleNamespace(load_voice_reference_audio=lookup, load_reference_metadata=AsyncMock(return_value=None))
    monkeypatch.setattr("tldw_Server_API.app.core.TTS.voice_manager.get_voice_manager", lambda: voices)
    body = {
        "model": "index_tts", "input": "Read a sentence.", "voice": "demo",
        "voice_reference": reference, "stream": False, "response_format": "mp3",
        "extra_params": {"emo_audio_reference": reference},
    }
    adapter._engine.infer.return_value = (22050, np.zeros(2048, dtype=np.int16))
    headers = {"X-API-KEY": get_settings().SINGLE_USER_API_KEY}
    with bypass_api_limits(app), TestClient(app) as client:
        from_bytes = client.post("/api/v1/audio/speech", headers=headers, json=body)
        assert from_bytes.status_code == 200, from_bytes.text[:200]
        assert from_bytes.headers["content-type"].startswith("audio/mpeg")
        assert not from_bytes.content.startswith(b"RIFF")
        registered = {**body, "voice_reference": None, "voice": "custom:registered-speaker"}
        owner = client.post("/api/v1/audio/speech", headers=headers, json=registered)
        assert owner.status_code == 200, owner.text[:200]
        lookup.assert_awaited_with(101, "registered-speaker")
        calls = adapter._engine.infer.call_count
        with_path = {**body, "extra_params": {"emo_audio_path": "unresolved-reference.wav"}}
        for user_id in (101, 202):
            user = User(id=user_id, username=f"speaker-{user_id}")
            rejected = client.post("/api/v1/audio/speech", headers=headers, json=with_path)
            assert rejected.status_code == 422
        assert client.post("/api/v1/audio/speech", headers=headers, json=registered).status_code >= 400
        lookup.assert_awaited_with(202, "registered-speaker")
        assert adapter._engine.infer.call_count == calls
        monkeypatch.setattr(index_tts_mod.AudioConverter, "convert_format", AsyncMock(return_value=False))
        failed = client.post("/api/v1/audio/speech", headers=headers, json=body)
        assert failed.status_code == 500
        assert failed.headers["content-type"].startswith("application/json")
        assert adapter._engine.infer.call_count == calls + 1
