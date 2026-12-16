"""mix: voices are resolved to recipes by the speech service before validation."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSCapabilities, TTSResponse
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSValidationError
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2


def _service(monkeypatch, provider_name):
    seen = {}
    caps = TTSCapabilities(
        provider_name=provider_name,
        supported_languages={"en"},
        supported_voices=[],
        supported_formats={AudioFormat.PCM, AudioFormat.WAV},
        max_text_length=1000,
        supports_streaming=False,
    )

    async def generate(request):
        seen["voice"] = request.voice
        return TTSResponse(audio_data=np.arange(80, dtype=np.int16).tobytes(), format=AudioFormat.PCM, sample_rate=8000)

    adapter = SimpleNamespace(
        provider_name=provider_name, config={}, get_capabilities=AsyncMock(return_value=caps), generate=generate
    )
    service = TTSServiceV2(MagicMock())
    service.metrics = MagicMock()
    service._stream_errors_as_audio = False
    monkeypatch.setattr(service, "_get_adapter", AsyncMock(return_value=adapter))
    return service, seen


@pytest.mark.asyncio
async def test_mix_voice_reaches_adapter_as_recipe(monkeypatch):
    service, seen = _service(monkeypatch, "kokoro")
    req = OpenAISpeechRequest(model="kokoro", input="hi", voice="mix:starter-grace", response_format="wav")
    _ = [c async for c in service.generate_speech(req, user_id=1)]
    assert seen["voice"] == "af_nicole+af_aoede(0.2)"


@pytest.mark.asyncio
async def test_mix_voice_with_non_kokoro_provider_is_rejected_before_upstream(monkeypatch):
    service, seen = _service(monkeypatch, "openai")
    req = OpenAISpeechRequest(model="tts-1", input="hi", voice="mix:starter-grace")
    with pytest.raises(TTSValidationError):
        _ = [c async for c in service.generate_speech(req, user_id=1, fallback=False)]
    assert "voice" not in seen


@pytest.mark.asyncio
@pytest.mark.parametrize("voice", ["mix:starter-ben", "mix:starter-santa"])
async def test_single_voice_mix_with_non_kokoro_provider_is_rejected_before_upstream(monkeypatch, voice):
    service, seen = _service(monkeypatch, "openai")
    req = OpenAISpeechRequest(model="tts-1", input="hi", voice=voice)
    with pytest.raises(TTSValidationError):
        _ = [c async for c in service.generate_speech(req, user_id=1, fallback=False)]
    assert "voice" not in seen


@pytest.mark.asyncio
async def test_single_voice_mix_reaches_kokoro_adapter(monkeypatch):
    service, seen = _service(monkeypatch, "kokoro")
    req = OpenAISpeechRequest(model="kokoro", input="hi", voice="mix:starter-ben", response_format="wav")
    _ = [c async for c in service.generate_speech(req, user_id=1)]
    assert seen["voice"] == "am_echo(1)"


@pytest.mark.asyncio
async def test_workflow_tts_adapter_forwards_user_id(monkeypatch):
    from tldw_Server_API.app.core.Workflows.adapters.audio.tts import run_tts_adapter

    calls = {}

    class FakeService:
        async def generate_speech(self, req, **kw):
            calls.update(kw)
            yield b"x"

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workflows.adapters.audio.tts.get_tts_service_v2",
        AsyncMock(return_value=FakeService()),
    )
    await run_tts_adapter(
        {"input": "hi", "model": "kokoro", "voice": "mix:starter-grace"}, {"user_id": "7", "step_run_id": "s1"}
    )
    assert calls["user_id"] == 7


class _RecordingService:
    def __init__(self):
        self.calls = {}

    async def generate_speech(self, *args, **kw):
        self.calls.update(kw)
        yield b"x"


@pytest.mark.asyncio
async def test_outputs_service_forwards_user_id(monkeypatch, tmp_path):
    from tldw_Server_API.app.services import outputs_service

    svc = _RecordingService()
    monkeypatch.setattr(outputs_service, "get_tts_service_v2", AsyncMock(return_value=svc))
    await outputs_service._write_tts_audio_file(
        rendered="hi", path=tmp_path / "a.mp3", tts_model="kokoro", tts_voice="mix:starter-grace",
        tts_speed=None, user_id=7,
    )
    assert svc.calls["user_id"] == 7


@pytest.mark.asyncio
async def test_voice_assistant_generate_tts_audio_forwards_user_id(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import voice_assistant

    svc = _RecordingService()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_service_v2.get_tts_service_v2", AsyncMock(return_value=svc)
    )
    await voice_assistant._generate_tts_audio(text="hi", provider="kokoro", voice="mix:starter-grace", user_id=7)
    assert svc.calls["user_id"] == 7


@pytest.mark.asyncio
async def test_voice_assistant_stream_tts_response_forwards_user_id(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import voice_assistant

    svc = _RecordingService()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_service_v2.get_tts_service_v2", AsyncMock(return_value=svc)
    )
    ws = SimpleNamespace(send_json=AsyncMock())
    await voice_assistant._stream_tts_response(
        websocket=ws, text="hi", config={"tts_provider": "kokoro", "tts_voice": "mix:starter-grace"}, user_id=7
    )
    assert svc.calls["user_id"] == 7


@pytest.mark.asyncio
async def test_multi_voice_section_forwards_user_id(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Workflows.adapters.audio import multi_voice_tts

    svc = _RecordingService()
    monkeypatch.setattr(
        "tldw_Server_API.app.core.TTS.tts_service_v2.get_tts_service_v2", AsyncMock(return_value=svc)
    )
    await multi_voice_tts._synthesize_section(
        "hi", "kokoro", "mix:starter-grace", "mp3", 1.0, tmp_path / "s.mp3", provider="kokoro", user_id=7
    )
    assert svc.calls["user_id"] == 7
