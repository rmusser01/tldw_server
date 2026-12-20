"""Exercise provider limits through speech preparation, before adapter invocation."""

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
from tldw_Server_API.app.core.TTS.adapters.base import TTSRequest, TTSResponse
from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter
from tldw_Server_API.app.core.TTS.adapters.qwen3_runtime_remote import RemoteQwenRuntime
from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter
from tldw_Server_API.app.core.TTS.tts_config import TTSConfig
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSTextTooLongError, TTSValidationError
from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
PARAGRAPH = " ".join(f"Sample{i}" for i in range(600))[:5001]


class SpeechFactory:
    """Select a concrete provider by model while recording lookup and synthesis."""

    def __init__(self, provider, config=None, adapter=None):
        self.registry = SimpleNamespace(config=TTSConfig.model_validate(config or {}).model_dump())
        self.provider_key = self.provider_name = provider
        self.adapter = adapter or self
        self.lookups = 0
        self.calls = []

    async def get_adapter_by_model(self, model):
        self.lookups += 1
        return self.adapter

    async def generate(self, request: TTSRequest) -> TTSResponse:
        self.calls.append(request)
        return TTSResponse(audio_data=b"speech", format=request.format)

    async def speak(self, text="Hello", speed=1.0, **options):
        request = OpenAISpeechRequest(
            input=text, speed=speed, model=self.provider_key, voice="alloy", stream=False, **options,
        )
        service = TTSServiceV2(factory=self)
        return b"".join([part async for part in service.generate_speech(request, fallback=False)])


@pytest.mark.parametrize("provider,text,speed", [("kokoro", PARAGRAPH, 1.0), ("openai", "Hello", 3.5)])
async def test_provider_allows_input_beyond_generic_limits(provider, text, speed):
    factory = SpeechFactory(provider)
    assert await factory.speak(text, speed) == b"speech"
    assert [(call.text, call.speed) for call in factory.calls] == [(text, speed)]


@pytest.mark.parametrize(
    "provider,text,speed,config",
    [
        ("openai", PARAGRAPH, 1.0, {}),
        ("kokoro", "Hello", 2.5, {}),
        ("kokoro", PARAGRAPH, 1.0, {"max_text_length": 5000, "providers": {"kokoro": {"max_text_length": 6000}}}),
        ("openai", PARAGRAPH, 1.0, {"max_text_length": 6000}),
        ("kokoro", "Hello", 1.0, {"providers": {"kokoro": {"max_text_length": 4}}}),
        ("openai", "Hello", 2.0, {"providers": {"openai": {"max_speed": 1.5}}}),
        ("openai", "Hello", 2.0, {"max_speed": 1.5}),
        ("openai", "Hello", 0.5, {"providers": {"openai": {"min_speed": 0.75}}}),
        ("openai", "Hello", 0.5, {"min_speed": 0.75}),
        ("openai", "你好", 1.0, {"max_text_bytes": 5}),
        ("openai", "你好", 1.0, {"providers": {"openai": {"max_text_bytes": 5}}}),
    ],
)
async def test_global_and_resolved_limits_stop_synthesis(provider, text, speed, config):
    factory = SpeechFactory(provider, config)
    with pytest.raises(TTSValidationError):
        await factory.speak(text, speed)
    assert not factory.calls


async def test_global_limit_precedes_saved_mix_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject overlong text before fetching an account's stored voice recipe."""
    async def unexpected_lookup(voice: str, user_id: int | None) -> str:
        pytest.fail("A globally oversized input must not load a voice mix")

    monkeypatch.setattr("tldw_Server_API.app.core.TTS.tts_service_v2.resolve_mix_voice", unexpected_lookup)
    service = TTSServiceV2(factory=SpeechFactory("kokoro", {"max_text_length": 4}))
    request = OpenAISpeechRequest(input="Hello", model="kokoro", voice="mix:saved", stream=False)
    with pytest.raises(TTSTextTooLongError):
        _ = [part async for part in service.generate_speech(request, user_id=1, fallback=False)]


async def test_empty_text_stops_before_adapter_lookup():
    factory = SpeechFactory("openai")
    with pytest.raises(TTSValidationError):
        await factory.speak("   ")
    assert not factory.lookups


@pytest.fixture
def decoded(monkeypatch):
    calls = []
    original = base64.b64decode

    def record(value, *args, **kwargs):
        calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(base64, "b64decode", record)
    return calls


def _reference():
    stream = io.BytesIO()
    sf.write(stream, np.zeros(16000), 16000, format="WAV")
    return base64.b64encode(stream.getvalue()).decode("ascii")


async def test_echo_byte_limit_is_independent_of_character_count():
    factory = SpeechFactory("echo_tts")
    text = "天地玄黄" * 64
    reference = _reference()
    assert await factory.speak(text[:-1], voice_reference=reference, response_format="wav") == b"speech"
    with pytest.raises(TTSValidationError):
        await factory.speak(text, voice_reference=reference, response_format="wav")
    assert len(factory.calls) == 1


async def test_index_materializes_the_validated_emotion_once(decoded, tmp_path):
    emotion = base64.b64encode(b"emotion").decode("ascii")
    observed = []

    def infer(speaker, text, output, **kwargs):
        observed.append(Path(kwargs["emo_audio_prompt"]).read_bytes())
        return 22050, np.zeros(128, dtype=np.int16)

    adapter = IndexTTS2Adapter({"model_dir": str(tmp_path)})
    adapter._initialized = True
    adapter._engine = SimpleNamespace(infer=infer)
    factory = SpeechFactory("index_tts", adapter=adapter)
    await factory.speak(voice_reference=_reference(), response_format="wav", extra_params={"emo_audio_reference": emotion})
    assert observed == [b"emotion"]
    assert decoded.count(emotion) == 1


@pytest.mark.parametrize("size_kb", [1, 257])
async def test_local_clone_decodes_once_and_remote_retains_json(decoded, size_kb):
    source = b"P" * (size_kb * 1024)
    encoded = base64.b64encode(source).decode("ascii")
    prompt = {"format": "qwen3_tts_prompt_v1", "data_b64": encoded}
    config = {"providers": {"qwen3_tts": {"voice_clone_prompt_max_kb": size_kb, "runtime": "upstream"}}}
    factory = SpeechFactory("qwen3_tts", config)
    await factory.speak(
        voice_reference=_reference(), response_format="pcm",
        extra_params={"voice_clone_prompt": prompt, "reference_text": "test"},
    )
    (request,) = factory.calls
    adapter = Qwen3TTSAdapter({"device": "cpu", "runtime": "upstream"})
    observed = []

    def generate_voice_clone(text, voice_clone_prompt, **kwargs):
        observed.append(voice_clone_prompt)
        return np.zeros(128, dtype=np.int16)

    async def pipeline(model_id):
        return SimpleNamespace(generate_voice_clone=generate_voice_clone)

    adapter._get_pipeline = pipeline
    adapter._resolve_torch_dtype = lambda: "float32"
    model = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    await adapter._generate_pcm_for_text(request, model, request.text)
    assert observed == [source]
    assert decoded.count(encoded) == 1

    runtime = RemoteQwenRuntime({"base_url": "http://127.0.0.1:8001/v1/audio/speech"})
    payload = runtime._build_payload(request, resolved_model=model, mode="voice_clone")
    assert json.loads(json.dumps(payload))["extra_body"]["voice_clone_prompt"] == prompt
