"""TTS model aliases must resolve consistently without changing per-transport defaults."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.Audio import tts_service
from tldw_Server_API.app.core.TTS import tts_request_resolution as resolution
from tldw_Server_API.app.core.TTS import tts_service_v2
from tldw_Server_API.app.core.TTS.adapter_registry import _TTS_PROVIDER_ALIASES, TTSAdapterFactory
from tldw_Server_API.app.core.TTS.speech_schemas import OpenAISpeechRequest
from tldw_Server_API.app.services import audiobook_jobs_worker as audiobook

pytestmark = pytest.mark.unit


def _assert_inference(model: str, expected: str) -> None:
    """Check routing where each caller consumes the model, including HTTP sanitization."""
    request = OpenAISpeechRequest(model=model, input="Hello")
    assert tts_service._sanitize_speech_request(request, request_id=None) == expected, model
    stream = resolution.resolve_tts_request_defaults(provider=None, model=model, voice=None)
    assert stream.provider == expected, model
    provider, _, _ = audiobook._resolve_audiobook_generation_defaults(None, model, None)
    assert provider == expected, model


def test_all_registered_models_and_provider_aliases_precede_prefix_matching(configured_defaults) -> None:
    routes = {**_TTS_PROVIDER_ALIASES, **TTSAdapterFactory.MODEL_PROVIDER_MAP}
    for model, provider in routes.items():
        _assert_inference(f"  {model.upper()}  ", provider.value)


@pytest.mark.parametrize(
    "provider,models",
    [
        ("openai", ("tts-1", "tts-1-hd", "gpt-4o-mini-tts", "oai")),
        ("kitten_tts", ("kitten_tts-v2", "kitten-tts-v2", "kittentts-v2", "KittenML/kitten-tts-next")),
        ("kokoro", ("kokoro-v2",)),
        ("higgs", ("Higgs-new",)),
        ("dia", ("Dia-v2",)),
        ("chatterbox", ("chatterbox-local",)),
        ("vibevoice", ("vibevoice-local",)),
        ("vibevoice_realtime", ("vibevoice-realtime-0.5b",)),
        ("neutts", ("neutts-custom",)),
        ("elevenlabs", ("eleven_flash_v2",)),
        ("fish_s2", ("fish-s2-dev", "fish_s2_local", "FishAudio/S2-new", "s2-pro")),
        ("omnivoice", ("omnivoice-V2", "omni-voice-V2", "omni_voice-V2")),
        ("index_tts", ("index_tts-v2", "IndexTTS2")),
        ("supertonic2", ("Supertonic2-local", "supertonic-2-local", "tts-supertonic2-new")),
        ("supertonic", ("supertonic-custom", "tts-supertonic-local")),
        ("pocket_tts_cpp", ("pocket_tts_cpp-v2", "pocket-tts-cpp-local")),
        ("pocket_tts", ("pocket", "pocket-small", "pocket-tts-v2", "pocket_tts-v2")),
        ("audio_cpp", ("audio_cpp:pocket-tts", "audio-cpp/pocket-tts")),
        ("echo_tts", ("echo-tts-next", "echo_tts_next", "Jordand/echo-tts-local")),
        ("qwen3_tts", ("Qwen3_TTS-local", "qwen3-tts-new", "Qwen/Qwen3-TTS-next")),
        ("lux_tts", ("lux_tts",)),
    ],
)
def test_model_families_agree_across_speech_streams_and_audiobooks(configured_defaults, provider, models):
    for model in models:
        _assert_inference(f" {model} ", provider)


@pytest.mark.parametrize("model", [None, "", "   ", "Vendor/Unknown"])
def test_no_provider_is_guessed_for_empty_or_unknown_models(model):
    assert resolution.infer_tts_provider_from_model(model) is None


@pytest.fixture
def configured_defaults(monkeypatch):
    cfg = SimpleNamespace(default_provider="openai", default_voice="shimmer", strict_validation=False)
    monkeypatch.setattr(resolution, "get_tts_config", lambda: cfg)
    monkeypatch.setattr(tts_service, "get_tts_config", lambda: cfg)


def test_unknown_model_retains_transport_specific_defaults(configured_defaults):
    model = "Vendor/Unknown"
    request = OpenAISpeechRequest(model=model, input="Hello")
    with pytest.raises(HTTPException) as error:
        tts_service._sanitize_speech_request(request, request_id=None)
    assert error.value.status_code == 404
    stream = resolution.resolve_tts_request_defaults(provider=None, model=model, voice=None)
    assert (stream.provider, stream.model, stream.voice) == ("openai", model, "shimmer")
    assert audiobook._resolve_audiobook_generation_defaults(None, model, None) == (
        "kitten_tts",
        "KittenML/kitten-tts-nano-0.8",
        "Bella",
    )


def test_explicit_backend_bypasses_http_inference_and_omni_default(configured_defaults):
    request = OpenAISpeechRequest(model="omni_voice", input="Hello", backend="Vendor/Gateway")
    assert tts_service._sanitize_speech_request(request, request_id=None) is None
    assert request.voice == "af_heart"
    inferred = OpenAISpeechRequest(model="omni_voice", input="Hello")
    assert tts_service._sanitize_speech_request(inferred, request_id=None) == "omnivoice"
    assert inferred.voice == "auto"


@pytest.fixture
def generated(monkeypatch):
    calls = []

    async def generate_speech(request, *, provider, **kwargs):
        calls.append((provider, request.model, request.voice))
        yield b"audio"

    monkeypatch.setattr(tts_service_v2, "_service_instance", SimpleNamespace(generate_speech=generate_speech))
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model,voice,expected",
    [
        (None, "Qwen/Qwen3-TTS-next", None, ("qwen3_tts", "Bella")),
        (None, "pocket-tts-cpp-local", None, ("pocket_tts_cpp", "clone_required")),
        ("kokoro", "fish-s2-pro", None, ("kokoro", "af_heart")),
        ("openai", "Supertonic2", "chosen", ("openai", "chosen")),
    ],
)
async def test_audiobook_generation_keeps_voice_and_explicit_provider(generated, provider, model, voice, expected):
    expected_provider, expected_voice = expected
    await audiobook._generate_tts_audio(
        text="Hello",
        model=model,
        provider=provider,
        backend=None,
        allow_fallback=None,
        voice=voice,
        speed=None,
        response_format="mp3",
        user_id=1,
    )
    assert generated == [(expected_provider, model, expected_voice)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model,voice,expected",
    [
        (None, "Qwen/Qwen3-TTS-next", None, ("qwen3_tts", "Bella")),
        (None, "tts-supertonic2-new", "chosen", ("supertonic2", "chosen")),
        (None, "pocket-tts-cpp-local", None, ("pocket_tts_cpp", "Bella")),
        ("kokoro", "fish-s2-pro", None, ("kokoro", "af_heart")),
        (None, "Vendor/Unknown", None, ("openai", "shimmer")),
    ],
)
async def test_websocket_credentials_and_generation_use_the_same_provider(
    monkeypatch, configured_defaults, generated, provider, model, voice, expected
):
    from tldw_Server_API.app.api.v1.endpoints import audio
    from tldw_Server_API.app.core.Audio import streaming_service
    from tldw_Server_API.app.core.Usage import audio_quota
    from tldw_Server_API.tests.Audio.test_ws_tts_endpoint import DummyWebSocket, _resolved_tts_credential_scope

    expected_provider, expected_voice = expected
    credentials = []

    def scope(**kwargs):
        credentials.append((kwargs["provider"], kwargs["model"]))
        return _resolved_tts_credential_scope()

    monkeypatch.setattr(streaming_service, "_audio_ws_authenticate", AsyncMock(return_value=(True, 1)))
    monkeypatch.setattr(audio_quota, "can_start_stream", AsyncMock(return_value=(True, None)))
    monkeypatch.setattr(audio_quota, "finish_stream", AsyncMock(return_value=None))
    monkeypatch.setattr(tts_service, "tts_provider_credential_scope", scope)
    socket = DummyWebSocket({"text": "Hello", "provider": provider, "model": model, "voice": voice})
    await audio.websocket_tts(socket, token=None)
    assert credentials == [(expected_provider, model)]
    assert generated == [(expected_provider, model, expected_voice)]
    assert socket.sent_bytes == [b"audio"]
