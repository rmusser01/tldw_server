"""Whisper aliases must reach the same model across transcription entry points."""

import io
import wave
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.audio import audio_health, audio_streaming, audio_transcriptions
from tldw_Server_API.app.core.Audio import transcription_service
from tldw_Server_API.app.core.Audio.whisper_models import normalize_whisper_model
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Files,
    stt_provider_adapter,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
    Audio_Transcription_Lib as stt,
)
from tldw_Server_API.app.core.Usage import audio_quota

_TURBO = "deepdml/faster-whisper-large-v3-turbo-ct2"


@pytest.fixture(params=["live", "missing"])
def size_catalog(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Exercise both cached lookups without retaining a test catalog between cases."""
    if request.param == "missing":
        monkeypatch.delattr(stt.WhisperModel, "valid_model_sizes")
    lookups = (transcription_service._valid_whisper_model_sizes, stt._valid_whisper_model_sizes_for_jobs)
    for lookup in lookups:
        lookup.cache_clear()
    yield
    for lookup in lookups:
        lookup.cache_clear()


@pytest.fixture
def stt_client(
    monkeypatch: pytest.MonkeyPatch, bypass_api_limits: Any
) -> Iterator[tuple[TestClient, list[tuple[str, str]]]]:
    """Use real routes and provider selection, recording adapter inputs without loading models."""
    calls: list[tuple[str, str]] = []

    def adapter(provider: str) -> SimpleNamespace:
        def transcribe(path: str, *, model: str, **kwargs: Any) -> dict[str, Any]:
            calls.append((provider, model))
            return {"text": "spoken", "segments": [], "language": "en"}

        return SimpleNamespace(transcribe_batch=transcribe)

    registry = stt_provider_adapter.SttProviderRegistry()
    monkeypatch.setattr(registry, "get_adapter", adapter)
    monkeypatch.setattr(registry, "list_capabilities", lambda **kwargs: [])
    monkeypatch.setattr(stt_provider_adapter, "get_stt_provider_registry", lambda: registry)
    monkeypatch.setattr(
        Audio_Files, "check_transcription_model_status", lambda model: {"available": True, "model": model}
    )
    monkeypatch.setattr(stt, "convert_to_wav", lambda path, *args, **kwargs: path)
    for name in ("can_start_job", "consume_daily_minutes"):
        monkeypatch.setattr(audio_quota, name, AsyncMock(return_value=(True, None)))
    for name in ("increment_jobs_started", "finish_job"):
        monkeypatch.setattr(audio_quota, name, AsyncMock(return_value=None))

    app = FastAPI()
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="listener")
    app.include_router(audio_transcriptions.router)
    app.include_router(audio_health.router)
    with bypass_api_limits(app), TestClient(app) as client:
        yield client, calls


def _silence() -> bytes:
    data = io.BytesIO()
    with wave.open(data, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
        audio.writeframes(bytes(3200))
    return data.getvalue()


def _transcription_paths(
    stt_client: tuple[TestClient, list[tuple[str, str]]], requested: str
) -> tuple[list[tuple[str, str]], dict[str, Any], tuple[str, str, str]]:
    client, calls = stt_client
    rest = client.post(
        "/transcriptions",
        files={"file": ("sample.wav", _silence(), "audio/wav")},
        data={"model": requested},
    )
    assert rest.status_code == 200, rest.text
    health = client.get("/transcriptions/health", params={"model": requested})
    assert health.status_code == 200, health.text
    stream = audio_streaming._resolve_audio_chat_streaming_model(
        raw_model=requested,
        variant_override=None,
        current_model="whisper",
        current_variant="standard",
        current_whisper_model_size="small",
    )
    stt.run_stt_job_via_registry("sample.wav", requested, "en")
    return calls, health.json(), stream


@pytest.mark.integration
@pytest.mark.usefixtures("size_catalog")
@pytest.mark.parametrize(
    "requested, expected",
    [
        ("tiny", "tiny"),
        ("distil-large-v3", "distil-large-v3"),
        ("distil-large-v2", "distil-large-v2"),
        ("whisper-tiny", "tiny"),
        ("distil-whisper-large-v3", "distil-large-v3"),
        ("WHISPER-TINY-CT2", "tiny"),
        ("whisper-distil-medium.en-ct2", "distil-medium.en"),
        ("whisper-distil-small.en-ct2", "distil-small.en"),
        ("Org/Whisper-Tiny-CT2", "Org/Whisper-Tiny-CT2"),
        ("whisper-1", "large-v3"),
        ("whisper-large-v3-turbo", _TURBO),
        ("whisper-large-v3-turbo-ct2", _TURBO),
        ("large-v3-turbo", _TURBO),
        ("whisper-missing-ct2", "large-v3"),
        ("missing", "large-v3"),
    ],
)
def test_whisper_alias_reaches_each_transcription_path(
    stt_client: tuple[TestClient, list[tuple[str, str]]], requested: str, expected: str
) -> None:
    calls, health, stream = _transcription_paths(stt_client, requested)
    assert calls == [("faster-whisper", expected), ("faster-whisper", expected)]
    assert health["provider"] == "whisper"
    assert health["model"] == expected
    assert stream == ("whisper", "standard", expected)


@pytest.mark.integration
@pytest.mark.parametrize(
    "requested,provider",
    [
        ("whisper-canary-ct2", "canary"),
        ("parakeet-whisper-tiny-mlx", "parakeet"),
        ("Qwen/Qwen3-ASR-0.6B", "qwen3-asr"),
    ],
)
def test_provider_selection_precedes_whisper_aliases(
    stt_client: tuple[TestClient, list[tuple[str, str]]], requested: str, provider: str
) -> None:
    calls, health, stream = _transcription_paths(stt_client, requested)
    assert calls == [(provider, requested), (provider, requested)]
    assert health["provider"] == provider
    assert health["model"] == requested
    assert stream[0] == provider
    assert stream[2] == "small"


@pytest.mark.unit
@pytest.mark.parametrize(
    "requested, expected",
    [
        (" custom ", "custom"),
        ("Whisper-CUSTOM-CT2", "custom"),
        ("tiny", "large-v3"),
        ("whisper-tiny-ct2", "large-v3"),
        ("Org/Whisper-1", "Org/Whisper-1"),
        ("", "large-v3"),
        (None, "large-v3"),
    ],
)
def test_custom_live_catalog_is_authoritative(
    monkeypatch: pytest.MonkeyPatch, requested: str | None, expected: str
) -> None:
    monkeypatch.setattr(transcription_service, "_valid_whisper_model_sizes", lambda: {"custom"})
    monkeypatch.setattr(stt, "_valid_whisper_model_sizes_for_jobs", lambda: {"custom"})
    assert transcription_service._map_openai_audio_model_to_whisper(requested) == expected
    assert stt._map_openai_audio_model_to_whisper_for_jobs(requested) == expected


@pytest.mark.unit
def test_default_sizes_and_empty_catalog_preserve_direct_identifiers() -> None:
    assert normalize_whisper_model("  Tiny.en ") == "tiny.en"
    assert normalize_whisper_model("custommodel", ["CustomModel"]) == "CustomModel"
    assert normalize_whisper_model("whisper-distil-large-v2-ct2", []) == "distil-large-v2"
    assert normalize_whisper_model("turbo") == "large-v3"
