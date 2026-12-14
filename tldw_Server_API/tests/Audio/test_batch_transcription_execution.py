"""Provider fidelity and request lifetime at the batch speech HTTP boundary."""

import asyncio
import io
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from tldw_Server_API.app.api.v1.endpoints.audio import audio_transcriptions as endpoint
from tldw_Server_API.app.api.v1.endpoints.audio.audio import router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Files
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as lib
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter as adapters
from tldw_Server_API.app.core.Usage import audio_quota, concurrency_quota


def _wav() -> bytes:
    """Return a short valid mono clip."""
    clip = io.BytesIO()
    sf.write(clip, np.zeros(1600), 16000, format="WAV")
    return clip.getvalue()


@pytest.fixture
async def batch_client(monkeypatch: pytest.MonkeyPatch, bypass_api_limits: Any) -> AsyncIterator[AsyncClient]:
    """Mount the production routes with local quota accounting and no model downloads."""
    key = "test-api-key-1234567890"
    for name, value in {
        "TEST_MODE": "true",
        "AUTH_MODE": "single_user",
        "SINGLE_USER_API_KEY": key,
        "SINGLE_USER_TEST_API_KEY": key,
        "SINGLE_USER_FIXED_ID": "1",
    }.items():
        monkeypatch.setenv(name, value)
    app = FastAPI()
    app.include_router(router, prefix="/audio")
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="single_user")

    @app.get("/health")
    async def health() -> bool:
        return True

    for method in ("can_start_job", "consume_daily_minutes"):
        monkeypatch.setattr(audio_quota, method, AsyncMock(return_value=(True, None)))
    for method in ("increment_jobs_started", "finish_job"):
        monkeypatch.setattr(audio_quota, method, AsyncMock(return_value=None))
    monkeypatch.setattr(audio_quota, "get_job_heartbeat_interval_seconds", lambda: 0.005)
    monkeypatch.setattr(audio_quota, "get_limits_for_user", AsyncMock(return_value={}))
    monkeypatch.setattr(lib, "convert_to_wav", lambda path, **kwargs: path)
    monkeypatch.setattr(Audio_Files, "check_transcription_model_status", lambda model: {"available": True})
    registry = adapters.SttProviderRegistry()
    monkeypatch.setattr(adapters, "get_stt_provider_registry", lambda: registry)
    monkeypatch.setattr(registry, "list_capabilities", lambda **kwargs: [])
    monkeypatch.setattr(registry, "get_status", lambda provider: "available")
    with bypass_api_limits(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers={"X-API-KEY": key}
        ) as client:
            yield client


async def _request(client: AsyncClient, route: str, model: str) -> Response:
    """Submit a new batch request to the shared REST implementation."""
    return await client.post(
        f"/audio/{route}",
        files={"file": ("speech.wav", _wav(), "audio/wav")},
        data={"model": model, "response_format": "json"},
    )


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "provider"), [("parakeet-standard", "parakeet"), ("qwen2audio", "qwen2audio"), ("qwen", "qwen2audio")]
)
async def test_explicit_failure_never_loads_whisper(
    monkeypatch: pytest.MonkeyPatch, batch_client: AsyncClient, model: str, provider: str
) -> None:
    """A selected adapter cannot substitute Whisper after a provider failure."""
    failed = Mock(side_effect=RuntimeError("offline provider"))
    whisper = Mock(side_effect=AssertionError("unexpected secondary inference"))
    monkeypatch.setattr(lib, f"speech_to_text_{provider}", failed)
    monkeypatch.setattr(lib, "get_whisper_model", whisper)
    response = await _request(batch_client, "transcriptions", model)
    whisper.assert_not_called()
    failed.assert_called_once()
    assert response.status_code == 500, response.text
    assert response.json()["detail"]["status"] == "transient_failure"
    assert response.json()["detail"]["provider"] == provider


@pytest.mark.unit
@pytest.mark.parametrize("model", ["qwen2audio", "parakeet-standard"])
def test_legacy_fallback_reports_actual_execution_and_never_retries_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str
) -> None:
    """Legacy callers retain timed Whisper output only for ordinary provider failures."""
    clip = tmp_path / "speech.wav"
    clip.write_bytes(_wav())
    provider = "parakeet" if model.startswith("parakeet") else "qwen2audio"
    failed = Mock(side_effect=lib.TranscriptionCancelled("stop"))
    monkeypatch.setattr(lib, f"speech_to_text_{provider}", failed)
    segment = SimpleNamespace(start=0.01, end=0.09, text="fallback")
    whisper = Mock()
    whisper.return_value.transcribe.return_value = ([segment], SimpleNamespace(language="en", language_probability=1.0))
    monkeypatch.setattr(lib, "get_whisper_model", whisper)
    timed = Mock()
    monkeypatch.setattr(lib, "log_histogram", timed)
    with pytest.raises(lib.TranscriptionCancelled):
        lib.speech_to_text(clip, whisper_model=model, base_dir=tmp_path, persist_segments=False)
    whisper.assert_not_called()
    failed.side_effect = RuntimeError("offline")
    result = lib.speech_to_text(clip, whisper_model=model, base_dir=tmp_path, persist_segments=False)
    whisper.assert_called_once()
    assert whisper.call_args.args[0] == "distil-large-v3"
    assert result[0]["Text"].startswith("This text was transcribed using whisper model: distil-large-v3")
    assert (result[0]["start_seconds"], result[0]["end_seconds"]) == (0.01, 0.09)
    assert result[0]["metadata"] == {
        "provider": "faster-whisper",
        "model": "distil-large-v3",
        "fallback_from": provider,
    }
    assert timed.call_args.kwargs["labels"]["model"] == "distil-large-v3"
    assert timed.call_args.kwargs["labels"]["provider"] == "faster-whisper"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "model"), [("translations", "whisper-1"), ("transcriptions", "qwen2audio")])
@pytest.mark.parametrize("cancel_at", [None, "conversion", "inference"])
async def test_workers_hold_files_and_slot_until_exit(
    monkeypatch: pytest.MonkeyPatch, batch_client: AsyncClient, route: str, model: str, cancel_at: str | None
) -> None:
    """Health, heartbeats, files and admission remain live through cancellation."""
    loop = asyncio.get_running_loop()
    request_thread = threading.get_ident()
    entered = asyncio.Queue()
    resume = threading.Event()
    paths = []
    stages = []
    heartbeat = asyncio.Event()

    async def pulse(user_id: int) -> None:
        heartbeat.set()

    monkeypatch.setattr(audio_quota, "heartbeat_jobs", pulse)
    release = AsyncMock()
    slot = SimpleNamespace(release=release)
    acquire = AsyncMock(side_effect=[slot, concurrency_quota.ConcurrencyQuotaExceeded(1, None)])
    monkeypatch.setattr(concurrency_quota, "acquire_slot", acquire)

    def pause(stage: str) -> None:
        stages.append(stage)
        assert threading.get_ident() != request_thread, stage
        resume.clear()
        loop.call_soon_threadsafe(entered.put_nowait, stage)
        assert resume.wait(5), stage

    def convert(path: str, **kwargs: Any) -> str:
        paths.extend([Path(path), Path(path).with_suffix(".canonical.wav")])
        paths[1].write_bytes(paths[0].read_bytes())
        pause("conversion")
        return str(paths[1])

    def decode(path: str) -> tuple[list[float], int]:
        assert threading.get_ident() != request_thread
        stages.append("decode")
        return [0.0], 16000

    def infer(self: Any, path: str, **kwargs: Any) -> dict[str, Any]:
        assert Path(path) == paths[1]
        assert kwargs["task"] == ("translate" if route == "translations" else "transcribe")
        pause("inference")
        return {"text": "speech", "language": "en"}

    monkeypatch.setattr(lib, "convert_to_wav", convert)
    monkeypatch.setattr(endpoint.sf, "info", Mock(side_effect=RuntimeError("use decoder")))
    monkeypatch.setattr(endpoint.sf, "read", decode)
    adapter = adapters.FasterWhisperAdapter if model == "whisper-1" else adapters.Qwen2AudioAdapter
    monkeypatch.setattr(adapter, "transcribe_batch", infer)
    request = asyncio.create_task(_request(batch_client, route, model))
    try:
        for stage in ("conversion", "inference"):
            reached = asyncio.create_task(entered.get())
            done, _ = await asyncio.wait([request, reached], timeout=5, return_when=asyncio.FIRST_COMPLETED)
            if reached not in done:
                reached.cancel()
            if request in done:
                pytest.fail(f"request exited before {stage}: {(await request).text}")
            assert reached in done and reached.result() == stage
            if stage == cancel_at:
                request.cancel()
                await asyncio.sleep(0)
                request.cancel()
            heartbeat.clear()
            assert (await batch_client.get("/health")).status_code == 200
            await asyncio.wait_for(heartbeat.wait(), timeout=1)
            assert all(p.exists() for p in paths)
            assert not request.done()
            release.assert_not_awaited()
            audio_quota.finish_job.assert_not_awaited()
            if stage == cancel_at:
                assert (await _request(batch_client, route, model)).status_code == 429
                break
            resume.set()
    finally:
        resume.set()
        await asyncio.gather(request, return_exceptions=True)
    if cancel_at:
        assert request.cancelled()
    else:
        assert request.result().json()["text"] == "speech"
    assert stages == (["conversion"] if cancel_at == "conversion" else ["conversion", "decode", "inference"])
    assert not any(p.exists() for p in paths)
    release.assert_awaited_once()
    audio_quota.finish_job.assert_awaited_once()


@pytest.mark.unit
def test_explicit_mlx_does_not_run_standard_parakeet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An explicitly selected MLX model must not be relabelled from a standard model."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx

    clip = tmp_path / "speech.wav"
    clip.write_bytes(_wav())
    monkeypatch.setattr(mlx, "check_mlx_available", lambda: False)
    standard = Mock(side_effect=AssertionError("unexpected NeMo load"))
    monkeypatch.setattr(lib, "_load_audio_for_parakeet_nemo", standard)
    with pytest.raises(lib.STTTranscriptionError, match="MLX"):
        adapters.ParakeetAdapter().transcribe_batch(str(clip), model="parakeet-mlx", base_dir=tmp_path)
    standard.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_batch_stage_does_not_start_after_scope_cancellation() -> None:
    """An already cancelled request must never schedule a second worker."""
    from anyio import CancelScope

    worker = Mock()
    with CancelScope() as scope:
        scope.cancel()
        await endpoint._run_batch_stage(worker)
    worker.assert_not_called()
