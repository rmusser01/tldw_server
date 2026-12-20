"""Provider fidelity and request lifetime at the batch speech HTTP boundary."""

import asyncio
import io
import threading
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
from tldw_Server_API.app.core.Usage import audio_quota, concurrency_quota


def _wav() -> bytes:
    """Return a short valid mono clip."""
    clip = io.BytesIO()
    sf.write(clip, np.zeros(1600), 16000, format="WAV")
    return clip.getvalue()


@dataclass
class JobActivity:
    """Per-request accounting observed by the audio quota hooks."""

    started: list[int] = field(default_factory=list)
    finished: list[int] = field(default_factory=list)
    minutes: list[float] = field(default_factory=list)
    heartbeat: asyncio.Event = field(default_factory=asyncio.Event)

    async def start(self, user_id: int) -> None:
        self.started.append(user_id)

    async def finish(self, user_id: int) -> None:
        self.finished.append(user_id)

    async def pulse(self, user_id: int) -> None:
        if user_id in self.started and user_id not in self.finished:
            self.heartbeat.set()

    async def consume(self, user_id: int, minutes: float, *, operation_id: str | None = None) -> tuple[bool, None]:
        self.minutes.append(minutes)
        return True, None


@pytest.fixture
def jobs(monkeypatch: pytest.MonkeyPatch) -> JobActivity:
    """Keep usage local and enforce one real transcription lease per user."""
    activity = JobActivity()

    async def limits(user_id: int) -> dict[str, float]:
        return {}

    async def quota(user_id: int | None, key: str) -> int | None:
        return 1 if key == endpoint.TRANSCRIPTIONS_KEY else None

    governor = MemoryResourceGovernor(policy_loader=concurrency_quota._QuotaPolicies())
    monkeypatch.setattr(concurrency_quota, "_governor", governor)
    monkeypatch.setattr(concurrency_quota, "user_quota", quota)
    monkeypatch.setattr(audio_quota, "get_limits_for_user", limits)
    monkeypatch.setattr(audio_quota, "consume_daily_minutes", activity.consume)
    monkeypatch.setattr(audio_quota, "increment_jobs_started", activity.start)
    monkeypatch.setattr(audio_quota, "finish_job", activity.finish)
    monkeypatch.setattr(audio_quota, "heartbeat_jobs", activity.pulse)
    monkeypatch.setattr(audio_quota, "get_job_heartbeat_interval_seconds", lambda: 0.005)
    return activity


@pytest.fixture
async def batch_client(
    monkeypatch: pytest.MonkeyPatch, bypass_api_limits: Any, jobs: JobActivity
) -> AsyncIterator[AsyncClient]:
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
@pytest.mark.parametrize("invalid_segment", [None, "malformed", {}, {"text": 7}])
async def test_explicit_failure_never_loads_whisper(
    monkeypatch: pytest.MonkeyPatch,
    batch_client: AsyncClient,
    model: str,
    provider: str,
    invalid_segment: Any,
) -> None:
    """Provider errors and corrupt segments must fail without a partial transcript or fallback."""
    attempted: list[str] = []

    def offline(audio_file_path: str, **kwargs: Any) -> list[Any]:
        attempted.append(audio_file_path)
        if invalid_segment is None:
            raise RuntimeError("offline provider")
        return [{"Text": "partial"}, invalid_segment]

    def unexpected_whisper(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Explicit provider failure triggered secondary Whisper inference")

    monkeypatch.setattr(lib, f"speech_to_text_{provider}", offline)
    monkeypatch.setattr(lib, "get_whisper_model", unexpected_whisper)
    response = await _request(batch_client, "transcriptions", model)
    assert len(attempted) == 1
    assert response.status_code == 500, response.text
    assert response.json()["detail"]["status"] == "transient_failure"
    assert response.json()["detail"]["provider"] == provider


@pytest.mark.unit
def test_whisper_segment_keeps_optional_word_times_and_postprocessing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain timing aliases and avoid processing absent or unrequested word details."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Custom_Vocabulary

    monkeypatch.setattr(Audio_Custom_Vocabulary, "postprocess_text_if_enabled", str.upper)
    word = SimpleNamespace(start=0.01, end=None, text=" sample ")
    segment = SimpleNamespace(start=0.01, end=0.09, text=" sample ", words=[word])
    expected = {"start_seconds": 0.01, "end_seconds": 0.09, "Time_Start": 0.01, "Time_End": 0.09, "Text": "SAMPLE"}
    assert lib._whisper_segment_payload(segment, word_timestamps=False) == expected
    assert lib._whisper_segment_payload(segment, word_timestamps=True) == {
        **expected, "words": [{"start": 0.01, "end": None, "word": "sample"}],
    }
    segment.words = [SimpleNamespace(start="invalid", end=0.02, word="sample")]
    assert lib._whisper_segment_payload(segment, word_timestamps=True) == expected


@pytest.mark.unit
@pytest.mark.parametrize("model", ["qwen2audio", "parakeet-standard"])
def test_legacy_fallback_reports_actual_execution_and_never_retries_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str
) -> None:
    """Legacy callers retain timed Whisper output only for ordinary provider failures."""
    clip = tmp_path / "speech.wav"
    clip.write_bytes(_wav())
    provider = "parakeet" if model.startswith("parakeet") else "qwen2audio"
    failure: Exception = lib.TranscriptionCancelled("stop")
    loaded: list[str] = []
    timings: list[dict[str, str]] = []

    def offline(**kwargs: Any) -> None:
        raise failure

    def transcribe(path: str, **kwargs: Any) -> tuple[list[SimpleNamespace], SimpleNamespace]:
        segment = SimpleNamespace(start=0.01, end=0.09, text="fallback")
        return [segment], SimpleNamespace(language="en", language_probability=1.0)

    def load_whisper(name: str, *args: Any, **kwargs: Any) -> SimpleNamespace:
        loaded.append(name)
        return SimpleNamespace(transcribe=transcribe)

    def record(name: str, seconds: float, *, labels: dict[str, str]) -> None:
        if name == "speech_to_text_duration":
            timings.append(labels)

    monkeypatch.setattr(lib, f"speech_to_text_{provider}", offline)
    monkeypatch.setattr(lib, "get_whisper_model", load_whisper)
    monkeypatch.setattr(lib, "log_histogram", record)
    with pytest.raises(lib.TranscriptionCancelled):
        lib.speech_to_text(clip, whisper_model=model, base_dir=tmp_path, persist_segments=False)
    assert not loaded
    failure = RuntimeError("offline")
    result = lib.speech_to_text(clip, whisper_model=model, base_dir=tmp_path, persist_segments=False)
    assert loaded == ["distil-large-v3"]
    assert result[0]["Text"].startswith("This text was transcribed using whisper model: distil-large-v3")
    assert (result[0]["start_seconds"], result[0]["end_seconds"]) == (0.01, 0.09)
    assert result[0]["metadata"] == {
        "provider": "faster-whisper",
        "model": "distil-large-v3",
        "fallback_from": provider,
    }
    assert [(entry["model"], entry["provider"]) for entry in timings] == [("distil-large-v3", "faster-whisper")]


@pytest.fixture
def decoded(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Force the metadata fallback and observe SoundFile decoding real PCM off the request thread."""
    request_thread = threading.get_ident()
    paths: list[Path] = []
    read = sf.read

    def unavailable(path: str) -> None:
        assert threading.get_ident() != request_thread
        raise RuntimeError("missing audio metadata")

    def decode(path: str) -> tuple[np.ndarray, int]:
        assert threading.get_ident() != request_thread
        audio, rate = read(path)
        paths.append(Path(path))
        return audio, rate

    monkeypatch.setattr(sf, "info", unavailable)
    monkeypatch.setattr(sf, "read", decode)
    return paths


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "model"), [("translations", "whisper-1"), ("transcriptions", "qwen2audio")])
@pytest.mark.parametrize("cancel_at", [None, "conversion", "inference"])
async def test_workers_hold_files_and_slot_until_exit(
    monkeypatch: pytest.MonkeyPatch,
    batch_client: AsyncClient,
    jobs: JobActivity,
    decoded: list[Path],
    route: str,
    model: str,
    cancel_at: str | None,
) -> None:
    """Health, heartbeats, files and admission remain live through cancellation."""
    loop = asyncio.get_running_loop()
    request_thread = threading.get_ident()
    entered = asyncio.Queue()
    resume = threading.Event()
    paths = []
    stages = []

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

    def infer(self: Any, path: str, **kwargs: Any) -> dict[str, Any]:
        assert decoded == [paths[1]]
        assert Path(path) == paths[1]
        assert kwargs["task"] == ("translate" if route == "translations" else "transcribe")
        pause("inference")
        return {"text": "speech", "language": "en"}

    monkeypatch.setattr(lib, "convert_to_wav", convert)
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
            jobs.heartbeat.clear()
            assert (await batch_client.get("/health")).status_code == 200
            await asyncio.wait_for(jobs.heartbeat.wait(), timeout=1)
            assert all(p.exists() for p in paths)
            assert not request.done()
            assert not jobs.finished
            with pytest.raises(concurrency_quota.ConcurrencyQuotaExceeded):
                await concurrency_quota.acquire_slot(1, endpoint.TRANSCRIPTIONS_KEY, "jobs")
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
    if cancel_at == "conversion":
        assert stages == ["conversion"]
        assert not decoded and not jobs.minutes
    else:
        assert stages == ["conversion", "inference"]
        assert jobs.minutes == pytest.approx([0.1 / 60])
    assert not any(p.exists() for p in paths)
    assert jobs.started == jobs.finished == [1]
    next_slot = await concurrency_quota.acquire_slot(1, endpoint.TRANSCRIPTIONS_KEY, "jobs")
    await next_slot.release()


@pytest.mark.unit
def test_explicit_mlx_does_not_run_standard_parakeet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An explicitly selected MLX model must not be relabelled from a standard model."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Parakeet_MLX as mlx

    clip = tmp_path / "speech.wav"
    clip.write_bytes(_wav())
    monkeypatch.setattr(mlx, "check_mlx_available", lambda: False)

    def standard(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unexpected NeMo load for MLX")

    monkeypatch.setattr(lib, "_load_audio_for_parakeet_nemo", standard)
    with pytest.raises(lib.STTTranscriptionError, match="MLX"):
        adapters.ParakeetAdapter().transcribe_batch(str(clip), model="parakeet-mlx", base_dir=tmp_path)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_batch_stage_does_not_start_after_scope_cancellation() -> None:
    """An already cancelled request must never schedule a second worker."""
    from anyio import CancelScope

    started = threading.Event()
    with CancelScope() as scope:
        scope.cancel()
        await endpoint._run_batch_stage(started.set)
    assert not started.is_set()


@pytest.mark.unit
@pytest.mark.parametrize("provider", ["parakeet", "canary"])
@pytest.mark.parametrize("failure", [lib.TranscriptionCancelled, lib.CancelCheckError])
@pytest.mark.parametrize("use_file", [False, True])
def test_nemo_cancellation_is_terminal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider: str, failure: type[RuntimeError], use_file: bool
) -> None:
    """Cancellation cannot trigger a WAV retry or become a provider error sentinel."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Nemo as nemo

    clip = tmp_path / "speech.wav"
    clip.write_bytes(_wav())
    attempts = []

    def transcribe(audio: Any, **kwargs: Any) -> None:
        attempts.append(audio)
        raise failure("stop")

    model = SimpleNamespace(transcribe=transcribe)
    monkeypatch.setattr(nemo, f"load_{provider}_model", lambda *args: model)
    infer = getattr(nemo, f"transcribe_with_{provider}")
    with pytest.raises(failure, match="stop"):
        infer(str(clip) if use_file else np.zeros(1600, dtype=np.float32))
    assert len(attempts) == 1


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "model"), [("translations", "whisper-1"), ("transcriptions", "qwen2audio")])
async def test_scope_cancellation_survives_conversion_error(
    monkeypatch: pytest.MonkeyPatch, batch_client: AsyncClient, jobs: JobActivity, route: str, model: str
) -> None:
    """A worker failure after cancellation must not turn cancellation into an HTTP response."""
    from anyio import CancelScope

    loop = asyncio.get_running_loop()
    paths = []

    def convert(path: str, **kwargs: Any) -> None:
        paths.append(Path(path))
        loop.call_soon_threadsafe(scope.cancel)
        raise lib.ConversionError("conversion failed after cancellation")

    monkeypatch.setattr(lib, "convert_to_wav", convert)
    with CancelScope() as scope:
        response = await _request(batch_client, route, model)
        pytest.fail(f"Cancelled request returned HTTP {response.status_code}")
    assert scope.cancelled_caught
    assert len(paths) == 1 and not paths[0].exists()
    assert jobs.started == jobs.finished == [1]
    next_slot = await concurrency_quota.acquire_slot(1, endpoint.TRANSCRIPTIONS_KEY, "jobs")
    await next_slot.release()
