"""Check the deployed audio queues with real worker loops and a shared Jobs ledger."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from Helper_Scripts.Deployment import generate_sidecar_files as generator

OVERLAY = generator.COMPOSE_PATH.with_name("docker-compose.workers.audio-gpu.yml")


@pytest.mark.unit
def test_generated_audio_services_share_jobs_and_scratch() -> None:
    """The extra Compose file opts in the producer and provisions its only dedicated consumer."""
    workers, defaults = generator._load_manifest(generator.MANIFEST_PATH)
    assert "audio" in defaults
    assert generator.COMPOSE_PATH.read_text() == generator._render_compose(workers)
    assert OVERLAY.read_text() == generator._render_audio_gpu_compose(workers)
    base = yaml.safe_load(generator.COMPOSE_PATH.read_text())["services"]
    assert "TLDW_WORKERS_SIDECAR_MODE=true" in base["app"]["environment"]
    assert "AUDIO_JOBS_GPU_TRANSCRIBE" not in base["worker-audio"]["environment"]
    assert "worker-audio-transcribe" not in base
    gpu = yaml.safe_load(OVERLAY.read_text())["services"]
    dedicated = gpu["worker-audio-transcribe"]
    # The shared API image has an HTTP readiness probe, but this process serves no HTTP.
    assert dedicated["healthcheck"] == {"disable": True}
    assert dedicated["extends"] == {"file": generator.COMPOSE_PATH.name, "service": "worker-audio"}
    assert dedicated["deploy"]["resources"]["reservations"]["devices"] == [
        {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}
    ]
    assert gpu["worker-audio"]["depends_on"] == ["worker-audio-transcribe"]
    assert gpu["worker-audio"]["environment"]["AUDIO_JOBS_GPU_TRANSCRIBE"] == "true"
    scratch = gpu["app"]["environment"]["AUDIO_JOBS_TEMP"]
    assert "AUDIO_JOBS_SHARED_DIR:?" in dedicated["volumes"][0]["source"]
    for service in gpu.values():
        assert service["volumes"] == dedicated["volumes"]
        assert service["volumes"][0]["target"] == scratch
        assert service["volumes"][0]["bind"]["create_host_path"] is False


@pytest.mark.unit
def test_gpu_overlay_refuses_a_missing_consumer() -> None:
    worker = generator.Worker("audio", "audio", "Audio", "audio_jobs_worker", False)
    with pytest.raises(ValueError, match="gpu_transcribe_module"):
        generator._render_audio_gpu_compose([worker])


@pytest.fixture
def audio_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Use separate Jobs clients on the same SQLite file, isolating account quotas."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.services import audio_jobs_worker, audio_transcribe_gpu_worker

    monkeypatch.setenv("AUDIO_JOBS_TEMP", str(tmp_path))
    monkeypatch.delenv("AUDIO_JOBS_GPU_TRANSCRIBE", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.02")

    async def unlimited(_user_id: int):
        return {"concurrent_jobs": None}

    async def noop(_user_id: int) -> None:
        pass

    monkeypatch.setattr(audio_jobs_worker, "get_limits_for_user", unlimited)
    for module in (audio_jobs_worker, audio_transcribe_gpu_worker):
        monkeypatch.setattr(module, "increment_jobs_started", noop)
    return JobManager()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("dedicated", [False, True], ids=["cpu", "gpu"])
@pytest.mark.parametrize("source", ["local_path", "url"])
async def test_audio_compose_routes_one_transcription_through_storage(
    audio_ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dedicated: bool, source: str
) -> None:
    """Submit a real WAV on both routes and capture who holds the lease during STT."""
    from tldw_Server_API.app.api.v1.endpoints.audio import audio_jobs
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Files, Audio_Transcription_Lib
    from tldw_Server_API.app.services import audio_jobs_worker as cpu
    from tldw_Server_API.app.services import audio_transcribe_gpu_worker as gpu

    services = yaml.safe_load(generator.COMPOSE_PATH.read_text())["services"]
    assert services["worker-audio"]["command"] == f"python -m {cpu.__name__}"
    loops = [cpu.run_audio_jobs_worker]
    if dedicated:
        overlay = yaml.safe_load(OVERLAY.read_text())["services"]
        assert overlay["worker-audio-transcribe"]["command"] == f"python -m {gpu.__name__}"
        for key, value in overlay["worker-audio"]["environment"].items():
            monkeypatch.setenv(key, value)
        loops.append(gpu.run_audio_transcribe_gpu_worker)

    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(3200))

    def download(_url: str, directory: str, *_args) -> str:
        assert Path(directory) == path.parent
        return str(path)

    transcriptions = []

    def transcribe(wav_path: str, *_args, **_kwargs):
        active = audio_ledger.list_jobs(domain="audio", status="processing", job_type="audio_transcribe")
        with wave.open(wav_path, "rb") as wav:
            transcriptions.append((Path(wav_path), wav.getnframes(), [job["worker_id"] for job in active]))
        return {"text": "hello", "segments": [{"Text": "hello"}]}

    monkeypatch.setattr(Audio_Files, "download_audio_file", download)
    monkeypatch.setattr(Audio_Transcription_Lib, "run_stt_job_via_registry", transcribe)
    value = str(path) if source == "local_path" else "https://example.org/speech.wav"
    await audio_jobs.submit_audio_job(
        audio_jobs.SubmitAudioJobRequest(**{source: value}, model="whisper-1", perform_chunking=False),
        current_user=SimpleNamespace(id=17),
        jm=audio_ledger,
        request=None,
    )

    stop = asyncio.Event()
    tasks = [asyncio.create_task(loop(stop)) for loop in loops]
    try:
        async with asyncio.timeout(8):
            while True:
                stages = audio_ledger.list_jobs(domain="audio", owner_user_id="17", sort_by="id", sort_order="asc")
                if all(row["status"] == "completed" for row in stages) and stages[-1]["job_type"] == "audio_store":
                    break
                assert all(row["retry_count"] == 0 and row["status"] != "failed" for row in stages), stages
                await asyncio.sleep(0.03)
    finally:
        stop.set()
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)

    expected = [("audio_download", "default")] if source == "url" else []
    expected.extend(
        [
            ("audio_convert", "default"),
            ("audio_transcribe", "transcribe" if dedicated else "default"),
            ("audio_store", "default"),
        ]
    )
    assert [(row["job_type"], row["queue"]) for row in stages] == expected
    consumer = "audio-gpu-worker" if dedicated else "audio-worker"
    assert transcriptions == [(path, 1600, [consumer])]
    assert stages[-1]["result"]["payload"]["text"] == "hello"
