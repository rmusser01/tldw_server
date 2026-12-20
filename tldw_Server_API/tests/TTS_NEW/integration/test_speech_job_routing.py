"""Long-form speech and conversion jobs share a domain, never a handler."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio import audio_jobs
from tldw_Server_API.app.core.Audio import tts_service
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as transcription
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionError,
    ByokResolutionStatus,
    ResolvedByokCredentials,
)
from tldw_Server_API.app.core.TTS import tts_jobs_worker as speech
from tldw_Server_API.app.services import audio_jobs_worker as pipeline

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@dataclass
class SpeechProvider:
    """An owner-specific credential store and a recording provider boundary."""

    key: str | None = "first-fixture-value"
    calls: list = field(default_factory=list)
    resolutions: list = field(default_factory=list)

    async def resolve(self, provider, *, user_id, required_source=None, **kwargs):
        self.resolutions.append((user_id, required_source))
        if self.key is None:
            raise ByokResolutionError("missing_provider_credentials", provider)
        return ResolvedByokCredentials(
            provider=provider,
            api_key=self.key,
            app_config={},
            credential_fields={},
            source="user",
            allowlisted=True,
            status=ByokResolutionStatus.RESOLVED,
        )

    async def generate_speech(self, request, *, user_id, provider_overrides, **kwargs):
        self.calls.append((request.input, str(user_id), provider_overrides["openai_api_key"]))
        yield b"recorded-speech"


@pytest.fixture
def provider(monkeypatch):
    recorder = SpeechProvider()

    async def get_service():
        return recorder

    monkeypatch.setattr(speech, "get_tts_service_v2", get_service)
    monkeypatch.setattr(tts_service, "resolve_byok_credentials", recorder.resolve)
    monkeypatch.setattr(speech, "resolve_byok_credentials", recorder.resolve)
    return recorder


@pytest.fixture
def manager(monkeypatch, tmp_path, test_client):
    """Use one real Jobs store and isolated per-user output and history paths."""
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "1")
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.01")
    monkeypatch.setenv("TTS_JOBS_QUEUE", "narration")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_AUDIO", "narration")
    monkeypatch.setenv("AUDIO_JOBS_GPU_TRANSCRIBE", "false")
    monkeypatch.setattr(speech.settings, "USER_DB_BASE_DIR", str(tmp_path / "users"))
    audio_jobs._job_manager_cache.clear()
    yield audio_jobs.get_job_manager()
    audio_jobs._job_manager_cache.clear()


def submit(client, headers, **options):
    response = client.post(
        "/api/v1/audio/speech/jobs",
        json={"input": "modern", "model": "tts-1", "voice": "alloy", "response_format": "mp3", **options},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


async def run_until(worker, done):
    """Stop each real consumer as soon as the durable state satisfies the condition."""
    stop = asyncio.Event()
    task = asyncio.create_task(worker(stop))
    try:
        async with asyncio.timeout(6):
            while not done():
                if task.done():
                    await task
                    pytest.fail("worker stopped before completing the job")
                await asyncio.sleep(0.01)
    finally:
        stop.set()
        await asyncio.wait_for(task, timeout=5)


@pytest.mark.parametrize("redact", ["0", "1"])
async def test_queued_speech_uses_current_owner_key_without_serializing_it(
    test_client, auth_headers, monkeypatch, manager, provider, redact
):
    monkeypatch.setenv("JOBS_SECRET_REDACT", redact)
    previous = provider.key
    job_id = submit(test_client, auth_headers)
    queued = manager.get_job(job_id)
    assert queued["queue"] == "narration"
    assert queued["payload"]["credential_scope"]["credential_source"] == "user"
    assert "provider_overrides" not in queued["payload"]
    provider.key = "rotated-fixture-value"
    await run_until(
        speech.run_tts_jobs_worker,
        lambda: manager.get_job(job_id)["status"] not in ("queued", "processing"),
    )
    finished = manager.get_job(job_id)
    events = manager.list_job_events_after(job_id=job_id)
    assert events and finished["status"] == "completed", finished
    assert finished["result"]["output_id"]
    assert provider.calls == [("modern", "1", provider.key)]
    assert provider.resolutions == [(1, None), (1, "user")]
    stored = json.dumps([queued, finished, events], default=str)
    assert previous not in stored and provider.key not in stored


async def test_revoked_key_and_request_only_key_never_dispatch(test_client, auth_headers, manager, provider):
    rejected = test_client.post(
        "/api/v1/audio/speech/jobs",
        json={
            "input": "ephemeral",
            "model": "tts-1",
            "voice": "alloy",
            "extra_params": {"api_key": "request-only-fixture"},
        },
        headers=auth_headers,
    )
    assert rejected.status_code in (400, 422)
    assert "request-only-fixture" not in rejected.text
    job_id = submit(test_client, auth_headers)
    provider.key = None
    await run_until(
        speech.run_tts_jobs_worker, lambda: manager.get_job(job_id)["status"] not in ("queued", "processing")
    )
    assert manager.get_job(job_id)["status"] in ("failed", "quarantined")
    assert provider.calls == []


@pytest.fixture
def decoder(monkeypatch, tmp_path):
    path = tmp_path / "input.wav"
    path.write_bytes(b"audio-fixture")
    converted = []

    def decode(source: str, *, offset: int, overwrite: bool) -> str:
        """Verify that conversion starts at the beginning without overwriting the input."""
        assert offset == 0
        assert overwrite is False
        converted.append(source)
        return source

    monkeypatch.setattr(transcription, "convert_to_wav", decode)
    monkeypatch.setattr(
        transcription, "run_stt_job_via_registry", lambda *_a, **_kw: {"text": "converted", "segments": []}
    )
    return path, converted


@pytest.mark.parametrize("speech_first", [True, False])
@pytest.mark.parametrize("strict", ["0", "1"])
async def test_old_and_new_speech_and_conversion_claims(
    test_client, auth_headers, manager, provider, decoder, monkeypatch, speech_first, strict
):
    monkeypatch.setenv("AUDIO_JOBS_OWNER_STRICT", strict)
    path, converted = decoder
    legacy = manager.create_job(
        domain="audio",
        queue="default",
        job_type="tts_longform",
        owner_user_id="1",
        payload={
            "speech_request": {"model": "tts-1", "input": "legacy", "voice": "alloy", "response_format": "mp3"},
            "provider_overrides": {"api_key": "obsolete-fixture-value"},
        },
        priority=1,
    )
    job_id = submit(test_client, auth_headers)
    response = test_client.post(
        "/api/v1/audio/jobs/submit",
        json={"local_path": str(path), "perform_analysis": False, "perform_chunking": False},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    conversion = response.json()["id"]

    before = manager.get_job(legacy["id"])

    def pipeline_done():
        return any(
            row["job_type"] == "audio_store" and row["status"] == "completed"
            for row in manager.list_jobs(domain="audio")
        )

    def speech_done():
        return all(manager.get_job(i)["status"] == "completed" for i in (job_id, legacy["id"]))

    workers = [(speech.run_tts_jobs_worker, speech_done), (pipeline.run_audio_jobs_worker, pipeline_done)]
    for worker, done in workers if speech_first else reversed(workers):
        await run_until(worker, done)
        if worker is pipeline.run_audio_jobs_worker and not speech_first:
            assert manager.get_job(legacy["id"]) == before
    assert manager.get_job(conversion)["status"] == "completed"
    assert converted == [str(path.resolve())]
    assert sorted(provider.calls) == [("legacy", "1", provider.key), ("modern", "1", provider.key)]
    assert all(row["retry_count"] == 0 for row in manager.list_jobs(domain="audio"))
