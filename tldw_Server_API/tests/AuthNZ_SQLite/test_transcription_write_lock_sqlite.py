"""The transcription routes hold no request transaction, so their job starts are stored (TASK-15682, A5)."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio


def _make_wav_bytes(duration_sec: float = 0.1, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(sr * duration_sec), dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


async def test_transcription_and_translation_record_their_job_starts(
    two_user_client, monkeypatch, bypass_api_limits
) -> None:
    """Each route records its job start in ``audio_usage_daily``; the provider is stubbed, the quota is real."""
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib as atlib
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_provider_adapter as stt_adapter

    class _StubAdapter:
        def transcribe_batch(self, audio_path: str, **kwargs: Any) -> dict[str, Any]:
            return {
                "text": "stub transcript",
                "language": "en",
                "segments": [{"start_seconds": 0.0, "end_seconds": 0.0, "Text": "stub transcript"}],
                "diarization": {"enabled": False, "speakers": None},
                "usage": {"duration_ms": None, "tokens": None},
                "metadata": {"provider": "external", "model": "external:stub"},
            }

    class _StubRegistry:
        def resolve_provider_for_model(self, _model: object) -> tuple[str, str, None]:
            return "external", "external:stub", None

        def get_adapter(self, _provider: object) -> _StubAdapter:
            return _StubAdapter()

    monkeypatch.setattr(stt_adapter, "get_stt_provider_registry", lambda: _StubRegistry())
    monkeypatch.setattr(atlib, "convert_to_wav", lambda path, *_a, **_k: path)

    ctx = two_user_client
    headers = bearer(login(ctx.client, "alice", ctx.password))
    # Under pytest the main app does not mount the audio router (router_groups/content.py), so mount it here.
    app = FastAPI()
    app.include_router(audio_router, prefix="/api/v1/audio")

    with bypass_api_limits(app), TestClient(app) as client:

        def _post(path: str):
            files = {"file": ("sample.wav", io.BytesIO(_make_wav_bytes()), "audio/wav")}
            return client.post(path, headers=headers, files=files, data={"model": "external:stub"})

        transcription = _post("/api/v1/audio/transcriptions")
        translation = _post("/api/v1/audio/translations")

    assert transcription.status_code == 200, transcription.text
    assert transcription.json()["text"] == "stub transcript"
    assert translation.status_code == 200, translation.text
    # No day in the filter: the server writes the UTC date, which a local "today" misses for hours each day.
    jobs = await (await get_db_pool()).fetchval(
        "SELECT SUM(jobs_started) FROM audio_usage_daily WHERE user_id = ?", ctx.alice_id
    )
    assert jobs == 2
