from __future__ import annotations

import asyncio
import importlib
import io
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

import tldw_Server_API.app.core.Metrics.metrics_manager as metrics_manager
from tldw_Server_API.app.api.v1.endpoints.audio.audio import router as audio_router
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.exception_types import MODERATION_EXECUTION_REASONS, ModerationExecutionError

TEST_API_KEY = "test-api-key-1234567890"


def _make_wav_bytes(duration_sec: float = 0.1, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    data = np.zeros(int(sr * duration_sec), dtype=np.float32)
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


def _load_stt_policy_module():
    spec = importlib.util.find_spec(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_policy"
    )
    assert spec is not None
    return importlib.import_module(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_policy"
    )


def _single_user_principal() -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=1,
        api_key_id=None,
        username="single_user",
        email=None,
        subject="single_user",
        token_type="access",
        jti=None,
        roles=["admin"],
        permissions=["*"],
        is_admin=True,
        org_ids=[],
        team_ids=[],
    )


def _setup_stubbed_audio_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    transcript_text: str,
    temp_outputs_dir: Path,
    storage_service: Any | None = None,
) -> FastAPI:
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", TEST_API_KEY)
    monkeypatch.setenv("SINGLE_USER_FIXED_ID", "1")

    import tldw_Server_API.app.api.v1.endpoints.audio.audio as audio_ep
    import tldw_Server_API.app.api.v1.endpoints.audio.audio_transcriptions as audio_transcriptions
    import tldw_Server_API.app.core.DB_Management.db_path_utils as db_path_utils
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib as atlib
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_policy as stt_policy
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_provider_adapter as stt_adapter
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
        get_auth_principal,
        get_db_transaction,
    )
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user

    async def _fake_get_request_user() -> User:
        return User(id=1, username="single_user")

    async def _fake_get_auth_principal() -> AuthPrincipal:
        return _single_user_principal()

    async def _allow_job(*_args: Any, **_kwargs: Any) -> tuple[bool, None]:
        return True, None

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _get_limits_for_user(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "daily_minutes": 30.0,
            "concurrent_streams": 1,
            "concurrent_jobs": 1,
            "max_file_size_mb": 25,
        }

    class _StubAdapter:
        def transcribe_batch(
            self,
            _audio_path: str,
            *,
            model: str | None = None,
            language: str | None = None,
            task: str = "transcribe",
            word_timestamps: bool = False,
            prompt: str | None = None,
            hotwords: list[str] | None = None,
            base_dir: Path | None = None,
        ) -> dict[str, Any]:
            _ = (task, word_timestamps, prompt, hotwords, base_dir)
            return {
                "text": transcript_text,
                "language": language or "en",
                "segments": [
                    {
                        "start_seconds": 0.0,
                        "end_seconds": 1.0,
                        "Text": transcript_text,
                    }
                ],
                "metadata": {"provider": "external", "model": model or "external:stub"},
            }

    class _StubRegistry:
        def resolve_provider_for_model(self, _model: str) -> tuple[str, str, str | None]:
            return "external", "external:stub", None

        def list_capabilities(self, include_disabled: bool = True) -> list[dict[str, Any]]:
            _ = include_disabled
            return [{"provider": "external", "availability": "available", "capabilities": ["batch"]}]

        def get_adapter(self, _provider: str) -> _StubAdapter:
            return _StubAdapter()

    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_job", _allow_job)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.increment_jobs_started", _noop_async)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_job", _noop_async)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.consume_daily_minutes", _allow_job)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.get_limits_for_user", _get_limits_for_user)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.get_job_heartbeat_interval_seconds", lambda: 0)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.heartbeat_jobs", _noop_async)
    monkeypatch.setattr(stt_adapter, "get_stt_provider_registry", lambda: _StubRegistry())
    monkeypatch.setattr(atlib, "convert_to_wav", lambda path, *args, **kwargs: path)
    monkeypatch.setattr(db_path_utils.DatabasePaths, "get_user_outputs_dir", lambda _user_id: temp_outputs_dir)

    if storage_service is not None:
        async def _get_storage_service():
            return storage_service

        monkeypatch.setattr(stt_policy, "get_storage_service", _get_storage_service)

    app = FastAPI()
    app.dependency_overrides[get_request_user] = _fake_get_request_user
    app.dependency_overrides[get_auth_principal] = _fake_get_auth_principal
    app.include_router(audio_router, prefix="/api/v1/audio")
    return app


@pytest.mark.parametrize("reason", sorted(MODERATION_EXECUTION_REASONS))
def test_transcription_moderation_failure_is_safe_http_503(monkeypatch, tmp_path, bypass_api_limits, reason):
    from tldw_Server_API.app.core.Moderation.execution_incidents import prepare_moderation_incident_store

    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(tmp_path / "review.db"))
    prepare_moderation_incident_store()
    app = _setup_stubbed_audio_app(monkeypatch, transcript_text="private transcript", temp_outputs_dir=tmp_path)

    def fail(*args, **kwargs):
        raise ModerationExecutionError(reason)

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
    from tldw_Server_API.tests.unit.test_moderation_execution_service import make_service

    moderation = make_service()
    monkeypatch.setattr(moderation, "redact_text", fail)
    monkeypatch.setattr(stt_policy, "get_moderation_service", lambda: moderation)
    retained = AsyncMock()
    monkeypatch.setattr(stt_policy, "retain_stt_audio_artifact", retained)
    with bypass_api_limits(app), TestClient(app) as client:
        response = client.post(
            "/api/v1/audio/transcriptions",
            headers={"X-API-KEY": TEST_API_KEY},
            files={"file": ("sample.wav", io.BytesIO(_make_wav_bytes()), "audio/wav")},
            data={"model": "external:stub", "response_format": "verbose_json"},
        )
    assert response.status_code == 503
    assert response.json()["detail"]["error_code"] == "moderation_unavailable"
    assert "private transcript" not in response.text
    assert "segments" not in response.text
    retained.assert_not_called()


def test_stt_policy_accepts_stricter_request_overrides() -> None:
    stt_policy = _load_stt_policy_module()

    base = stt_policy.STTPolicy(
        org_id=7,
        delete_audio_after_success=False,
        audio_retention_hours=24.0,
        redact_pii=True,
        allow_unredacted_partials=False,
        redact_categories=["pii_email"],
    )

    merged = stt_policy.merge_request_overrides(
        base,
        audio_retention_hours=1.0,
        redact_categories=["pii_email", "pii_phone"],
        delete_audio_after_success=True,
    )

    assert merged.delete_audio_after_success is True
    assert merged.audio_retention_hours == 1.0
    assert merged.redact_categories == ["pii_email", "pii_phone"]


def test_stt_policy_rejects_weaker_request_overrides() -> None:
    stt_policy = _load_stt_policy_module()

    base = stt_policy.STTPolicy(
        org_id=7,
        delete_audio_after_success=True,
        audio_retention_hours=0.0,
        redact_pii=True,
        allow_unredacted_partials=False,
        redact_categories=["pii_email", "pii_phone"],
    )

    with pytest.raises(ValueError):
        stt_policy.merge_request_overrides(
            base,
            delete_audio_after_success=False,
            redact_pii=False,
            allow_unredacted_partials=True,
            redact_categories=["pii_email"],
        )


def test_audio_transcriptions_redacts_text_and_segments_when_stt_redaction_enabled(
    monkeypatch: pytest.MonkeyPatch,
    bypass_api_limits,
) -> None:
    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    monkeypatch.setenv("STT_ALLOW_UNREDACTED_PARTIALS", "0")

    with tempfile.TemporaryDirectory() as tmpdir:
        app = _setup_stubbed_audio_app(
            monkeypatch,
            transcript_text="contact alice@example.com",
            temp_outputs_dir=Path(tmpdir),
        )

        with bypass_api_limits(app), TestClient(app) as client:
            wav_bytes = _make_wav_bytes()
            files = {"file": ("sample.wav", io.BytesIO(wav_bytes), "audio/wav")}
            data = {"model": "external:stub", "response_format": "json"}
            resp = client.post(
                "/api/v1/audio/transcriptions",
                headers={"X-API-KEY": TEST_API_KEY},
                files=files,
                data=data,
            )

        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["text"] == "contact [PII]"
        assert body["segments"][0]["text"] == "contact [PII]"


@pytest.mark.parametrize("output_cap,status", [(4, 200), (3, 503)])
def test_http_transcript_and_segments_share_one_atomic_child_batch(monkeypatch, tmp_path, bypass_api_limits, output_cap, status):
    import re

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
    from tldw_Server_API.app.core.Moderation import execution_runner, moderation_service
    from tldw_Server_API.app.core.Moderation.execution_incidents import prepare_moderation_incident_store
    from tldw_Server_API.app.core.Moderation.execution_models import ExecutionBounds
    from tldw_Server_API.app.core.Moderation.models import PatternRule
    from tldw_Server_API.tests.unit.test_moderation_execution_service import make_service

    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(tmp_path / "review.db"))
    prepare_moderation_incident_store()
    app = _setup_stubbed_audio_app(monkeypatch, transcript_text="a", temp_outputs_dir=tmp_path)
    service = make_service()
    monkeypatch.setattr(service, "_load_builtin_pii_rules", lambda: [PatternRule(re.compile("a"), replacement="zz")])
    monkeypatch.setattr(stt_policy, "get_moderation_service", lambda: service)
    monkeypatch.setattr(moderation_service, "ExecutionBounds", lambda: ExecutionBounds(max_output_chars=output_cap))
    children = []

    def spawn(*args, **kwargs):
        child = execution_runner.subprocess.Popen(*args, **kwargs)
        children.append(child)
        return child

    owner = execution_runner.ModerationExecutionRunner(ExecutionBounds(), process_factory=spawn)
    monkeypatch.setattr(execution_runner, "get_execution_runner", lambda: owner)
    retained = AsyncMock()
    monkeypatch.setattr(stt_policy, "retain_stt_audio_artifact", retained)
    try:
        with bypass_api_limits(app), TestClient(app) as client:
            response = client.post(
                "/api/v1/audio/transcriptions", headers={"X-API-KEY": TEST_API_KEY},
                files={"file": ("sample.wav", io.BytesIO(_make_wav_bytes()), "audio/wav")},
                data={"model": "external:stub", "response_format": "verbose_json"},
            )
        assert response.status_code == status, response.text
        assert len(children) == 1 and children[0].poll() == 0
        assert not owner._entries
        if status == 200:
            assert response.json()["text"] == response.json()["segments"][0]["text"] == "zz"
        else:
            assert response.json()["detail"]["error_code"] == "moderation_unavailable"
            assert "segments" not in response.text
        retained.assert_not_called()
    finally:
        owner.close()


def test_audio_transcriptions_emit_bounded_stt_metrics_when_redaction_applies(
    monkeypatch: pytest.MonkeyPatch,
    bypass_api_limits,
) -> None:
    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    monkeypatch.setenv("STT_ALLOW_UNREDACTED_PARTIALS", "0")

    metrics_manager._metrics_registry = None
    registry = metrics_manager.get_metrics_registry()

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = _setup_stubbed_audio_app(
                monkeypatch,
                transcript_text="contact alice@example.com",
                temp_outputs_dir=Path(tmpdir),
            )

            with bypass_api_limits(app), TestClient(app) as client:
                wav_bytes = _make_wav_bytes()
                files = {"file": ("sample.wav", io.BytesIO(wav_bytes), "audio/wav")}
                data = {"model": "external:stub", "response_format": "json"}
                resp = client.post(
                    "/api/v1/audio/transcriptions",
                    headers={"X-API-KEY": TEST_API_KEY},
                    files=files,
                    data=data,
                )

            assert resp.status_code == 200, resp.text
            assert registry.get_cumulative_counter_total("audio_stt_requests_total") == 1
            assert registry.get_cumulative_counter_totals_by_label("audio_stt_requests_total", "endpoint") == {
                "audio.transcriptions": 1.0
            }
            assert registry.get_cumulative_counter_totals_by_label("audio_stt_requests_total", "provider") == {
                "external": 1.0
            }
            assert registry.get_cumulative_counter_totals_by_label("audio_stt_requests_total", "model") == {
                "other": 1.0
            }
            assert registry.get_cumulative_counter_totals_by_label("audio_stt_requests_total", "status") == {
                "ok": 1.0
            }
            assert registry.get_cumulative_counter(
                "audio_stt_redaction_total",
                {"endpoint": "audio.transcriptions", "redaction_outcome": "applied"},
            ) == 1
            latency_stats = registry.get_metric_stats(
                "audio_stt_latency_seconds",
                labels={"endpoint": "audio.transcriptions", "provider": "external", "model": "other"},
            )
            assert latency_stats.get("count", 0) == 1
    finally:
        metrics_manager._metrics_registry = None


def test_audio_transcriptions_registers_retained_audio_when_retention_enabled(
    monkeypatch: pytest.MonkeyPatch,
    bypass_api_limits,
) -> None:
    monkeypatch.setenv("STT_DELETE_AUDIO_AFTER_SUCCESS", "0")
    monkeypatch.setenv("STT_AUDIO_RETENTION_HOURS", "1")
    monkeypatch.delenv("STT_REDACT_PII", raising=False)

    mock_storage = AsyncMock()
    mock_storage.register_generated_file = AsyncMock(return_value={"id": 7})

    with tempfile.TemporaryDirectory() as tmpdir:
        outputs_dir = Path(tmpdir)
        app = _setup_stubbed_audio_app(
            monkeypatch,
            transcript_text="retained transcript",
            temp_outputs_dir=outputs_dir,
            storage_service=mock_storage,
        )

        with bypass_api_limits(app), TestClient(app) as client:
            wav_bytes = _make_wav_bytes()
            files = {"file": ("sample.wav", io.BytesIO(wav_bytes), "audio/wav")}
            data = {"model": "external:stub", "response_format": "json"}
            resp = client.post(
                "/api/v1/audio/transcriptions",
                headers={"X-API-KEY": TEST_API_KEY},
                files=files,
                data=data,
            )

        assert resp.status_code == 200, resp.text
        assert mock_storage.register_generated_file.await_count == 1
        call_kwargs = mock_storage.register_generated_file.call_args.kwargs
        assert call_kwargs["user_id"] == 1
        assert call_kwargs["file_category"] == "stt_audio"
        assert call_kwargs["source_feature"] == "stt"
        assert call_kwargs["expires_at"] is not None
        retained_path = outputs_dir / call_kwargs["storage_path"]
        assert retained_path.exists()


@pytest.mark.parametrize("path", ["transcriptions", "transcriptions/ephemeral"])
def test_whisper_inference_leaves_the_request_loop_free(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bypass_api_limits, path: str,
) -> None:
    """The model must run off the ASGI loop while the upload is still readable."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_provider_adapter

    app = _setup_stubbed_audio_app(monkeypatch, transcript_text="silver", temp_outputs_dir=tmp_path)
    registry = stt_provider_adapter.get_stt_provider_registry()
    adapter = registry.get_adapter("faster-whisper")
    infer = adapter.transcribe_batch
    observations = []

    def observe(filename, **kwargs):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        observations.append((loop is None, Path(filename).is_file()))
        return infer(filename, **kwargs)

    monkeypatch.setattr(adapter, "transcribe_batch", observe)
    monkeypatch.setattr(registry, "get_adapter", lambda provider: adapter)
    monkeypatch.setattr(registry, "resolve_provider_for_model", lambda model: ("faster-whisper", "tiny.en", None))
    monkeypatch.setattr(stt_provider_adapter, "get_stt_provider_registry", lambda: registry)
    with bypass_api_limits(app), TestClient(app) as client:
        response = client.post(
            f"/api/v1/audio/{path}",
            headers={"X-API-KEY": TEST_API_KEY},
            files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
            data={"model": "tiny.en"},
        )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "silver"
    assert observations == [(True, True)]


def test_ephemeral_transcription_enforces_redaction_without_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bypass_api_limits,
) -> None:
    """The private upload path must tighten retention independently of moderation."""
    monkeypatch.setenv("STT_DELETE_AUDIO_AFTER_SUCCESS", "0")
    monkeypatch.setenv("STT_AUDIO_RETENTION_HOURS", "1")
    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    storage = AsyncMock()
    app = _setup_stubbed_audio_app(
        monkeypatch, transcript_text="contact alice@example.com", temp_outputs_dir=tmp_path,
        storage_service=storage,
    )
    with bypass_api_limits(app), TestClient(app) as client:
        response = client.post(
            "/api/v1/audio/transcriptions/ephemeral",
            headers={"X-API-KEY": TEST_API_KEY},
            files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
            data={"model": "external:stub", "response_format": "json"},
        )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "contact [PII]"
    storage.register_generated_file.assert_not_awaited()
    assert not list(tmp_path.rglob("*.wav"))


def test_ephemeral_upload_removes_partial_recording_on_read_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bypass_api_limits,
) -> None:
    """An interrupted second chunk must not leave the first one in the system temp directory."""
    from starlette.datastructures import UploadFile

    app = _setup_stubbed_audio_app(monkeypatch, transcript_text="unused", temp_outputs_dir=tmp_path)
    recording = _make_wav_bytes()
    read = AsyncMock(side_effect=[recording, OSError("interrupted")])
    monkeypatch.setattr(UploadFile, "read", read)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with bypass_api_limits(app), TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/audio/transcriptions/ephemeral",
            headers={"X-API-KEY": TEST_API_KEY},
            files={"file": ("sample.wav", recording, "audio/wav")},
            data={"model": "external:stub"},
        )
    assert read.await_count == 2
    assert response.status_code == 500
    assert not list(tmp_path.rglob("*.wav"))
