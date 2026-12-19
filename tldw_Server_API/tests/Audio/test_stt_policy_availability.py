"""Organization lookups must complete before transcription or durable retention."""

import asyncio
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.core.Audio.Realtime import default_pipeline
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.exceptions import MembershipReadError
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
from tldw_Server_API.app.core.Usage import audio_quota
from tldw_Server_API.tests.Audio.test_audio_transcription_retention_and_redaction import (
    TEST_API_KEY,
    _make_wav_bytes,
    _setup_stubbed_audio_app,
)


def principal(org: int | None = 27) -> AuthPrincipal:
    return AuthPrincipal(kind="user", user_id=1, active_org_id=org)


@pytest.fixture
def defaults(monkeypatch):
    default = stt_policy.STTPolicy(None, False, 24, False, True, [])
    monkeypatch.setattr(stt_policy, "_stt_policy_from_config", lambda: default)
    monkeypatch.setattr(stt_policy, "is_multi_user_mode", lambda: True)
    return default


@pytest.mark.asyncio
async def test_outage_then_recovery_and_absent_override_are_distinct(defaults, monkeypatch):
    readings = AsyncMock(
        side_effect=[
            TimeoutError("private connection detail"),
            {"redact_pii": True, "audio_retention_hours": 0, "allow_unredacted_partials": False},
            None,
        ]
    )
    monkeypatch.setattr(stt_policy.AuthnzOrgSttSettingsRepo, "get_settings", readings)
    with pytest.raises(stt_policy.STTPolicyUnavailable, match="policy.*unavailable") as failure:
        await stt_policy.resolve_effective_stt_policy(principal=principal(), db=object())
    assert "private" not in str(failure.value)
    restored = await stt_policy.resolve_effective_stt_policy(principal=principal(), db=object())
    assert restored.redact_pii and restored.delete_audio_after_success and not restored.allow_unredacted_partials
    assert await stt_policy.resolve_effective_stt_policy(principal=principal(28), db=object()) == defaults
    assert readings.await_args_list == [call(27), call(27), call(28)]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError("private"), MembershipReadError()])
async def test_membership_outage_is_distinct_from_no_memberships(defaults, monkeypatch, error):
    lookup = AsyncMock(side_effect=[error, []])
    monkeypatch.setattr(stt_policy, "list_org_memberships_for_user", lookup)
    with pytest.raises(stt_policy.STTPolicyUnavailable, match="policy.*unavailable"):
        await stt_policy.resolve_effective_stt_policy(user_id=1)
    assert await stt_policy.resolve_effective_stt_policy(user_id=1) == defaults
    monkeypatch.setattr(stt_policy, "is_multi_user_mode", lambda: False)
    assert await stt_policy.resolve_effective_stt_policy(user_id=1) == defaults
    assert lookup.await_count == 2


@pytest.mark.asyncio
async def test_driver_failure_logs_only_safe_diagnostics():
    connection = SimpleNamespace(fetchrow=AsyncMock(side_effect=sqlite3.OperationalError("private driver detail")))
    messages = []
    sink = logger.add(messages.append, format="{message}")
    try:
        with pytest.raises(stt_policy.STTPolicyUnavailable):
            await stt_policy.resolve_effective_stt_policy(principal=principal(), db=connection)
    finally:
        logger.remove(sink)
    assert "OperationalError" in "".join(messages)
    assert "private driver detail" not in "".join(messages)


@pytest.mark.asyncio
async def test_settings_cancellation_propagates(monkeypatch):
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await stt_policy.resolve_effective_stt_policy(principal=principal())


@pytest.mark.asyncio
async def test_realtime_outage_precedes_provider_and_usage(monkeypatch):
    transcribe = AsyncMock(return_value="private transcript")
    consume = AsyncMock(return_value=(True, None))
    monkeypatch.setattr(default_pipeline, "default_stt_transcribe_pcm16", transcribe)
    monkeypatch.setattr(audio_quota, "consume_daily_minutes", consume)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(side_effect=OSError("private")))
    pipeline = default_pipeline.build_default_realtime_pipeline(principal=principal())
    with pytest.raises(default_pipeline.RealtimePipelineError) as failure:
        await pipeline.transcribe_pcm16(b"\x00\x00", sample_rate_hz=16000, language=None)
    assert failure.value.stage == "stt"
    assert "private" not in str(failure.value)
    transcribe.assert_not_awaited()
    consume.assert_not_awaited()


def test_settings_failure_rejects_upload_before_retention_or_job_start(
    defaults, monkeypatch, tmp_path, bypass_api_limits
):
    storage = AsyncMock()
    app = _setup_stubbed_audio_app(
        monkeypatch, transcript_text="private transcript", temp_outputs_dir=tmp_path, storage_service=storage
    )
    app.dependency_overrides[get_auth_principal] = lambda: principal()
    started = AsyncMock()
    monkeypatch.setattr(audio_quota, "increment_jobs_started", started)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=object()))
    monkeypatch.setattr(
        stt_policy.AuthnzOrgSttSettingsRepo, "get_settings", AsyncMock(side_effect=sqlite3.OperationalError("private"))
    )
    with bypass_api_limits(app), TestClient(app) as client:
        response = client.post(
            "/api/v1/audio/transcriptions",
            headers={"X-API-KEY": TEST_API_KEY},
            files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
            data={"model": "external:stub", "response_format": "json"},
        )
    assert response.status_code == 503
    assert "policy" in response.text and "private" not in response.text
    started.assert_not_awaited()
    assert not storage.mock_calls

@pytest.mark.parametrize("multi,jwt,expected", [(True, 17, 17), (False, 17, 39), (False, None, 39)])
def test_stream_policy_user_is_the_quota_identity(monkeypatch, multi, jwt, expected):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ import settings

    monkeypatch.setattr(settings, "is_multi_user_mode", lambda: multi)
    monkeypatch.setattr(settings, "get_settings", lambda: SimpleNamespace(SINGLE_USER_FIXED_ID=39))
    assert stt_policy.stream_policy_user_id(jwt) == expected
