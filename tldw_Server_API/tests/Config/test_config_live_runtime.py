"""Characterize live overrides that must preserve blank values and opt-in semantics."""

import pytest

from tldw_Server_API.app.core.config_sections import (
    audio,
    chat,
    database,
    embeddings,
    evaluations,
    jobs,
    server,
    workspaces,
)

pytestmark = pytest.mark.unit


def test_empty_operator_pins_are_not_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_unconfigured_default
    from tldw_Server_API.app.core.DB_Management.notes_deletion_ledger import LedgerUnavailable

    monkeypatch.delenv("SYNC_V2_NOTES_DELETION_BINDINGS", raising=False)
    require_unconfigured_default("17")
    monkeypatch.setenv("SYNC_V2_NOTES_DELETION_BINDINGS", "")
    with pytest.raises(LedgerUnavailable):
        require_unconfigured_default("17")
    monkeypatch.setenv("TLDW_RECOVERY_DIR", "")
    assert server.recovery_directory_env() == ""


def test_pty_requires_an_explicit_switch_and_filters_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLDW_WORKSPACE_PTY_ENABLED", "yes")
    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", " ")
    assert not workspaces.workspace_pty_enabled()
    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "")
    assert workspaces.workspace_pty_enabled()
    monkeypatch.setenv("WORKSPACE_PTY_ENABLED", "false")
    assert not workspaces.workspace_pty_enabled()

    monkeypatch.setenv("JWT_SECRET_KEY", "private")
    monkeypatch.setenv("TERM", "")
    monkeypatch.delenv("PATH", raising=False)
    child = workspaces.pty_environment("/bin/sh")
    assert set(child) <= {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "COLORTERM",
        "SHELL",
    }
    assert child["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert child["TERM"] == ""


def test_live_numeric_limits_keep_their_individual_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_LEASE_MAX_SECONDS", "")
    assert jobs.jobs_lease_max_seconds() == 3600
    monkeypatch.setenv("JOBS_LEASE_MAX_SECONDS", " ")
    with pytest.raises(ValueError):
        jobs.jobs_lease_max_seconds()
    monkeypatch.setenv("VOICE_ASSISTANT_MAX_AUDIO_BYTES", "0")
    assert audio.voice_assistant_max_audio_bytes(8192) == 8192
    monkeypatch.setenv("EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK", "-2")
    assert evaluations.persona_dialogue_max_work() == 1
    monkeypatch.setenv("EMBEDDINGS_REDIS_RECLAIM_IDLE_MS", "invalid")
    assert embeddings.redis_reclaim_idle_ms() == 300_000
    monkeypatch.setenv("STREAM_QUEUE_MAXSIZE", "")
    with pytest.raises(ValueError):
        server.stream_queue_maxsize()


def test_legacy_switches_keep_distinct_truthy_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TLDW_VISUAL_STATE_TOOL_ENABLED", "1")
    monkeypatch.setenv("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED", "1")
    monkeypatch.setenv("CHAT_ENABLE_PROVIDER_FALLBACK", "")
    assert not chat.visual_state_tool_enabled()
    assert jobs.persona_visual_portability_worker_enabled()
    assert chat.provider_fallback_enabled_env() == ""
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_GC_ENABLED", "false")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_RETENTION_DAYS", "invalid")
    assert database.workflow_artifact_retention_days() is None
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_GC_ENABLED", "true")
    with pytest.raises(ValueError):
        database.workflow_artifact_retention_days()
