"""Unit tests for Persona Chat telemetry hook label and alert-window behavior."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Chat import completion_persona

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _reset_persona_ioo_windows():
    with completion_persona._persona_alert_guard:
        completion_persona._persona_ioo_windows.clear()
    yield
    with completion_persona._persona_alert_guard:
        completion_persona._persona_ioo_windows.clear()


def test_character_telemetry_keeps_legacy_label_shape(monkeypatch):
    recorded: list[dict[str, str]] = []

    def _record_histogram(metric_name: str, value: float, labels: dict[str, str] | None = None):  # noqa: ARG001
        recorded.append(dict(labels or {}))

    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_logger.log_histogram", _record_histogram)
    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_logger.log_counter", lambda *args, **kwargs: None)

    completion_persona._record_persona_telemetry_hooks(
        telemetry={"ioo": 0.1, "ior": 0.2, "lcs": 0.05, "safety_flags": []},
        provider="openai",
        model="gpt-4o-mini",
        user_id="1",
        character_id=42,
        assistant_kind="character",
        assistant_id="42",
        debug_id=None,
    )

    assert recorded
    assert recorded[0] == {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "user_id": "1",
        "character_id": "42",
    }


def test_character_sustained_ioo_reader_matches_writer_key(monkeypatch):
    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_logger.log_histogram", lambda *args, **kwargs: None)
    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_logger.log_counter", lambda *args, **kwargs: None)

    for _ in range(completion_persona._PERSONA_IOO_SUSTAIN_WINDOW):
        completion_persona._record_persona_telemetry_hooks(
            telemetry={"ioo": 1.0, "ior": 0.2, "lcs": 0.05, "safety_flags": []},
            provider="openai",
            model="gpt-4o-mini",
            user_id="1",
            character_id=42,
            assistant_kind="character",
            assistant_id="42",
            debug_id=None,
        )

    assert completion_persona._has_sustained_persona_ioo_alerts("1", 42) is True


def test_persona_telemetry_sanitizes_assistant_id_and_caps_alert_windows(monkeypatch):
    recorded: list[dict[str, str]] = []

    def _record_histogram(metric_name: str, value: float, labels: dict[str, str] | None = None):  # noqa: ARG001
        recorded.append(dict(labels or {}))

    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_logger.log_histogram", _record_histogram)
    monkeypatch.setattr("tldw_Server_API.app.core.Metrics.metrics_logger.log_counter", lambda *args, **kwargs: None)
    monkeypatch.setattr(completion_persona, "_PERSONA_IOO_WINDOW_MAX_KEYS", 2)

    for assistant_id in (
        "safe-persona",
        "unsafe/persona@example.com",
        "third-persona",
    ):
        completion_persona._record_persona_telemetry_hooks(
            telemetry={"ioo": 0.1, "ior": 0.2, "lcs": 0.05, "safety_flags": []},
            provider="openai",
            model="gpt-4o-mini",
            user_id="1",
            character_id=None,
            assistant_kind="persona",
            assistant_id=assistant_id,
            debug_id=None,
        )

    unsafe_label = recorded[3]["assistant_id"]
    assert unsafe_label.startswith("hash:")
    assert "unsafe/persona@example.com" not in unsafe_label
    with completion_persona._persona_alert_guard:
        assert len(completion_persona._persona_ioo_windows) == 2
