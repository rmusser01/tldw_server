from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore
from hypothesis import given
from hypothesis import strategies as st

import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_VibeVoice as vv
from tldw_Server_API.app.core.exceptions import (
    CancelCheckError,
    STTExecutionPlanError,
    TranscriptionCancelled,
)


def _minimal_settings(tmp_path: Path) -> dict[str, Any]:
    return {
        "enabled": True,
        "model_id": "microsoft/VibeVoice-ASR",
        "device": "cpu",
        "dtype": "float32",
        "cache_dir": str(tmp_path / "models"),
        "allow_download": False,
        "sample_rate": 16000,
        "max_new_tokens": 128,
        "vllm_enabled": False,
        "vllm_base_url": "",
        "vllm_model_id": "microsoft/VibeVoice-ASR",
        "vllm_api_key": None,
        "vllm_timeout_seconds": 60,
    }


@pytest.mark.unit
def test_planned_local_model_log_does_not_expose_absolute_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "private-user" / "model"
    model_path.mkdir(parents=True)
    captured: list[str] = []

    class FakeModel:
        def to(self, _device: str) -> FakeModel:
            return self

        def eval(self) -> None:
            return None

    fake_loader = types.SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: FakeModel(),
    )
    fake_torch = types.SimpleNamespace(
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=fake_loader,
            AutoProcessor=fake_loader,
        ),
    )
    monkeypatch.setattr(
        vv.logger,
        "info",
        lambda message, *args: captured.append(message.format(*args)),
    )
    vv._MODEL_CACHE.clear()

    vv._load_local_components(
        {
            "model_id": str(model_path),
            "device": "cpu",
            "dtype": "float32",
            "allow_download": False,
            "model_revision": None,
            "cache_dir": str(tmp_path / "cache"),
            "planned_device": "cpu",
        }
    )

    assert captured
    assert str(model_path) not in "\n".join(captured)


@pytest.mark.unit
def test_normalize_artifact_from_segments() -> None:
    raw_resp = {
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 1.0, "text": "hello", "speaker_id": 1},
            {"start": 1.0, "end": 2.0, "text": "world", "speaker_label": "SPEAKER_1"},
        ],
    }

    artifact = vv._normalize_artifact(
        raw_resp,
        duration_seconds=2.0,
        language_hint=None,
        model_id="microsoft/VibeVoice-ASR",
        source="local",
        hotwords=[],
    )

    assert artifact["text"] == "hello world"
    assert artifact["language"] == "en"
    assert artifact["diarization"]["enabled"] is True
    assert artifact["diarization"]["speakers"] == 1
    assert len(artifact["segments"]) == 2
    assert artifact["segments"][0]["speaker"] == "SPEAKER_1"


@pytest.mark.unit
def test_vllm_untimed_utterances_share_the_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core import http_client

    audio = tmp_path / "sample.wav"
    sf.write(str(audio), np.zeros(30 * 8_000, dtype="float32"), 8_000)
    settings = _minimal_settings(tmp_path)
    settings.update(vllm_enabled=True, vllm_base_url="http://127.0.0.1:8000")
    monkeypatch.setattr(vv, "_resolve_settings", lambda: settings)
    raw = [{"text": word, "speaker_id": i} for i, word in enumerate(("one", "two", "three"))]
    raw.insert(1, {"text": " "})
    monkeypatch.setattr(http_client, "fetch_json", lambda **_: {"utterances": raw})

    artifact = vv.transcribe_with_vibevoice(str(audio))

    assert [(s["start_seconds"], s["end_seconds"], s["speaker_id"]) for s in artifact["segments"]] == [
        (0, 10, 0), (10, 20, 1), (20, 30, 2)
    ]
    assert artifact["text"] == "one two three"


@pytest.mark.unit
def test_partial_timing_preserves_anchors_overlaps_and_zero_length_utterances() -> None:
    raw = [
        {"text": "zero", "start_seconds": 0, "start": 3, "end_seconds": 0, "end": 5},
        {"text": "first", "end": "4"},
        {"text": "second", "start": "bad"},
        {"text": "third", "end": float("inf")},
        {"text": "fourth", "begin": 10, "finish": 14, "speaker_id": 0},
        {"text": "overlap", "start_time": 12, "end_time": 13},
        {"text": "last", "start": -8, "end": -3},
    ]
    rows = vv._normalize_segments(raw, duration_seconds=18)
    assert [(row["start_seconds"], row["end_seconds"]) for row in rows] == [
        (0, 0), (0, 4), (4, 7), (7, 10), (10, 14), (12, 13), (13, 18),
    ]
    assert rows[4]["speaker"] == "SPEAKER_0"


@pytest.mark.unit
def test_unknown_duration_keeps_finite_ordered_intervals_after_a_late_anchor() -> None:
    rows = vv._normalize_segments([
        {"text": "a", "start": 4, "end": 1},
        {"text": "b", "start": float("nan"), "end": "-inf"},
    ], duration_seconds=0)
    assert [(row["start_seconds"], row["end_seconds"]) for row in rows] == [(4, 4), (4, 4)]


@pytest.mark.unit
@given(st.lists(st.tuples(st.none() | st.floats(), st.none() | st.floats()), max_size=20))
def test_missing_times_keep_valid_provider_boundaries(
    times: list[tuple[float | None, float | None]],
) -> None:
    segments = [{"text": "spoken", "start": start, "end": end} for start, end in times]
    rows = vv._normalize_segments(segments, duration_seconds=30.0)
    for row, (start, end) in zip(rows, times, strict=True):
        left, right = row["start_seconds"], row["end_seconds"]
        assert 0 <= left <= right and math.isfinite(right)
        if start is not None and math.isfinite(start) and start >= 0:
            assert left == start
        if end is not None and math.isfinite(end) and end >= left:
            assert right == end


@pytest.mark.unit
@pytest.mark.parametrize("duration", [float("inf"), float("nan")])
def test_unknown_recording_duration_produces_finite_text_fallback(duration: float) -> None:
    artifact = vv._normalize_artifact(
        {"text": "spoken"}, duration_seconds=duration, language_hint="en", model_id="model", source="local", hotwords=[]
    )
    assert artifact["segments"] == [{"start_seconds": 0.0, "end_seconds": 0.0, "Text": "spoken"}]
    assert artifact["usage"]["duration_ms"] is None


@pytest.mark.unit
@pytest.mark.parametrize("at_check", [1, 2], ids=["before_http", "after_http"])
@pytest.mark.parametrize("callback_fails", [False, True], ids=["cancelled", "check_error"])
def test_one_shot_http_cancellation_stops_before_local_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at_check: int, callback_fails: bool
) -> None:
    from tldw_Server_API.app.core import http_client

    audio = tmp_path / "sample.wav"
    sf.write(str(audio), np.zeros(80, dtype="float32"), 8_000)
    settings = _minimal_settings(tmp_path)
    settings.update(vllm_enabled=True, vllm_base_url="http://127.0.0.1:8000")
    monkeypatch.setattr(vv, "_resolve_settings", lambda: settings)
    checks = 0
    requests = 0
    cause = OSError("test callback failed")

    def cancel_check() -> bool:
        nonlocal checks
        checks += 1
        if callback_fails and checks == at_check:
            raise cause
        return checks == at_check

    def fetch(**_kwargs: Any) -> dict[str, str]:
        nonlocal requests
        requests += 1
        return {"text": "transcribed"}

    monkeypatch.setattr(http_client, "fetch_json", fetch)
    monkeypatch.setattr(vv, "_load_audio", lambda *args, **kwargs: pytest.fail("unexpected local decode"))
    monkeypatch.setattr(vv, "_transcribe_local", lambda **kwargs: pytest.fail("unexpected local inference"))
    with pytest.raises(CancelCheckError if callback_fails else TranscriptionCancelled) as thrown:
        vv.transcribe_with_vibevoice(str(audio), cancel_check=cancel_check)
    assert checks == at_check
    assert requests == at_check - 1
    if callback_fails:
        assert thrown.value.__cause__ is cause


@pytest.mark.unit
def test_transcribe_prefers_vllm_when_enabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio_file = tmp_path / "sample.wav"
    sf.write(str(audio_file), np.zeros(1600, dtype="float32"), 16000)

    settings = _minimal_settings(tmp_path)
    settings["vllm_enabled"] = True
    settings["vllm_base_url"] = "http://127.0.0.1:8000"

    monkeypatch.setattr(vv, "_resolve_settings", lambda: dict(settings), raising=True)

    captured: dict[str, Any] = {}

    def _fake_vllm(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "text": "vllm path",
            "language": "en",
            "segments": [{"start_seconds": 0.0, "end_seconds": 0.1, "Text": "vllm path"}],
            "diarization": {"enabled": False, "speakers": None},
            "usage": {"duration_ms": 100, "tokens": None},
            "metadata": {"provider": "vibevoice", "model": "override", "source": "vllm_http"},
        }

    monkeypatch.setattr(vv, "_transcribe_via_vllm_http", _fake_vllm, raising=True)
    monkeypatch.setattr(
        vv, "_transcribe_local", lambda **_: (_ for _ in ()).throw(AssertionError("local called")), raising=True
    )

    artifact = vv.transcribe_with_vibevoice(str(audio_file), model_id="override")
    assert artifact["metadata"]["source"] == "vllm_http"
    assert captured["settings"]["model_id"] == "override"
    assert captured["settings"]["vllm_model_id"] == "override"


@pytest.mark.unit
def test_vllm_failure_falls_back_to_local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = _minimal_settings(tmp_path)
    settings["vllm_enabled"] = True
    settings["vllm_base_url"] = "http://127.0.0.1:8000"

    monkeypatch.setattr(vv, "_resolve_settings", lambda: dict(settings), raising=True)
    monkeypatch.setattr(
        vv, "_transcribe_via_vllm_http", lambda **_: (_ for _ in ()).throw(RuntimeError("boom")), raising=True
    )
    monkeypatch.setattr(
        vv, "_load_audio", lambda *_args, **_kwargs: (np.zeros(1600, dtype="float32"), 16000, 0.1), raising=True
    )

    called = {"local": 0}

    def _fake_local(**kwargs: Any) -> dict[str, Any]:
        called["local"] += 1
        return {
            "text": "local path",
            "language": kwargs.get("language"),
            "segments": [{"start_seconds": 0.0, "end_seconds": 0.1, "Text": "local path"}],
            "diarization": {"enabled": False, "speakers": None},
            "usage": {"duration_ms": 100, "tokens": None},
            "metadata": {"provider": "vibevoice", "model": kwargs["settings"]["model_id"], "source": "local"},
        }

    monkeypatch.setattr(vv, "_transcribe_local", _fake_local, raising=True)

    artifact = vv.transcribe_with_vibevoice(str(tmp_path / "audio.wav"))
    assert artifact["metadata"]["source"] == "local"
    assert called["local"] == 1


@pytest.mark.unit
def test_legacy_vllm_cancel_check_error_never_uses_local_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    settings = _minimal_settings(tmp_path)
    settings["vllm_enabled"] = True
    settings["vllm_base_url"] = "http://127.0.0.1:8000"
    cancel_error = CancelCheckError("cancel callback failed")
    monkeypatch.setattr(
        vv,
        "_resolve_settings",
        lambda: dict(settings),
    )
    monkeypatch.setattr(
        vv,
        "_transcribe_via_vllm_http",
        lambda **_kwargs: (_ for _ in ()).throw(cancel_error),
    )
    monkeypatch.setattr(
        vv,
        "_load_audio",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("cancellation error used local fallback")),
    )

    with pytest.raises(CancelCheckError) as exc_info:
        vv.transcribe_with_vibevoice(str(audio))

    assert exc_info.value is cancel_error


@pytest.mark.unit
def test_legacy_vllm_http_keeps_default_redirect_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio")
    settings = _minimal_settings(tmp_path)
    settings["vllm_base_url"] = "http://127.0.0.1:8000"
    captured: dict[str, Any] = {}

    def fake_fetch_json(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"text": "redirect-safe"}

    from tldw_Server_API.app.core import http_client

    monkeypatch.setattr(
        http_client,
        "fetch_json",
        fake_fetch_json,
    )
    monkeypatch.setattr(
        vv,
        "_audio_duration_seconds",
        lambda _path: 1.0,
    )

    artifact = vv._transcribe_via_vllm_http(
        audio_path=audio,
        base_dir=tmp_path,
        settings=settings,
        language="en",
        hotwords=[],
        cancel_check=None,
    )

    assert "allow_redirects" not in captured
    assert artifact["text"] == "redirect-safe"


@pytest.mark.unit
def test_legacy_vllm_endpoint_keeps_urljoin_behavior() -> None:
    assert (
        vv._resolve_vllm_endpoint("https://example.com/prefix?legacy=value")
        == "https://example.com/v1/audio/transcriptions"
    )


@pytest.mark.unit
def test_planned_vllm_http_disables_redirects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"audio")
    settings = _minimal_settings(tmp_path)
    settings.update(
        endpoint="http://127.0.0.1:8000/v1/audio/transcriptions",
        endpoint_id="sha256:" + "a" * 64,
    )
    captured: dict[str, Any] = {}

    def fake_fetch_json(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"text": "redirect-safe"}

    from tldw_Server_API.app.core import http_client

    monkeypatch.setattr(
        http_client,
        "fetch_json",
        fake_fetch_json,
    )
    monkeypatch.setattr(
        vv,
        "_audio_duration_seconds",
        lambda _path: 1.0,
    )

    artifact = vv._transcribe_via_vllm_http(
        audio_path=audio,
        base_dir=tmp_path,
        settings=settings,
        language="en",
        hotwords=[],
        cancel_check=None,
    )

    assert captured["allow_redirects"] is False
    assert captured["data"]["model"] == ("microsoft/VibeVoice-ASR")
    assert artifact["text"] == "redirect-safe"


@pytest.mark.unit
def test_planned_local_processor_never_drops_language_or_hotwords() -> None:
    calls: list[dict[str, Any]] = []

    def processor(**kwargs: Any) -> object:
        calls.append(kwargs)
        if "language" in kwargs or "hotwords" in kwargs:
            raise TypeError("unsupported optional input")
        return object()

    with pytest.raises(STTExecutionPlanError, match="semantics"):
        vv._build_processor_inputs(
            processor,
            audio_np=np.zeros(10, dtype="float32"),
            sample_rate=16000,
            language="en",
            hotwords=["private-hotword"],
            strict_semantics=True,
        )

    assert len(calls) == 1


@pytest.mark.unit
def test_planned_local_transcribe_never_retries_without_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class Model:
        def transcribe(self, _audio: object, **kwargs: Any) -> object:
            calls.append(kwargs)
            if "language" in kwargs:
                raise TypeError("language unsupported")
            return {"text": "silently dropped language"}

    monkeypatch.setattr(
        vv,
        "_load_local_components",
        lambda _settings: (object(), Model(), "cpu"),
    )

    with pytest.raises(STTExecutionPlanError, match="semantics"):
        vv._transcribe_local(
            audio_np=np.zeros(10, dtype="float32"),
            sample_rate=16000,
            duration_seconds=0.1,
            settings={
                "model_id": "local-model",
                "max_new_tokens": 10,
                "strict_semantics": True,
            },
            language="en",
            hotwords=[],
            cancel_check=None,
        )

    assert len(calls) == 1
