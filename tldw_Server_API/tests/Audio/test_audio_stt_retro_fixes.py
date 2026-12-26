"""Regression tests for Audio Streaming, STT, and Whisper retro Important findings (TASK-17904)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming
from tldw_Server_API.app.core.Audio import quota_helpers
from tldw_Server_API.app.core.Audio.whisper_models import normalize_whisper_model
from tldw_Server_API.app.core.config_sections.stt import load_external_stt_config
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import silero_frames
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Insights import (
    LiveInsightSettings,
    LiveMeetingInsights,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_provider_adapter import (
    ExternalAdapter,
    STTExecutionUnsupportedError,
)

pytestmark = pytest.mark.unit


# --- #4942: Silero CPUExecutionProvider fallback & chat stream turn_detector reset ---


def test_silero_load_predictor_falls_back_to_cpu_execution_provider(tmp_path: Path) -> None:
    model_path = tmp_path / "silero_vad.onnx"
    model_path.write_bytes(b"fake-onnx")
    silero_frames._session.cache_clear()

    provider_attempts: list[list[str]] = []

    class _FakeSession:
        def get_inputs(self) -> list[Any]:
            return [
                SimpleNamespace(name="input", type="tensor(float)", shape=[None, 512]),
                SimpleNamespace(name="sr", type="tensor(int64)", shape=[]),
                SimpleNamespace(name="state", type="tensor(float)", shape=[2, 1, 128]),
            ]

        def get_outputs(self) -> list[Any]:
            return [
                SimpleNamespace(name="output", type="tensor(float)", shape=[None, 1]),
                SimpleNamespace(name="stateN", type="tensor(float)", shape=[2, 1, 128]),
            ]

    def _fake_session_factory(_path: str, *, providers: list[str]) -> _FakeSession:
        provider_attempts.append(list(providers))
        if "CoreMLExecutionProvider" in providers:
            raise RuntimeError("CoreML EP incompatible with Silero export")
        return _FakeSession()

    runtime = SimpleNamespace(
        InferenceSession=_fake_session_factory,
        get_available_providers=lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    try:
        predictor = silero_frames.load_predictor(runtime, model_path, 16000)
        assert predictor.width == 512
        # Second load hits the cached CPU session without re-failing CoreML EP.
        predictor2 = silero_frames.load_predictor(runtime, model_path, 16000)
        assert predictor2.width == 512
        assert provider_attempts == [
            ["CoreMLExecutionProvider", "CPUExecutionProvider"],
            ["CPUExecutionProvider"],
        ]
    finally:
        silero_frames._session.cache_clear()


def test_reset_chat_stream_turn_state_resets_both_transcriber_and_turn_detector() -> None:
    events: list[str] = []
    transcriber = SimpleNamespace(reset=lambda: events.append("transcriber"))
    detector = SimpleNamespace(reset=lambda: events.append("turn_detector"))

    audio_streaming._reset_chat_stream_turn_state(transcriber, detector)
    audio_streaming._reset_chat_stream_turn_state(None, detector)
    # Non-critical reset errors must be swallowed cleanly.
    broken = SimpleNamespace(reset=lambda: (_ for _ in ()).throw(RuntimeError("vad reset error")))
    audio_streaming._reset_chat_stream_turn_state(transcriber, broken)
    assert events == ["transcriber", "turn_detector", "turn_detector", "transcriber"]


# --- #4941: quota_helpers includes asyncpg InterfaceError/InternalClientError & outer_stream cleanup ---


def test_quota_helpers_expected_db_exc_includes_asyncpg_connection_errors() -> None:
    if quota_helpers.asyncpg is None:
        pytest.skip("asyncpg not installed")
    for attr in ("PostgresError", "InterfaceError", "InternalClientError"):
        exc_cls = getattr(quota_helpers.asyncpg, attr, None)
        if exc_cls is not None:
            assert exc_cls in quota_helpers.EXPECTED_DB_EXC


@pytest.mark.asyncio
async def test_guard_audio_ws_work_start_stops_outer_stream_on_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import HTTPException

    stopped = False
    sent: list[dict[str, Any]] = []
    closed_codes: list[int] = []

    class _FakeOuterStream:
        async def send_json(self, payload: dict[str, Any]) -> None:
            sent.append(payload)

        async def stop(self) -> None:
            nonlocal stopped
            stopped = True

    class _FakeWS:
        app = object()

        async def close(self, *, code: int = 1000, reason: str = "") -> None:
            closed_codes.append(code)

    monkeypatch.setattr(
        audio_streaming._app_lifecycle,
        "assert_may_start_work",
        lambda _app, _kind: (_ for _ in ()).throw(HTTPException(status_code=503, detail="draining")),
    )
    ok = await audio_streaming._guard_audio_ws_work_start(
        _FakeWS(),
        kind="audio.chat.stream",
        outer_stream=_FakeOuterStream(),
        request_id="req-drain",
    )
    assert ok is False
    assert stopped is True
    assert closed_codes == [1013]
    assert sent and sent[0]["code"] == "service_unavailable"


@pytest.mark.asyncio
async def test_chat_stream_stops_outer_stream_when_stt_context_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped = False

    class _FakeOuterStream:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            nonlocal stopped
            stopped = True

    class _FakeWS:
        headers: dict[str, str] = {}
        query_params: dict[str, str] = {}
        app = None

        async def accept(self) -> None:
            return None

        async def close(self, *_a: Any, **_kw: Any) -> None:
            return None

    async def _fake_auth(*_a: Any, **_kw: Any) -> tuple[bool, int | None]:
        return True, 7

    async def _cancel_context(*_a: Any, **_kw: Any) -> None:
        raise asyncio.CancelledError

    from tldw_Server_API.app.core.Streaming import streams as streams_mod

    monkeypatch.setattr(audio_streaming._streaming_service, "_audio_ws_authenticate", _fake_auth)
    monkeypatch.setattr(streams_mod, "WebSocketStream", _FakeOuterStream)
    monkeypatch.setattr(audio_streaming, "_stream_stt_context", _cancel_context)

    with pytest.raises(asyncio.CancelledError):
        await audio_streaming.websocket_audio_chat_stream(_FakeWS(), token=None)
    assert stopped is True


# --- #4940: LiveMeetingInsights._emit_live_update re-checks _should_emit_live after advancing watermarks ---


@pytest.mark.asyncio
async def test_live_meeting_insights_coalesced_update_respects_updated_watermark() -> None:
    settings = LiveInsightSettings(
        enabled=True,
        live_updates=True,
        summary_interval_seconds=30.0,
        context_window_segments=10,
    )
    insights = LiveMeetingInsights(websocket=SimpleNamespace(), settings=settings)

    generate_calls: list[list[int]] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def _fake_generate(segments: list[dict[str, Any]], *, stage: str) -> None:
        generate_calls.append([int(s["segment_id"]) for s in segments])
        if len(generate_calls) == 1:
            started.set()
            await release.wait()
        insights._last_summary_segment_id = max(int(s["segment_id"]) for s in segments)
        insights._last_summary_end = max(float(s["segment_end"]) for s in segments)

    insights._generate_and_send = _fake_generate  # type: ignore[method-assign]  # test stub

    # Segment 1 crosses 30s interval and triggers first live update.
    await insights.on_transcript({"is_final": True, "segment_id": 1, "segment_end": 35.0, "text": "first"})
    await asyncio.wait_for(started.wait(), timeout=2.0)

    # Segment 2 arrives 2 seconds later while update 1 is still in flight; old watermark sets _live_requested=True.
    await insights.on_transcript({"is_final": True, "segment_id": 2, "segment_end": 37.0, "text": "second"})
    assert insights._live_requested is True

    release.set()
    await asyncio.wait_for(asyncio.gather(*list(insights._pending)), timeout=2.0)
    # After update 1 advances _last_summary_end to 35.0, segment 2 (37.0) is only 2s later (<30s),
    # so no spurious back-to-back LLM call should fire.
    assert generate_calls == [[1]]


# --- #4939: External STT config validates response_format and plan_batch_execution maps ValueError ---


def test_external_stt_config_validates_response_format_and_adapter_maps_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
        Audio_Transcription_External_Provider as ext_mod,
    )

    with pytest.raises(ValueError, match="response_format"):
        load_external_stt_config(
            None,
            "default",
            env={
                "EXTERNAL_TRANSCRIPTION_DEFAULT_BASE_URL": "https://stt.example/v1/audio/transcriptions",
                "EXTERNAL_TRANSCRIPTION_DEFAULT_RESPONSE_FORMAT": "invalid_xml",
            },
        )

    adapter = ExternalAdapter()
    monkeypatch.setattr(
        ext_mod,
        "load_external_provider_config",
        lambda _name: (_ for _ in ()).throw(ValueError("Invalid external STT timeout")),
    )
    with pytest.raises(STTExecutionUnsupportedError, match="Invalid external STT timeout"):
        adapter.plan_batch_execution(
            model="external:default",
            language=None,
            task="transcribe",
            prompt=None,
            mode="production-v1",
            word_timestamps=False,
            hotwords=None,
            diarization=False,
        )

    # Also catches invalid config returned from load_external_provider_config via validate_external_provider_config.
    bad_cfg = ext_mod.ExternalProviderConfig(
        base_url="not-a-valid-url",
        model="whisper-1",
        response_format="json",
    )
    monkeypatch.setattr(ext_mod, "load_external_provider_config", lambda _name: bad_cfg)
    with pytest.raises(STTExecutionUnsupportedError, match="Invalid base URL"):
        adapter.plan_batch_execution(
            model="external:default",
            language=None,
            task="transcribe",
            prompt=None,
            mode="production-v1",
            word_timestamps=False,
            hotwords=None,
            diarization=False,
        )


# --- #4861: normalize_whisper_model normalizes mixed-case direct sizes ---


def test_normalize_whisper_model_normalizes_mixed_case_direct_sizes() -> None:
    assert normalize_whisper_model("Tiny.en") == "tiny.en"
    assert normalize_whisper_model("LARGE-V3") == "large-v3"
    assert normalize_whisper_model("customlarge", known_sizes=["CustomLarge"]) == "CustomLarge"
    assert normalize_whisper_model("CUSTOMLARGE", known_sizes=["CustomLarge"]) == "CustomLarge"
