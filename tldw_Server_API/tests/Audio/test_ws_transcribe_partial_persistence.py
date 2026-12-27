"""Tests for optional transcript persistence in /audio/stream/transcribe."""

from __future__ import annotations

import importlib.machinery
import json
import sys
import types
from collections.abc import Awaitable, Callable
from configparser import ConfigParser
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

import tldw_Server_API.app.core.Metrics.metrics_manager as metrics_manager
from tldw_Server_API.app.core.exception_types import MODERATION_EXECUTION_REASONS, ModerationExecutionError

# Stub heavyweight audio deps before importing endpoint modules.
if "torch" not in sys.modules:
    _fake_torch = types.ModuleType("torch")
    _fake_torch.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
    _fake_torch.Tensor = object
    _fake_torch.nn = types.SimpleNamespace(Module=object)
    _fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = _fake_torch

if "faster_whisper" not in sys.modules:
    _fake_fw = types.ModuleType("faster_whisper")
    _fake_fw.__spec__ = importlib.machinery.ModuleSpec("faster_whisper", loader=None)

    class _StubWhisperModel:
        def __init__(self, *args, **kwargs):
            pass

    _fake_fw.WhisperModel = _StubWhisperModel
    _fake_fw.BatchedInferencePipeline = _StubWhisperModel
    sys.modules["faster_whisper"] = _fake_fw

if "transformers" not in sys.modules:
    _fake_tf = types.ModuleType("transformers")
    _fake_tf.__spec__ = importlib.machinery.ModuleSpec("transformers", loader=None)

    class _StubProcessor:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    class _StubModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

    _fake_tf.AutoProcessor = _StubProcessor
    _fake_tf.Qwen2AudioForConditionalGeneration = _StubModel
    sys.modules["transformers"] = _fake_tf

from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming
from tldw_Server_API.app.core import config as config_module


class DummyWebSocket:
    """Minimal WebSocket stub for direct websocket_transcribe invocation."""

    def __init__(self, query_params: dict[str, str] | None = None) -> None:
        self.headers: dict[str, str] = {}
        self.query_params: dict[str, str] = query_params or {}
        self.client = SimpleNamespace(host="127.0.0.1")
        self.state = SimpleNamespace()
        self.sent_json: list[dict[str, Any]] = []
        self.closed = False
        self.close_code: int | None = None
        self.close_calls: list[int] = []
        self.accepted = False
        self.application_state = None

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent_json.append(payload)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:  # noqa: ARG002
        self.closed = True
        self.close_code = code
        self.close_calls.append(code)


class DummyMediaDB:
    """Tracks connection release calls."""

    def __init__(self) -> None:
        self.release_count = 0

    def release_context_connection(self) -> None:
        self.release_count += 1


async def _emit_result(
    socket: Any,
    callback: Callable[[dict[str, Any], str], Awaitable[None]] | None,
    payload: dict[str, Any],
    full_text: str = "",
) -> None:
    if callback is not None:
        await callback(payload, full_text)
    await socket.send_json(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["transcription", "full_transcript"])
@pytest.mark.parametrize("fail_operation", [None, "redact_many", "redact"])
async def test_transcript_emission_checks_frame_and_snapshot_before_saving(
    monkeypatch, kind, fail_operation,
):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Moderation.execution_runner import ModerationExecutionRunner

    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    text = "Please contact alice@example.com"
    result = {"type": "transcription", "text": text, "is_final": True, "segments": [{"text": text}]}

    class Transcriber:
        def __init__(self, config):
            self.config = config

        def initialize(self):
            pass

        async def process_audio_chunk(self, _pcm):
            return result if kind == "transcription" else None

        def get_full_transcript(self):
            return text

        def reset(self):
            pass

        def cleanup(self):
            pass

    input_frames = [
        {"type": "config", "model": "parakeet", "sample_rate": 16000},
        {"type": "audio", "data": "AAAAAA=="},
    ]
    if kind == "full_transcript":
        input_frames.append({"type": "commit"})
    frames = iter(input_frames)

    class Socket(DummyWebSocket):
        async def receive_text(self):
            frame = next(frames, None)
            if frame is None:
                raise WebSocketDisconnect()
            return json.dumps(frame)

    writes = []
    checks = []
    db = DummyMediaDB()
    execute = ModerationExecutionRunner.execute

    def observe(self, request, scope):
        checks.append(request.operation)
        if request.operation == fail_operation:
            raise ModerationExecutionError("worker_unavailable")
        return execute(self, request, scope)

    def save(_db, *, media_id, transcription, idempotency_key, **_kwargs):
        writes.append((media_id, transcription, idempotency_key))
        return {"id": 1}

    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", Transcriber)
    monkeypatch.setattr(ModerationExecutionRunner, "execute", observe)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: db)
    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", save)
    ws = Socket(query_params={"persist_transcript": "1", "media_id": "42"})
    await audio_streaming.websocket_transcribe(ws, token=None)

    emitted = [frame for frame in ws.sent_json if frame.get("type") == kind]
    if fail_operation is not None:
        assert writes == [] and emitted == []
        assert ws.close_calls[0] == 1011
        assert [frame["code"] for frame in ws.sent_json if frame.get("type") == "error"] == ["moderation_unavailable"]
    else:
        assert checks == ["redact_many", "redact"]
        (media_id, snapshot, key), = writes
        assert (media_id, snapshot) == (42, "Please contact [PII]")
        assert key.startswith("audio-ws:") and db.release_count == 1
        frame, = emitted
        assert frame["text"] == snapshot
        if kind == "transcription":
            assert frame["segments"] == [{"text": snapshot}]


@pytest.fixture(autouse=True)
def _mock_transcribe_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch auth/quota dependencies so tests focus on persistence behavior."""

    async def _auth(*_args: Any, **_kwargs: Any) -> tuple[bool, int]:
        return True, 1

    async def _can_start_stream(_user_id: int) -> tuple[bool, str | None]:
        return True, None

    async def _finish_stream(_user_id: int) -> None:
        return None

    async def _allow_minutes(_uid: int, _minutes: float, **_kwargs) -> tuple[bool, float | None]:
        return True, None

    monkeypatch.setattr("tldw_Server_API.app.core.Audio.streaming_service._audio_ws_authenticate", _auth)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.can_start_stream", _can_start_stream)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.finish_stream", _finish_stream)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.consume_daily_minutes", _allow_minutes)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.settings.is_multi_user_mode", lambda: False)

    # Import unified streaming before patching the shared streams module so
    # these tests do not leak a patched WebSocketStream binding into later
    # Audio_Streaming_Unified imports.
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified  # noqa: F401

    # Force websocket_transcribe to use its simple _BareStream adapter.
    import tldw_Server_API.app.core.Streaming.streams as streams_mod

    class _FailWebSocketStream:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("force bare stream path for tests")

    monkeypatch.setattr(streams_mod, "WebSocketStream", _FailWebSocketStream)


@pytest.mark.asyncio
async def test_stream_transcribe_persists_partial_and_final(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = DummyWebSocket(
        query_params={
            "persist_transcript": "1",
            "persist_partial_transcript": "1",
            "media_id": "42",
        }
    )
    db = DummyMediaDB()
    calls: list[dict[str, Any]] = []
    writes_before_partial: list[int] = []

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: db)

    def _upsert(
        db_instance,
        media_id: int,
        transcription: str,
        whisper_model: str,
        created_at=None,
        **kwargs: Any,
    ):  # noqa: ANN001
        calls.append(
            {
                "db": db_instance,
                "media_id": media_id,
                "transcription": transcription,
                "whisper_model": whisper_model,
                "created_at": created_at,
                **kwargs,
            }
        )
        return {"id": len(calls)}

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", _upsert)

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        on_transcript_result=None,
    ):
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config", "transcription_model": "stream-live-model"}, config)
        partial = {"type": "partial", "text": "hello", "is_final": False}
        if on_transcript_result is not None:
            await on_transcript_result(partial, "")
        await _emit_result(_websocket, on_transcript_result, {"type": "status", "text": "not a transcript"})
        writes_before_partial.append(len(calls))
        await _websocket.send_json(partial)
        await _emit_result(
            _websocket, on_transcript_result,
            {"type": "transcription", "text": "hello world", "is_final": True}, "hello world",
        )
        full = {"type": "full_transcript", "text": "hello world final"}
        await _emit_result(_websocket, on_transcript_result, full, "hello world final")
        await _websocket.send_json(full)

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    await audio_streaming.websocket_transcribe(ws, token=None)

    assert writes_before_partial == [0]
    assert [call["transcription"] for call in calls] == ["hello", "hello world", "hello world final"]
    assert all(call["media_id"] == 42 for call in calls)
    assert all(call["whisper_model"] == "stream-live-model" for call in calls)
    assert len({call.get("idempotency_key") for call in calls}) == 1
    assert all(str(call.get("idempotency_key", "")).startswith("audio-ws:") for call in calls)
    assert db.release_count == 1


@pytest.mark.asyncio
async def test_stream_transcribe_skips_persistence_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = DummyWebSocket(query_params={"media_id": "42"})
    calls: list[dict[str, Any]] = []

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: DummyMediaDB())

    def _upsert(
        db_instance,
        media_id: int,
        transcription: str,
        whisper_model: str,
        created_at=None,
        **kwargs: Any,
    ):  # noqa: ANN001
        calls.append(
            {
                "db": db_instance,
                "media_id": media_id,
                "transcription": transcription,
                "whisper_model": whisper_model,
                "created_at": created_at,
                **kwargs,
            }
        )
        return {"id": len(calls)}

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", _upsert)

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        on_transcript_result=None,
    ):
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config"}, config)
        await _emit_result(_websocket, on_transcript_result, {"type": "partial", "text": "hello", "is_final": False})
        await _emit_result(_websocket, on_transcript_result, {"type": "full_transcript", "text": "hello final"}, "hello final")

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    await audio_streaming.websocket_transcribe(ws, token=None)

    assert calls == []


@pytest.mark.asyncio
async def test_stream_transcribe_persistence_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = DummyWebSocket(
        query_params={
            "persist_transcript": "1",
            "persist_partial_transcript": "1",
            "media_id": "42",
        }
    )
    db = DummyMediaDB()
    call_count = {"count": 0}

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: db)

    def _upsert_raises(
        db_instance,
        media_id: int,
        transcription: str,
        whisper_model: str,
        created_at=None,
        **kwargs: Any,
    ):  # noqa: ANN001
        _ = (db_instance, media_id, transcription, whisper_model, created_at, kwargs)
        call_count["count"] += 1
        raise RuntimeError("simulated persistence failure")

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", _upsert_raises)

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        on_transcript_result=None,
    ):
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config"}, config)
        await _emit_result(_websocket, on_transcript_result, {"type": "partial", "text": "hello", "is_final": False})
        await _emit_result(
            _websocket, on_transcript_result,
            {"type": "transcription", "text": "hello world", "is_final": True}, "hello",
        )
        await _emit_result(
            _websocket, on_transcript_result, {"type": "full_transcript", "text": "hello world final"}, "hello world final",
        )

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    await audio_streaming.websocket_transcribe(ws, token=None)

    assert call_count["count"] == 1
    assert any(
        msg.get("type") == "warning" and msg.get("warning_type") == "transcript_persistence_unavailable"
        for msg in ws.sent_json
    )
    assert db.release_count == 1


@pytest.mark.asyncio
async def test_stream_transcribe_uses_default_streaming_model_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = DummyWebSocket()

    cfg = ConfigParser()
    cfg.add_section("STT-Settings")
    cfg.set("STT-Settings", "default_streaming_transcription_model", "parakeet-onnx")
    cfg.set("STT-Settings", "nemo_model_variant", "standard")
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: cfg)

    captured: dict[str, str] = {}

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,  # noqa: ARG001
        on_transcript_result=None,  # noqa: ARG001
        on_full_transcript=None,  # noqa: ARG001
    ):
        captured["model"] = str(getattr(config, "model", ""))
        captured["variant"] = str(getattr(config, "model_variant", ""))

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    await audio_streaming.websocket_transcribe(ws, token=None)

    assert captured.get("model") == "parakeet"
    assert captured.get("variant") == "onnx"


def test_default_streaming_model_auto_uses_mlx_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ConfigParser()
    cfg.add_section("STT-Settings")
    cfg.set("STT-Settings", "default_streaming_transcription_model", "auto")
    cfg.set("STT-Settings", "nemo_model_variant", "onnx")
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: cfg)
    monkeypatch.setattr(config_module.platform, "system", lambda: "Darwin")

    model, variant, _ = audio_streaming._resolve_default_streaming_model()

    assert model == "parakeet"
    assert variant == "mlx"


def test_default_streaming_model_auto_uses_onnx_off_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ConfigParser()
    cfg.add_section("STT-Settings")
    cfg.set("STT-Settings", "default_streaming_transcription_model", "auto")
    cfg.set("STT-Settings", "nemo_model_variant", "mlx")
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: cfg)
    monkeypatch.setattr(config_module.platform, "system", lambda: "Linux")

    model, variant, _ = audio_streaming._resolve_default_streaming_model()

    assert model == "parakeet"
    assert variant == "onnx"


@pytest.mark.asyncio
async def test_stream_transcribe_emits_redaction_metric_for_outbound_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_policy import STTPolicy

    ws = DummyWebSocket()
    metrics_manager._metrics_registry = None
    registry = metrics_manager.get_metrics_registry()

    async def _resolve_policy(*_args: Any, **_kwargs: Any) -> STTPolicy:
        return STTPolicy(
            org_id=None,
            delete_audio_after_success=True,
            audio_retention_hours=0.0,
            redact_pii=True,
            allow_unredacted_partials=False,
            redact_categories=["pii_email"],
        )

    async def _mock_handle(
        _websocket,
        _config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,  # noqa: ARG001
        on_transcript_result=None,  # noqa: ARG001
        on_full_transcript=None,  # noqa: ARG001
    ) -> None:
        await _websocket.send_json(
            {"type": "transcription", "text": "contact alice@example.com", "is_final": True}
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_policy.resolve_effective_stt_policy", _resolve_policy)
    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    try:
        await audio_streaming.websocket_transcribe(ws, token=None)

        assert ws.sent_json
        assert ws.sent_json[0]["text"] == "contact [PII]"
        assert registry.get_cumulative_counter(
            "audio_stt_redaction_total",
            {"endpoint": "audio.stream.transcribe", "redaction_outcome": "applied"},
        ) == 1
    finally:
        metrics_manager._metrics_registry = None


@pytest.mark.asyncio
async def test_stream_transcribe_emits_started_metric_with_resolved_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = DummyWebSocket()

    metrics_manager._metrics_registry = None
    registry = metrics_manager.get_metrics_registry()
    monkeypatch.setattr(
        audio_streaming,
        "_resolve_default_streaming_model",
        lambda: ("mystery-provider", "standard", "distil-large-v3"),
    )

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        on_transcript_result=None,  # noqa: ARG001
        on_full_transcript=None,  # noqa: ARG001
    ):
        config.model = "parakeet-ctc-0.6b"
        config.model_variant = "onnx"
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config", "transcription_model": "parakeet-ctc-0.6b"}, config)

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    try:
        await audio_streaming.websocket_transcribe(ws, token=None)

        assert registry.get_cumulative_counter_total("audio_stt_streaming_sessions_started_total") == 1
        assert registry.get_cumulative_counter(
            "audio_stt_streaming_sessions_started_total",
            {"provider": "nemo"},
        ) == 1
        assert registry.get_cumulative_counter(
            "audio_stt_streaming_sessions_started_total",
            {"provider": "other"},
        ) == 0
    finally:
        metrics_manager._metrics_registry = None


@pytest.mark.asyncio
async def test_stream_transcribe_redacts_partial_and_final_payloads_when_partials_must_be_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    monkeypatch.setenv("STT_ALLOW_UNREDACTED_PARTIALS", "0")

    ws = DummyWebSocket(
        query_params={
            "persist_transcript": "1",
            "persist_partial_transcript": "1",
            "media_id": "42",
        }
    )
    db = DummyMediaDB()
    calls: list[dict[str, Any]] = []

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: db)

    def _upsert(
        db_instance,
        media_id: int,
        transcription: str,
        whisper_model: str,
        created_at=None,
        **kwargs: Any,
    ):  # noqa: ANN001
        calls.append(
            {
                "db": db_instance,
                "media_id": media_id,
                "transcription": transcription,
                "whisper_model": whisper_model,
                "created_at": created_at,
                **kwargs,
            }
        )
        return {"id": len(calls)}

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", _upsert)

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        on_transcript_result=None,
    ):
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config", "transcription_model": "stream-live-model"}, config)
        await _emit_result(
            _websocket, on_transcript_result, {"type": "partial", "text": "contact alice@example.com", "is_final": False},
        )
        await _emit_result(
            _websocket, on_transcript_result,
            {"type": "transcription", "text": "contact alice@example.com now", "is_final": True},
            "contact alice@example.com now",
        )
        await _emit_result(
            _websocket, on_transcript_result, {"type": "full_transcript", "text": "contact alice@example.com now"},
            "contact alice@example.com now",
        )

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    await audio_streaming.websocket_transcribe(ws, token=None)

    partials = [payload for payload in ws.sent_json if payload.get("type") == "partial"]
    finals = [
        payload
        for payload in ws.sent_json
        if payload.get("type") in {"transcription", "full_transcript"}
    ]
    assert partials and finals
    assert all("[PII]" in payload["text"] for payload in partials)
    assert all("[PII]" in payload["text"] for payload in finals)
    assert calls
    assert all("[PII]" in call["transcription"] for call in calls)
    assert all("alice@example.com" not in call["transcription"] for call in calls)


@pytest.mark.asyncio
async def test_stream_transcribe_allows_unredacted_partials_but_redacts_final_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    monkeypatch.setenv("STT_ALLOW_UNREDACTED_PARTIALS", "1")

    ws = DummyWebSocket(
        query_params={
            "persist_transcript": "1",
            "persist_partial_transcript": "1",
            "media_id": "42",
        }
    )
    db = DummyMediaDB()
    calls: list[dict[str, Any]] = []

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: db)

    def _upsert(
        db_instance,
        media_id: int,
        transcription: str,
        whisper_model: str,
        created_at=None,
        **kwargs: Any,
    ):  # noqa: ANN001
        calls.append(
            {
                "db": db_instance,
                "media_id": media_id,
                "transcription": transcription,
                "whisper_model": whisper_model,
                "created_at": created_at,
                **kwargs,
            }
        )
        return {"id": len(calls)}

    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", _upsert)

    async def _mock_handle(
        _websocket,
        config,
        *,
        on_audio_seconds=None,  # noqa: ARG001
        on_resumed_audio_seconds=None,  # noqa: ARG001
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        on_transcript_result=None,
    ):
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config", "transcription_model": "stream-live-model"}, config)
        await _emit_result(
            _websocket, on_transcript_result, {"type": "partial", "text": "contact alice@example.com", "is_final": False},
        )
        await _emit_result(
            _websocket, on_transcript_result,
            {"type": "full_transcript", "text": "contact alice@example.com now", "is_final": True},
            "contact alice@example.com now",
        )

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", _mock_handle)

    await audio_streaming.websocket_transcribe(ws, token=None)

    partials = [payload for payload in ws.sent_json if payload.get("type") == "partial"]
    finals = [payload for payload in ws.sent_json if payload.get("type") == "full_transcript"]
    assert partials and finals
    assert partials[0]["text"] == "contact alice@example.com"
    assert "[PII]" in finals[0]["text"]
    assert any(call["transcription"] == "contact alice@example.com" for call in calls)
    assert any("[PII]" in call["transcription"] for call in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", [audio_streaming.websocket_transcribe, audio_streaming.websocket_audio_chat_stream])
async def test_policy_outage_closes_before_reading_audio(route, monkeypatch):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.Usage import audio_quota

    ws = DummyWebSocket()
    ws.state.auth_principal = AuthPrincipal(kind="user", user_id=1, active_org_id=27)
    ws.receive_text = AsyncMock(side_effect=WebSocketDisconnect())
    lookup = AsyncMock(side_effect=TimeoutError("private"))
    start = AsyncMock(return_value=(False, "unused"))
    monkeypatch.setattr(database, "get_db_pool", lookup)
    monkeypatch.setattr(audio_quota, "can_start_stream", start)
    await route(ws, token=None)
    assert ws.close_calls == [1013]
    assert [payload["code"] for payload in ws.sent_json] == ["stt_policy_unavailable"]
    assert "private" not in str(ws.sent_json)
    ws.receive_text.assert_not_awaited()
    start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("redact,allow_partial", [(True, False), (True, True), (False, False)])
async def test_parakeet_transcript_events_obey_org_policy(monkeypatch, redact, allow_partial):
    """Run real partial, final and commit callbacks, replacing only the local decoder and storage."""
    import base64
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Parakeet_Core_Streaming import transcriber

    address = "alice@example.com"
    monkeypatch.setattr(transcriber, "_variant_decode_fn", lambda *_: lambda audio, rate: address)
    monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=object()))
    monkeypatch.setattr(
        stt_policy.AuthnzOrgSttSettingsRepo,
        "get_settings",
        AsyncMock(return_value={
            "redact_pii": redact, "allow_unredacted_partials": allow_partial, "redact_categories": ["pii_email"],
        }),
    )
    monkeypatch.setattr(metrics_manager, "_metrics_registry", None)
    registry = metrics_manager.get_metrics_registry()
    frames = iter([
        {
            "type": "config", "model": "parakeet", "sample_rate": 16000,
            "enable_vad": False, "enable_partial": True, "chunk_duration": 1.0,
            "protocol_version": 1, "mode": "dictate", "audio_format": "pcm16", "channels": 1,
        },
        {"type": "audio", "data": base64.b64encode(b"\x01\x00" * 12000).decode("ascii")},
        {"type": "audio", "data": base64.b64encode(b"\x01\x00" * 4000).decode("ascii")},
        {"type": "commit"},
        {"type": "stop"},
    ])

    class Socket(DummyWebSocket):
        async def receive_text(self):
            frame = next(frames, None)
            if frame is None:
                raise WebSocketDisconnect()
            return json.dumps(frame)

    ws = Socket()
    ws.state.auth_principal = AuthPrincipal(kind="user", user_id=1, active_org_id=27)
    await audio_streaming.websocket_transcribe(ws, token=None)
    transcript = [f for f in ws.sent_json if f.get("type") in {"partial", "final", "full_transcript"}]
    assert [frame["type"] for frame in transcript] == ["partial", "final", "full_transcript"]
    protected = "[PII]" if redact else address
    assert [frame["text"] for frame in transcript] == [address if allow_partial else protected, protected, protected]
    assert transcript[1]["chunk_end"] == 1.0 and transcript[1]["is_final"]
    assert registry.get_cumulative_counter(
        "audio_stt_redaction_total",
        {"endpoint": "audio.stream.transcribe", "redaction_outcome": "applied" if redact else "not_requested"},
    ) == 3 - int(allow_partial)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", sorted(MODERATION_EXECUTION_REASONS))
@pytest.mark.parametrize("operation", ["redact", "redact_many"])
async def test_moderation_failure_is_terminal_before_transcript_persistence(monkeypatch, tmp_path, reason, operation):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.Moderation.execution_incidents import prepare_moderation_incident_store
    from tldw_Server_API.app.core.Moderation.execution_runner import ModerationExecutionRunner

    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("MODERATION_REVIEW_DB_PATH", str(tmp_path / "review.db"))
    prepare_moderation_incident_store()
    ws = DummyWebSocket(query_params={"persist_transcript": "1", "persist_partial_transcript": "1", "media_id": "42"})
    save = Mock()
    monkeypatch.setattr("tldw_Server_API.app.core.DB_Management.media_db.legacy_transcripts.upsert_transcript", save)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.DB_Deps._resolve_media_db_for_user", lambda _user: DummyMediaDB())

    execute = ModerationExecutionRunner.execute

    def fail(self, request, scope):
        if request.operation == operation:
            raise ModerationExecutionError(reason)
        return execute(self, request, scope)

    monkeypatch.setattr(ModerationExecutionRunner, "execute", fail)

    async def handle(socket, config, **callbacks):
        await _emit_result(
            socket, callbacks["on_transcript_result"],
            {
                "type": "transcription", "text": "private transcript", "is_final": True,
                "segments": [{"text": "private segment"}],
            },
            "private cached snapshot",
        )
        await socket.send_json({"type": "done"})

    monkeypatch.setattr("tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket", handle)
    await audio_streaming.websocket_transcribe(ws, token=None)
    assert any(frame.get("code") == "moderation_unavailable" for frame in ws.sent_json)
    assert all(frame.get("type") not in {"transcription", "full_transcript", "done"} for frame in ws.sent_json)
    assert "private" not in str(ws.sent_json)
    assert ws.closed
    save.assert_not_called()


@pytest.mark.asyncio
async def test_billing_distinguishes_periodic_and_final_flushes_across_sockets(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    enforcer = MagicMock()
    enforcer.check_limit = AsyncMock(return_value=SimpleNamespace(should_block=False))
    monkeypatch.setattr(audio_streaming, "billing_checks_active", AsyncMock(return_value=True))
    monkeypatch.setattr(audio_streaming, "get_websocket_auth_principal", lambda ws: SimpleNamespace(user_id=1))
    monkeypatch.setattr(audio_streaming, "resolve_org_id_for_principal", AsyncMock(return_value=27))
    monkeypatch.setattr(audio_streaming, "get_billing_enforcer", lambda: enforcer)
    record = AsyncMock(return_value=1)
    monkeypatch.setattr("tldw_Server_API.app.core.Resource_Governance.cost_units.record_cost_units_for_entity", record)

    async def deliver(_ws, _config, **kwargs):
        for seconds in (60, 60, 35):
            await kwargs["on_audio_seconds"](seconds, 16000)
        # Replayed buffered audio is subject only to the user's limit.
        await kwargs["on_resumed_audio_seconds"](60, 16000)

    monkeypatch.setattr(audio_streaming, "handle_unified_websocket", deliver)
    for _ in range(2):
        ws = DummyWebSocket(query_params={"request_id": "shared-trace"})
        await audio_streaming.websocket_transcribe(ws)
    charges = [call.kwargs for call in record.await_args_list]
    assert [row["minutes"] for row in charges] == [1.0] * 6
    assert len({row["op_id"] for row in charges}) == 6
    assert all("shared-trace" not in row["op_id"] and row["entity_value"] == "27" for row in charges)


@pytest.mark.asyncio
@pytest.mark.parametrize("allow", [True, False])
async def test_transcribe_resumed_minute_meter(monkeypatch, allow):
    """A buffered frame only spends its second once, immediately before decoding."""
    from unittest.mock import AsyncMock, MagicMock

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as unified

    # The public handshake remains strict v1. Exercise a negotiated control
    # session directly without changing which handshakes are accepted.
    configure = unified.WSControlSession.apply_config

    def negotiated(session, frame):
        session.config.ws_control_v2_enabled = True
        return configure(session, {"protocol_version": 2})

    monkeypatch.setattr(unified.WSControlSession, "apply_config", negotiated)
    frames = iter(
        [
            {"type": "config", "model": "parakeet", "sample_rate": 16000},
            {"type": "control", "action": "pause"},
            {"type": "audio", "data": "AAAAAA=="},
            {"type": "control", "action": "resume"},
            {"type": "control", "action": "resume"},
        ]
    )
    events = []

    class Socket(DummyWebSocket):
        async def receive_text(self):
            frame = next(frames, None)
            if frame is None:
                raise WebSocketDisconnect()
            events.append(frame.get("action", frame["type"]))
            return json.dumps(frame)

    async def charge(*args, operation_id, **kwargs):
        events.append("charge")
        return allow, 0

    transcriber = MagicMock(spec=["initialize", "process_audio_chunk", "cleanup"])
    transcriber.process_audio_chunk = AsyncMock(return_value=None)
    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", lambda *_: transcriber)
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.audio_quota.consume_daily_minutes", charge)
    ws = Socket()
    await audio_streaming.websocket_transcribe(ws, token=None)
    assert events[:5] == ["config", "pause", "audio", "resume", "charge"]  # nosec B101
    assert events.count("charge") == 1  # nosec B101
    assert transcriber.process_audio_chunk.await_count == int(allow)  # nosec B101
