"""Tests for optional transcript persistence in /audio/stream/transcribe."""

from __future__ import annotations

import asyncio
import importlib.machinery
import json
import sys
import threading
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

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.endpoints.audio import audio_streaming
from tldw_Server_API.app.core import config as config_module
from tldw_Server_API.app.core.DB_Management.media_db import legacy_transcripts
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import stt_policy
from tldw_Server_API.app.core.Usage import audio_quota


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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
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

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

    await audio_streaming.websocket_transcribe(ws, token=None)

    assert writes_before_partial == [0]
    assert [call["transcription"] for call in calls] == ["hello", "hello world", "hello world final"]
    assert all(call["media_id"] == 42 for call in calls)
    assert all(call["whisper_model"] == "stream-live-model" for call in calls)
    assert len({call.get("idempotency_key") for call in calls}) == 1
    assert all(str(call.get("idempotency_key", "")).startswith("audio-ws:") for call in calls)
    assert db.release_count == len(calls)


@pytest.mark.asyncio
async def test_stream_transcribe_skips_persistence_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = DummyWebSocket(query_params={"media_id": "42", "persist_transcript": "0"})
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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
        on_transcript_result=None,
    ):
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config"}, config)
        await _emit_result(_websocket, on_transcript_result, {"type": "partial", "text": "hello", "is_final": False})
        await _emit_result(_websocket, on_transcript_result, {"type": "full_transcript", "text": "hello final"}, "hello final")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

    await audio_streaming.websocket_transcribe(ws, token=None)

    assert calls == []
    assert [msg["text"] for msg in ws.sent_json if "text" in msg] == ["hello", "hello final"]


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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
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

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,  # noqa: ARG001
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
        on_transcript_result=None,  # noqa: ARG001
        on_full_transcript=None,  # noqa: ARG001
    ):
        captured["model"] = str(getattr(config, "model", ""))
        captured["variant"] = str(getattr(config, "model_variant", ""))

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,  # noqa: ARG001
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
        on_transcript_result=None,  # noqa: ARG001
        on_full_transcript=None,  # noqa: ARG001
    ) -> None:
        await _websocket.send_json(
            {"type": "transcription", "text": "contact alice@example.com", "is_final": True}
        )

    monkeypatch.setattr("tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.stt_policy.resolve_effective_stt_policy", _resolve_policy)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
        on_transcript_result=None,  # noqa: ARG001
        on_full_transcript=None,  # noqa: ARG001
    ):
        config.model = "parakeet-ctc-0.6b"
        config.model_variant = "onnx"
        if on_stream_config_resolved is not None:
            await on_stream_config_resolved({"type": "config", "transcription_model": "parakeet-ctc-0.6b"}, config)

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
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

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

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
        on_heartbeat=None,  # noqa: ARG001
        on_stream_config_resolved=None,
        should_snapshot_transcript=None,  # noqa: ARG001 -- Match the streaming callback signature without building a snapshot in this test double.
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

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        _mock_handle,
    )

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

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        deliver,
    )
    for _ in range(2):
        ws = DummyWebSocket(query_params={"request_id": "shared-trace"})
        await audio_streaming.websocket_transcribe(ws)
    charges = [call.kwargs for call in record.await_args_list]
    assert [row["minutes"] for row in charges] == [1.0] * 6
    assert len({row["op_id"] for row in charges}) == 6
    assert all("shared-trace" not in row["op_id"] and row["entity_value"] == "27" for row in charges)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["disabled", "final_only", "throttled"])
async def test_history_work_tracks_only_eligible_snapshots(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Use the unified handler and policy proxy with a deterministic counting redactor."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as unified

    monkeypatch.setenv("STT_REDACT_PII", "1")
    monkeypatch.setenv("STT_REDACT_CATEGORIES", "pii_email")
    monkeypatch.setenv("STT_ALLOW_UNREDACTED_PARTIALS", "0")
    monkeypatch.setenv("AUDIO_STREAM_TRANSCRIBE_PARTIAL_INTERVAL_S", "3600")
    chunks = [f"segment-{idx:03d} alice@example.com" for idx in range(24)]
    results = [
        {
            "type": ("final" if idx % 2 == 0 else "transcription") if final else "partial",
            "text": text,
            "is_final": final,
        }
        for idx, text in enumerate(chunks)
        for final in (False, False, True)
    ]
    incoming = iter(
        [
            {
                "type": "config",
                "model": "parakeet",
                "sample_rate": 16000,
                "persist_transcript": mode != "disabled",
                "persist_partial_transcript": mode == "throttled",
            },
            *[{"type": "audio", "data": "AAAAAA=="} for _ in results],
            {"type": "stop"},
        ]
    )
    outputs = iter(results)
    history = []
    joins = []
    visits = []
    writes = []

    class Transcriber:
        def __init__(self, config: Any):
            self.config = config

        def initialize(self) -> None:
            pass

        async def process_audio_chunk(self, _pcm: bytes) -> dict[str, Any]:
            result = next(outputs)
            if result["is_final"]:
                history.append(result["text"])
            return result.copy()

        def get_full_transcript(self) -> str:
            joins.append(len(history))
            return " ".join(history)

        def cleanup(self) -> None:
            pass

    class Socket(DummyWebSocket):
        async def receive_text(self) -> str:
            frame = next(incoming, None)
            if frame is None:
                raise WebSocketDisconnect()
            return json.dumps(frame)

    class CountingRedactor:
        """Count snapshot redactions separately from outbound frame batches."""

        def _load_builtin_pii_rules(self) -> list[Any]:
            return []

        def redact_text(self, text: str, policy: Any) -> str:
            visits.append(text)
            return text.replace("alice@example.com", policy.redact_replacement)

        def redact_texts(self, fields: list[str], policy: Any) -> list[str]:
            return [text.replace("alice@example.com", policy.redact_replacement) for text in fields]

    def save(_db: Any, *, transcription: str, **kwargs: Any) -> dict[str, Any]:
        writes.append(transcription)
        return {"id": 1}

    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", Transcriber)
    monkeypatch.setattr(stt_policy, "get_moderation_service", CountingRedactor)
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", lambda _user: DummyMediaDB())
    monkeypatch.setattr(legacy_transcripts, "upsert_transcript", save)
    ws = Socket({"media_id": "42", "persist_transcript": "0"})
    await audio_streaming.websocket_transcribe(ws, token=None)

    full = " ".join(chunks)
    expected_frames = [(r["type"], r["text"]) for r in results] + [("full_transcript", full)]
    assert [(r["type"], r["text"]) for r in ws.sent_json if "text" in r] == [
        (kind, text.replace("alice@example.com", "[PII]")) for kind, text in expected_frames
    ]
    expected_joins = [0] if mode == "throttled" else []
    expected_visits = [chunks[0]] if mode == "throttled" else []
    if mode != "disabled":
        expected_joins.extend(range(1, len(chunks) + 1))
        expected_visits.extend(" ".join(chunks[:end]) for end in range(1, len(chunks) + 1))
        expected_visits.append(full)
    assert joins == [*expected_joins, len(chunks)]
    assert visits == expected_visits
    assert writes == [text.replace("alice@example.com", "[PII]") for text in expected_visits]


@pytest.mark.asyncio
async def test_slow_transcript_write_allows_second_socket_heartbeat_and_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """The slow writer can complete only after an independent socket progresses."""
    first = DummyWebSocket({"persist_transcript": "1", "media_id": "42"})
    second = DummyWebSocket({"persist_transcript": "0"})
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    writing = asyncio.Event()
    unblock = threading.Event()
    events = []

    async def heartbeat(_user: int) -> None:
        events.append("heartbeat")

    def write(_db: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("write started")
        loop.call_soon_threadsafe(writing.set)
        if threading.get_ident() != loop_thread:
            unblock.wait(timeout=5)
        events.append("write ended")
        return {"id": 1}

    async def handle(socket: Any, config: Any, **callbacks: Any) -> None:
        if socket._websocket is second:
            await callbacks["on_heartbeat"]()
        await _emit_result(socket, callbacks["on_transcript_result"], {"type": "full_transcript", "text": "words"})

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        handle,
    )
    monkeypatch.setattr(audio_quota, "heartbeat_stream", heartbeat)
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", lambda _user: DummyMediaDB())
    monkeypatch.setattr(legacy_transcripts, "upsert_transcript", write)
    task = asyncio.create_task(audio_streaming.websocket_transcribe(first, token=None))
    try:
        await asyncio.wait_for(writing.wait(), timeout=3)
        await audio_streaming.websocket_transcribe(second, token=None)
        assert [f["text"] for f in second.sent_json if "text" in f] == ["words"]
        assert events == ["write started", "heartbeat"]
    finally:
        unblock.set()
        await task
    assert events[-1] == "write ended"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_real_sqlite_transcript_write_drains_before_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path, cancel: bool
) -> None:
    """Open, upsert and release on the worker. Cancellation still drains a submitted final write."""
    from tldw_Server_API.app.core.DB_Management.media_db.legacy_reads import get_media_transcripts
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbFactory, MediaDbSession

    factory = MediaDbFactory.for_sqlite_path(str(tmp_path / "stream.db"), "live-transcript")
    original = factory.for_request()
    media_id, _, _ = original.add_media_with_keywords(
        title="Transcript", media_type="text", content="source", keywords=None
    )
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    final_started = asyncio.Event()
    unblock = threading.Event()
    events = []
    upsert = legacy_transcripts.upsert_transcript
    release = MediaDbSession.release_context_connection

    def resolve(_user: Any) -> MediaDbSession:
        events.append(("open", threading.get_ident()))
        return factory.for_request()

    def save(db: MediaDbSession, *, transcription: str, **kwargs: Any) -> dict[str, Any]:
        events.append((transcription, threading.get_ident()))
        if transcription == "one two three":
            loop.call_soon_threadsafe(final_started.set)
            if cancel and threading.get_ident() != loop_thread:
                unblock.wait(timeout=5)
        return upsert(db, transcription=transcription, **kwargs)

    def observe_release(db: MediaDbSession) -> None:
        release(db)
        events.append(("released", threading.get_ident()))

    async def handle(socket: Any, config: Any, **callbacks: Any) -> None:
        emit = callbacks["on_transcript_result"]
        await _emit_result(socket, emit, {"type": "partial", "text": "one"})
        await _emit_result(socket, emit, {"type": "transcription", "text": "two", "is_final": True}, "one")
        await _emit_result(socket, emit, {"type": "full_transcript", "text": "one two three"})

    released_at_quota_exit = []

    async def finish(_user: int) -> None:
        released_at_quota_exit.append(sum(name == "released" for name, _ in events))

    monkeypatch.setattr(audio_quota, "finish_stream", finish)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        handle,
    )
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", resolve)
    monkeypatch.setattr(legacy_transcripts, "upsert_transcript", save)
    monkeypatch.setattr(MediaDbSession, "release_context_connection", observe_release)
    ws = DummyWebSocket({"persist_transcript": "1", "media_id": str(media_id)})
    task = asyncio.create_task(audio_streaming.websocket_transcribe(ws, token=None))
    try:
        if cancel:
            await asyncio.wait_for(final_started.wait(), timeout=3)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert not released_at_quota_exit
            unblock.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        assert released_at_quota_exit == [3]
        (row,) = get_media_transcripts(original, media_id)
        assert row["transcription"] == "one two three"
        assert row["idempotency_key"].startswith("audio-ws:")
        assert row["version"] == 3
        assert [name for name, _ in events] == [
            "open",
            "one",
            "released",
            "open",
            "one two",
            "released",
            "open",
            "one two three",
            "released",
        ]
        assert all(ident != loop_thread for _, ident in events)
        assert all(len({ident for _, ident in events[i : i + 3]}) == 1 for i in range(0, len(events), 3))
        assert set(factory.backend.get_pool()._connections) == {loop_thread}
    finally:
        unblock.set()
        await asyncio.gather(task, return_exceptions=True)
        release(original)
        factory.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_id", [True, False])
async def test_unavailable_transcript_storage_warns_once_and_keeps_sending_frames(
    monkeypatch: pytest.MonkeyPatch, missing_id: bool
) -> None:
    attempts = []

    def unavailable(_user: Any) -> None:
        attempts.append(threading.get_ident())
        raise RuntimeError("storage unavailable")

    async def handle(socket: Any, config: Any, **callbacks: Any) -> None:
        for text in ("first", "second"):
            await _emit_result(socket, callbacks["on_transcript_result"], {"type": "full_transcript", "text": text})

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        handle,
    )
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", unavailable)
    ws = DummyWebSocket({"persist_transcript": "1", "media_id": "" if missing_id else "42"})
    await audio_streaming.websocket_transcribe(ws, token=None)

    assert len(attempts) == (0 if missing_id else 1)
    assert threading.get_ident() not in attempts
    (warning,) = [msg for msg in ws.sent_json if msg.get("type") == "warning"]
    assert warning["warning_type"] == "transcript_persistence_unavailable"
    assert [msg["text"] for msg in ws.sent_json if "text" in msg] == ["first", "second"]


@pytest.mark.asyncio
async def test_worker_latency_does_not_extend_partial_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0
    writes = []

    def save(_db: Any, *, transcription: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal now
        writes.append(transcription)
        now += 1.5
        return {"id": 1}

    async def handle(socket: Any, config: Any, **callbacks: Any) -> None:
        nonlocal now
        for timestamp, text in [(0.0, "first"), (1.99, "interim"), (2.0, "next")]:
            now = timestamp
            await _emit_result(socket, callbacks["on_transcript_result"], {"type": "partial", "text": text})

    monkeypatch.setenv("AUDIO_STREAM_TRANSCRIBE_PARTIAL_INTERVAL_S", "2.0")
    monkeypatch.setattr(audio_streaming, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified.handle_unified_websocket",
        handle,
    )
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", lambda _user: DummyMediaDB())
    monkeypatch.setattr(legacy_transcripts, "upsert_transcript", save)
    ws = DummyWebSocket({"persist_transcript": "1", "media_id": "42"})
    await audio_streaming.websocket_transcribe(ws, token=None)
    assert writes == ["first", "next"]
    assert [msg["text"] for msg in ws.sent_json if "text" in msg] == ["first", "interim", "next"]
