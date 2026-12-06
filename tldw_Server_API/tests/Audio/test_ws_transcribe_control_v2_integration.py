from __future__ import annotations

import asyncio
import base64
from collections import deque
import json
import struct
from types import SimpleNamespace
from typing import Any

import pytest


class _DummyWebSocket:
    def __init__(self, frames: list[dict[str, Any] | str]) -> None:
        self._frames = [
            json.dumps(frame) if isinstance(frame, dict) else frame
            for frame in frames
        ]
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self.close_args: tuple[int | None, str | None] | None = None

    async def receive_text(self) -> str:
        if not self._frames:
            await asyncio.sleep(0)
            raise asyncio.TimeoutError()
        return self._frames.pop(0)

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)

    async def close(self, code: int | None = None, reason: str | None = None) -> None:
        self.closed = True
        self.close_args = (code, reason)


def _strict_config() -> dict[str, Any]:
    return {
        "type": "config",
        "protocol_version": 1,
        "mode": "dictate",
        "audio_format": "pcm16",
        "sample_rate": 16000,
        "channels": 1,
    }


def _audio_frame(sample: int) -> dict[str, Any]:
    raw = struct.pack("<h", sample)
    return {
        "type": "audio",
        "data": base64.b64encode(raw).decode("ascii"),
    }


@pytest.mark.asyncio
async def test_parakeet_websocket_emits_each_due_window_and_one_commit_tail(monkeypatch):
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Parakeet_Core_Streaming import transcriber as core

    monkeypatch.setattr(core, "_variant_decode_fn", lambda *_: lambda audio, rate: f"samples-{len(audio)}")
    source = struct.pack("<h", 123) * 36000
    ws = _DummyWebSocket([
        {**_strict_config(), "model": "parakeet", "chunk_duration": 1.0, "enable_partial": False},
        {"type": "audio", "data": base64.b64encode(source).decode("ascii")},
        {"type": "commit"}, {"type": "commit"}, {"type": "stop"},
    ])

    await unified.handle_unified_websocket(ws, unified.UnifiedStreamingConfig(overlap_duration=0.5, enable_vad=False))

    finals = [f for f in ws.sent if f.get("type") == "final"]
    assert [f["text"] for f in finals] == ["samples-16000"] * 3 + ["samples-12000"]
    assert [f["chunk_end"] for f in finals] == pytest.approx([1, 1.5, 2, 2.25])
    assert all("_audio_chunk" not in f for f in finals)
    assert [f["text"] for f in ws.sent if f.get("type") == "full_transcript"] == [
        "samples-16000 samples-16000 samples-16000 samples-12000"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("auto_commit", [False, True])
async def test_parakeet_tail_error_ends_stream_before_another_commit(monkeypatch, auto_commit):
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Parakeet_Core_Streaming import transcriber as core

    monkeypatch.setattr(core, "_variant_decode_fn", lambda *_: lambda *_args: "[Transcription error] decoder failed")
    monkeypatch.setattr(unified, "SileroTurnDetector", lambda **kw: SimpleNamespace(
        available=True, observe=lambda _audio: True, last_trigger_at=0,
    ))
    ws = _DummyWebSocket([
        {**_strict_config(), "model": "parakeet", "enable_partial": False, "enable_vad": auto_commit},
        _audio_frame(123), {"type": "commit"}, {"type": "stop"},
    ])

    await unified.handle_unified_websocket(ws, unified.UnifiedStreamingConfig())
    assert [frame.get("code") for frame in ws.sent if frame["type"] == "error"] == ["provider_error"]
    assert not any(frame["type"] in {"final", "full_transcript"} for frame in ws.sent)


def test_drop_oldest_buffered_audio_rounds_up_to_preserve_frame_alignment() -> None:
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified

    paused_audio_chunks = deque([(b"abcdefghijkl", 1.0)])

    unified._drop_oldest_buffered_audio(paused_audio_chunks, 0.34)

    assert len(paused_audio_chunks) == 1
    remaining_bytes, remaining_seconds = paused_audio_chunks[0]
    assert remaining_bytes == b"ijkl"
    assert len(remaining_bytes) % 4 == 0
    assert remaining_seconds == pytest.approx(4.0 / 12.0)


@pytest.mark.asyncio
async def test_transcribe_ws_rejects_protocol_version_2_before_control_negotiation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.ws_control_protocol import (
        WSControlProtocolConfig,
    )

    monkeypatch.setattr(
        unified,
        "_get_ws_control_protocol_config",
        lambda: WSControlProtocolConfig(
            ws_control_v2_enabled=True,
            paused_audio_queue_cap_seconds=2.0,
            overflow_warning_interval_seconds=5.0,
        ),
        raising=False,
    )

    ws = _DummyWebSocket(
        [
            {
                "type": "config",
                "model": "parakeet",
                "protocol_version": 2,
                "mode": "dictate",
                "audio_format": "pcm16",
                "sample_rate": 16000,
                "channels": 1,
            },
            {"type": "control", "action": "pause"},
        ]
    )

    await unified.handle_unified_websocket(ws, unified.UnifiedStreamingConfig())

    assert ws.closed is True
    assert ws.close_args == (4400, None)
    assert ws.sent == [
        {
            "type": "error",
            "code": "bad_request",
            "message": "protocol_version must be 1",
        }
    ]


@pytest.mark.asyncio
async def test_transcribe_ws_legacy_stop_still_emits_full_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.ws_control_protocol import (
        WSControlProtocolConfig,
    )

    class _StubTranscriber:
        instances: list["_StubTranscriber"] = []

        def __init__(self, config: Any) -> None:  # noqa: ARG002
            self.processed_chunks = 0
            type(self).instances.append(self)

        def initialize(self) -> None:
            return None

        async def process_audio_chunk(self, audio_bytes: bytes) -> dict[str, Any]:
            assert len(audio_bytes) == 4
            self.processed_chunks += 1
            text = f"chunk-{self.processed_chunks}"
            return {"type": "partial", "text": text, "is_final": False}

        def get_full_transcript(self) -> str:
            return "|".join(f"chunk-{idx}" for idx in range(1, self.processed_chunks + 1))

        def reset(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", _StubTranscriber)
    monkeypatch.setattr(
        unified,
        "SileroTurnDetector",
        lambda *args, **kwargs: type(
            "_NoopTurnDetector",
            (),
            {"available": False, "unavailable_reason": "stubbed", "observe": lambda self, _audio: False},
        )(),
    )
    monkeypatch.setattr(
        unified,
        "_get_ws_control_protocol_config",
        lambda: WSControlProtocolConfig(
            ws_control_v2_enabled=True,
            paused_audio_queue_cap_seconds=2.0,
            overflow_warning_interval_seconds=5.0,
        ),
        raising=False,
    )

    ws = _DummyWebSocket(
        [
            _strict_config(),
            _audio_frame(1000),
            _audio_frame(2000),
            {"type": "stop"},
        ]
    )

    await unified.handle_unified_websocket(ws, unified.UnifiedStreamingConfig())

    statuses = [frame for frame in ws.sent if frame.get("type") == "status"]
    full_transcripts = [frame for frame in ws.sent if frame.get("type") == "full_transcript"]

    assert statuses == []
    assert full_transcripts
    assert full_transcripts[-1]["text"] == "chunk-1|chunk-2"
    assert _StubTranscriber.instances[0].processed_chunks == 2
    assert any(frame.get("type") == "done" for frame in ws.sent)


@pytest.mark.asyncio
async def test_transcribe_ws_closes_on_malformed_json_after_strict_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified

    class _StubTranscriber:
        def __init__(self, config: Any) -> None:  # noqa: ARG002
            return None

        def initialize(self) -> None:
            return None

        async def process_audio_chunk(self, audio_bytes: bytes) -> dict[str, Any]:  # noqa: ARG002
            return {"type": "partial", "text": "processed", "is_final": False}

        def get_full_transcript(self) -> str:
            return ""

        def reset(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", _StubTranscriber)
    monkeypatch.setattr(
        unified,
        "SileroTurnDetector",
        lambda *args, **kwargs: type(
            "_NoopTurnDetector",
            (),
            {"available": False, "unavailable_reason": "stubbed", "observe": lambda self, _audio: False},
        )(),
    )

    ws = _DummyWebSocket([_strict_config(), "{not valid json"])

    await unified.handle_unified_websocket(ws, unified.UnifiedStreamingConfig())

    assert ws.sent == [
        {
            "type": "error",
            "code": "validation_error",
            "error_type": "validation_error",
            "message": "Invalid JSON message",
        }
    ]
    assert ws.closed is True
    assert ws.close_args == (4400, None)


@pytest.mark.asyncio
async def test_transcribe_ws_control_frame_is_rejected_without_v2_negotiation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Streaming_Unified as unified
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.ws_control_protocol import (
        WSControlProtocolConfig,
    )

    class _StubTranscriber:
        def __init__(self, config: Any) -> None:  # noqa: ARG002
            self.process_calls = 0

        def initialize(self) -> None:
            return None

        async def process_audio_chunk(self, audio_bytes: bytes) -> dict[str, Any]:  # noqa: ARG002
            self.process_calls += 1
            return {"type": "partial", "text": "processed", "is_final": False}

        def get_full_transcript(self) -> str:
            return "processed"

        def reset(self) -> None:
            return None

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", _StubTranscriber)
    monkeypatch.setattr(
        unified,
        "SileroTurnDetector",
        lambda *args, **kwargs: type(
            "_NoopTurnDetector",
            (),
            {"available": False, "unavailable_reason": "stubbed", "observe": lambda self, _audio: False},
        )(),
    )
    monkeypatch.setattr(
        unified,
        "_get_ws_control_protocol_config",
        lambda: WSControlProtocolConfig(
            ws_control_v2_enabled=False,
            paused_audio_queue_cap_seconds=2.0,
            overflow_warning_interval_seconds=5.0,
        ),
        raising=False,
    )

    ws = _DummyWebSocket(
        [
            _strict_config(),
            {"type": "control", "action": "pause"},
            {"type": "stop"},
        ]
    )

    await unified.handle_unified_websocket(ws, unified.UnifiedStreamingConfig())

    errors = [frame for frame in ws.sent if frame.get("type") == "error"]
    statuses = [frame for frame in ws.sent if frame.get("type") == "status"]

    assert errors == [
        {
            "type": "error",
            "error_type": "invalid_control",
            "message": "Control frames require protocol_version=2",
        }
    ]
    assert statuses == []
    assert all(frame.get("state") not in {"configured", "paused", "resumed", "closing"} for frame in ws.sent)
    assert any(frame.get("type") == "done" for frame in ws.sent)
