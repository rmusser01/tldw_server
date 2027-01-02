"""Exercise rolling diarization through the streaming consumer with real temporary WAVs."""

from __future__ import annotations

import asyncio
import sys
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as unified
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Diarization_Lib import DiarizationService

RATE = 8000
pytestmark = pytest.mark.asyncio


class RotatingClusters:
    """Simulate a model which renumbers both speakers each time the window slides."""

    def __init__(self) -> None:
        self.frames: list[int] = []
        self.intervals: list[list[tuple[float, float]]] = []
        self.paths: list[Path] = []

    def diarize(self, audio_path, transcription_segments, num_speakers):
        self.paths.append(Path(audio_path))
        with wave.open(audio_path) as wav:
            self.frames.append(wav.getnframes())
        turns = []
        self.intervals.append([(s["start"], s["end"]) for s in transcription_segments])
        for s in transcription_segments:
            local = (s["segment_id"] + len(self.frames) - 1) % 2
            turns.append(dict(s, speaker_id=local, speaker_label=f"SPEAKER_{local}"))
        return {"segments": turns, "speakers": DiarizationService._calculate_speaker_stats(self, turns)}


def metadata(i: int) -> dict:
    return {"segment_id": i, "segment_start": i, "segment_end": i + 1, "text": f"turn {i}"}


@pytest.mark.parametrize("count", [45, 90])
async def test_live_work_is_bounded_and_summary_preserves_speakers(monkeypatch, count):
    service = RotatingClusters()
    monkeypatch.setattr(unified, "DiarizationService", lambda: service)
    stream = unified.StreamingDiarizer(sample_rate=RATE)
    samples = np.zeros(RATE, dtype=np.float32)
    copied: list[int] = []
    concatenate = np.concatenate

    def track(chunks, *args, **kwargs):
        values = concatenate(chunks, *args, **kwargs)
        copied.append(values.size)
        return values

    monkeypatch.setattr(np, "concatenate", track)
    live = [await stream.label_segment(samples, metadata(i)) for i in range(count)]
    frames = []
    await unified._finalize_diarization_frames(
        stream, SimpleNamespace(diarization_store_audio=False), "enabled", None, frames
    )
    assert max(service.frames) <= 30 * RATE
    assert sum(service.frames) <= 30 * count * RATE
    assert len(service.frames) == count
    assert copied and max(copied) <= 30 * RATE
    assert sum(copied) <= 30 * count * RATE
    assert all(not p.exists() for p in service.paths)
    assert service.intervals[-1] == [(i, i + 1) for i in range(30)]
    assert [label["speaker_id"] for label in live] == [i % 2 for i in range(count)]
    assert frames[0]["speaker_map"] == [
        {"segment_id": i, "speaker_id": i % 2, "speaker_label": f"SPEAKER_{i % 2}"} for i in range(count)
    ]
    assert sum(s["total_time"] for s in frames[0]["speakers"]) == count
    assert frames[0]["speakers"][0]["first_appearance"] == 0
    assert frames[0]["audio_path"] is None
    await stream.close()


async def test_replay_keeps_full_timeline_without_duplicated_overlap(tmp_path, monkeypatch):
    service = RotatingClusters()
    monkeypatch.setattr(unified, "DiarizationService", lambda: service)
    monkeypatch.setattr(unified, "_safe_temp_subdir", lambda _: tmp_path)
    stream = unified.StreamingDiarizer(sample_rate=RATE, store_audio=True)
    for i in range(35):
        overlap = 0 if i == 0 else RATE // 4
        chunk = np.ones(RATE + overlap, dtype=np.float32) * (i / 100)
        await stream.label_segment(chunk, dict(metadata(i), chunk_start=i - overlap / RATE))
        if i == 2:
            await stream.finalize()
    _, path, _ = await stream.finalize()
    await stream.reset()
    assert await stream.finalize() == ({}, None, None)
    with wave.open(path) as replay:
        assert replay.getnframes() == 35 * RATE
        pcm = np.frombuffer(replay.readframes(35 * RATE), dtype="<i2")
        np.testing.assert_allclose(pcm[::RATE] / 32768, np.arange(35) / 100, atol=0.0001)
    assert list(tmp_path.iterdir()) == [Path(path)]


async def test_cancel_waits_for_worker_and_removes_uncommitted_audio(monkeypatch, tmp_path):
    entered = threading.Event()
    release = threading.Event()
    paths = []

    def blocking(audio_path, **kwargs):
        paths.append(Path(audio_path))
        entered.set()
        assert release.wait(10)
        return {}

    monkeypatch.setattr(unified, "DiarizationService", lambda: SimpleNamespace(diarize=blocking))
    monkeypatch.setattr(unified, "_safe_temp_subdir", lambda _: tmp_path)
    stream = unified.StreamingDiarizer(sample_rate=RATE, store_audio=True)
    pending = asyncio.create_task(stream.label_segment(np.zeros(RATE, dtype=np.float32), metadata(1)))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        pending.cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        waiting = not pending.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await stream.close()
    assert waiting
    assert not paths[0].exists()
    assert not list(tmp_path.iterdir())


async def test_large_turn_and_partial_window_trim_keep_single_public_interval(monkeypatch):
    service = RotatingClusters()
    monkeypatch.setattr(unified, "DiarizationService", lambda: service)
    stream = unified.StreamingDiarizer(sample_rate=RATE)
    await stream.label_segment(np.zeros(36 * RATE, dtype=np.float32), dict(metadata(0), segment_end=36))
    await stream.label_segment(np.zeros(RATE, dtype=np.float32), dict(metadata(1), segment_start=36, segment_end=37))
    summary, _, speakers = await stream.finalize()
    assert service.frames == [15 * RATE, 30 * RATE, 30 * RATE, 30 * RATE]
    assert service.intervals[-1] == [(0, 8), (8, 23), (23, 29), (29, 30)]
    assert [x["speaker_id"] for x in summary.values()] == [0, 1]
    assert [(s["total_time"], s["segment_count"]) for s in speakers] == [(36, 1), (1, 1)]
    await stream.close()


async def test_service_labels_and_zero_ids_survive_speaker_renumbering(monkeypatch):
    def label(audio_path, transcription_segments, num_speakers):
        current = len(transcription_segments) % 2
        return {
            "segments": [
                {"id": s["segment_id"], "speaker_id": current, "speaker_label": f"voice-{current}"}
                for s in transcription_segments
            ]
        }

    monkeypatch.setattr(unified, "DiarizationService", lambda: SimpleNamespace(diarize=label))
    stream = unified.StreamingDiarizer(sample_rate=RATE)
    for i in range(3):
        result = await stream.label_segment(np.zeros(RATE, dtype=np.float32), metadata(i))
        assert result == {"speaker_id": 1, "speaker_label": "voice-1"}
    assert (await stream.finalize())[2][0]["speaker_label"] == "voice-1"
    await stream.close()


async def test_fallback_replay_appends_only_committed_suffix(monkeypatch, tmp_path):
    monkeypatch.setattr(unified, "DiarizationService", RotatingClusters)
    monkeypatch.setattr(unified, "_safe_temp_subdir", lambda _: tmp_path)
    monkeypatch.setitem(sys.modules, "soundfile", None)
    stream = unified.StreamingDiarizer(sample_rate=RATE, store_audio=True)
    for i in range(3):
        await stream.label_segment(np.zeros(RATE, dtype=np.float32), metadata(i))
        if i != 2:
            _, path, _ = await stream.finalize()
            assert stream.persistence_method == "wave"
            with wave.open(path) as wav:
                assert wav.getnframes() == (i + 1) * RATE
    await stream.close()
    with wave.open(path) as wav:
        assert wav.getnframes() == 2 * RATE


async def test_replay_failure_isolated_from_live_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(unified, "DiarizationService", RotatingClusters)
    not_a_directory = tmp_path / "regular-file"
    not_a_directory.write_text("existing")
    monkeypatch.setattr(unified, "_safe_temp_subdir", lambda _: not_a_directory)
    stream = unified.StreamingDiarizer(sample_rate=RATE, store_audio=True)
    await stream.label_segment(np.zeros(RATE, dtype=np.float32), metadata(0))
    mapping, path, _ = await stream.finalize()
    assert mapping[0]["speaker_id"] == 0
    assert path is None
    assert stream.persistence_method is None
    assert not_a_directory.read_text() == "existing"
    await stream.close()


async def test_new_speaker_after_window_expiry_does_not_steal_departed_speaker_id(monkeypatch):
    """Once speaker 0 ages out of the 30s window, a new speaker must get ID 2 instead of reusing 0."""

    def diarize(audio_path, transcription_segments, num_speakers):
        turns = []
        for seg in transcription_segments:
            sid = seg["segment_id"]
            if sid == 0:
                local = 0
            elif sid <= 31:
                local = 1
            else:
                # Local diarizer reuses cluster 0 for the brand-new third speaker
                local = 0
            turns.append(dict(seg, speaker_id=local, speaker_label=f"SPEAKER_{local}"))
        return {"segments": turns, "speakers": DiarizationService._calculate_speaker_stats(None, turns)}

    monkeypatch.setattr(unified, "DiarizationService", lambda: SimpleNamespace(diarize=diarize))
    stream = unified.StreamingDiarizer(sample_rate=RATE)
    samples = np.zeros(RATE, dtype=np.float32)
    labels = [await stream.label_segment(samples, metadata(i)) for i in range(33)]
    assert labels[0]["speaker_id"] == 0
    assert all(lbl["speaker_id"] == 1 for lbl in labels[1:32])
    assert labels[32]["speaker_id"] == 2
    _, _, speakers = await stream.finalize()
    assert {s["speaker_id"] for s in speakers} == {0, 1, 2}
    await stream.close()


async def test_websocket_partial_is_not_counted_again_when_flushed(monkeypatch):
    import json

    from tldw_Server_API.tests.Audio.test_ws_diarization_persistence_status import (
        _DummyWebSocket,
        _StubTranscriber,
    )

    service = RotatingClusters()

    class Streaming(_StubTranscriber):
        async def process_audio_chunk(self, audio):
            return dict(metadata(0), type="partial", is_final=False, _audio_chunk=np.zeros(16000, dtype=np.float32))

        async def flush(self):
            return dict(metadata(0), type="final", is_final=True, _audio_chunk=np.zeros(16000, dtype=np.float32))

    monkeypatch.setattr(unified, "UnifiedStreamingTranscriber", Streaming)
    monkeypatch.setattr(unified, "DiarizationService", lambda: service)
    socket = _DummyWebSocket(
        [
            json.dumps({"type": "config", "model": "parakeet", "enable_vad": False, "diarization_enabled": True}),
            json.dumps({"type": "audio", "data": "AAA="}),
            json.dumps({"type": "stop"}),
        ]
    )
    await unified.handle_unified_websocket(socket, unified.UnifiedStreamingConfig())
    (partial,) = [m for m in socket.sent if m.get("type") == "partial"]
    assert "speaker_id" not in partial
    assert service.frames == [16000]
    (summary,) = [m for m in socket.sent if m.get("type") == "diarization_summary"]
    assert summary["speaker_map"] == [{"segment_id": 0, "speaker_id": 0, "speaker_label": "SPEAKER_0"}]
    assert summary["speakers"][0]["total_time"] == 1
    assert summary["speakers"][0]["segment_count"] == 1
    assert not any("_audio_chunk" in m for m in socket.sent)


async def test_unaligned_turn_sentinel_negative_one_does_not_spawn_phantom_speakers(monkeypatch):
    """Real DiarizationService._align_with_transcription + _calculate_speaker_stats emit speaker_id=-1 for unaligned turns."""
    helper = object.__new__(DiarizationService)

    def diarize(audio_path, transcription_segments, num_speakers):
        diar_segments = []
        for seg in transcription_segments:
            sid = seg["segment_id"]
            if sid == 1:
                continue  # Unaligned turn: no VAD overlap -> speaker_id omitted in aligned segments, -1 in speaker stats
            spk = 0 if sid == 0 else 1
            diar_segments.append(
                {"start": seg["start"], "end": seg["end"], "speaker_id": spk, "speaker_label": f"SPEAKER_{spk}"}
            )
        aligned = helper._align_with_transcription(diar_segments, transcription_segments)
        stats = helper._calculate_speaker_stats(aligned)
        return {"segments": aligned, "speakers": stats}

    monkeypatch.setattr(unified, "DiarizationService", lambda: SimpleNamespace(diarize=diarize))
    stream = unified.StreamingDiarizer(sample_rate=RATE)
    samples = np.zeros(RATE, dtype=np.float32)

    first = await stream.label_segment(samples, metadata(0))
    unaligned = await stream.label_segment(samples, metadata(1))
    second = await stream.label_segment(samples, metadata(2))
    third = await stream.label_segment(samples, metadata(3))

    assert first == {"speaker_id": 0, "speaker_label": "SPEAKER_0"}
    assert unaligned == {"speaker_id": None, "speaker_label": None}
    assert second == {"speaker_id": 1, "speaker_label": "SPEAKER_1"}
    assert third == {"speaker_id": 1, "speaker_label": "SPEAKER_1"}

    mapping, _, speakers = await stream.finalize()
    assert [s["speaker_id"] for s in speakers] == [1, 0]
    assert sum(s["total_time"] for s in speakers) == 3.0
    assert sum(s["segment_count"] for s in speakers) == 3
    assert all(
        {"speaker_id", "speaker_label", "first_appearance", "last_appearance", "segment_count", "total_time"} <= s.keys()
        for s in speakers
    )
    assert mapping[1]["speaker_id"] is None
    await stream.close()


async def test_duplicate_segment_id_reconciles_speaker_totals(monkeypatch):
    """Reusing a segment_id (e.g. commit without reset) must not double-count segment_count or total_time."""
    service = RotatingClusters()
    monkeypatch.setattr(unified, "DiarizationService", lambda: service)
    stream = unified.StreamingDiarizer(sample_rate=RATE)
    samples = np.zeros(RATE, dtype=np.float32)

    await stream.label_segment(samples, {"segment_id": 1, "segment_start": 0.0, "segment_end": 2.0, "text": "a"})
    await stream.label_segment(samples, {"segment_id": 2, "segment_start": 2.0, "segment_end": 5.0, "text": "b"})
    # Overwrite segment_id=1 with a shorter interval
    await stream.label_segment(samples, {"segment_id": 1, "segment_start": 0.5, "segment_end": 1.5, "text": "a2"})

    mapping, _, speakers = await stream.finalize()
    assert len(mapping) == 2
    assert sum(s["segment_count"] for s in speakers) == 2
    assert sum(s["total_time"] for s in speakers) == pytest.approx(4.0)
    await stream.close()


async def test_wave_fallback_write_and_close_errors_stay_isolated_from_finalize(monkeypatch, tmp_path):
    """If wave.writeframes and wave.close both raise OSError during finalize, live labels still return cleanly."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import streaming_diarization as sd

    monkeypatch.setattr(unified, "DiarizationService", RotatingClusters)
    monkeypatch.setattr(unified, "_safe_temp_subdir", lambda _: tmp_path)
    monkeypatch.setitem(sys.modules, "soundfile", None)

    class FailingWaveWriter:
        def setparams(self, params):
            return None

        def writeframes(self, data):
            raise OSError("disk full")

        def close(self):
            raise OSError("header flush failed")

    real_wave_open = sd.wave.open

    def open_wave(target, *args, **kwargs):
        if isinstance(target, (str, Path)):
            return real_wave_open(target, *args, **kwargs)
        return FailingWaveWriter()

    monkeypatch.setattr(sd.wave, "open", open_wave)
    stream = unified.StreamingDiarizer(sample_rate=RATE, store_audio=True)
    await stream.label_segment(np.zeros(RATE, dtype=np.float32), metadata(0))
    mapping, path, speakers = await stream.finalize()
    assert mapping[0]["speaker_id"] == 0
    assert path is None
    assert speakers and speakers[0]["total_time"] == 1.0
    assert stream.persistence_method is None
    assert not list(tmp_path.iterdir())
    await stream.close()
