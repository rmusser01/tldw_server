"""Regression tests for Parakeet window cadence, retained overlap and commit."""

from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Parakeet_Core_Streaming import transcriber as core
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Parakeet_Core_Streaming.config import StreamingConfig

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _samples_text(audio: np.ndarray, rate: int) -> str:
    return f"{int(audio[0])}-{int(audio[-1])}"


async def test_due_finals_precede_partials_for_long_speech(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(core, "time", SimpleNamespace(time=lambda: clock.now))
    tr = core.ParakeetCoreTranscriber(
        StreamingConfig(sample_rate=10, chunk_duration=2, overlap_duration=0.5, min_partial_duration=0.25),
        _samples_text,
    )
    samples = np.arange(366, dtype=np.float32)
    finals = []
    for start in range(0, len(samples), 5):
        clock.now += 0.5
        frame = await tr.process_audio_chunk(samples[start : start + 5])
        if start == 0:
            assert frame["type"] == "partial" and frame["text"] == "0-4"
        if frame and frame["is_final"]:
            finals.append(frame)
    expected = [f"{start}-{start + 19}" for start in range(0, 347, 15)]
    assert [f["text"] for f in finals] == expected
    for idx, frame in enumerate(finals):
        assert frame["chunk_start"] == pytest.approx(idx * 1.5)
        assert frame["chunk_end"] == pytest.approx(idx * 1.5 + 2)
    tail = await tr.flush()
    assert tail["text"] == "360-365"
    assert tail["chunk_end"] == pytest.approx(36.6)
    assert await tr.flush() is None
    assert tr.get_full_transcript().split() == [*expected, "360-365"]


async def test_burst_larger_than_buffer_decodes_every_window_before_returning():
    seen = []

    def decode(audio, rate):
        text = _samples_text(audio, rate)
        seen.append(text)
        return text

    tr = core.ParakeetCoreTranscriber(
        StreamingConfig(sample_rate=10, chunk_duration=2, overlap_duration=0.5, max_buffer_duration=3), decode
    )
    frame = await tr.process_audio_chunk(np.arange(80, dtype=np.float32))
    expected = ["0-19", "15-34", "30-49", "45-64", "60-79"]
    assert seen == expected
    assert frame["text"].split() == expected
    np.testing.assert_array_equal(frame["_audio_chunk"], np.arange(80, dtype=np.float32))
    assert frame["chunk_start"] == 0 and frame["chunk_end"] == 8
    assert tr.get_full_transcript().split() == expected
    # Only overlap remains after a final on an exact boundary.
    assert await tr.flush() is None
    assert seen == expected


async def test_committed_short_tail_starts_next_segment_without_overlap():
    tr = core.ParakeetCoreTranscriber(StreamingConfig(sample_rate=10, min_partial_duration=0.1), _samples_text)
    partial = await tr.process_audio_chunk(np.arange(4, dtype=np.float32))
    assert partial["type"] == "partial"
    assert (await tr.flush())["text"] == "0-3"
    await tr.process_audio_chunk(np.arange(4, 8, dtype=np.float32))
    frame = await tr.flush()
    assert frame["text"] == "4-7" and frame["overlap"] == 0
    assert (frame["chunk_start"], frame["chunk_end"]) == pytest.approx((0.4, 0.8))
    assert await tr.flush() is None


@pytest.mark.parametrize("packet_size", [1, 9, 14, 31, 100])
async def test_frame_windows_are_independent_of_packet_boundaries(packet_size):
    tr = core.ParakeetCoreTranscriber(
        StreamingConfig(
            sample_rate=10, chunk_duration=1.3, overlap_duration=0.4, max_buffer_duration=2, enable_partial=False
        ),
        _samples_text,
    )
    samples = np.arange(67, dtype=np.float32)
    frames = []
    for start in range(0, samples.size, packet_size):
        frames.extend([frame async for frame in tr.iter_audio_frames(samples[start : start + packet_size])])
    tail = await tr.flush()
    if tail:
        frames.append(tail)
    assert [f["text"] for f in frames] == [
        "0-12",
        "9-21",
        "18-30",
        "27-39",
        "36-48",
        "45-57",
        "54-66",
    ]
    assert [f["segment_id"] for f in frames] == list(range(1, 8))
    assert frames[-1]["cumulative_audio"] == pytest.approx(6.7)
    assert tail is None


async def test_silence_between_finals_preserves_audio_and_timing_for_single_frame_callers():
    def decode(audio, rate):
        return "" if audio[0] == 15 else _samples_text(audio, rate)

    tr = core.ParakeetCoreTranscriber(
        StreamingConfig(sample_rate=10, chunk_duration=2, overlap_duration=0.5, enable_partial=False),
        decode,
    )
    await tr.process_audio_chunk(np.arange(7, dtype=np.float32))
    frame = await tr.process_audio_chunk(np.arange(7, 50, dtype=np.float32))
    assert frame["text"] == "0-19 30-49"
    assert frame["chunk_end"] == 5.0
    np.testing.assert_array_equal(frame["_audio_chunk"], np.arange(50, dtype=np.float32))


async def test_shrinking_window_discards_redundant_overlap_without_advancing_clock():
    config = StreamingConfig(sample_rate=10, chunk_duration=3, overlap_duration=2.5, enable_partial=False)
    tr = core.ParakeetCoreTranscriber(config, _samples_text)
    assert (await tr.process_audio_chunk(np.arange(30, dtype=np.float32)))["chunk_end"] == 3
    config.chunk_duration, config.overlap_duration = 1.0, 0.5
    assert await tr.process_audio_chunk(np.array([30], dtype=np.float32)) is None
    tail = await tr.flush()
    assert tail["text"] == "25-30"
    assert tail["chunk_end"] == pytest.approx(3.1)
