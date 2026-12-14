"""Real muxer and waveform tests for bounded streaming output."""

import asyncio
import io
import threading
import wave
from contextlib import closing
from pathlib import Path

import av
import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import streaming_audio_writer as writers
from tldw_Server_API.app.core.TTS.waveform_streamer import stream_encoded_waveform

RATE = 24_000
LIMIT = 64 * 1024


def _reference(samples, fmt):
    """Encode one stereo frame using independent, seekable file encoders."""
    if fmt == "pcm":
        return samples.tobytes()
    target = io.BytesIO()
    if fmt == "wav":
        with wave.open(target, "wb") as wav:
            wav.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(samples.tobytes())
    else:
        options = {"write_xing": "0"} if fmt == "mp3" else {}
        with av.open(target, "w", format="adts" if fmt == "aac" else fmt, options=options) as output:
            audio = output.add_stream("libopus" if fmt == "opus" else fmt, rate=RATE, layout="stereo")
            if fmt != "flac":
                audio.bit_rate = {"mp3": 128_000, "opus": 64_000, "aac": 96_000}[fmt]
            frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="stereo")
            frame.sample_rate = RATE
            frame.pts = 0
            output.mux(audio.encode(frame))
            output.mux(audio.encode(None))
    return target.getvalue()


def _decoded(payload, fmt):
    if fmt == "pcm":
        return RATE, 2, len(payload) // 4
    with av.open(io.BytesIO(payload), format="aac" if fmt == "aac" else None) as container:
        frames = list(container.decode(audio=0))
    return frames[0].sample_rate, len(frames[0].layout.channels), sum(frame.samples for frame in frames)


@pytest.mark.parametrize("fmt", ["mp3", "aac", "opus", "flac", "wav", "pcm"])
@pytest.mark.asyncio
async def test_stream_matches_reference_encoding_and_releases_emitted_bytes(fmt):
    samples = np.random.default_rng(91).integers(-12000, 12000, (RATE * 4, 2), dtype=np.int16)
    reference = _reference(samples, fmt)
    stream = stream_encoded_waveform(samples, fmt, RATE, channels=2)
    chunks = [data async for data in stream]
    result = b"".join(chunks)
    expected = _decoded(reference, fmt)
    assert _decoded(result, fmt) == expected
    assert expected[:2] == (48_000 if fmt == "opus" else RATE, 2)
    assert abs(expected[2] - expected[0] * 4) < 3200
    assert max(map(len, chunks)) <= LIMIT
    if fmt in ("wav", "pcm"):
        assert result == reference


@pytest.mark.parametrize("fmt", ["mp3", "aac", "opus", "flac"])
def test_muxer_drains_each_write_even_on_long_streams(fmt):
    rng = np.random.default_rng(12)
    peaks = []
    delivered = 0
    with closing(writers.StreamingAudioWriter(fmt, RATE)) as writer:
        for _ in range(100):
            encoded = writer.write_chunk(rng.integers(-20000, 20000, RATE // 5, dtype=np.int16))
            delivered += len(encoded)
            pending = writer.output_buffer
            peaks.append(len(pending.getvalue()) if isinstance(pending, io.BytesIO) else pending.pending_bytes)
        delivered += len(writer.write_chunk(finalize=True))
        assert delivered == writer.bytes_written
    assert delivered > LIMIT
    assert max(peaks) == 0


@pytest.fixture
def spilled(tmp_path, monkeypatch):
    """Use a small threshold for a real shared-streamer request."""
    created = []

    class Writer(writers.StreamingAudioWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, max_in_memory_bytes=1024)
            created.append(self)

    monkeypatch.setattr(writers, "StreamingAudioWriter", Writer)
    monkeypatch.setattr(writers.tempfile, "tempdir", str(tmp_path))
    return tmp_path, created


@pytest.mark.asyncio
async def test_wav_spill_exact_frames_bounded_reads_and_no_second_file(spilled, monkeypatch):
    folder, created = spilled
    samples = np.arange(140_000, dtype=np.int16)
    loop_thread = threading.get_ident()
    actual_open = open
    reads = []

    class Reader:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def read(self, size=-1):
            reads.append((size, threading.get_ident()))
            return self.handle.read(size)

    def track(path, mode, *args, **kwargs):
        handle = actual_open(path, mode, *args, **kwargs)
        return Reader(handle) if "r" in mode else handle

    monkeypatch.setattr(writers, "open", track, raising=False)
    chunks = [data async for data in stream_encoded_waveform(samples, "wav", RATE)]
    assert len(created) == 1
    with wave.open(io.BytesIO(b"".join(chunks))) as wav:
        assert wav.getnframes() == len(samples)
        assert wav.readframes(len(samples)) == samples.tobytes()
    assert reads and all(0 < size <= LIMIT and thread != loop_thread for size, thread in reads)
    assert max(map(len, chunks)) <= LIMIT
    assert not list(folder.iterdir())


@pytest.mark.asyncio
async def test_early_close_releases_wav_spill(spilled):
    folder, created = spilled
    stream = stream_encoded_waveform(np.ones(200_000, dtype=np.int16), "wav", RATE)
    try:
        first = await stream.__anext__()
        assert first.startswith(b"RIFF")
        assert len(first) <= LIMIT
        assert Path(created[0]._wav_file_path).is_file()
    finally:
        await stream.aclose()
    assert not list(folder.iterdir())


def test_spill_write_failure_unlinks_incomplete_file(spilled, monkeypatch):
    folder, _ = spilled
    original = writers.os.fdopen

    def fail(fd, *args, **kwargs):
        handle = original(fd, *args, **kwargs)

        def fail_write(data):
            raise OSError("disk full")

        monkeypatch.setattr(handle, "write", fail_write)
        return handle

    monkeypatch.setattr(writers.os, "fdopen", fail)
    with closing(writers.StreamingAudioWriter("wav", RATE)) as writer:
        with pytest.raises(OSError, match="disk full"):
            writer.write_chunk(np.ones(4000, dtype=np.int16))
    assert not list(folder.iterdir())


@pytest.mark.asyncio
async def test_cancellation_waits_for_active_spill_before_unlink(spilled, monkeypatch):
    folder, created = spilled
    started = threading.Event()
    release = threading.Event()
    original = writers.StreamingAudioWriter._spill_wav_buffer_to_file

    def slow_spill(writer):
        original(writer)
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("spill not released")

    monkeypatch.setattr(writers.StreamingAudioWriter, "_spill_wav_buffer_to_file", slow_spill)
    stream = stream_encoded_waveform(np.ones(200_000, dtype=np.int16), "wav", RATE)
    task = asyncio.create_task(stream.__anext__())
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert Path(created[0]._wav_file_path).is_file()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not list(folder.iterdir())


@pytest.mark.parametrize("limit", [1024, 8192])
def test_wav_header_freezes_output_until_drain_completes(limit, tmp_path, monkeypatch):
    """Late writes must leave the published length and spool contents intact."""
    monkeypatch.setattr(writers.tempfile, "tempdir", str(tmp_path))
    samples = np.arange(2048, dtype=np.int16)
    with closing(writers.StreamingAudioWriter("wav", RATE, max_in_memory_bytes=limit)) as writer:
        writer.write_chunk(samples)
        with closing(writer.finalize_chunks()) as chunks:
            header = next(chunks)
            with pytest.raises(ValueError, match="finaliz"):
                writer.write_chunk(samples)
            assert int.from_bytes(header[-4:], "little") == samples.nbytes
            assert b"".join(chunks) == samples.tobytes()
    assert not list(tmp_path.iterdir())
