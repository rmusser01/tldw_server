# waveform_streamer.py
# Description: Shared helpers to progressively encode and stream waveforms

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import closing
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from anyio import CancelScope

if TYPE_CHECKING:
    from .streaming_audio_writer import StreamingAudioWriter

STREAM_CHUNK_BYTES = 64 * 1024
_Result = TypeVar("_Result")


async def run_writer_io(func: Callable[..., _Result], *args: object) -> _Result:
    """Keep the writer alive until its current bounded worker call finishes."""
    pending = asyncio.create_task(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        from ..LLM_Calls.bounded_daemon import await_owned_worker

        with CancelScope(shield=True):
            await await_owned_worker(asyncio.gather(pending, return_exceptions=True))
        raise


async def stream_audio_chunks(
    writer: "StreamingAudioWriter",
    audio_data: np.ndarray | None = None,
    *,
    finalize: bool = False,
) -> AsyncIterator[bytes]:
    """Apply backpressure to encoding and to each read from the WAV spool."""
    if finalize:
        finalize_chunks = getattr(writer, "finalize_chunks", None)
        if finalize_chunks is None:
            # Compatibility with injected writers supporting only write_chunk.
            tail = await run_writer_io(lambda: writer.write_chunk(finalize=True))
            if tail:
                yield tail
            return
        with closing(finalize_chunks()) as chunks:
            while data := await run_writer_io(next, chunks, b""):
                yield data
        return
    if audio_data is None:
        return
    if audio_data.ndim == 0:
        audio_data = audio_data.reshape(1)
    # Bound each encoder submission, even for adapters returning a whole waveform.
    samples = STREAM_CHUNK_BYTES // 4  # At most two PCM16 channels per frame.
    for start in range(0, len(audio_data), samples):
        data = await run_writer_io(writer.write_chunk, audio_data[start : start + samples])
        for offset in range(0, len(data), STREAM_CHUNK_BYTES):
            yield data[offset : offset + STREAM_CHUNK_BYTES]


async def stream_encoded_waveform(
    waveform: "np.ndarray",
    format: str,
    sample_rate: int,
    channels: int = 1,
    chunk_duration_sec: float = 0.2,
) -> AsyncGenerator[bytes, None]:
    """
    Progressively encode and stream a waveform as bytes in the requested format.

    Args:
        waveform: 1D float waveform in range [-1, 1] (or compatible)
        format: Target container/codec (e.g., "mp3", "wav", "opus", "flac", "aac", "pcm")
        sample_rate: Sample rate in Hz
        channels: Number of channels (default mono)
        chunk_duration_sec: Target duration per streamed chunk

    Yields:
        Encoded bytes suitable for immediate streaming to clients
    """
    # Lazy import to avoid heavy deps at import time
    from tldw_Server_API.app.core.TTS.streaming_audio_writer import (
        AudioNormalizer,
        StreamingAudioWriter,
    )

    # Ensure numpy float array
    if hasattr(waveform, "detach") and hasattr(waveform, "cpu"):
        waveform = waveform.squeeze(0).detach().cpu().numpy()
    elif not isinstance(waveform, np.ndarray):
        waveform = np.asarray(waveform)
    if waveform.ndim > 1:
        waveform = np.squeeze(waveform)

    normalizer = AudioNormalizer()
    writer = StreamingAudioWriter(format=format, sample_rate=sample_rate, channels=channels)

    try:
        chunk_samples = max(1, int(sample_rate * max(0.05, float(chunk_duration_sec))))
        chunk_samples = min(chunk_samples, STREAM_CHUNK_BYTES // 2)
        if waveform.ndim == 1 and channels > 1:
            waveform = waveform.reshape(-1, channels)
        for start in range(0, len(waveform), chunk_samples):
            part = waveform[start : start + chunk_samples]
            if part.size == 0:
                continue
            # Normalize to int16 for encoding
            normalized = normalizer.normalize(part, target_dtype=np.int16)
            async for encoded in stream_audio_chunks(writer, normalized):
                yield encoded

        async for final_bytes in stream_audio_chunks(writer, finalize=True):
            yield final_bytes
    finally:
        writer.close()


async def encode_waveform_to_bytes(waveform: "np.ndarray", format: str, sample_rate: int, channels: int = 1) -> bytes:
    """
    Encode a full waveform to bytes in the target format.
    """
    out = bytearray()
    async for chunk in stream_encoded_waveform(waveform, format=format, sample_rate=sample_rate, channels=channels):
        out += chunk
    return bytes(out)
