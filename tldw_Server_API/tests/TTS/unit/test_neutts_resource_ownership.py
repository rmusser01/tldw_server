"""Cancellation must preserve native NeuTTS resources until their owning call exits."""

import asyncio
import io
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import streaming_audio_writer
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.neutts_adapter import NeuTTSAdapter


def _ready(engine):
    adapter = NeuTTSAdapter({})
    adapter._engine = engine
    adapter._status = ProviderStatus.AVAILABLE
    adapter._initialized = True
    adapter._supports_streaming = True
    adapter.audio_normalizer = streaming_audio_writer.AudioNormalizer()
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_reference_file_lives_exactly_as_long_as_the_encoder(streaming):
    started = threading.Event()
    resume = threading.Event()
    paths = []
    observed = []

    def encode(path):
        paths.append(Path(path))
        started.set()
        if resume.wait(5):
            observed.append(paths[0].read_bytes())
        return [1]

    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(2 * 16000 * 4))
    reference = audio.getvalue()
    adapter = _ready(SimpleNamespace(encode_reference=encode))
    req = TTSRequest(
        text="hello",
        format=AudioFormat.PCM,
        stream=streaming,
        voice_reference=reference,
        extra_params={"reference_text": "ref"},
    )
    task = asyncio.create_task(adapter.generate_stream(req).__anext__() if streaming else adapter.generate(req))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert paths[0].exists()
    finally:
        resume.set()
        async with asyncio.timeout(4), adapter._engine_lock:
            pass
    assert observed == [reference]
    assert not paths[0].exists()


@pytest.mark.asyncio
async def test_aclose_closes_native_iterator_and_writer_off_engine_loop(monkeypatch):
    seen = []
    loop_thread = threading.get_ident()

    class Chunks:
        def __next__(self):
            seen.append(("next", threading.get_ident()))
            return np.ones(4, np.float32)

        def __iter__(self):
            return self

        def close(self):
            seen.append(("close", threading.get_ident()))

    def create(*args):
        seen.append(("open", threading.get_ident()))
        return Chunks()

    adapter = _ready(SimpleNamespace(infer_stream=create))
    writer = Mock()
    writer.write_chunk.return_value = b"audio"
    monkeypatch.setattr(streaming_audio_writer, "StreamingAudioWriter", lambda **kw: writer)
    req = TTSRequest(
        text="hello", format=AudioFormat.PCM, stream=True, extra_params={"reference_text": "ref", "ref_codes": [1]}
    )
    stream = adapter.generate_stream(req)
    assert await stream.__anext__() == b"audio"
    await stream.aclose()
    assert [name for name, _ in seen] == ["open", "next", "close"]
    assert all(tid != loop_thread for _, tid in seen)
    writer.close.assert_called_once_with()
    assert not adapter._engine_lock.locked()


@pytest.mark.asyncio
async def test_disconnect_returns_while_native_step_finishes_and_closes_before_unlock(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    class Chunks:
        def __next__(self):
            started.set()
            release.wait(5)
            return np.ones(4, np.float32)

        def __iter__(self):
            return self

        def close(self):
            assert release.is_set()
            closed.set()

    adapter = _ready(SimpleNamespace(infer_stream=lambda *_: Chunks()))
    writer = Mock()
    monkeypatch.setattr(streaming_audio_writer, "StreamingAudioWriter", lambda **kw: writer)
    req = TTSRequest(
        text="hello", format=AudioFormat.PCM, stream=True, extra_params={"reference_text": "ref", "ref_codes": [1]}
    )
    task = asyncio.create_task(adapter.generate_stream(req).__anext__())
    try:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.5)
        assert done == {task}
        assert task.cancelled()
        assert adapter._engine_lock.locked()
        writer.close.assert_called_once_with()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        async with asyncio.timeout(4), adapter._engine_lock:
            assert closed.is_set()
