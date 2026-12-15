"""Local synthesis must preserve responsiveness, ownership and the pull boundary."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.chatterbox_adapter import ChatterboxAdapter
from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter
from tldw_Server_API.app.core.TTS.streaming_audio_writer import AudioNormalizer

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _stream(adapter: KokoroAdapter):
    request = TTSRequest(text="hello", stream=True, format=AudioFormat.PCM)
    return adapter._stream_audio_kokoro("hello", "af_heart", "en", request)


async def test_sync_stream_creation_and_pulls_are_demand_driven() -> None:
    loop_thread = threading.get_ident()
    events = []

    def items():
        try:
            for index in range(3):
                events.append((index, threading.get_ident()))
                yield np.full(480, 0.2, dtype=np.float32), 24000
        finally:
            events.append(("close", threading.get_ident()))

    def create(*args, **kwargs):
        events.append(("open", threading.get_ident()))
        return items()

    adapter = KokoroAdapter({"kokoro_use_onnx": True})
    adapter.audio_normalizer = AudioNormalizer()
    adapter.kokoro_instance = SimpleNamespace(create_stream=create)
    stream = _stream(adapter)
    try:
        assert await stream.__anext__()
        await asyncio.sleep(0)
        assert [e for e, _ in events] == ["open", 0]
    finally:
        await stream.aclose()
    assert [e for e, _ in events] == ["open", 0, "close"]
    assert all(t != loop_thread for _, t in events)


async def test_cancelled_kokoro_pull_excludes_next_request_until_native_close() -> None:
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    events = []

    def create(*args, **kwargs):
        try:
            events.append("enter")
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            yield np.ones(480, dtype=np.float32), 24000
        finally:
            events.append("close")

    adapter = KokoroAdapter({"kokoro_use_onnx": True})
    adapter.audio_normalizer = AudioNormalizer()
    adapter.kokoro_instance = SimpleNamespace(create_stream=create)
    first, second = _stream(adapter), _stream(adapter)
    pending = asyncio.create_task(first.__anext__())
    await asyncio.wait_for(entered.wait(), 3)
    pending.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 2)
        following = asyncio.create_task(second.__anext__())
        await asyncio.sleep(0)
        assert not following.done()
        assert events == ["enter"]
    finally:
        release.set()
    assert await asyncio.wait_for(following, 3)
    await second.aclose()
    assert events == ["enter", "close", "enter", "close"]


async def test_native_async_iterator_runs_and_closes_on_owner_loop() -> None:
    loop = asyncio.get_running_loop()
    closed = asyncio.Event()

    async def create(*args, **kwargs):
        try:
            assert asyncio.get_running_loop() is loop
            yield np.ones(480, dtype=np.float32), 24000
        finally:
            closed.set()

    adapter = KokoroAdapter({"kokoro_use_onnx": True})
    adapter.audio_normalizer = AudioNormalizer()
    adapter.kokoro_instance = SimpleNamespace(create_stream=create)
    stream = _stream(adapter)
    assert await stream.__anext__()
    await stream.aclose()
    assert closed.is_set()


async def test_chatterbox_cold_load_keeps_loop_responsive(monkeypatch) -> None:
    adapter = ChatterboxAdapter({"chatterbox_device": "cpu", "chatterbox_use_multilingual": False})
    loop = asyncio.get_running_loop()
    pulse = threading.Event()
    loaded = []

    def load(*args, **kwargs):
        loop.call_soon_threadsafe(pulse.set)
        assert pulse.wait(2), "cold load prevented event-loop heartbeat"
        loaded.append(object())
        return loaded[-1]

    monkeypatch.setitem(sys.modules, "chatterbox.tts", SimpleNamespace(ChatterboxTTS=object))
    monkeypatch.setattr(adapter, "_load_chatterbox_runtime", load)
    models = await asyncio.gather(adapter._get_model("en", "standard"), adapter._get_model("en", "standard"))
    assert models == [loaded[0], loaded[0]]
    assert len(loaded) == 1


async def test_vibevoice_processor_and_output_use_worker(monkeypatch) -> None:
    from tldw_Server_API.tests.TTS.unit.test_tts_engine_lock_cancellation import _Gate, _vibevoice_adapter

    gate = _Gate()
    gate.release.set()
    adapter = _vibevoice_adapter(monkeypatch, gate)
    calls = []
    processor = adapter.processor

    def process(**kwargs):
        calls.append(threading.get_ident())
        return processor(**kwargs)

    process.tokenizer = processor.tokenizer
    adapter.processor = process
    request = TTSRequest(text="Speaker 1: hello", format=AudioFormat.PCM, stream=True)
    assert [chunk async for chunk in adapter._stream_audio_vibevoice(request, "speaker_1", 1)]
    assert calls and threading.get_ident() not in calls


async def test_vibevoice_cancel_during_processing_retains_voice_file(monkeypatch, tmp_path) -> None:
    from tldw_Server_API.tests.TTS.unit.test_tts_engine_lock_cancellation import _Gate, _vibevoice_adapter

    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"fake")
    gate = _Gate()
    gate.release.set()
    adapter = _vibevoice_adapter(monkeypatch, gate)
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    observed = []

    class Processor:
        tokenizer = object()

        def __call__(self, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            observed.append(reference.is_file())
            return {}

    adapter.processor = Processor()
    request = TTSRequest(text="Speaker 1: hello", format=AudioFormat.PCM, stream=True)
    stream = adapter._stream_audio_vibevoice(request, "speaker_1", 1, str(reference))
    task = asyncio.create_task(stream.__anext__())
    await asyncio.wait_for(entered.wait(), 3)
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert reference.is_file()
    finally:
        release.set()
        await asyncio.wait_for(adapter._model_state_lock.acquire(), 3)
        adapter._model_state_lock.release()
    assert observed == [True]
    assert not reference.exists()
    assert not gate.started
