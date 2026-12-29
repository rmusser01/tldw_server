"""Local synthesis must preserve responsiveness, ownership and the pull boundary."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import anyio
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


@pytest.mark.parametrize("cancel_during", ["open", "close"])
@pytest.mark.parametrize("via_scope", [False, True], ids=["task-cancel", "anyio-scope"])
async def test_cancelled_native_stream_keeps_engine_until_async_close(cancel_during: str, via_scope: bool) -> None:
    """A late factory result and an interrupted close must both finish before reentry."""
    from tldw_Server_API.app.core.TTS.utils import open_tts_stream

    loop = asyncio.get_running_loop()
    lock = asyncio.Lock()
    opening = asyncio.Event()
    finish_open = threading.Event()
    closing = asyncio.Event()
    finish_close = asyncio.Event()
    events = []
    scope = anyio.CancelScope()

    class NativeStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def aclose(self) -> None:
            events.append(("closing", asyncio.get_running_loop()))
            closing.set()
            await finish_close.wait()
            events.append(("closed", asyncio.get_running_loop()))

    def create() -> NativeStream:
        loop.call_soon_threadsafe(opening.set)
        if not finish_open.wait(5):
            raise TimeoutError("stream factory never released")
        return NativeStream()

    async def request() -> None:
        with scope:
            async with open_tts_stream(lock, create):
                pass

    async def following_request() -> None:
        async with lock:
            events.append(("next", asyncio.get_running_loop()))

    first = asyncio.create_task(request())
    await asyncio.wait_for(opening.wait(), 3)
    second = asyncio.create_task(following_request())
    try:
        if cancel_during == "close":
            finish_open.set()
            await asyncio.wait_for(closing.wait(), 3)
        if via_scope:
            scope.cancel()
            await asyncio.wait_for(first, 3)
        else:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, 3)
        assert lock.locked()
        assert not second.done()
    finally:
        finish_open.set()
        finish_close.set()
        await asyncio.wait_for(second, 3)
    assert not lock.locked()
    assert events == [("closing", loop), ("closed", loop), ("next", loop)]  # nosec B101 - pytest assertion.


async def test_worker_closer_can_return_native_cleanup() -> None:
    """A callback wrapping an async closer still owns the engine until completion."""
    from tldw_Server_API.app.core.TTS.utils import hold_tts_engine

    loop = asyncio.get_running_loop()
    lock = asyncio.Lock()
    completed = []

    async def cleanup() -> None:
        completed.append((asyncio.get_running_loop(), lock.locked()))

    async with hold_tts_engine(lock, close=lambda: cleanup()):
        pass
    assert not lock.locked()
    assert completed == [(loop, True)]  # nosec B101 - pytest assertion.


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

    def process(**kwargs):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("vibevoice processor gate never released")
        observed.append(reference.is_file())
        return {}

    process.tokenizer = object()
    adapter.processor = process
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


async def test_chatterbox_cancel_retains_reference_and_excludes_next_request(monkeypatch, tmp_path) -> None:
    """Cancelling Chatterbox mid-generate keeps its voice reference alive and blocks overlapping calls."""
    from tldw_Server_API.app.core.TTS.chatterbox_catalog import ChatterboxModelFamily

    reference = tmp_path / "ref.wav"
    reference.write_bytes(b"RIFFfake")
    adapter = ChatterboxAdapter({"chatterbox_device": "cpu", "chatterbox_use_multilingual": False})
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    active = 0
    overlapped = False
    observed_file = []
    calls = []

    class FakeModel:
        sr = 24000

        def prepare_conditionals(self, path: str, **kwargs) -> None:
            observed_file.append(("prepare", path, reference.is_file()))
            self.conds = {"ready": True}

        def generate(self, text: str, **kwargs):
            nonlocal active, overlapped
            active += 1
            if active > 1:
                overlapped = True
            try:
                calls.append(text)
                if len(calls) == 1:
                    loop.call_soon_threadsafe(entered.set)
                    if not release.wait(5):
                        raise TimeoutError("chatterbox generate gate never released")
                observed_file.append(("generate", text, reference.is_file()))
                return np.full((1, 480), 0.1, dtype=np.float32)
            finally:
                active -= 1

    model = FakeModel()

    async def get_model(*args, **kwargs):
        return model

    monkeypatch.setattr(adapter, "_get_model", get_model)

    async def synthesize_with_temp_file(text: str, *, cleanup: bool) -> list[bytes]:
        req = TTSRequest(text=text, format=AudioFormat.PCM, stream=True)
        try:
            chunks = []
            async for chunk in adapter._stream_audio_chatterbox(
                req, "en", str(reference), 0.5, ChatterboxModelFamily.STANDARD
            ):
                chunks.append(chunk)
            return chunks
        finally:
            if cleanup:
                reference.unlink(missing_ok=True)

    first = asyncio.create_task(synthesize_with_temp_file("first", cleanup=True))
    await asyncio.wait_for(entered.wait(), 3)
    second = asyncio.create_task(synthesize_with_temp_file("second", cleanup=False))
    try:
        first.cancel()
        await asyncio.sleep(0.05)
        assert not first.done()
        assert not second.done()
        assert reference.is_file()
        assert calls == ["first"]
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, 3)
    second_chunks = await asyncio.wait_for(second, 3)
    assert second_chunks
    assert not overlapped
    assert not reference.exists()
    assert ("generate", "first", True) in observed_file


async def test_cancelled_cold_load_keeps_shared_model_lock_until_worker_exits(monkeypatch) -> None:
    """Cancelling a cold load on one adapter still holds tts_model_load_lock for another instance."""
    first_adapter = ChatterboxAdapter({"chatterbox_device": "cpu", "chatterbox_use_multilingual": False})
    second_adapter = ChatterboxAdapter({"chatterbox_device": "cpu", "chatterbox_use_multilingual": False})
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    events = []
    model_a = object()
    model_b = object()

    def load_first(*args, **kwargs):
        events.append("enter-1")
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(5):
            raise TimeoutError("first load gate never released")
        events.append("exit-1")
        return model_a

    def load_second(*args, **kwargs):
        events.append("enter-2")
        return model_b

    monkeypatch.setitem(sys.modules, "chatterbox.tts", SimpleNamespace(ChatterboxTTS=object))
    monkeypatch.setattr(first_adapter, "_load_chatterbox_runtime", load_first)
    monkeypatch.setattr(second_adapter, "_load_chatterbox_runtime", load_second)

    first = asyncio.create_task(first_adapter._get_model("en", "standard"))
    await asyncio.wait_for(entered.wait(), 3)
    second = asyncio.create_task(second_adapter._get_model("en", "standard"))
    try:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(first, 2)
        await asyncio.sleep(0.05)
        assert not second.done()
        assert events == ["enter-1"]
    finally:
        release.set()

    loaded = await asyncio.wait_for(second, 3)
    assert loaded is model_b
    assert events == ["enter-1", "exit-1", "enter-2"]
