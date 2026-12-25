"""Workflow model calls must not stall the engine or outlive their capacity slot."""

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Workflows.adapters.audio import diarize, stt

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def audio_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    path = tmp_path / "voice.wav"
    path.write_bytes(b"RIFF")
    return {"file_uri": path.as_uri(), "timeout_seconds": 5}


@pytest.mark.parametrize("kind", ["stt", "pyannote", "fallback"])
async def test_model_lifecycle_allows_loop_heartbeat(kind, audio_config, monkeypatch):
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    threads = []
    segments = [{"Text": "Hello", "start_seconds": 1, "end_seconds": 3, "speaker": "A"}]

    def block():
        threads.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        if not release.wait(3):
            raise RuntimeError("heartbeat stalled")

    def transcribe(path, **kwargs):
        block()
        return segments, "en"

    class Pipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            block()
            return cls()

        def to(self, device):
            threads.append(threading.get_ident())

        def __call__(self, path, **kwargs):
            threads.append(threading.get_ident())
            assert kwargs == {"num_speakers": 1}
            return self

        def itertracks(self, *, yield_label):
            threads.append(threading.get_ident())
            yield SimpleNamespace(start=1, end=3), None, "A"

    def whisper(path, **kwargs):
        block()
        assert callable(kwargs["cancel_check"])
        return {"segments": [{"start": 1, "end": 3, "speaker": "A", "text": "Hi"}], "duration": 3}

    if kind == "stt":
        monkeypatch.setattr(stt, "_speech_to_text", transcribe)
        adapter = stt.run_stt_transcribe_adapter
    else:
        adapter = diarize.run_audio_diarize_adapter
        audio_config["num_speakers"] = 1
        cuda = SimpleNamespace(is_available=lambda: True)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, device=str))
        monkeypatch.setitem(sys.modules, "pyannote", SimpleNamespace())
        monkeypatch.setitem(sys.modules, "pyannote.audio", SimpleNamespace(Pipeline=Pipeline))
        if kind == "fallback":
            monkeypatch.setitem(sys.modules, "pyannote.audio", None)
            monkeypatch.setitem(
                sys.modules,
                "tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib",
                SimpleNamespace(transcribe_audio_with_whisper=whisper),
            )

    task = asyncio.create_task(adapter(audio_config, {}))
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert not task.done()
    finally:
        release.set()
        result = await task
    assert threads and loop_thread not in threads
    if kind == "stt":
        assert result == {"text": "Hello", "language": "en", "segments": segments}
    else:
        detail = {"duration": 2} if kind == "pyannote" else {"text": "Hi"}
        assert result == {
            "segments": [{"start": 1, "end": 3, "speaker": "A", **detail}],
            "speakers": ["A"],
            "total_duration": 3,
        }
        if kind == "pyannote":
            assert len(threads) == 4


@pytest.mark.parametrize("reason", ["workflow", "task", "deadline"])
async def test_stt_cancellation_reaches_provider(reason, audio_config, monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    stopped = asyncio.Event()
    requested = threading.Event()
    release = threading.Event()

    def transcribe(path, **kwargs):
        loop.call_soon_threadsafe(started.set)
        while not release.wait(0.005):
            if kwargs["cancel_check"]():
                loop.call_soon_threadsafe(stopped.set)
                break
        return [], "en"

    monkeypatch.setattr(stt, "_speech_to_text", transcribe)
    if reason == "deadline":
        audio_config["timeout_seconds"] = 0.3
    task = asyncio.create_task(
        stt.run_stt_transcribe_adapter(audio_config, {"is_cancelled": requested.is_set})
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        if reason == "task":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif reason == "deadline":
            with pytest.raises(TimeoutError):
                await task
        else:
            requested.set()
            assert await asyncio.wait_for(task, 2) == {"__status__": "cancelled"}
        await asyncio.wait_for(stopped.wait(), 2)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_uncooperative_model_keeps_slot_until_worker_exits(audio_config, monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = []

    def blocked(path, **kwargs):
        calls.append(path)
        loop.call_soon_threadsafe(started.set)
        release.wait(3)
        return [], "en"

    monkeypatch.setattr(stt, "_speech_to_text", blocked)
    active = asyncio.create_task(stt.run_stt_transcribe_adapter(audio_config, {}))
    try:
        await asyncio.wait_for(started.wait(), 2)
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
        with pytest.raises(TimeoutError):
            await stt.run_stt_transcribe_adapter({**audio_config, "timeout_seconds": 0.1}, {})
        assert len(calls) == 1
    finally:
        release.set()
        await asyncio.gather(active, return_exceptions=True)
    assert (await stt.run_stt_transcribe_adapter(audio_config, {}))["language"] == "en"
    assert len(calls) == 2


async def test_simultaneous_transcriptions_share_one_model_slot(audio_config, monkeypatch):
    """Contending work waits until the first model releases its slot."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    active = 0
    peak = 0

    def transcribe(path, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        loop.call_soon_threadsafe(entered.set)
        release.wait(3)
        active -= 1
        return [], "en"

    monkeypatch.setattr(stt, "_speech_to_text", transcribe)
    tasks = [asyncio.create_task(stt.run_stt_transcribe_adapter(audio_config, {})) for _ in range(2)]
    try:
        await asyncio.wait_for(entered.wait(), 2)
    finally:
        release.set()
        results = await asyncio.gather(*tasks)
    assert peak == 1
    assert results == [{"segments": [], "text": "", "language": "en"}] * 2


async def test_cancelled_pyannote_load_never_starts_inference(audio_config, monkeypatch):
    """A model that finishes loading after cancellation must not start another GPU phase."""
    loop = asyncio.get_running_loop()
    loading = asyncio.Event()
    release = threading.Event()
    cancelled = threading.Event()
    calls = []

    class Pipeline:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            loop.call_soon_threadsafe(loading.set)
            release.wait(3)
            return cls()

        def __call__(self, *args, **kwargs):
            calls.append("inference")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "pyannote", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "pyannote.audio", SimpleNamespace(Pipeline=Pipeline))
    task = asyncio.create_task(
        diarize.run_audio_diarize_adapter(audio_config, {"is_cancelled": cancelled.is_set})
    )
    try:
        await asyncio.wait_for(loading.wait(), 2)
        cancelled.set()
        assert await asyncio.wait_for(task, 2) == {"__status__": "cancelled"}
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    monkeypatch.setattr(stt, "_speech_to_text", lambda *args, **kwargs: ([], "en"))
    assert (await stt.run_stt_transcribe_adapter(audio_config, {}))["language"] == "en"
    assert not calls


async def test_cross_loop_contention_retries_only_admission(audio_config, monkeypatch):
    """Another event loop can win admission. Do not replay an admitted provider call."""
    from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import DaemonCapacityError
    from tldw_Server_API.app.core.Workflows.adapters.audio import _inference

    pool = _inference._MODEL_POOL
    original = pool.start
    attempts = []
    calls = []

    def contend(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise DaemonCapacityError("busy")
        return original(*args, **kwargs)

    def transcribe(*args, **kwargs):
        calls.append(1)
        raise DaemonCapacityError("nested provider exhausted")

    monkeypatch.setattr(pool, "start", contend)
    monkeypatch.setattr(stt, "_speech_to_text", transcribe)
    result = await stt.run_stt_transcribe_adapter(audio_config, {})
    assert result == {"error": "stt_error"}
    assert len(attempts) == 2
    assert len(calls) == 1
