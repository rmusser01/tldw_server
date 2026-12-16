"""Exercise faster-whisper model lifetimes without downloading weights."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Transcription_Lib as audio
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.whisper_model_cache import WhisperModelCache

pytestmark = pytest.mark.unit


class Model:
    """Stub for a heavyweight engine with observable cleanup."""

    def __init__(self, **kwargs):
        self.device = kwargs["device"]
        self.compute_type = kwargs["compute_type"]
        self.closed = 0

    def close(self):
        self.closed += 1


@pytest.fixture(autouse=True)
def models(monkeypatch):
    audio.whisper_model_cache.clear()
    monkeypatch.setattr(audio, "WhisperModel", Model)
    monkeypatch.setattr(audio, "WHISPER_COMPUTE_TYPE_OVERRIDE", "")
    monkeypatch.setattr(audio, "processing_choice", "cpu")
    monkeypatch.setattr(audio, "WHISPER_MODEL_CACHE_SIZE", 2, raising=False)
    yield
    audio.whisper_model_cache.clear()


def test_lru_counts_variants_and_reuses_normalized_keys():
    first = audio.get_whisper_model("tiny", "cpu")
    stale = audio.get_whisper_model("tiny", "cpu", compute_type_override="float32")
    assert audio.get_whisper_model("tiny", "cpu") is first
    audio.get_whisper_model("base", "cpu")
    assert stale.closed == 1
    assert audio.get_whisper_model("tiny", "cpu") is first
    assert len(audio.whisper_model_cache) == 2


def test_cold_load_coalesces_without_blocking_warm_model(monkeypatch):
    warm = audio.get_whisper_model("tiny", "cpu")
    started, release = Event(), Event()
    calls = []

    def slow(**kwargs):
        calls.append(kwargs)
        started.set()
        assert release.wait(5)
        return Model(**kwargs)

    monkeypatch.setattr(audio, "WhisperModel", slow)
    with ThreadPoolExecutor(4) as pool:
        first = pool.submit(audio.get_whisper_model, "base", "cpu")
        try:
            assert started.wait(2)
            second = pool.submit(audio.get_whisper_model, "base", "cpu")
            assert pool.submit(audio.get_whisper_model, "tiny", "cpu").result(2) is warm
        finally:
            release.set()
        assert first.result(2) is second.result(2)
    assert len(calls) == 1


@pytest.mark.parametrize("cpu_first", [False, True])
def test_cpu_fallback_occupies_one_slot_and_closes_once(monkeypatch, cpu_first):
    calls = []

    def load(**kwargs):
        calls.append(kwargs["device"])
        if kwargs["device"] == "cuda":
            raise RuntimeError("CUDA unavailable")
        return Model(**kwargs)

    monkeypatch.setattr(audio, "WhisperModel", load)
    if cpu_first:
        audio.get_whisper_model("tiny", "cpu")
    fallback = audio.get_whisper_model("tiny", "cuda")
    assert audio.get_whisper_model("tiny", "cpu") is fallback
    assert audio.get_whisper_model("tiny", "cuda") is fallback
    assert sorted(calls) == ["cpu", "cuda"]
    assert len(audio.whisper_model_cache) == 1
    audio.get_whisper_model("base", "cpu")
    assert not fallback.closed
    audio.get_whisper_model("small", "cpu")
    audio.unload_whisper_model()
    assert fallback.closed == 1


def test_lazy_batch_consumption_keeps_model_active(monkeypatch):
    model = audio.get_whisper_model("tiny", "cpu")

    def segments():
        other = audio.get_whisper_model("base", "cpu")
        audio.get_whisper_model("small", "cpu")
        assert other.closed == 1
        assert not model.closed
        audio.unload_whisper_model()
        assert not model.closed
        yield SimpleNamespace(start=0, end=1, text="test")

    monkeypatch.setattr(model, "transcribe", lambda *a, **kw: (segments(), SimpleNamespace()), raising=False)
    result = audio.speech_to_text(
        np.zeros(16000, dtype=np.float32), whisper_model="tiny", include_metadata_header=False
    )
    assert result[0]["Text"] == "test"
    assert model.closed == 1


def test_stream_pins_variant_until_cleanup(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as streams

    monkeypatch.setattr(
        streams, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)), raising=False
    )
    monkeypatch.setattr(audio, "WHISPER_MODEL_CACHE_SIZE", 1)
    stream = streams.WhisperStreamingTranscriber(streams.UnifiedStreamingConfig(whisper_model_size="tiny"))
    stream.initialize()
    model = stream.model
    try:
        with pytest.raises(RuntimeError, match="capacity"):
            audio.get_whisper_model("base", "cpu")
        audio.unload_whisper_model()
        assert not model.closed
    finally:
        stream.cleanup()
    assert model.closed == 1
    assert audio.get_whisper_model("base", "cpu")


def test_cold_reservation_survives_unload_until_release(monkeypatch):
    from contextlib import ExitStack

    started, resume = Event(), Event()

    def slow(**kwargs):
        started.set()
        assert resume.wait(4)
        return Model(**kwargs)

    monkeypatch.setattr(audio, "WHISPER_MODEL_CACHE_SIZE", 1)
    monkeypatch.setattr(audio, "WhisperModel", slow)
    with ExitStack() as lease, ThreadPoolExecutor(1) as pool:
        loading = pool.submit(audio.get_whisper_model, "tiny", "cpu", _lease=lease)
        try:
            assert started.wait(2)
            audio.unload_whisper_model()
            with pytest.raises(RuntimeError, match="capacity"):
                audio.get_whisper_model("base", "cpu")
        finally:
            resume.set()
        model = loading.result(2)
        assert not model.closed
    assert model.closed == 1
    assert len(audio.whisper_model_cache) == 0


def test_failed_load_releases_capacity_for_retry(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("failed to construct")

    monkeypatch.setattr(audio, "WHISPER_MODEL_CACHE_SIZE", 1)
    with monkeypatch.context() as override:
        override.setattr(audio, "WhisperModel", fail)
        with pytest.raises(RuntimeError, match="failed to construct"):
            audio.get_whisper_model("tiny", "cpu")
    assert audio.get_whisper_model("tiny", "cpu").device == "cpu"


def test_planned_model_stays_leased_until_lazy_iteration_raises(monkeypatch):
    from tldw_Server_API.tests.Audio.test_stt_execution_plan_local import _plan, _route

    route = _route(
        provider="faster-whisper", model_label="tiny", backend="ctranslate2", device="cpu", compute_type="int8"
    )
    plan = _plan(route, runtime_settings=(("compute_type", "int8"), ("device", "cpu"), ("model_path", "tiny")))
    model = Model(device="cpu", compute_type="int8")
    observed = []

    def segments():
        audio.unload_whisper_model()
        observed.append(model.closed)
        yield SimpleNamespace(start=0, end=1, text="test")
        raise RuntimeError("lazy decode failed")

    monkeypatch.setattr(audio, "check_model_exists", lambda name: True)
    monkeypatch.setattr(audio, "WhisperModel", lambda **kwargs: model)
    monkeypatch.setattr(model, "transcribe", lambda *a, **kw: (segments(), SimpleNamespace()), raising=False)
    with pytest.raises(audio.STTTranscriptionError):
        audio.speech_to_text(np.zeros(1600, dtype=np.float32), execution_plan=plan)
    assert observed == [0]
    assert model.closed == 1


def test_strict_cuda_request_does_not_use_cached_fallback(monkeypatch):
    def load(**kwargs):
        if kwargs["device"] == "cuda":
            raise RuntimeError("CUDA unavailable")
        return Model(**kwargs)

    monkeypatch.setattr(audio, "WhisperModel", load)
    assert audio.get_whisper_model("tiny", "cuda").device == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        audio.get_whisper_model("tiny", "cuda", allow_device_fallback=False)


@pytest.mark.asyncio
async def test_cancelled_persona_decode_releases_only_after_native_exit(monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as streams
    from tldw_Server_API.app.core.Persona import live_stt

    started, finish = Event(), Event()
    monkeypatch.setattr(
        streams, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)), raising=False
    )
    monkeypatch.setattr(audio, "WHISPER_MODEL_CACHE_SIZE", 1)
    stream = live_stt.create_persona_live_stt_transcriber(voice_runtime={"stt_model": "tiny.en", "enable_vad": False})
    stream.initialize()
    model = stream.model

    def segments():
        started.set()
        assert finish.wait(4)
        yield SimpleNamespace(text="done")

    monkeypatch.setattr(model, "transcribe", lambda *a, **kw: (segments(), SimpleNamespace()), raising=False)
    try:
        await stream.process_audio_chunk(np.ones(16000, dtype=np.float32).tobytes())
        assert await asyncio.to_thread(started.wait, 2)
        stream._decode_task.cancel()
        await asyncio.sleep(0)
        stream.cleanup()
        audio.unload_whisper_model()
        assert model.closed == 0
        with pytest.raises(RuntimeError, match="capacity"):
            audio.get_whisper_model("base", "cpu")
    finally:
        finish.set()
        async with asyncio.timeout(3):
            while stream.recognition_pending:
                await asyncio.sleep(0.005)
        stream.cleanup()
    assert model.closed == 1


@pytest.mark.parametrize("planned", [False, True])
@pytest.mark.parametrize("cancel_at", ["load", "transcribe", "segment", "end"])
def test_cancelled_whisper_releases_slot_before_more_work(monkeypatch, planned, cancel_at):
    from tldw_Server_API.tests.Audio.test_stt_execution_plan_local import _plan, _route

    plan = None
    if planned:
        route = _route(
            provider="faster-whisper", model_label="tiny", backend="ctranslate2", device="cpu", compute_type="int8"
        )
        plan = _plan(route, runtime_settings=(("compute_type", "int8"), ("device", "cpu"), ("model_path", "tiny")))
    cancel = Event()
    model = Model(device="cpu", compute_type="int8")
    stages = []
    closed = []

    def reach(stage):
        stages.append(stage)
        if cancel_at == stage:
            audio.unload_whisper_model()
            cancel.set()

    def load(**kwargs):
        reach("load")
        return model

    def segments():
        try:
            reach("segment")
            yield SimpleNamespace(start=0, end=1, text="partial")
            reach("end")
        finally:
            closed.append(model.closed)

    def transcribe(*args, **kwargs):
        reach("transcribe")
        return segments(), SimpleNamespace()

    monkeypatch.setattr(audio, "check_model_exists", lambda name: True)
    monkeypatch.setattr(audio, "WhisperModel", load)
    monkeypatch.setattr(model, "transcribe", transcribe, raising=False)
    with pytest.raises(audio.TranscriptionCancelled):
        audio.speech_to_text(
            np.zeros(16000, dtype=np.float32), whisper_model="tiny", execution_plan=plan, cancel_check=cancel.is_set
        )
    assert stages[-1] == cancel_at
    assert closed == ([0] if cancel_at in ("segment", "end") else [])
    assert model.closed == 1
    assert len(audio.whisper_model_cache) == 0


def test_batch_cancellation_closes_lazy_generator_before_retiring_native_model(monkeypatch):
    model = audio.get_whisper_model("tiny", "cpu")
    cancel = Event()
    closed = []

    def segments():
        try:
            audio.unload_whisper_model()
            cancel.set()
            yield SimpleNamespace(start=0, end=1, text="cancelled")
        finally:
            closed.append(model.closed)

    iterator = segments()
    monkeypatch.setattr(model, "transcribe", lambda *a, **kw: (iterator, SimpleNamespace()), raising=False)
    with pytest.raises(audio.TranscriptionCancelled):
        audio.speech_to_text(np.zeros(16000, dtype=np.float32), whisper_model="tiny", cancel_check=cancel.is_set)
    assert closed == [0]
    assert model.closed == 1


@pytest.mark.asyncio
async def test_persona_cancel_before_decode_starts_releases_retired_model(monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as streams
    from tldw_Server_API.app.core.Persona import live_stt

    monkeypatch.setattr(
        streams, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)), raising=False
    )
    monkeypatch.setattr(audio, "WHISPER_MODEL_CACHE_SIZE", 1)
    stream = live_stt.create_persona_live_stt_transcriber(voice_runtime={"stt_model": "tiny.en"})
    stream.initialize()
    model = stream.model
    await stream.process_audio_chunk(np.ones(16000, dtype=np.float32).tobytes())
    stream._decode_task.cancel()
    stream.cleanup()
    audio.unload_whisper_model()
    with pytest.raises(asyncio.CancelledError):
        await stream._decode_task
    assert not stream.recognition_pending
    assert model.closed == 1
    assert audio.get_whisper_model("base", "cpu")


def test_stream_closes_lazy_segments_on_processing_error_before_retirement(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Streaming_Unified as streams

    monkeypatch.setattr(
        streams, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)), raising=False
    )
    stream = streams.WhisperStreamingTranscriber(streams.UnifiedStreamingConfig(whisper_model_size="tiny"))
    stream.initialize()
    model = stream.model
    closed = []

    def segments():
        try:
            audio.unload_whisper_model()
            yield SimpleNamespace(text=None)
        finally:
            closed.append(model.closed)

    iterator = segments()
    monkeypatch.setattr(model, "transcribe", lambda *a, **kw: (iterator, SimpleNamespace()), raising=False)
    try:
        assert stream._transcribe_audio(np.zeros(16000, dtype=np.float32)) == ""
    finally:
        stream.cleanup()
    assert closed == [0]
    assert model.closed == 1


def test_unexpected_close_failure_does_not_strand_other_idle_slots(monkeypatch):
    monkeypatch.setattr(audio, "whisper_model_cache", WhisperModelCache())
    first = audio.get_whisper_model("tiny", "cpu")
    second = audio.get_whisper_model("base", "cpu")

    def fail():
        raise TypeError("native cleanup failed")

    monkeypatch.setattr(first, "close", fail)
    with pytest.raises(TypeError, match="native cleanup failed"):
        audio.unload_whisper_model()
    assert second.closed == 1
    assert len(audio.whisper_model_cache) == 0
