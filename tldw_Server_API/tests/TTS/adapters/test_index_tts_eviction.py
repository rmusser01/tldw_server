"""Exercise the IndexTTS adapter with the real capacity-limited model registry."""

import asyncio
import base64
import inspect
import threading
import weakref
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import tts_resource_manager
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.index_tts_adapter import IndexTTS2Adapter
from tldw_Server_API.app.core.TTS.tts_exceptions import TTSProviderNotConfiguredError

pytestmark = pytest.mark.asyncio


class Engine:
    """Stand in for local model weights, preserving the real inference contract."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def infer(
        self, speaker: str, text: str, _output: None, *, stream_return: bool, **kwargs
    ) -> Iterator[np.ndarray] | tuple[int, np.ndarray]:
        assert Path(speaker).is_file()
        self.calls.append(text)
        samples = np.ones(32, dtype=np.int16)
        return iter([samples]) if stream_return else (22050, samples)


@pytest.fixture
def local_models(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").touch()
    adapter = IndexTTS2Adapter({"model_dir": str(tmp_path)})
    manager = tts_resource_manager.TTSResourceManager({"model_cache_max_entries": 1})
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    monkeypatch.setattr(tts_resource_manager, "get_resource_manager", AsyncMock(return_value=manager))
    engines: list[Engine] = []

    def load() -> Engine:
        engine = Engine()
        engines.append(engine)
        return engine

    monkeypatch.setattr(adapter, "_create_engine", load)
    return adapter, manager, engines


def request(text: str, *, stream: bool = False) -> TTSRequest:
    return TTSRequest(
        text=text, voice="demo", format=AudioFormat.WAV, voice_reference=b"speaker", stream=stream,
    )


async def replace_model(manager, *, cleanup=None) -> None:
    pending = manager.register_model("competitor", Engine(), cleanup)
    if inspect.isawaitable(pending):
        await pending


async def test_eviction_resets_readiness_and_concurrent_requests_reload_once(local_models):
    adapter, manager, engines = local_models
    assert await adapter.ensure_initialized()
    previous = weakref.ref(engines.pop())
    await replace_model(manager)
    assert adapter.status is ProviderStatus.EVICTED
    assert previous() is None

    await asyncio.gather(adapter.initialize(), *(adapter.generate(request(str(i))) for i in range(5)))
    assert (await adapter.generate(request("warm"))).audio_data.startswith(b"RIFF")
    assert len(engines) == 1
    assert sorted(engines[0].calls) == ["0", "1", "2", "3", "4", "warm"]
    assert adapter.status is ProviderStatus.AVAILABLE


async def test_buffered_request_keeps_selected_engine_across_eviction(local_models, monkeypatch):
    adapter, manager, engines = local_models
    assert await adapter.ensure_initialized()
    entered = threading.Event()
    release = threading.Event()
    build_kwargs = adapter._build_infer_kwargs

    def paused_preparation(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return build_kwargs(*args, **kwargs)

    monkeypatch.setattr(adapter, "_build_infer_kwargs", paused_preparation)
    # Preparation can run on the caller or on the native inference worker.
    running = asyncio.create_task(asyncio.to_thread(asyncio.run, adapter.generate(request("active"))))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        await replace_model(manager)
        assert await adapter.ensure_initialized()
    finally:
        release.set()
        response = await running
    assert response.audio_data.startswith(b"RIFF")
    assert [engine.calls for engine in engines] == [["active"], []]


async def test_deferred_stream_keeps_engine_selected_before_first_pull(local_models):
    adapter, manager, engines = local_models
    response = await adapter.generate(request("stream", stream=True))
    await replace_model(manager)
    assert await adapter.ensure_initialized()
    audio = b"".join([chunk async for chunk in response.audio_stream])
    assert audio.startswith(b"RIFF")
    assert [engine.calls for engine in engines] == [["stream"], []]


async def test_eviction_during_registration_does_not_republish_missing_engine(local_models):
    adapter, manager, engines = local_models
    entered = asyncio.Event()
    release = asyncio.Event()

    async def cleanup() -> None:
        entered.set()
        await release.wait()

    await replace_model(manager, cleanup=cleanup)
    pending = asyncio.create_task(adapter.generate(request("interrupted")))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await replace_model(manager)
    finally:
        release.set()
    with pytest.raises(TTSProviderNotConfiguredError):
        await pending
    assert adapter.status is not ProviderStatus.AVAILABLE
    assert (await adapter.generate(request("retry"))).audio_data.startswith(b"RIFF")
    assert [engine.calls for engine in engines] == [[], ["retry"]]


async def test_registry_speech_after_eviction_reloads_without_failure_backoff(local_models, monkeypatch):
    from tldw_Server_API.app.api.v1.schemas.audio_schemas import OpenAISpeechRequest
    from tldw_Server_API.app.core.TTS import adapter_registry, tts_service_v2
    from tldw_Server_API.tests.TTS.adapters.test_index_tts_adapter import _make_wav_bytes

    configured, manager, engines = local_models
    factory = adapter_registry.TTSAdapterFactory({"index_tts_enabled": True})
    registry = factory.registry
    service = tts_service_v2.TTSServiceV2(factory=factory)
    registry.register_adapter("index_tts", IndexTTS2Adapter, config_override={"model_dir": str(configured.model_dir)})
    monkeypatch.setattr(IndexTTS2Adapter, "_create_engine", lambda self: configured._create_engine())
    monkeypatch.setattr(adapter_registry, "get_resource_manager", AsyncMock(return_value=manager))

    monkeypatch.setattr(tts_service_v2, "get_resource_manager", AsyncMock(return_value=manager))
    reference = base64.b64encode(_make_wav_bytes(3.2)).decode("ascii")

    async def speech(text: str) -> bytes:
        body = OpenAISpeechRequest(
            input=text, model="index_tts", voice="demo", response_format="wav",
            voice_reference=reference, stream=False,
        )
        return b"".join([chunk async for chunk in service.generate_speech(body, fallback=False)])

    assert (await speech("first")).startswith(b"RIFF")
    retained = await registry.get_adapter("index_tts")
    await replace_model(manager)
    summary = registry.get_status_summary()
    status = summary["providers"]["index_tts"]
    assert not status["initialized"] and not status["failed"]
    assert summary["initialized"] == 0
    output = await asyncio.gather(speech("second"), speech("third"))
    assert all(wav.startswith(b"RIFF") for wav in output)
    assert len(engines) == 2
    assert engines[0].calls == ["first"]
    assert sorted(engines[1].calls) == ["second", "third"]
    # A request can retain its adapter while preparing the TTS request outside the registry.
    assert (await retained.generate(request("retained"))).audio_data.startswith(b"RIFF")
    assert len(engines) == 2
    assert "retained" in engines[1].calls


async def test_eviction_before_registration_returns_keeps_adapter_unready(local_models, monkeypatch):
    adapter, manager, _engines = local_models
    register = manager.register_model

    def register_and_replace(*args, **kwargs):
        first = register(*args, **kwargs)
        second = register("competitor", Engine())

        async def finish():
            for cleanup in (first, second):
                if inspect.isawaitable(cleanup):
                    await cleanup

        return finish()

    monkeypatch.setattr(manager, "register_model", register_and_replace)
    with pytest.raises(TTSProviderNotConfiguredError):
        await adapter.generate(request("interrupted"))
    assert adapter.status is not ProviderStatus.AVAILABLE
    monkeypatch.setattr(manager, "register_model", register)
    assert (await adapter.generate(request("retry"))).audio_data.startswith(b"RIFF")


async def test_retired_callback_cannot_evict_reloaded_engine(local_models, monkeypatch):
    adapter, manager, engines = local_models
    callbacks = []
    register = manager.register_model

    def remember(*args, **kwargs):
        if "cleanup_callback" in kwargs:
            callbacks.append(kwargs["cleanup_callback"])
        return register(*args, **kwargs)

    monkeypatch.setattr(manager, "register_model", remember)
    assert await adapter.ensure_initialized()
    await replace_model(manager)
    assert await adapter.ensure_initialized()
    delayed = callbacks[0]()
    if inspect.isawaitable(delayed):
        await delayed
    assert adapter.status is ProviderStatus.AVAILABLE
    assert (await adapter.generate(request("current"))).audio_data.startswith(b"RIFF")
    assert [engine.calls for engine in engines] == [[], ["current"]]


async def test_registry_rechecks_memory_and_honours_backoff_after_eviction(local_models, monkeypatch):
    from tldw_Server_API.app.core.Infrastructure import provider_registry
    from tldw_Server_API.app.core.TTS import adapter_registry

    configured, manager, engines = local_models
    registry = adapter_registry.TTSAdapterRegistry(
        {"index_tts_enabled": True, "adapter_failure_retry_seconds": 60}, include_defaults=False,
    )
    registry.register_adapter("index_tts", IndexTTS2Adapter, config_override={"model_dir": str(configured.model_dir)})
    monkeypatch.setattr(adapter_registry, "get_resource_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(IndexTTS2Adapter, "_create_engine", lambda self: configured._create_engine())
    assert await registry.get_adapter("index_tts") is not None
    await replace_model(manager)

    # The first readmission is denied by real registry policy and enters its configured backoff.
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: True)
    assert await registry.get_adapter("index_tts") is None
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    assert await registry.get_adapter("index_tts") is None
    assert len(engines) == 1
    later = provider_registry.time.time() + 61
    with monkeypatch.context() as clock:
        clock.setattr(provider_registry.time, "time", lambda: later)
        assert await registry.get_adapter("index_tts") is not None
    assert len(engines) == 2
