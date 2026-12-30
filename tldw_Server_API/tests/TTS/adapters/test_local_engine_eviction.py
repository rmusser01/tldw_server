"""Capacity pressure while an adapter is registering, synthesizing or waiting for a stream reader."""

from __future__ import annotations

import asyncio
import sys
import threading
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tldw_Server_API.app.core.TTS import tts_resource_manager
from tldw_Server_API.app.core.TTS.adapters import dia_adapter, higgs_adapter
from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest
from tldw_Server_API.app.core.TTS.adapters.luxtts_adapter import LuxTTSAdapter
from tldw_Server_API.app.core.TTS.adapters.neutts_adapter import NeuTTSAdapter
from tldw_Server_API.app.core.TTS.adapters.pocket_tts_adapter import PocketTTSOnnxAdapter
from tldw_Server_API.app.core.TTS.adapters.supertonic2_adapter import Supertonic2OnnxAdapter
from tldw_Server_API.app.core.TTS.adapters.supertonic_adapter import SupertonicOnnxAdapter

pytestmark = pytest.mark.asyncio
PROVIDERS = ("supertonic", "supertonic2", "lux", "neutts", "pocket", "dia", "higgs")


class Engine:
    """Stand in for provider weights and count actual calls on each generation."""

    _is_quantized_model = True

    def __init__(self, provider):
        self.provider = provider
        self.calls = 0
        self.samples = np.ones(240, dtype=np.float32)

    def __call__(self, *_):
        self.calls += 1
        return self.samples, [0.01]

    def generate(self, *args, **kwargs):
        self.calls += 1
        if self.provider == "higgs":
            return SimpleNamespace(audio=self.samples, generated_text="sample")
        return [self.samples]

    def encode_prompt(self, *args, **kwargs):
        return {}

    def generate_speech(self, *args, **kwargs):
        self.calls += 1
        return self.samples

    def stream(self, *args, **kwargs):
        self.calls += 1
        if self.provider == "pocket" and len(args) > 1 and args[1]:
            if not Path(args[1]).is_file():
                raise FileNotFoundError(f"Pocket voice reference missing during stream: {args[1]}")
        yield self.samples

    infer_stream = stream


class Processor:
    tokenizer = SimpleNamespace(eos_token_id=1)

    def __call__(self, **kwargs):
        return SimpleNamespace(to=lambda device: {})


@pytest.fixture
def manager(monkeypatch):
    instance = tts_resource_manager.TTSResourceManager({"model_cache_max_entries": 1})

    async def get_manager():
        return instance

    monkeypatch.setattr(instance.memory_monitor, "is_memory_critical", lambda: False)
    for module in (tts_resource_manager, dia_adapter, higgs_adapter):
        monkeypatch.setattr(module, "get_resource_manager", get_manager)
    return instance


@pytest.fixture
def local(request, tmp_path, monkeypatch, manager):
    provider = request.param
    engines = []

    def load(*args, **kwargs):
        engines.append(Engine(provider))
        return engines[-1]

    if provider.startswith("supertonic"):
        cls = SupertonicOnnxAdapter if provider == "supertonic" else Supertonic2OnnxAdapter
        voice = f"{provider}_m1"
        (tmp_path / "M1.json").write_text("{}")
        vendor = SimpleNamespace(load_text_to_speech=load, load_voice_style=lambda *_: {})
        monkeypatch.setitem(sys.modules, f"tldw_Server_API.app.core.TTS.vendors.{provider}", vendor)
        adapter = cls(
            {
                "model_path": str(tmp_path),
                "device": "cpu",
                "extra_params": {
                    "voice_styles_dir": str(tmp_path),
                    "default_voice": voice,
                    "voice_files": {voice: "M1.json"},
                },
            }
        )
    elif provider == "neutts":
        adapter = NeuTTSAdapter({})
        monkeypatch.setattr(adapter, "_load_engine", load)
    elif provider in ("pocket", "lux"):
        adapter = (PocketTTSOnnxAdapter if provider == "pocket" else LuxTTSAdapter)({"device": "cpu"})
        if provider == "pocket":
            monkeypatch.setattr(adapter, "_validate_assets", lambda: None)
        monkeypatch.setattr(adapter, "_load_engine_class", lambda: load)
    else:
        module = dia_adapter if provider == "dia" else higgs_adapter
        torch = SimpleNamespace(no_grad=nullcontext, cuda=SimpleNamespace(is_available=lambda: False))
        monkeypatch.setattr(module, "_get_torch", lambda **kwargs: torch)
        if provider == "dia":
            adapter = dia_adapter.DiaAdapter({"device": "cpu"})

            async def load_model():
                adapter.model, adapter.processor = load(), Processor()

            monkeypatch.setattr(adapter, "_load_dia_model", load_model)
        else:
            vendor = SimpleNamespace(HiggsAudioServeEngine=load, HiggsAudioResponse=SimpleNamespace)
            monkeypatch.setitem(sys.modules, "boson_multimodal.serve.serve_engine", vendor)
            adapter = higgs_adapter.HiggsAdapter({"device": "cpu"})
    return provider, adapter, engines


def speech(provider):
    req = TTSRequest(text="hello", language="en", stream=True, format=AudioFormat.PCM)
    if provider.startswith("supertonic"):
        req.voice = f"{provider}_m1"
        req.format = AudioFormat.WAV
        req.stream = False
    if provider in ("higgs", "dia"):
        req.format = AudioFormat.WAV
    if provider in ("pocket", "lux"):
        req.voice_reference = b"RIFF\x24\x00\x00\x00WAVEfmt "
        req.extra_params = {"validate_reference": False, "convert_reference": False}
    if provider == "neutts":
        req.extra_params = {"ref_codes": [1], "reference_text": "voice"}
    return req


async def audio(response):
    if response.audio_stream is not None:
        return b"".join([chunk async for chunk in response.audio_stream])
    return response.audio_data


async def evict(manager):
    pending = manager.register_model("competitor", object())
    if pending is not None:
        await pending


@pytest.mark.parametrize("local", PROVIDERS, indirect=True)
async def test_evicted_during_registration_stays_unready(local, manager):
    """A previous registration's async cleanup can evict the newly registered model."""
    provider, adapter, engines = local

    async def replace_again():
        await evict(manager)

    manager.register_model("old", object(), replace_again)
    assert not await adapter.ensure_initialized()
    assert adapter.status is ProviderStatus.EVICTED
    assert not adapter._initialized
    assert await audio(await adapter.generate(speech(provider)))
    assert [engine.calls for engine in engines] == [0, 1]


@pytest.mark.parametrize("local", ["pocket", "neutts", "higgs", "dia"], indirect=True)
async def test_pending_stream_uses_original_engine_during_replacement(local, manager):
    provider, adapter, engines = local
    response = await adapter.generate(speech(provider))
    await evict(manager)
    assert adapter.status is ProviderStatus.EVICTED
    slot = {"higgs": "serve_engine", "dia": "model"}.get(provider, "_engine")
    assert getattr(adapter, slot) is None
    if provider == "dia":
        assert adapter.processor is None
    await asyncio.gather(*(adapter.ensure_initialized() for _ in range(4)))
    assert await audio(response)
    assert [engine.calls for engine in engines] == [1, 0]
    assert await audio(await adapter.generate(speech(provider)))
    assert [engine.calls for engine in engines] == [1, 1]
    retired = weakref.ref(engines.pop(0))
    assert retired() is None


@pytest.mark.parametrize("local", ["supertonic", "supertonic2", "lux"], indirect=True)
async def test_preparation_keeps_original_engine_during_eviction(local, manager, monkeypatch):
    provider, adapter, engines = local
    assert await adapter.ensure_initialized()
    started, resume = threading.Event(), threading.Event()

    def prepare(*args, **kwargs):
        started.set()
        if not resume.wait(5):
            raise TimeoutError("eviction did not finish")
        return {}

    if provider == "lux":
        monkeypatch.setattr(engines[0], "encode_prompt", prepare)
    else:
        monkeypatch.setattr(adapter, "_load_voice_style", prepare)
    task = asyncio.create_task(adapter.generate(speech(provider)))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        await evict(manager)
        assert adapter.status is ProviderStatus.EVICTED
    finally:
        resume.set()
    assert await audio(await task)
    results = await asyncio.gather(*(adapter.generate(speech(provider)) for _ in range(3)))
    for result in results:
        assert await audio(result)
    assert await audio(await adapter.generate(speech(provider)))
    assert [engine.calls for engine in engines] == [1, 4]
