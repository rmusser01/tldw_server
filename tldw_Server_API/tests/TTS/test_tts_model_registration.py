"""Model registration lifetime across pressure, eviction and provider shutdown."""

import asyncio
import gc
import sys
import threading
import weakref
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.TTS.tts_resource_manager import MemoryMonitor, TTSResourceManager


class Model:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls
        self.ready = True

    def close(self):
        self.calls.append(self.name)
        self.ready = False


@pytest.fixture
def manager(monkeypatch):
    manager = TTSResourceManager({"model_cache_max_entries": 1})
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    return manager


@pytest.mark.asyncio
async def test_pressure_only_releases_live_registration_after_100_loads(manager):
    calls, retired = [], []

    class Adapter:
        def __init__(self, model):
            self.model = model

        def close(self):
            self.model.close()

    for index in range(100):
        model = Model(index, calls)
        adapter = Adapter(model)
        manager.register_model("voice", model, adapter.close, "standard")
        await manager.unregister_model("voice")
        retired.extend((weakref.ref(model), weakref.ref(adapter)))
    del model, adapter
    gc.collect()
    assert all(ref() is None for ref in retired)

    live = Model("live", calls)
    manager.register_model("voice", live, live.close, "standard")
    await manager.memory_monitor.force_cleanup()
    await manager.cleanup_all()
    assert calls == [*range(100), "live"]
    assert manager.get_statistics()["models"]["cache_size"] == 0


@pytest.mark.asyncio
async def test_same_provider_eviction_preserves_other_variant(manager):
    calls = []
    first, second = Model("a", calls), Model("b", calls)
    manager.register_model("voice", first, first.close, "a")
    manager.register_model("voice", second, second.close, "b")

    assert calls == ["a"]
    assert second.ready and manager.touch_model("voice", "b")
    assert manager.get_statistics()["models"]["registered"] == ["voice"]
    assert manager.get_resource_stats()["model_instances"] == {"voice": True}
    await manager.unregister_model("voice")
    assert calls == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("finalizer", ["shutdown", "cleanup_all"])
async def test_provider_unload_and_manager_finalizer_claim_every_variant(monkeypatch, finalizer):
    manager = TTSResourceManager()
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    calls = []
    for provider in ("a", "b"):
        for key in ("one", "two"):
            model = Model(provider + key, calls)
            manager.register_model(provider, model, model.close, key)
    await manager.unregister_model("a")
    assert calls == ["aone", "atwo"]
    assert manager.get_statistics()["models"]["registered"] == ["b"]
    await getattr(manager, finalizer)()
    await manager.memory_monitor.force_cleanup()
    assert calls == ["aone", "atwo", "bone", "btwo"]
    assert manager.get_resource_stats()["model_instances"] == {}


@pytest.mark.asyncio
async def test_replacement_retires_old_identity_once_even_on_failure(manager):
    calls = []
    old, new = Model("old", calls), Model("new", calls)

    def fail_after_release():
        old.close()
        raise RuntimeError("release failed")

    manager.register_model("voice", old, fail_after_release, "a")
    manager.register_model("voice", new, new.close, "a")
    manager.register_model("voice", new, new.close, "a")
    assert calls == ["old"] and new.ready
    await manager.memory_monitor.force_cleanup()
    await manager.unregister_model("voice")
    assert calls == ["old", "new"]


@pytest.mark.asyncio
@pytest.mark.parametrize("release", ["unregister", "pressure"])
async def test_registration_during_async_cleanup_survives(manager, release):
    calls = []
    old, new = Model("old", calls), Model("new", calls)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def close_old():
        entered.set()
        await resume.wait()
        old.close()

    manager.register_model("voice", old, close_old, "a")
    release_old = (
        manager.unregister_model("voice") if release == "unregister" else manager.memory_monitor.force_cleanup()
    )
    task = asyncio.create_task(release_old)
    await asyncio.wait_for(entered.wait(), 2)
    manager.register_model("voice", new, new.close, "a")
    resume.set()
    await task
    assert manager.touch_model("voice", "a") and new.ready
    assert calls == ["old"]
    await manager.cleanup_all()
    assert calls == ["old", "new"]


@pytest.mark.asyncio
@pytest.mark.parametrize("victim", ["standard", "multilingual", "turbo", "vc"])
async def test_chatterbox_eviction_preserves_other_families_and_reloads_only_victim(monkeypatch, tmp_path, victim):
    from tldw_Server_API.app.core.TTS import tts_resource_manager
    from tldw_Server_API.app.core.TTS.adapters.chatterbox_adapter import ChatterboxAdapter, ChatterboxModelFamily

    class Runtime:
        def __init__(self, **kwargs):
            self.preparations = 0
            self.conds = None

        def prepare_conditionals(self, path):
            self.preparations += 1
            self.conds = path

    # Each upstream family exposes its own loader. Exercise the real adapter cache and resource manager.
    manager = TTSResourceManager({"model_cache_max_entries": 4})
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    monkeypatch.setattr(tts_resource_manager, "get_resource_manager", AsyncMock(return_value=manager))
    adapter = ChatterboxAdapter({"chatterbox_device": "cpu", "chatterbox_conditionals_cache_size": 4})
    families = {
        "standard": ("chatterbox.tts", "ChatterboxTTS", "en"),
        "multilingual": ("chatterbox.mtl_tts", "ChatterboxMultilingualTTS", "multi"),
        "turbo": ("chatterbox.tts_turbo", "ChatterboxTurboTTS", "turbo"),
        "vc": ("chatterbox.vc", "ChatterboxVC", "vc"),
    }
    loaders = {}
    for name, (module, cls, _) in families.items():
        loaders[name] = Mock(side_effect=Runtime)
        monkeypatch.setitem(sys.modules, module, Mock(**{cls: Mock(from_pretrained=loaders[name])}))
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"voice reference")

    async def load(name):
        if name == "vc":
            return await adapter._get_vc_model()
        return await adapter._get_model("en", ChatterboxModelFamily(name))

    async def condition(name, model):
        return await adapter._prepare_cached_conditionals(
            model,
            voice_reference_path=str(reference),
            family=ChatterboxModelFamily(name),
            exaggeration=0.5,
        )

    instances = {}
    for name in [victim, *(name for name in families if name != victim)]:
        instances[name] = await load(name)
        if name != "vc":
            assert await condition(name, instances[name])
    eviction = manager.register_model("other", Model("other", []))
    await eviction
    await manager.unregister_model("other")

    for name, (_, _, slot) in families.items():
        if name == victim:
            assert getattr(adapter, f"model_{slot}") is None
            assert not manager.touch_model("chatterbox", f"{slot}:cpu")
        else:
            assert await load(name) is instances[name]
            if name != "vc":
                instances[name].conds = None
                assert await condition(name, instances[name])
                assert instances[name].conds == str(reference)
                assert instances[name].preparations == 1
    reloaded = await load(victim)
    assert reloaded is not instances[victim]
    assert await load(victim) is reloaded
    assert manager.touch_model("chatterbox", f"{families[victim][2]}:cpu")
    if victim != "vc":
        assert await condition(victim, reloaded)
        assert reloaded.preparations == 1
    assert {name: loader.call_count for name, loader in loaders.items()} == {
        name: 2 if name == victim else 1 for name in families
    }

    await manager.shutdown()
    assert all(getattr(adapter, f"model_{slot}") is None for _, _, slot in families.values())
    assert not adapter._conditionals_cache
    assert manager.get_statistics()["models"]["cache_size"] == 0


@pytest.mark.asyncio
async def test_qwen_reloaded_pipeline_with_same_name_keeps_new_generation(manager, monkeypatch):
    from tldw_Server_API.app.core.TTS import tts_resource_manager
    from tldw_Server_API.app.core.TTS.adapters.qwen3_tts_adapter import Qwen3TTSAdapter
    from tldw_Server_API.app.core.TTS.utils import tts_generation_lock

    adapter = Qwen3TTSAdapter({"device": "cpu"})
    calls = []
    first, second = Model("first", calls), Model("second", calls)
    models = iter([first, second])
    adapter._pipeline_builders = [("test", lambda _: next(models))]
    monkeypatch.setattr(tts_resource_manager, "get_resource_manager", AsyncMock(return_value=manager))
    assert await adapter._get_pipeline("variant") is first

    async with asyncio.timeout(5):
        async with tts_generation_lock(first):
            adapter._pipelines.clear()
            assert await adapter._get_pipeline("variant") is second
            assert not calls
            assert id(first) in adapter._retiring
        await adapter._retiring[id(first)]
        assert calls == ["first"]
        assert await adapter._get_pipeline("variant") is second
        await manager.shutdown()
        await adapter._cleanup_resources()
    assert calls == ["first", "second"]


def test_eviction_callback_can_reenter_cache(manager):
    finished = threading.Event()
    observed = []
    first, second = Model("first", []), Model("second", [])

    def evict():
        manager.register_model("voice", first, lambda: observed.append(manager.touch_model("voice", "b")), "a")
        manager.register_model("voice", second, second.close, "b")
        finished.set()

    thread = threading.Thread(target=evict, daemon=True)
    thread.start()
    assert finished.wait(3), "eviction held the cache lock during the callback"
    thread.join()
    assert observed == [True]


@pytest.mark.asyncio
async def test_standalone_pressure_monitor_tracks_only_live_bound_methods(monkeypatch):
    monitor = MemoryMonitor()
    monkeypatch.setattr(monitor, "is_memory_critical", lambda: False)
    calls = []
    retired, live = Model("retired", calls), Model("live", calls)
    monitor.register_model(retired, retired.close)
    monitor.register_model(live, live.close)
    retired_ref = weakref.ref(retired)
    del retired
    gc.collect()
    await monitor.force_cleanup()
    await monitor.force_cleanup()
    assert retired_ref() is None
    assert calls == ["live"]


@pytest.mark.asyncio
async def test_cancelling_pressure_waits_for_detached_model_to_close(manager):
    started, finish = asyncio.Event(), asyncio.Event()
    model = Model("voice", [])

    async def close():
        started.set()
        await finish.wait()
        model.close()

    manager.register_model("voice", model, close)
    pressure = asyncio.create_task(manager.memory_monitor.force_cleanup())
    await asyncio.wait_for(started.wait(), 2)
    pressure.cancel()
    # A cancelled monitor must complete its detached releases before shutdown returns.
    await asyncio.sleep(0)
    try:
        assert not pressure.done()
    finally:
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await pressure
    assert not model.ready


@pytest.mark.asyncio
async def test_standalone_monitor_releases_adapter_owning_the_model(monkeypatch):
    monitor = MemoryMonitor()
    monkeypatch.setattr(monitor, "is_memory_critical", lambda: False)
    calls = []

    class Adapter:
        def __init__(self, model):
            self.model = model

        def close(self):
            self.model.close()

    model = Model("retired", calls)
    adapter = Adapter(model)
    adapter_ref, model_ref = weakref.ref(adapter), weakref.ref(model)
    monitor.register_model(model, adapter.close)
    del adapter, model
    gc.collect()
    assert adapter_ref() is None and model_ref() is None
    await monitor.force_cleanup()
    assert not calls


@pytest.mark.asyncio
async def test_registry_get_adapter_reloads_evicted_single_engine_adapter(monkeypatch, tmp_path):
    import types

    import numpy as np

    from tldw_Server_API.app.core.TTS import adapter_registry as reg_mod
    from tldw_Server_API.app.core.TTS import tts_resource_manager as rm_mod
    from tldw_Server_API.app.core.TTS.adapter_registry import TTSAdapterRegistry, TTSProvider
    from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest

    (tmp_path / "M1.json").write_text("{}")

    class DummySupertonicEngine:
        def __init__(self, calls_log):
            self.sample_rate = 24000
            self.calls_log = calls_log

        def __call__(self, text, style, total_step, speed):
            self.calls_log.append(text)
            return np.zeros((1, 400), dtype=np.float32), np.array([0.02])

    first_calls, second_calls = [], []
    engines = (DummySupertonicEngine(log) for log in (first_calls, second_calls))
    fake_vendor = types.SimpleNamespace(
        load_text_to_speech=lambda *_a, **_kw: next(engines),
        load_voice_style=lambda *_a, **_kw: {"style": "m1"},
    )
    monkeypatch.setitem(sys.modules, "tldw_Server_API.app.core.TTS.vendors.supertonic", fake_vendor)

    manager = TTSResourceManager({"model_cache_max_entries": 1})
    critical = False
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: critical)
    monkeypatch.setattr(rm_mod, "get_resource_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(reg_mod, "get_resource_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(reg_mod, "get_existing_resource_manager", lambda: manager)

    registry = TTSAdapterRegistry(
        {
            "providers": {
                "supertonic": {
                    "enabled": True,
                    "model_path": str(tmp_path),
                    "device": "cpu",
                    "extra_params": {
                        "voice_styles_dir": str(tmp_path),
                        "voice_files": {"supertonic_m1": "M1.json"},
                    },
                }
            }
        }
    )

    adapter = await registry.get_adapter(TTSProvider.SUPERTONIC)
    assert adapter is not None
    assert adapter.status == ProviderStatus.AVAILABLE
    assert adapter._engine is not None

    # Evict the cached single-engine model via capacity pressure from another provider.
    eviction = manager.register_model("other", Model("other", []))
    if eviction is not None:
        await eviction
    await manager.unregister_model("other")

    assert adapter._engine is None
    assert adapter._initialized is False
    assert adapter.status == ProviderStatus.EVICTED

    # Critical memory defers reload without permanently failing the provider.
    critical = True
    assert await registry.get_adapter(TTSProvider.SUPERTONIC) is None

    # Once memory recovers, registry.get_adapter reloads the cached adapter cleanly.
    critical = False
    reloaded = await registry.get_adapter(TTSProvider.SUPERTONIC)
    assert reloaded is adapter
    assert reloaded.status == ProviderStatus.AVAILABLE
    assert reloaded._initialized is True
    assert reloaded._engine is not None

    response = await reloaded.generate(
        TTSRequest(text="after eviction", voice="supertonic_m1", format=AudioFormat.WAV, stream=False)
    )
    assert response.audio_data
    assert not first_calls and second_calls == ["after eviction"]
    await registry.close_all()


@pytest.mark.asyncio
async def test_vibevoice_variant_switch_releases_superseded_model_cache_entry(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.TTS import tts_resource_manager as rm_mod
    from tldw_Server_API.app.core.TTS.adapters import vibevoice_adapter as vv_mod
    from tldw_Server_API.app.core.TTS.adapters.vibevoice_adapter import VibeVoiceAdapter

    class FakeModel:
        def __init__(self, variant_tag: str):
            self.variant_tag = variant_tag

        def eval(self):
            return self

    # Unlimited cache mimics default TTSResourceManager() where leaks persist without unregistering.
    manager = TTSResourceManager()
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    monkeypatch.setattr(rm_mod, "get_resource_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(vv_mod, "get_resource_manager", AsyncMock(return_value=manager))

    created_models = (FakeModel(tag) for tag in ("1.5B", "7B"))

    for variant in ("1.5B", "7B"):
        local = tmp_path / variant
        local.mkdir()
        for name in ("config.json", "model.safetensors", "tokenizer_config.json", "vibe_encoder.pt"):
            (local / name).write_bytes(b"fixture")
        monkeypatch.setitem(VibeVoiceAdapter.MODEL_VARIANTS[variant], "path", str(local))
    adapter = VibeVoiceAdapter({"vibevoice_variant": "1.5B", "vibevoice_device": "cpu"})

    monkeypatch.setattr(vv_mod, "_get_torch", lambda **kwargs: object())
    monkeypatch.setattr(adapter, "_build_runtime", lambda opts, torch: (next(created_models), object(), False))
    assert await adapter.ensure_initialized()
    old_key = f"1.5B:{tmp_path / '1.5B'}"
    new_key = f"7B:{tmp_path / '7B'}"
    old_model_ref = weakref.ref(adapter.model)
    assert manager.touch_model("vibevoice", old_key)

    await adapter._ensure_model_variant("7B")
    gc.collect()

    assert old_model_ref() is None
    assert not manager.touch_model("vibevoice", old_key)
    assert manager.touch_model("vibevoice", new_key)
    assert manager.get_statistics()["models"]["cache_size"] == 1
    await adapter.close()
    assert manager.get_statistics()["models"]["cache_size"] == 0


@pytest.mark.asyncio
async def test_close_request_adapter_unregisters_override_model_without_touching_cached(monkeypatch):
    from tldw_Server_API.app.core.TTS import tts_resource_manager as rm_mod
    from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, TTSAdapter, TTSCapabilities, TTSRequest, TTSResponse
    from tldw_Server_API.app.core.TTS.tts_service_v2 import TTSServiceV2

    class SingleModelAdapter(TTSAdapter):
        PROVIDER_KEY = "custom_local"

        def __init__(self, config=None):
            super().__init__(config=config)
            self._engine = None

        async def initialize(self) -> bool:
            return True

        async def generate(self, request: TTSRequest) -> TTSResponse:
            return TTSResponse(audio_data=b"", format=AudioFormat.WAV)

        async def get_capabilities(self) -> TTSCapabilities:
            return TTSCapabilities(
                provider_name="custom_local",
                supported_languages={"en"},
                supported_voices=[],
                supported_formats={AudioFormat.WAV},
                max_text_length=1000,
                supports_streaming=False,
            )

        async def _cleanup_resources(self) -> None:
            self._engine = None

    manager = TTSResourceManager()
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    monkeypatch.setattr(rm_mod, "get_existing_resource_manager", lambda: manager)

    cached_adapter = SingleModelAdapter()
    cached_model = Model("cached", [])
    cached_adapter._engine = cached_model
    await cached_adapter._register_managed_model(
        manager,
        provider="custom_local",
        model_instance=cached_model,
        cleanup_callback=cached_adapter._model_slot_cleanup("_engine", cached_adapter._release_evicted_model),
        model_key="default-path",
    )

    override_adapter = SingleModelAdapter()
    override_model = Model("override", [])
    override_adapter._engine = override_model
    await override_adapter._register_managed_model(
        manager,
        provider="custom_local",
        model_instance=override_model,
        cleanup_callback=override_adapter._model_slot_cleanup("_engine", override_adapter._release_evicted_model),
        model_key="override-path",
    )
    assert manager.get_statistics()["models"]["cache_size"] == 2

    service = TTSServiceV2.__new__(TTSServiceV2)
    service.factory = type("Factory", (), {"registry": type("Reg", (), {"_adapters": {"custom_local": cached_adapter}})()})()
    service._factory = service.factory

    override_adapter_ref = weakref.ref(override_adapter)
    override_model_ref = weakref.ref(override_model)
    await service._close_request_adapter(override_adapter, {"model_path": "override-path"})
    del override_adapter, override_model
    gc.collect()

    assert override_adapter_ref() is None
    assert override_model_ref() is None
    assert not manager.touch_model("custom_local", "override-path")
    assert manager.touch_model("custom_local", "default-path")
    assert manager.get_statistics()["models"]["cache_size"] == 1
    await cached_adapter.close()
    assert manager.get_statistics()["models"]["cache_size"] == 0


@pytest.mark.asyncio
async def test_kokoro_reloads_model_after_eviction_while_remaining_available(monkeypatch, tmp_path):
    import numpy as np

    from tldw_Server_API.app.core.TTS import tts_resource_manager as rm_mod
    from tldw_Server_API.app.core.TTS.adapters import kokoro_adapter as kokoro_mod
    from tldw_Server_API.app.core.TTS.adapters.base import AudioFormat, ProviderStatus, TTSRequest
    from tldw_Server_API.app.core.TTS.adapters.kokoro_adapter import KokoroAdapter

    class FakeKokoroOnnx:
        def __init__(self, tag: str, synth_calls: list[str]):
            self.tag = tag
            self.synth_calls = synth_calls

        def create(self, text, voice, speed=1.0, lang="en-us"):
            self.synth_calls.append(self.tag)
            return np.zeros(400, dtype=np.float32), 24000

    manager = TTSResourceManager({"model_cache_max_entries": 1})
    monkeypatch.setattr(manager.memory_monitor, "is_memory_critical", lambda: False)
    monkeypatch.setattr(rm_mod, "get_resource_manager", AsyncMock(return_value=manager))
    monkeypatch.setattr(kokoro_mod, "get_resource_manager", AsyncMock(return_value=manager))

    model_file = tmp_path / "kokoro.onnx"
    model_file.write_bytes(b"onnx")
    adapter = KokoroAdapter(
        {
            "kokoro_use_onnx": True,
            "kokoro_lazy_init": False,
            "kokoro_model_path": str(model_file),
            "kokoro_device": "cpu",
        }
    )

    synth_calls: list[str] = []
    instances = iter([FakeKokoroOnnx("first", synth_calls), FakeKokoroOnnx("second", synth_calls)])

    async def fake_load_onnx(_run):
        adapter.kokoro_instance = next(instances)
        rm = await kokoro_mod.get_resource_manager()
        await adapter._register_managed_model(
            rm,
            provider=adapter.provider_name.lower(),
            model_instance=adapter.kokoro_instance,
            cleanup_callback=adapter._model_slot_cleanup("kokoro_instance"),
            model_key=f"onnx:{adapter.model_path}",
        )
        return True

    monkeypatch.setattr(adapter, "_load_onnx_model", fake_load_onnx)
    assert await adapter.ensure_initialized()
    assert adapter.status == ProviderStatus.AVAILABLE
    assert adapter._initialized is True
    assert adapter._deferred_model_load is False
    assert adapter.kokoro_instance is not None

    # Evict Kokoro under memory pressure; adapter stays AVAILABLE with _initialized=True.
    await manager.memory_monitor.force_cleanup()
    assert adapter.kokoro_instance is None
    assert adapter.status == ProviderStatus.AVAILABLE
    assert adapter._initialized is True
    assert adapter._deferred_model_load is False

    # Next generate() must transparently reload the evicted model and synthesize audio.
    response = await adapter.generate(
        TTSRequest(text="hello again", voice="af_bella", format=AudioFormat.WAV, stream=False)
    )
    assert response.audio_data
    assert synth_calls == ["second"]
    assert adapter.kokoro_instance is not None
    assert manager.touch_model("kokoro", f"onnx:{adapter.model_path}")
    await adapter.close()
    assert manager.get_statistics()["models"]["cache_size"] == 0
