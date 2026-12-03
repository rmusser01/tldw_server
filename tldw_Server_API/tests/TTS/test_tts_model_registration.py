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

    adapter = Qwen3TTSAdapter({"device": "cpu"})
    calls = []
    first, second = Model("first", calls), Model("second", calls)
    models = iter([first, second])
    adapter._pipeline_builders = [("test", lambda _: next(models))]
    monkeypatch.setattr(tts_resource_manager, "get_resource_manager", AsyncMock(return_value=manager))
    await adapter._get_pipeline("variant")
    adapter._pipelines.clear()
    await adapter._get_pipeline("variant")
    assert calls == ["first"]
    assert await adapter._get_pipeline("variant") is second
    await manager.shutdown()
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
        def __init__(self):
            self.model = Model("retired", calls)

        def close(self):
            self.model.close()

    adapter = Adapter()
    adapter_ref, model_ref = weakref.ref(adapter), weakref.ref(adapter.model)
    monitor.register_model(adapter.model, adapter.close)
    del adapter
    gc.collect()
    assert adapter_ref() is None and model_ref() is None
    await monitor.force_cleanup()
    assert not calls
