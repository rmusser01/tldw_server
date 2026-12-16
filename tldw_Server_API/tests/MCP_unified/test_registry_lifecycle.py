"""Behaviour of the module registry across catalogue and lifecycle changes."""

import asyncio

import pytest

from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, HealthStatus, ModuleConfig, ModuleHealth
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry

pytestmark = pytest.mark.asyncio
KINDS = ("tool", "resource", "prompt")


class Module(BaseModule):
    """Expose a common catalogue with independent gates for each asynchronous phase."""

    def __init__(self, config):
        super().__init__(config)
        self.entries = [{"name": self.name, "uri": self.name}]
        self.status = HealthStatus.HEALTHY
        self.stops = 0

    async def gate(self, phase):
        if pause := self.config.settings.get(phase):
            pause[0].set()
            await pause[1].wait()

    async def on_initialize(self):
        await self.gate("start")

    async def on_shutdown(self):
        self.stops += 1
        await self.gate("stop")

    async def check_health(self):
        return {"ok": True}

    async def health_check(self):
        await self.gate("health")
        return ModuleHealth(status=self.status)

    async def get_tools(self):
        entries = self.entries
        await self.gate("catalogue")
        return entries

    get_resources = get_tools
    get_prompts = get_tools

    async def execute_tool(self, tool_name, arguments, context=None):
        return None


async def register(registry, name):
    await registry.register_module(name, Module, ModuleConfig(name=name))
    return await registry.get_module(name)


@pytest.mark.parametrize("kind", KINDS)
async def test_inactive_module_does_not_mask_dynamic_provider(kind):
    registry = ModuleRegistry()
    original = await register(registry, "original")
    other = await register(registry, "other")
    find = getattr(registry, "find_module_for_" + kind)
    assert await find("original") is original
    original.status = HealthStatus.UNHEALTHY
    await registry.check_all_health()
    assert await find("original") is None
    other.entries = original.entries
    other.invalidate_capability_caches()
    assert await find("original") is other
    await registry.unregister_module("other")
    original.status = HealthStatus.HEALTHY
    await registry.check_all_health()
    assert await find("original") is original


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize("kind", KINDS)
async def test_suspended_lookup_never_returns_retired_instance(kind, cached, monkeypatch):
    registry = ModuleRegistry()
    old = await register(registry, "example")
    entered, release = asyncio.Event(), asyncio.Event()

    async def paused(_):
        entered.set()
        await release.wait()
        return True

    monkeypatch.setattr(old, "has_" + kind, paused)
    key = "example" if cached else "dynamic"
    lookup = asyncio.create_task(getattr(registry, "find_module_for_" + kind)(key))
    await asyncio.wait_for(entered.wait(), 2)
    await registry.unregister_module("example")
    replacement = await register(registry, "example")
    release.set()
    assert await lookup in (None, replacement)
    assert getattr(registry, "get_module_id_for_" + kind)(key) == ("example" if cached else None)


async def test_stale_health_is_reported_but_does_not_disable_replacement():
    registry = ModuleRegistry()
    old = await register(registry, "example")
    old.status = HealthStatus.UNHEALTHY
    entered, release = old.config.settings["health"] = asyncio.Event(), asyncio.Event()
    check = asyncio.create_task(registry.check_all_health())
    await asyncio.wait_for(entered.wait(), 2)
    await registry.unregister_module("example")
    replacement = await register(registry, "example")
    release.set()
    assert not (await check)["example"].is_operational
    assert await registry.get_module("example") is replacement


@pytest.mark.parametrize("phase", ["start", "health", "catalogue", "stop"])
async def test_only_owned_id_waits_during_lifecycle_and_cancel_is_retryable(phase):
    registry = ModuleRegistry()
    ready = await register(registry, "ready")
    entered, release = asyncio.Event(), asyncio.Event()
    config = ModuleConfig(name="slow", settings={phase: (entered, release)})
    if phase == "stop":
        await registry.register_module("slow", Module, config)
        work = asyncio.create_task(registry.unregister_module("slow"))
    else:
        work = asyncio.create_task(registry.register_module("slow", Module, config))
    await asyncio.wait_for(entered.wait(), 2)
    try:
        assert await asyncio.wait_for(registry.get_module("ready"), 1) is ready
        assert await asyncio.wait_for(registry.find_module_for_tool("ready"), 1) is ready
        assert await registry.get_module("slow") is None
        assert await registry.find_module_for_tool("slow") is None
        with pytest.raises(ValueError, match="already registered"):
            await asyncio.wait_for(register(registry, "slow"), 1)
    finally:
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        release.set()
    assert await registry.get_module_status("slow") is None
    assert await register(registry, "slow") is not None


class Counted(dict):
    reads = 0

    def get(self, key, default=None):
        type(self).reads += 1
        return super().get(key, default)


@pytest.mark.parametrize("kind", KINDS)
async def test_warm_exact_lookup_does_not_scan_and_first_descriptor_wins(kind):
    module = Module(ModuleConfig(name="lookup"))
    module.entries = [Counted(name=str(i), uri=str(i)) for i in range(1000)]
    module.entries.append(Counted(name="999", uri="999"))
    has = getattr(module, "has_" + kind)
    assert await has("999")
    Counted.reads = 0
    for _ in range(5):
        assert await has("999")
        assert not await has("missing")
        if kind == "tool":
            assert await module.get_tool_def("999") is module.entries[999]
    assert Counted.reads == 0


@pytest.mark.parametrize("kind", KINDS)
async def test_invalidated_discovery_cannot_publish_old_names(kind):
    registry = ModuleRegistry()
    module = await register(registry, "current")
    module.entries = [{"name": "gone", "uri": "gone"}]
    module.invalidate_capability_caches()
    entered, release = module.config.settings["catalogue"] = asyncio.Event(), asyncio.Event()
    find = getattr(registry, "find_module_for_" + kind)
    lookup = asyncio.create_task(find("gone"))
    await asyncio.wait_for(entered.wait(), 2)
    module.entries = [{"name": "new", "uri": "new"}]
    module.invalidate_capability_caches()
    release.set()
    assert await lookup is None
    assert getattr(registry, "get_module_id_for_" + kind)("gone") is None
    assert await find("new") is module


async def test_invalidation_during_refresh_cannot_install_old_mapping():
    registry = ModuleRegistry()
    module = await register(registry, "original")
    entered, release = module.config.settings["catalogue"] = asyncio.Event(), asyncio.Event()
    refresh = asyncio.create_task(registry.refresh_module_registries("original"))
    await asyncio.wait_for(entered.wait(), 2)
    module.entries = [{"name": "new", "uri": "new"}]
    module.invalidate_capability_caches()
    release.set()
    assert await refresh
    for kind in KINDS:
        owner = getattr(registry, "get_module_id_for_" + kind)
        assert owner("original") is None
        assert owner("new") == "original"


async def test_shutdown_drains_initialization_without_publishing_or_leaking_the_id():
    registry = ModuleRegistry()
    entered, release = asyncio.Event(), asyncio.Event()
    config = ModuleConfig(name="slow", settings={"catalogue": (entered, release)})
    start = asyncio.create_task(registry.register_module("slow", Module, config))
    await asyncio.wait_for(entered.wait(), 2)
    module = registry._modules["slow"].module_instance
    drain = asyncio.create_task(registry.shutdown_all())
    try:
        await asyncio.sleep(0)
        assert not drain.done()
        assert await registry.get_module("slow") is None
        assert await registry.check_all_health() == {}
    finally:
        release.set()
        await asyncio.gather(start, drain)
    assert isinstance(module, Module)  # nosec B101 - pytest assertion
    assert module.stops == 1
    assert await registry.list_registrations() == []
    assert await register(registry, "slow") is not None


async def test_continuous_invalidation_does_not_pin_a_lookup_or_cache_a_stale_descriptor(monkeypatch):
    module = Module(ModuleConfig(name="unstable"))
    attempts = []

    async def changing():
        attempts.append("attempt")
        module.invalidate_capability_caches()
        return [{"name": "expired"}]

    monkeypatch.setattr(module, "get_tools", changing)
    assert await module.get_tool_def("expired") is None
    assert len(attempts) == 2
    monkeypatch.undo()
    assert await module.get_tool_def("unstable") is module.entries[0]


@pytest.mark.parametrize(
    ("health", "expected"),
    [(HealthStatus.DEGRADED, "degraded"), (HealthStatus.UNHEALTHY, "inactive"), (HealthStatus.UNKNOWN, "inactive")],
)
async def test_registration_respects_health_at_publication_and_recovery(health, expected):
    """An initialized provider can change health before its registry check."""

    class ChangingModule(Module):
        async def health_check(self):
            return ModuleHealth(status=health if self._initialized else HealthStatus.HEALTHY)

    registry = ModuleRegistry()
    original = await register(registry, "shared")
    await registry.register_module("second", ChangingModule, ModuleConfig(name="shared"))
    second = await registry.get_module("second")
    if expected == "inactive":
        assert second is None  # nosec B101 - pytest assertion
    for kind in KINDS:
        owner = getattr(registry, "get_module_id_for_" + kind)
        find = getattr(registry, "find_module_for_" + kind)
        assert owner("shared") == ("shared" if expected == "inactive" else "second")  # nosec B101 - pytest assertion
        assert await find("shared") is (original if expected == "inactive" else second)  # nosec B101 - pytest assertion
    status = await registry.get_module_status("second")
    assert status and status["status"] == expected  # nosec B101 - pytest assertion
    health = HealthStatus.HEALTHY
    await registry.check_all_health()
    await registry.unregister_module("shared")
    recovered = await registry.get_module("second")
    assert recovered is not None  # nosec B101 - pytest assertion
    for kind in KINDS:
        assert await getattr(registry, "find_module_for_" + kind)("shared") is recovered  # nosec B101 - pytest assertion


async def test_cancelled_drain_cannot_strand_an_unpublished_registration(monkeypatch):
    """A pending registration must retire even if the drain never reaches its snapshot."""
    registry = ModuleRegistry()
    entered, release = asyncio.Event(), asyncio.Event()
    config = ModuleConfig(name="slow", settings={"catalogue": (entered, release)})
    start = asyncio.create_task(registry.register_module("slow", Module, config))
    await asyncio.wait_for(entered.wait(), 2)
    module = registry._modules["slow"].module_instance
    draining = asyncio.Event()

    async def stop_monitor():
        draining.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(registry, "stop_health_monitoring", stop_monitor)
    drain = asyncio.create_task(registry.shutdown_all())
    try:
        await asyncio.wait_for(draining.wait(), 2)
        release.set()
        await asyncio.wait_for(start, 2)
    finally:
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain
    assert await registry.get_module_status("slow") is None  # nosec B101 - pytest assertion
    assert isinstance(module, Module)  # nosec B101 - pytest assertion
    assert module.stops == 1  # nosec B101 - pytest assertion
    assert await register(registry, "slow") is not None  # nosec B101 - pytest assertion
