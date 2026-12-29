"""Provider lookup behavior during concurrent startup and live config changes."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tldw_Server_API.app.core.Infrastructure.provider_registry import ProviderRegistryBase

pytestmark = pytest.mark.unit


def test_sync_alias_shares_cold_start_without_blocking_other_providers() -> None:
    """Hold one factory until a second provider returns independently."""
    started, release, alias_lookup = Event(), Event(), Event()
    calls: list[str] = []

    def enabled(key: str) -> None:
        if key == "first" and started.is_set():
            alias_lookup.set()

    def build(key: str, spec: object) -> object:
        calls.append(key)
        if key == "first":
            started.set()
            if not release.wait(5):
                raise TimeoutError("factory was not released")
        return object()

    registry: ProviderRegistryBase[object] = ProviderRegistryBase(
        aliases={"alias": "first"}, adapter_materializer=build, provider_enabled_callback=enabled
    )
    registry.register_adapter("first", object)
    registry.register_adapter("second", object)
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            first = pool.submit(registry.get_adapter, "first")
            assert started.wait(2)
            alias = pool.submit(registry.get_adapter, "alias")
            assert alias_lookup.wait(2)
            assert pool.submit(registry.get_adapter, "second").result(timeout=2) is not None
        finally:
            release.set()
        assert first.result() is alias.result() is not None
    assert calls == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_live_configuration_controls_cold_and_cached_aliases(asynchronous: bool) -> None:
    """Disabling a live provider invalidates its adapter before returning a cache hit."""
    enabled: bool | None = False
    created: list[object] = []

    def build(key: str, spec: object) -> object:
        created.append(object())
        return created[-1]

    registry: ProviderRegistryBase[object] = ProviderRegistryBase(
        aliases={"alias": "provider"},
        adapter_materializer=build,
        provider_enabled_callback=lambda key: enabled if key == "provider" else None,
    )
    registry.register_adapter("provider", object)

    async def get(key: str) -> object | None:
        if asynchronous:
            return await registry.get_adapter_async(key)
        return registry.get_adapter(key)

    assert await get("alias") is None
    assert not created
    enabled = True
    first = await get("provider")
    assert first is not None
    enabled = None
    assert await get("alias") is first
    enabled = False
    assert await get("alias") is None
    assert created == [first]
    enabled = True
    second = await get("provider")
    assert second is not None and second is not first
    registry.disable_provider("provider")
    assert await get("alias") is None
    assert created == [first, second]


@pytest.mark.asyncio
async def test_async_provider_disabled_during_materialization_is_discarded() -> None:
    """An adapter that became disabled during initialization cannot be published."""
    enabled = True
    adapter = object()
    discarded: list[object] = []

    async def build(key: str, spec: object) -> object:
        nonlocal enabled
        enabled = False
        return adapter

    async def dispose(key: str, value: object) -> None:
        discarded.append(value)

    registry: ProviderRegistryBase[object] = ProviderRegistryBase(
        adapter_materializer_async=build,
        adapter_disposer_async=dispose,
        provider_enabled_callback=lambda _: enabled,
    )
    registry.register_adapter("provider", object)
    assert await registry.get_adapter_async("provider") is None
    assert discarded == [adapter]
