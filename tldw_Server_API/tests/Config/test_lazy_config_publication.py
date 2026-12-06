"""Cold configuration readers, cache invalidation and runtime overrides."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core import config

pytestmark = pytest.mark.unit


@pytest.fixture(params=["settings", "loaded_config_data"])
def pending_read(request, monkeypatch):
    """Suspend one cold reader while the main thread reads or invalidates the proxy."""
    entered = threading.Event()
    resume = threading.Event()
    main_thread = threading.current_thread()

    def loader():
        if threading.current_thread() is main_thread or resume.is_set():
            return {"value": "current", "default_api": "current"}
        entered.set()
        assert resume.wait(5)
        return {"value": "older", "default_api": "older"}

    name = request.param
    target = "load_settings" if name == "settings" else "load_and_log_configs"
    monkeypatch.setattr(config, target, loader)
    proxy = getattr(config, name)
    config.clear_config_cache()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            read = executor.submit(proxy.get, "value")
            try:
                assert entered.wait(5)
                yield proxy, read, resume
            finally:
                resume.set()
    finally:
        config.clear_config_cache()


def test_late_cold_reader_observes_published_override(pending_read):
    proxy, read, resume = pending_read
    assert proxy["value"] == "current"
    proxy["value"] = "override"
    resume.set()
    assert read.result(timeout=5) == proxy["value"] == "override"
    if proxy is config.loaded_config_data:
        assert config.default_api_endpoint == "current"


@pytest.mark.parametrize("invalidate", [config.clear_config_cache, config.refresh_config_cache])
def test_invalidation_during_cold_load_discards_stale_publication(pending_read, invalidate):
    proxy, read, resume = pending_read
    invalidate()
    resume.set()
    assert read.result(timeout=5) == proxy["value"] == "current"
    if proxy is config.loaded_config_data:
        assert config.default_api_endpoint == "current"


def test_operation_keeps_its_mapping_across_clear(monkeypatch):
    proxy = config.settings
    monkeypatch.setattr(config, "load_settings", lambda: {"value": "before clear"})
    config.clear_config_cache()
    ensure = config.LazySettings._ensure

    def invalidate_after_materialization(self):
        data = ensure(self)
        config.clear_config_cache()
        return data

    monkeypatch.setattr(config.LazySettings, "_ensure", invalidate_after_materialization)
    assert proxy.value == "before clear"
    assert proxy["value"] == "before clear"


def test_loader_failure_retries_and_preserves_mutable_attribute_access():
    def fail():
        raise ValueError("configuration unavailable")

    proxy = config.LazySettings(fail)
    with pytest.raises(ValueError, match="configuration unavailable"):
        proxy.get("key")
    proxy._loader = lambda: {"key": "initial"}
    proxy.key = "override"
    proxy.update(another=2)
    assert "key" in proxy and "key" in dir(proxy)
    assert tuple(proxy.keys()) == tuple(iter(proxy)) == ("key", "another")
    assert tuple(proxy.values()) == ("override", 2)
    assert dict(proxy.items()) == {"key": "override", "another": 2}
    assert proxy.pop("another") == 2
    del proxy.key
    assert len(proxy) == 0
    proxy["other"] = 3
    del proxy["other"]
    proxy.clear()
    with pytest.raises(AttributeError):
        _ = proxy.missing


def test_loader_can_reenter_another_proxy_and_refresh():
    inner = config.LazySettings(lambda: {"value": 1})

    def loader():
        config.refresh_config_cache()
        return {"value": inner.value}

    assert config.LazyConfigData(loader)["value"] == 1


@pytest.fixture
def cold_settings():
    config.clear_config_cache()
    try:
        yield config.settings
    finally:
        config.clear_config_cache()


@pytest.mark.parametrize("operation", ["item", "attribute", "update"])
def test_cold_write_overlapping_refresh_preserves_override(monkeypatch, cold_settings, operation):
    entered = threading.Event()
    resume = threading.Event()

    def loader():
        if not entered.is_set():
            entered.set()
            assert resume.wait(5)
            return {"value": "stale"}
        return {"value": "fresh"}

    monkeypatch.setattr(config, "load_settings", loader)
    proxy = cold_settings

    def write():
        if operation == "item":
            proxy["override"] = 1
        elif operation == "attribute":
            proxy.override = 1
        else:
            proxy.update(override=1)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(write)
        try:
            assert entered.wait(5)
            config.refresh_config_cache()
        finally:
            resume.set()
        pending.result(timeout=5)
    assert dict(proxy) == {"value": "fresh", "override": 1}


def test_cold_write_can_publish_when_its_loader_refreshes(monkeypatch, cold_settings):
    loads = []

    def loader():
        loads.append(1)
        if len(loads) > 2:
            pytest.fail("writer repeatedly invalidated its own load")
        config.refresh_config_cache()
        return {"value": "fresh"}

    monkeypatch.setattr(config, "load_settings", loader)
    cold_settings.override = 1
    assert dict(cold_settings) == {"value": "fresh", "override": 1}


def test_cold_read_waits_for_in_flight_cache_clear(monkeypatch, cold_settings):
    cleared = threading.Event()
    in_clear = threading.Event()
    release_clear = threading.Event()
    orig_clear = config.load_comprehensive_config.cache_clear

    class _ClearProxy:
        def cache_clear(self):
            in_clear.set()
            assert release_clear.wait(5)
            orig_clear()
            cleared.set()

    monkeypatch.setattr(config, "load_comprehensive_config", _ClearProxy())
    monkeypatch.setattr(
        config,
        "load_settings",
        lambda: {"value": "fresh" if cleared.is_set() else "stale"},
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        clearing = executor.submit(config.clear_config_cache)
        try:
            assert in_clear.wait(5)
            reading = executor.submit(lambda: cold_settings["value"])
            # Give the cold reader a brief window to attempt loading before cache_clear completes.
            assert not reading.done()
        finally:
            release_clear.set()
        clearing.result(timeout=5)
        assert reading.result(timeout=5) == "fresh"
    assert dict(cold_settings) == {"value": "fresh"}
