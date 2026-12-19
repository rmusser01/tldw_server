"""Ownership of scraper startup, cancellation, fallback and shutdown."""

import asyncio
import atexit
import gc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from playwright.async_api import Error as PlaywrightError

from tldw_Server_API.app.core.Watchlists import fetchers
from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as web
from tldw_Server_API.app.services import enhanced_web_scraping_service as service

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Keep acquisition local while using real queues and content snapshots."""
    monkeypatch.setattr(web, "get_database_dir", lambda: tmp_path)
    monkeypatch.setattr(web, "resolve_browser_transport_decision", lambda *a, **kw: SimpleNamespace(allowed=True))
    browser = SimpleNamespace(close=AsyncMock())
    launch = AsyncMock(return_value=browser)
    driver = SimpleNamespace(stop=AsyncMock(), chromium=SimpleNamespace(launch=launch))
    manager = SimpleNamespace(start=AsyncMock(return_value=driver))
    monkeypatch.setattr(web, "async_playwright", lambda: manager)
    return SimpleNamespace(manager=manager, driver=driver, browser=browser, launch=launch)


@pytest.mark.parametrize("through_service", [True, False])
async def test_concurrent_initialization_owns_one_browser(through_service, runtime):
    entered, release = asyncio.Event(), asyncio.Event()

    async def launch(**_):
        entered.set()
        await release.wait()
        return runtime.browser

    runtime.launch.side_effect = launch
    owner = service.WebScrapingService() if through_service else web.EnhancedWebScraper({})
    start = owner.initialize if through_service else owner.start
    stop = owner.shutdown if through_service else owner.stop
    first = asyncio.create_task(start())
    await asyncio.wait_for(entered.wait(), timeout=3)
    second = asyncio.create_task(start())
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)
    await asyncio.gather(stop(), stop())
    runtime.manager.start.assert_awaited_once()
    runtime.browser.close.assert_awaited_once()
    runtime.driver.stop.assert_awaited_once()


@pytest.mark.parametrize("error", [RuntimeError, ImportError, PlaywrightError])
async def test_failed_browser_launch_releases_driver_and_keeps_http_queue(runtime, error):
    runtime.launch.side_effect = error("browser unavailable")
    scraper = web.EnhancedWebScraper({})
    await scraper.start()
    try:
        runtime.driver.stop.assert_awaited_once()
        assert scraper._browser is None and scraper._playwright is None
        assert scraper.job_queue.get_status()["state"] == "running"
    finally:
        await scraper.stop()
    runtime.driver.stop.assert_awaited_once()


async def test_driver_unavailable_still_allows_http(runtime):
    runtime.manager.start.side_effect = PlaywrightError("driver unavailable")
    scraper = web.EnhancedWebScraper({})
    await scraper.start()
    try:
        assert scraper.job_queue.get_status()["state"] == "running"
        runtime.launch.assert_not_awaited()
    finally:
        await scraper.stop()


@pytest.mark.parametrize("stage", ["queue", "decision", "launch"])
async def test_start_failure_drains_queue_and_releases_acquired_driver(monkeypatch, runtime, stage):
    scraper = web.EnhancedWebScraper({})
    if stage == "queue":
        start = scraper.job_queue.start

        async def fail_after_start():
            await start()
            raise RuntimeError("startup interrupted")

        monkeypatch.setattr(scraper.job_queue, "start", fail_after_start)
    elif stage == "decision":

        def fail(*args, **kwargs):
            raise RuntimeError("policy unavailable")

        monkeypatch.setattr(web, "resolve_browser_transport_decision", fail)
    else:
        runtime.launch.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError if stage == "launch" else RuntimeError):
        await scraper.start()
    assert scraper.job_queue.get_status()["state"] == "stopped"
    assert runtime.driver.stop.await_count == int(stage == "launch")
    assert scraper._browser is None and scraper._playwright is None


async def test_driver_is_released_even_when_browser_close_fails(runtime):
    scraper = web.EnhancedWebScraper({})
    await scraper.start()
    runtime.browser.close.side_effect = RuntimeError("close failed")
    with pytest.raises(RuntimeError, match="close failed"):
        await scraper.stop()
    runtime.driver.stop.assert_awaited_once()
    await scraper.stop()
    runtime.browser.close.assert_awaited_once()


async def test_cancelled_stop_waiter_cannot_interrupt_owner_cleanup(runtime):
    entered, release = asyncio.Event(), asyncio.Event()

    async def close():
        entered.set()
        await release.wait()

    runtime.browser.close.side_effect = close
    scraper = web.EnhancedWebScraper({})
    await scraper.start()
    waiter = asyncio.create_task(scraper.stop())
    await asyncio.wait_for(entered.wait(), timeout=3)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    await scraper.stop()
    runtime.browser.close.assert_awaited_once()
    runtime.driver.stop.assert_awaited_once()


async def test_restart_never_holds_scrapers_at_exit_or_reopens_retired_queue(monkeypatch, runtime):
    callbacks = []
    monkeypatch.setattr(atexit, "register", callbacks.append)
    scraper = web.EnhancedWebScraper({})
    ref = weakref.ref(scraper)
    for _ in range(3):
        await scraper.start()
        assert scraper.job_queue.get_status()["state"] == "running"
        await scraper.stop()
        assert scraper.job_queue.get_status()["state"] == "stopped"
    del scraper
    gc.collect()
    assert ref() is None
    assert not callbacks


async def test_stopping_older_instance_preserves_newer_hashes(runtime):
    older = web.EnhancedWebScraper({})
    await older.start()
    newer = web.ContentDeduplicator()
    newer.add_content("https://example.org", "latest", "Latest")
    await older.stop()
    assert web.ContentDeduplicator()._hashes == newer._hashes


@pytest.mark.parametrize("cancel", [False, True])
async def test_watchlist_sitemap_always_drains_short_lived_queue(monkeypatch, runtime, cancel):
    instances = []
    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr(fetchers, "_check_url_allowed_for_tenant", lambda *_: True)

    async def scrape(self, url, **kwargs):
        await self.job_queue.start()
        instances.append(self)
        if cancel:
            raise asyncio.CancelledError
        return [{"url": "https://example.org/page"}]

    monkeypatch.setattr(web.EnhancedWebScraper, "scrape_sitemap", scrape)
    request = fetchers.fetch_site_top_links("https://example.org/sitemap.xml", method="sitemap")
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await request
    else:
        assert await request == ["https://example.org/page"]
    assert instances[0].job_queue.get_status()["state"] == "stopped"
    runtime.manager.start.assert_not_awaited()


async def test_late_driver_acquisition_after_cancellation_is_released(runtime):
    entered, release = asyncio.Event(), asyncio.Event()

    async def acquire():
        entered.set()
        await release.wait()
        return runtime.driver

    runtime.manager.start.side_effect = acquire
    scraper = web.EnhancedWebScraper({})
    startup = asyncio.create_task(scraper.start())
    await asyncio.wait_for(entered.wait(), timeout=3)
    startup.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await startup
    runtime.driver.stop.assert_awaited_once()
    runtime.launch.assert_not_awaited()
    assert scraper.job_queue.get_status()["state"] == "stopped"


async def test_queue_stop_error_does_not_discard_browser_cleanup(monkeypatch, runtime):
    scraper = web.EnhancedWebScraper({})
    await scraper.start()
    stop = scraper.job_queue.stop

    async def fail_after_stop():
        await stop()
        raise RuntimeError("queue stop failed")

    monkeypatch.setattr(scraper.job_queue, "stop", fail_after_stop)
    with pytest.raises(RuntimeError, match="queue stop failed"):
        await scraper.stop()
    runtime.driver.stop.assert_awaited_once()
    runtime.browser.close.assert_awaited_once()


async def test_failed_driver_stop_retains_owner_until_retry(runtime):
    scraper = web.EnhancedWebScraper({})
    await scraper.start()
    runtime.driver.stop.side_effect = [RuntimeError("driver stop failed"), None]
    with pytest.raises(RuntimeError, match="driver stop failed"):
        await scraper.stop()
    await scraper.stop()
    runtime.browser.close.assert_awaited_once()
    assert runtime.driver.stop.await_count == 2
    assert scraper._playwright is None
