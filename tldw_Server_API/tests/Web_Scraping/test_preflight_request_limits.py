"""Exercise preflight dispatch with in-memory browser and process fakes."""

import asyncio
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Web_Scraping.browser_transport import decide_browser_transport
from tldw_Server_API.app.core.Web_Scraping.crawl.models import CrawlLimits
from tldw_Server_API.app.core.Web_Scraping.orchestration.crawl_context import CrawlContext
from tldw_Server_API.app.core.Web_Scraping.preflight import (
    BrowserProbeOptions,
    PreflightLimits,
    PreflightRuntimeControls,
    ProbeBudgetExhausted,
    ProbeUnavailable,
)
from tldw_Server_API.app.core.Web_Scraping.preflight.adapters.browser import GuardedPlaywrightBrowserProbe
from tldw_Server_API.app.core.Web_Scraping.preflight.adapters.external_tools import GuardedExternalToolProbe
from tldw_Server_API.app.core.Web_Scraping.runtime import RuntimeRequestContext
from tldw_Server_API.app.core.Web_Scraping.runtime.policy import ProbeEgressDecision
from tldw_Server_API.tests.Web_Scraping.preflight_fakes import (
    FakeBrowserRequest,
    FakeBrowserRoute,
    FakeExternalProcess,
    FakePlaywrightLauncher,
    FakeProbeEgressGuard,
    FakeProcessFactory,
    FakeWebSocketRoute,
    FakeWhich,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def _worker(controls, guard):
    launcher = FakePlaywrightLauncher()
    probe = GuardedPlaywrightBrowserProbe(
        controls=controls,
        egress_guard=guard,
        launcher=launcher,
        capability_check=lambda: True,
        transport_decision=lambda: decide_browser_transport(
            configured_mode="auto", auth_mode="single_user", outbound_policy_mode="compat"
        ),
    )
    return probe, launcher.browser


async def _fetch(browser, name, kind, *, redirect=False):
    """Drive the real browser-scope Fetch callback, including redirects invisible to context routes."""
    url = f"https://example.test/{name}"
    if not redirect:
        route = await browser.contexts[0].dispatch_http(url, kind.lower())
        assert route.continue_calls == 1
    cdp = browser.cdp
    cdp.handlers["Fetch.requestPaused"]({"requestId": name, "request": {"url": url}, "resourceType": kind})

    async def wait_for_action():
        while True:
            for action, params in cdp.commands:
                if params and params.get("requestId") == name:
                    return action
            await asyncio.sleep(0)

    return await asyncio.wait_for(wait_for_action(), timeout=2)


async def test_native_dispatch_counts_redirects_frames_reload_and_blocked_destinations():
    controls = PreflightRuntimeControls(RuntimeRequestContext(), limits=PreflightLimits(requests=3, browsers=1))
    guard = FakeProbeEgressGuard([True, False, True, True, False, True, True])
    probe, browser = _worker(controls, guard)
    async with probe.open_page(BrowserProbeOptions()):
        assert await _fetch(browser, "initial", "Document") == "Fetch.continueRequest"
        assert await _fetch(browser, "blocked", "Document", redirect=True) == "Fetch.failRequest"
        assert await _fetch(browser, "redirect", "Document", redirect=True) == "Fetch.continueRequest"
        assert await _fetch(browser, "iframe", "Document") == "Fetch.continueRequest"
        assert await _fetch(browser, "blocked-script", "Script") == "Fetch.failRequest"
        assert await _fetch(browser, "reload", "Document") == "Fetch.failRequest"
        assert await _fetch(browser, "image", "Image") == "Fetch.failRequest"
    assert controls.consumed.requests == 3
    assert controls.consumed.browsers == 1
    assert len(guard.urls) == 7
    assert browser.cdp.detached


@pytest.mark.parametrize("limit", [0, 3, 10])
async def test_concurrent_browsers_share_http_and_socket_admission(limit):
    controls = PreflightRuntimeControls(RuntimeRequestContext(), limits=PreflightLimits(requests=limit, browsers=2))
    workers = [_worker(controls, FakeProbeEgressGuard([True] * 8)) for _ in range(3)]
    async with workers[0][0].open_page(BrowserProbeOptions()), workers[1][0].open_page(BrowserProbeOptions()):
        with pytest.raises(ProbeBudgetExhausted):
            async with workers[2][0].open_page(BrowserProbeOptions()):
                pytest.fail("third worker must not start")
        assert not workers[2][1].contexts
        http = [_fetch(browser, str(i), "Script") for _, browser in workers[:2] for i in range(4)]
        sockets = [
            browser.contexts[0].dispatch_websocket("wss://example.test/stream")
            for _, browser in workers[:2]
            for _ in range(4)
        ]
        results = await asyncio.gather(*http, *sockets)
        actions = Counter(results[: len(http)])
        opened = sum(route.connect_calls for route in results[len(http) :])
        closed = sum(len(route.close_calls) for route in results[len(http) :])
        assert actions["Fetch.continueRequest"] + opened == limit
        assert actions["Fetch.failRequest"] + closed == 16 - limit
        assert controls.consumed.requests == limit
        assert controls.consumed.browsers == 2


async def test_browser_debits_local_and_parent_requests_only_for_permitted_routes():
    parent = CrawlContext(CrawlLimits(network_requests=3), clock=time.monotonic)
    controls = PreflightRuntimeControls(RuntimeRequestContext(), limits=PreflightLimits(requests=2), parent=parent)
    worker, _ = _worker(controls, FakeProbeEgressGuard([True, False, True, True]))
    document = FakeBrowserRoute(FakeBrowserRequest("https://example.test/"), [])
    await worker._http_handler(BrowserProbeOptions())(document)
    assert document.continue_calls == 1
    sockets = [FakeWebSocketRoute(f"wss://example.test/{n}", []) for n in range(3)]
    for socket in sockets:
        await worker._websocket_handler()(socket)
    assert [socket.connect_calls for socket in sockets] == [0, 1, 0]
    assert parent.snapshot().network_requests == controls.consumed.requests == 2


@pytest.mark.parametrize("cancel", [True, False])
async def test_cancelled_or_retired_worker_never_connects_after_policy_wait(cancel):
    controls = PreflightRuntimeControls(RuntimeRequestContext(), limits=PreflightLimits(requests=1))
    started, resume = asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        started.set()
        await resume.wait()
        return ProbeEgressDecision(True, "allowed")

    worker, browser = _worker(controls, SimpleNamespace(decide=delayed))
    async with worker.open_page(BrowserProbeOptions()):
        route = asyncio.create_task(browser.contexts[0].dispatch_websocket("wss://example.test/stream"))
        await asyncio.wait_for(started.wait(), timeout=2)
        if cancel:
            route.cancel()
            with pytest.raises(asyncio.CancelledError):
                await route
    resume.set()
    if not cancel:
        assert (await route).connect_calls == 0
    assert controls.consumed.requests == 0


@pytest.mark.parametrize("enabled", [None, True])
async def test_native_tool_unsupported_before_lookup_even_with_opt_in(enabled):
    controls = PreflightRuntimeControls(RuntimeRequestContext())
    which = FakeWhich(None)
    probe = GuardedExternalToolProbe(controls=controls, egress_guard=FakeProbeEgressGuard([]), which=which)
    with pytest.raises(ProbeUnavailable):
        await probe.run_waf("https://example.test", find_all=False, enabled=enabled)
    assert which.calls == []
    assert controls.consumed.active_probes == 0


@pytest.mark.parametrize("limit", [0, 2])
async def test_tool_without_per_request_controls_cannot_use_a_finite_budget(limit):
    controls = PreflightRuntimeControls(RuntimeRequestContext(), limits=PreflightLimits(requests=limit))
    factory = FakeProcessFactory([FakeExternalProcess()])
    probe = GuardedExternalToolProbe(
        controls=controls, egress_guard=FakeProbeEgressGuard([True]), which=FakeWhich("dummy"), process_factory=factory
    )
    with pytest.raises(ProbeUnavailable):
        await probe.run_waf("https://example.test", find_all=False, enabled=True)
    assert not factory.calls
    assert controls.consumed.active_probes == 0
