"""Operation-scoped robots contracts using in-memory transports."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Web_Scraping import filters, outbound_policy, robots
from tldw_Server_API.app.core.Web_Scraping.preflight import runner
from tldw_Server_API.app.core.Web_Scraping.preflight.analyzers.robots_checker import _check_robots_txt
from tldw_Server_API.tests.Web_Scraping.test_phase5_default_batch import BASE
from tldw_Server_API.tests.Web_Scraping.test_phase5_default_batch import batch as batch

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]

RULES = "User-agent: SpecialBot\nDisallow: /private\nUser-agent: *\nCrawl-delay: 2.5\nDisallow: /blocked"
OK = {"status": 200, "text": RULES}


@pytest.mark.parametrize("enforce", [True, False])
async def test_concurrent_batch_preflight_fetches_once_per_operation(batch, monkeypatch, enforce):
    batch.scraper.config.update(web_scraper_respect_robots=enforce, web_scraper_preflight_analyzers=True)
    from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import ScrapingJobQueue

    batch.scraper.job_queue = ScrapingJobQueue(max_concurrent=4, parent_scraper=batch.scraper)
    batch.unique = True
    observations = []

    async def analyze(target, options, context):
        observations.append(await _check_robots_txt(target.url, context))
        return {"results": {}, "recommendations": [], "score": 0}

    monkeypatch.setattr(runner, "gather_analysis_with_context", analyze)

    def serve(url, kwargs):
        if url.endswith("/robots.txt"):
            batch.body = RULES
        else:
            batch.body = article

    article = batch.body
    batch.before_send = serve
    try:
        for n in range(2):
            urls = [BASE + f"{n}/{i}" for i in range(4)]
            report = await batch.scraper._batch_report(urls, method="beautifulsoup")
            assert len(report.articles) == len(urls)
            assert len(observations) == (n + 1) * len(urls)
            assert len([url for url, _ in batch.calls if url.endswith("/robots.txt")]) == n + 1
            assert batch.contexts[n].snapshot().network_requests == 1 + len(urls)
            # The fake transport labels all documents as HTML, including robots.
            assert observations[-1] == {"status": "not_found"}
    finally:
        await batch.scraper.stop()


async def test_normalized_origins_are_independent_and_never_include_userinfo():
    fetch = AsyncMock(return_value=OK)
    gate = filters.RobotsFilter("SpecialBot", fetch_robots=fetch)
    for origin in (
        "https://user:pass@ExAmPle.org:443",
        "https://example.org",
        "http://example.org",
        "http://example.org:80",
        "https://example.org:9443",
        "https://[2001:db8::1]:443",
    ):
        await gate.check(origin + "/page", skip_egress_check=True)
    assert [args.args[0] for args in fetch.await_args_list] == [
        "https://example.org/robots.txt",
        "http://example.org/robots.txt",
        "https://example.org:9443/robots.txt",
        "https://[2001:db8::1]/robots.txt",
    ]


async def test_single_flight_rechecks_paths_and_agents_and_recovers_from_cancel():
    entered = asyncio.Event()
    calls = 0

    async def transport(url):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await asyncio.Event().wait()
        return OK

    gate = filters.RobotsFilter("SpecialBot", fetch_robots=transport)

    async def admit(path):
        return await gate.allowed("https://example.org/" + path, skip_egress_check=True)

    owner = asyncio.create_task(admit("abandoned"))
    await entered.wait()
    waiting = asyncio.gather(*(admit(p) for p in ["private", "public"] * 8))
    await asyncio.sleep(0)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert await asyncio.wait_for(waiting, 2) == [False, True] * 8
    gate.user_agent = "Visitor"
    assert await admit("private") and not await admit("blocked")
    assert calls == 2
    assert len(gate._locks) == 0


async def test_expiry_capacity_and_short_failure_lifetime(monkeypatch):
    now = SimpleNamespace(seconds=100)
    monkeypatch.setattr(robots, "time", SimpleNamespace(monotonic=lambda: now.seconds, time=lambda: now.seconds))
    fetch = AsyncMock(side_effect=[TimeoutError(), OK, OK, OK, OK, OK])
    gate = filters.RobotsFilter("SpecialBot", ttl_seconds=60, fetch_robots=fetch, max_entries=2)

    async def allowed(host):
        return await gate.allowed(f"https://{host}/private", skip_egress_check=True)

    assert await allowed("one.org")
    assert await allowed("one.org")
    assert fetch.await_count == 1
    now.seconds += 5
    assert not await allowed("one.org")
    await allowed("two.org")
    await allowed("one.org")
    await allowed("three.org")
    assert len(gate._cache) == 2
    await allowed("two.org")
    assert fetch.await_count == 5
    now.seconds += 60
    await allowed("two.org")
    assert fetch.await_count == 6
    assert len(gate._cache) == 1 and not gate._locks


async def test_policy_changes_and_egress_rechecks(monkeypatch):
    monkeypatch.delenv("WEB_OUTBOUND_POLICY_MODE", raising=False)
    checks = []

    def evaluate(url):
        checks.append(url)
        return SimpleNamespace(allowed=not url.endswith("/deny"), reason="egress_denied")

    monkeypatch.setattr(outbound_policy, "evaluate_url_policy", evaluate)
    fetch = AsyncMock(side_effect=[{"status": 503, "text": "unavailable"}, TimeoutError(), OK])
    gate = filters.RobotsFilter("SpecialBot", fetch_robots=fetch)

    async def check(mode, path):
        return await outbound_policy.decide_web_outbound_policy(
            "https://example.org/" + path,
            respect_robots=True,
            user_agent="SpecialBot",
            source="test",
            stage="test",
            config={"web_scraper": {"web_outbound_policy_mode": mode}},
            robots_filter=gate,
        )

    assert (await check("compat", "open")).allowed
    assert not (await check("strict", "private")).allowed
    assert not (await check("compat", "deny")).allowed
    assert len(checks) == 3 and fetch.await_count == 2
    gate.credential_free = True
    assert not (await check("strict", "private")).allowed
    assert fetch.await_count == 3


async def test_preflight_uses_only_live_admission_in_matching_scope(monkeypatch):
    from tldw_Server_API.app.core.Security.egress import public_url_policy_scope
    from tldw_Server_API.app.core.Web_Scraping.preflight.probes import ProbeHttpResponse

    now = SimpleNamespace(seconds=0)
    monkeypatch.setattr(robots, "time", SimpleNamespace(monotonic=lambda: now.seconds))
    url = "https://example.org/article"
    request = AsyncMock(return_value=ProbeHttpResponse(url=url, status=404))
    context = SimpleNamespace(http=SimpleNamespace(get=request))
    with robots.robots_page():
        gate = filters.RobotsFilter("Visitor", ttl_seconds=10, fetch_robots=AsyncMock(return_value=OK))
        assert await gate.allowed(url, skip_egress_check=True)
        assert (await _check_robots_txt(url, context))["crawl_delay"] == 2.5
        request.assert_not_awaited()
        with robots.robots_page():
            assert await _check_robots_txt(url, context) == {"status": "not_found"}
        with public_url_policy_scope():
            assert await _check_robots_txt(url, context) == {"status": "not_found"}
        assert (await _check_robots_txt(url, context))["crawl_delay"] == 2.5
        now.seconds += 10
        assert await _check_robots_txt(url, context) == {"status": "not_found"}
    assert robots.current_robots_page.get() is None
    assert request.await_count == 3


async def test_cancelled_waiter_cannot_replace_an_active_lock():
    entered, release = asyncio.Event(), asyncio.Event()

    async def transport(url):
        entered.set()
        await release.wait()
        return OK

    fetch = AsyncMock(side_effect=transport)
    gate = filters.RobotsFilter("Visitor", fetch_robots=fetch)

    async def check():
        return await gate.allowed("https://example.org/page", skip_egress_check=True)

    owner = asyncio.create_task(check())
    await asyncio.wait_for(entered.wait(), 1)
    waiter = asyncio.create_task(check())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    follower = asyncio.create_task(check())
    await asyncio.sleep(0)
    release.set()
    assert await asyncio.gather(owner, follower) == [True, True]
    assert fetch.await_count == 1
    assert not gate._locks


async def test_different_resolution_requires_fresh_rules(monkeypatch):
    addresses = iter([("192.0.2.1", "192.0.2.2"), ("192.0.2.2", "192.0.2.1"), ("192.0.2.3",)])
    monkeypatch.setattr(
        outbound_policy, "evaluate_url_policy", lambda url: SimpleNamespace(allowed=True, resolved_ips=next(addresses))
    )
    fetch = AsyncMock(side_effect=[OK, {"status": 200, "text": "User-agent: *\nDisallow: /"}])
    gate = filters.RobotsFilter("Visitor", fetch_robots=fetch)

    async def check():
        return (
            await outbound_policy.decide_web_outbound_policy(
                "https://example.org/other",
                respect_robots=True,
                user_agent="Visitor",
                source="test",
                stage="test",
                robots_filter=gate,
            )
        ).allowed

    assert [await check() for _ in range(3)] == [True, True, False]
    assert fetch.await_count == 2


async def test_reused_filter_applies_each_requested_agent(monkeypatch):
    monkeypatch.setattr(outbound_policy, "evaluate_url_policy", lambda _: SimpleNamespace(allowed=True))
    fetch = AsyncMock(return_value=OK)
    gate = filters.RobotsFilter("Visitor", fetch_robots=fetch)

    async def admit(agent):
        return (
            await outbound_policy.decide_web_outbound_policy(
                "https://example.org/private",
                respect_robots=True,
                user_agent=agent,
                source="test",
                stage="test",
                robots_filter=gate,
            )
        ).allowed

    assert await asyncio.gather(admit("Visitor"), admit("SpecialBot"), admit("Visitor")) == [True, False, True]
    assert gate.user_agent == "Visitor" and fetch.await_count == 1
