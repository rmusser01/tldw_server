"""Scraper admission and candidate policy use synthetic DNS and no network."""

import asyncio
import socket
import threading
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Security import egress
from tldw_Server_API.app.core.Web_Scraping import outbound_policy
from tldw_Server_API.app.core.Web_Scraping.contracts.requests import CrawlRequest
from tldw_Server_API.app.core.Web_Scraping.crawl.models import CrawlHooks, CrawlLimits, FrontierEntry
from tldw_Server_API.app.core.Web_Scraping.crawl.profiles import resolve_crawl_plan
from tldw_Server_API.app.core.Web_Scraping.filters import RobotsFilter
from tldw_Server_API.app.core.Web_Scraping.orchestration.crawl import ProfileTraversalPolicy
from tldw_Server_API.app.core.Web_Scraping.orchestration.crawl_context import CrawlContext
from tldw_Server_API.app.core.Web_Scraping.policy import DefaultWebOutboundPolicyChecker
from tldw_Server_API.app.core.Web_Scraping.preflight.facade import evaluate_target
from tldw_Server_API.app.core.Web_Scraping.preflight.target import PreflightTarget
from tldw_Server_API.app.core.Web_Scraping.runtime import RuntimeRequestContext
from tldw_Server_API.app.core.Web_Scraping.runtime.controls import PhysicalWork, physical_work

pytestmark = pytest.mark.unit
BASE = "https://news.example/"
IPV4 = "93.184.216.34"
IPV6 = "2606:4700:4700::1111"


@pytest.fixture(autouse=True)
def _enable_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(egress.BLOCK_PRIVATE_ENV, "true")
    monkeypatch.setenv(egress.GLOBAL_ALLOWLIST_ENV, "news.example")
    monkeypatch.setenv(egress.ALLOWLIST_ENV, "")
    monkeypatch.setenv(egress.DENYLIST_ENV, "")
    monkeypatch.setenv(egress.GLOBAL_DENYLIST_ENV, "")
    monkeypatch.setenv(egress.ALLOWED_PORTS_ENV, "443")
    monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "compat")


def _answers(v6: str = IPV6) -> list[tuple]:
    return [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (IPV4, 0)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (v6, 0, 0, 0)),
    ]


async def _target(url: str) -> PreflightTarget:
    return await evaluate_target(
        url,
        respect_robots=False,
        user_agent="TestBot",
        request_context=RuntimeRequestContext(source="enhanced_scrape", stage="pre_fetch"),
        config={},
        policy_checker=DefaultWebOutboundPolicyChecker(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["batch", "candidate", "robots"])
async def test_delayed_dns_allows_loop_heartbeat(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    loop = asyncio.get_running_loop()
    responsive = []

    def resolve(*args, **kwargs):
        # The resolver worker is already a separate thread. Prove that its
        # caller does not synchronously join it on the event loop.
        tick = threading.Event()
        loop.call_soon_threadsafe(tick.set)
        responsive.append(tick.wait(1))
        return _answers()

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    if stage == "batch":
        targets = await asyncio.gather(_target(BASE + "a"), _target(BASE + "b"))
        assert all(target.decision.allowed for target in targets)
    elif stage == "candidate":
        plan = resolve_crawl_plan(
            CrawlRequest(BASE),
            profile="enhanced_recursive",
            options={},
            supplied=frozenset(),
            config={},
            limits=CrawlLimits(),
        )
        policy = ProfileTraversalPolicy(
            plan,
            config={"web_scraper_respect_robots": False},
            headers={},
            fetch_document=AsyncMock(),
            hooks=CrawlHooks(),
            controls=CrawlContext(plan.limits, clock=loop.time),
        )
        result = await policy.evaluate(FrontierEntry(BASE + "article", BASE, 1, 0, 0), phase="discovery")
        assert result.allowed
    else:
        fetch = AsyncMock(return_value={"text": "User-agent: *\nAllow: /\n", "status": 200})
        assert (await RobotsFilter("TestBot", fetch_robots=fetch).check(BASE)).allowed
        fetch.assert_awaited_once()
    assert responsive == [True] * (2 if stage == "batch" else 1)


@pytest.mark.asyncio
async def test_admission_reuses_dual_stack_answer_for_robots_but_next_target_rechecks(monkeypatch):
    answers = iter([_answers(), _answers("::1")])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: next(answers))
    fetch = AsyncMock(return_value={"text": "User-agent: *\nAllow: /\n", "status": 200})
    robots = RobotsFilter("TestBot", fetch_robots=fetch)
    first = await outbound_policy.decide_web_outbound_policy(
        BASE, respect_robots=True, user_agent="TestBot", source="test", stage="pre_fetch", robots_filter=robots
    )
    assert first.allowed
    assert first.details == {"resolved_ips": (IPV4, IPV6)}
    fetch.assert_awaited_once()
    second = await _target(BASE)
    assert not second.decision.allowed
    assert second.decision.reason == "URL resolves to a private or reserved address"
    assert second.decision.details is None


@pytest.mark.asyncio
async def test_cancelled_policy_keeps_ownership_until_dns_evaluation_finishes(monkeypatch):
    owner = PhysicalWork()
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()

    def resolve(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        release.wait(2)
        return _answers()

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    token = physical_work.set(owner)
    try:
        admission = asyncio.create_task(_target(BASE))
    finally:
        physical_work.reset(token)
    try:
        await asyncio.wait_for(entered.wait(), 3)
        admission.cancel()
        with pytest.raises(asyncio.CancelledError):
            await admission
    finally:
        owner.finish()
        still_owned = not owner.drained.done()
        release.set()
        await asyncio.wait_for(owner.drained, 3)
    assert still_owned


@pytest.mark.asyncio
async def test_timeout_denies_before_robots_even_in_compat(monkeypatch):
    release = threading.Event()

    def delayed(*args, **kwargs):
        release.wait(5)
        return _answers()

    monkeypatch.setattr(socket, "getaddrinfo", delayed)
    fetch = AsyncMock()
    try:
        decision = await asyncio.wait_for(
            outbound_policy.decide_web_outbound_policy(
                BASE,
                respect_robots=True,
                user_agent="UA",
                source="test",
                stage="pre_fetch",
                robots_filter=RobotsFilter("TestBot", fetch_robots=fetch),
            ),
            4,
        )
    finally:
        release.set()
    assert not decision.allowed
    assert decision.reason == "Host could not be resolved"
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_public_scope_survives_offload_and_retains_exact_target_addresses(monkeypatch):
    monkeypatch.setenv(egress.BLOCK_PRIVATE_ENV, "false")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: _answers())
    with egress.public_url_policy_scope():
        target = await _target(BASE)
    assert target.decision.allowed
    assert target.decision.details == {"resolved_ips": (IPV4, IPV6)}
    assert not egress.public_url_policy_active()


def test_sync_policy_keeps_callers_thread(monkeypatch):
    calls = []

    def evaluate(url):
        calls.append((url, threading.get_ident()))
        return egress.URLPolicyResult(False, "Host in denylist")

    monkeypatch.setattr(outbound_policy, "evaluate_url_policy", evaluate)
    decision = outbound_policy.decide_web_outbound_policy_sync(
        BASE, respect_robots=False, source="test", stage="pre_fetch"
    )
    assert calls == [(BASE, threading.get_ident())]
    assert decision.reason == "Host in denylist"


@pytest.mark.asyncio
async def test_policy_timeout_includes_time_waiting_for_executor(monkeypatch):
    async def queued(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "to_thread", queued)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: _answers())
    result = await asyncio.wait_for(_target(BASE), 4)
    assert not result.decision.allowed
    assert result.decision.reason == "Host could not be resolved"


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_robots_parser_reuses_only_matching_admission_addresses(monkeypatch, standalone):
    # Independent admissions always resolve. Only a matching result can reuse
    # a previous robots document for this host.
    answers = iter([_answers(), _answers(), _answers("2606:4700:4700::1001")])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: next(answers))
    fetch = AsyncMock(
        side_effect=[
            {"text": "User-agent: *\nAllow: /\n", "status": 200},
            {"text": "User-agent: *\nDisallow: /\n", "status": 200},
        ]
    )
    robots = RobotsFilter("TestBot", fetch_robots=fetch)

    async def admit() -> bool:
        if standalone:
            return await robots.allowed(BASE)
        result = await outbound_policy.decide_web_outbound_policy(
            BASE, respect_robots=True, user_agent="TestBot", source="test", stage="pre_fetch", robots_filter=robots
        )
        return result.allowed

    assert await admit()
    assert await admit()
    assert not await admit()
    assert fetch.await_count == 2
