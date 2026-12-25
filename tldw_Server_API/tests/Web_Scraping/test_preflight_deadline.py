"""One budget for primary policy and analyzer work, including resource cleanup."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Web_Scraping.contracts import WebScrapingStatus
from tldw_Server_API.app.core.Web_Scraping.orchestration.article import _run_article
from tldw_Server_API.app.core.Web_Scraping.preflight import (
    BrowserProbeOptions,
    PreflightExecutionContext,
    PreflightOptions,
    facade,
    runner,
)
from tldw_Server_API.tests.Web_Scraping.preflight_fakes import (
    FakeClock,
    FakeExternalProcess,
    FakePlaywrightLauncher,
    FakeProbeEgressGuard,
    FakeProcessFactory,
)
from tldw_Server_API.tests.Web_Scraping.test_phase3_enhanced_preflight_facade import install_enhanced_defaults
from tldw_Server_API.tests.Web_Scraping.test_phase3_preflight_browser import _probe as browser_probe
from tldw_Server_API.tests.Web_Scraping.test_phase3_preflight_external_tools import _probe as tool_probe
from tldw_Server_API.tests.Web_Scraping.test_phase4_article_orchestration import URL, _allowed_target, _harness

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("enhanced", [False, True])
@pytest.mark.parametrize("delay", [0.25, 1.0])
async def test_policy_and_analyzers_share_one_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch, enhanced: bool, delay: float
) -> None:
    clock = FakeClock(10.0)
    monkeypatch.setattr(facade, "monotonic", clock)
    settings = {"web_scraper_preflight_analyzers": True, "web_scraper_preflight_timeout_s": 1.0}

    async def decide(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(0)
        clock.advance(delay)
        return _allowed_target().decision

    checker = AsyncMock()
    checker.decide.side_effect = decide
    if enhanced:
        scraper = install_enhanced_defaults(monkeypatch)
        scraper.scraper.config.update(settings)
        monkeypatch.setattr(scraper.enhanced, "_ENHANCED_POLICY_CHECKER", checker)
        scraper.evaluate_target.side_effect = facade.evaluate_target
        scraper.build_context.side_effect = facade.build_execution_context
        result = await scraper.scraper.scrape_article(URL)
        run = scraper.run_preflight
        fetched = scraper.trafilatura.await_count
    else:
        article = _harness(config={"web_scraper": settings})
        dependencies = replace(
            article.dependencies,
            policy_checker=checker,
            evaluate_target=facade.evaluate_target,
            build_preflight_context=facade.build_execution_context,
        )
        result = await _run_article(URL, None, True, dependencies=dependencies)
        run = article.run_preflight
        fetched = len(article.fetch.requests)

    checker.decide.assert_awaited_once()
    if delay == 1.0:
        run.assert_not_awaited()
        assert fetched == 0
        assert not result["extraction_successful"]
    else:
        run.assert_awaited_once()
        context = run.await_args.args[2]
        assert context.controls.deadline == 11.0
        assert context.controls.remaining_seconds() == 0.75
        assert fetched == 1


async def test_timeout_interrupts_pending_primary_policy() -> None:
    stopped = asyncio.Event()

    async def blocked(*_args: Any, **_kwargs: Any) -> Any:
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    settings = {"web_scraper_preflight_analyzers": True, "web_scraper_preflight_timeout_s": 0.02}
    article = _harness(config={"web_scraper": settings})
    checker = AsyncMock()
    checker.decide.side_effect = blocked
    dependencies = replace(article.dependencies, evaluate_target=facade.evaluate_target, policy_checker=checker)
    result = await asyncio.wait_for(_run_article(URL, None, True, dependencies=dependencies), timeout=2)
    assert stopped.is_set()
    assert result["error"] == "policy_error"
    article.run_preflight.assert_not_awaited()
    assert not article.fetch.requests


@pytest.mark.parametrize("cancel", [False, True])
async def test_concurrent_runs_drain_owned_browser_and_process_before_return(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """Use the actual adapter teardown paths and count outstanding resources."""
    slots = asyncio.BoundedSemaphore(2)
    processes = [FakeExternalProcess(block_communicate=True) for _ in range(2)]
    launchers = [FakePlaywrightLauncher() for _ in processes]
    following = AsyncMock(side_effect=AssertionError("unexpected analyzer after cancellation"))

    async def hold(url: str, context: PreflightExecutionContext) -> dict[str, Any]:
        async with slots, context.browser.open_page(BrowserProbeOptions()):
            await context.external_tools.run_waf(url, find_all=False, enabled=True)
        return {"status": "success"}

    monkeypatch.setattr(runner, "_check_robots_txt", hold)
    monkeypatch.setattr(runner, "_analyze_tls_fingerprint", following)
    options = PreflightOptions(enabled=True, timeout_s=None if cancel else 0.25)
    tasks = []
    for launcher, process in zip(launchers, processes, strict=True):
        target = _allowed_target()
        context = facade.build_execution_context(target, options)
        context.browser = browser_probe(controls=context.controls, guard=FakeProbeEgressGuard([]), launcher=launcher)
        context.external_tools = tool_probe(controls=context.controls, process_factory=FakeProcessFactory([process]))
        tasks.append(asyncio.create_task(facade.run_preflight(target, options, context)))

    try:
        await asyncio.wait_for(asyncio.gather(*(p.communicate_started.wait() for p in processes)), 2)
        assert slots.locked()
        if cancel:
            for task in tasks:
                task.cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in outcomes:
            if cancel:
                assert isinstance(outcome, asyncio.CancelledError)
            else:
                assert outcome is not None and not isinstance(outcome, BaseException)
                assert outcome.status is WebScrapingStatus.TIMEOUT
        following.assert_not_awaited()
        for process, launcher in zip(processes, launchers, strict=True):
            assert process.returncode is not None and process.wait_calls == 1
            assert launcher.events[-4:] == ["close:page", "close:context", "close:browser", "close:playwright"]
            assert not slots.locked()
            await slots.acquire()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("cancel", [False, True])
async def test_no_next_analyzer_after_stop_even_if_probe_returns(monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    """A cooperative probe may return its own result while retiring."""
    clock = FakeClock()
    options = PreflightOptions(enabled=True, timeout_s=5)
    target = _allowed_target()
    context = facade.build_execution_context(
        target, options, injected_adapters=facade.PreflightAdapterOverrides(clock=clock)
    )
    started = asyncio.Event()

    async def first(*_args: Any) -> dict[str, Any]:
        started.set()
        if cancel:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return {"status": "cancelled"}
        clock.advance(5)
        return {"status": "success"}

    following = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(runner, "_check_robots_txt", first)
    monkeypatch.setattr(runner, "_analyze_tls_fingerprint", following)
    task = asyncio.create_task(facade.run_preflight(target, options, context))
    await asyncio.wait_for(started.wait(), timeout=2)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await task
        assert result is not None and result.status is WebScrapingStatus.TIMEOUT
    following.assert_not_awaited()


@pytest.mark.parametrize("budget", [None, 2.0])
async def test_caller_stop_during_policy_prevents_analyzer_and_fetch(
    monkeypatch: pytest.MonkeyPatch, budget: float | None
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(facade, "monotonic", clock)
    started = asyncio.Event()

    async def interrupted(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            clock.advance(2.0)
            return _allowed_target().decision

    settings = {"web_scraper_preflight_analyzers": True, "web_scraper_preflight_timeout_s": budget}
    article = _harness(config={"web_scraper": settings})
    checker = AsyncMock()
    checker.decide.side_effect = interrupted
    dependencies = replace(article.dependencies, evaluate_target=facade.evaluate_target, policy_checker=checker)
    task = asyncio.create_task(_run_article(URL, None, True, dependencies=dependencies))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    article.run_preflight.assert_not_awaited()
    assert not article.fetch.requests


async def test_page_cancellation_blocks_the_next_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Web_Scraping.crawl.models import CrawlLimits
    from tldw_Server_API.app.core.Web_Scraping.orchestration.crawl_context import CrawlContext
    from tldw_Server_API.app.core.Web_Scraping.runtime.controls import PageControls

    page = PageControls(CrawlContext(CrawlLimits(), clock=FakeClock()))
    target = _allowed_target()
    options = PreflightOptions(enabled=True)
    context = facade.build_execution_context(target, options, parent=page)

    async def first(*_args: Any) -> dict[str, Any]:
        page.cancel()
        return {"status": "success"}

    following = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(runner, "_check_robots_txt", first)
    monkeypatch.setattr(runner, "_analyze_tls_fingerprint", following)
    with pytest.raises(asyncio.CancelledError):
        await facade.run_preflight(target, options, context)
    following.assert_not_awaited()
