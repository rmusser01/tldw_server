"""Task9 real default batch acquisition with only outbound transport substituted."""

import asyncio
import gc
import threading
import weakref
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced
from tldw_Server_API.app.core.Web_Scraping.crawl import models, profiles
from tldw_Server_API.app.core.Web_Scraping.orchestration import crawl_context
from tldw_Server_API.app.core.Web_Scraping.runtime import fetch

pytestmark = pytest.mark.unit
BASE = "https://93.184.216.34/article/"
PARAGRAPH = (
    "Researchers compared the experimental observations with the independently collected measurements. "
    "The resulting analysis explains the evidence, limitations, and practical consequences in detail. "
)
HTML = (
    "<html><head><title>Research findings</title></head><body><article><h1>Research findings</h1>"
    + ("<p>" + PARAGRAPH * 5 + "</p>") * 8
    + "</article></body></html>"
)


@pytest.fixture
def batch(monkeypatch, tmp_path):
    scraper = enhanced.EnhancedWebScraper(
        config={
            "web_scraper_default_backend": "httpx",
            "web_scraper_respect_robots": False,
            "max_concurrent": 1,
            "max_rps": 10000,
            "max_rpm": 10000,
            "max_rph": 10000,
            "web_scraper_retry_count": 0,
        }
    )
    scraper.cookie_manager = enhanced.CookieManager(tmp_path / "cookies.json")
    scraper.deduplicator = enhanced.ContentDeduplicator(tmp_path / "dedup.json")
    calls, contexts, plans = [], [], []
    state = SimpleNamespace(
        scraper=scraper,
        calls=calls,
        contexts=contexts,
        plans=plans,
        body=HTML,
        before_send=None,
        status=lambda: 200,
        unique=True,
    )

    def outbound(url=None, *args, **kwargs):
        calls.append((url, kwargs))
        if state.before_send:
            state.before_send(url, kwargs)
        body = state.body
        if state.unique:
            body = body.replace("Research findings", str(url)).replace("Researchers", f"Researchers of {url}")
        observer = kwargs.get("on_response_chunk")
        if observer:
            observer(len(body.encode()))
        return SimpleNamespace(url=url, text=body, status_code=state.status(), headers={"content-type": "text/html"})

    async def async_outbound(*, method, url, **kwargs):
        return outbound(url, **kwargs)

    real_context, real_resolve = crawl_context.CrawlContext, profiles.resolve_crawl_plan

    def captured_context(limits, **kwargs):
        context = real_context(limits, **kwargs)
        contexts.append(context)
        return context

    def captured_plan(*args, **kwargs):
        plan = real_resolve(*args, **kwargs)
        plans.append(plan)
        return plan

    def limits(**kwargs):
        selected = replace(models.CrawlLimits(), **kwargs)
        monkeypatch.setattr(models, "CrawlLimits", lambda: selected)

    state.limits = limits
    monkeypatch.setattr(crawl_context, "CrawlContext", captured_context)
    monkeypatch.setattr(profiles, "resolve_crawl_plan", captured_plan)
    monkeypatch.setattr(enhanced, "afetch", async_outbound)
    monkeypatch.setattr(http_client, "afetch", async_outbound)
    monkeypatch.setattr(fetch, "http_fetch", outbound)
    return state


@pytest.fixture
def browser_outbound(batch, monkeypatch):
    from tldw_Server_API.app.core.Web_Scraping.orchestration.article_browser import GuardedArticleBrowser

    calls = []

    async def close():
        pass

    batch.scraper._browser = SimpleNamespace(close=close)

    async def rendered(self, url, profile, limits):
        calls.append(url)
        return HTML

    monkeypatch.setattr(GuardedArticleBrowser, "acquire", rendered)
    return calls


@pytest.mark.asyncio
async def test_direct_scrape_reports_extraction_admission_failure(batch, monkeypatch):
    """Surface a full or stopped pool as a stable per-page error."""
    from tldw_Server_API.app.core.Web_Scraping.orchestration.article_models import ArticleFailure

    async def saturated(*args, **kwargs):
        raise ArticleFailure("extraction_error", "capacity")

    monkeypatch.setattr(enhanced, "run_extraction_in_thread", saturated)
    try:
        url = BASE + "busy"
        result = await batch.scraper.scrape_article(url, method="trafilatura")
        assert result["url"] == url
        assert result["extraction_successful"] is False
        assert result["error"] == "extraction_error"
        assert len(batch.calls) == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_multiline_service_defers_input_until_admission(batch):
    """Keep URLs lazy and align titles with nonempty inputs through the real producer."""
    from tldw_Server_API.app.services.enhanced_web_scraping_service import WebScrapingService

    class Lines(str):
        def __new__(cls, value: str):
            obj = super().__new__(cls, value)
            obj.finds = 0
            return obj

        def split(self, *args, **kwargs):
            pytest.fail("the service expanded the entire request")

        def splitlines(self, *args, **kwargs):
            pytest.fail("the service expanded the entire request")

        def find(self, *args, **kwargs):
            self.finds += 1
            return super().find(*args, **kwargs)

    service = WebScrapingService()
    service.scraper = batch.scraper
    batch.limits(page_attempts=2)
    urls = Lines(f"  {BASE}one  \r\n \r\n{BASE}two\r\n" + f"{BASE}extra\n" * 10000)
    try:
        response = await service._scrape_individual_urls(
            url_input=urls,
            custom_titles=Lines("\r\nSecond\r\nUnused"),
            summarize=False,
            custom_prompt=None,
            api_name=None,
            api_key=None,
            keywords="",
            system_prompt=None,
            temperature=0.0,
            custom_cookies=None,
            priority=enhanced.JobPriority.HIGH,
            user_agent=None,
            custom_headers=None,
        )
        assert [url for url, _ in batch.calls] == [BASE + "one", BASE + "two"]
        assert response["articles"][1]["title"] == "Second"
        assert response["crawl_outcome"]["stop_reason"] == "budget_exhausted"
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["default", "best_first"])
@pytest.mark.parametrize("backend", ["httpx", "playwright"])
@pytest.mark.parametrize("document", ["linked", "plain", "linkless"])
async def test_crawl_discovers_only_the_acquired_document(
    batch, browser_outbound, monkeypatch, strategy, backend, document
):
    """Neither rendered links nor linkless text should trigger a second fetch."""
    from tldw_Server_API.app.core.Web_Scraping.orchestration.article_browser import GuardedArticleBrowser

    seed, child = BASE + "seed", BASE + "child"

    def page(url):
        if document == "plain":
            return PARAGRAPH * 12
        link = '<a href="child">Child</a>' if url == seed and document == "linked" else ""
        return HTML.replace("Researchers", "Writers" if url == child else "Researchers").replace(
            "</article>", link + "</article>"
        )

    async def render(self, url, profile, limits):
        browser_outbound.append(url)
        return page(url)

    def sent(url, options):
        batch.body = page(url)

    monkeypatch.setattr(GuardedArticleBrowser, "acquire", render)
    batch.before_send = sent
    batch.scraper.config["web_scraper_default_backend"] = backend
    try:
        results = await batch.scraper.recursive_scrape(
            seed, max_pages=4, max_depth=2, crawl_strategy=strategy, allow_llm_extraction=False
        )
        expected = [seed, child] if document == "linked" else [seed]
        assert [url for url, _ in batch.calls] == (expected if backend == "httpx" else [])
        assert browser_outbound == (expected if backend == "playwright" else [])
        if document == "linked":
            assert [row["url"] for row in results] == expected
            assert results[1]["metadata"]["depth"] == 1
        assert all("_discovered_links" not in row for row in results)
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_stops_at_real_parent_network_limit(batch):
    batch.limits(network_requests=1)
    try:
        report = await batch.scraper._batch_report([BASE + "one", BASE + "two"])
        assert report.outcome.stop_reason == "budget_exhausted"
        assert batch.plans[0].limits.network_requests == batch.contexts[0]._limits.network_requests == 1
        assert len(batch.calls) == batch.contexts[0].snapshot().network_requests == 1
        assert batch.contexts[0].snapshot().page_attempts == 2
        assert [item["url"] for item in report.articles if item.get("content")] == [BASE + "one"]
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_real_analyzer_parent_stop_cannot_fail_open_or_fetch_article(batch):
    batch.limits(network_requests=1)
    batch.scraper.config["web_scraper_preflight_analyzers"] = True
    batch.scraper.config["web_scraper_preflight_enable_external_tools"] = False
    try:
        report = await batch.scraper._batch_report([BASE + "one"])
        assert report.outcome.stop_reason == "budget_exhausted"
        assert len(batch.calls) == batch.contexts[0].snapshot().network_requests == 1
        assert batch.calls[0][0].endswith("/robots.txt")
        assert batch.contexts[0].snapshot().page_attempts == 1
        assert batch.contexts[0].snapshot().browser_attempts == 0
        assert not any(item.get("content") for item in report.articles)
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("page_limit", [1000, 2])
async def test_default_batch_duplicate_is_terminal_even_at_exact_attempt_limit(batch, page_limit):
    batch.limits(page_attempts=page_limit)
    batch.body = "<html><body><article>" + ("<p>" + PARAGRAPH * 5 + "</p>") * 8 + "</article></body></html>"
    batch.unique = False
    try:
        report = await batch.scraper._batch_report([BASE + "one", BASE + "two"])
        assert report.outcome.stop_reason == "frontier_exhausted"
        snapshot = batch.contexts[0].snapshot()
        assert snapshot.page_attempts == snapshot.network_requests == len(batch.calls) == 2
        assert report.articles[0]["extraction_successful"]
        assert not any(item.get("content") for item in report.articles[1:])
        assert report.articles[1]["is_duplicate"]
        assert report.articles[1]["error"] == "Duplicate content"
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_cancel_keeps_real_transport_and_instance_owned_until_exit(batch):
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()

    def hold(url, kwargs):
        entered.set()
        try:
            assert release.wait(10), "test must release actual transport after ownership assertions"
        finally:
            exited.set()

    batch.before_send = hold
    task = asyncio.create_task(batch.scraper._batch_report([BASE + "one", BASE + "two"]))
    stop = None
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(task, 4)
        status = batch.scraper.job_queue.get_status()
        assert status["live_jobs"] == 1 and status["payload_bytes"] > 0
        assert not exited.is_set()
        assert batch.contexts[0].snapshot().page_attempts == 1
        stop = asyncio.create_task(batch.scraper.stop())
        await asyncio.sleep(0)
        assert not stop.done()
    finally:
        release.set()
        assert await asyncio.to_thread(exited.wait, 2)
        if stop is None:
            stop = asyncio.create_task(batch.scraper.stop())
        await asyncio.wait_for(stop, 3)
    assert batch.scraper.job_queue.get_status()["live_jobs"] == 0
    assert len(batch.calls) == 1
    retained = weakref.ref(batch.scraper)
    batch.scraper = None
    del stop
    gc.collect()
    assert raised.value.report.outcome.state == "cancelled"
    assert retained() is None, "retained cancelled caller must not own the drained instance graph"


@pytest.mark.asyncio
async def test_default_batch_snapshots_instance_config_cookies_and_headers_before_rate_wait(
    batch, monkeypatch, tmp_path
):
    import json

    import yaml

    from tldw_Server_API.app.core.Web_Scraping.policy import DefaultWebOutboundPolicyChecker

    route_file = tmp_path / "routes.yaml"
    route_file.write_text(
        yaml.safe_dump(
            {
                "domains": {
                    "93.184.216.34": {
                        "backend": "auto",
                        "respect_robots": False,
                        "cookies": {"sid": "route-secret"},
                        "extra_headers": {"X-Route": "route-header"},
                        "proxies": {"https": "http://proxy.example:8080"},
                    }
                }
            }
        )
    )
    monkeypatch.setattr(http_client, "PROXY_ALLOWLIST", {"proxy.example"})
    batch.scraper.config.update(custom_scrapers_yaml_path=str(route_file), web_scraper_default_backend="curl")
    batch.scraper.cookie_manager.add_cookies("93.184.216.34", [{"sid": "stored-secret", "stored": "kept-stored"}])
    batch.scraper.cookie_manager.add_cookies("93.184.216.34:8443", [{"other": "wrong-port-secret"}])
    entered, release = asyncio.Event(), asyncio.Event()
    waits, contexts = [], []
    original_decide = DefaultWebOutboundPolicyChecker.decide

    async def observed_decide(self, *args, **kwargs):
        contexts.append(kwargs["context"])
        return await original_decide(self, *args, **kwargs)

    async def held_rate():
        waits.append(True)
        entered.set()
        await release.wait()

    monkeypatch.setattr(DefaultWebOutboundPolicyChecker, "decide", observed_decide)
    monkeypatch.setattr(batch.scraper.rate_limiter, "acquire", held_rate)
    options = {
        "custom_cookies": [{"sid": "explicit-secret", "explicit": "kept-explicit"}],
        "custom_headers": {"Authorization": "private-header"},
        "user_agent": "selected-agent",
    }
    task = asyncio.create_task(
        batch.scraper._batch_report([BASE + "one"], method="beautifulsoup", user_id="owner", options=options)
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        batch.scraper.config["web_scraper_default_backend"] = "httpx"
        batch.scraper.cookie_manager._cookies.clear()
        options["custom_headers"]["Authorization"] = "mutated-header"
        options["custom_cookies"][0]["explicit"] = "mutated-cookie"
        private = next(iter(batch.scraper.job_queue._entries.values())).payload
        assert "wrong-port-secret" not in json.dumps(private.options)
        public = batch.scraper.job_queue.get_job(private.job_id)
        assert not any(
            secret in repr(public) for secret in ("route-secret", "kept-stored", "private-header", "kept-explicit")
        )
        release.set()
        report = await task
        assert report.outcome.state == "completed"
        assert report.articles[0]["method"] == "beautifulsoup"
        assert waits == [True] and len(batch.calls) == 1
        kwargs = batch.calls[0][1]
        assert kwargs["backend"] == "curl"
        assert kwargs["proxies"] == {"https": "http://proxy.example:8080"}
        assert kwargs["cookies"] == {"sid": "route-secret", "stored": "kept-stored", "explicit": "kept-explicit"}
        assert kwargs["headers"]["Authorization"] == "private-header"
        assert kwargs["headers"]["X-Route"] == "route-header" and kwargs["headers"]["User-Agent"] == "selected-agent"
        assert contexts[0].source == "enhanced_batch" and contexts[0].user_id == "owner"
    finally:
        release.set()
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_execution_credentials_are_byte_admitted_before_dispatch(batch):
    try:
        report = await batch.scraper._batch_report(
            [BASE + "one"], options={"custom_headers": {"X-Private": "s" * 262144}}
        )
        assert report.outcome.stop_reason == "job_payload_too_large"
        assert batch.calls == []
        assert batch.contexts[0].snapshot().page_attempts == 0
        assert batch.scraper.job_queue.get_status()["payload_bytes"] == 0
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_keeps_beautifulsoup_fallback_after_unsuccessful_route_pipeline(batch, tmp_path):
    import yaml

    route_file = tmp_path / "fallback.yaml"
    route_file.write_text(
        yaml.safe_dump(
            {
                "domains": {
                    "93.184.216.34": {
                        "backend": "httpx",
                        "respect_robots": False,
                        "strategy_order": ["regex"],
                    }
                }
            }
        )
    )
    batch.scraper.config["custom_scrapers_yaml_path"] = str(route_file)
    batch.unique = False
    batch.body = "<html><title>Brief</title><main>Plain short text.</main></html>"
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method="beautifulsoup", allow_llm_extraction=False)
        assert report.articles[0]["extraction_successful"]
        assert report.articles[0]["extraction_strategy"] == "beautifulsoup"
        assert "Plain short text." in report.articles[0]["content"]
        assert len(batch.calls) == batch.contexts[0].snapshot().page_attempts == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_public_default_batch_interrupts_with_real_partial_report(batch):
    from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlInterrupted

    batch.limits(network_requests=1)
    try:
        with pytest.raises(CrawlInterrupted) as raised:
            await batch.scraper.scrape_multiple([BASE + "one", BASE + "two"])
        assert raised.value.report.outcome.state == "partial"
        assert raised.value.report.outcome.stop_reason == "budget_exhausted"
        assert len(batch.calls) == 1
        assert any(item.get("content") for item in raised.value.report.articles)
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_keeps_instance_routing_and_extraction_capabilities(batch, monkeypatch):
    seen = []
    resolver = batch.scraper._resolve_scrape_plan
    extractor = batch.scraper._extract_from_html_with_pipeline

    def observed_resolve(url):
        seen.append(("route", url))
        return resolver(url)

    def observed_extract(html, url, **kwargs):
        seen.append(("extract", url))
        data = extractor(html, url, **kwargs)
        data["custom_extra"] = {"labels": ["instance"]}
        return data

    monkeypatch.setattr(batch.scraper, "_resolve_scrape_plan", observed_resolve)
    monkeypatch.setattr(batch.scraper, "_extract_from_html_with_pipeline", observed_extract)
    try:
        report = await batch.scraper._batch_report([BASE + "one"], allow_llm_extraction=False)
        assert seen == [("route", BASE + "one"), ("extract", BASE + "one")]
        assert report.articles[0]["custom_extra"] == {"labels": ["instance"]}
        assert batch.contexts[0].snapshot().network_requests == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_public_default_batch_policy_failure_keeps_enhanced_failure_shape(batch):
    try:
        results = await batch.scraper.scrape_multiple(["file:///private/article"])
        assert batch.calls == []
        assert results[0]["extraction_successful"] is False
        assert results[0]["policy_reason"]
        assert batch.contexts[0].snapshot().page_attempts == 1
        assert not any(key in results[0] for key in ("title", "author", "date", "content"))
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_queue_late_replacement_keeps_original_exception_and_submitter_context(batch):
    import contextvars

    from tldw_Server_API.app.core.Web_Scraping.runtime.controls import ParentStop

    marker = contextvars.ContextVar("batch_submitter", default="outside")
    failure = ParentStop("deadline_exhausted")
    cause = ValueError("original cause")
    failure.__cause__ = cause
    seen = []

    async def opaque(job):
        seen.append((job.method, marker.get(), job.metadata.get("custom_cookies")))
        raise failure

    controls = crawl_context.CrawlContext(models.CrawlLimits(), clock=lambda: 0)
    queue = batch.scraper.job_queue
    await queue.start()
    token = marker.set("submitted")
    try:
        handle = await queue.submit_page(enhanced.ScrapingJob("late", BASE + "one", "beautifulsoup"), controls=controls)
    finally:
        marker.reset(token)
    queue._execute_job = opaque
    try:
        with pytest.raises(ParentStop) as raised:
            await handle.result
        await handle.drained
        assert raised.value is failure and failure.__cause__ is cause
        assert seen == [("beautifulsoup", "submitted", None)]
        assert batch.calls == [] and controls.snapshot().page_attempts == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_queue_callback_bound_to_another_queue_stays_opaque(batch):
    delegated = []

    class Parent:
        async def scrape_article(self, url, method, **kwargs):
            delegated.append((url, method, kwargs))
            return {"url": url, "content": "delegated", "extraction_successful": True}

    other = enhanced.ScrapingJobQueue(1, Parent())
    batch.scraper.job_queue._execute_job = other._execute_job
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method="beautifulsoup")
        assert len(delegated) == 1
        assert delegated[0][0:2] == (BASE + "one", "beautifulsoup")
        assert report.articles[0]["content"] == "delegated"
        assert batch.calls == []
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_parent_callback_bound_to_another_scraper_stays_opaque(batch, monkeypatch, tmp_path):
    other = enhanced.EnhancedWebScraper(config=dict(batch.scraper.config))
    other.cookie_manager = enhanced.CookieManager(tmp_path / "other-cookies.json")
    other.deduplicator = enhanced.ContentDeduplicator(tmp_path / "other-dedup.json")
    delegated = []
    resolve = other._resolve_scrape_plan

    def observed_resolve(url):
        delegated.append(url)
        return resolve(url)

    monkeypatch.setattr(other, "_resolve_scrape_plan", observed_resolve)
    batch.scraper.scrape_article = other.scrape_article
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method="beautifulsoup")
        assert delegated == [BASE + "one"]
        assert report.articles[0]["extraction_successful"]
        assert len(batch.calls) == 1
        assert batch.contexts[0].snapshot().network_requests == 0
    finally:
        await batch.scraper.stop()
        await other.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["auto", "trafilatura", "beautifulsoup"])
async def test_enhanced_http_methods_do_not_render_readable_js_phrase(batch, browser_outbound, method):
    batch.body = HTML.replace("</article>", "<p>Please enable javascript for interactive features.</p></article>")
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method=method)
        assert report.articles[0]["extraction_successful"]
        assert browser_outbound == []
        assert len(batch.calls) == batch.contexts[0].snapshot().network_requests == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 500, 304])
async def test_enhanced_terminal_http_failure_does_not_render(batch, browser_outbound, status):
    batch.status = lambda: status
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method="beautifulsoup")
        result = report.articles[0]
        assert result["extraction_successful"] is False
        assert result["error"] == f"Article retrieval failed: HTTP {status} (expected terminal 2xx response)"
        assert browser_outbound == []
        assert len(batch.calls) == batch.contexts[0].snapshot().page_attempts == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_timeout_retries_once_then_delivers_in_input_order(batch):
    def fail_once(url, kwargs):
        if len(batch.calls) == 1:
            raise TimeoutError()

    batch.before_send = fail_once
    urls = [BASE + "one", BASE + "two"]
    try:
        report = await batch.scraper._batch_report(urls)
        assert [url for url, _ in batch.calls] == [urls[0], urls[0], urls[1]]
        assert [item["url"] for item in report.articles] == urls
        assert all(item["extraction_successful"] for item in report.articles)
        assert batch.contexts[0].snapshot().page_attempts == 3
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_enhanced_http_timeout_keeps_typed_failure_without_browser(batch, browser_outbound):
    from tldw_Server_API.app.core.exceptions import NetworkError

    def fail(url, kwargs):
        raise NetworkError("", classification="timeout")

    batch.before_send = fail
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method="trafilatura")
        assert report.articles[0]["extraction_successful"] is False
        assert report.articles[0]["error_code"] == "extraction_timeout"
        assert browser_outbound == []
        assert len(batch.calls) == batch.contexts[0].snapshot().page_attempts == 4
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_enhanced_http_parent_stop_does_not_fallback_or_retry(batch, browser_outbound):
    from tldw_Server_API.app.core.Web_Scraping.runtime.controls import ParentStop

    def stop(url, kwargs):
        raise ParentStop("deadline_exhausted")

    batch.before_send = stop
    try:
        report = await batch.scraper._batch_report([BASE + "one"])
        assert report.outcome.stop_reason == "deadline_exhausted"
        assert browser_outbound == []
        assert len(batch.calls) == batch.contexts[0].snapshot().page_attempts == 1
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("method, backend", [("playwright", "httpx"), ("beautifulsoup", "playwright")])
async def test_explicit_browser_method_or_backend_remains_authoritative(batch, browser_outbound, method, backend):
    batch.scraper.config["web_scraper_default_backend"] = backend
    try:
        report = await batch.scraper._batch_report([BASE + "one"], method=method)
        assert report.articles[0]["extraction_successful"]
        assert browser_outbound == [BASE + "one"]
        assert batch.calls == []
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_observes_real_parent_transfer_limit(batch):
    batch.limits(transfer_bytes=100)
    try:
        report = await batch.scraper._batch_report([BASE + "one", BASE + "two"])
        assert report.outcome.stop_reason == "budget_exhausted"
        assert len(batch.calls) == batch.contexts[0].snapshot().network_requests == 1
        assert batch.contexts[0].snapshot().page_attempts == 1
        assert not report.outcome.has_partial_results
        assert not any(item.get("content") for item in report.articles)
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_default_batch_charges_one_page_per_actual_attempt_and_keeps_input_order(batch):
    try:
        report = await batch.scraper._batch_report(
            [BASE + "one", BASE + "two"], method="beautifulsoup", user_id="owner"
        )
        assert report.outcome.state == "completed"
        assert [item["url"] for item in report.articles] == [BASE + "one", BASE + "two"]
        assert all(item["extraction_successful"] and item["method"] == "beautifulsoup" for item in report.articles)
        snapshot = batch.contexts[0].snapshot()
        assert snapshot.page_attempts == snapshot.network_requests == len(batch.calls) == 2
        assert snapshot.transfer_bytes > 0
    finally:
        await batch.scraper.stop()


@pytest.mark.asyncio
async def test_public_web_scraping_service_does_not_eagerly_split_urls(monkeypatch):
    """Public process_web_scraping_task must determine priority lazily without .split()."""
    from tldw_Server_API.app.services import web_scraping_service

    class Lines(str):
        def __new__(cls, value: str):
            obj = super().__new__(cls, value)
            obj.finds = 0
            return obj

        def split(self, *args, **kwargs):
            pytest.fail("web_scraping_service eagerly expanded url_input")

        def splitlines(self, *args, **kwargs):
            pytest.fail("web_scraping_service eagerly expanded url_input")

        def find(self, *args, **kwargs):
            self.finds += 1
            return super().find(*args, **kwargs)

    captured: dict[str, object] = {}

    class _StubService:
        async def process_web_scraping_task(self, **kwargs):
            captured.update(kwargs)
            return {"status": "ok"}

    monkeypatch.setattr(web_scraping_service, "get_web_scraping_service", lambda: _StubService())
    urls = Lines("".join(f"{BASE}p{i}\n" for i in range(1000)))
    await web_scraping_service.process_web_scraping_task(
        scrape_method="Individual URLs",
        url_input=urls,
        url_level=1,
        max_pages=10,
        max_depth=1,
        summarize_checkbox=False,
        custom_prompt=None,
        api_name=None,
        api_key=None,
        keywords="",
        custom_titles=None,
        system_prompt=None,
        temperature=0.0,
        custom_cookies=None,
        mode="ephemeral",
    )
    assert captured["priority"] == "high"
    assert urls.finds <= 12


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["direct", "batch"])
async def test_beautifulsoup_fallback_runs_off_event_loop_thread(batch, monkeypatch, entrypoint):
    """When pipeline extraction returns extraction_successful=False, BS4 fallback runs off-loop."""
    import threading

    loop_thread = threading.get_ident()
    bs_threads: list[int] = []
    orig_bs = batch.scraper._extract_beautifulsoup_html

    def fail_pipeline(*args, **kwargs):
        return {"extraction_successful": False, "content": "", "extraction_trace": []}

    def record_bs(html, url, pipeline_trace=None):
        bs_threads.append(threading.get_ident())
        return orig_bs(html, url, pipeline_trace)

    monkeypatch.setattr(batch.scraper, "_extract_from_html_with_pipeline", fail_pipeline)
    monkeypatch.setattr(batch.scraper, "_extract_beautifulsoup_html", record_bs)
    try:
        if entrypoint == "direct":
            async def fake_fetch_html(url, **kwargs):
                return ("<html><head><title>One</title></head><body><p>Body</p></body></html>", "httpx", 0.01)

            monkeypatch.setattr(batch.scraper, "_fetch_html", fake_fetch_html)
            article = await batch.scraper.scrape_article(BASE + "one", method="beautifulsoup")
            assert article["extraction_successful"]
        else:
            report = await batch.scraper._batch_report([BASE + "one"], method="beautifulsoup")
            assert report.articles[0]["extraction_successful"]
        assert bs_threads and all(tid != loop_thread for tid in bs_threads)
    finally:
        await batch.scraper.stop()
