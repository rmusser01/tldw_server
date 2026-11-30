"""Offline contracts for the WebSearch facade before the provider split."""

import asyncio
from importlib import import_module
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib, adapter_registry, adapter_utils
from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter
from tldw_Server_API.app.core.Utils import egress
from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs as websearch

ARTICLE_URL = "https://example.test/article"


@pytest.fixture
def phase6_dns(monkeypatch):
    """Resolve only fixture destinations, leaving outbound policy in place."""

    def resolve(host, **_kwargs):
        assert host in {"example.test", "kagi.com", "html.duckduckgo.com"}
        return ["93.184.216.34"]

    monkeypatch.setattr(egress, "_resolve_host_ips", resolve)


@pytest.fixture
def phase6_config(monkeypatch):
    """Scope the provider config and clear the facade cache on both sides."""
    config = {
        "openai_api": {"model": "fixture-model"},
        "search_engines": {"kagi_search_api_key": "fixture"},
        "web_scraper": {
            "web_scraper_default_backend": "httpx",
            "web_scraper_respect_robots": False,
            "web_scraper_preflight_analyzers": True,
            "web_scraper_preflight_include_results": True,
            "web_scraper_preflight_enable_external_tools": False,
        },
    }
    monkeypatch.setattr(websearch, "load_and_log_configs", lambda: config)
    websearch.get_loaded_config.cache_clear()
    try:
        yield config
    finally:
        websearch.get_loaded_config.cache_clear()


@pytest.fixture
def phase6_llm(monkeypatch, phase6_config):
    """Provide deterministic verdicts and summaries at the LLM adapter."""

    def chat(_self, request, **_kwargs):
        assert request["model"] == "fixture-model"
        relevance = any(
            message["content"] == "Evaluate the relevance of the search result."
            for message in request["messages"]
        )
        text = "Selected Answer: True\nReasoning: Fixture match" if relevance else "Fixture summary"
        return {"choices": [{"message": {"content": text}}]}

    monkeypatch.setattr(OpenAIAdapter, "chat", chat)
    monkeypatch.setattr(adapter_registry, "_registry", None)
    monkeypatch.setattr(adapter_utils, "resolve_provider_api_key", lambda *_args, **_kwargs: (None, {}))
    monkeypatch.setattr(Summarization_General_Lib, "load_and_log_configs", lambda: phase6_config)
    circuit_breaker = import_module("tldw_Server_API.app.core.Infrastructure.circuit_breaker")
    monkeypatch.setattr(
        circuit_breaker, "registry", circuit_breaker.CircuitBreakerRegistry(persistence_enabled=False)
    )


def test_phase6_raw_parse_and_dispatch_are_distinct(monkeypatch, phase6_dns):
    expected = (ARTICLE_URL, "Snippet")
    raw = {"results": [{"title": "Fixture", "href": ARTICLE_URL, "body": "Snippet"}]}
    [item] = websearch.process_web_search_results(raw, "duckduckgo")["results"]
    assert (item["url"], item["content"]) == expected

    def fetch(*, method, url, **_kwargs):
        assert (method, url) == ("POST", "https://html.duckduckgo.com/html")
        return SimpleNamespace(
            content=b"""
            <div><h2><a>Fixture</a></h2><a href="https://example.test/article">Snippet</a></div>
            <div><h2><a>Other</a></h2><a href="https://example.test/other">Other snippet</a></div>
            """,
        )

    monkeypatch.setattr(websearch, "fetch", fetch)
    dispatched = websearch.perform_websearch("duckduckgo", "Fixture", "US", "en", "en", 1)
    [item] = dispatched["results"]
    assert (item["url"], item["content"]) == expected
    assert dispatched["result_count"] == 1


@pytest.fixture
def phase6_waiting_capture(monkeypatch):
    """Hold the relevance stage's article I/O until explicitly released."""
    entered, release = asyncio.Event(), asyncio.Event()
    captured = []

    async def capture(url):
        captured.append(url)
        entered.set()
        await release.wait()
        return {"content": "Captured fixture text"}

    monkeypatch.setattr(websearch, "scrape_article", capture)
    return entered, release, captured


@pytest.mark.asyncio
async def test_phase6_disconnect_stops_before_next_result(phase6_llm, phase6_waiting_capture):
    entered, release, captured = phase6_waiting_capture
    disconnect = asyncio.Event()
    results = [
        {"id": "first", "url": ARTICLE_URL, "content": "First eligible snippet"},
        {"id": "second", "url": "https://example.test/other", "content": "Second eligible snippet"},
    ]
    task = asyncio.create_task(
        websearch.search_result_relevance(results, "Fixture", [], "openai", cancel_event=disconnect)
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        disconnect.set()
        release.set()
        retained = await asyncio.wait_for(task, timeout=5)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert captured == [ARTICLE_URL]
    assert list(retained) == ["first"]
    assert retained["first"]["original_content"] == "Captured fixture text"


@pytest.mark.asyncio
async def test_phase6_task_cancel_is_not_snippet_fallback(phase6_llm, phase6_waiting_capture):
    entered, release, captured = phase6_waiting_capture
    results = [{"url": ARTICLE_URL, "content": "Eligible snippet"}]
    task = asyncio.create_task(websearch.search_result_relevance(results, "Fixture", [], "openai"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert captured == [ARTICLE_URL]
