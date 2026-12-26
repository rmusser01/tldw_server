"""
Integration test for /api/v1/research/websearch endpoint.
Exercise the route and provider dispatch using offline fixtures.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

# Disable rate limiting before importing app (keeps tests permissive)
os.environ["TEST_MODE"] = "true"

from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.endpoints import research
from tldw_Server_API.app.api.v1.endpoints.research import router as research_router
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Web_Scraping.extraction import clear_extraction_caches
from tldw_Server_API.app.core.Web_Scraping.orchestration import article
from tldw_Server_API.app.core.Web_Scraping.orchestration.article_models import ArticleFailure
from tldw_Server_API.app.core.Web_Scraping.orchestration.executor import ExtractionExecutorManager
from tldw_Server_API.app.core.Web_Scraping.preflight import facade as preflight
from tldw_Server_API.app.core.Web_Scraping.preflight.probes import ProbeHttpResponse
from tldw_Server_API.app.core.Web_Scraping.runtime.fetch import DefaultFetchClient
from tldw_Server_API.app.core.Web_Scraping.runtime.responses import FetchResponse
from tldw_Server_API.tests.Web_Scraping.test_phase3_preflight_browser_analyzers import FakeBrowserPage, FakeBrowserProbe
from tldw_Server_API.tests.WebSearch.test_phase6_compatibility import (
    ARTICLE_URL,
)
from tldw_Server_API.tests.WebSearch.test_phase6_compatibility import (
    phase6_config as phase6_config,
)
from tldw_Server_API.tests.WebSearch.test_phase6_compatibility import (
    phase6_dns as phase6_dns,
)
from tldw_Server_API.tests.WebSearch.test_phase6_compatibility import (
    phase6_llm as phase6_llm,
)

# Minimal app to avoid importing full server (audio limiter issue)
mini_app = FastAPI()
mini_app.include_router(research_router, prefix="/api/v1/research")


pytestmark = pytest.mark.integration


@pytest.fixture()
def client_with_user():
    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)
    mini_app.dependency_overrides[get_request_user] = override_user
    with TestClient(mini_app) as client:
        yield client
    mini_app.dependency_overrides.clear()


def test_websearch_minimal(client_with_user: TestClient, monkeypatch: pytest.MonkeyPatch, phase6_dns):
    """The raw, non-aggregate path returns search results without starting a monitor."""
    from tldw_Server_API.app.core.Web_Scraping.search_providers import duckduckgo

    page = b'<div><h2><a>Fixture</a></h2><a href="https://example.test/article">Paris</a></div>'
    monkeypatch.setattr(duckduckgo, "fetch", lambda **kwargs: SimpleNamespace(content=page))

    client = client_with_user
    payload = {
        "query": "what is the capital of france",
        "engine": "duckduckgo",
        "result_count": 5,
        "aggregate": False,
    }
    resp = client.post("/api/v1/research/websearch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["web_search_results_dict"]["results"][0]["url"] == ARTICLE_URL
    assert data["sub_query_dict"]["main_goal"] == payload["query"]


def test_websearch_forwards_query_to_dispatch(client_with_user: TestClient, monkeypatch: pytest.MonkeyPatch):
    from tldw_Server_API.app.core.Web_Scraping.search import dispatch

    def search(**kwargs):
        return [{"title": "Paris", "href": "https://example.test/paris", "body": kwargs["keywords"]}]

    monkeypatch.setattr(dispatch, "search_web_duckduckgo", search)
    client = client_with_user
    payload = {
        "query": "what is the capital of france",
        "engine": "duckduckgo",
        "result_count": 5,
        "aggregate": False,
    }
    resp = client.post("/api/v1/research/websearch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    [result] = data["web_search_results_dict"]["results"]
    assert result["content"] == payload["query"]
    assert "sub_query_dict" in data


def test_websearch_aggregate_path(client_with_user: TestClient, monkeypatch: pytest.MonkeyPatch):
    from tldw_Server_API.app.api.v1.endpoints import research as research_module

    def fake_generate_and_search(question, params):
        return {
            "web_search_results_dict": {"results": [], "total_results_found": 0},
            "sub_query_dict": {"main_goal": question, "sub_questions": []},
        }

    async def fake_analyze_and_aggregate(web_results_dict, sub_query_dict, search_params, **_):
        assert search_params.get("relevance_analysis_llm") == "openai"
        return {
            "final_answer": {
                "text": "Paris is the capital of France.",
                "evidence": [
                    {"content": "Paris is the capital of France", "reasoning": "Geography"}
                ],
                "confidence": 0.85,
                "chunks": [],
            },
            "relevant_results": {"0": {"content": "Paris", "reasoning": "Geography"}},
            "web_search_results_dict": web_results_dict,
        }

    monkeypatch.setattr(research_module, "generate_and_search", fake_generate_and_search)
    monkeypatch.setattr(research_module, "analyze_and_aggregate", fake_analyze_and_aggregate)

    client = client_with_user
    payload = {
        "query": "what is the capital of france",
        "engine": "google",
        "result_count": 3,
        "aggregate": True,
        "final_answer_llm": "openai",
    }

    resp = client.post("/api/v1/research/websearch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["final_answer"]["text"].startswith("Paris")
    assert isinstance(data["final_answer"]["confidence"], float)
    assert 0.0 <= data["final_answer"]["confidence"] <= 1.0
    assert data["final_answer"]["evidence"]
    assert "chunks" in data["final_answer"]


def test_websearch_aggregate_requires_llm_config(client_with_user: TestClient):
    client = client_with_user
    payload = {
        "query": "what is the capital of france",
        "engine": "google",
        "result_count": 3,
        "aggregate": True,
    }

    resp = client.post("/api/v1/research/websearch", json=payload)
    assert resp.status_code == 422
    detail = resp.json().get("detail", "")
    assert "aggregate=true requires" in detail


def test_websearch_sanitizes_generic_failure(
    client_with_user: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from tldw_Server_API.app.api.v1.endpoints import research as research_module

    def fake_generate_and_search(question, params):
        raise RuntimeError("search backend exploded")

    monkeypatch.setattr(research_module, "generate_and_search", fake_generate_and_search)

    resp = client_with_user.post(
        "/api/v1/research/websearch",
        json={
            "query": "what is the capital of france",
            "engine": "google",
            "result_count": 3,
            "aggregate": False,
        },
    )

    assert resp.status_code == 500
    assert resp.json()["detail"] == "Websearch failed"


def test_websearch_fatal_phase1_error_returns_502(
    client_with_user: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from tldw_Server_API.app.api.v1.endpoints import research as research_module

    def fake_generate_and_search(question, params):
        return {
            "web_search_results_dict": {
                "results": [],
                "total_results_found": 0,
                "error": "provider failed",
            },
            "sub_query_dict": {"main_goal": question, "sub_questions": []},
        }

    monkeypatch.setattr(research_module, "generate_and_search", fake_generate_and_search)

    resp = client_with_user.post(
        "/api/v1/research/websearch",
        json={
            "query": "what is the capital of france",
            "engine": "google",
            "result_count": 3,
            "aggregate": False,
        },
    )

    assert resp.status_code == 502
    assert resp.json()["detail"] == "Websearch failed"
    assert "provider failed" not in resp.text


def test_websearch_aggregate_fatal_phase1_error_returns_502(
    client_with_user: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from tldw_Server_API.app.api.v1.endpoints import research as research_module

    def fake_generate_and_search(question, params):
        return {
            "web_search_results_dict": {
                "results": [],
                "total_results_found": 0,
                "error": "provider failed",
            },
            "sub_query_dict": {"main_goal": question, "sub_questions": []},
        }

    async def fake_analyze_and_aggregate(*args, **kwargs):
        raise AssertionError("aggregate path should short-circuit on fatal phase1 error")

    monkeypatch.setattr(research_module, "generate_and_search", fake_generate_and_search)
    monkeypatch.setattr(research_module, "analyze_and_aggregate", fake_analyze_and_aggregate)

    resp = client_with_user.post(
        "/api/v1/research/websearch",
        json={
            "query": "what is the capital of france",
            "engine": "google",
            "result_count": 3,
            "aggregate": True,
            "final_answer_llm": "openai",
        },
    )

    assert resp.status_code == 502
    assert resp.json()["detail"] == "Websearch failed"
    assert "provider failed" not in resp.text


def test_websearch_partial_provider_warning_with_results_returns_200(
    client_with_user: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from tldw_Server_API.app.api.v1.endpoints import research as research_module

    def fake_generate_and_search(question, params):
        return {
            "web_search_results_dict": {
                "results": [
                    {
                        "title": "Result",
                        "url": "https://example.com/result",
                        "content": "A result survived",
                    }
                ],
                "total_results_found": 1,
                "warnings": [
                    {"phase": "provider", "query": question, "message": "secondary provider failed"}
                ],
                "error": None,
            },
            "sub_query_dict": {"main_goal": question, "sub_questions": []},
        }

    monkeypatch.setattr(research_module, "generate_and_search", fake_generate_and_search)

    resp = client_with_user.post(
        "/api/v1/research/websearch",
        json={
            "query": "what is the capital of france",
            "engine": "google",
            "result_count": 3,
            "aggregate": False,
        },
    )

    assert resp.status_code == 200
    payload = resp.json()["web_search_results_dict"]
    assert len(payload["results"]) == 1
    assert payload["warnings"][0]["message"] == "secondary provider failed"


ARTICLE_TEXT = "Captured fixture text records the history of a small public library."
ARTICLE_HTML = f"""
<html><head><title>Fixture article</title></head><body><article>
<h1>Fixture article</h1>
<p>{ARTICLE_TEXT} The library opened in 1925 and served readers across the district.</p>
<p>Volunteers catalogued donated books and organized weekly reading groups for local families.</p>
</article></body></html>
"""


@pytest.fixture
def phase6_route(monkeypatch, phase6_config, phase6_dns, phase6_llm):
    """Keep route, selection, capture orchestration, and preflight runner real."""
    state = SimpleNamespace(events=[], analyses=[], fetch_failure=None)

    def fetch_json(*, method, url, params, **_kwargs):
        assert (method, url) == ("GET", "https://kagi.com/api/v0/search")
        assert params == {"q": "Fixture", "limit": 1}
        return {"data": [{"t": 0, "title": "Fixture", "url": ARTICLE_URL, "snippet": "Snippet"}]}

    async def probe_get(request):
        if request.url == "https://example.test/robots.txt":
            return ProbeHttpResponse(url=request.url, status=200, text="User-agent: *\nCrawl-delay: 0\n")
        assert request.url == ARTICLE_URL
        return ProbeHttpResponse(url=request.url, status=200, text=ARTICLE_HTML)

    build_context = preflight.build_execution_context

    def build_with_fixtures(target, options, **kwargs):
        browser = FakeBrowserProbe([
            FakeBrowserPage(contents=[ARTICLE_HTML]),  # JS comparison
            FakeBrowserPage(),  # honeypots
            FakeBrowserPage(),  # captcha
            FakeBrowserPage(evaluations=[{}, []]),  # fingerprinting
            FakeBrowserPage(evaluations=[{}]),  # clean-page integrity
            FakeBrowserPage(evaluations=[{}]),  # target-page integrity
        ])
        return build_context(
            target,
            options,
            identity_selector=lambda: {},
            injected_adapters=preflight.PreflightAdapterOverrides(
                http=SimpleNamespace(get=probe_get), browser=browser
            ),
            **kwargs,
        )

    run_preflight = preflight.run_preflight

    async def observe_preflight(target, options, context):
        state.events.append(("preflight", target.url))
        outcome = await run_preflight(target, options, context)
        state.analyses.append(outcome.analysis)
        return outcome

    def capture(_self, request):
        state.events.append(("capture", request.url))
        assert request.backend == "httpx"
        if state.fetch_failure is not None:
            raise state.fetch_failure
        return FetchResponse(url=request.url, status=200, text=ARTICLE_HTML)

    state.browser_acquire = AsyncMock(side_effect=AssertionError("unexpected article browser"))
    monkeypatch.setattr(DB_Deps, "_resolve_media_db_for_user", lambda _user: None)
    monkeypatch.setattr(http_client, "fetch_json", fetch_json)
    monkeypatch.setattr(article, "load_and_log_configs", lambda: phase6_config)
    monkeypatch.setattr(article.preflight_facade, "build_execution_context", build_with_fixtures)
    monkeypatch.setattr(article.preflight_facade, "run_preflight", observe_preflight)
    monkeypatch.setattr(DefaultFetchClient, "fetch", capture)
    monkeypatch.setattr(article.GuardedArticleBrowser, "acquire", state.browser_acquire)
    extraction_executor = ExtractionExecutorManager(worker_count_loader=lambda: 1)
    monkeypatch.setattr(article, "DEFAULT_EXTRACTION_EXECUTOR", extraction_executor)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            monkeypatch.setattr(research, "_WEBSEARCH_EXECUTOR", executor)
            yield state
    finally:
        extraction_executor.close_at_exit()
        clear_extraction_caches()


def _phase6_post(client, *, aggregate):
    return client.post(
        "/api/v1/research/websearch",
        json={
            "query": "Fixture",
            "engine": "kagi",
            "result_count": 1,
            "aggregate": aggregate,
            "relevance_analysis_llm": "openai",
        },
    )


def test_phase6_route_preserves_preflight_handoff(client_with_user, phase6_route):
    raw = _phase6_post(client_with_user, aggregate=False)
    assert raw.status_code == 200, raw.text
    [result] = raw.json()["web_search_results_dict"]["results"]
    assert (result["url"], result["content"]) == (ARTICLE_URL, "Snippet")
    assert phase6_route.events == []

    aggregated = _phase6_post(client_with_user, aggregate=True)
    assert aggregated.status_code == 200, aggregated.text
    assert phase6_route.events == [("preflight", ARTICLE_URL), ("capture", ARTICLE_URL)]
    [analysis] = phase6_route.analyses
    assert analysis["results"]["js"]["status"] == "success"
    phase6_route.browser_acquire.assert_not_called()

    payload = aggregated.json()
    [selected] = payload["relevant_results"].values()
    assert ARTICLE_TEXT in selected["original_content"]
    assert "preflight_analysis" not in raw.text
    assert "preflight_analysis" not in aggregated.text


def test_phase6_capture_failure_keeps_snippet(client_with_user, phase6_route):
    phase6_route.fetch_failure = ArticleFailure("response_too_large", "fetch")

    response = _phase6_post(client_with_user, aggregate=True)
    assert response.status_code == 200, response.text
    assert phase6_route.events == [("preflight", ARTICLE_URL), ("capture", ARTICLE_URL)]
    phase6_route.browser_acquire.assert_not_called()
    [selected] = response.json()["relevant_results"].values()
    assert "Snippet: Snippet" in selected["original_content"]
