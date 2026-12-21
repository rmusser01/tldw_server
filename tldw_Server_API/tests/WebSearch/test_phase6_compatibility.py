"""Offline contracts for the WebSearch facade before the provider split."""

import asyncio
from copy import deepcopy
from importlib import import_module
from inspect import iscoroutinefunction, signature
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib, adapter_registry, adapter_utils
from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter
from tldw_Server_API.app.core.Utils import egress
from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs as websearch
from tldw_Server_API.app.core.Web_Scraping import search_support
from tldw_Server_API.app.core.Web_Scraping.outbound_policy import WebOutboundPolicyDecision
from tldw_Server_API.app.core.Web_Scraping.search_providers import kagi

ARTICLE_URL = "https://example.test/article"


@pytest.fixture
def phase6_dns(monkeypatch):
    """Resolve only fixture destinations, leaving outbound policy in place."""

    # Scope the CI policy to the destinations handled by the offline transports.
    hosts = {
        "a.4cdn.org",
        "api.deepseek.com",
        "api.exa.ai",
        "api.firecrawl.dev",
        "api.tavily.com",
        "example.test",
        "google.serper.dev",
        "html.duckduckgo.com",
        "kagi.com",
    }
    # The two lists are unioned. Do not inherit additional hosts from the developer shell.
    monkeypatch.setenv(egress.GLOBAL_ALLOWLIST_ENV, "")
    monkeypatch.setenv(egress.ALLOWLIST_ENV, ",".join(sorted(hosts)))
    monkeypatch.setenv(egress.PROFILENAME, "strict")
    monkeypatch.setenv(egress.BLOCK_PRIVATE_ENV, "1")

    def resolve(host, **_kwargs):
        assert host in hosts
        return ["93.184.216.34"]

    monkeypatch.setattr(egress, "_resolve_host_ips", resolve)


@pytest.fixture
def phase6_config(monkeypatch):
    """Scope the provider config and clear the shared cache on both sides."""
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
    monkeypatch.setattr(search_support, "load_and_log_configs", lambda: config)
    search_support.get_loaded_config.cache_clear()
    try:
        yield config
    finally:
        search_support.get_loaded_config.cache_clear()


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


def test_phase6_dns_confines_requests_to_public_fixture_hosts(phase6_dns, monkeypatch):
    """The offline provider policy must still reject unrelated hosts and private answers."""
    assert egress.evaluate_url_policy("https://api.tavily.com/search").allowed  # nosec B101 -- pytest fixture reachability.
    unrelated = egress.evaluate_url_policy("https://outside.invalid/search")
    assert not unrelated.allowed and unrelated.reason_code == "host_denied"  # nosec B101 -- pytest host confinement.
    monkeypatch.setattr(egress, "_resolve_host_ips", lambda *args, **kwargs: ["127.0.0.1"])
    private = egress.evaluate_url_policy("https://api.tavily.com/search")
    assert not private.allowed and private.reason_code == "address_forbidden"  # nosec B101 -- pytest private IP refusal.


def test_phase6_workflow_exports():
    prefix = search_support.__package__
    dispatch = import_module(f"{prefix}.search.dispatch")
    workflow = import_module(f"{prefix}.search.workflow")
    cases = (
        (dispatch, "perform_websearch", False,
         "(search_engine, search_query, content_country, search_lang, output_lang, result_count, "
         "date_range=None, safesearch=None, site_blacklist=None, exactTerms=None, excludeTerms=None, "
         "filter=None, geolocation=None, search_result_language=None, sort_results_by=None, "
         "search_params=None, site_whitelist=None, google_domain=None)"),
        (dispatch, "process_web_search_results", False, "(search_results: 'dict', search_engine: 'str') -> 'dict'"),
        (workflow, "generate_and_search", False, "(question: 'str', search_params: 'dict') -> 'dict'"),
        (workflow, "analyze_and_aggregate", True,
         "(web_search_results_dict: 'dict', sub_query_dict: 'dict', search_params: 'dict', "
         "cancel_event: 'asyncio.Event | None' = None) -> 'dict'"),
        (workflow, "search_result_relevance", True,
         "(search_results: 'list[dict]', original_question: 'str', sub_questions: 'list[str]', api_endpoint: 'str | None', "
         "cancel_event: 'asyncio.Event | None' = None) -> 'dict[str, dict]'"),
        (workflow, "search_discussions", True,
         "(query: 'str', platforms: 'list[str] | None' = None, max_results: 'int' = 10, "
         "search_engine: 'str' = 'duckduckgo') -> 'list[dict[str, Any]]'"),
        (workflow, "review_and_select_results", False,
         "(web_search_results_dict: 'dict', selector: 'Callable[[dict], bool] | None' = None) -> 'dict'"),
        (workflow, "aggregate_results", False,
         "(relevant_results: 'dict[str, dict]', question: 'str', sub_questions: 'list[str]', "
         "api_endpoint: 'str | None') -> 'FinalAnswerDict'"),
    )
    for owner, name, is_async, expected_signature in cases:
        exported = getattr(websearch, name)
        assert exported is getattr(owner, name)
        assert exported.__module__ == owner.__name__
        assert iscoroutinefunction(exported) is is_async
        assert str(signature(exported)) == expected_signature
    for owner, names in (
        (dispatch, ("search_web_baidu", "search_web_yandex", "parse_yandex_results")),
        (workflow, ("FinalAnswerDict", "initialize_web_search_results_dict", "analyze_question",
                    "summarize", "chat_api_call", "scrape_article")),
    ):
        for name in names:
            assert getattr(websearch, name) is getattr(owner, name)


def test_phase6_kagi_uses_shared_config():
    assert websearch.get_loaded_config is kagi.get_loaded_config is search_support.get_loaded_config
    assert search_support.get_loaded_config.cache_parameters()["maxsize"] == 1
    assert websearch.search_web_kagi is kagi.search_web_kagi
    assert websearch.parse_kagi_results is kagi.parse_kagi_results


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        (websearch.search_web_kagi, "(query: 'str', limit: 'int' = 10) -> 'dict'"),
        (websearch.parse_kagi_results, "(raw_results: 'dict', output_dict: 'dict') -> 'None'"),
    ],
)
def test_phase6_kagi_facade_signature(func, expected):
    from inspect import signature

    assert str(signature(func)) == expected


@pytest.mark.parametrize(
    ("provider", "options", "url", "payload", "timeout", "raw"),
    [
        (
            "tavily",
            {"site_whitelist": ["include.test"], "site_blacklist": ["exclude.test"]},
            "https://api.tavily.com/search",
            {
                "api_key": "fixture-key",
                "query": "fixture",
                "max_results": 2,
                "include_domains": ["include.test"],
                "exclude_domains": ["exclude.test"],
            },
            15.0,
            {"results": [{"url": ARTICLE_URL}]},
        ),
        (
            "exa",
            {
                "content_country": "US",
                "site_whitelist": ["include.test"],
                "site_blacklist": ["exclude.test"],
            },
            "https://api.exa.ai/search",
            {
                "query": "fixture",
                "numResults": 2,
                "text": True,
                "userLocation": "US",
                "includeDomains": ["include.test"],
                "excludeDomains": ["exclude.test"],
            },
            20.0,
            {"results": [{"url": ARTICLE_URL, "text": "Fixture excerpt"}]},
        ),
        (
            "firecrawl",
            {"content_country": "US", "date_range": "qdr:w"},
            "https://api.firecrawl.dev/v2/search",
            {"query": "fixture", "limit": 2, "country": "US", "tbs": "qdr:w"},
            20.0,
            {"data": {"web": [{"url": ARTICLE_URL}]}},
        ),
    ],
)
def test_phase6_json_provider_requests(
    monkeypatch, phase6_config, phase6_dns, provider, options, url, payload, timeout, raw
):
    phase6_config["search_engines"].update(
        tavily_search_api_key="fixture-key",
        exa_search_api_key="fixture-key",
        firecrawl_api_key="fixture-key",
    )
    fixture = deepcopy(raw)
    fetch = Mock(return_value=fixture)
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    result = getattr(websearch, f"search_web_{provider}")("fixture", result_count=2, **options)

    assert result is fixture
    assert result == raw
    fetch.assert_called_once()
    request = fetch.call_args.kwargs
    assert request["method"] == "POST"
    assert request["url"] == url
    assert request["json"] == payload
    assert request["timeout"] == timeout


def test_phase6_deepseek_request(monkeypatch, phase6_config, phase6_dns):
    for env_key in (
        "DEEPSEEK_SEARCH_API_KEY",
        "SEARCH_ENGINE_API_KEY_DEEPSEEK",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_SEARCH_API_URL",
        "SEARCH_ENGINE_API_URL_DEEPSEEK",
        "DEEPSEEK_SEARCH_NEED_CONTENT",
    ):
        monkeypatch.delenv(env_key, raising=False)

    phase6_config["search_engines"]["deepseek_search_api_key"] = "fixture-key"
    raw = {"results": [{"url": ARTICLE_URL, "title": "Fixture", "summary": "Fixture excerpt"}]}
    fixture = deepcopy(raw)
    fake_resp = SimpleNamespace(
        status_code=200,
        headers={"content-type": "application/json"},
        content=b'{"results": []}',
        json=lambda: fixture,
        close=Mock(),
    )
    fetch = Mock(return_value=fake_resp)
    monkeypatch.setattr(http_client, "fetch", fetch)

    result = websearch.search_web_deepseek("fixture", result_count=2)

    assert result is fixture
    assert result == raw
    fetch.assert_called_once()
    request = fetch.call_args.kwargs
    assert request["method"] == "POST"
    assert request["url"] == "https://api.deepseek.com/v1/tools/search"
    assert request["json"] == {"query": "fixture", "count": 2, "need_content": False}
    assert request["timeout"] == 20.0
    assert request["max_response_bytes"] == 2 * 1024 * 1024
    assert request["allow_redirects"] is False
    fake_resp.close.assert_called_once()


@pytest.mark.parametrize("provider", ["tavily", "exa", "firecrawl", "deepseek"])
def test_phase6_json_provider_exports(provider):
    owner = import_module(f"{search_support.__package__}.search_providers.{provider}")
    for name in (f"search_web_{provider}", f"parse_{provider}_results"):
        exported = getattr(websearch, name)
        assert exported is getattr(owner, name)
        assert exported.__module__ == owner.__name__
    assert websearch.extract_domain is owner.extract_domain is search_support.extract_domain
    assert search_support.extract_domain.__module__ == search_support.__name__


@pytest.mark.parametrize("provider", ["google", "brave", "duckduckgo"])
def test_phase6_profiled_provider_exports(provider):
    owner = import_module(f"{search_support.__package__}.search_providers.{provider}")
    for name in (f"search_web_{provider}", f"parse_{provider}_results"):
        exported = getattr(websearch, name)
        assert exported is getattr(owner, name)
        assert exported.__module__ == owner.__name__
    if provider == "brave":
        assert websearch.brave_http_get is owner.brave_http_get


def test_phase6_searx_exports():
    owner = import_module(f"{search_support.__package__}.search_providers.searx")
    for name in ("search_web_searx", "parse_searx_results", "parse_html_search_results_generic"):
        exported = getattr(websearch, name)
        assert exported is getattr(owner, name)
        assert exported.__module__ == owner.__name__
    assert str(signature(websearch.search_web_searx)) == (
        "(search_query, language='auto', time_range='', safesearch=0, pageno=1, "
        "categories='general', searx_url=None, json_mode: 'bool' = False)"
    )


@pytest.mark.parametrize(
    ("explicit", "configured", "first_alias", "second_alias", "expected"),
    [
        ("explicit", "configured", "first", "second", "explicit"),
        ("", "configured", "first", "second", "configured"),
        ("", "", "first", "second", "first"),
        ("", "", "", "second", "second"),
        ("", "", "", "", None),
    ],
    ids=["explicit", "config", "first-alias", "second-alias", "missing"],
)
def test_phase6_serper_config_precedence(
    monkeypatch, phase6_config, phase6_dns, explicit, configured, first_alias, second_alias, expected
):
    def url(value):
        return f"https://example.test/{value}" if value else ""

    phase6_config["search_engines"].update(
        serper_search_api_key=configured,
        serper_search_api_url=url(configured),
    )
    monkeypatch.setenv("SERPER_API_KEY", first_alias)
    monkeypatch.setenv("SERPER_API_URL", url(first_alias))
    monkeypatch.setenv("SEARCH_ENGINE_API_KEY_SERPER", second_alias)
    monkeypatch.setenv("SEARCH_ENGINE_API_URL_SERPER", url(second_alias))
    raw = {"organic": []}
    fetch = Mock(return_value=raw)
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    if expected is None:
        with pytest.raises(ValueError, match="^Please provide a valid Serper API key$"):
            websearch.search_web_serper("fixture")
        fetch.assert_not_called()
        assert websearch.search_web_serper("fixture", serper_api_key="explicit") is raw
        expected_url, expected_key = "https://google.serper.dev/search", "explicit"
    else:
        assert websearch.search_web_serper("fixture", serper_api_key=explicit, serper_api_url=url(explicit)) is raw
        expected_url, expected_key = url(expected), expected

    fetch.assert_called_once()
    request = fetch.call_args.kwargs
    assert request["url"] == expected_url
    assert request["headers"]["X-API-KEY"] == expected_key


def test_phase6_serper_exports():
    owner = import_module(f"{search_support.__package__}.search_providers.serper")
    for name in (
        "search_web_serper",
        "parse_serper_results",
        "_map_serper_date_range",
        "_build_serper_query",
        "_as_list_or_empty",
    ):
        exported = getattr(websearch, name)
        assert exported is getattr(owner, name)
        assert exported.__module__ == owner.__name__
    assert str(signature(websearch.search_web_serper)) == (
        "(search_query: 'str', result_count: 'int' = 10, content_country: 'str | None' = None, "
        "search_lang: 'str | None' = None, output_lang: 'str | None' = None, date_range: 'str | None' = None, "
        "safesearch: 'str | None' = None, site_whitelist: 'list[str] | str | None' = None, "
        "site_blacklist: 'list[str] | str | None' = None, exactTerms: 'str | None' = None, "
        "excludeTerms: 'str | None' = None, serper_api_key: 'str | None' = None, "
        "serper_api_url: 'str | None' = None)"
    )


@pytest.mark.parametrize(
    ("explicit", "configured", "alias", "expected"),
    [
        (False, True, "yes", False),
        ("enabled", True, "yes", False),
        (None, "enabled", "yes", False),
        (None, "yes", "enabled", True),
        (None, None, "yes", True),
        (1, None, "enabled", True),
    ],
    ids=["explicit-false", "explicit-enabled", "config-enabled", "config-yes", "env-yes", "numeric"],
)
def test_phase6_archive_option_precedence(
    monkeypatch, phase6_config, phase6_dns, explicit, configured, alias, expected
):
    phase6_config["search_engines"]["4chan_include_archived"] = configured
    monkeypatch.setenv("FOURCHAN_INCLUDE_ARCHIVED", alias)
    fetch = Mock(return_value=[])
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    params = {"boards": ["g"]}
    if explicit is not None:
        params["include_archived"] = explicit
    result = websearch.search_web_4chan("fixture", search_params=params)

    expected_urls = ["https://a.4cdn.org/g/catalog.json"]
    if expected:
        expected_urls.append("https://a.4cdn.org/g/archive.json")
    assert [call.kwargs["url"] for call in fetch.call_args_list] == expected_urls
    assert result["include_archived"] is expected
    assert "warnings" not in result
    assert "error" not in result


def test_phase6_fourchan_archive_numeric_subclass(monkeypatch, phase6_config, phase6_dns):
    class ArchiveFlag(float):
        def __ne__(self, other):
            return 0

    monkeypatch.setattr(http_client, "fetch_json", Mock(return_value=[]))
    result = websearch.search_web_4chan(
        "fixture", search_params={"boards": ["g"], "include_archived": ArchiveFlag(1)}
    )

    assert result["include_archived"] is True


def test_phase6_fourchan_exports():
    owner = import_module(f"{search_support.__package__}.search_providers.fourchan")
    for name in ("search_web_4chan", "parse_4chan_results"):
        exported = getattr(websearch, name)
        assert exported is getattr(owner, name)
        assert exported.__module__ == owner.__name__
    assert owner.get_loaded_config is search_support.get_loaded_config
    assert str(signature(websearch.search_web_4chan)) == (
        "(search_query: 'str', result_count: 'int' = 10, "
        "search_params: 'dict[str, Any] | None' = None) -> 'dict[str, Any]'"
    )
    assert str(signature(websearch.parse_4chan_results)) == (
        "(fourchan_search_results, web_search_results_dict)"
    )


def test_phase6_kagi_denial_does_not_fetch(monkeypatch, phase6_config):
    decide = Mock(
        return_value=WebOutboundPolicyDecision(
            allowed=False, mode="strict", reason="deny_fixture", stage="provider_request", source="websearch_kagi"
        )
    )
    fetch = Mock()
    monkeypatch.setattr(search_support, "decide_web_outbound_policy_sync", decide)
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    with pytest.raises(ValueError, match="^Blocked by outbound policy: deny_fixture$"):
        websearch.search_web_kagi("fixture")

    decide.assert_called_once_with(
        "https://kagi.com/api/v0/search",
        respect_robots=False,
        source="websearch_kagi",
        stage="provider_request",
    )
    fetch.assert_not_called()


def test_phase6_raw_parse_and_dispatch_are_distinct(monkeypatch, phase6_dns):
    from tldw_Server_API.app.core.Web_Scraping.search_providers import duckduckgo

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

    monkeypatch.setattr(duckduckgo, "fetch", fetch)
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

    from tldw_Server_API.app.core.Web_Scraping.search import workflow

    monkeypatch.setattr(workflow, "scrape_article", capture)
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
