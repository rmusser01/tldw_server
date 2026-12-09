from __future__ import annotations

import configparser
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_search_support_exports_validation_error_and_redacts_deepseek_keys() -> None:
    from tldw_Server_API.app.core.exceptions import JSONDecodeError as CoreJSONDecodeError
    from tldw_Server_API.app.core.Web_Scraping.search_support import (
        _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
        WebSearchValidationError,
        _redact_websearch_log_value,
    )

    err = WebSearchValidationError("query too long")
    assert isinstance(err, ValueError)
    assert CoreJSONDecodeError in _WEBSEARCH_NONCRITICAL_EXCEPTIONS

    redacted = _redact_websearch_log_value(
        {
            "deepseek_api_key": "sk-secret-llm",
            "deepseek_search_api_key": "sk-secret-search",
            "Authorization": "Bearer sk-secret-header",
            "query": "deepseek_search_api_key=sk-secret-inline",
        }
    )
    assert redacted["deepseek_api_key"] == "[REDACTED]"
    assert redacted["deepseek_search_api_key"] == "[REDACTED]"
    assert redacted["Authorization"] == "[REDACTED]"
    assert "sk-secret-inline" not in redacted["query"]


def test_config_txt_leaves_deepseek_search_key_blank_and_defaults_need_content_false() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    cfg_path = repo_root / "tldw_Server_API" / "Config_Files" / "config.txt"
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(cfg_path, encoding="utf-8")

    assert parser.get("Search-Engines", "search_engine_api_key_deepseek") == ""
    assert parser.get("Search-Engines", "search_engine_api_url_deepseek") == (
        "https://api.deepseek.com/v1/tools/search"
    )
    assert parser.get("Search-Engines", "search_engine_deepseek_need_content").lower() == "false"


def test_provider_key_migration_maps_deepseek_search_key() -> None:
    from tldw_Server_API.Config_Files.provider_key_migration import _SEARCH

    assert _SEARCH["search_engine_api_key_deepseek"] == "DEEPSEEK_SEARCH_API_KEY"


def test_load_and_log_configs_populates_deepseek_search_settings() -> None:
    from tldw_Server_API.app.core.config import clear_config_cache, load_and_log_configs

    clear_config_cache()
    default_cfg = load_and_log_configs(environment={})
    assert default_cfg is not None
    default_search = default_cfg["search_engines"]
    assert default_search["deepseek_search_api_key"] == ""
    assert default_search["deepseek_search_api_url"] == "https://api.deepseek.com/v1/tools/search"
    assert default_search["deepseek_search_need_content"].lower() == "false"

    override_cfg = load_and_log_configs(
        environment={
            "DEEPSEEK_SEARCH_API_KEY": "sk-ds-primary",
            "SEARCH_ENGINE_API_KEY_DEEPSEEK": "sk-ds-fallback",
            "DEEPSEEK_SEARCH_API_URL": "https://example.test/v1/tools/search",
            "DEEPSEEK_SEARCH_NEED_CONTENT": "true",
        }
    )
    assert override_cfg is not None
    override_search = override_cfg["search_engines"]
    assert override_search["deepseek_search_api_key"] == "sk-ds-primary"
    assert override_search["deepseek_search_api_url"] == "https://example.test/v1/tools/search"
    assert override_search["deepseek_search_need_content"] == "true"

    alias_cfg = load_and_log_configs(
        environment={"SEARCH_ENGINE_API_KEY_DEEPSEEK": "sk-ds-alias"}
    )
    assert alias_cfg is not None
    assert alias_cfg["search_engines"]["deepseek_search_api_key"] == "sk-ds-alias"


import math
from unittest.mock import Mock

from hypothesis import given, settings, strategies as st


def test_build_deepseek_query_assembles_operators_and_enforces_128_unicode_chars() -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        build_deepseek_query,
    )
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    assembled = build_deepseek_query(
        search_query="  python\nasyncio\tguide ",
        exact_terms='"event loop"',
        site_whitelist="docs.python.org, peps.python.org",
        site_blacklist=["spam.example"],
        exclude_terms="-legacy deprecated",
    )
    assert assembled == (
        'python asyncio guide "event loop" site:docs.python.org site:peps.python.org '
        "-site:spam.example -legacy -deprecated"
    )

    exact_128 = "é" * 128
    assert build_deepseek_query(search_query=exact_128) == exact_128

    with pytest.raises(WebSearchValidationError, match="128-character limit"):
        build_deepseek_query(search_query="é" * 129)

    with pytest.raises(WebSearchValidationError, match="must not be empty"):
        build_deepseek_query(search_query="   \n\t ")


def test_search_web_deepseek_key_url_and_need_content_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds

    for env_key in (
        "DEEPSEEK_SEARCH_API_KEY",
        "SEARCH_ENGINE_API_KEY_DEEPSEEK",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_SEARCH_API_URL",
        "SEARCH_ENGINE_API_URL_DEEPSEEK",
        "DEEPSEEK_SEARCH_NEED_CONTENT",
    ):
        monkeypatch.delenv(env_key, raising=False)

    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    monkeypatch.setattr(
        ds,
        "get_loaded_config",
        lambda: {
            "search_engines": {
                "deepseek_search_api_key": "<deepseek_api_key>",
                "deepseek_search_need_content": "False",
            },
            "deepseek_api": {"api_key": "sk-llm-fallback"},
        },
    )

    fetch = Mock(return_value={"results": []})
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    ds.search_web_deepseek("hello world", result_count=5)
    kwargs = fetch.call_args.kwargs
    assert kwargs["url"] == "https://api.deepseek.com/v1/tools/search"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-llm-fallback"
    assert kwargs["json"] == {"query": "hello world", "count": 5, "need_content": False}
    assert kwargs["timeout"] == 20.0
    assert kwargs["max_bytes"] == 2 * 1024 * 1024

    # Dedicated env key overrides fallback; need_content=True raises timeout & max_bytes
    monkeypatch.setenv("DEEPSEEK_SEARCH_API_KEY", "sk-search-env")
    monkeypatch.setenv("DEEPSEEK_SEARCH_NEED_CONTENT", "true")
    fetch.reset_mock()
    ds.search_web_deepseek("hello world", result_count=3)
    kwargs = fetch.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer sk-search-env"
    assert kwargs["json"]["need_content"] is True
    assert kwargs["timeout"] == 30.0
    assert kwargs["max_bytes"] == 10 * 1024 * 1024


def test_search_web_deepseek_missing_key_raises_plain_value_error_not_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    for env_key in ("DEEPSEEK_SEARCH_API_KEY", "SEARCH_ENGINE_API_KEY_DEEPSEEK", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setattr(ds, "get_loaded_config", lambda: {"search_engines": {}})

    with pytest.raises(ValueError, match="DeepSeek API key") as exc_info:
        ds.search_web_deepseek("hello")
    assert not isinstance(exc_info.value, WebSearchValidationError)


def test_search_web_deepseek_validates_count_ori_question_and_localization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    fetch = Mock(return_value={"results": []})
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    with pytest.raises(WebSearchValidationError, match="between 1 and 50"):
        ds.search_web_deepseek("ok", result_count=True, deepseek_api_key="sk-test")  # type: ignore[arg-type]
    with pytest.raises(WebSearchValidationError, match="between 1 and 50"):
        ds.search_web_deepseek("ok", result_count=51, deepseek_api_key="sk-test")
    with pytest.raises(WebSearchValidationError, match="ori_question"):
        ds.search_web_deepseek("ok", ori_question="x" * 129, deepseek_api_key="sk-test")
    with pytest.raises(WebSearchValidationError, match="IP address"):
        ds.search_web_deepseek("ok", localization="US", deepseek_api_key="sk-test")

    ds.search_web_deepseek(
        "ok",
        result_count=4,
        ori_question="What is ok?",
        localization="2001:db8::1",
        deepseek_api_key="sk-test",
    )
    assert fetch.call_args.kwargs["json"] == {
        "query": "ok",
        "count": 4,
        "need_content": False,
        "ori_question": "What is ok?",
        "localization": "2001:db8::1",
    }


def test_parse_deepseek_results_maps_summary_snippet_content_and_scores() -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        parse_deepseek_results,
    )

    raw = {
        "results": [
            {
                "title": "DeepSeek Docs",
                "url": "https://api-docs.deepseek.com/guides/search",
                "snippet": "Short UI snippet",
                "summary": "Longer LLM summary text",
                "content": "",
                "rerank_score": 2.75,
            },
            {
                "title": "Full Content Page",
                "url": "https://example.org/page",
                "snippet": "Brief snippet",
                "summary": "Medium summary",
                "content": "# Full Markdown Content",
                "rerank_score": float("nan"),
            },
        ]
    }
    out: dict = {"results": []}
    parse_deepseek_results(raw, out)
    assert out["total_results_found"] == 2
    assert out["results"][0]["content"] == "Longer LLM summary text"
    assert out["results"][0]["metadata"]["snippet"] == "Short UI snippet"
    assert out["results"][0]["metadata"]["relevance_score"] == 2.75
    assert out["results"][0]["metadata"]["source"] == "api-docs.deepseek.com"
    assert out["results"][1]["content"] == "# Full Markdown Content"
    assert out["results"][1]["metadata"]["summary"] == "Medium summary"
    assert out["results"][1]["metadata"]["relevance_score"] is None

    malformed_out: dict = {"results": []}
    parse_deepseek_results({"results": "not-a-list"}, malformed_out)
    assert malformed_out["processing_error"] is not None


@settings(max_examples=50, deadline=None)
@given(
    query=st.text(max_size=160),
    exact=st.one_of(st.none(), st.text(max_size=40)),
    exclude=st.one_of(st.none(), st.text(max_size=40)),
)
def test_hypothesis_build_deepseek_query_invariants(
    query: str, exact: str | None, exclude: str | None
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        build_deepseek_query,
    )
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    try:
        built = build_deepseek_query(
            search_query=query, exact_terms=exact, exclude_terms=exclude
        )
    except WebSearchValidationError:
        return
    assert 1 <= len(built) <= 128
    assert built == built.strip()
    assert "\r" not in built and "\n" not in built


@settings(max_examples=50, deadline=None)
@given(
    payload=st.one_of(
        st.none(),
        st.text(),
        st.integers(),
        st.dictionaries(
            st.text(max_size=20),
            st.one_of(
                st.none(),
                st.text(max_size=40),
                st.lists(
                    st.one_of(
                        st.none(),
                        st.text(max_size=20),
                        st.dictionaries(
                            st.sampled_from(["title", "url", "snippet", "summary", "content", "rerank_score"]),
                            st.one_of(st.none(), st.text(max_size=40), st.floats(), st.booleans()),
                        ),
                    ),
                    max_size=5,
                ),
            ),
            max_size=5,
        ),
    )
)
def test_hypothesis_parse_deepseek_results_never_crashes(payload: object) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        parse_deepseek_results,
    )

    out: dict = {"results": []}
    parse_deepseek_results(payload, out)
    for item in out.get("results", []):
        score = item["metadata"]["relevance_score"]
        assert score is None or (isinstance(score, float) and math.isfinite(score))


def test_dispatch_deepseek_propagates_validation_and_egress_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
    from tldw_Server_API.app.core.Web_Scraping.search import dispatch

    # Validation error preserves safe message + error_type
    val_out = dispatch.perform_websearch("deepseek", "a" * 129, "US", "en", "en", 5)
    assert val_out["error_type"] == "validation_error"
    assert "128-character limit" in val_out["processing_error"]

    # Transport-level EgressPolicyError maps cleanly to outbound policy message
    monkeypatch.setattr(
        dispatch,
        "search_web_deepseek",
        Mock(side_effect=EgressPolicyError("Private IP blocked")),
    )
    egress_out = dispatch.perform_websearch("deepseek", "valid query", "US", "en", "en", 5)
    assert "Blocked by outbound policy:" in egress_out["processing_error"]

    # HTTP 401 / 429 / 5xx NetworkError does not leak API key or crash
    for status_msg in (
        "HTTP 401 Unauthorized",
        "HTTP 429 Too Many Requests",
        "HTTP 502 Bad Gateway",
    ):
        monkeypatch.setattr(
            dispatch,
            "search_web_deepseek",
            Mock(side_effect=NetworkError(status_msg)),
        )
        net_out = dispatch.perform_websearch("deepseek", "valid query", "US", "en", "en", 5)
        assert net_out == {"processing_error": "Error performing web search"}


def test_generate_and_search_passes_ori_question_without_mutating_caller_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search import workflow

    calls: list[dict] = []

    def fake_perform_websearch(**kwargs):
        calls.append(kwargs)
        return {"results": [{"title": "T", "url": "https://example.com", "content": "C", "metadata": {}}]}

    monkeypatch.setattr(workflow, "perform_websearch", fake_perform_websearch)
    monkeypatch.setattr(workflow, "analyze_question", lambda *_a, **_kw: {"sub_questions": ["sub one"]})
    monkeypatch.setattr(workflow.time, "sleep", lambda _s: None)

    caller_params = {
        "engine": "deepseek",
        "content_country": "US",
        "search_lang": "en",
        "output_lang": "en",
        "result_count": 5,
        "subquery_generation": True,
        "subquery_generation_llm": "openai",
    }
    workflow.generate_and_search("Short root question?", caller_params)

    assert "deepseek_ori_question" not in caller_params
    assert calls[0]["search_params"].get("deepseek_ori_question") is None
    assert calls[1]["search_params"].get("deepseek_ori_question") == "Short root question?"


def test_generate_and_search_marks_validation_error_type_when_all_queries_fail_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search import workflow

    monkeypatch.setattr(
        workflow,
        "perform_websearch",
        lambda **_kwargs: {
            "processing_error": "DeepSeek search query exceeds the 128-character limit (150 characters)",
            "error_type": "validation_error",
        },
    )
    out = workflow.generate_and_search(
        "x" * 150,
        {
            "engine": "deepseek",
            "content_country": "US",
            "search_lang": "en",
            "output_lang": "en",
            "result_count": 5,
            "subquery_generation": False,
        },
    )
    assert out["web_search_results_dict"]["error_type"] == "validation_error"
    assert "128-character limit" in out["web_search_results_dict"]["error"]
