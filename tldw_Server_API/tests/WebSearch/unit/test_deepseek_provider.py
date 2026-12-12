from __future__ import annotations

import configparser
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.unit


def _make_fetch_response(
    payload: object,
    *,
    status_code: int = 200,
    content_type: str = "application/json",
    content: bytes | None = None,
    json_exc: Exception | None = None,
) -> SimpleNamespace:
    if content is None:
        try:
            content = json.dumps(payload).encode("utf-8")
        except (TypeError, ValueError):
            content = b"{}"

    def _json() -> object:
        if json_exc is not None:
            raise json_exc
        return payload

    return SimpleNamespace(
        status_code=status_code,
        headers={"content-type": content_type} if content_type else {},
        content=content,
        json=_json,
        close=Mock(),
    )


def _clear_deepseek_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in (
        "DEEPSEEK_SEARCH_API_KEY",
        "SEARCH_ENGINE_API_KEY_DEEPSEEK",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_SEARCH_API_URL",
        "SEARCH_ENGINE_API_URL_DEEPSEEK",
        "DEEPSEEK_SEARCH_NEED_CONTENT",
    ):
        monkeypatch.delenv(env_key, raising=False)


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

    _clear_deepseek_env(monkeypatch)
    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    monkeypatch.setattr(
        ds,
        "get_loaded_config",
        lambda: {
            "search_engines": {
                "deepseek_search_api_key": "<deepseek_api_key>",
                "deepseek_search_api_url": "https://cfg.example.test/v1/tools/search",
                "deepseek_search_need_content": "False",
            },
            "deepseek_api": {"api_key": "sk-llm-fallback"},
        },
    )

    responses: list[SimpleNamespace] = []

    def fake_fetch(**_kwargs: object) -> SimpleNamespace:
        resp = _make_fetch_response({"results": []})
        responses.append(resp)
        return resp

    fetch = Mock(side_effect=fake_fetch)
    monkeypatch.setattr(http_client, "fetch", fetch)

    ds.search_web_deepseek("hello world", result_count=5)
    kwargs = fetch.call_args.kwargs
    assert kwargs["url"] == "https://cfg.example.test/v1/tools/search"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-llm-fallback"
    assert kwargs["json"] == {"query": "hello world", "count": 5, "need_content": False}
    assert kwargs["timeout"] == 20.0
    assert kwargs["max_response_bytes"] == 2 * 1024 * 1024
    assert kwargs["allow_redirects"] is False
    responses[-1].close.assert_called_once()

    # Dedicated env key + URL alias + need_content override
    monkeypatch.setenv("SEARCH_ENGINE_API_KEY_DEEPSEEK", "sk-search-alias")
    monkeypatch.setenv("SEARCH_ENGINE_API_URL_DEEPSEEK", "https://alias-env.example.test/v1/tools/search")
    monkeypatch.setenv("DEEPSEEK_SEARCH_NEED_CONTENT", "true")
    fetch.reset_mock()
    ds.search_web_deepseek("hello world", result_count=3)
    kwargs = fetch.call_args.kwargs
    assert kwargs["url"] == "https://alias-env.example.test/v1/tools/search"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-search-alias"
    assert kwargs["json"]["need_content"] is True
    assert kwargs["timeout"] == 30.0
    assert kwargs["max_response_bytes"] == 10 * 1024 * 1024

    # Primary env vars beat aliases and config; explicit args beat everything
    monkeypatch.setenv("DEEPSEEK_SEARCH_API_KEY", "sk-search-primary")
    monkeypatch.setenv("DEEPSEEK_SEARCH_API_URL", "https://primary-env.example.test/v1/tools/search")
    fetch.reset_mock()
    ds.search_web_deepseek("hello world", result_count=2)
    kwargs = fetch.call_args.kwargs
    assert kwargs["url"] == "https://primary-env.example.test/v1/tools/search"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-search-primary"

    fetch.reset_mock()
    ds.search_web_deepseek(
        "hello world",
        result_count=2,
        need_content=False,
        deepseek_api_key="sk-explicit",
        deepseek_api_url="https://explicit.example.test/v1/tools/search",
    )
    kwargs = fetch.call_args.kwargs
    assert kwargs["url"] == "https://explicit.example.test/v1/tools/search"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-explicit"
    assert kwargs["json"]["need_content"] is False


def test_search_web_deepseek_real_outbound_policy_blocks_loopback_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds

    _clear_deepseek_env(monkeypatch)
    for key in ("EGRESS_ALLOWLIST", "EGRESS_DENYLIST", "WORKFLOWS_EGRESS_ALLOWLIST", "WORKFLOWS_EGRESS_DENYLIST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")
    monkeypatch.setattr(ds, "get_loaded_config", lambda: {"search_engines": {}})
    fetch = Mock()
    monkeypatch.setattr(http_client, "fetch", fetch)

    with pytest.raises(ValueError, match="Blocked by outbound policy:"):
        ds.search_web_deepseek(
            "hello",
            deepseek_api_key="sk-test",
            deepseek_api_url="http://127.0.0.1/v1/tools/search",
        )
    fetch.assert_not_called()


def test_search_web_deepseek_fails_closed_on_http_errors_and_invalid_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.exceptions import JSONDecodeError as CoreJSONDecodeError
    from tldw_Server_API.app.core.exceptions import NetworkError
    from tldw_Server_API.app.core.Web_Scraping.search import dispatch
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds

    _clear_deepseek_env(monkeypatch)
    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    monkeypatch.setattr(ds, "get_loaded_config", lambda: {"search_engines": {}})
    monkeypatch.setenv("DEEPSEEK_SEARCH_API_KEY", "sk-secret-do-not-leak")

    for status_code in (401, 429, 502):
        resp = _make_fetch_response(
            {"error": {"message": "secret-body-token"}},
            status_code=status_code,
        )
        monkeypatch.setattr(http_client, "fetch", Mock(return_value=resp))

        with pytest.raises(NetworkError, match=f"DeepSeek search HTTP {status_code}") as exc_info:
            ds.search_web_deepseek("hello")
        assert "sk-secret-do-not-leak" not in str(exc_info.value)
        assert "secret-body-token" not in str(exc_info.value)
        resp.close.assert_called_once()

        dispatched = dispatch.perform_websearch("deepseek", "hello", "US", "en", "en", 5)
        assert dispatched == {"processing_error": "Error performing web search"}

    # Non-JSON Content-Type
    html_resp = _make_fetch_response({}, content_type="text/html", content=b"<html></html>")
    monkeypatch.setattr(http_client, "fetch", Mock(return_value=html_resp))
    with pytest.raises(CoreJSONDecodeError, match="not application/json"):
        ds.search_web_deepseek("hello")
    html_resp.close.assert_called_once()

    # Oversized body (belt-and-suspenders when fetch is mocked)
    big_resp = _make_fetch_response({"results": []}, content=b"x" * (2 * 1024 * 1024 + 1))
    monkeypatch.setattr(http_client, "fetch", Mock(return_value=big_resp))
    with pytest.raises(CoreJSONDecodeError, match="exceeds max_bytes"):
        ds.search_web_deepseek("hello")
    big_resp.close.assert_called_once()

    # Non-dict JSON payload (e.g. list [])
    list_resp = _make_fetch_response([])
    monkeypatch.setattr(http_client, "fetch", Mock(return_value=list_resp))
    with pytest.raises(CoreJSONDecodeError, match="must be a JSON object"):
        ds.search_web_deepseek("hello")
    list_resp.close.assert_called_once()
    assert dispatch.perform_websearch("deepseek", "hello", "US", "en", "en", 5) == {
        "processing_error": "Error performing web search"
    }

    # Invalid JSON payload
    bad_json_resp = _make_fetch_response({}, json_exc=ValueError("bad json"))
    monkeypatch.setattr(http_client, "fetch", Mock(return_value=bad_json_resp))
    with pytest.raises(CoreJSONDecodeError, match="invalid JSON"):
        ds.search_web_deepseek("hello")
    bad_json_resp.close.assert_called_once()


def test_search_web_deepseek_need_content_invalid_server_config_vs_caller_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Web_Scraping.search import dispatch
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    _clear_deepseek_env(monkeypatch)
    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    fetch = Mock()
    monkeypatch.setattr(http_client, "fetch", fetch)

    # Caller typo -> WebSearchValidationError (HTTP 422 / validation_error)
    monkeypatch.setattr(ds, "get_loaded_config", lambda: {"search_engines": {}})
    with pytest.raises(WebSearchValidationError, match="need_content must be a boolean"):
        ds.search_web_deepseek("hello", need_content="maybe", deepseek_api_key="sk-test")
    caller_dispatched = dispatch.perform_websearch(
        "deepseek",
        "hello",
        "US",
        "en",
        "en",
        5,
        search_params={"deepseek_need_content": "maybe"},
    )
    assert caller_dispatched["error_type"] == "validation_error"

    # Env typo -> plain ValueError (NOT WebSearchValidationError)
    monkeypatch.setenv("DEEPSEEK_SEARCH_NEED_CONTENT", "maybe")
    with pytest.raises(ValueError, match="need_content") as env_exc:
        ds.search_web_deepseek("hello", deepseek_api_key="sk-test")
    assert not isinstance(env_exc.value, WebSearchValidationError)
    assert dispatch.perform_websearch("deepseek", "hello", "US", "en", "en", 5) == {
        "processing_error": "Error performing web search"
    }

    # Config typo -> plain ValueError (NOT WebSearchValidationError)
    monkeypatch.delenv("DEEPSEEK_SEARCH_NEED_CONTENT", raising=False)
    monkeypatch.setattr(
        ds,
        "get_loaded_config",
        lambda: {"search_engines": {"deepseek_search_need_content": "maybe"}},
    )
    with pytest.raises(ValueError, match="need_content") as cfg_exc:
        ds.search_web_deepseek("hello", deepseek_api_key="sk-test")
    assert not isinstance(cfg_exc.value, WebSearchValidationError)
    fetch.assert_not_called()


def test_search_web_deepseek_missing_key_raises_plain_value_error_not_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    _clear_deepseek_env(monkeypatch)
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

    _clear_deepseek_env(monkeypatch)
    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    monkeypatch.setattr(ds, "get_loaded_config", lambda: {"search_engines": {}})
    fetch = Mock(return_value=_make_fetch_response({"results": []}))
    monkeypatch.setattr(http_client, "fetch", fetch)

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


def test_oversized_rerank_score_preserves_results() -> None:
    """An out-of-range score must not discard this result or later results."""
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        parse_deepseek_results,
    )

    out: dict = {}
    parse_deepseek_results(
        {
            "results": [
                {"title": "First", "rerank_score": 10**400},
                {"title": "Second", "rerank_score": 0.5},
            ]
        },
        out,
    )
    assert [
        (item["title"], item["metadata"]["relevance_score"]) for item in out["results"]
    ] == [("First", None), ("Second", 0.5)]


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

    error_only_out: dict = {"results": []}
    parse_deepseek_results({"error": "upstream timeout"}, error_only_out)
    assert error_only_out["processing_error"] == "Error processing DeepSeek results: provider error"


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
