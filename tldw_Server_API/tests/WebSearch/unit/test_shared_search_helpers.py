"""Contracts shared by the legacy and production web search entry points."""

import pytest
from bs4 import BeautifulSoup

from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs as live
from tldw_Server_API.app.core.Web_Scraping.search import workflow
from tldw_Server_API.app.core.WebSearch import Web_Search as legacy

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("search", [legacy, live])
@pytest.mark.parametrize(
    ("system", "user", "expected"),
    [
        (None, "", []),
        ("", "q", [{"role": "user", "content": "q"}]),
        ("rules", None, [{"role": "system", "content": "rules"}]),
        ("s", "u", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]),
    ],
)
def test_build_messages(search, system, user, expected):
    assert search._build_messages(system_prompt=system, user_prompt=user) == expected


@pytest.mark.parametrize(("search", "owner"), [(legacy, legacy), (live, workflow)])
def test_summary_resolves_local_analyzer_at_call_time(monkeypatch, search, owner):
    calls = []
    stream = iter(["answer"])

    def analyze(**kwargs):
        calls.append(kwargs)
        return stream

    monkeypatch.setattr(owner, "analyze", analyze)
    assert (
        search.summarize(
            "text", "ask", "provider", None, 0, "rules", True, model_override="chosen", llm_surface="other"
        )
        is stream
    )
    assert calls == [
        {
            "input_data": "text",
            "custom_prompt_arg": "ask",
            "api_name": "provider",
            "api_key": None,
            "temp": 0,
            "system_message": "rules",
            "streaming": True,
            "model_override": "chosen",
            "llm_surface": "web.search",
        }
    ]
    monkeypatch.setattr(owner, "analyze", lambda **kwargs: kwargs["input_data"])
    assert search.summarize(input_data="") == ""


@pytest.mark.parametrize("search", [legacy, live])
def test_html_results_keep_order_and_require_links(search):
    soup = BeautifulSoup(
        '<article class="result"><h3><a href="/a">A</a></h3></article>'
        '<div class="result"><h3>No link</h3></div>'
        '<div class="result"><h3>B</h3><a class="url" href="/b"></a>'
        '<p class="content">Body</p><span class="published_date">Today</span></div>',
        "html.parser",
    )
    assert search.parse_html_search_results_generic(soup) == [
        {"title": "A", "url": "/a", "content": "", "publishedDate": ""},
        {"title": "B", "url": "/b", "content": "Body", "publishedDate": "Today"},
    ]
    assert search.parse_html_search_results_generic(BeautifulSoup("", "html.parser")) == []


def test_selection_and_bing_stay_specific_to_each_module():
    rows = {"1": {"title": "one"}, "2": {"title": "two"}}
    with pytest.raises(ValueError, match="user_review"):
        legacy.review_and_select_results(rows)
    assert live.review_and_select_results(rows, lambda row: row["title"] == "two") == {"2": rows["2"]}
    assert callable(legacy.search_web_bing)
    assert not hasattr(live, "search_web_bing")
