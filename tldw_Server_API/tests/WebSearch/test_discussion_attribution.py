"""Search filters and provenance must use the same requested platform domains."""

import pytest

from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs
from tldw_Server_API.app.core.Web_Scraping.search import workflow

pytestmark = pytest.mark.unit


async def test_discussions_match_only_requested_hostnames(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = [
        "https://example.com/reddit.com/comments",
        "https://example.org/?source=news.ycombinator.com",
        "https://notreddit.com/",
        "https://reddit.com.example.com/",
        "https://stackoverflow.com/questions",
        "https://REDDIT.com.:443/thread",
        "https://old.reddit.com/thread",
        "https://news.ycombinator.com/item?id=123",
        "https://reddit.com/over-limit",
    ]
    queries = []

    def search(**kwargs: object) -> dict:
        queries.append(kwargs["search_query"])
        return {"results": [{"url": url, "title": str(i), "snippet": f"text {i}"} for i, url in enumerate(urls)]}

    monkeypatch.setattr(workflow, "perform_websearch", search)
    docs = await WebSearch_APIs.search_discussions("topic", ["reddit", "HN", "hackernews"], max_results=8)
    assert [item["platform"] for item in docs] == ["unknown"] * 5 + ["reddit", "reddit", "hackernews"]  # nosec B101
    assert queries == ["topic (site:reddit.com OR site:news.ycombinator.com)"]  # nosec B101
    expected = [(url, str(i), f"text {i}") for i, url in enumerate(urls[:8])]
    assert [(d["url"], d["title"], d["content"]) for d in docs] == expected  # nosec B101


async def test_malformed_urls_do_not_discard_discussion_text(monkeypatch: pytest.MonkeyPatch) -> None:
    urls = ["", "https://[invalid", "https://reddit.com:bad/", None, "https://news.ycombinator.com/item"]
    rows = [{"url": url, "content": str(i) * 510} for i, url in enumerate(urls)]
    monkeypatch.setattr(workflow, "perform_websearch", lambda **_kwargs: {"results": rows})
    docs = await WebSearch_APIs.search_discussions("topic", ["HN", "reddit"])
    assert [item["platform"] for item in docs] == ["unknown"] * 4 + ["hackernews"]  # nosec B101
    assert [item["content"] for item in docs] == [str(i) * 500 for i in range(5)]  # nosec B101


async def test_discussion_snippets_survive_missing_provider_text(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"url": "https://reddit.com/", "content": None, "snippet": "top", "metadata": {"snippet": "meta"}},
        {"url": None, "content": "", "metadata": {"snippet": "m" * 501}},
        {"url": "https://example.com/", "content": "original", "snippet": "other"},
        {"url": "https://example.org/", "content": None, "snippet": None, "metadata": None},
    ]
    monkeypatch.setattr(workflow, "perform_websearch", lambda **_kwargs: {"results": rows})
    docs = await WebSearch_APIs.search_discussions("topic", ["reddit"])
    assert [item["content"] for item in docs] == ["top", "m" * 500, "original", ""]  # nosec B101
    assert [item["platform"] for item in docs] == ["reddit", "unknown", "unknown", "unknown"]  # nosec B101


@pytest.mark.parametrize("limit", [0, -1])
async def test_nonpositive_discussion_limit_skips_search(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    def unexpected_search(**_kwargs: object) -> None:
        pytest.fail("A nonpositive result limit should not dispatch a search")

    monkeypatch.setattr(workflow, "perform_websearch", unexpected_search)
    assert await WebSearch_APIs.search_discussions("topic", ["HN"], max_results=limit) == []  # nosec B101
