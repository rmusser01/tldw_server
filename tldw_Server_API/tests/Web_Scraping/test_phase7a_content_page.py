"""Characterize the legacy content-page predicate and its public binding."""

from inspect import signature
from types import SimpleNamespace
from typing import get_type_hints
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import filters
from tldw_Server_API.app.core.Web_Scraping.contracts.execution import CrawlOutcome, CrawlReport


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://example.org/news/story", True),
        ("https://example.org/story.HTML?x=1", True),
        ("/story.php", True),
        ("/story.unknown", False),
        ("/file.PDF?download=1", False),
        ("/video.mp4", False),
        ("/images/foo.jpg", False),
        ("/file.zip", False),
        ("/TAG/story", False),
        ("/wp-admin/edit", False),
        ("https://login.example.org/story", False),
        ("/story?next=register", False),
        ("/story#checkout", False),
        ("/cartography", False),
        ("", True),
        ("http://[broken", True),
        # Keep the path allowed so extension filtering cannot mask a missing exclusion.
        ("/story.html?next=/news/", True),
        ("/story.html?next=/tag/", False),
        ("/story.html?next=/category/", False),
        ("/story.html?next=/author/", False),
        ("/story.html?next=/search/", False),
        ("/story.html?next=/page/", False),
        ("/story.html?next=wp-content", False),
        ("/story.html?next=wp-includes", False),
        ("/story.html?next=wp-json", False),
        ("/story.html?next=wp-admin", False),
        ("/story.html?next=login", False),
        ("/story.html?next=register", False),
        ("/story.html?next=cart", False),
        ("/story.html?next=checkout", False),
        ("/story.html?next=account", False),
        ("/story.html?next=.jpg", False),
        ("/story.html?next=.png", False),
        ("/story.html?next=.gif", False),
        ("/story.html?next=.pdf", False),
        ("/story.html?next=.zip", False),
    ],
)
def test_content_page_contract(url: str, allowed: bool) -> None:
    assert legacy.is_content_page(url) is allowed


def test_non_string_failure() -> None:
    with pytest.raises(AttributeError):
        legacy.is_content_page(1)


def test_owner_export_and_bound_default() -> None:
    predicate = filters.is_content_page
    assert legacy.is_content_page is predicate
    params = signature(legacy.scrape_and_convert_with_filter).parameters
    assert params["filter_function"].default is predicate
    params = signature(predicate).parameters
    assert list(params) == ["url"]
    assert params["url"].kind is params["url"].POSITIONAL_OR_KEYWORD
    assert params["url"].default is params["url"].empty
    assert get_type_hints(predicate) == {"url": str, "return": bool}


@pytest.mark.asyncio
async def test_watchlist_sitemap_and_frontpage_fallback(monkeypatch, tmp_path) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced

    base = "https://example.org"

    async def fetch(*, url, **kwargs):
        html = '<a href="/tag/story">Tag</a><a href="/story">Story</a>'
        return SimpleNamespace(status_code=200 if url == base else 404, text=html)

    async def execute(request, *, hooks, **kwargs):
        links = [base + "/tag/story", base + "/news/story"]
        articles = tuple({"url": url, "content": "News"} for url in links if hooks.url_filter(url))
        return CrawlReport(articles, CrawlOutcome("completed", "frontier_exhausted", False))

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr(fetchers, "is_url_allowed_for_tenant", lambda url, tenant_id: True)
    monkeypatch.setattr(http_client, "afetch", fetch)
    monkeypatch.setattr(enhanced, "execute_crawl", execute)
    monkeypatch.setattr(enhanced, "get_database_dir", lambda: str(tmp_path))
    scraper = enhanced.EnhancedWebScraper({})
    monkeypatch.setattr(enhanced, "EnhancedWebScraper", lambda: scraper)
    try:
        assert await fetchers.fetch_site_top_links(base + "/sitemap.xml", method="sitemap") == [base + "/news/story"]
        assert await fetchers.fetch_site_top_links(base, method="auto") == [base + "/story"]
    finally:
        await scraper.stop()


@pytest.mark.asyncio
async def test_service_content_filters_and_url_level_depth() -> None:
    from tldw_Server_API.app.services.enhanced_web_scraping_service import (
        EnhancedWebScraper,
        JobPriority,
        WebScrapingService,
    )

    service = WebScrapingService()
    service.scraper = Mock(spec=EnhancedWebScraper)
    crawl = service.scraper._crawl_report
    crawl.return_value = CrawlReport((), CrawlOutcome("completed", "frontier_exhausted", False))
    base = "https://example.org"
    options = {
        "max_pages": 5,
        "summarize": False,
        "custom_prompt": None,
        "api_name": None,
        "api_key": None,
        "keywords": "",
        "system_prompt": None,
        "temperature": 0,
        "priority": JobPriority.NORMAL,
        "custom_cookies": None,
        "user_agent": None,
        "custom_headers": None,
    }
    await service._scrape_sitemap(base + "/sitemap.xml", **options)
    await service._scrape_recursive(base, max_depth=1, **options)
    await service._scrape_by_url_level(base, url_level=1, **options)
    sitemap, recursive, level = crawl.await_args_list
    for call in (sitemap, recursive, level):
        predicate = call.kwargs["url_filter"]
        assert predicate(base + "/story")
        assert not predicate(base + "/login")
        assert predicate(base + "/news/story") is (call is not level)
    assert recursive.kwargs["options"]["max_depth"] == level.kwargs["options"]["max_depth"] == 1
