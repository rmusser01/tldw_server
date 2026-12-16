from inspect import Parameter, signature
from typing import get_type_hints

import pytest

from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import filters

EXCLUSIONS = (
    "/tag/",
    "/category/",
    "/author/",
    "/search/",
    "/page/",
    "wp-content",
    "wp-includes",
    "wp-json",
    "wp-admin",
    "login",
    "register",
    "cart",
    "checkout",
    "account",
    ".jpg",
    ".png",
    ".gif",
    ".pdf",
    ".zip",
)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("/article/x", True),
        ("/post/y", True),
        ("/BLOG/story.html", True),
        ("/blog", False),
        ("/blogs/story", False),
        ("/blog/", True),
        ("/article", False),
        ("/post", False),
        ("/weblog/story", False),
        ("/myarticle/title", False),
        ("/posters/item", False),
        ("/docs/x", False),
        ("/news/story", False),
        ("/news/story?next=/post/item", True),
        ("/news/story#/article/item", True),
        ("/blog/story?next=login", False),
        ("https://LOGIN.example.org/post/x", False),
        ("/post/x#checkout", False),
        ("/blog/story.unknown", False),
        ("/blog/story.mp4", False),
        ("http://[broken/blog/x", True),
        ("", False),
        (None, False),
        ("/blog/story.html?next=home", True),
        *((f"/blog/story.html?next={pattern}", False) for pattern in EXCLUSIONS),
    ],
)
def test_selection(url: str | None, allowed: bool) -> None:
    assert legacy.should_scrape_url(url) is allowed


def test_non_string_failure() -> None:
    with pytest.raises(AttributeError):
        legacy.should_scrape_url(1)


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_owner_and_legacy_exports() -> None:
    predicate = filters.should_scrape_url
    assert predicate.__module__ == filters.__name__
    assert legacy.should_scrape_url is predicate
    assert predicate is not filters.is_content_page
    assert legacy.ContentTypeFilter is filters.ContentTypeFilter
    assert legacy.FilterChain is filters.FilterChain
    assert legacy.URLPatternFilter is filters.URLPatternFilter
    params = signature(predicate).parameters
    assert list(params) == ["url"]
    assert params["url"].kind is Parameter.POSITIONAL_OR_KEYWORD
    assert params["url"].default is Parameter.empty
    assert get_type_hints(predicate) == {"url": str, "return": bool}
    assert legacy.should_scrape_url(url="/post/y") is True
    assert predicate(url="/news/story") is False
