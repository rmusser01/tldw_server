"""Characterize the legacy content-page predicate and its public binding."""

from inspect import signature
from typing import get_type_hints

import pytest

from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import filters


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
