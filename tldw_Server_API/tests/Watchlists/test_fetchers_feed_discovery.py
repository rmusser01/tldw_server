"""A web page pasted as a feed should lead the user to the feed it advertises."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Watchlists import fetchers

pytestmark = pytest.mark.unit

PAGE = """<!doctype html><html><head>
<link rel="stylesheet" href="/site.css">
<link rel="alternate" type="application/rss+xml" title="RSS" href="/rss/index.xml">
<link rel='alternate' type='application/atom+xml' href='https://other.example/atom.xml'>
<link rel="alternate" hreflang="de" href="/de/">
<link rel="alternate" type="application/rss+xml" href="/rss/index.xml">
<link rel="alternate" type="application/rss+xml" href="javascript:alert(1)">
</head><body><p>News & views<br></body></html>"""


@pytest.mark.parametrize(
    ("html", "expected"),
    [
        (PAGE, ["https://news.example/rss/index.xml", "https://other.example/atom.xml"]),
        ("<html><head></head></html>", []),
        ("", []),
        ("{not html", []),
    ],
)
def test_discover_feed_links(html, expected):
    assert fetchers.discover_feed_links(html, "https://news.example/") == expected  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
async def test_fetching_a_web_page_reports_its_feeds(monkeypatch, encoding):
    async def fake_afetch(**_kwargs):
        return SimpleNamespace(
            status_code=200,
            headers={"content-type": f"text/html; charset={encoding}"},
            content=PAGE.encode(encoding),
            text=PAGE,
        )

    monkeypatch.setattr(http_client, "afetch", fake_afetch)
    monkeypatch.setattr(fetchers, "is_url_allowed_for_tenant", lambda *_args: True)

    result = await fetchers.fetch_rss_feed("https://news.example/")

    assert result["status"] == 502  # nosec B101 - pytest assertion
    assert result["error"] == "This is a web page, not a feed"  # nosec B101 - pytest assertion
    assert result["feed_links"][0] == "https://news.example/rss/index.xml"  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_broken_xml_is_not_called_a_web_page(monkeypatch):
    async def fake_afetch(**_kwargs):
        return SimpleNamespace(status_code=200, headers={}, text="<rss><channel>")

    monkeypatch.setattr(http_client, "afetch", fake_afetch)
    monkeypatch.setattr(fetchers, "is_url_allowed_for_tenant", lambda *_args: True)

    result = await fetchers.fetch_rss_feed("https://news.example/feed")

    assert result == {"status": 502, "items": [], "error": "Invalid RSS/Atom XML", "feed_links": []}  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_source_test_explains_the_page_and_suggests_its_feed(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import watchlists

    async def fake_afetch(**_kwargs):
        return SimpleNamespace(status_code=200, headers={"content-type": "text/html"}, text=PAGE)

    monkeypatch.setattr(http_client, "afetch", fake_afetch)
    monkeypatch.setattr(fetchers, "is_url_allowed_for_tenant", lambda *_args: True)

    preview = await watchlists._build_source_preview_response(
        source_id=0,
        source_url="https://news.example/",
        source_type="rss",
        settings=None,
        limit=5,
    )

    assert preview.diagnostics.fetch_error == "This is a web page, not a feed"  # nosec B101 - pytest assertion
    assert preview.diagnostics.suggested_feed_urls[0] == "https://news.example/rss/index.xml"  # nosec B101 - pytest assertion
