from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.source_validation import (
    ForumSourcesDisabledError,
    SourceValidationError,
    create_or_attach_source_non_clobbering,
    normalize_and_validate_source_url,
    validate_group_parent,
    validate_http_url,
    validate_source_settings,
)


def _make_shared_dbs(tmp_path, *user_ids: str) -> list[WatchlistsDatabase]:
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared_watchlists.db"))
    )
    return [WatchlistsDatabase(user_id=uid, backend=backend) for uid in user_ids]


@pytest.mark.unit
def test_validate_http_url_accepts_http_https_and_rejects_unsafe_schemes() -> None:
    assert validate_http_url("http://example.com/feed") == "http://example.com/feed"
    assert validate_http_url("  https://example.com/rss.xml  ") == "https://example.com/rss.xml"
    for bad in (
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://example.com/feed",
        "",
        "   ",
        "not-a-url",
        "https://",
        "https:///missing-host",
        "http://:80",
    ):
        with pytest.raises(SourceValidationError):
            validate_http_url(bad)


@pytest.mark.unit
def test_normalize_and_validate_source_url_youtube_and_forum(monkeypatch: pytest.MonkeyPatch) -> None:
    canonical, normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/channel/UC12345", "rss"
    )
    assert canonical == "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345"
    assert normalized is True

    pl_canonical, pl_normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/playlist?list=PL999", "rss"
    )
    assert pl_canonical == "https://www.youtube.com/feeds/videos.xml?playlist_id=PL999"
    assert pl_normalized is True

    user_canonical, user_normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/user/GoogleDevelopers", "rss"
    )
    assert user_canonical == "https://www.youtube.com/feeds/videos.xml?user=GoogleDevelopers"
    assert user_normalized is True

    already_canonical, already_normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345", "rss"
    )
    assert already_canonical == "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345"
    assert already_normalized is False

    with pytest.raises(SourceValidationError, match="invalid_youtube_rss_url"):
        normalize_and_validate_source_url("https://www.youtube.com/watch?v=abc", "rss")

    monkeypatch.delenv("WATCHLIST_FORUMS_ENABLED", raising=False)
    with pytest.raises(ForumSourcesDisabledError, match="forum_sources_disabled"):
        normalize_and_validate_source_url("https://forum.example.com", "forum")

    monkeypatch.setenv("WATCHLIST_FORUMS_ENABLED", "true")
    forum_url, forum_normalized = normalize_and_validate_source_url("https://forum.example.com", "forum")
    assert forum_url == "https://forum.example.com"
    assert forum_normalized is False

    with pytest.raises(SourceValidationError, match="invalid_source_type"):
        normalize_and_validate_source_url("https://example.com/feed.xml", "podcast")


@pytest.mark.unit
def test_validate_source_settings_bounds_list_url_and_selectors() -> None:
    assert validate_source_settings(None) == {}
    with pytest.raises(SourceValidationError, match="settings_must_be_object"):
        validate_source_settings(["not", "a", "dict"])
    with pytest.raises(SourceValidationError, match="settings_too_large"):
        validate_source_settings({"blob": "x" * 20000}, max_bytes=16384)
    with pytest.raises(SourceValidationError, match="scrape_rules_must_be_object"):
        validate_source_settings({"scrape_rules": "invalid"})
    with pytest.raises(SourceValidationError):
        validate_source_settings({"scrape_rules": {"list_url": "file:///etc/hosts"}})
    with pytest.raises(SourceValidationError):
        validate_source_settings({"scrape_rules": {"list_url": "javascript:alert(1)"}})
    with pytest.raises(SourceValidationError, match="invalid_scrape_rules"):
        validate_source_settings({"scrape_rules": {"entry_selector": "xpath://div[[["}})

    valid_settings = {"scrape_rules": {"list_url": "https://example.com/list", "entry_selector": "css:article"}}
    assert validate_source_settings(valid_settings) == valid_settings


@pytest.mark.unit
def test_validate_group_parent_ownership_cycle_and_clear(tmp_path) -> None:
    db1, db2 = _make_shared_dbs(tmp_path, "1", "2")
    g1 = db1.create_group("Root", None, None)
    g2 = db1.create_group("Child", None, g1.id)
    g3 = db1.create_group("Grandchild", None, g2.id)
    other = db2.create_group("OtherUser", None, None)

    assert validate_group_parent(db1, group_id=g2.id, parent_group_id=g1.id) == g1.id
    assert validate_group_parent(db1, group_id=g2.id, parent_group_id=None) is None

    with pytest.raises(SourceValidationError, match="group_self_parent"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g1.id)
    with pytest.raises(SourceValidationError, match="group_parent_cycle"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g2.id)
    with pytest.raises(SourceValidationError, match="group_parent_cycle"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g3.id)
    with pytest.raises(KeyError, match="parent_group_not_found"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=other.id)

    renamed = db1.update_group(g2.id, {"name": "Child Renamed"})
    assert renamed.name == "Child Renamed"
    assert renamed.parent_group_id == g1.id

    cleared = db1.update_group(g2.id, {"parent_group_id": None})
    assert cleared.parent_group_id is None


@pytest.mark.unit
def test_create_or_attach_source_non_clobbering_merges_metadata(tmp_path) -> None:
    (db,) = _make_shared_dbs(tmp_path, "1")
    wl1 = db.create_watchlist(name="WL 1")
    wl2 = db.create_watchlist(name="WL 2")
    g1 = db.create_group("G1", None, None)
    g2 = db.create_group("G2", None, None)

    row1, created1 = create_or_attach_source_non_clobbering(
        db,
        name="Feed A",
        url="https://example.com/feed.xml",
        source_type="rss",
        tags=["tech"],
        group_ids=[g1.id],
        watchlist_id=wl1.id,
    )
    assert created1 is True
    assert set(row1.tags) == {"tech"}
    assert set(db.get_source_group_ids(row1.id)) == {g1.id}

    row2, created2 = create_or_attach_source_non_clobbering(
        db,
        name="Feed A Duplicate",
        url="https://example.com/feed.xml",
        source_type="rss",
        tags=["ai"],
        group_ids=[g2.id],
        watchlist_id=wl2.id,
    )
    assert created2 is False
    assert row2.id == row1.id
    assert set(row2.tags) == {"tech", "ai"}
    assert set(db.get_source_group_ids(row2.id)) == {g1.id, g2.id}
    assert set(db.list_source_watchlist_ids(row2.id)) == {wl1.id, wl2.id}


@pytest.mark.asyncio
@pytest.mark.unit
async def test_fetch_rss_feed_extracts_rss_and_atom_feed_title(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Watchlists import fetchers

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <title>Example Tech News</title>
      <item><title>Story 1</title><link>https://example.com/1</link><description>&lt;b&gt;Hi&lt;/b&gt;</description></item>
    </channel></rss>"""

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Example Atom Feed</title>
      <entry><title>Entry 1</title><link rel="alternate" href="https://example.com/e1"/><id>urn:1</id><updated>2026-12-07T00:00:00Z</updated></entry>
    </feed>"""

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self.status_code = 200
            self.headers = {}
            self.text = body

        async def aclose(self) -> None:
            return None

    bodies = iter([rss_xml, atom_xml])

    async def _fake_afetch(**kwargs):
        return _FakeResp(next(bodies))

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed_for_tenant", lambda url, tenant_id: True)
    monkeypatch.setattr("tldw_Server_API.app.core.http_client.afetch", _fake_afetch)

    rss_res = await fetchers.fetch_rss_feed("https://example.com/rss.xml", tenant_id="tenant-a")
    assert rss_res["status"] == 200
    assert rss_res["feed_title"] == "Example Tech News"
    assert len(rss_res["items"]) == 1

    atom_res = await fetchers.fetch_rss_feed("https://example.com/atom.xml", tenant_id="tenant-a")
    assert atom_res["status"] == 200
    assert atom_res["feed_title"] == "Example Atom Feed"
    assert len(atom_res["items"]) == 1


@pytest.mark.asyncio
@pytest.mark.unit
async def test_fetch_site_top_links_enforces_tenant_egress_on_base_and_sitemap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import EnhancedWebScraper

    checked: list[tuple[str, str]] = []

    def _deny_all(url: str, tenant_id: str) -> bool:
        checked.append((url, tenant_id))
        return False

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed_for_tenant", _deny_all)

    urls = await fetchers.fetch_site_top_links(
        "https://blocked.example.com",
        top_n=5,
        method="frontpage",
        tenant_id="tenant-x",
    )
    assert urls == []
    assert ("https://blocked.example.com", "tenant-x") in checked

    # Now allow base_url + /robots.txt, return cross-origin Sitemap: in robots.txt, and verify scrape_sitemap is NOT called
    checked.clear()
    scrape_sitemap_calls: list[str] = []

    def _allow_site_only(url: str, tenant_id: str) -> bool:
        checked.append((url, tenant_id))
        return url.startswith("https://site.example")

    class _FakeResp:
        def __init__(self, status_code: int, text: str) -> None:
            self.status_code = status_code
            self.text = text

        async def aclose(self) -> None:
            return None

    async def _fake_afetch(*, method: str, url: str, **kwargs):
        if url == "https://site.example/robots.txt":
            return _FakeResp(200, "User-agent: *\nSitemap: https://evil.other/sitemap.xml\n")
        if url == "https://site.example/sitemap.xml":
            return _FakeResp(404, "")
        if url == "https://site.example":
            return _FakeResp(200, "<html><body><a href='/2026/12/07/story-one'>Story</a></body></html>")
        return _FakeResp(404, "")

    async def _fake_scrape_sitemap(self, sitemap_url: str, **kwargs):
        scrape_sitemap_calls.append(sitemap_url)
        return []

    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed_for_tenant", _allow_site_only)
    monkeypatch.setattr("tldw_Server_API.app.core.http_client.afetch", _fake_afetch)
    monkeypatch.setattr(EnhancedWebScraper, "scrape_sitemap", _fake_scrape_sitemap)

    discovered = await fetchers.fetch_site_top_links(
        "https://site.example",
        top_n=5,
        method="auto",
        tenant_id="tenant-y",
    )
    assert scrape_sitemap_calls == []
    assert ("https://evil.other/sitemap.xml", "tenant-y") in checked
    assert ("https://site.example/robots.txt", "tenant-y") in checked
    assert ("https://site.example/sitemap.xml", "tenant-y") in checked
    assert isinstance(discovered, list)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_build_source_preview_rss_discovery_clamp_timeout_and_sanitize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from tldw_Server_API.app.core.Watchlists import fetchers, source_preview

    # 1. strip_html_to_text sanitization
    assert source_preview.strip_html_to_text("<p>Hello <b>world</b> &amp; friends</p>", max_chars=400) == (
        "Hello world & friends"
    )
    assert source_preview.strip_html_to_text("<div>   Alpha   Beta   Gamma  </div>", max_chars=10) == "Alpha Beta"
    assert source_preview.strip_html_to_text(None) == ""

    # 2. RSS feed_title + suggested_feed_urls propagation
    async def _fake_fetch_rss(url: str, **kwargs):
        return {
            "status": 200,
            "feed_title": "Security Brief",
            "items": [{"title": "Alert", "url": "https://sec.example.com/a", "summary": "<p>Hello <b>world</b></p>"}],
            "feed_links": ["https://sec.example.com/atom.xml"],
        }

    monkeypatch.setattr(source_preview, "fetch_rss_feed", _fake_fetch_rss)
    rss_preview = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://sec.example.com/rss.xml",
        source_type="rss",
        settings={},
        limit=5,
        tenant_id="tenant-1",
    )
    assert rss_preview.feed_title == "Security Brief"
    assert rss_preview.diagnostics is not None
    assert rss_preview.diagnostics.suggested_feed_urls == ["https://sec.example.com/atom.xml"]

    # 3. Site discovery passes tenant_id to fetch_site_top_links
    discovery_calls: list[dict[str, object]] = []

    async def _fake_top_links(base_url: str, *, top_n: int = 10, method: str = "frontpage", tenant_id: str = "default"):
        discovery_calls.append({"base_url": base_url, "top_n": top_n, "method": method, "tenant_id": tenant_id})
        return ["https://news.example.com/post-1"]

    monkeypatch.setattr(source_preview, "fetch_site_top_links", _fake_top_links)
    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: True)
    offline = await source_preview.build_source_preview(
        source_id=0, source_url="https://news.example.com", source_type="site", settings={}, limit=5,
    )
    assert discovery_calls == []
    assert offline.diagnostics is not None
    assert offline.diagnostics.fetch_mode == "test_mode"
    assert offline.items[0].url == "https://news.example.com/test-item-1"

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    site_preview = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://news.example.com",
        source_type="site",
        settings={"top_n": 3, "discover_method": "auto"},
        limit=5,
        tenant_id="tenant-disc",
    )
    assert discovery_calls == [
        {"base_url": "https://news.example.com", "top_n": 3, "method": "auto", "tenant_id": "tenant-disc"}
    ]
    assert site_preview.total == 1
    assert site_preview.items[0].url == "https://news.example.com/post-1"

    # 4. clamp_scrape_pages=True strips pagination on shallow copy without mutating caller's dict
    seen_rules: list[dict[str, object]] = []

    async def _fake_scrape_rules(*, base_url: str, rules: dict, tenant_id: str = "default", fetch_diagnostics=None):
        seen_rules.append(dict(rules))
        return [{"title": "Post", "url": "https://news.example.com/p1", "summary": "S"}]

    caller_rules = {
        "list_url": "https://news.example.com/list",
        "entry_selector": "css:article",
        "link_selector": "css:a::attr(href)",
        "pagination": {"next_selector": "css:a.next::attr(href)", "max_pages": 5},
    }
    caller_settings = {"scrape_rules": caller_rules}
    monkeypatch.setattr(source_preview, "fetch_site_items_with_rules", _fake_scrape_rules)
    await source_preview.build_source_preview(
        source_id=0,
        source_url="https://news.example.com",
        source_type="site",
        settings=caller_settings,
        limit=5,
        tenant_id="tenant-clamp",
        clamp_scrape_pages=True,
    )
    assert "pagination" in caller_rules
    assert caller_rules["pagination"]["max_pages"] == 5
    assert "pagination" not in seen_rules[0]

    # 5. timeout_seconds is enforced cleanly via asyncio.wait_for and recorded in diagnostics.fetch_error
    async def _slow_fetch_rss(url: str, **kwargs):
        await asyncio.sleep(0.2)
        return {"status": 200, "items": []}

    monkeypatch.setattr(source_preview, "fetch_rss_feed", _slow_fetch_rss)
    timed_out = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://slow.example.com/rss.xml",
        source_type="rss",
        settings={},
        limit=5,
        tenant_id="tenant-t",
        timeout_seconds=0.02,
    )
    assert timed_out.total == 0
    assert timed_out.diagnostics is not None
    assert timed_out.diagnostics.fetch_error is not None
    assert "timed out" in timed_out.diagnostics.fetch_error.lower()

    # 6. Unsafe scrape_rules.list_url scheme rejected with SourceValidationError
    with pytest.raises(SourceValidationError):
        await source_preview.build_source_preview(
            source_id=0,
            source_url="https://news.example.com",
            source_type="site",
            settings={"scrape_rules": {"list_url": "javascript:alert(1)", "entry_selector": "css:article"}},
            limit=5,
        )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_build_source_preview_normalizes_uppercase_source_type_and_sanitizes_html(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Watchlists import source_preview

    # Entity-escaped HTML, script/style blocks, HTML comments, and plain-text comparisons
    assert source_preview.strip_html_to_text("&lt;p&gt;Hello &lt;b&gt;world&lt;/b&gt;&lt;/p&gt;") == "Hello world"
    assert (
        source_preview.strip_html_to_text(
            "<style>.x{color:red}</style><!-- hidden comment --><p>Keep me</p>"
            "<script>alert('xss')</script>&lt;script&gt;alert(2)&lt;/script&gt;"
        )
        == "Keep me"
    )
    assert source_preview.strip_html_to_text("<p>Check: 2 &lt; 3 and 4 &gt; 1</p>") == "Check: 2 < 3 and 4 > 1"
    assert source_preview.strip_html_to_text("Math 2 < 3 and x < y stays intact") == "Math 2 < 3 and x < y stays intact"

    async def _fake_fetch_rss(url: str, **kwargs):
        return {
            "status": 200,
            "feed_title": "Upper Case Feed",
            "items": [{"title": "Story", "url": "https://sec.example.com/1", "summary": "Body"}],
            "feed_links": [],
        }

    monkeypatch.setattr(source_preview, "fetch_rss_feed", _fake_fetch_rss)
    preview = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://sec.example.com/rss.xml",
        source_type="RSS",
        settings={},
        limit=5,
    )
    assert preview.total == 1
    assert preview.items[0].source_type == "rss"


@pytest.mark.unit
def test_check_url_allowed_for_tenant_fails_closed_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Watchlists import fetchers

    fallback_calls: list[str] = []

    def _boom(url: str, tenant_id: str) -> bool:
        raise RuntimeError("egress policy backend unavailable")

    def _allow_global(url: str) -> bool:
        fallback_calls.append(url)
        return True

    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed_for_tenant", _boom)
    monkeypatch.setattr("tldw_Server_API.app.core.Security.egress.is_url_allowed", _allow_global)
    monkeypatch.setattr(fetchers, "is_url_allowed", _allow_global)

    assert fetchers._check_url_allowed_for_tenant("https://example.com/feed.xml", "tenant-a") is False
    assert fallback_calls == []

    monkeypatch.setattr(fetchers, "is_url_allowed_for_tenant", _boom)
    assert fetchers._check_url_allowed_for_tenant("https://example.com/feed.xml", "tenant-b") is False
    assert fallback_calls == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_fetch_site_top_links_same_origin_netloc_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import EnhancedWebScraper

    class _FakeResp:
        def __init__(self, status_code: int, text: str) -> None:
            self.status_code = status_code
            self.text = text

        async def aclose(self) -> None:
            return None

    async def _fake_afetch(*, method: str, url: str, **kwargs):
        if url.lower() == "https://example.com/robots.txt":
            return _FakeResp(200, "User-agent: *\nSitemap: https://example.com/sitemap.xml\n")
        return _FakeResp(404, "")

    scraped_sitemaps: list[str] = []

    async def _fake_scrape_sitemap(self, sitemap_url: str, **kwargs):
        scraped_sitemaps.append(sitemap_url)
        return [{"url": "https://ExAmPlE.com/2026/12/07/story-one"}]

    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr(fetchers, "is_url_allowed_for_tenant", lambda url, tenant_id: True)
    monkeypatch.setattr("tldw_Server_API.app.core.http_client.afetch", _fake_afetch)
    monkeypatch.setattr(EnhancedWebScraper, "scrape_sitemap", _fake_scrape_sitemap)

    urls = await fetchers.fetch_site_top_links(
        "https://Example.COM",
        top_n=5,
        method="auto",
        tenant_id="tenant-case",
    )
    assert scraped_sitemaps == ["https://example.com/sitemap.xml"]
    assert urls == ["https://ExAmPlE.com/2026/12/07/story-one"]


@pytest.mark.unit
def test_validate_source_settings_typeerror_and_check_selectors_false() -> None:
    with pytest.raises(SourceValidationError, match="invalid_scrape_rules"):
        validate_source_settings({"scrape_rules": {"entry_selector": 123}})

    draft_invalid = {
        "scrape_rules": {
            "list_url": "https://example.com/list",
            "entry_selector": "xpath://div[[[",
        }
    }
    with pytest.raises(SourceValidationError, match="invalid_scrape_rules"):
        validate_source_settings(draft_invalid)

    assert validate_source_settings(draft_invalid, check_selectors=False) == draft_invalid

    with pytest.raises(SourceValidationError, match="settings_too_large"):
        validate_source_settings(draft_invalid, max_bytes=32, check_selectors=False)

    with pytest.raises(SourceValidationError):
        validate_source_settings(
            {"scrape_rules": {"list_url": "file:///etc/hosts", "entry_selector": "xpath://div[[["}},
            check_selectors=False,
        )


@pytest.mark.asyncio
@pytest.mark.unit
async def test_build_source_preview_custom_max_bytes_timeout_guards_and_whitespace_list_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Watchlists import source_preview

    async def _fake_fetch_rss(url: str, **kwargs):
        return {"status": 200, "feed_title": "Custom Limit Feed", "items": [], "feed_links": []}

    monkeypatch.setattr(source_preview, "fetch_rss_feed", _fake_fetch_rss)

    large_settings = {"blob": "x" * 20000}
    with pytest.raises(SourceValidationError, match="settings_too_large"):
        await source_preview.build_source_preview(
            source_id=0,
            source_url="https://example.com/rss.xml",
            source_type="rss",
            settings=large_settings,
            limit=5,
        )

    ok_preview = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://example.com/rss.xml",
        source_type="rss",
        settings=large_settings,
        limit=5,
        max_settings_bytes=32768,
    )
    assert ok_preview.feed_title == "Custom Limit Feed"

    for bad_timeout in (True, False, float("nan"), float("inf"), float("-inf"), 0, -1.5):
        with pytest.raises(SourceValidationError, match="invalid_timeout_seconds"):
            await source_preview.build_source_preview(
                source_id=0,
                source_url="https://example.com/rss.xml",
                source_type="rss",
                settings={},
                limit=5,
                timeout_seconds=bad_timeout,
            )

    seen_calls: list[tuple[str, dict[str, object]]] = []

    async def _fake_scrape_rules(*, base_url: str, rules: dict, tenant_id: str = "default", fetch_diagnostics=None):
        seen_calls.append((base_url, dict(rules)))
        return []

    monkeypatch.setattr(source_preview, "fetch_site_items_with_rules", _fake_scrape_rules)
    whitespace_rules = {"list_url": "   ", "entry_selector": "xpath://div[[["}
    draft_preview = await source_preview.build_source_preview(
        source_id=0,
        source_url="https://news.example.com/feed-page",
        source_type="site",
        settings={"scrape_rules": whitespace_rules},
        limit=5,
    )
    assert seen_calls == [("https://news.example.com/feed-page", {"entry_selector": "xpath://div[[["})]
    assert whitespace_rules["list_url"] == "   "
    assert draft_preview.diagnostics is not None
    assert any("entry_selector" in err for err in draft_preview.diagnostics.selector_errors)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize("fail", [False, True])
async def test_watchlist_discovery_uses_disposable_fingerprint_history(monkeypatch, tmp_path, fail):
    """Unowned discovery must never consult or poison persisted article history."""
    from tldw_Server_API.app.core.Watchlists import fetchers
    from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced

    monkeypatch.setattr(enhanced, "get_database_dir", lambda: tmp_path)
    monkeypatch.setattr(fetchers, "_is_test_mode", lambda: False)
    monkeypatch.setattr(fetchers, "_check_url_allowed_for_tenant", lambda *_args: True)
    persisted = enhanced.ContentDeduplicator()
    persisted.add_content("local", "material")
    paths = []
    seen = []

    async def discover(self, url, **kwargs):
        paths.append(self.deduplicator.storage_path)
        seen.append(self.deduplicator.check_and_record(url, "material"))
        if fail:
            raise ValueError("discovery interrupted")
        return [{"url": url}]

    monkeypatch.setattr(enhanced.EnhancedWebScraper, "scrape_sitemap", discover)
    url = "https://example.com/sitemap.xml"
    await fetchers.fetch_site_top_links(url, method="sitemap")
    assert seen == [False]
    assert not paths[0].parent.exists()
    assert persisted.is_duplicate(url, "material")
