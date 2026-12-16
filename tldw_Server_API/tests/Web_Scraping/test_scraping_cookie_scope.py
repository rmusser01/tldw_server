"""Cookie ownership and destination checks using inert fixtures and local transports."""

from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import web_scraping
from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as enhanced
from tldw_Server_API.app.core.Web_Scraping.orchestration.article_browser import GuardedArticleBrowser
from tldw_Server_API.tests.Web_Scraping.test_phase5_default_batch import BASE, HTML
from tldw_Server_API.tests.Web_Scraping.test_phase5_default_batch import batch as batch

pytestmark = pytest.mark.unit
HOST = urlsplit(BASE).netloc


@pytest.fixture
def multi(monkeypatch, batch):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: False)
    batch.scraper.cookie_manager.add_cookies(HOST, [{"shared": "unassigned"}])
    return batch


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["single", "batch", "sitemap", "recursive"])
async def test_multi_user_requests_do_not_inherit_legacy_jar(multi, path):
    scraper = multi.scraper
    scraper.cookie_manager.for_owner("23").add_cookies(HOST, [{"profile": "first"}])
    scraper.cookie_manager.for_owner("42").add_cookies(HOST, [{"profile": "second"}])
    options = {"custom_cookies": [{"explicit": "mine"}]}
    try:
        if path == "sitemap":
            multi.body = "<urlset/>"
            await scraper.scrape_sitemap(BASE + "index.xml", user_id="23", **options)
        elif path == "recursive":
            multi.body = HTML.replace("</body>", '<a href="/article/second">next</a></body>')
            await scraper.recursive_scrape(BASE + "start", max_pages=2, user_id="23", **options)
        else:
            urls = [BASE + "one", BASE + "two"] if path == "batch" else [BASE + "one"]
            await scraper._batch_report(urls, user_id="23", options=options)
        assert len(multi.calls) >= (2 if path in {"batch", "recursive"} else 1)
        for _, kwargs in multi.calls:
            assert kwargs["cookies"] == {"explicit": "mine", "profile": "first"}
    finally:
        await scraper.stop()


@pytest.mark.asyncio
async def test_owner_snapshot_survives_reload_and_has_no_anonymous_fallback(multi):
    scraper = multi.scraper
    manager = scraper.cookie_manager
    manager.for_owner("23").add_cookies(HOST, [{"profile": "first"}])
    manager.for_owner("42").add_cookies(HOST, [{"profile": "second"}])
    scraper.cookie_manager = enhanced.CookieManager(manager.storage_path)
    try:
        for index, (owner, expected) in enumerate([("23", "first"), ("42", "second"), ("24", None), (None, None)]):
            await scraper._batch_report([BASE + str(index)], user_id=owner)
            assert (multi.calls[-1][1].get("cookies") or {}) == ({"profile": expected} if expected else {})
    finally:
        await scraper.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["beautifulsoup", "playwright"])
@pytest.mark.parametrize(
    "scheme, path, allowed",
    [("https", "/article/one", True), ("http", "/article", False), ("https", "/articles", False)],
)
async def test_reloaded_scope_on_fake_transports(batch, monkeypatch, backend, scheme, path, allowed):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    scraper = batch.scraper
    manager = scraper.cookie_manager
    scoped = {
        "name": "sample",
        "value": "fresh",
        "path": "/article",
        "secure": True,
        "expires": 4102444800,
        "httpOnly": True,
    }
    manager.add_cookies(HOST, [scoped, {"name": "past", "value": "old", "expires": 1}, {"plain": "legacy"}])
    scraper.cookie_manager = enhanced.CookieManager(manager.storage_path)
    browser = []

    async def close():
        pass

    async def rendered(self, url, profile, limits):
        browser.extend(profile.custom_cookies)
        return HTML

    scraper._browser = SimpleNamespace(close=close)
    monkeypatch.setattr(GuardedArticleBrowser, "acquire", rendered)
    try:
        options = {
            "custom_cookies": [
                {"name": "other", "value": "outside", "domain": "elsewhere.invalid"},
                {"name": "gone", "value": "old", "expires": 0},
                {"caller": "present"},
            ]
        }
        await scraper._batch_report([f"{scheme}://{HOST}{path}"], method=backend, options=options)
        expected = {"plain": "legacy", "caller": "present"}
        if allowed:
            expected["sample"] = "fresh"
        if backend == "playwright":
            assert {item["name"]: item["value"] for item in browser} == expected
            if allowed:
                assert {**scoped, "domain": HOST} in browser
        else:
            assert batch.calls[0][1]["cookies"] == expected
    finally:
        await scraper.stop()


@pytest.mark.parametrize("reverse", [False, True])
def test_most_specific_applicable_domain_and_path_win(tmp_path, monkeypatch, reverse):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    scraper = enhanced.EnhancedWebScraper(config={})
    scraper.cookie_manager = enhanced.CookieManager(tmp_path / "jar.json")
    scraper.deduplicator = enhanced.ContentDeduplicator(tmp_path / "hashes.json")
    records = [
        (
            "example.test",
            [
                {"name": "choice", "value": "root", "domain": ".example.test"},
                {"name": "parent", "value": "included", "domain": ".example.test"},
                {"name": "host", "value": "local", "domain": "example.test", "hostOnly": True},
                {"plain": "local"},
            ],
        ),
        (
            "sub.example.test",
            [
                {"name": "choice", "value": "exact", "path": "/part"},
                {"name": "choice", "value": "general"},
            ],
        ),
    ]
    for domain, cookies in reversed(records) if reverse else records:
        scraper.cookie_manager.add_cookies(domain, cookies)
    assert scraper._build_cookie_map("https://sub.example.test/part", None) == {"choice": "exact", "parent": "included"}
    assert scraper._build_cookie_map("https://sub.example.test/partial", None) == {
        "choice": "general",
        "parent": "included",
    }
    assert scraper._build_cookie_map("https://notexample.test/", None) is None


def test_cookie_management_is_admin_only_owner_local_exact_and_redacted(multi, monkeypatch):
    app = FastAPI()
    app.include_router(web_scraping.router)
    user = SimpleNamespace(id=23, role="user")
    app.dependency_overrides[web_scraping.get_request_user] = lambda: user
    service = SimpleNamespace(scraper=multi.scraper, _initialized=True)
    monkeypatch.setattr(web_scraping._enhanced_web_scraping_service, "get_web_scraping_service", lambda: service)
    path = "/web-scraping/cookies/example.test"
    records = [{"name": "sample", "value": "private-one", "domain": ".example.test"}, {"plain": "private-two"}]
    with TestClient(app) as client:
        assert client.get(path).status_code == client.post(path, json=records).status_code == 403
        user.role = "admin"
        assert client.post(path, json=records).status_code == 200
        response = client.get(path)
        assert response.status_code == 200
        assert response.json()["cookie_count"] == 2
        assert "private" not in response.text
        assert client.get("/web-scraping/cookies/sub.example.test").json()["cookies"] == []
        user.id = 42
        assert client.get(path).json()["cookies"] == []


@pytest.mark.asyncio
async def test_lightweight_redirect_rechecks_cookie_path():
    from tldw_Server_API.app.core.Web_Scraping.orchestration.article import _run_article
    from tldw_Server_API.app.core.Web_Scraping.runtime import FetchResponse
    from tldw_Server_API.tests.Web_Scraping.test_phase4_article_orchestration import URL, _allowed_target, _harness

    target = URL + "s"
    harness = _harness(
        fetch_outcomes=[
            FetchResponse(URL, 302, {"location": target}, "", "httpx"),
            FetchResponse(target, 200, {}, HTML, "httpx"),
        ]
    )
    harness.evaluate_target.side_effect = [_allowed_target(), _allowed_target(target)]
    await _run_article(
        URL, [{"name": "sample", "value": "first", "path": "/article"}], True, dependencies=harness.dependencies
    )
    assert [dict(request.cookies) for request in harness.fetch.requests] == [{"sample": "first"}, {}]


def test_explicit_uri_host_only_and_bad_expiry_are_conservative():
    from tldw_Server_API.app.core.Web_Scraping.cookie_scope import browser_cookies, select_cookies

    origin = "https://example.test/parent/page"
    records = [
        {"name": "scoped", "value": "first", "url": origin},
        {"name": "expired", "value": "past", "expirationDate": 1},
        {"name": "invalid", "value": "ignored", "expires": "invalid"},
    ]
    assert browser_cookies(origin, select_cookies(origin, records)) == [
        {"name": "scoped", "value": "first", "domain": "example.test", "path": "/parent", "secure": True}
    ]
    assert not select_cookies("https://example.test/other", records)
    assert not select_cookies("https://child.example.test/parent", records)
    assert not select_cookies("http://example.test/parent", records)
    assert not select_cookies("https://other.test/", [{"simple": "seed"}], base_url=origin)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["beautifulsoup", "playwright"])
async def test_fake_transports_exclude_parent_host_only_and_retain_child_scope(monkeypatch, tmp_path, backend):
    from tldw_Server_API.app.core.Web_Scraping.orchestration import article
    from tldw_Server_API.tests.Web_Scraping.phase5_fakes import bind_enhanced_capabilities
    from tldw_Server_API.tests.Web_Scraping.test_phase4_article_orchestration import URL, _harness

    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    scraper = enhanced.EnhancedWebScraper(config={})
    scraper.cookie_manager = enhanced.CookieManager(tmp_path / "jar.json")
    scraper.deduplicator = enhanced.ContentDeduplicator(tmp_path / "hashes.json")
    scraper.cookie_manager.add_cookies(
        "example.com",
        [
            {"name": "host", "value": "local", "domain": "example.com", "hostOnly": True},
            {"name": "domain", "value": "included", "domain": ".example.com", "secure": True, "path": "/article"},
        ],
    )
    harness = _harness(backend="playwright" if backend == "playwright" else "httpx")
    monkeypatch.setattr(article, "_build_default_dependencies", lambda *_args: harness.dependencies)
    bind_enhanced_capabilities(scraper, harness.dependencies)

    async def close():
        pass

    scraper._browser = SimpleNamespace(close=close)
    url = URL.replace("example.com", "sub.example.com")
    try:
        await scraper._batch_report([url], method=backend)
        if backend == "playwright":
            profile = harness.browser.calls[0][1]
            assert profile.custom_cookies == (
                {"name": "domain", "value": "included", "domain": ".example.com", "secure": True, "path": "/article"},
            )
        else:
            assert harness.fetch.requests[0].cookies == {"domain": "included"}
    finally:
        await scraper.stop()
