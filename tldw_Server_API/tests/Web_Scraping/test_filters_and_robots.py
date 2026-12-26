from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Web_Scraping.filters import (
    ContentTypeFilter,
    DomainFilter,
    RobotsFilter,
    URLPatternFilter,
)


@pytest.mark.unit
def test_domain_and_content_filters():
    df = DomainFilter(allowed={"example.com"}, blocked={"blocked.com"})
    cf = ContentTypeFilter()
    pf = URLPatternFilter(include_patterns=["/docs/"], exclude_patterns=["/admin/"])

    assert df.apply("https://example.com/docs/index.html") is True
    assert df.apply("https://sub.example.com/docs/") is True
    assert df.apply("https://blocked.com/") is False

    assert cf.apply("https://example.com/index.html") is True
    assert cf.apply("https://example.com/file.pdf") is False

    assert pf.apply("https://example.com/docs/page") is True
    assert pf.apply("https://example.com/admin/panel") is False
    # include gating if include patterns present
    assert pf.apply("https://example.com/other/path") is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_robots_filter_mocked(monkeypatch):
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.app.core.Web_Scraping import filters as filt_mod

    monkeypatch.setattr(egress, "evaluate_url_policy", lambda url: egress.URLPolicyResult(True))

    # Provide a deterministic robots.txt that disallows everything
    def fake_http_fetch(url, method="GET", backend="httpx", timeout=5.0, allow_redirects=True):
        return {
            "status": 200,
            "text": "User-agent: *\nDisallow: /\n",
        }

    monkeypatch.setattr(filt_mod, "http_fetch", fake_http_fetch, raising=False)

    rf = RobotsFilter(user_agent="TestBot/1.0", ttl_seconds=1)
    assert await rf.allowed("https://example.com/private") is False
    result = await rf.check("https://example.com/private")
    assert not result.allowed
    assert result.status == "disallowed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_robots_filter_reports_egress_error_when_policy_evaluation_fails(monkeypatch):
    from tldw_Server_API.app.core.Security import egress as eg

    def raise_eval_error(_url):
        raise RuntimeError("boom")

    monkeypatch.setattr(eg, "evaluate_url_policy", raise_eval_error, raising=False)

    rf = RobotsFilter(user_agent="TestBot/1.0", ttl_seconds=1)
    assert await rf.allowed("https://example.com/private") is False
    result = await rf.check("https://example.com/private")

    assert result.allowed is False
    assert result.status == "egress_error"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_public_robots_redirect_denied_before_network(monkeypatch):
    from tldw_Server_API.app.core import http_client as hc
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.app.core.Web_Scraping import filters
    from tldw_Server_API.tests.http_client.test_http_client_simple_response_limits import (
        _StreamingHTTPXClient,
        _StreamingResponse,
    )

    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "false")
    monkeypatch.setenv("HTTP_ALLOW_CROSS_HOST_REDIRECTS", "true")
    monkeypatch.setattr(egress, "_resolve_host_ips", lambda *_args, **_kwargs: ["93.184.216.34"])
    _StreamingHTTPXClient.instances = []
    _StreamingHTTPXClient.responses = [
        _StreamingResponse(
            "https://example.com/robots.txt",
            [],
            status_code=302,
            headers={"Location": "https://user:secret@127.0.0.1/robots.txt"},
        )
    ]
    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=_StreamingHTTPXClient))
    monkeypatch.setattr(filters, "http_fetch", hc.fetch)
    with egress.public_url_policy_scope():
        result = await RobotsFilter(user_agent="test", credential_free=True).check(
            "https://example.com/article", fail_open=False
        )
    assert result.allowed is False
    assert len(_StreamingHTTPXClient.instances) == 1
    assert [call["url"] for call in _StreamingHTTPXClient.instances[0].stream_calls] == [
        "https://93.184.216.34/robots.txt"
    ]
    request = _StreamingHTTPXClient.instances[0].stream_calls[0]
    assert request["headers"]["Host"] == "example.com"
    assert request["extensions"]["sni_hostname"] == "example.com"
    assert request["cookies"] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_public_robots_uses_fresh_bounded_cookie_free_negotiation(monkeypatch):
    from tldw_Server_API.app.core.Web_Scraping import filters

    calls = []

    def fetch(*args, **kwargs):
        calls.append((args, kwargs))
        return {"status": 200, "text": "User-agent: *\nAllow: /\n"}

    monkeypatch.setattr(filters, "http_fetch", fetch)
    result = await RobotsFilter(user_agent="test", credential_free=True).check(
        "https://example.com/article", skip_egress_check=True, fail_open=False
    )
    assert result.allowed is True
    assert calls[0][0] == ("https://example.com/robots.txt",)
    assert calls[0][1]["trust_env"] is False
    assert calls[0][1]["max_response_bytes"] == 1_000_000
    assert "cookies" not in calls[0][1]
    assert "method" not in calls[0][1]
    assert calls[0][1]["headers"]["Accept-Language"] == "en-US,en;q=0.9"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_public_robots_pins_every_redirect_and_preserves_logical_host(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc
    from tldw_Server_API.app.core.Security import egress
    from tldw_Server_API.app.core.Web_Scraping import filters

    requests = []
    dispatched_hosts = []
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "example.com,robots.example")
    monkeypatch.setenv("HTTP_ALLOW_CROSS_HOST_REDIRECTS", "true")
    monkeypatch.setattr(
        egress, "_resolve_host_ips", lambda host, **kwargs: ["93.184.216.34"] if host == "example.com" else ["8.8.8.8"]
    )

    def send(request):
        requests.append(request)
        dispatched_hosts.append(request.url.host)
        if len(requests) == 1:
            return httpx.Response(
                302, headers={"Location": "https://robots.example/allow.txt", "Set-Cookie": "secret=server-session"}
            )
        return httpx.Response(200, stream=httpx.ByteStream(b"User-agent: *\nAllow: /\n"))

    def client_factory(**kwargs):
        return httpx.Client(transport=httpx.MockTransport(send), **kwargs)

    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=client_factory))
    monkeypatch.setattr(filters, "http_fetch", hc.fetch)
    with egress.public_url_policy_scope():
        result = await RobotsFilter(user_agent="test", credential_free=True).check(
            "https://example.com/article", fail_open=False
        )
    assert result.allowed is True
    assert dispatched_hosts == ["93.184.216.34", "8.8.8.8"]
    assert [request.headers["Host"] for request in requests] == ["example.com", "robots.example"]
    assert [request.extensions["sni_hostname"] for request in requests] == ["example.com", "robots.example"]
    assert all("Cookie" not in request.headers for request in requests)


@pytest.mark.unit
def test_domain_filter_blocks_userinfo_and_port_bypass_variants():
    from tldw_Server_API.app.core.Web_Scraping.url_utils import without_default_port

    assert without_default_port("HTTPS", "example.com:0443") == "example.com"
    assert without_default_port("http", "example.com:080") == "example.com"
    assert without_default_port("https", "example.com:") == "example.com"
    assert without_default_port("https", "[::1]:443") == "[::1]"
    assert without_default_port("https", "user@example.com:0443") == "user@example.com"

    df_scoped = DomainFilter(allowed={"example.com"}, blocked={"admin.example.com"}, include_subdomains=True)
    assert df_scoped.apply("https://x@admin.example.com/secret") is False
    assert df_scoped.apply("https://admin.example.com:0443/secret") is False
    assert df_scoped.apply("https://admin.example.com:/secret") is False
    assert df_scoped.apply("https://admin.example.com:8080/secret") is False
    assert df_scoped.apply("https://example.com:/docs") is True
    assert df_scoped.apply("https://example.com:0443/docs") is True

    df_external = DomainFilter(allowed=None, blocked={"evil.com"}, include_subdomains=True)
    for blocked_url in (
        "https://x@evil.com/secret",
        "https://evil.com:/secret",
        "https://evil.com:0443/secret",
        "https://evil.com:8080/secret",
        "https://sub.evil.com:8443/secret",
    ):
        assert df_external.apply(blocked_url) is False
    assert df_external.apply("https://example.com:notaport/docs") is False


@pytest.mark.unit
def test_domain_filter_ipv6_port_scoping_and_without_default_port_edge_cases():
    from tldw_Server_API.app.core.Web_Scraping.filters import is_content_page, should_scrape_url
    from tldw_Server_API.app.core.Web_Scraping.url_utils import normalize_for_crawl, without_default_port

    # Unbracketed IPv6 and malformed multi-colon authorities must not be corrupted
    assert without_default_port("http", "fe80::80") == "fe80::80"
    assert without_default_port("http", "::") == "::"
    assert without_default_port("https", "2001:db8::443") == "2001:db8::443"
    assert without_default_port("https", "example.com:80:443") == "example.com:80:443"
    assert without_default_port("https", "example.com:foo:") == "example.com:foo:"
    assert without_default_port("https", "evil.com:08080") == "evil.com:8080"
    assert normalize_for_crawl("https://example.com:0443/docs", "https://example.com") == "https://example.com/docs"

    # IPv6 allowed and blocked (bracketed and unbracketed)
    assert DomainFilter(blocked={"[::1]"}).apply("https://[::1]/secret") is False
    assert DomainFilter(blocked={"::1"}).apply("https://[::1]/secret") is False
    assert DomainFilter(blocked={"::1"}).apply("https://[::1]:8080/secret") is False
    assert DomainFilter(allowed={"[::1]"}).apply("https://[::1]/docs") is True
    assert DomainFilter(allowed={"[::1]"}).apply("https://[::1]:443/docs") is True
    assert DomainFilter(allowed={"[::1]"}).apply("https://[::1]:8080/docs") is False
    assert DomainFilter(allowed={"[::1]:8080"}).apply("https://[::1]:08080/docs") is True

    # Port-scoped blocked entries and default-port equivalence
    assert DomainFilter(blocked={"evil.com:8080"}).apply("https://evil.com:08080/secret") is False
    assert DomainFilter(blocked={"evil.com:443"}).apply("https://evil.com/secret") is False
    assert DomainFilter(blocked={"evil.com:443"}).apply("https://evil.com:443/secret") is False
    assert DomainFilter(blocked={"evil.com:"}).apply("https://evil.com/secret") is False

    # Unqualified allowed entries must not admit arbitrary non-default ports
    assert DomainFilter(allowed={"example.com"}).apply("https://example.com:8080/internal") is False
    assert DomainFilter(allowed={"example.com:8443"}).apply("https://example.com:8443/internal") is True

    # Legacy helpers delegate extension filtering to ContentTypeFilter without substring false positives
    assert is_content_page("https://example.com/docs.pdf/overview") is True
    assert is_content_page("https://example.com/docs/file.pdf") is False
    assert should_scrape_url("https://example.com/article/v1.pdf/overview") is True
    assert should_scrape_url("https://example.com/article/file.pdf") is False
