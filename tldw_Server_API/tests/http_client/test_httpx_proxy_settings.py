"""Check HTTPX proxy routing and constructor compatibility without opening sockets."""

import ssl
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc

pytestmark = pytest.mark.unit

FIRST = "http://proxy.test:8001"
SECOND = "http://proxy.test:8002"
FACTORIES = [hc.create_client, hc.create_async_client]


@pytest.fixture(autouse=True)
def allow_proxy(monkeypatch):
    monkeypatch.setattr(hc, "PROXY_ALLOWLIST", {"proxy.test"})


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize(
    ("proxies", "routes"),
    [
        (FIRST, [FIRST, FIRST]),
        ({"http": FIRST, "https://": SECOND}, [FIRST, SECOND]),
        ({"https": SECOND}, [None, SECOND]),
    ],
)
async def test_real_httpx_selects_proxy_transport_by_scheme(factory, proxies, routes):
    """Record the options on the transport HTTPX actually selects for each URL."""
    context = ssl.create_default_context()
    limits = httpx.Limits(max_connections=7)
    client = factory(proxies=proxies, verify=context, trust_env=False, limits=limits, http2=False)
    try:
        for scheme, expected in zip(("http", "https"), routes, strict=True):
            transport = client._transport_for_url(httpx.URL(f"{scheme}://destination.test"))
            pool = transport._pool
            proxy = getattr(pool, "_proxy_url", None)
            assert (proxy.port if proxy else None) == (httpx.URL(expected).port if expected else None)
            assert pool._ssl_context is context
            assert pool._max_connections == limits.max_connections
            assert pool._http2 is False
            assert client.trust_env is False
    finally:
        if factory is hc.create_client:
            client.close()
        else:
            await client.aclose()


def test_explicit_mapping_takes_priority_over_environment_exclusions(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", SECOND)
    monkeypatch.setenv("NO_PROXY", "destination.test")
    with hc.create_client(proxies={"http": FIRST}, trust_env=True) as client:
        route = client._transport_for_url(httpx.URL("http://destination.test"))
        assert route is not client._transport
        assert client.trust_env is True


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize(
    ("proxies", "expected"),
    [(FIRST, FIRST), ({"http": FIRST, "https": SECOND}, {"http://": FIRST, "https://": SECOND})],
)
def test_legacy_constructor_receives_httpx_proxy_patterns(monkeypatch, factory, proxies, expected):
    def legacy(*, proxies=None, **kwargs):
        return SimpleNamespace(proxies=proxies, options=kwargs)

    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=legacy, AsyncClient=legacy))
    assert factory(proxies=proxies).proxies == expected


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("message", ["internal failure", "unexpected keyword argument 'verify'"])
def test_factory_type_error_is_terminal_with_original_settings(monkeypatch, factory, message):
    calls = []

    def broken(**kwargs):
        calls.append(kwargs)
        raise TypeError(message)

    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=broken, AsyncClient=broken))
    context = ssl.create_default_context()
    transport = httpx.MockTransport(lambda _: httpx.Response(204))
    with pytest.raises(TypeError, match=message):
        factory(transport=transport, verify=context, trust_env=True)
    assert len(calls) == 1
    assert calls[0]["transport"] is transport
    assert calls[0]["verify"] is context
    assert calls[0]["trust_env"] is True


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"proxies": FIRST}, "prox"),
        ({"proxies": {"https": SECOND}}, "prox"),
        ({"transport": object()}, "transport"),
        ({"verify": True}, "verify"),
        ({"trust_env": True}, "trust_env"),
        ({"trust_env": False}, "trust_env"),
    ],
)
def test_explicit_policy_cannot_be_dropped_for_partial_constructors(monkeypatch, factory, settings, error):
    def minimal(timeout):
        return SimpleNamespace(timeout=timeout)

    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=minimal, AsyncClient=minimal))
    with pytest.raises(TypeError, match=error):
        factory(**settings)


@pytest.mark.parametrize("factory", FACTORIES)
def test_proxy_cannot_bypass_an_injected_transport(factory):
    transport = httpx.MockTransport(lambda _: httpx.Response(204))
    with pytest.raises(ValueError, match="transport"):
        factory(proxies=FIRST, transport=transport)


@pytest.mark.parametrize("proxies", [{"ftp": FIRST}, {"http": FIRST, "http://": SECOND}])
def test_invalid_or_ambiguous_routes_fail_before_construction(proxies):
    with pytest.raises(ValueError, match="proxy"):
        hc.create_client(proxies=proxies)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_client_cache_separates_routes_and_tls_policies(monkeypatch, asynchronous):
    monkeypatch.setattr(hc, "_HTTPX_CLIENT_CACHE", {})
    monkeypatch.setattr(hc, "_HTTPX_ASYNC_CLIENT_CACHE", {})
    name = "create_async_client" if asynchronous else "create_client"
    monkeypatch.setattr(hc, name, lambda **kwargs: SimpleNamespace(**kwargs))
    get_client = hc._get_httpx_async_client if asynchronous else hc._get_httpx_client
    client = get_client(proxies={"http": FIRST}, verify=False)
    assert get_client(proxies={"http": FIRST}, verify=False) is client
    assert get_client(proxies={"http": SECOND}, verify=False) is not client
    assert get_client(proxies={"http": FIRST}, verify="False") is not client


@pytest.mark.parametrize("factory", FACTORIES)
def test_proxy_only_constructor_selects_string_and_rejects_scheme_map(monkeypatch, factory):
    def modern(*, proxy=None):
        return SimpleNamespace(proxy=proxy)

    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=modern, AsyncClient=modern))
    assert factory(proxies=FIRST).proxy == FIRST
    with pytest.raises(TypeError, match="proxy"):
        factory(proxies={"http": FIRST, "https": SECOND})


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("settings", [{"http2": True}, {"timeout": 3.0}, {"headers": {"X-Test": "test"}}])
def test_unsupported_explicit_options_are_never_omitted(monkeypatch, factory, settings):
    def modern(*, proxy=None):
        return SimpleNamespace(proxy=proxy)

    monkeypatch.setattr(hc, "_resolve_httpx", lambda: SimpleNamespace(Client=modern, AsyncClient=modern))
    with pytest.raises(TypeError, match=next(iter(settings))):
        factory(proxies=FIRST, **settings)
