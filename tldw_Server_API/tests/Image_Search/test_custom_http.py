"""Configured HTTP wire contracts and cache boundaries, without live requests."""

import base64
import importlib
import json
import time

import httpx
import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Image_Search.config import select_backend
from tldw_Server_API.app.core.Image_Search.contracts import (
    BackendConfig,
    ImageSearchError,
    ImageSearchRequest,
    ResolvedImage,
    SearchContext,
    normalize_result,
)
from tldw_Server_API.tests.Image_Search.test_serpapi import fixture
from tldw_Server_API.tests.Image_Search.test_service import service as service


def adapter():
    try:
        return importlib.import_module("tldw_Server_API.app.core.Image_Search.providers.custom_http")
    except ModuleNotFoundError:
        pytest.fail("Required configured HTTP adapter is missing")


def configured(**updates):
    facts = fixture("custom_capabilities")
    return BackendConfig.model_validate(
        {
            "provider": "custom_http",
            "base_url": "http://private.example:8080/search",
            "self_hosted": True,
            "forwards_externally": False,
            "allow_private_images": True,
            "allowed_user_ids": ["u"],
            "credential_ref": "env:CUSTOM_IMAGE_KEY",
            "operations": facts["operations"],
            "input_limits": facts["input_limits"],
            "options": facts["options"],
            "max_results": 40,
            **updates,
        }
    )


async def test_application_startup_refreshes_expired_facts_but_discovery_never_fetches(service, monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI

    from tldw_Server_API.app.core.Image_Search.config import ImageSearchSettings
    from tldw_Server_API.app.services import startup_image_search as runtime

    original, _, _, loader = service
    calls, clock = [], [100.0]
    cfg = configured()
    settings = ImageSearchSettings(backends={"b": cfg}, defaults={"sources": "b"}, single_worker=True)
    monkeypatch.setattr(runtime, "load_image_search_settings", lambda: settings)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def respond(request):
        calls.append(request.method)
        return httpx.Response(200, json=fixture("custom_capabilities"))

    monkeypatch.setattr(
        runtime, "create_async_client", lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(respond))
    )
    app = FastAPI()
    app.state.rg_governor, app.state.rg_policy_loader = original.governor, loader
    await runtime.initialize_image_search(app, None)
    instance = app.state.image_search_service
    instance.authorize = original.authorize
    instance.roles_for_user = None
    context = SearchContext("u", frozenset(), "test", None)
    try:
        assert await instance.backends(context)
        await runtime.refresh_image_search_capabilities(app)
        assert calls == ["GET"]
        clock[0] = 401.0
        assert await instance.backends(context) == []
        assert calls == ["GET"]
        await runtime.refresh_image_search_capabilities(app)
        assert await instance.backends(context)
        assert calls == ["GET", "GET"]
    finally:
        await runtime.close_image_search(app)


@pytest.mark.parametrize("valid", [True, False])
async def test_custom_429_keeps_failure_contract_validation_and_safe_retry_metadata(valid):
    calls = []
    cfg = configured()

    async def respond(request):
        calls.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json=fixture("custom_capabilities"))
        payload = (
            {"schema_version": 1, "ok": False, "reason_code": "rate_limited", "message": "private-body"}
            if valid
            else {"ok": False}
        )
        return httpx.Response(429, headers={"retry-after": "7"}, json=payload)

    request = ImageSearchRequest(image_url="https://source.example/image.png")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        facts = await adapter().get_capabilities(client=client, config=cfg, now=time.monotonic())
        selected = select_backend(
            "sources",
            request,
            SearchContext("u", frozenset(), "test", None),
            {"b": cfg},
            {"sources": "b"},
            {"b": facts},
            "direct",
            False,
        )
        with pytest.raises(ImageSearchError) as error:
            await adapter().search(
                "sources",
                request,
                selected,
                ResolvedImage(b"png", "image/png", 2, 3, request.image_url),
                request.image_url,
                client=client,
                config=cfg,
            )
    assert error.value.reason_code == ("rate_limited" if valid else "provider_response_invalid")
    assert error.value.retry_after_seconds == (7 if valid else None)
    assert calls == ["GET", "POST"]


@pytest.fixture(autouse=True)
def isolated_endpoint(monkeypatch):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setenv("CUSTOM_IMAGE_KEY", "synthetic-custom-key")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("TESTING", raising=False)
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "unrelated.example")
    monkeypatch.setattr(egress, "_resolve_host_ips", lambda *a, **k: ["192.168.10.8"])


@pytest.mark.parametrize("maximum", [5, 10, 40])
def test_strict_capabilities_keep_independent_limits(maximum):
    payload = fixture("custom_capabilities")
    payload["max_results"] = maximum
    payload["input_limits"]["image_url"] = {"mime_types": ["image/jpeg"], "max_image_bytes": 99, "max_image_pixels": 7}
    facts = adapter().validate_capabilities(payload)
    assert facts.max_results == maximum
    assert facts.input_limits["image_url"].max_image_bytes == 99
    assert facts.input_limits["image_base64"].max_image_bytes == 1024


@pytest.mark.parametrize(
    "updates",
    [
        {"schema_version": 2},
        {"schema_version": True},
        {"schema_version": "1"},
        {"max_results": True},
        {"input_limits": {}},
        {"input_limits": {"max_image_bytes": 1024}},
        {"input_limits": {"image_base64": {"mime_types": ["image/png"]}}},
        {
            "input_limits": {
                "image_base64": {"mime_types": ["image/png"], "max_image_bytes": True, "max_image_pixels": 100}
            }
        },
        {"options": {"sources": {"query": "false"}}},
        {"options": {"sources": {"temperature": True}}},
        {"operations": ["sources", "sources"]},
        {"collection_scope": {"kind": "private", "name": "secret"}},
        {"allowed_user_ids": ["u"]},
        {"allow_private_images": True},
    ],
)
def test_custom_capabilities_reject_untrusted_or_malformed_facts(updates):
    with pytest.raises(ValidationError):
        adapter().validate_capabilities({**fixture("custom_capabilities"), **updates})


@pytest.mark.asyncio
async def test_cache_expiry_rotation_configuration_and_failed_refresh(monkeypatch):
    calls = []
    payload = fixture("custom_capabilities")

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json=payload)

    cfg = configured()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=1) is None
        facts = await adapter().get_capabilities(client=client, config=cfg, now=1)
        facts.max_results = 40  # A consumer cannot mutate the stored snapshot.
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=300).max_results == 5
        await adapter().get_capabilities(client=client, config=cfg, now=300)
        assert len(calls) == 1
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=301) is None
        await adapter().get_capabilities(client=client, config=cfg, now=301)
        monkeypatch.setenv("CUSTOM_IMAGE_KEY", "rotated-key")
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=302) is None
        await adapter().get_capabilities(client=client, config=cfg, now=302)
        assert calls[-1].headers["authorization"] == "Bearer rotated-key"
        assert (
            adapter().get_cached_capabilities(
                client=client, config=configured(base_url="http://private.example:8080/other"), now=302
            )
            is None
        )
        payload = {"schema_version": 2}
        with pytest.raises(ImageSearchError):
            await adapter().get_capabilities(client=client, config=cfg, now=602)
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=603) is None
        monkeypatch.delenv("CUSTOM_IMAGE_KEY")
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=603) is None
    assert calls[0].method == "GET" and calls[0].url.path == "/search/v1/capabilities"
    assert calls[0].headers["host"] == "private.example:8080"


@pytest.mark.parametrize("now", [True, -1, float("nan"), float("inf"), "1", 10**400])
@pytest.mark.asyncio
async def test_invalid_cache_clock_is_unavailable(now):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("Invalid clock sent request"))
    ) as client:
        assert adapter().get_cached_capabilities(client=client, config=configured(), now=now) is None
        with pytest.raises(ImageSearchError):
            await adapter().get_capabilities(client=client, config=configured(), now=now)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,method",
    [(op, method) for op in ("sources", "similar", "identify") for method in ("direct", "public_url", "staged")],
)
async def test_custom_typed_requests_and_results_stamp_local_metadata(operation, method):
    facts = fixture("custom_capabilities")
    facts["operations"] = [operation]
    facts["options"] = {operation: {"query": operation != "sources", "language": True}}
    if method != "direct":
        facts["input_limits"] = {"image_url": facts["input_limits"]["image_base64"]}
    cfg = configured(operations=[operation], options=facts["options"], input_limits=facts["input_limits"])
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json=facts if request.method == "GET" else fixture("custom_" + operation))

    async def allow(_):
        return "allow"

    raw = {"image_url": "https://source.example/a.png"} if method == "public_url" else {"upload_id": 123}
    raw["language"] = "en"
    if operation != "sources":
        raw["query"] = "lamp"
    request = ImageSearchRequest.model_validate(raw)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        snapshot = await adapter().get_capabilities(client=client, config=cfg, now=time.monotonic())
        selected = select_backend(
            operation,
            request,
            SearchContext("u", frozenset(), "internal-id", allow),
            {"b": cfg},
            {operation: "b"},
            {"b": snapshot},
            "staged",
            True,
        )
        result = await adapter().search(
            operation,
            request,
            selected,
            ResolvedImage(b"png", "image/png", 2, 3, None),
            None if method == "direct" else "https://source.example/a.png",
            client=client,
            config=cfg,
        )
        envelope = normalize_result(operation, result, selection=selected, collection=cfg.collection_scope)
    body = json.loads(calls[-1].content)
    expected = {"schema_version", "request_id", "limit", "language"}
    expected |= {"image_base64", "mime_type"} if method == "direct" else {"image_url"}
    if operation != "sources":
        expected.add("query")
    assert set(body) == expected and body["limit"] == 5
    assert body["request_id"] != "internal-id" and len(body["request_id"]) >= 32
    if method == "direct":
        assert base64.b64decode(body["image_base64"]) == b"png"
    assert calls[-1].url.path == "/search/v1/" + operation
    assert envelope.provider == "custom_http" and envelope.backend == "b" and envelope.collection_scope.kind == "web"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,payload",
    [
        (302, {}),
        (200, {"schema_version": 2}),
        (200, {"schema_version": 1, "ok": False, "reason_code": "secret", "message": "secret"}),
        (
            200,
            {
                "schema_version": 1,
                "ok": True,
                "results": [{"title": "x", "asset_id": "secret"}],
                "truncated": False,
                "warnings": [],
            },
        ),
        *[(200, {**fixture("custom_sources"), "ok": value}) for value in (None, False, "true", 1)],
        (400, {"schema_version": 1, "ok": False, "reason_code": "unsupported_image", "message": "secret"}),
        (400, {"schema_version": 1, "ok": False, "reason_code": "secret", "message": "secret"}),
        (400, {"schema_version": 1, "ok": False, "reason_code": "unsupported_image", "message": 1}),
    ],
)
async def test_redirects_and_malformed_results_are_safe(status, payload):
    calls = []

    def respond(request):
        calls.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=fixture("custom_capabilities"))
        return httpx.Response(status, json=payload, headers={"location": "http://other.example/secret"})

    async def allow(_):
        return "allow"

    cfg = configured()
    request = ImageSearchRequest(upload_id=1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        facts = await adapter().get_capabilities(client=client, config=cfg, now=time.monotonic())
        selected = select_backend(
            "sources",
            request,
            SearchContext("u", frozenset(), "id", allow),
            {"b": cfg},
            {"sources": "b"},
            {"b": facts},
            "disabled",
            False,
        )
        with pytest.raises(ImageSearchError) as error:
            await adapter().search(
                "sources",
                request,
                selected,
                ResolvedImage(b"png", "image/png", 2, 3, None),
                None,
                client=client,
                config=cfg,
            )
    assert len(calls) == 2 and "secret" not in str(error.value)
    if status == 400:
        expected = (
            "unsupported_image"
            if payload.get("reason_code") == "unsupported_image" and isinstance(payload.get("message"), str)
            else "provider_response_invalid"
        )
        assert error.value.reason_code == expected


@pytest.mark.asyncio
async def test_actual_configured_origin_pins_host_and_sni_without_public_exemption(monkeypatch):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Utils.egress import ConfiguredEndpointScope, public_url_policy_scope

    calls = []
    pins = []

    def check_pins(
        host, port, hashes, tls, *, accepted_resolved_ips, configured_endpoint=None, sensitive_observability=False
    ):
        pins.append((host, port, accepted_resolved_ips, configured_endpoint.host))

    monkeypatch.setattr(http_client, "_check_cert_pinning", check_pins)
    endpoint = "https://private.example/search"
    scope = ConfiguredEndpointScope.from_url(endpoint)

    def transport(request):
        calls.append((request.url.host, request.headers["host"], request.extensions["sni_hostname"]))
        return httpx.Response(200, content=b"bounded")

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        body = b"".join(
            [
                chunk
                async for chunk in http_client.astream_bytes(
                    method="GET",
                    url=endpoint,
                    client=client,
                    configured_endpoint=scope,
                    cert_pinning={"private.example": {"sha256/test"}},
                )
            ]
        )
        assert body == b"bounded" and calls == [("192.168.10.8", "private.example", "private.example")]
        assert pins == [("private.example", 443, ("192.168.10.8",), "private.example")]
        for url, scoped, public_scope in [
            (endpoint, None, False),
            ("https://other.example/search", scope, False),
            (endpoint, scope, True),
        ]:
            with public_url_policy_scope(enabled=public_scope), pytest.raises(http_client.EgressPolicyError):
                _ = [
                    chunk
                    async for chunk in http_client.astream_bytes(
                        method="GET", url=url, client=client, configured_endpoint=scoped
                    )
                ]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_unauthenticated_capabilities_do_not_send_ambient_credentials():
    calls = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200, json=fixture("custom_capabilities"))
        )
    ) as client:
        await adapter().get_capabilities(client=client, config=configured(credential_ref=None), now=1)
    assert "authorization" not in calls[0].headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"headers": {"aUtHoRiZaTiOn": "Bearer synthetic-ambient-one"}},
        {"headers": {"Proxy-Authorization": "synthetic-ambient-one"}},
        {"headers": {"Cookie": "session=synthetic-ambient-one"}},
        {"headers": {"X-API-Key": "synthetic-ambient-one"}},
        {"headers": {"API-Key": "synthetic-ambient-one"}},
        {"headers": {"X-Auth-Token": "synthetic-ambient-one"}},
        {"cookies": {"session": "synthetic-ambient-one"}},
        {"params": {"api_key": "synthetic-ambient-one"}},
    ],
)
async def test_ambient_credentials_are_rejected_before_capability_request(options):
    calls = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200, json=fixture("custom_capabilities"))
        ),
        **options,
    ) as client:
        with pytest.raises(ImageSearchError) as error:
            await adapter().get_capabilities(client=client, config=configured(credential_ref=None), now=1)
    assert calls == [] and error.value.reason_code == "backend_unavailable"
    assert "synthetic-ambient-one" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["header", "cookie", "params", "auth", "hook"])
async def test_client_credential_mutation_invalidates_capability_cache(mutation):
    calls = []
    cfg = configured(credential_ref=None)

    async def hook(_):
        pass

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: calls.append(request) or httpx.Response(200, json=fixture("custom_capabilities"))
        )
    ) as client:
        await adapter().get_capabilities(client=client, config=cfg, now=1)
        if mutation == "header":
            client.headers["Authorization"] = "Bearer synthetic-ambient-two"
        elif mutation == "cookie":
            client.cookies.set("session", "synthetic-ambient-two")
        elif mutation == "params":
            client.params = {"api_key": "synthetic-ambient-two"}
        elif mutation == "auth":
            client.auth = httpx.BasicAuth("synthetic", "ambient-two")
        else:
            client.event_hooks["request"].append(hook)
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=2) is None
        with pytest.raises(ImageSearchError):
            await adapter().get_capabilities(client=client, config=cfg, now=2)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_capability_set_cookie_makes_future_requests_unavailable():
    calls = []
    cfg = configured()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: calls.append(request)
            or httpx.Response(
                200, json=fixture("custom_capabilities"), headers={"Set-Cookie": "session=synthetic-upstream; Path=/"}
            )
        )
    ) as client:
        await adapter().get_capabilities(client=client, config=cfg, now=1)
        assert client.cookies.get("session") == "synthetic-upstream"
        assert adapter().get_cached_capabilities(client=client, config=cfg, now=2) is None
        with pytest.raises(ImageSearchError):
            await adapter().get_capabilities(client=client, config=cfg, now=2)
        assert client.cookies.get("session") == "synthetic-upstream"
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_capability_redirect_and_invalid_endpoint_never_follow_or_submit():
    calls = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: calls.append(request)
            or httpx.Response(302, headers={"location": "http://other.example/secret"})
        ),
        follow_redirects=True,
    ) as client:
        for cfg in (
            configured(),
            configured(base_url="http://private.example/search?secret=x"),
            configured(self_hosted=False),
        ):
            with pytest.raises(ImageSearchError):
                await adapter().get_capabilities(client=client, config=cfg, now=1)
            assert adapter().get_cached_capabilities(client=client, config=cfg, now=1) is None
    assert len(calls) == 1


def test_fixture_default_five_and_explicit_ten_preflight():
    async def never_read(_):
        pytest.fail("Policy preflight may not acquire images")

    cfg = configured()
    facts = adapter().validate_capabilities(fixture("custom_capabilities"))
    ctx = SearchContext("u", frozenset(), "private", never_read)
    selected = select_backend(
        "sources", ImageSearchRequest(upload_id=123), ctx, {"b": cfg}, {"sources": "b"}, {"b": facts}, "disabled", False
    )
    assert selected.limit == 5
    with pytest.raises(ImageSearchError) as error:
        select_backend(
            "sources",
            ImageSearchRequest(upload_id=123, limit=10),
            ctx,
            {"b": cfg},
            {"sources": "b"},
            {"b": facts},
            "disabled",
            False,
        )
    assert error.value.reason_code == "unsupported_option"


@pytest.mark.asyncio
async def test_aiohttp_configured_stream_keeps_private_pins_and_redirect_policy(monkeypatch):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope

    calls = []

    class Response:
        status = 200
        headers = {}
        url = "https://private.example/search"
        content = None

        def raise_for_status(self):
            pass

        async def iter_chunked(self, _):
            yield b"bounded"

    response = Response()
    response.content = response

    class Session:
        @asynccontextmanager
        async def request(self, method, url, **kwargs):
            calls.append((method, url, kwargs))
            yield response

    session = Session()
    monkeypatch.setattr(http_client, "_is_aiohttp_client", lambda client: client is session)
    scope = ConfiguredEndpointScope.from_url("https://private.example/search")
    body = b"".join(
        [
            chunk
            async for chunk in http_client.astream_bytes(
                method="GET", url="https://private.example/search", client=session, configured_endpoint=scope
            )
        ]
    )
    assert body == b"bounded" and len(calls) == 1
    assert calls[0][1] == "https://192.168.10.8/search"
    assert calls[0][2]["headers"]["Host"] == "private.example"
    assert calls[0][2]["server_hostname"] == "private.example" and calls[0][2]["allow_redirects"] is False
