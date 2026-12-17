"""Provider wire contracts use in-memory transports without paid API calls."""

import importlib
import json
from copy import copy
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core.Image_Search.config import select_backend
from tldw_Server_API.app.core.Image_Search.contracts import (
    IMAGE_MIME_TYPES,
    BackendCapabilities,
    BackendConfig,
    BackendSelection,
    CollectionScope,
    ImageLimits,
    ImageSearchError,
    ImageSearchRequest,
    ResolvedImage,
    SearchContext,
    normalize_result,
)
from tldw_Server_API.app.core.Image_Search.images import resolve_image

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
LENS = "serpapi_google_lens"
BING = "serpapi_bing_visual"


@pytest.fixture(autouse=True)
def isolated_provider(monkeypatch):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setenv("IMAGE_SEARCH_TEST_KEY", "synthetic-provider-key")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "provider.example,source.example")
    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))


def adapter(provider=LENS):
    name = "tineye" if provider == "tineye" else "serpapi"
    try:
        return importlib.import_module("tldw_Server_API.app.core.Image_Search.providers." + name)
    except ModuleNotFoundError:
        pytest.fail("Required image search provider adapter is missing")


def fixture(name):
    return json.loads((Path(__file__).parent / "fixtures" / (name + ".json")).read_text())


def config(provider=LENS):
    return BackendConfig(
        provider=provider,
        base_url="https://provider.example",
        credential_ref="env:IMAGE_SEARCH_TEST_KEY",
        operations=["sources", "similar", "identify"],
        allowed_user_ids=["u"],
        input_limits={
            key: {"mime_types": list(IMAGE_MIME_TYPES), "max_image_bytes": 3145728, "max_image_pixels": 16000000}
            for key in ("image_url", "image_base64")
        },
        options={op: {"query": True, "language": True} for op in ("sources", "similar", "identify")},
    )


def selection(provider=LENS, operation="sources", method="public_url"):
    return BackendSelection("b", provider, operation, method, ImageLimits(3145728, 16000000, IMAGE_MIME_TYPES), 10)


async def run_search(
    client,
    *,
    provider=LENS,
    operation="sources",
    method="public_url",
    image=None,
    request=None,
    selected=None,
    configured=None,
):
    image = image or ResolvedImage(b"validated-png", "image/png", 2, 3, "https://source.example/image.png")
    selected = selected or selection(provider, operation, method)
    request = request or ImageSearchRequest(image_url="https://source.example/image.png")
    payload = await adapter(provider).search(
        operation,
        request,
        selected,
        image,
        None if method == "direct" else "https://source.example/image.png",
        client=client,
        config=configured or config(provider),
    )
    return normalize_result(operation, payload, selection=selected, collection=CollectionScope(kind="web"))


@pytest.mark.parametrize("provider,operation", [(LENS, "identify"), ("tineye", "identify"), ("tineye", "similar")])
async def test_unsupported_preflight_never_acquires_or_submits(provider, operation):
    calls = []

    async def allowed(url):
        calls.append("acquire")
        return "allow"

    def transport(request):
        calls.append("provider")
        return httpx.Response(200, json={})

    configured = config(provider)
    facts = BackendCapabilities(
        schema_version=1,
        operations=configured.operations,
        input_limits=configured.input_limits,
        options=configured.options,
        max_results=25,
    )
    request = ImageSearchRequest(image_url="https://source.example/image.png")
    context = SearchContext("u", frozenset(), "test", allowed)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError) as error:
            chosen = select_backend(
                operation, request, context, {"b": configured}, {operation: "b"}, {"b": facts}, "disabled", False
            )
            image = await resolve_image(request, chosen, context, client=client, media_db=None, storage=None)
            await run_search(client, provider=provider, operation=operation, image=image, selected=chosen)
    assert error.value.reason_code == "unsupported_capability"
    assert calls == []


@pytest.mark.parametrize(
    "provider,operation,name,title,page",
    [
        (LENS, "sources", "lens_exact", "Example desk", "https://example.com/desk"),
        (LENS, "similar", "lens_visual", "Example lamp", "https://example.com/lamp"),
        (BING, "sources", "bing_visual", "Example desk", "https://example.com/desk"),
        (BING, "similar", "bing_visual", "Example lamp", "https://example.com/lamp"),
    ],
)
async def test_documented_sections_and_request_options(provider, operation, name, title, page):
    calls = []

    def transport(request):
        # The HTTP client restores the logical URL after a pinned send. Save the wire query now.
        calls.append(copy(request))
        return httpx.Response(200, json=fixture(name))

    options = {"language": "en-US"}
    if provider == LENS and operation == "similar":
        options["query"] = "brass"
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await run_search(
            client,
            provider=provider,
            operation=operation,
            request=ImageSearchRequest(image_url="https://source.example/image.png", **options),
        )
    assert len(calls) == 1
    assert result.truncated is (name == "lens_exact")
    assert calls[0].url.path == "/search"
    params = dict(calls[0].url.params)
    assert params["api_key"] == "synthetic-provider-key"
    assert params["engine"] == ("google_lens" if provider == LENS else "bing_reverse_image")
    assert params["url" if provider == LENS else "image_url"] == "https://source.example/image.png"
    assert params["hl" if provider == LENS else "mkt"] == "en-US"
    if provider == LENS:
        assert params["type"] == ("exact_matches" if operation == "sources" else "visual_matches")
    if "query" in options:
        assert params["q"] == "brass"
    assert (result.results[0].title, result.results[0].page_url) == (title, page)
    assert result.results[0].width == (600 if operation == "sources" else 400)
    dumped = result.model_dump_json()
    assert "never-follow" not in dumped and "synthetic-provider-key" not in dumped
    if operation == "sources":
        assert result.results[0].first_seen_at is None  # posted/image dates are not first-seen dates
    if name == "lens_visual":
        assert result.results[0].product.price == "¥170,280*"
        assert result.results[0].product.currency == "¥"


async def test_bing_identifies_only_explicit_candidate_with_evidence():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=fixture("bing_visual")))
    ) as client:
        result = await run_search(client, provider=BING, operation="identify")
    assert result.results[0].name == "Example landmark"
    assert result.results[0].evidence[0].page_url == "https://example.com/landmark"


async def test_bing_visual_title_alone_is_not_identification():
    payload = fixture("bing_visual")
    del payload["looks_like"]
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        result = await run_search(client, provider=BING, operation="identify")
    assert result.results == []
    assert "insufficient_identification_evidence" in [w.code for w in result.warnings]


async def test_lens_direct_upload_uses_multipart_image_id_then_one_search():
    calls = []

    def transport(request):
        # The HTTP client restores the logical URL after a pinned send. Save the wire query now.
        calls.append(copy(request))
        return httpx.Response(200, json={"image_id": "fresh-id"} if len(calls) == 1 else fixture("lens_exact"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        await run_search(client, method="direct")
    assert [(r.method, r.url.path) for r in calls] == [("POST", "/image"), ("GET", "/search")]
    assert b'name="image"' in calls[0].content and b"validated-png" in calls[0].content
    assert b'name="api_key"' in calls[0].content
    assert calls[1].url.params["image_id"] == "fresh-id"
    assert "url" not in calls[1].url.params


@pytest.mark.parametrize(
    "payload",
    [
        [],
        None,
        {},
        {"exact_matches": {}},
        {"exact_matches": [None, {}]},
        {"error": "secret body"},
        {"search_metadata": {"status": "Processing"}},
    ],
)
async def test_invalid_provider_payload_is_sanitized(payload):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client)
    assert error.value.reason_code == "provider_response_invalid"
    assert "secret body" not in str(error.value)


async def test_partial_malformed_and_empty_are_distinct():
    payload = fixture("lens_exact")
    payload["exact_matches"].insert(0, {"title": "missing link"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        result = await run_search(client)
        assert result.result_count == 1 and result.truncated
        payload["exact_matches"] = []
        assert (await run_search(client)).result_count == 0


@pytest.mark.parametrize(
    "provider,method,image",
    [
        (LENS, "direct", ResolvedImage(b"x" * 500001, "image/png", 2, 3, None)),
        (BING, "public_url", ResolvedImage(b"x", "image/png", 4001, 2, None)),
        (BING, "public_url", ResolvedImage(b"x", "image/png", 2, 4001, None)),
        (BING, "direct", ResolvedImage(b"x", "image/png", 2, 3, None)),
    ],
)
async def test_method_limits_fail_before_provider_io(provider, method, image):
    calls = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: calls.append(r))) as client:
        with pytest.raises(ImageSearchError):
            await run_search(client, provider=provider, method=method, image=image)
    assert calls == []


@pytest.mark.parametrize("provider", [LENS, BING, "tineye"])
@pytest.mark.parametrize(
    "failure", ["redirect", "status", "read_timeout", "write_timeout", "partial_body", "generic_timeout"]
)
async def test_chargeable_ambiguous_or_status_failure_never_retries(provider, failure):
    calls = []

    class Partial(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"results":'
            raise httpx.ReadTimeout("secret body")

    def transport(request):
        calls.append(request)
        if failure == "redirect":
            return httpx.Response(302, headers={"location": "https://other.example/secret"})
        if failure == "status":
            return httpx.Response(503, text="secret body")
        if failure == "partial_body":
            return httpx.Response(200, stream=Partial())
        raise {
            "read_timeout": httpx.ReadTimeout,
            "write_timeout": httpx.WriteTimeout,
            "generic_timeout": httpx.TimeoutException,
        }[failure]("secret body")

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), follow_redirects=True) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, provider=provider, method="direct" if provider != BING else "public_url")
    assert len(calls) == 1
    assert "secret body" not in str(error.value)


@pytest.mark.parametrize("provider", [LENS, "tineye"])
@pytest.mark.parametrize("exception", [httpx.ConnectTimeout, httpx.ConnectError, httpx.PoolTimeout])
async def test_proven_unsent_retry_once(provider, exception):
    calls = []

    def transport(request):
        calls.append(request)
        if len(calls) == 1:
            raise exception("credential-secret")
        return httpx.Response(200, json=fixture("tineye_matches" if provider == "tineye" else "lens_exact"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        assert (await run_search(client, provider=provider)).result_count == 1
    assert len(calls) == 2


async def test_lens_upload_and_search_share_single_retry_budget():
    calls = []

    def transport(request):
        calls.append(request)
        if len(calls) in (1, 3):
            raise httpx.ConnectTimeout("secret")
        return httpx.Response(200, json={"image_id": "fresh-id"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError):
            await run_search(client, method="direct")
    assert [r.url.path for r in calls] == ["/image", "/image", "/search"]


@pytest.mark.parametrize("provider", [LENS, "tineye"])
@pytest.mark.parametrize("encoding", ["gzip", "deflate", "gzip, identity"])
async def test_encoded_body_rejected_before_decoder_and_body_reads(provider, encoding):
    accesses = []

    class RawBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            accesses.append("read")
            yield b"must not read"

    class Response(httpx.Response):
        def _get_content_decoder(self):
            accesses.append("decode")
            return super()._get_content_decoder()

    def transport(request):
        assert request.headers["accept-encoding"] == "identity"
        return Response(200, headers={"content-encoding": encoding}, stream=RawBody())

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError):
            await run_search(client, provider=provider)
    assert accesses == []


@pytest.mark.parametrize("provider", [LENS, "tineye"])
async def test_decoded_body_cap_stops_reading_before_json(provider):
    reads = []

    class RawBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i in range(100):
                reads.append(i)
                yield b"x" * 65536

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=RawBody()))
    ) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, provider=provider)
    assert error.value.reason_code == "provider_response_invalid"
    assert len(reads) == 33


@pytest.mark.parametrize("ref", [None, "literal-secret", "env:BAD NAME", "env:MISSING_IMAGE_SEARCH_KEY"])
async def test_bad_credential_reference_causes_zero_io(ref):
    calls = []
    configured = config().model_copy(update={"credential_ref": ref})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: calls.append(r))) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, configured=configured)
    assert error.value.reason_code == "backend_unavailable"
    assert calls == []


async def test_builtin_capabilities_limit_selection_before_acquisition():
    async def allow(_):
        return "allow"

    facts = adapter().capabilities(LENS)
    chosen = select_backend(
        "sources",
        ImageSearchRequest(upload_id=1),
        SearchContext("u", frozenset(), "r", allow),
        {"b": config()},
        {"sources": "b"},
        {"b": facts},
        "direct",
        False,
    )
    assert chosen.limits.max_bytes == 500000


@pytest.mark.parametrize("kind", ["auth", "response_hook", "request_hook"])
async def test_ambient_client_behavior_rejected_before_io(kind):
    calls = []

    async def hook(_):
        raise httpx.ConnectError("secret after send")

    options = (
        {"auth": httpx.BasicAuth("u", "p")}
        if kind == "auth"
        else {"event_hooks": {"response" if kind == "response_hook" else "request": [hook]}}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: calls.append(r)), **options) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client)
    assert error.value.reason_code == "backend_unavailable"
    assert calls == []


async def test_lens_preparation_and_search_share_deadline(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    module = adapter()
    real_timeout = asyncio.timeout
    deadlines = []

    def deadline(_):
        timeout = real_timeout(None)
        deadlines.append(timeout)
        return timeout

    monkeypatch.setattr(module, "asyncio", SimpleNamespace(timeout=deadline))
    calls = []

    async def transport(request):
        calls.append(request)
        if len(calls) == 2:
            deadlines[0].reschedule(asyncio.get_running_loop().time() - 1)
            await asyncio.sleep(0)
        return httpx.Response(200, json={"image_id": "fresh"} if len(calls) == 1 else fixture("lens_exact"))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, method="direct")
    assert error.value.reason_code == "backend_unavailable"
    assert [r.url.path for r in calls] == ["/image", "/search"]


@pytest.mark.parametrize("provider", [LENS, BING, "tineye"])
@pytest.mark.parametrize("limits", [ImageLimits(1, 100, IMAGE_MIME_TYPES), ImageLimits(100, 1, IMAGE_MIME_TYPES)])
async def test_selected_pixel_and_byte_caps_are_enforced(provider, limits):
    from dataclasses import replace

    calls = []
    chosen = replace(selection(provider), limits=limits)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: calls.append(r))) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, provider=provider, selected=chosen)
    assert error.value.reason_code == "image_limit_exceeded" and calls == []


@pytest.mark.parametrize(
    "payload",
    [
        {"looks_like": None},
        {"looks_like": []},
        {"looks_like": {}},
        {"looks_like": {"title": "Lamp", "link": "javascript:bad"}},
    ],
)
async def test_malformed_bing_identification_is_not_empty_success(payload):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, provider=BING, operation="identify")
    assert error.value.reason_code == "provider_response_invalid"


@pytest.mark.parametrize("provider,maximum", [(LENS, 500000), ("tineye", 1000000)])
async def test_direct_byte_ceiling_is_inclusive(provider, maximum):
    calls = []

    def transport(request):
        calls.append(request)
        payload = (
            {"image_id": "fresh"}
            if request.url.path == "/image"
            else fixture("lens_exact" if provider == LENS else "tineye_matches")
        )
        return httpx.Response(200, json=payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await run_search(
            client, provider=provider, method="direct", image=ResolvedImage(b"x" * maximum, "image/png", 2, 3, None)
        )
    assert result.result_count == 1
    assert len(calls) == (2 if provider == LENS else 1)


async def test_bing_private_image_requires_permitted_staging_before_io():
    calls = []

    async def allow(url):
        calls.append(url)
        return "allow"

    request = ImageSearchRequest(upload_id=1)
    context = SearchContext("u", frozenset(), "r", allow)
    facts = adapter(BING).capabilities(BING)
    for mode in ("disabled", "direct"):
        with pytest.raises(ImageSearchError) as error:
            select_backend(
                "identify", request, context, {"b": config(BING)}, {"identify": "b"}, {"b": facts}, mode, True
            )
        assert error.value.reason_code == "private_submission_denied"
    chosen = select_backend(
        "identify", request, context, {"b": config(BING)}, {"identify": "b"}, {"b": facts}, "staged", True
    )
    assert chosen.method == "staged" and chosen.limits.max_width == 4000
    assert calls == []


async def test_repeated_unsent_failures_stop_after_one_retry():
    calls = []

    def transport(request):
        calls.append(request)
        raise httpx.PoolTimeout("secret")

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError):
            await run_search(client)
    assert len(calls) == 2


@pytest.mark.parametrize("provider", [LENS, BING, "tineye"])
@pytest.mark.parametrize(
    "options",
    [
        {"headers": {"Authorization": "Bearer synthetic-ambient"}},
        {"cookies": {"session": "synthetic-ambient"}},
        {"params": {"api_key": "synthetic-ambient"}},
    ],
)
async def test_bundled_providers_reject_ambient_credentials_before_submission(provider, options):
    calls = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={})), **options
    ) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, provider=provider)
    assert calls == [] and error.value.reason_code == "backend_unavailable"


async def test_provider_client_is_rechecked_after_helper_construction():
    from tldw_Server_API.app.core.Image_Search.providers._common import ProviderRequest

    calls = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200, json={}))
    ) as client:
        transport = ProviderRequest(client)
        client.headers["X-Auth-Token"] = "synthetic-ambient"
        with pytest.raises(ImageSearchError) as error:
            await transport.json("GET", "https://provider.example/search")
        assert client.headers["X-Auth-Token"] == "synthetic-ambient"
    assert calls == [] and error.value.reason_code == "backend_unavailable"


async def test_ambient_credentials_after_unsent_failure_prevent_retry():
    calls = []

    def transport(request):
        calls.append(request)
        client.headers["Authorization"] = "Bearer synthetic-ambient"
        raise httpx.ConnectError("synthetic-unsent")

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client)
    assert len(calls) == 1 and error.value.reason_code == "backend_unavailable"


async def test_lens_upload_set_cookie_prevents_following_search():
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(
            200, json={"image_id": "fresh"}, headers={"Set-Cookie": "session=synthetic-upstream; Path=/"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError) as error:
            await run_search(client, method="direct")
        assert client.cookies.get("session") == "synthetic-upstream"
    assert len(calls) == 1 and calls[0].url.path == "/image"
    assert error.value.reason_code == "backend_unavailable"
