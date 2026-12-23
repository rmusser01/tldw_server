import asyncio
import builtins
import sys
import types
from collections.abc import Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def _has_httpx():
    try:
        import httpx  # noqa: F401
        return True
    except Exception:
        return False


requires_httpx = pytest.mark.skipif(not _has_httpx(), reason="httpx not installed")


def test_stream_response_is_public_export():
    from tldw_Server_API.app.core import http_client as hc

    assert "stream_response" in hc.__all__


def _counting_async_stream(httpx, chunks: list[bytes]):
    class _CountingAsyncStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.yielded = 0
            self.close_count = 0

        async def __aiter__(self):
            for chunk in chunks:
                self.yielded += 1
                yield chunk

        async def aclose(self) -> None:
            self.close_count += 1

    return _CountingAsyncStream()


@requires_httpx
def test_egress_denied_private_ip(monkeypatch):
    from tldw_Server_API.app.core.http_client import fetch_json
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    # Ensure private IP blocking is enabled for this test
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")

    with pytest.raises(EgressPolicyError):
        # Private IP should be denied by default policy
        fetch_json(method="GET", url="http://127.0.0.1/")


@requires_httpx
@pytest.mark.asyncio
async def test_retry_succeeds_on_third_attempt():
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, RetryPolicy, create_async_client

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, request=request, text="server error")
        return httpx.Response(200, request=request, text="ok")

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        resp = await afetch(method="GET", url="http://93.184.216.34/retry", client=client, retry=RetryPolicy(attempts=3))
        assert resp.status_code == 200
        body = resp.text
        assert body == "ok"
        assert calls["n"] == 3
    finally:
        await client.aclose()


@requires_httpx
def test_scoped_fetch_retry_preserves_scope_and_initial_dns_pin(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc
    from tldw_Server_API.app.core.Security import egress as egress_mod
    from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope

    scope = ConfiguredEndpointScope.from_url("http://93.184.216.34:11434")
    validations: list[tuple[object, object]] = []

    def fake_policy(
        _url: str,
        *,
        configured_endpoint=None,
        pinned_resolved_ips=None,
        **_kwargs,
    ):
        validations.append((configured_endpoint, pinned_resolved_ips))
        return types.SimpleNamespace(
            allowed=True,
            reason=None,
            reason_code=None,
            resolved_ips=("93.184.216.34",),
        )

    monkeypatch.setattr(egress_mod, "evaluate_url_policy", fake_policy)
    monkeypatch.setattr(hc.time, "sleep", lambda _delay: None)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500 if calls["n"] == 1 else 200, request=request)

    client = hc.create_client(transport=httpx.MockTransport(handler))
    try:
        response = hc.fetch(
            method="GET",
            url="http://93.184.216.34:11434/retry",
            client=client,
            retry=hc.RetryPolicy(attempts=2),
            configured_endpoint=scope,
        )
    finally:
        client.close()

    assert response.status_code == 200
    assert calls["n"] == 2
    assert len(validations) >= 3
    assert all(item[0] is scope for item in validations)
    assert all(item[1] == ("93.184.216.34",) for item in validations[1:])


@requires_httpx
@pytest.mark.asyncio
@pytest.mark.parametrize("denial_source", ["policy", "certificate"])
async def test_async_client_head_range_fallback_preserves_egress_denial(
    monkeypatch,
    denial_source,
):
    import httpx

    from tldw_Server_API.app.core import http_client as hc
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    DummyAsyncClient = httpx.AsyncClient

    validations = 0
    get_calls = 0

    async def validate_fallback(*_args, **_kwargs):
        nonlocal validations
        validations += 1
        if validations >= 4 and denial_source == "policy":
            raise EgressPolicyError("pin denied", reason_code="tls_pin_mismatch")

    def validate_certificate(*_args, **_kwargs):
        if denial_source == "certificate":
            raise EgressPolicyError("pin denied", reason_code="tls_pin_mismatch")

    async def fail_head(*, method, **_kwargs):
        nonlocal get_calls
        if method == "HEAD":
            raise OSError("HEAD failed")
        get_calls += 1
        raise AssertionError("GET I/O must not start after fallback validation is denied")

    async_request_io = "_httpx_arequest_io"
    monkeypatch.setattr(hc, "_avalidate_egress_or_raise", validate_fallback)
    monkeypatch.setattr(hc, "_check_cert_pins_for_url", validate_certificate)
    monkeypatch.setattr(hc, async_request_io, fail_head)
    monkeypatch.setattr(hc, "create_async_client", lambda **_kwargs: DummyAsyncClient())

    async with DummyAsyncClient() as client:
        with pytest.raises(EgressPolicyError) as exc:
            await hc._afetch_httpx(
                method="HEAD",
                url="https://93.184.216.34/resource",
                client=client,
                retry=hc.RetryPolicy(attempts=1),
            )
    assert client.is_closed

    assert exc.value.reason_code == "tls_pin_mismatch"
    assert get_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("denial_source", ["policy", "certificate"])
async def test_async_session_head_range_fallback_preserves_egress_denial(
    monkeypatch,
    denial_source,
):
    from tldw_Server_API.app.core import http_client as hc
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    validations = 0
    get_calls = 0

    async def validate_fallback(*_args, **_kwargs):
        nonlocal validations
        validations += 1
        if validations >= 3 and denial_source == "policy":
            raise EgressPolicyError("address denied", reason_code="address_forbidden")

    def validate_certificate(*_args, **_kwargs):
        if denial_source == "certificate":
            raise EgressPolicyError("pin denied", reason_code="tls_pin_mismatch")

    async def fail_head(*, method, **_kwargs):
        nonlocal get_calls
        if method == "HEAD":
            raise OSError("HEAD failed")
        get_calls += 1
        raise AssertionError("GET I/O must not start after fallback validation is denied")

    aio_request_io = "_aiohttp_request_io"
    monkeypatch.setattr(hc, "_avalidate_egress_or_raise", validate_fallback)
    monkeypatch.setattr(hc, "_check_cert_pins_for_url", validate_certificate)
    monkeypatch.setattr(hc, aio_request_io, fail_head)

    with pytest.raises(EgressPolicyError) as exc:
        await hc._afetch_aiohttp(
            method="HEAD",
            url="https://93.184.216.34/resource",
            client=object(),
            retry=hc.RetryPolicy(attempts=1),
        )

    expected_reason = "address_forbidden" if denial_source == "policy" else "tls_pin_mismatch"
    assert exc.value.reason_code == expected_reason
    assert get_calls == 0


@requires_httpx
@pytest.mark.parametrize("denial_source", ["policy", "certificate"])
def test_sync_client_head_range_fallback_preserves_egress_denial(
    monkeypatch,
    denial_source,
):
    import httpx

    from tldw_Server_API.app.core import http_client as hc
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    DummySyncClient = httpx.Client

    validations = 0
    get_calls = 0

    def validate_fallback(*_args, **_kwargs):
        nonlocal validations
        validations += 1
        if validations >= 4 and denial_source == "policy":
            raise EgressPolicyError("origin denied", reason_code="origin_mismatch")

    def validate_certificate(*_args, **_kwargs):
        if denial_source == "certificate":
            raise EgressPolicyError("pin denied", reason_code="tls_pin_mismatch")

    def fail_head(*, method, **_kwargs):
        nonlocal get_calls
        if method == "HEAD":
            raise OSError("HEAD failed")
        get_calls += 1
        raise AssertionError("GET I/O must not start after fallback validation is denied")

    sync_request_io = "_httpx_request_io"
    monkeypatch.setattr(hc, "_validate_egress_or_raise", validate_fallback)
    monkeypatch.setattr(hc, "_check_cert_pins_for_url", validate_certificate)
    monkeypatch.setattr(hc, sync_request_io, fail_head)
    monkeypatch.setattr(hc, "create_client", lambda **_kwargs: DummySyncClient())

    with DummySyncClient() as client:
        with pytest.raises(EgressPolicyError) as exc:
            hc._fetch_httpx_response(
                method="HEAD",
                url="https://93.184.216.34/resource",
                client=client,
                retry=hc.RetryPolicy(attempts=1),
            )
    assert client.is_closed

    expected_reason = "origin_mismatch" if denial_source == "policy" else "tls_pin_mismatch"
    assert exc.value.reason_code == expected_reason
    assert get_calls == 0


@requires_httpx
def test_fetch_json_content_type_validation():
    import httpx
    from tldw_Server_API.app.core.http_client import fetch_json, create_client
    from tldw_Server_API.app.core.exceptions import JSONDecodeError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, content=b"ok", headers={"Content-Type": "text/plain"})

    transport = httpx.MockTransport(handler)
    client = create_client(transport=transport)
    try:
        with pytest.raises(JSONDecodeError):
            fetch_json(method="GET", url="http://93.184.216.34/json", client=client, require_json_ct=True)
    finally:
        client.close()


@requires_httpx
@pytest.mark.asyncio
async def test_sse_parsing_minimal():
    import httpx
    from tldw_Server_API.app.core.http_client import astream_sse, create_async_client

    content = b"event: ping\ndata: 1\n\n" b"data: hello\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, content=content, headers={"Content-Type": "text/event-stream"})

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        events = []
        async for ev in astream_sse(url="http://93.184.216.34/stream", client=client):
            events.append(ev)
            if len(events) == 2:
                break
        assert events[0].event == "ping"
        assert events[0].data == "1"
        assert events[1].event == "message"
        assert events[1].data == "hello"
    finally:
        await client.aclose()


@requires_httpx
def test_download_with_checksum(tmp_path: Path):
    import httpx
    from tldw_Server_API.app.core.http_client import download, create_client

    payload = b"0123456789abcdef" * 64
    import hashlib
    sha = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, content=payload, headers={"Content-Length": str(len(payload))})

    transport = httpx.MockTransport(handler)
    client = create_client(transport=transport)
    try:
        dest = tmp_path / "file.bin"
        out = download(url="http://93.184.216.34/file", dest=dest, client=client, checksum=sha)
        assert out.exists()
        assert out.read_bytes() == payload
    finally:
        client.close()


@requires_httpx
@pytest.mark.asyncio
async def test_redirect_loop_raises_network_error():
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, create_async_client, RetryPolicy
    from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError

    def handler(request: httpx.Request) -> httpx.Response:
        # Alternate between /r1 and /r2 to cause a loop
        if request.url.path.endswith("/r1"):
            return httpx.Response(302, request=request, headers={"Location": "/r2"})
        else:
            return httpx.Response(302, request=request, headers={"Location": "/r1"})

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        with pytest.raises((NetworkError, RetryExhaustedError)):
            await afetch(method="GET", url="http://93.184.216.34/r1", client=client, retry=RetryPolicy(attempts=2))
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_redirect_without_location_is_error():
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, create_async_client
    from tldw_Server_API.app.core.exceptions import NetworkError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, request=request)  # No Location header

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        with pytest.raises(NetworkError):
            await afetch(method="GET", url="http://93.184.216.34/redirect", client=client)
    finally:
        await client.aclose()


@requires_httpx
def test_proxy_allowlist_denial():
    from tldw_Server_API.app.core.http_client import create_client
    from tldw_Server_API.app.core.exceptions import EgressPolicyError

    # Denied since PROXY_ALLOWLIST is empty by default
    with pytest.raises(EgressPolicyError):
        create_client(proxies="http://proxy.internal:8080")


@requires_httpx
def test_json_max_bytes_guard():
    import httpx
    from tldw_Server_API.app.core.http_client import fetch_json, create_client
    from tldw_Server_API.app.core.exceptions import JSONDecodeError

    content = b"{" + b" \n" * 1024 + b"}"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, content=content, headers={"Content-Type": "application/json", "Content-Length": str(len(content))})

    transport = httpx.MockTransport(handler)
    client = create_client(transport=transport)
    try:
        with pytest.raises(JSONDecodeError):
            fetch_json(method="GET", url="http://93.184.216.34/json", client=client, require_json_ct=True, max_bytes=10)
    finally:
        client.close()


@requires_httpx
def test_json_max_bytes_guard_uses_actual_body_despite_short_content_length():
    import httpx
    from tldw_Server_API.app.core.http_client import fetch_json, create_client
    from tldw_Server_API.app.core.exceptions import JSONDecodeError

    content = b"{" + b" \n" * 1024 + b"}"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            content=content,
            headers={"Content-Type": "application/json", "Content-Length": "2"},
        )

    transport = httpx.MockTransport(handler)
    client = create_client(transport=transport)
    try:
        with pytest.raises(JSONDecodeError):
            fetch_json(
                method="GET",
                url="http://93.184.216.34/json",
                client=client,
                require_json_ct=True,
                max_bytes=10,
            )
    finally:
        client.close()


@requires_httpx
@pytest.mark.asyncio
async def test_async_json_max_bytes_guard_uses_actual_body_despite_short_content_length():
    import httpx
    from tldw_Server_API.app.core.http_client import afetch_json, create_async_client
    from tldw_Server_API.app.core.exceptions import JSONDecodeError

    content = b"{" + b" \n" * 1024 + b"}"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            content=content,
            headers={"Content-Type": "application/json", "Content-Length": "2"},
        )

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        with pytest.raises(JSONDecodeError):
            await afetch_json(
                method="GET",
                url="http://93.184.216.34/json",
                client=client,
                require_json_ct=True,
                max_bytes=10,
            )
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_httpx_bounded_response_rejects_compressed_success_before_body_iteration() -> None:
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    class ExplodingStream(httpx.AsyncByteStream):
        iterations = 0
        payload = b"x"

        async def __aiter__(self):
            self.iterations += 1
            raise AssertionError("compressed success body was consumed")
            yield b""  # pragma: no cover

    stream = ExplodingStream()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            stream=stream,
            headers={"Content-Encoding": "gzip"},
        )

    client = hc.create_async_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(
            hc.NetworkError,
            match="^Compressed responses are not allowed with max_response_bytes$",
        ):
            await hc._httpx_arequest_io(
                client=client,
                method="GET",
                url="http://93.184.216.34/data",
                max_response_bytes=1024,
            )
        assert stream.iterations == 0
        assert len(stream.payload) < 1024
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_httpx_bounded_response_forces_identity_and_allows_below_limit() -> None:
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    class ByteStream(httpx.AsyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self.payload = payload
            self.bytes_yielded = 0

        async def __aiter__(self):
            for value in self.payload:
                self.bytes_yielded += 1
                yield bytes((value,))

    stream = ByteStream(b"safe")
    seen_accept_encoding: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers.get("accept-encoding"))
        return httpx.Response(200, request=request, stream=stream)

    client = hc.create_async_client(transport=httpx.MockTransport(handler))
    try:
        response = await hc._httpx_arequest_io(
            client=client,
            method="GET",
            url="http://93.184.216.34/data",
            headers={"aCcEpT-EnCoDiNg": "gzip, br"},
            max_response_bytes=5,
        )
        assert response.content == b"safe"
        assert seen_accept_encoding == ["identity"]
        assert stream.bytes_yielded == 4
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_httpx_bounded_response_rejects_oversized_raw_chunk_before_copy() -> None:
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    class TwoChunkStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.observed_chunks: list[str] = []

        async def __aiter__(self):
            self.observed_chunks.append("oversized")
            yield b"x" * 2048
            self.observed_chunks.append("sentinel")
            yield b"must-not-be-consumed"

    class TrackingResponse(httpx.Response):
        decoded_iteration_started = False

        async def aiter_bytes(self, chunk_size: int | None = None):
            self.decoded_iteration_started = True
            async for chunk in super().aiter_bytes(chunk_size):
                yield chunk

    stream = TwoChunkStream()
    streamed_response: TrackingResponse | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal streamed_response
        streamed_response = TrackingResponse(200, request=request, stream=stream)
        return streamed_response

    client = hc.create_async_client(transport=httpx.MockTransport(handler))
    returned_response: httpx.Response | None = None
    try:
        with pytest.raises(
            hc.NetworkError,
            match="^Response exceeds max_response_bytes limit$",
        ):
            returned_response = await hc._httpx_arequest_io(
                client=client,
                method="GET",
                url="http://93.184.216.34/data",
                max_response_bytes=1024,
            )
        assert returned_response is None
        assert streamed_response is not None
        assert streamed_response.decoded_iteration_started is False
        assert stream.observed_chunks == ["oversized"]
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
@pytest.mark.parametrize("declared_length", [None, "2"])
async def test_async_json_max_bytes_stops_chunked_body_early(declared_length):
    import httpx

    from tldw_Server_API.app.core.exceptions import JSONDecodeError
    from tldw_Server_API.app.core.http_client import afetch_json, create_async_client

    sensitive_chunk = b"sensitive-upstream-body"
    chunks = [b'{"data":"', sensitive_chunk, b"x" * 32, b'"}']
    stream = _counting_async_stream(httpx, chunks)
    headers = {"Content-Type": "application/json"}
    if declared_length is not None:
        headers["Content-Length"] = declared_length

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            headers=headers,
            stream=stream,
        )

    client = create_async_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(JSONDecodeError) as exc_info:
            await afetch_json(
                method="GET",
                url="http://93.184.216.34/large-json",
                client=client,
                max_bytes=16,
            )
    finally:
        await client.aclose()

    assert stream.yielded < len(chunks)
    assert stream.close_count == 1
    assert sensitive_chunk.decode() not in str(exc_info.value)


@requires_httpx
@pytest.mark.asyncio
async def test_async_json_max_bytes_rejects_declared_oversize_before_body():
    import httpx

    from tldw_Server_API.app.core.exceptions import JSONDecodeError
    from tldw_Server_API.app.core.http_client import afetch_json, create_async_client

    stream = _counting_async_stream(httpx, [b'{"ok":true}'])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            headers={
                "Content-Type": "application/json",
                "Content-Length": "4096",
            },
            stream=stream,
        )

    client = create_async_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(JSONDecodeError, match="max_bytes"):
            await afetch_json(
                method="GET",
                url="http://93.184.216.34/declared-large-json",
                client=client,
                max_bytes=16,
            )
    finally:
        await client.aclose()

    assert stream.yielded == 0
    assert stream.close_count == 1


@requires_httpx
@pytest.mark.asyncio
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_bounded_json_redirect_without_location_rejects_before_body(status):
    import httpx

    from tldw_Server_API.app.core.exceptions import NetworkError
    from tldw_Server_API.app.core.http_client import afetch_json, create_async_client

    sensitive_body = b'{"secret":"must-not-be-read"}'
    stream = _counting_async_stream(httpx, [sensitive_body])
    callback_statuses: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            request=request,
            headers={"Content-Type": "application/json"},
            stream=stream,
        )

    def on_response(response_status: int, _headers: Mapping[str, str]) -> None:
        callback_statuses.append(response_status)

    client = create_async_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(
            NetworkError,
            match="^Redirect without Location header$",
        ) as exc_info:
            await afetch_json(
                method="GET",
                url="http://93.184.216.34/missing-location",
                client=client,
                max_bytes=1024,
                allow_redirects=True,
                on_response=on_response,
            )
    finally:
        await client.aclose()

    assert stream.yielded == 0
    assert stream.close_count == 1
    assert callback_statuses == []
    assert sensitive_body.decode() not in str(exc_info.value)


@requires_httpx
@pytest.mark.asyncio
async def test_bounded_json_cross_origin_redirect_strips_sensitive_headers(monkeypatch):
    import httpx

    from tldw_Server_API.app.core.http_client import afetch_json, create_async_client

    # Both mock origins must pass policy before redirect-header behavior is tested.
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "93.184.216.34,93.184.216.35")

    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "93.184.216.34":
            assert request.headers["authorization"] == "Bearer must-not-forward"
            assert request.headers["x-api-key"] == "must-not-forward"
            return httpx.Response(
                302,
                request=request,
                headers={
                    "Location": "http://93.184.216.35/final-json",
                },
            )
        seen_headers.update(request.headers)
        return httpx.Response(200, request=request, json={"ok": True})

    client = create_async_client(transport=httpx.MockTransport(handler))
    try:
        payload = await afetch_json(
            method="GET",
            url="http://93.184.216.34/start-json",
            client=client,
            headers={
                "Authorization": "Bearer must-not-forward",
                "X-Api-Key": "must-not-forward",
                "User-Agent": "gateway-test-client",
            },
            max_bytes=1024,
            allow_redirects=True,
        )
    finally:
        await client.aclose()

    assert payload == {"ok": True}
    assert "authorization" not in seen_headers
    assert "x-api-key" not in seen_headers
    assert seen_headers["user-agent"] == "gateway-test-client"


@requires_httpx
@pytest.mark.asyncio
async def test_async_json_response_callback_can_classify_status_before_parsing():
    import httpx

    from tldw_Server_API.app.core.http_client import (
        RetryPolicy,
        afetch_json,
        create_async_client,
    )

    class RejectedCredential(Exception):
        pass

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            request=request,
            json={"error": "sensitive upstream detail"},
        )

    async def on_response(status: int, headers: Mapping[str, str]) -> None:
        assert status == 401
        assert "application/json" in headers["content-type"]
        raise RejectedCredential

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        with pytest.raises(RejectedCredential):
            await afetch_json(
                method="GET",
                url="http://93.184.216.34/models",
                client=client,
                retry=RetryPolicy(attempts=1),
                on_response=on_response,
            )
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_httpx_bounded_response_rejects_bytewise_stream_after_limit() -> None:
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    class ByteStream(httpx.AsyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self.payload = payload
            self.bytes_yielded = 0

        async def __aiter__(self):
            for value in self.payload:
                self.bytes_yielded += 1
                yield bytes((value,))

    stream = ByteStream(b"x" * 4096)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, stream=stream)

    client = hc.create_async_client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(
            hc.NetworkError,
            match="^Response exceeds max_response_bytes limit$",
        ):
            await hc._httpx_arequest_io(
                client=client,
                method="GET",
                url="http://93.184.216.34/data",
                max_response_bytes=1024,
            )
        # This fixture yields one-byte raw chunks; the assertion characterizes
        # this stream only and is not a universal transport allocation bound.
        assert stream.bytes_yielded == 1025
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_httpx_bounded_compressed_error_skips_body_and_remains_usable() -> None:
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    class ExplodingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise AssertionError("error response body was consumed")
            yield b""  # pragma: no cover

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            request=request,
            stream=ExplodingStream(),
            headers={
                "Content-Encoding": "gzip",
                "X-Error-Code": "invalid-audio",
            },
        )

    client = hc.create_async_client(transport=httpx.MockTransport(handler))
    try:
        response = await hc._httpx_arequest_io(
            client=client,
            method="GET",
            url="http://93.184.216.34/data",
            max_response_bytes=1024,
        )
        assert response.status_code == 422
        assert response.content == b""
        assert response.text == ""
        assert response.headers["content-encoding"] == "gzip"
        assert response.headers["x-error-code"] == "invalid-audio"
        with pytest.raises(httpx.HTTPStatusError):
            response.raise_for_status()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_aiohttp_bounded_response_rejects_compressed_success_before_body_read() -> None:
    from unittest.mock import create_autospec

    import aiohttp

    from tldw_Server_API.app.core import http_client as hc

    class Content:
        reads = 0
        payload = b"x"

        async def read(self, _size: int) -> bytes:
            self.reads += 1
            raise AssertionError("compressed success body was consumed")

    content = Content()

    class Response:
        status = 200
        headers = {"Content-Encoding": "gzip"}
        url = "http://93.184.216.34/data"
        charset = "utf-8"

        def __init__(self) -> None:
            self.content = content

        def release(self) -> None:
            return None

    class RequestContext:
        async def __aenter__(self) -> Response:
            return Response()

        async def __aexit__(self, *_args: object) -> None:
            return None

    class Session:
        def request(self, *_args: object, **_kwargs: object) -> RequestContext:
            return RequestContext()

    session = create_autospec(aiohttp.ClientSession, instance=True, spec_set=True)
    session.request.side_effect = Session().request
    assert isinstance(session, aiohttp.ClientSession)
    with pytest.raises(
        hc.NetworkError,
        match="^Compressed responses are not allowed with max_response_bytes$",
    ):
        await hc._aiohttp_request_io(
            session=session,
            method="GET",
            url="http://93.184.216.34/data",
            max_response_bytes=1024,
        )

    assert content.reads == 0
    assert len(content.payload) < 1024


@pytest.mark.asyncio
async def test_aiohttp_bounded_response_forces_identity_and_disables_decompression() -> None:
    from unittest.mock import create_autospec

    import aiohttp

    from tldw_Server_API.app.core import http_client as hc

    class Content:
        def __init__(self) -> None:
            self.remaining = b"safe"
            self.returned_bytes = 0

        async def read(self, size: int) -> bytes:
            chunk = self.remaining[:size]
            self.remaining = self.remaining[size:]
            self.returned_bytes += len(chunk)
            return chunk

    content = Content()

    class Response:
        status = 200
        headers: dict[str, str] = {}
        url = "http://93.184.216.34/data"
        charset = "utf-8"

        def __init__(self) -> None:
            self.content = content

        def release(self) -> None:
            return None

    class RequestContext:
        async def __aenter__(self) -> Response:
            return Response()

        async def __aexit__(self, *_args: object) -> None:
            return None

    request_kwargs: list[dict[str, object]] = []

    class Session:
        def request(self, *_args: object, **kwargs: object) -> RequestContext:
            request_kwargs.append(kwargs)
            return RequestContext()

    session = create_autospec(aiohttp.ClientSession, instance=True, spec_set=True)
    session.request.side_effect = Session().request
    assert isinstance(session, aiohttp.ClientSession)
    response = await hc._aiohttp_request_io(
        session=session,
        method="GET",
        url="http://93.184.216.34/data",
        headers={"aCcEpT-EnCoDiNg": "gzip, br"},
        max_response_bytes=5,
    )

    assert response.content == b"safe"
    assert content.returned_bytes == 4
    assert request_kwargs[0]["headers"] == {"Accept-Encoding": "identity"}
    assert request_kwargs[0]["auto_decompress"] is False


@pytest.mark.asyncio
async def test_aiohttp_bounded_response_aborts_uncompressed_stream_at_limit_plus_one(monkeypatch) -> None:
    from unittest.mock import AsyncMock, create_autospec

    import aiohttp

    from tldw_Server_API.app.core import http_client as hc

    read_sizes: list[int] = []
    returned_sizes: list[int] = []

    class Content:
        remaining = b"x" * 4096

        async def read(self, size: int) -> bytes:
            read_sizes.append(size)
            chunk = self.remaining[:size]
            self.remaining = self.remaining[size:]
            returned_sizes.append(len(chunk))
            return chunk

    class Response:
        status = 200
        headers: dict[str, str] = {}
        url = "http://93.184.216.34/data"
        charset = "utf-8"
        content = Content()

        def release(self) -> None:
            return None

    class RequestContext:
        async def __aenter__(self) -> Response:
            return Response()

        async def __aexit__(self, *_args: object) -> None:
            return None

    class Session:
        def request(self, *_args: object, **_kwargs: object) -> RequestContext:
            return RequestContext()

    session = create_autospec(aiohttp.ClientSession, instance=True, spec_set=True)
    session.request.side_effect = Session().request
    monkeypatch.setattr(hc, "_avalidate_egress_or_raise", AsyncMock())
    assert isinstance(session, aiohttp.ClientSession)
    with pytest.raises(
        hc.ResponseTooLargeError,
        match="^Response exceeds max_response_bytes limit$",
    ):
        await hc.afetch(
            client=session,
            method="GET",
            url="http://93.184.216.34/data",
            max_response_bytes=1024,
        )

    assert read_sizes == [1025]
    assert returned_sizes == [1025]


@pytest.mark.asyncio
async def test_aiohttp_bounded_compressed_error_skips_body_and_remains_usable() -> None:
    from unittest.mock import create_autospec

    import aiohttp

    from tldw_Server_API.app.core import http_client as hc

    class Content:
        async def read(self, _size: int) -> bytes:
            raise AssertionError("error response body was consumed")

    class Response:
        status = 404
        headers = {
            "Content-Encoding": "gzip",
            "X-Error-Code": "not-found",
        }
        url = "http://93.184.216.34/data"
        charset = "utf-8"
        content = Content()

        def release(self) -> None:
            return None

    class RequestContext:
        async def __aenter__(self) -> Response:
            return Response()

        async def __aexit__(self, *_args: object) -> None:
            return None

    request_kwargs: list[dict[str, object]] = []

    class Session:
        def request(self, *_args: object, **kwargs: object) -> RequestContext:
            request_kwargs.append(kwargs)
            return RequestContext()

    session = create_autospec(aiohttp.ClientSession, instance=True, spec_set=True)
    session.request.side_effect = Session().request
    assert isinstance(session, aiohttp.ClientSession)
    response = await hc._aiohttp_request_io(
        session=session,
        method="GET",
        url="http://93.184.216.34/data",
        max_response_bytes=1024,
    )

    assert response.status_code == 404
    assert response.content == b""
    assert response.text == ""
    assert response.headers["Content-Encoding"] == "gzip"
    assert response.headers["X-Error-Code"] == "not-found"
    assert request_kwargs[0]["headers"] == {"Accept-Encoding": "identity"}
    assert request_kwargs[0]["auto_decompress"] is False


@requires_httpx
@pytest.mark.asyncio
async def test_stream_cancellation_propagates():
    import httpx
    from tldw_Server_API.app.core.http_client import astream_bytes, create_async_client

    big = b"x" * (1024 * 1024)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, content=big, headers={"Content-Type": "application/octet-stream"})

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)

    async def reader():
        async for _ in astream_bytes(method="GET", url="http://93.184.216.34/stream", client=client, chunk_size=65536):
            # Simulate consumer cancellation mid-stream
            raise asyncio.CancelledError

    task = asyncio.create_task(reader())
    with pytest.raises(asyncio.CancelledError):
        await task
    await client.aclose()


@requires_httpx
def test_metrics_increment_on_successful_request():
    import httpx
    from tldw_Server_API.app.core.http_client import fetch, create_client
    from tldw_Server_API.app.core.Metrics import get_metrics_registry
    from tldw_Server_API.app.core.Metrics.http_client_metrics import register_http_client_metrics

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, text="ok")

    transport = httpx.MockTransport(handler)
    client = create_client(transport=transport)
    try:
        reg = get_metrics_registry()
        # Other tests replace the global registry, and the new one lacks these families.
        register_http_client_metrics(reg)
        before = reg.get_cumulative_counter_total("http_client_requests_total")
        fetch(method="GET", url="http://93.184.216.34/ok", client=client)
        assert reg.get_cumulative_counter_total("http_client_requests_total") == before + 1
    finally:
        client.close()


@requires_httpx
def test_proxy_allowlist_dict_form_allows(monkeypatch):
    from tldw_Server_API.app.core.http_client import create_client
    import tldw_Server_API.app.core.http_client as hc

    # Allow a specific proxy host via allowlist and verify dict-form proxies pass
    monkeypatch.setattr(hc, "PROXY_ALLOWLIST", {"proxy.internal"})
    client = create_client(proxies={"http": "http://proxy.internal:8080", "https": "http://proxy.internal:8080"})
    try:
        assert client is not None
    finally:
        client.close()


@requires_httpx
@pytest.mark.asyncio
async def test_mixed_host_redirect_egress_denied(monkeypatch):
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, create_async_client
    from tldw_Server_API.app.core.exceptions import EgressPolicyError, RetryExhaustedError

    # Force private IP blocking on for this test
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")

    # First hop is a public IP; redirect points to 127.0.0.1 which must be denied by egress
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "93.184.216.34":  # example.com
            return httpx.Response(302, request=request, headers={"Location": "http://127.0.0.1/blocked"})
        return httpx.Response(200, request=request, text="ok")

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        # Some stacks may surface per-hop egress denial as a terminal retry failure;
        # accept either explicit egress error or retry exhaustion here.
        with pytest.raises((EgressPolicyError, RetryExhaustedError)):
            await afetch(method="GET", url="http://93.184.216.34/start", client=client)
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_afetch_pins_dns_resolution_for_subsequent_egress_checks(monkeypatch):
    import httpx
    import types
    from tldw_Server_API.app.core.http_client import afetch, create_async_client
    from tldw_Server_API.app.core.Security import egress as egress_mod

    observed_pins: list[object] = []

    def _fake_policy(url: str, *, block_private_override=None, resolved_ips_override=None, pinned_resolved_ips=None):  # noqa: ARG001
        observed_pins.append(pinned_resolved_ips)
        if pinned_resolved_ips is None:
            return types.SimpleNamespace(
                allowed=True,
                reason=None,
                resolved_ips=("93.184.216.34",),
            )
        return types.SimpleNamespace(
            allowed=True,
            reason=None,
            resolved_ips=tuple(pinned_resolved_ips),
        )

    monkeypatch.setattr(egress_mod, "evaluate_url_policy", _fake_policy)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, request=request, headers={"Location": "/next"})
        return httpx.Response(200, request=request, text="ok")

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        resp = await afetch(method="GET", url="http://93.184.216.34/start", client=client, allow_redirects=True)
        assert resp.status_code == 200
        assert observed_pins
        assert observed_pins[0] is None
        assert all(v == ("93.184.216.34",) for v in observed_pins[1:])
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_apost_runs_egress_validation_off_event_loop(monkeypatch):
    import types

    import tldw_Server_API.app.core.http_client as hc

    calls: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

    async def _fake_to_thread(func, *args, **kwargs):
        calls.append((func, args, kwargs))
        return func(*args, **kwargs)

    class _DummyClient:
        async def post(self, *args, **kwargs):  # noqa: ARG002
            return types.SimpleNamespace(status_code=200)

    monkeypatch.setattr(hc.asyncio, "to_thread", _fake_to_thread)
    monkeypatch.setattr(hc, "_validate_egress_or_raise", lambda *args, **kwargs: None)

    response = await hc.apost(url="https://example.com/api", client=_DummyClient())

    assert response.status_code == 200
    assert calls
    assert calls[0][0] is hc._validate_egress_or_raise


@requires_httpx
@pytest.mark.asyncio
async def test_dns_resolution_error_not_retried():
    """
    Ensure DNS/unknown-host style errors are treated as permanent and not retried.

    We simulate this by raising a socket.gaierror from the transport handler
    and assert that afetch only invokes the handler once.
    """
    import httpx
    import socket
    from tldw_Server_API.app.core.http_client import afetch, create_async_client, RetryPolicy
    from tldw_Server_API.app.core.exceptions import NetworkError

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        # Simulate OS-level DNS resolution failure
        raise socket.gaierror(8, "nodename nor servname provided, or not known")

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        policy = RetryPolicy(attempts=3)
        with pytest.raises(NetworkError):
            # The mock raises the DNS error. Keep the preliminary URL check offline.
            await afetch(method="GET", url="http://93.184.216.34/dns", client=client, retry=policy)
        # Handler should be called exactly once; no retries on DNS failures
        assert calls["n"] == 1
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_non_dns_network_error_is_retried():
    """
    Ensure non-DNS network errors (e.g., generic connect failures) still honor
    the retry policy and attempt the request multiple times.
    """
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, create_async_client, RetryPolicy
    from tldw_Server_API.app.core.exceptions import NetworkError

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        # Simulate a generic connection failure that is not a DNS error
        raise httpx.ConnectError("connect failed", request=request)

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        policy = RetryPolicy(attempts=3)
        # After exhausting attempts, afetch should raise NetworkError
        with pytest.raises(NetworkError):
            await afetch(method="GET", url="http://93.184.216.34/non_dns", client=client, retry=policy)
        # Handler should be invoked once per attempt
        assert calls["n"] == 3
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_non_dns_network_error_does_not_retry_unsafe_post_by_default():
    """An ambiguous POST failure must not be replayed without an unsafe opt-in."""
    import httpx

    from tldw_Server_API.app.core.exceptions import NetworkError
    from tldw_Server_API.app.core.http_client import RetryPolicy, afetch, create_async_client

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("connect failed", request=request)

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        with pytest.raises(NetworkError):
            await afetch(
                method="POST",
                url="http://93.184.216.34/ambiguous-post",
                client=client,
                retry=RetryPolicy(attempts=3, backoff_base_ms=1),
            )
        assert calls["n"] == 1
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_retry_on_unsafe_default_no_retry():
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, create_async_client, RetryPolicy

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, request=request, text="server error")
        return httpx.Response(200, request=request, text="ok")

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        # retry_on_unsafe defaults to False; expect no retry for POST
        resp = await afetch(method="POST", url="http://93.184.216.34/unsafe", client=client, retry=RetryPolicy(attempts=2))
        assert resp.status_code == 500
        assert calls["n"] == 1
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_retry_on_unsafe_true_does_retry():
    import httpx
    from tldw_Server_API.app.core.http_client import afetch, create_async_client, RetryPolicy

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 2:
            return httpx.Response(500, request=request, text="server error")
        return httpx.Response(200, request=request, text="ok")

    transport = httpx.MockTransport(handler)
    client = create_async_client(transport=transport)
    try:
        policy = RetryPolicy(attempts=2, retry_on_unsafe=True)
        resp = await afetch(method="POST", url="http://93.184.216.34/unsafe", client=client, retry=policy)
        assert resp.status_code == 200
        assert calls["n"] == 2
    finally:
        await client.aclose()


@requires_httpx
@pytest.mark.asyncio
async def test_stream_response_callback_httpx_runs_once_before_body_with_case_insensitive_read_only_headers(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []
    seen_headers: Mapping[str, str] | None = None

    @asynccontextmanager
    async def fake_httpx_stream_io(**_kwargs):
        request = httpx.Request("GET", "http://93.184.216.34/stream")
        response = httpx.Response(200, request=request, headers={"X-Request-ID": "request-1"})

        async def body():
            events.append("body")
            yield b"audio"

        try:
            yield response, body()
        finally:
            events.append("close")

    async def on_response(status: int, headers: Mapping[str, str]) -> None:
        nonlocal seen_headers
        await asyncio.sleep(0)
        events.append(f"callback:{status}")
        seen_headers = headers
        assert headers.get("x-request-id") == "request-1"
        assert headers.get("X-REQUEST-ID") == "request-1"
        with pytest.raises(TypeError):
            headers["new-header"] = "not-allowed"  # type: ignore[index]

    monkeypatch.setattr(hc, "_httpx_stream_io", fake_httpx_stream_io)

    async with httpx.AsyncClient() as client:
        chunks = [
            chunk
            async for chunk in hc._astream_bytes_httpx(
                method="GET",
                url="http://93.184.216.34/stream",
                client=client,
                on_response=on_response,
            )
        ]

    assert chunks == [b"audio"]
    assert events == ["callback:200", "body", "close"]
    assert isinstance(seen_headers, Mapping)


@pytest.mark.asyncio
async def test_stream_response_callback_aiohttp_sync_runs_once_before_body_with_case_insensitive_headers(monkeypatch):
    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []

    class Response:
        status = 200
        url = "http://93.184.216.34/stream"
        headers = {"Content-TYPE": "audio/mpeg"}

    @asynccontextmanager
    async def fake_aiohttp_stream_io(**_kwargs):
        async def body():
            events.append("body")
            yield b"audio"

        try:
            yield Response(), body()
        finally:
            events.append("close")

    def on_response(status: int, headers: Mapping[str, str]) -> None:
        events.append(f"callback:{status}:{headers.get('CONTENT-type')}")

    monkeypatch.setattr(hc, "_aiohttp_stream_io", fake_aiohttp_stream_io)

    chunks = [
        chunk
        async for chunk in hc._astream_bytes_aiohttp(
            method="GET",
            url="http://93.184.216.34/stream",
            client=object(),
            on_response=on_response,
        )
    ]

    assert chunks == [b"audio"]
    assert events == ["callback:200:audio/mpeg", "body", "close"]


@requires_httpx
@pytest.mark.asyncio
async def test_stream_response_callback_httpx_runs_before_non_success_classification(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []

    @asynccontextmanager
    async def fake_httpx_stream_io(**_kwargs):
        request = httpx.Request("GET", "http://93.184.216.34/missing")
        response = httpx.Response(404, request=request, headers={"X-Error": "missing"})

        async def body():
            events.append("body")
            yield b"error"

        try:
            yield response, body()
        finally:
            events.append("close")

    def on_response(status: int, headers: Mapping[str, str]) -> None:
        events.append(f"callback:{status}:{headers.get('x-error')}")

    monkeypatch.setattr(hc, "_httpx_stream_io", fake_httpx_stream_io)

    async with httpx.AsyncClient() as client:
        with pytest.raises(hc.NetworkError, match=r"^HTTP 404$"):
            async for _ in hc._astream_bytes_httpx(
                method="GET",
                url="http://93.184.216.34/missing",
                client=client,
                retry=hc.RetryPolicy(attempts=1),
                on_response=on_response,
            ):
                pass

    assert events == ["callback:404:missing", "close"]


@pytest.mark.asyncio
async def test_stream_response_callback_aiohttp_does_not_read_non_success_body(monkeypatch):
    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []

    class Response:
        status = 400
        url = "http://93.184.216.34/bad"
        headers = {"X-Error": "bad-request"}

        async def read(self) -> bytes:
            events.append("read")
            return b"error"

    @asynccontextmanager
    async def fake_aiohttp_stream_io(**_kwargs):
        async def body():
            events.append("body")
            yield b"error"

        try:
            yield Response(), body()
        finally:
            events.append("close")

    async def on_response(status: int, headers: Mapping[str, str]) -> None:
        events.append(f"callback:{status}:{headers.get('X-ERROR')}")

    monkeypatch.setattr(hc, "_aiohttp_stream_io", fake_aiohttp_stream_io)

    with pytest.raises(hc.NetworkError, match="HTTP 400"):
        async for _ in hc._astream_bytes_aiohttp(
            method="GET",
            url="http://93.184.216.34/bad",
            client=object(),
            retry=hc.RetryPolicy(attempts=1),
            on_response=on_response,
        ):
            pass

    assert events == ["callback:400:bad-request", "close"]


@requires_httpx
@pytest.mark.asyncio
async def test_stream_response_callback_httpx_exception_is_unchanged_and_closes_once(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []
    error = httpx.ReadError("callback failed")

    @asynccontextmanager
    async def fake_httpx_stream_io(**_kwargs):
        request = httpx.Request("GET", "http://93.184.216.34/stream")
        response = httpx.Response(200, request=request)

        async def body():
            events.append("body")
            yield b"audio"

        try:
            yield response, body()
        finally:
            events.append("close")

    def on_response(_status: int, _headers: Mapping[str, str]) -> None:
        raise error

    monkeypatch.setattr(hc, "_httpx_stream_io", fake_httpx_stream_io)

    async with httpx.AsyncClient() as client:
        with pytest.raises(httpx.ReadError) as exc_info:
            async for _ in hc._astream_bytes_httpx(
                method="GET",
                url="http://93.184.216.34/stream",
                client=client,
                on_response=on_response,
            ):
                pass

    assert exc_info.value is error
    assert events == ["close"]


@pytest.mark.asyncio
async def test_stream_response_callback_aiohttp_exception_is_unchanged_and_closes_once(monkeypatch):
    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []
    error = ValueError("callback failed")

    class Response:
        status = 200
        url = "http://93.184.216.34/stream"
        headers: dict[str, str] = {}

    @asynccontextmanager
    async def fake_aiohttp_stream_io(**_kwargs):
        async def body():
            events.append("body")
            yield b"audio"

        try:
            yield Response(), body()
        finally:
            events.append("close")

    async def on_response(_status: int, _headers: Mapping[str, str]) -> None:
        raise error

    monkeypatch.setattr(hc, "_aiohttp_stream_io", fake_aiohttp_stream_io)

    with pytest.raises(ValueError) as exc_info:
        async for _ in hc._astream_bytes_aiohttp(
            method="GET",
            url="http://93.184.216.34/stream",
            client=object(),
            on_response=on_response,
        ):
            pass

    assert exc_info.value is error
    assert events == ["close"]


@requires_httpx
@pytest.mark.asyncio
async def test_stream_response_callback_httpx_cancellation_propagates_and_closes_once(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []

    @asynccontextmanager
    async def fake_httpx_stream_io(**_kwargs):
        request = httpx.Request("GET", "http://93.184.216.34/stream")
        response = httpx.Response(200, request=request)

        async def body():
            events.append("body")
            yield b"audio"

        try:
            yield response, body()
        finally:
            events.append("close")

    def on_response(_status: int, _headers: Mapping[str, str]) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(hc, "_httpx_stream_io", fake_httpx_stream_io)

    async with httpx.AsyncClient() as client:
        with pytest.raises(asyncio.CancelledError):
            async for _ in hc._astream_bytes_httpx(
                method="GET",
                url="http://93.184.216.34/stream",
                client=client,
                on_response=on_response,
            ):
                pass

    assert events == ["close"]


@pytest.mark.asyncio
async def test_stream_response_callback_aiohttp_cancellation_propagates_and_closes_once(monkeypatch):
    from tldw_Server_API.app.core import http_client as hc

    events: list[str] = []

    class Response:
        status = 200
        url = "http://93.184.216.34/stream"
        headers: dict[str, str] = {}

    @asynccontextmanager
    async def fake_aiohttp_stream_io(**_kwargs):
        async def body():
            events.append("body")
            yield b"audio"

        try:
            yield Response(), body()
        finally:
            events.append("close")

    async def on_response(_status: int, _headers: Mapping[str, str]) -> None:
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    monkeypatch.setattr(hc, "_aiohttp_stream_io", fake_aiohttp_stream_io)

    with pytest.raises(asyncio.CancelledError):
        async for _ in hc._astream_bytes_aiohttp(
            method="GET",
            url="http://93.184.216.34/stream",
            client=object(),
            on_response=on_response,
        ):
            pass

    assert events == ["close"]


@requires_httpx
@pytest.mark.asyncio
async def test_stream_response_no_callback_preserves_httpx_body_iteration(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    @asynccontextmanager
    async def fake_httpx_stream_io(**_kwargs):
        request = httpx.Request("GET", "http://93.184.216.34/stream")
        response = httpx.Response(200, request=request)

        async def body():
            yield b"one"
            yield b"two"

        yield response, body()

    monkeypatch.setattr(hc, "_httpx_stream_io", fake_httpx_stream_io)

    async with httpx.AsyncClient() as client:
        chunks = [
            chunk
            async for chunk in hc._astream_bytes_httpx(
                method="GET",
                url="http://93.184.216.34/stream",
                client=client,
            )
        ]

    assert chunks == [b"one", b"two"]


@pytest.mark.asyncio
async def test_stream_response_no_callback_preserves_aiohttp_body_iteration(monkeypatch):
    from tldw_Server_API.app.core import http_client as hc

    class Response:
        status = 200
        url = "http://93.184.216.34/stream"
        headers: dict[str, str] = {}

    @asynccontextmanager
    async def fake_aiohttp_stream_io(**_kwargs):
        async def body():
            yield b"one"
            yield b"two"

        yield Response(), body()

    monkeypatch.setattr(hc, "_aiohttp_stream_io", fake_aiohttp_stream_io)

    chunks = [
        chunk
        async for chunk in hc._astream_bytes_aiohttp(
            method="GET",
            url="http://93.184.216.34/stream",
            client=object(),
        )
    ]

    assert chunks == [b"one", b"two"]


@requires_httpx
@pytest.mark.asyncio
async def test_stream_response_duplicate_headers_httpx_are_comma_joined(monkeypatch):
    import httpx

    from tldw_Server_API.app.core import http_client as hc

    seen: dict[str, str | None] = {}

    @asynccontextmanager
    async def fake_httpx_stream_io(**_kwargs):
        request = httpx.Request("GET", "http://93.184.216.34/stream")
        response = httpx.Response(
            200,
            request=request,
            headers=[
                ("Content-Type", "audio/mpeg"),
                ("content-type", "audio/wav"),
                ("X-Trace", "one"),
                ("x-trace", "two"),
            ],
        )

        async def body():
            yield b"audio"

        yield response, body()

    def on_response(_status: int, headers: Mapping[str, str]) -> None:
        seen["content-type"] = headers.get("CONTENT-TYPE")
        seen["x-trace"] = headers.get("x-trace")

    monkeypatch.setattr(hc, "_httpx_stream_io", fake_httpx_stream_io)

    async with httpx.AsyncClient() as client:
        chunks = [
            chunk
            async for chunk in hc._astream_bytes_httpx(
                method="GET",
                url="http://93.184.216.34/stream",
                client=client,
                on_response=on_response,
            )
        ]

    assert chunks == [b"audio"]
    assert seen == {"content-type": "audio/mpeg, audio/wav", "x-trace": "one, two"}


@pytest.mark.asyncio
async def test_stream_response_duplicate_headers_aiohttp_are_comma_joined(monkeypatch):
    from multidict import CIMultiDict

    from tldw_Server_API.app.core import http_client as hc

    seen: dict[str, str | None] = {}

    class Response:
        status = 200
        url = "http://93.184.216.34/stream"
        headers = CIMultiDict(
            [
                ("Content-Type", "audio/mpeg"),
                ("content-type", "audio/wav"),
                ("X-Trace", "one"),
                ("x-trace", "two"),
            ]
        )

    @asynccontextmanager
    async def fake_aiohttp_stream_io(**_kwargs):
        async def body():
            yield b"audio"

        yield Response(), body()

    def on_response(_status: int, headers: Mapping[str, str]) -> None:
        seen["content-type"] = headers.get("CONTENT-TYPE")
        seen["x-trace"] = headers.get("x-trace")

    monkeypatch.setattr(hc, "_aiohttp_stream_io", fake_aiohttp_stream_io)

    chunks = [
        chunk
        async for chunk in hc._astream_bytes_aiohttp(
            method="GET",
            url="http://93.184.216.34/stream",
            client=object(),
            on_response=on_response,
        )
    ]

    assert chunks == [b"audio"]
    assert seen == {"content-type": "audio/mpeg, audio/wav", "x-trace": "one, two"}


@pytest.mark.parametrize("grouped", [False, True])
def test_metric_registration_suppresses_noncritical_failure(grouped):
    if grouped and sys.version_info < (3, 12):
        pytest.skip("contextlib.suppress supports exception groups on Python 3.12+")
    from tldw_Server_API.app.core.Metrics import http_client_metrics

    calls: list[str] = []

    def fail_registration(definition):
        calls.append(definition.name)
        error = ValueError("metric registration failed")
        raise builtins.ExceptionGroup("metrics", [error]) if grouped else error

    # Must not raise: each family's failing registration is skipped on its own.
    http_client_metrics.register_http_client_metrics(types.SimpleNamespace(register_metric=fail_registration))  # type: ignore[arg-type]
    assert len(calls) == 4


def test_metric_registration_propagates_unexpected_failure():
    from tldw_Server_API.app.core.Metrics import http_client_metrics

    class UnexpectedMetricError(Exception):
        pass

    def fail_registration(definition):
        raise UnexpectedMetricError("unexpected metric failure")

    with pytest.raises(UnexpectedMetricError, match="unexpected metric failure"):
        http_client_metrics.register_http_client_metrics(types.SimpleNamespace(register_metric=fail_registration))  # type: ignore[arg-type]


@requires_httpx
@pytest.mark.parametrize("body", [b'{"k": "v"}\x00\xff\r\n', '{"event": "café"}'])
@pytest.mark.parametrize("bounded", [False, True])
def test_fetch_content_is_sent_byte_for_byte(body: str | bytes, bounded: bool) -> None:
    """Preserve raw request bytes on both sync response paths without deprecated data=."""
    import warnings

    import httpx

    from tldw_Server_API.app.core import http_client as hc

    sent: list[bytes] = []
    observed: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200, stream=httpx.ByteStream(b"ok"))

    with hc.create_client(transport=httpx.MockTransport(handler)) as client:
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            hc.fetch(
                method="POST",
                url="http://93.184.216.34/hook",
                client=client,
                content=body,
                max_response_bytes=16 if bounded else None,
                on_response_chunk=observed.append if bounded else None,
                retry=hc.RetryPolicy(attempts=1),
            )
    assert observed == ([2] if bounded else [])
    assert sent == [body if isinstance(body, bytes) else body.encode("utf-8")]


@pytest.mark.parametrize("other", ["data", "json", "files"])
def test_fetch_content_cannot_be_combined_with_another_body(other: str) -> None:
    """Ambiguous body arguments must fail before a request is issued."""
    from tldw_Server_API.app.core import http_client as hc

    with pytest.raises(ValueError, match="content cannot be combined"):
        hc.fetch(method="POST", url="http://93.184.216.34/hook", content=b"x", **{other: {"k": "v"}})


# --- afetch(content=...): raw request bodies (TASK-13950.11) -----------------------------


@requires_httpx
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [b'{"k": "v"}\x00\xff\r\n', '{"event": "café"}'],
    ids=["bytes", "str"],
)
async def test_afetch_content_is_sent_byte_for_byte(body):
    import warnings

    import httpx

    from tldw_Server_API.app.core import http_client as hc

    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(200)

    async with hc.create_async_client(transport=httpx.MockTransport(handler)) as client:
        with warnings.catch_warnings():
            # data=<str|bytes> is deprecated in httpx; content= must not go that way.
            warnings.simplefilter("error", DeprecationWarning)
            await hc.afetch(
                method="POST",
                url="http://93.184.216.34/hook",
                client=client,
                content=body,
                retry=hc.RetryPolicy(attempts=1),
            )

    (sent_body,) = sent
    assert sent_body == (body if isinstance(body, bytes) else body.encode("utf-8"))


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["data", "json", "files"])
async def test_afetch_content_cannot_be_combined_with_another_body(other):
    from tldw_Server_API.app.core import http_client as hc

    with pytest.raises(ValueError, match="content cannot be combined"):
        await hc.afetch(method="POST", url="http://93.184.216.34/hook", content=b"x", **{other: {"k": "v"}})


@pytest.mark.asyncio
async def test_aiohttp_request_io_sends_content_as_the_raw_body():
    from unittest.mock import create_autospec

    aiohttp = pytest.importorskip("aiohttp")

    from tldw_Server_API.app.core import http_client as hc

    class Response:
        status = 200
        headers: dict[str, str] = {}
        url = "http://93.184.216.34/hook"
        charset = "utf-8"

        async def read(self) -> bytes:
            return b"ok"

        def release(self) -> None:
            return None

    class RequestContext:
        async def __aenter__(self) -> Response:
            return Response()

        async def __aexit__(self, *_args: object) -> None:
            return None

    request_kwargs: list[dict[str, object]] = []

    def request(*_args: object, **kwargs: object) -> RequestContext:
        request_kwargs.append(kwargs)
        return RequestContext()

    session = create_autospec(aiohttp.ClientSession, instance=True, spec_set=True)
    session.request.side_effect = request
    await hc._aiohttp_request_io(
        session=session,
        method="POST",
        url="http://93.184.216.34/hook",
        content=b"\x00raw\xff",
    )

    assert request_kwargs[0]["data"] == b"\x00raw\xff"
