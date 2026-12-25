"""Count HTTPX response chunks and closure through the registered webhook adapter."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from tldw_Server_API.app.core import Metrics
from tldw_Server_API.app.core.Security import egress
from tldw_Server_API.app.core.Workflows.adapters.integration import webhook

pytestmark = pytest.mark.asyncio


class CountingBody(httpx.SyncByteStream):
    """A response whose consumption is observable even when the request fails."""

    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks
        self.count = 0
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.chunks:
            self.count += 1
            yield chunk

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Exercise HTTPX's real response lifecycle against in-process streams."""
    monkeypatch.setattr(webhook, "is_test_mode", lambda: False)
    monkeypatch.setattr(egress, "is_webhook_url_allowed_for_tenant", lambda *_args, **_kw: True)
    monkeypatch.setattr(webhook, "resolve_artifacts_dir", lambda _: tmp_path)
    monkeypatch.delenv("WORKFLOWS_VALIDATE_DEFAULT_AUTH", raising=False)
    client_factory = webhook._wf_create_client

    async def send(handler, **options):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            webhook, "_wf_create_client", lambda **kwargs: client_factory(transport=transport, **kwargs)
        )
        return await webhook.run_webhook_adapter(
            {"url": "https://example.test/first", "method": "POST", "save_response_body": True, **options},
            {"tenant_id": "default", "user_id": "1", "add_artifact": Mock()},
        )

    return send


@pytest.mark.parametrize("status_code", [200, 422, 500])
@pytest.mark.parametrize(("headers", "consumed"), [({"content-length": "12"}, 0), ({}, 2)])
async def test_oversize_stops_before_tail(dispatch, tmp_path, status_code, headers, consumed):
    """Reject a known oversize immediately and stop an unknown size at its first excess."""
    body = CountingBody(b"abcd", b"efgh", b"tail")
    out = await dispatch(lambda _: httpx.Response(status_code, headers=headers, stream=body), max_bytes=4)
    assert out == {"dispatched": False, "status_code": status_code, "error": "response_too_large"}  # nosec B101 - pytest
    assert body.closed and body.count == consumed  # nosec B101 - pytest
    assert not (tmp_path / "webhook_response_body.json").exists()  # nosec B101 - pytest


async def test_redirect_skips_body_and_reuses_bounded_json(dispatch, tmp_path, monkeypatch):
    """Close each hop, preserve redirect method rules and write just the accepted result."""
    redirect = CountingBody(b"ignored")
    final = CountingBody(b'{"x":', b"1}")
    calls = []
    metric = Mock()
    monkeypatch.setattr(Metrics, "increment_counter", metric)

    def handle(request):
        calls.append((request.method, request.url.path))
        if len(calls) == 1:
            return httpx.Response(303, headers={"location": "/final"}, stream=redirect)
        return httpx.Response(201, stream=final)

    out = await dispatch(handle, follow_redirects=True, max_bytes=7)
    assert calls == [("POST", "/first"), ("GET", "/final")]  # nosec B101 - pytest
    assert redirect.closed and redirect.count == 0  # nosec B101 - pytest
    assert final.closed and final.count == 2  # nosec B101 - pytest
    assert out == {"dispatched": True, "status_code": 201, "response_json": {"x": 1}}  # nosec B101 - pytest
    saved = (tmp_path / "webhook_response_body.json").read_bytes()
    assert len(saved) <= 7 and json.loads(saved) == out["response_json"]  # nosec B101 - pytest
    metric.assert_any_call("workflows_webhook_deliveries_total", labels={"status": "delivered", "host": "example.test"})


@pytest.mark.parametrize("limit", [None, 5])
async def test_failed_status_keeps_plain_response(dispatch, tmp_path, limit):
    """HTTP errors with accepted responses still expose their status and text."""
    body = CountingBody(b"hello")
    out = await dispatch(lambda _: httpx.Response(422, stream=body), max_bytes=limit)
    assert out == {"dispatched": False, "status_code": 422, "response_text": "hello"}  # nosec B101 - pytest
    assert (tmp_path / "webhook_response_body.json").read_bytes() == b"hello"  # nosec B101 - pytest
    assert body.closed and body.count == 1  # nosec B101 - pytest


@pytest.mark.parametrize(
    ("location", "expected", "hops"),
    [(None, "redirect_missing_location", 1), ("/again", "redirects_exceeded", 2)],
)
async def test_redirect_errors_close_every_stream(dispatch, location, expected, hops):
    """Neither rejected redirects nor intermediate hops should consume content."""
    bodies = []

    def handle(request):
        bodies.append(CountingBody(b"unused"))
        return httpx.Response(307, headers={"location": location} if location else {}, stream=bodies[-1])

    out = await dispatch(handle, follow_redirects=True, max_redirects=1)
    assert out == {"dispatched": False, "error": expected}  # nosec B101 - pytest
    assert len(bodies) == hops  # nosec B101 - pytest
    assert all(body.closed and not body.count for body in bodies)  # nosec B101 - pytest


async def test_declared_length_does_not_replace_chunk_counting(dispatch, tmp_path):
    """Compressed wire length can be smaller than the decoded body."""
    import gzip

    compressed = gzip.compress(b"A" * 1024)
    body = CountingBody(compressed)
    headers = {"content-encoding": "gzip", "content-length": str(len(compressed))}
    result = await dispatch(lambda _: httpx.Response(200, stream=body, headers=headers), max_bytes=len(compressed))
    assert result["error"] == "response_too_large"  # nosec B101 - pytest
    assert body.closed  # nosec B101 - pytest
    assert not (tmp_path / "webhook_response_body.json").exists()  # nosec B101 - pytest


async def test_gzip_decompression_bomb_is_bounded_and_requests_identity(dispatch, tmp_path):
    """Single-chunk gzip bomb cannot decompress past max_bytes and Accept-Encoding: identity is sent (#5157 C1)."""
    import gzip
    import tracemalloc

    bomb = gzip.compress(b"\x00" * (4 * 1024 * 1024))
    seen_accept_encoding: list[str | None] = []
    body = CountingBody(bomb)

    def handle(request: httpx.Request) -> httpx.Response:
        seen_accept_encoding.append(request.headers.get("accept-encoding"))
        return httpx.Response(
            200,
            headers={"content-encoding": "gzip", "content-length": str(len(bomb))},
            stream=body,
        )

    tracemalloc.start()
    try:
        result = await dispatch(handle, max_bytes=4096)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert seen_accept_encoding == ["identity"]  # nosec B101 - pytest
    assert result == {"dispatched": False, "status_code": 200, "error": "response_too_large"}  # nosec B101 - pytest
    assert body.closed  # nosec B101 - pytest
    # Must NOT have decompressed the 4 MiB payload into RAM.
    assert peak < 1024 * 1024  # nosec B101 - pytest


async def test_httpx_errors_are_caught_and_invalid_max_bytes_fails_closed(dispatch):
    """httpx.HTTPError subclasses are sanitized and invalid max_bytes never fails open (#5157 I2/I4)."""
    for bad in ("10kb", -1, True):
        out = await dispatch(lambda _: httpx.Response(200, content=b"ok"), max_bytes=bad)
        assert out == {"dispatched": False, "error": "invalid_max_bytes"}  # nosec B101 - pytest

    def _timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("secret-url-token")

    res_timeout = await dispatch(_timeout, max_bytes=64)
    assert res_timeout == {"dispatched": False, "error": "Workflow webhook dispatch timed out"}  # nosec B101 - pytest

    def _read_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadError("secret-url-token")

    res_err = await dispatch(_read_err, max_bytes=64)
    assert res_err == {"dispatched": False, "error": "Workflow webhook dispatch failed"}  # nosec B101 - pytest


async def test_redirect_hardening_strips_cross_origin_headers_blocks_downgrade_and_honors_zero_redirects(dispatch):
    """Redirects honor max_redirects=0, block HTTPS->HTTP downgrade, and strip cross-origin/body headers (#5157 I5)."""
    # max_redirects=0 must reject the very first redirect.
    zero_res = await dispatch(
        lambda _: httpx.Response(302, headers={"location": "/next"}),
        follow_redirects=True,
        max_redirects=0,
    )
    assert zero_res == {"dispatched": False, "error": "redirects_exceeded"}  # nosec B101 - pytest

    # HTTPS -> HTTP downgrade must be rejected.
    downgrade_res = await dispatch(
        lambda _: httpx.Response(302, headers={"location": "http://example.test/insecure"}),
        follow_redirects=True,
        max_redirects=2,
    )
    assert downgrade_res == {"dispatched": False, "error": "redirect_scheme_downgrade"}  # nosec B101 - pytest

    # Cross-origin 302 strips Authorization, X-API-KEY, X-Workflows-Signature, and Content-Type.
    hop_headers: list[dict[str, str]] = []

    def handle_cross(request: httpx.Request) -> httpx.Response:
        hop_headers.append({k.lower(): v for k, v in request.headers.items()})
        if len(hop_headers) == 1:
            return httpx.Response(302, headers={"location": "https://other.example/dest"})
        return httpx.Response(200, json={"ok": True})

    res_cross = await dispatch(
        handle_cross,
        follow_redirects=True,
        max_redirects=2,
        headers={"Authorization": "Bearer secret", "X-API-KEY": "k", "Content-Type": "application/json"},
        signing={"secret": "my-secret"},
    )
    assert res_cross["dispatched"] is True  # nosec B101 - pytest
    assert "authorization" in hop_headers[0] and "x-workflows-signature" in hop_headers[0]  # nosec B101 - pytest
    for stripped in ("authorization", "x-api-key", "x-workflows-signature", "x-hub-signature-256", "content-type"):
        assert stripped not in hop_headers[1]  # nosec B101 - pytest


async def test_max_bytes_none_does_not_set_bounded_extension_and_head_ignores_content_length(dispatch):
    """max_bytes=None preserves http_client error-body sampling and HEAD ignores Content-Length (#5157 I1/M2)."""
    seen_extensions: list[dict] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen_extensions.append(dict(request.extensions))
        return httpx.Response(200, headers={"content-length": "999999"}, content=b"")

    out_unbounded = await dispatch(handle, max_bytes=None)
    assert out_unbounded["dispatched"] is True  # nosec B101 - pytest
    assert "tldw_bounded_response" not in seen_extensions[0]  # nosec B101 - pytest

    out_head = await dispatch(handle, method="HEAD", max_bytes=16)
    assert out_head["dispatched"] is True  # nosec B101 - pytest
    assert seen_extensions[1].get("tldw_bounded_response") is True  # nosec B101 - pytest
