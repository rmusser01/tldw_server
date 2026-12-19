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
