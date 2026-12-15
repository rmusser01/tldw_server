"""Retry records expose the request destination and retry decision safely."""
import logging
from contextlib import asynccontextmanager, nullcontext
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import httpx
import pytest
from loguru import logger

from tldw_Server_API.app.core import http_client as hc

pytestmark = pytest.mark.unit


@pytest.fixture
def native_httpx_sinks():
    """Capture native rendered messages and the original formatting arguments independently."""
    httpx_logger = logging.getLogger("httpx")
    outputs = [StringIO(), StringIO()]
    handlers = [logging.StreamHandler(output) for output in outputs]
    handlers[1].setFormatter(logging.Formatter("%(levelname)s %(args)r %(message)s"))
    old_level = httpx_logger.level
    httpx_logger.setLevel(logging.INFO)
    for handler in handlers:
        httpx_logger.addHandler(handler)
    try:
        yield outputs
    finally:
        for handler in handlers:
            httpx_logger.removeHandler(handler)
            handler.close()
        httpx_logger.setLevel(old_level)


@pytest.fixture
def retry_logs():
    """Collect both the Loguru record and its serialized sink output."""
    records = []
    serialized = StringIO()
    sink = logger.add(lambda message: records.append(message.record), level="DEBUG")
    json_sink = logger.add(serialized, level="DEBUG", serialize=True)
    try:
        yield records, serialized
    finally:
        logger.remove(json_sink)
        logger.remove(sink)


def assert_public_retry(logs, reason: str) -> None:
    records, serialized = logs
    matches = [r for r in records if r["level"].name == "DEBUG" and " retry" in r["message"]]
    assert len(matches) == 1
    assert "private-query-marker" not in serialized.getvalue()
    fields = matches[0]["extra"]
    assert (fields["scheme"], fields["host"], fields["path"]) == ("http", "93.184.216.34", "/file")
    assert (fields["attempt"], fields["reason"]) == (1, reason)
    assert fields["delay_s"] >= 0


PUBLIC_URL = "http://93.184.216.34/file?q=private-query-marker"
RETRY = hc.RetryPolicy(attempts=2, backoff_base_ms=1)


@pytest.mark.parametrize("operation", ["download", "fetch"])
def test_sync_status_retry_log(operation: str, tmp_path: Path, retry_logs, native_httpx_sinks) -> None:
    statuses = iter((503, 200))

    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), request=request, content=b"data")

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        if operation == "download":
            output = hc.download(url=PUBLIC_URL, dest=tmp_path / "file", client=client, retry=RETRY)
            assert output.read_bytes() == b"data"
        else:
            response = hc.fetch(method="GET", url=PUBLIC_URL, client=client, retry=RETRY)
            assert response.content == b"data"
    assert_public_retry(retry_logs, "503")
    messages, arguments = native_httpx_sinks
    assert messages.getvalue().splitlines() == [
        'HTTP Request: GET http://93.184.216.34/file "HTTP/1.1 503 Service Unavailable"',
        'HTTP Request: GET http://93.184.216.34/file "HTTP/1.1 200 OK"',
    ]
    assert "private-query-marker" not in arguments.getvalue()



@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["httpx", "aiohttp"])
@pytest.mark.parametrize("failure", ["status", "network"])
async def test_stream_retry_log(backend: str, failure: str, monkeypatch: pytest.MonkeyPatch, retry_logs) -> None:
    attempts = iter((1, 2))

    @asynccontextmanager
    async def stream_io(**_kwargs):
        first = next(attempts) == 1
        if first and failure == "network":
            raise hc.NetworkError("temporary failure")
        status = 503 if first else 200
        response = (
            httpx.Response(status, request=httpx.Request("GET", PUBLIC_URL))
            if backend == "httpx"
            else SimpleNamespace(status=status, headers={}, url=PUBLIC_URL)
        )

        async def body():
            yield b"data"

        yield response, body()

    monkeypatch.setattr(hc, f"_{backend}_stream_io", stream_io)
    async with (httpx.AsyncClient() if backend == "httpx" else aiohttp.ClientSession()) as client:
        chunks = [
            chunk async for chunk in hc.astream_bytes(method="GET", url=PUBLIC_URL, client=client, retry=RETRY)
        ]
    assert chunks == [b"data"]
    assert_public_retry(retry_logs, "503" if failure == "status" else "NetworkError")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://fake-user:fake-pass@api.telegram.org/botfake-key/getMe?q=private-query-marker#frag",
         ("https", "api.telegram.org", "/bot<redacted>/getMe")),
        ("https://[invalid?q=private-query-marker", ("", "", "")),
        ("fake-user:fake-pass@/private-query-marker", ("", "", "")),
    ],
)
def test_retry_destination_omits_private_components(url, expected, retry_logs) -> None:
    hc._log_http_retry("download", url, 1, "503", 0.25)
    records, serialized = retry_logs
    fields = records[-1]["extra"]
    assert (fields["scheme"], fields["host"], fields["path"]) == expected
    for marker in ("fake-user", "fake-pass", "fake-key", "private-query-marker", "#frag"):
        assert marker not in serialized.getvalue()
    if not expected[0]:
        assert hc._sanitize_url_for_logs(url) == ""


def test_opaque_stt_retry_uses_only_the_endpoint_id(retry_logs) -> None:
    endpoint_id = "sha256:" + "a" * 64
    with hc.opaque_stt_http_observability(endpoint_id):
        hc._log_http_retry("afetch", PUBLIC_URL, 1, "503", 0.25)
    records, serialized = retry_logs
    assert records[-1]["extra"]["endpoint_id"] == endpoint_id
    assert not ({"scheme", "host", "path", "attempt", "reason"} & records[-1]["extra"].keys())
    assert "93.184.216.34" not in serialized.getvalue()
    assert "private-query-marker" not in serialized.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["public", "sensitive", "opaque"])
async def test_native_async_httpx_summaries_respect_destination_policy(scope, native_httpx_sinks):
    endpoint_id = "sha256:" + "a" * 64
    target = "https://fake-user:fake-pass@api.telegram.org/botfake-key/getMe?q=private-query-marker#frag"
    context = {
        "public": nullcontext(),
        "sensitive": hc.sensitive_http_observability_context(),
        "opaque": hc.opaque_stt_http_observability(endpoint_id),
    }[scope]
    sent = []

    def reply(request):
        sent.append(str(request.url))
        return httpx.Response(201)

    with context:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            response = await client.post(target)
    assert response.status_code == 201 and sent == [target]
    messages, arguments = native_httpx_sinks
    if scope == "sensitive":
        assert messages.getvalue() == arguments.getvalue() == ""
    elif scope == "opaque":
        assert messages.getvalue().strip() == f"planned STT HTTP endpoint_id={endpoint_id} status_code=201"
        assert "api.telegram.org" not in arguments.getvalue()
    else:
        assert messages.getvalue().strip() == 'HTTP Request: POST https://api.telegram.org/bot<redacted>/getMe "HTTP/1.1 201 Created"'
    for key in ("fake-user", "fake-pass", "fake-key", "private-query-marker", "#frag"):
        assert key not in arguments.getvalue()


def test_native_httpx_summary_preserves_ipv6_authority(native_httpx_sinks):
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(204))) as client:
        client.get("http://[::1]:8123/model?q=private-query-marker")
    messages, arguments = native_httpx_sinks
    assert messages.getvalue().strip() == 'HTTP Request: GET http://[::1]:8123/model "HTTP/1.1 204 No Content"'
    assert "private-query-marker" not in arguments.getvalue()
