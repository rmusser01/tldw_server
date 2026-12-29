"""The retry limit and method policy also govern ambiguous request outcomes."""

from collections.abc import AsyncIterator

import pytest

from tldw_Server_API.app.core import http_client as hc

pytestmark = pytest.mark.unit
httpx = pytest.importorskip("httpx")
URL = "http://93.184.216.34/submit"


@pytest.mark.parametrize("failure", ["lost-response", "missing-location"])
@pytest.mark.parametrize(
    ("policy", "attempts"),
    [
        (hc.RetryPolicy(attempts=3), 1),
        (hc.RetryPolicy(attempts=2, retry_on_unsafe=True, backoff_base_ms=1), 2),
        (hc.RetryPolicy(attempts=2, retry_on_methods=("POST",), backoff_base_ms=1), 2),
    ],
)
def test_sync_post_replay_requires_permission(failure: str, policy: hc.RetryPolicy, attempts: int) -> None:
    """A server can commit the payload even when its response is unusable."""
    applied: list[bytes] = []

    def accept(request: httpx.Request) -> httpx.Response:
        applied.append(request.content)
        if failure == "lost-response":
            raise httpx.ReadError("connection lost", request=request)
        return httpx.Response(302)

    with hc.create_client(transport=httpx.MockTransport(accept)) as client:
        with pytest.raises(hc.NetworkError) as exc:
            hc.fetch(method="POST", url=URL, client=client, data={"change": "1"}, retry=policy)

    expected = "ReadError" if failure == "lost-response" else "Redirect without Location header"
    assert str(exc.value) == expected
    assert applied == [b"change=1"] * attempts


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["httpx", "aiohttp"])
@pytest.mark.parametrize("opt_in", [False, True])
async def test_async_post_lost_response_replay_is_bounded(
    backend: str, opt_in: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record each write before the transport reports a dropped response."""
    applied: list[bytes] = []
    policy = hc.RetryPolicy(attempts=3, retry_on_unsafe=opt_in, backoff_base_ms=1)

    if backend == "aiohttp":
        aiohttp = pytest.importorskip("aiohttp")

        async def disconnect(*, content: bytes, **_kwargs: object) -> None:
            applied.append(content)
            raise aiohttp.ServerDisconnectedError()

        monkeypatch.setattr(hc, "_aiohttp_request_io", disconnect)
        client = aiohttp.ClientSession()
    else:

        def accept(request: httpx.Request) -> httpx.Response:
            applied.append(request.content)
            raise httpx.ReadError("connection lost", request=request)

        client = hc.create_async_client(transport=httpx.MockTransport(accept))

    async with client:
        with pytest.raises(hc.NetworkError) as exc:
            await hc.afetch(method="POST", url=URL, client=client, content=b"change", retry=policy)

    assert str(exc.value) == ("ReadError" if backend == "httpx" else "ServerDisconnectedError")
    assert applied == [b"change"] * (3 if opt_in else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_in", [False, True])
async def test_async_post_missing_location_replay_is_bounded(opt_in: bool) -> None:
    """Async POST on a 302 missing Location obeys retry_on_unsafe opt-in."""
    applied: list[bytes] = []
    policy = hc.RetryPolicy(attempts=3, retry_on_unsafe=opt_in, backoff_base_ms=1)

    def accept(request: httpx.Request) -> httpx.Response:
        applied.append(request.content)
        return httpx.Response(302)

    async with hc.create_async_client(transport=httpx.MockTransport(accept)) as client:
        with pytest.raises(hc.NetworkError) as exc:
            await hc.afetch(method="POST", url=URL, client=client, content=b"change", retry=policy)

    assert str(exc.value) == "Redirect without Location header"
    assert applied == [b"change"] * (3 if opt_in else 1)


@pytest.mark.asyncio
async def test_sse_timeout_after_delivery_overrides_retry_opt_in() -> None:
    """Replay permission does not authorize duplicating a delivered event."""
    requests: list[str] = []
    events: list[str] = []

    class InterruptedBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: delivered\n\n"
            raise TimeoutError

    def accept(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        return httpx.Response(200, stream=InterruptedBody())

    async with hc.create_async_client(transport=httpx.MockTransport(accept)) as client:
        with pytest.raises(hc.NetworkError, match="StreamTimeout:idle"):
            async for event in hc.astream_sse(
                method="POST",
                url=URL,
                client=client,
                retry=hc.RetryPolicy(attempts=2, retry_on_unsafe=True),
            ):
                events.append(event.data)

    assert requests == ["POST"]
    assert events == ["delivered"]
