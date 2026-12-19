"""Provider SSE fields must be independent of how the transport splits UTF-8."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core import http_client as hc

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_FRAME = (
    ": heartbeat\r\n\r\n"
    "event: 更新🌐\r\n"
    "id: sesión-३\r\n"
    "retry: 3500\r\n"
    "data: café ☕\r\n"
    "data: مرحبا 👋\r\n\r\n"
).encode()
_EVENT = hc.SSEEvent(event="更新🌐", id="sesión-३", retry=3500, data="café ☕\nمرحبا 👋")


@pytest.mark.parametrize("transport", ["httpx", "aiohttp"])
async def test_multilingual_sse_at_every_byte_boundary(monkeypatch: pytest.MonkeyPatch, transport: str) -> None:
    """Both adapters deliver each event as soon as the second chunk arrives."""
    pytest.importorskip(transport)
    adapter = hc.HttpxAdapter() if transport == "httpx" else hc.AiohttpAdapter()
    url = "http://93.184.216.34/stream"
    started = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal started
        for cut in range(1, len(_FRAME)):
            started = cut
            yield _FRAME[:cut]
            yield _FRAME[cut:]
        yield b"data: last\n\ndata: unfinished \xf0\x9f"

    @asynccontextmanager
    async def stream_io(**_kwargs: object) -> AsyncIterator[tuple[SimpleNamespace, AsyncIterator[bytes]]]:
        response = SimpleNamespace(status=200, status_code=200, url=url, request=SimpleNamespace(url=url))
        yield response, body()

    monkeypatch.setattr(hc, f"_{transport}_stream_io", stream_io)
    events = adapter.stream_sse(url=url, client=object())
    try:
        for cut in range(1, len(_FRAME)):
            assert await events.__anext__() == _EVENT, f"split at byte {cut}"
            assert started == cut
        assert [event async for event in events] == [hc.SSEEvent(data="last")]
    finally:
        await events.aclose()


@given(widths=st.lists(st.integers(min_value=1, max_value=25), min_size=1, max_size=10))
async def test_chunking_preserves_replacement_and_discards_unterminated_tail(widths: list[int]) -> None:
    """Malformed sequences follow UTF-8 replacement rules within each complete frame."""
    wire = _FRAME + b"data: \xe2\x82!\x80\n\ndata: \xf0\x9f\x91\x8b\n\ndata: partial \xc3"

    async def body() -> AsyncIterator[bytes]:
        pos = 0
        index = 0
        while pos < len(wire):
            width = widths[index % len(widths)]
            yield wire[pos : pos + width]
            pos += width
            index += 1

    events = [event async for event in hc._iter_sse_events_from_bytes(body())]
    assert events == [_EVENT, hc.SSEEvent(data="\ufffd!\ufffd"), hc.SSEEvent(data="👋")]
