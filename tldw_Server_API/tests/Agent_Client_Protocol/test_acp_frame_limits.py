"""Wire-size and cleanup contracts for the two ACP readers."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Buffer
from typing import SupportsIndex

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPResponseError
from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPStdioClient
from tldw_Server_API.app.core.Agent_Client_Protocol.stream_client import ACPStreamClient

_LIMIT = 96 * 1024
_PREFIX = b'{"jsonrpc":"2.0","id":1,"result":"'
_SUFFIX = b'"}'
_PEER = """
import sys
sys.stdin.buffer.readline()
sys.stdout.buffer.write(bytes.fromhex(sys.argv[1]) + b'x' * int(sys.argv[2]) + bytes.fromhex(sys.argv[3]))
sys.stdout.buffer.flush()
"""


@pytest.mark.parametrize("transport", ["stdio", "stream"])
@pytest.mark.parametrize("delta, end", [(-1, b"\n"), (0, b"\n"), (0, b"\r\n"), (1, b"\n"), (1, b"")])
async def test_wire_limit_is_per_payload(transport: str, delta: int, end: bytes) -> None:
    """Count encoded payload bytes, including whitespace, independently of delimiters."""
    size = _LIMIT + delta - len(_PREFIX) - len(_SUFFIX)
    sent = asyncio.Event()

    async def send(_: bytes) -> None:
        sent.set()

    client: ACPStdioClient | ACPStreamClient
    if transport == "stdio":
        client = ACPStdioClient(
            sys.executable,
            ["-u", "-c", _PEER, _PREFIX.hex(), str(size), (_SUFFIX + end).hex()],
            max_buffer_bytes=_LIMIT,
        )
    else:
        client = ACPStreamClient(send, max_buffer_bytes=_LIMIT)
    await client.start()
    try:
        async with asyncio.timeout(5):
            reply = asyncio.create_task(client.call("test"))
            if isinstance(client, ACPStreamClient):
                await sent.wait()
                payload = _PREFIX + b"x" * size + _SUFFIX
                if delta > 0:
                    with pytest.raises(ACPResponseError, match="limit"):
                        await client.feed_bytes(payload + end)
                else:
                    await client.feed_bytes(payload + end[:-1])
                    await client.feed_bytes(end[-1:])
            if delta > 0:
                with pytest.raises(ACPResponseError, match="limit"):
                    await reply
                assert not client.is_running
            else:
                assert (await reply).result == "x" * size
            assert not client._pending
    finally:
        await client.close()
        await asyncio.gather(reply, return_exceptions=True)


async def test_many_messages_in_one_delivery() -> None:
    """A batched delivery may greatly exceed the individual message budget."""
    sent: asyncio.Queue[int] = asyncio.Queue()

    async def send(data: bytes) -> None:
        sent.put_nowait(json.loads(data)["id"])

    client = ACPStreamClient(send, max_buffer_bytes=40)
    replies = [asyncio.create_task(client.call("test")) for _ in range(10)]
    try:
        async with asyncio.timeout(3):
            ids = [await sent.get() for _ in replies]
            frames = [json.dumps({"id": n, "result": n}).encode() for n in ids]
            await client.feed_bytes(b"\n  \r\n" + b"\n".join(frames) + b"\n")
            assert [reply.result for reply in await asyncio.gather(*replies)] == ids
    finally:
        await client.close()
        await asyncio.gather(*replies, return_exceptions=True)


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"{}",
        b'{"id":1,"error":"bad"}',
        b'{"id":1,"error":{}}',
        b'{"id":{},"result":1}',
        b'{"id":true,"result":1}',
        b"null",
        b"1",
        b"{",
        b"\xff",
        b"[" * 2000,
    ],
)
@pytest.mark.parametrize("transport", ["stdio", "stream"])
async def test_invalid_frame_ends_pending_calls(transport: str, raw: bytes) -> None:
    """Protocol errors settle even when the caller has no RPC deadline."""
    sent = asyncio.Event()

    async def send(_: bytes) -> None:
        sent.set()

    client: ACPStdioClient | ACPStreamClient
    if transport == "stdio":
        client = ACPStdioClient(sys.executable, ["-u", "-c", _PEER, raw.hex(), "0", "0a"])
    else:
        client = ACPStreamClient(send)
    await client.start()
    reply = asyncio.create_task(client.call("test", timeout_sec=0))
    try:
        async with asyncio.timeout(5):
            if isinstance(client, ACPStreamClient):
                await sent.wait()
                with pytest.raises(ACPResponseError, match="frame"):
                    await client.feed_bytes(raw + b"\n")
            with pytest.raises(ACPResponseError, match="frame"):
                await reply
            assert not client.is_running
            assert not client._pending
    finally:
        await client.close()
        await asyncio.gather(reply, return_exceptions=True)


async def test_fragment_search_only_visits_new_bytes() -> None:
    """Instrument the incoming chunks to bound all newline searches."""
    searched = 0

    class Chunk(bytes):
        def find(
            self, sub: Buffer | SupportsIndex, start: SupportsIndex | None = 0, end: SupportsIndex | None = None, /
        ) -> int:
            nonlocal searched
            result = super().find(sub, start, end)
            searched += (result + 1 if result >= 0 else len(self)) - int(start or 0)
            return result

    async def send(_: bytes) -> None:
        pass

    client = ACPStreamClient(send)
    payload = _PREFIX + b"x" * 10000 + _SUFFIX + b"\n"
    for byte in payload:
        await client.feed_bytes(Chunk([byte]))
    assert searched == len(payload)
    await client.close()


@pytest.mark.parametrize("end", [b"\n", b""])
async def test_default_stdio_accepts_large_final_reply(end: bytes) -> None:
    """A complete last reply may arrive immediately before process EOF."""
    size = 131072
    client = ACPStdioClient(sys.executable, ["-u", "-c", _PEER, _PREFIX.hex(), str(size), (_SUFFIX + end).hex()])
    await client.start()
    try:
        assert (await client.call("test", timeout_sec=3)).result == "x" * size
    finally:
        await client.close()


async def test_go_empty_success_reply() -> None:
    """Go omits a nil result from replies such as session/close."""
    sent = asyncio.Event()

    async def send(_: bytes) -> None:
        sent.set()

    client = ACPStreamClient(send)
    reply = asyncio.create_task(client.call("session/close", timeout_sec=2))
    await sent.wait()
    await client.feed_bytes(b'{"jsonrpc":"2.0","id":1}\n')
    assert (await reply).result is None
    await client.close()


async def test_non_positive_max_buffer_bytes_rejected() -> None:
    """Direct callers cannot configure zero or negative frame buffer limits."""

    async def send(_: bytes) -> None:
        pass

    with pytest.raises(ValueError, match="max_buffer_bytes"):
        ACPStreamClient(send, max_buffer_bytes=0)
    with pytest.raises(ValueError, match="max_buffer_bytes"):
        ACPStdioClient(sys.executable, ["-c", "pass"], max_buffer_bytes=-2)
