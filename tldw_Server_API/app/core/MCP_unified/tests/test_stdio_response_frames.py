"""Exercise real asyncio pipe limits with a local newline-delimited MCP peer."""

from __future__ import annotations

import asyncio
import sys

import pytest
from mcp_unified.federation.stdio_transport import (
    StdioExternalTransport,
    StdioExternalTransportError,
)
from mcp_unified.smoke.transports import McpSmokeTransportError, StdioSubprocessTransport
from mcp_unified.storage import ExternalServerDefinition

_PEER = r"""
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    result = {}
    if request["method"] == "tools/call":
        result = {"content": [{"type": "text", "text": "x" * int(sys.argv[1])}]}
    body = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result})
    if sys.argv[2] == "eof" and result:
        sys.stdout.write(body)
        break
    print(body, flush=True)
"""


def _federation(size: int, ending: str = "newline") -> StdioExternalTransport:
    """Use the production federation default with a deterministic peer."""
    return StdioExternalTransport(
        ExternalServerDefinition(
            id="local-frames",
            name="Local frames",
            transport="stdio",
            command=[sys.executable, "-u", "-c", _PEER, str(size), ending],
        ),
        close_timeout_s=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["newline", "eof"])
@pytest.mark.parametrize("size", [100 * 1024, 1100 * 1024])
async def test_smoke_reads_large_frames_within_custom_budget(size: int, ending: str) -> None:
    """Allow a configured cap above the default, including a final unterminated frame."""
    transport = StdioSubprocessTransport(
        sys.executable,
        args=["-u", "-c", _PEER, str(size), ending],
        response_max_bytes=1024 * 1024 if size < 1024 * 1024 else 2 * 1024 * 1024,
    )
    try:
        response = await transport.request({"jsonrpc": "2.0", "id": 1, "method": "tools/call"})
        assert isinstance(response, dict)
        assert response["result"]["content"][0]["text"] == "x" * size
    finally:
        await transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["newline", "eof"])
async def test_federation_reads_large_frames_within_default_budget(ending: str) -> None:
    transport = _federation(100 * 1024, ending)
    try:
        await transport.connect()
        result = await transport.call_tool("read", {})
        assert result.content == [{"type": "text", "text": "x" * (100 * 1024)}]
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_smoke_excess_frame_is_classified_and_child_reaped() -> None:
    transport = StdioSubprocessTransport(
        sys.executable,
        args=["-u", "-c", _PEER, str(512 * 1024), "newline"],
        response_max_bytes=96 * 1024,
    )
    try:
        await transport.start()
        child = transport._process
        assert child is not None
        with pytest.raises(McpSmokeTransportError, match="response_too_large"):
            await asyncio.wait_for(
                transport.request({"jsonrpc": "2.0", "id": 1, "method": "tools/call"}),
                timeout=5,
            )
        assert transport._process is None
        await asyncio.wait_for(child.wait(), timeout=3)
    finally:
        await transport.close()


@pytest.mark.asyncio
async def test_federation_excess_frame_reaps_child_and_allows_reconnect() -> None:
    transport = _federation(3 * 1024 * 1024)
    try:
        await transport.connect()
        child = transport._proc
        assert child is not None
        with pytest.raises(StdioExternalTransportError, match="response_too_large"):
            await asyncio.wait_for(transport.call_tool("read", {}), timeout=5)
        await asyncio.wait_for(child.wait(), timeout=3)
        await transport.connect()
        assert transport._proc is not child
    finally:
        await transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [b"", b"\n", b"\r\n"])
async def test_frame_budget_counts_the_entire_wire_line(ending: bytes) -> None:
    """The same byte cap applies to newline-delimited and final EOF responses."""
    from mcp_unified._stdio_frames import read_frame

    for size in (16, 17):
        reader = asyncio.StreamReader(limit=16)
        line = b"x" * (size - len(ending)) + ending
        reader.feed_data(line)
        reader.feed_eof()
        if size == 16:
            assert await read_frame(reader, 16) == line
            assert await read_frame(reader, 16) == b""
        else:
            with pytest.raises(asyncio.LimitOverrunError):
                await read_frame(reader, 16)
