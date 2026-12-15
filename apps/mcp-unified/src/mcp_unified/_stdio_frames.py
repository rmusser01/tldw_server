"""Bounded newline framing for package-owned stdio subprocess clients."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

DEFAULT_FRAME_BYTES = 1024 * 1024


async def read_frame(reader: asyncio.StreamReader, max_bytes: int) -> bytes:
    """Read one frame, counting the delimiter and accepting a final line at EOF.

    The subprocess reader must be created with limit=max_bytes. A framing
    overrun is terminal for the session, since the next bytes can still
    belong to the rejected response.
    """
    try:
        line = await reader.readuntil(b"\n")
    except asyncio.IncompleteReadError as exc:
        line = exc.partial
    # StreamReader's limit excludes the separator. Our wire budget includes it.
    if len(line) > max_bytes:
        raise asyncio.LimitOverrunError("Stdio frame exceeds response budget", len(line))
    return line


async def _discard_stdout(reader: asyncio.StreamReader) -> None:
    """Release backpressure during termination without retaining the rejected frame."""
    while await reader.read(64 * 1024):
        continue


@asynccontextmanager
async def draining_rejected_frame(reader: asyncio.StreamReader) -> AsyncIterator[None]:
    """Keep stdout flowing while the owner terminates and reaps its child."""
    drain = asyncio.create_task(_discard_stdout(reader))
    try:
        yield
    finally:
        drain.cancel()
        with suppress(asyncio.CancelledError, ConnectionError):
            await drain
