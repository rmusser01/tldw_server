from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any

from loguru import logger

from .hardening import ACP_DEFAULT_RPC_TIMEOUT_SECONDS, ACP_STREAM_BUFFER_MAX_BYTES
from .rpc_client import ACPProtocolClient, ACPResponseError, NotificationHandler, RequestHandler


@dataclass
class ACPStreamClient(ACPProtocolClient):
    """ACP client that reads/writes newline-delimited JSON over an abstract byte stream."""

    send_bytes: Callable[[bytes], Awaitable[None]]
    rpc_timeout_sec: float | None = None
    max_buffer_bytes: int = ACP_STREAM_BUFFER_MAX_BYTES
    max_concurrent_requests: int = 32
    _request_handler: RequestHandler | None = None
    _notification_handler: NotificationHandler | None = None
    request_ids: Iterator[int] | None = None

    def __post_init__(self) -> None:
        if self.rpc_timeout_sec is None:
            self.rpc_timeout_sec = ACP_DEFAULT_RPC_TIMEOUT_SECONDS
        self._init_protocol(self.request_ids)
        self._buffer = bytearray()

    async def start(self) -> None:
        self._closed = False

    async def close(self) -> None:
        self._buffer.clear()
        await self._end_connection("ACP connection closed")

    async def _send(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, separators=(",", ":"))
        if "\n" in data:
            raise ACPResponseError("ACP message contains newline")
        async with self._write_lock:
            await self.send_bytes((data + "\n").encode("utf-8"))

    async def feed_bytes(self, data: bytes) -> None:
        if self._closed or not data:
            return
        if len(self._buffer) + len(data) > self.max_buffer_bytes:
            self._buffer.clear()
            await self._end_connection("ACP stream buffer exceeded limit")
            raise ACPResponseError("ACP stream buffer exceeded limit")
        self._buffer.extend(data)
        spawned_request = False
        while True:
            try:
                idx = self._buffer.index(b"\n")
            except ValueError:
                if spawned_request:
                    await asyncio.sleep(0)
                return
            line = bytes(self._buffer[:idx]).strip()
            del self._buffer[: idx + 1]
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("ACP stream received invalid JSON")
                continue
            try:
                self._receive(payload)
                if payload.get("method"):
                    await asyncio.sleep(0)
            except ACPResponseError:
                await self.close()
                raise
