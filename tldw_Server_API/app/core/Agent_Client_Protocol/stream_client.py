from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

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

    def __post_init__(self) -> None:
        if self.rpc_timeout_sec is None:
            self.rpc_timeout_sec = ACP_DEFAULT_RPC_TIMEOUT_SECONDS
        self._init_protocol()

    async def start(self) -> None:
        self._closed = False

    async def close(self) -> None:
        await self._end_connection("ACP connection closed")

    async def _send(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, separators=(",", ":"))
        if "\n" in data:
            raise ACPResponseError("ACP message contains newline")
        async with self._write_lock:
            await self.send_bytes((data + "\n").encode("utf-8"))

    async def feed_bytes(self, data: bytes) -> None:
        """Consume a sandbox stdout fragment, settling waiters on protocol errors."""
        try:
            await self._receive_bytes(data)
        except ACPResponseError as exc:
            await self._end_connection(f"ACP connection closed ({exc})")
            raise
