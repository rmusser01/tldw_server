"""Share embeddings orchestrator samples and release observers on disconnect."""

import asyncio
import hashlib
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from secrets import SystemRandom
from typing import Any, Self

import redis.asyncio as aioredis
from anyio import CancelScope
from loguru import logger
from starlette.types import Receive, Scope, Send

from tldw_Server_API.app.api.v1.utils import embeddings_requests
from tldw_Server_API.app.api.v1.utils.streaming_response import DisconnectAwareStreamingResponse
from tldw_Server_API.app.core.Embeddings.provider_runtime import _EMBEDDINGS_NONCRITICAL_EXCEPTIONS


@dataclass
class _Sample:
    """A single interval shared by active connections on one event loop."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    observers: int = 0
    deadline: float = 0.0
    config: tuple[bool, int] | None = None
    payload: dict[str, Any] | None = None


_samples: dict[tuple[object, ...], _Sample] = {}


def _backend_key(client: aioredis.Redis) -> object:
    """Group independent redis-py connections without retaining credentials."""
    if type(client) is not aioredis.Redis:
        # An opaque adapter can represent a completely separate in-memory store.
        return id(client)
    pool = client.connection_pool
    # Sentinel and other custom pools can route identical options to different
    # servers. Dynamic credentials also cannot be inferred from endpoint fields.
    if type(pool) is not aioredis.ConnectionPool:
        return id(pool)
    options = pool.connection_kwargs
    connection = pool.connection_class
    if options.get("credential_provider") is not None:
        return id(pool)
    if connection is aioredis.UnixDomainSocketConnection:
        if not options.get("path"):
            return id(pool)
    elif connection not in (aioredis.Connection, aioredis.SSLConnection) or not options.get("host"):
        return id(pool)
    fields = (
        "host",
        "port",
        "path",
        "db",
        "username",
        "password",
        "decode_responses",
        "ssl_certfile",
        "ssl_keyfile",
        "ssl_ca_certs",
        "ssl_ca_data",
        "ssl_cert_reqs",
        "ssl_check_hostname",
    )
    identity = tuple(options.get(key) for key in fields)
    return connection, hashlib.sha256(repr(identity).encode()).digest()


async def orchestrator_samples(
    client: aioredis.Redis, owner: tuple[object, ...] | None
) -> AsyncGenerator[dict[str, Any] | None, None]:
    """Share one result or transient failure until the next jittered refresh.

    Each reader keeps its own connection. If a reader disconnects mid-refresh,
    the next waiter can retry using its own client, without orphaning a task.
    """
    loop = asyncio.get_running_loop()
    key = (loop, owner if owner and owner[0] is not None else object(), _backend_key(client))
    sample = _samples.setdefault(key, _Sample())
    sample.observers += 1
    try:
        while True:
            async with sample.lock:
                config = (embeddings_requests.orchestrator_priority_enabled(), embeddings_requests.ORCH_SCAN_MAX_KEYS)
                if sample.config != config or loop.time() >= sample.deadline:
                    try:
                        sample.payload = await embeddings_requests._build_orchestrator_snapshot(client)
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as error:
                        logger.warning("Embeddings orchestrator snapshot failed ({})", type(error).__name__)
                        sample.payload = None
                    sample.config = config
                    sample.deadline = loop.time() + SystemRandom().uniform(4.5, 5.5)
                deadline = sample.deadline
                payload = sample.payload
            yield payload
            await asyncio.sleep(max(0, deadline - loop.time()))
    finally:
        sample.observers -= 1
        if not sample.observers:
            del _samples[key]


class _OrchestratorBody:
    def __init__(self, events: AsyncGenerator[str, None], resources: AsyncExitStack):
        self._events = events
        self._resources = resources

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> str:
        return await self._events.__anext__()

    async def aclose(self) -> None:
        with CancelScope(shield=True):
            await self._events.aclose()
            # A never-started async generator does not enter its finally block.
            await self._resources.aclose()


class OrchestratorEventResponse(DisconnectAwareStreamingResponse):
    """Own the suspended iterator during transport errors and disconnects."""

    def __init__(self, events: AsyncGenerator[str, None], resources: AsyncExitStack, headers: dict[str, str]):
        self._events = _OrchestratorBody(events, resources)
        super().__init__(self._events, media_type="text/event-stream", headers=headers)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._events.aclose()
