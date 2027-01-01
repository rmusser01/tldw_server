"""Close an embeddings event iterator when the ASGI transport stops sending it."""

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack
from typing import Self

from anyio import CancelScope
from starlette.types import Receive, Scope, Send

from tldw_Server_API.app.api.v1.utils.streaming_response import DisconnectAwareStreamingResponse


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
