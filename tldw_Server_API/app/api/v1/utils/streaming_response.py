"""Streaming response transport for endpoints that can wait between body chunks."""

import asyncio
from contextlib import suppress

from anyio import CancelScope
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class DisconnectAwareStreamingResponse(StreamingResponse):
    """Observe disconnects while generating or sending a chunk on ASGI 2.4+."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        spec = scope.get("asgi", {}).get("spec_version", "2.0")
        if scope["type"] != "http" or tuple(map(int, spec.split("."))) < (2, 4):
            await super().__call__(scope, receive, send)
            return

        # Starlette detects a failed send on 2.4+, but an idle stream may never send again.
        with CancelScope() as disconnected:

            async def listen() -> None:
                try:
                    await self.listen_for_disconnect(receive)
                finally:
                    disconnected.cancel()

            listener = asyncio.create_task(listen())
            try:
                await super().__call__(scope, receive, send)
            finally:
                listener.cancel()
                with CancelScope(shield=True), suppress(asyncio.CancelledError):
                    await listener
