"""Limit flashcard text imports before FastAPI buffers JSON or spools multipart."""

import os
from collections.abc import Awaitable, Callable

from fastapi import Request
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.responses import Response
from starlette.types import Message


def flashcards_import_max_body_bytes() -> int:
    """Return the maximum wire body, including multipart headers and boundaries."""
    default = 64 * 1024 * 1024
    try:
        return max(1, int(os.getenv("FLASHCARDS_IMPORT_MAX_BODY_BYTES", str(default))))
    except ValueError:
        return default


class FlashcardsTextImportRoute(APIRoute):
    """Count incoming bytes even for chunked requests without a declared length."""

    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def bounded_handler(request: Request) -> Response:
            remaining = flashcards_import_max_body_bytes()
            detail = f"Flashcard import exceeds the request limit of {remaining} bytes"

            async def bounded_receive() -> Message:
                nonlocal remaining
                message = await request.receive()
                if message["type"] == "http.request":
                    remaining -= len(message.get("body", b""))
                    if remaining < 0:
                        # The multipart parser closes any open spool files on this exception.
                        raise MultiPartException(detail)
                return message

            try:
                return await handler(Request(request.scope, receive=bounded_receive))
            except HTTPException as exc:
                if remaining < 0:
                    raise HTTPException(status_code=413, detail=detail) from exc
                raise

        return bounded_handler
