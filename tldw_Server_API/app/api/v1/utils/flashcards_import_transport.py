"""Limit flashcard text imports before FastAPI buffers JSON or spools multipart."""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.responses import Response
from starlette.types import Message

from tldw_Server_API.app.core.config_sections.flashcards import (
    flashcards_import_max_body_bytes,
)


class FlashcardsTextImportRoute(APIRoute):
    """Count incoming bytes even for chunked requests without a declared length."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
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
