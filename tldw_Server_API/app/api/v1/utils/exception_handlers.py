"""
Global exception handlers for the FastAPI application.

Extracted from main.py to enable unit testing and establish the
canonical error response format for Phase 3.1 migration.

Response format (target for all error responses)::

    {
        "error": {
            "code": "internal_server_error",
            "message": "Human-readable description",
            "request_id": "<canonical request id or generated UUID>"
        }
    }
"""

from __future__ import annotations

import uuid

from fastapi import HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse, Response
from loguru import logger
from starlette.requests import ClientDisconnect

from tldw_Server_API.app.core.exceptions import ChatConfigurationError
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_REFUSAL_STATUS, PROVIDER_STREAM_ERROR_MESSAGES
from tldw_Server_API.app.core.Logging.access_log_middleware import redact_access_log_path


def _image_sensitive_path(path: str) -> bool:
    # MCP envelopes can hold image arguments before trusted tool classification.
    if any(
        path == prefix or path.startswith(prefix + "/")
        for prefix in ("/api/v1/mcp/tools/execute", "/api/v1/mcp/request", "/api/v1/mcp/ws")
    ):
        return True
    return path in {
        "/api/v1/research/image-sources",
        "/api/v1/research/image-similar",
        "/api/v1/research/image-identify",
    } or path.startswith("/api/v1/research/image-staging/")


def _get_request_id(request: Request) -> str:
    """Extract or generate a request ID for error tracing."""
    state = getattr(request, "state", None)
    request_id = getattr(state, "request_id", None)
    if request_id:
        return request_id

    header_request_id = request.headers.get("X-Request-ID")
    if header_request_id:
        return header_request_id

    generated_request_id = str(uuid.uuid4())
    if state is not None:
        try:
            state.request_id = generated_request_id
        except (AttributeError, TypeError):
            logger.debug("Unable to persist generated request_id onto request.state")
    return generated_request_id


async def global_unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Catch-all handler for unhandled exceptions.

    Returns a structured JSON error instead of Starlette's default HTML 500.
    """
    if isinstance(exc, ClientDisconnect):
        return await client_disconnect_handler(request, exc)

    request_id = _get_request_id(request)
    sensitive = _image_sensitive_path(request.url.path)
    if sensitive:
        # No traceback: diagnostic locals can contain image data or bearer URLs.
        logger.error("Unhandled image request exception")
    else:
        logger.opt(exception=exc).error(
            "Unhandled exception on {method} {path} (request_id={rid}): {exc}",
            method=request.method,
            path=request.url.path,
            rid=request_id,
            exc=exc,
        )
    return JSONResponse(
        status_code=500,
        headers={"X-Request-ID": request_id, **({"Cache-Control": "no-store"} if sensitive else {})},
        content={
            "error": {
                "code": "internal_server_error",
                "message": "Internal server error",
                "request_id": request_id,
            },
        },
    )


async def client_disconnect_handler(
    request: Request,
    exc: ClientDisconnect,
) -> JSONResponse:
    """Handler for client disconnect exceptions."""
    request_id = _get_request_id(request)
    sensitive = _image_sensitive_path(request.url.path)
    if sensitive:
        logger.debug("Client disconnected during image-capable request")
    else:
        logger.debug(
            "Client disconnected during {method} {path} (request_id={rid})",
            method=request.method,
            path=redact_access_log_path(request.url.path),
            rid=request_id,
        )
    return JSONResponse(
        status_code=499,
        headers={
            "X-Request-ID": request_id,
            **({"Cache-Control": "no-store"} if sensitive else {}),
        },
        content={
            "error": {
                "code": "client_disconnected",
                "message": "Client disconnected",
                "request_id": request_id,
            },
        },
    )


async def admin_refusal_exception_handler(request: Request, exc: ChatConfigurationError) -> JSONResponse:
    """Answer an admin provider-override refusal no endpoint mapped (TASK-15581): 403, or 503 for the store.

    Registered for ``ChatConfigurationError``, it runs in Starlette's ``ExceptionMiddleware``, which does not
    re-raise, so the logs and every middleware see the 403/503 too. Any other ``ChatConfigurationError`` is raised
    on to the catch-all handler, as before.
    """
    code = getattr(exc, "error_code", None)
    if code not in ADMIN_REFUSAL_STATUS:
        raise exc
    request_id = _get_request_id(request)
    return JSONResponse(
        status_code=ADMIN_REFUSAL_STATUS[code],
        headers={"X-Request-ID": request_id},
        content={"error": {"code": code, "message": PROVIDER_STREAM_ERROR_MESSAGES[code], "request_id": request_id}},
    )


async def tts_public_http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> Response:
    """Serialize a bounded TTS error after severing credential-bearing frames."""

    exc.__traceback__ = None
    exc.__cause__ = None
    exc.__context__ = None
    exc.__suppress_context__ = True
    return await http_exception_handler(request, exc)


__all__ = [
    "admin_refusal_exception_handler",
    "client_disconnect_handler",
    "global_unhandled_exception_handler",
    "tts_public_http_exception_handler",
]
