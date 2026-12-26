from __future__ import annotations

import re
from time import monotonic

from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from tldw_Server_API.app.core.Logging.log_context import ensure_request_id

_AUDIO_STUDIO_MEDIA_TICKET_PATH = re.compile(
    r"(/api/v1/audio-studio/media-tickets/)[^/?#\s\"']+"
)
_IMAGE_STAGING_PATH = re.compile(r"(/api/v1/research/image-staging/)[^/?#\s\"']+")


_SENSITIVE_QUERY_TARGET = re.compile(
    r"(/api/v1/(?:email(?:/[^?\s\"']*)?|media/search|auth/verify-email)/?)\?[^\s]*"
)


def redact_access_log_path(path: str) -> str:
    path = _AUDIO_STUDIO_MEDIA_TICKET_PATH.sub(r"\1[REDACTED]", path)
    return _IMAGE_STAGING_PATH.sub(r"\1[REDACTED]", path)


def redact_access_log_message(message: str) -> str:
    """Redact ticket tokens and sensitive query strings in server request lines.

    Uvicorn includes the query string in its access record even though the
    structured middleware logs only the path. Drop verification tokens and
    private search text while retaining the route and status.
    """
    redacted = redact_access_log_path(message)
    return _SENSITIVE_QUERY_TARGET.sub(r"\1?[REDACTED]", redacted)


class AccessLogMiddleware(BaseHTTPMiddleware):
    """
    Minimal structured access logging for each HTTP request.

    Emits a single info-level log line per request with:
    - request_id (propagated or synthesized)
    - method
    - host
    - path
    - status
    - duration_ms
    """

    def __init__(self, app):
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = monotonic()
        req_id = ensure_request_id(request)
        method = request.method
        try:
            host = request.headers.get("host") or request.url.hostname or ""
        except Exception:
            host = ""
        path = redact_access_log_path(request.url.path)

        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            duration_ms = int((monotonic() - start) * 1000)
            try:
                log = logger.bind(
                    request_id=req_id,
                    method=method,
                    host=host,
                    path=path,
                    status=status,
                    duration_ms=duration_ms,
                )
                level = "WARNING" if status >= 500 else "INFO"
                log.log(level, f"HTTP {method} {path} -> {status} in {duration_ms}ms")
            except Exception:
                # Never fail a request due to logging
                logger.debug("Access log middleware failed to emit request log")
