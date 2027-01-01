"""Shared async HTTP call for embeddings adapters' ``aembed``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core import http_client as _http_client

from .base import EmbeddingsUpstreamError


async def post_embeddings_json(
    request: Mapping[str, Any],
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    error_message: str,
) -> Any:
    """POST one JSON body through ``core.http_client.afetch`` and return the decoded reply.

    The session comes from ``request["http_client"]`` (a zero-argument async
    factory; absent means ``afetch`` picks its own). A status of 400 or more
    raises ``EmbeddingsUpstreamError(status, error_message)``; the upstream body
    is never read into a message. Transport errors propagate unchanged.
    """
    factory = request.get("http_client")
    client = await factory() if factory is not None else None
    resp = await _http_client.afetch(
        method="POST",
        url=url,
        client=client,
        headers=headers,
        json=payload,
        timeout=request.get("timeout"),
        retry=_http_client.RetryPolicy(attempts=1),
    )
    try:
        status_code = int(getattr(resp, "status_code", 0))
        if status_code >= 400:
            raise EmbeddingsUpstreamError(status_code, error_message)
        return resp.json()
    finally:
        close = getattr(resp, "aclose", None)
        if callable(close):
            await close()
        else:
            close = getattr(resp, "close", None)
            if callable(close):
                close()
