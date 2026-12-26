"""Bounded provider JSON using the central transport and one logical retry budget."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from contextlib import aclosing
from typing import Any
from urllib.parse import urlsplit

import httpx

from tldw_Server_API.app.core import http_client

from ..contracts import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    BackendCapabilities,
    BackendConfig,
    BackendSelection,
    ImageSearchError,
    ImageSearchRequest,
    Operation,
    ResolvedImage,
    _http_url,
)

MAX_PROVIDER_BYTES = 2 * 1024 * 1024


def invalid_response() -> ImageSearchError:
    """Return a safe domain error without retaining upstream text."""
    return ImageSearchError("provider_response_invalid", "Invalid or oversized provider response")


def validate_submission(
    operation: Operation,
    request: ImageSearchRequest,
    selection: BackendSelection,
    image: ResolvedImage,
    submission_url: str | None,
    config: BackendConfig,
    facts: BackendCapabilities,
) -> None:
    """Defend selected method facts at the adapter boundary before any submission."""
    if operation not in facts.operations or selection.operation != operation or selection.provider != config.provider:
        raise ImageSearchError("unsupported_capability", "Backend does not support this operation")
    for option in ("query", "language"):
        if getattr(request, option) is not None and not getattr(facts.options[operation], option):
            raise ImageSearchError("unsupported_option", "Backend does not support the requested option")
    key = "image_base64" if selection.method == "direct" else "image_url"
    if key not in facts.input_limits:
        raise ImageSearchError("unsupported_capability", "Backend does not support this submission method")
    limits, method = selection.limits, facts.input_limits[key]
    if (
        len(image.data) > min(limits.max_bytes, method.max_image_bytes, MAX_IMAGE_BYTES)
        or image.width * image.height > min(limits.max_pixels, method.max_image_pixels, MAX_IMAGE_PIXELS)
        or any(image.width > cap for cap in (limits.max_width, method.max_width) if cap is not None)
        or any(image.height > cap for cap in (limits.max_height, method.max_height) if cap is not None)
    ):
        raise ImageSearchError("image_limit_exceeded", "Selected method image limit exceeded")
    if (
        not image.data
        or image.width < 1
        or image.height < 1
        or image.mime_type not in limits.mime_types.intersection(method.mime_types)
    ):
        raise ImageSearchError("unsupported_image", "Unsupported image for selected method")
    if selection.method != "direct":
        try:
            _http_url(submission_url)
        except ValueError:
            raise ImageSearchError("unsupported_image", "Resolved submission URL required") from None


def validate_commercial_base(config: BackendConfig) -> None:
    """Require a fixed HTTPS base for commercial bundled integrations."""
    base = urlsplit(config.base_url)
    if base.scheme != "https" or base.query or base.fragment:
        raise ImageSearchError("backend_unavailable", "Provider requires a fixed HTTPS base URL")


def validate_provider_client(client: httpx.AsyncClient) -> None:
    """Require authentication exclusively from explicit configured request fields.

    Default headers, cookie jars and query parameters merge into HTTPX requests.
    Reject that ambient state without mutating the application's supplied client.
    Hooks can read an unbounded body before the central response callback runs.
    """
    if (
        client.auth is not None
        or any(name.lower() in http_client.SENSITIVE_REDIRECT_HEADERS for name in client.headers)
        or client.cookies
        or client.params
        or client.event_hooks.get("request")
        or any(
            hook is not http_client._capture_error_body_hook_async for hook in client.event_hooks.get("response", [])
        )
    ):
        raise ImageSearchError("backend_unavailable", "Provider client has unsupported authentication or hooks")


class ProviderRequest:
    """A single adapter invocation shares one proven-unsent retry across its requests."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        validate_provider_client(client)
        self.client = client
        self.retried = False
        self.retry_after_seconds: float | None = None

    async def json(
        self, method: str, url: str, *, status_handler: Callable[[int], None] | None = None, **kwargs: Any
    ) -> Mapping[str, Any]:
        """Reject coding before decoding, cap bytes before parsing, and sanitize failures."""

        def check_response(status: int, headers: Mapping[str, str]) -> None:
            if status == 429:
                raw = headers.get("retry-after", "")
                delay = None
                if len(raw) <= 128:
                    try:
                        numeric = float(raw)
                    except ValueError:
                        numeric = None
                    if numeric is None or (math.isfinite(numeric) and 0 <= numeric <= 3600):
                        delay = http_client._parse_retry_after_delay_seconds(raw)
                error = ImageSearchError("rate_limited", "Provider rate limit exceeded", retry_after_seconds=delay)
                self.retry_after_seconds = error.retry_after_seconds
                if status_handler is None:
                    raise error
            if status_handler is not None:
                status_handler(status)
            elif status != 200:
                raise ImageSearchError("backend_unavailable", "Provider returned an unsuccessful status")
            if headers.get("content-encoding", "identity").strip().lower() != "identity":
                raise invalid_response()
            length = headers.get("content-length")
            if length is not None:
                try:
                    size = int(length)
                except ValueError:
                    raise invalid_response() from None
                if size < 0 or size > MAX_PROVIDER_BYTES:
                    raise invalid_response()

        headers = {**kwargs.pop("headers", {}), "Accept-Encoding": "identity", "Accept": "application/json"}
        while True:
            validate_provider_client(self.client)
            body = bytearray()
            try:
                with http_client.sensitive_http_observability_context():
                    async with aclosing(
                        http_client.astream_bytes(
                            method=method,
                            url=url,
                            client=self.client,
                            headers=headers,
                            timeout=60,
                            retry=http_client.RetryPolicy(attempts=1),
                            on_response=check_response,
                            raise_for_status=False,
                            sensitive_observability=True,
                            chunk_size=65536,
                            **kwargs,
                        )
                    ) as stream:
                        async for chunk in stream:
                            if len(body) + len(chunk) > MAX_PROVIDER_BYTES:
                                raise invalid_response()
                            body.extend(chunk)
                break
            except http_client.EgressPolicyError:
                raise ImageSearchError("outbound_policy_denied", "Provider denied by outbound policy") from None
            except http_client.NetworkError as exc:
                if exc.request_not_sent and not self.retried:
                    self.retried = True
                    continue
                raise ImageSearchError("backend_unavailable", "Provider request failed") from None
            except httpx.HTTPError:
                raise ImageSearchError("backend_unavailable", "Provider request failed") from None
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            raise invalid_response() from None
        if not isinstance(payload, dict):
            raise invalid_response()
        return payload
