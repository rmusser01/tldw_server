"""Bounded POST attempts shared by Claims alerts and review notifications."""

from __future__ import annotations

import ssl
from collections.abc import Iterator
from dataclasses import dataclass
from time import monotonic, sleep
from typing import Any

import httpx
from fastapi import HTTPException

from tldw_Server_API.app.core.exceptions import (
    EgressPolicyError,
    NetworkError,
    ResponseTooLargeError,
    RetryExhaustedError,
)
from tldw_Server_API.app.core.Utils.backoff import (
    decorrelated_jitter_delay,
    is_dns_resolution_error,
    parse_retry_after_seconds,
)

# Preserve the five-attempt Claims budget and bound even a remote Retry-After.
_DELAY_CAPS = (5, 15, 45, 120)


@dataclass(frozen=True)
class WebhookAttempt:
    """One completed attempt, with only the fields needed by the caller's telemetry."""

    number: int
    latency_s: float
    status_code: int | None
    reason: str | None

    @property
    def status(self) -> str:
        """Return the shared alert and review metric label."""
        return "success" if self.reason is None else "failure"


def _classify_status(code: int) -> tuple[str | None, bool]:
    """Keep the existing metric labels separate from the decision to retry."""
    if 200 <= code < 300:
        return None, False
    if 400 <= code < 500:
        return "http_4xx", code in {408, 425, 429}
    if 500 <= code < 600:
        return "http_5xx", True
    return "other", False


def _classify_error(exc: Exception) -> tuple[str, bool]:
    """Recognize native transport failures and the shared HTTP client's sanitized errors."""
    if isinstance(exc, (EgressPolicyError, httpx.InvalidURL, httpx.UnsupportedProtocol)):
        return "invalid_url", False
    if is_dns_resolution_error(exc):
        return "dns", False
    message = str(exc).lower()
    if isinstance(exc, ssl.SSLError) or isinstance(exc.__cause__, ssl.SSLError) or "ssl" in message or "tls" in message:
        return "tls", False
    if isinstance(exc, httpx.ConnectError) and "dns" in message:
        return "dns", False
    if isinstance(exc, (TimeoutError, httpx.TimeoutException, RetryExhaustedError)) or (
        isinstance(exc, OSError) and "timeout" in message
    ):
        return "timeout", True
    if isinstance(exc, NetworkError):
        if exc.classification == "timeout" or "timeout" in message:
            return "timeout", True
        if message in {"invalidurl", "unsupportedprotocol"}:
            return "invalid_url", False
        if isinstance(exc, ResponseTooLargeError) or "redirect" in message:
            return "other", False
        return "other", True
    return "other", isinstance(exc, (ConnectionError, httpx.NetworkError, httpx.RemoteProtocolError))


def iter_webhook_attempts(*, url: str, payload: dict[str, Any]) -> Iterator[WebhookAttempt]:
    """Yield each POST outcome before sleeping so telemetry never repeats a successful POST."""
    try:
        from tldw_Server_API.app.core.http_client import RetryPolicy, create_client, fetch
    except ImportError:
        return

    previous = 0.0
    max_attempts = len(_DELAY_CAPS) + 1
    for number in range(1, max_attempts + 1):
        start = monotonic()
        retry_after = None
        code: int | None
        try:
            with create_client(timeout=5.0) as client:
                response = fetch(
                    method="POST",
                    url=url,
                    client=client,
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    sensitive_observability=True,
                    timeout=5.0,
                    retry=RetryPolicy(attempts=1, retry_on_unsafe=False),
                )
            code = int(response.status_code)
            reason, retryable = _classify_status(code)
            if retryable:
                retry_after = getattr(response, "headers", {}).get("retry-after")
        except (HTTPException, httpx.HTTPStatusError) as exc:
            code = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else exc.status_code
            reason, retryable = _classify_status(code) if code >= 400 else ("other", False)
        except (
            EgressPolicyError,
            NetworkError,
            RetryExhaustedError,
            httpx.HTTPError,
            httpx.InvalidURL,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            AttributeError,
        ) as exc:
            code = exc.status_code if isinstance(exc, NetworkError) else None
            if code is not None and code >= 400:
                reason, retryable = _classify_status(code)
            else:
                reason, retryable = _classify_error(exc)

        yield WebhookAttempt(number, monotonic() - start, code, reason)
        if not retryable or number == max_attempts:
            return
        cap = _DELAY_CAPS[number - 1]
        previous = min(cap, parse_retry_after_seconds(retry_after) or decorrelated_jitter_delay(previous, 5000, cap))
        sleep(previous)
