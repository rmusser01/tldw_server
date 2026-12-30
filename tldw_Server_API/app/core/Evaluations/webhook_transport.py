"""Single-hop transport for checked evaluation webhook destinations."""

import asyncio
import codecs
import hashlib
import socket
import ssl
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from loguru import logger

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError


class WebhookCertificateError(ConnectionError):
    """TLS verification failed before the receiver returned a response."""


class WebhookDestinationRejected(ConnectionError):
    """The configured outbound policy refused this operation permanently."""


@dataclass(frozen=True)
class WebhookTarget:
    """One logical URL and the address set approved for this operation."""

    url: str
    addresses: tuple[str, ...]


@dataclass(frozen=True)
class WebhookResponse:
    """Only retain diagnostics used by the evaluation webhook API."""

    status_code: int
    text: str
    location: str = ""

    @property
    def acknowledged(self) -> bool:
        """A redirect is not an acknowledgement of the posted event."""
        return 200 <= self.status_code < 300


async def _preview(response: httpx.Response, limit: int) -> str:
    """Read at most four bytes per UTF-8 character without expanding compressed input."""
    if not limit or response.headers.get("content-encoding", "identity").lower() != "identity":
        return ""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    remaining = limit * 4
    parts: list[str] = []
    length = 0
    async for chunk in response.aiter_raw():
        data = chunk[:remaining]
        remaining -= len(data)
        part = decoder.decode(data)
        parts.append(part)
        length += len(part)
        if length >= limit or not remaining:
            break
    else:
        parts.append(decoder.decode(b"", final=True))
    return "".join(parts)[:limit]


def _is_tls_certificate_error(exc: BaseException) -> bool:
    """Walk exception chains to classify direct or wrapped TLS/SSL verification failures."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return True
        if "CERTIFICATE_VERIFY_FAILED" in str(cur).upper():
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _verify_webhook_cert_pins(
    url: str,
    addresses: tuple[str, ...],
    pins_map: dict[str, set[str]],
    *,
    deadline: float,
) -> None:
    """Verify configured TLS cert pins directly against pre-validated webhook addresses without re-resolving DNS."""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() != "https" or not host:
        return
    pins = http_client._pins_for_host(pins_map, host)
    if not pins:
        return
    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise ConnectionError("Invalid webhook URL port") from exc

    def pin_timeout() -> float:
        remaining = min(http_client.DEFAULT_CONNECT_TIMEOUT, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("Webhook request timed out")
        return remaining

    ctx = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH)
    try:
        ctx.minimum_version = http_client._tls_min_version_from_str(http_client.TLS_MIN_VERSION)
    except (ValueError, AttributeError, TypeError):
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    if not addresses:
        raise ValueError("Webhook hostname could not be resolved")

    connect_deadline = time.monotonic() + pin_timeout()
    try:
        sock = http_client._first_connected(
            [(address,) for address in addresses[: http_client._PINNED_ADDRESS_ATTEMPTS]],
            lambda address, *, final: socket.create_connection(
                (address, port), timeout=max(connect_deadline - time.monotonic(), 0.001)
            ),
            failures=(OSError,),
        )
        with sock:
            sock.settimeout(pin_timeout())
            with ctx.wrap_socket(sock, server_hostname=host) as ssock:
                der = ssock.getpeercert(binary_form=True)
    except (EgressPolicyError, NetworkError, TimeoutError, ssl.SSLError):
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        if time.monotonic() >= deadline:
            raise TimeoutError("Webhook request timed out") from None
        raise ConnectionError(f"TLS pinning connection failed: {exc}") from exc

    if time.monotonic() >= deadline:
        raise TimeoutError("Webhook request timed out")
    if not der:
        raise EgressPolicyError(
            "TLS pinning: no certificate presented",
            reason_code="tls_pin_missing",
        )
    fp = hashlib.sha256(der).hexdigest().lower()
    if fp not in pins:
        raise EgressPolicyError(
            "TLS pinning mismatch for host",
            reason_code="tls_pin_mismatch",
        )


async def send_webhook_request(
    target: WebhookTarget,
    *,
    method: str,
    timeout: float,
    headers: dict[str, str] | None = None,
    payload: str | None = None,
    preview_limit: int = 0,
) -> WebhookResponse:
    """Stream one attempt using the shared HTTP client's pinned Host and TLS identity."""
    if not target.addresses:
        raise ValueError("Webhook hostname could not be resolved")
    result: WebhookResponse | None = None
    deadline = time.monotonic() + timeout
    try:
        async with asyncio.timeout(timeout):
            async with http_client.create_async_client(timeout=timeout, trust_env=False) as client:
                pins = http_client._get_client_cert_pins(client)
                if pins:
                    await asyncio.to_thread(
                        _verify_webhook_cert_pins,
                        target.url,
                        target.addresses,
                        pins,
                        deadline=deadline,
                    )
                async with http_client._httpx_stream_io(
                    client=client,
                    method=method,
                    url=target.url,
                    headers={**(headers or {}), "Accept-Encoding": "identity"},
                    data=payload,
                    timeout=timeout,
                    accepted_resolved_ips=target.addresses,
                ) as (response, _):
                    # A reply is authoritative once headers arrive. Preview or
                    # cleanup failures must not cause another acknowledged POST.
                    status = response.status_code
                    location = response.headers.get("location", "")[:200]
                    result = WebhookResponse(status, "", location)
                    result = WebhookResponse(status, await _preview(response, preview_limit), location)
                    return result
    except (httpx.HTTPError, httpx.InvalidURL, OSError, RuntimeError, EgressPolicyError, NetworkError) as exc:
        if result is not None:
            logger.warning("Webhook response received but preview or cleanup failed")
            return result
        if isinstance(exc, EgressPolicyError):
            raise WebhookDestinationRejected("Webhook destination rejected") from exc
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            raise TimeoutError("Webhook request timed out") from exc
        if _is_tls_certificate_error(exc):
            raise WebhookCertificateError("Webhook TLS certificate verification failed") from exc
        if isinstance(exc, httpx.ConnectError):
            raise ConnectionError("Webhook connection failed") from exc
        raise ConnectionError("Webhook request failed") from exc
