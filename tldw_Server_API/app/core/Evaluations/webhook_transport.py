"""Single-hop transport for checked evaluation webhook destinations."""

import asyncio
import codecs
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
                    host = http_client._normalize_dns_pin_host(urlsplit(target.url).hostname or "")
                    await asyncio.to_thread(
                        http_client._check_cert_pins_for_url,
                        target.url,
                        pins,
                        configured_endpoint=None,
                        dns_pin_cache={host: target.addresses},
                        sensitive_observability=True,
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
    except (httpx.HTTPError, OSError, RuntimeError, EgressPolicyError, NetworkError) as exc:
        if result is not None:
            logger.warning("Webhook response received but preview or cleanup failed")
            return result
        if isinstance(exc, EgressPolicyError):
            raise WebhookDestinationRejected("Webhook destination rejected") from exc
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            raise TimeoutError("Webhook request timed out") from exc
        if isinstance(exc, (httpx.ConnectError, ssl.SSLError)):
            if isinstance(exc, ssl.SSLError) or "CERTIFICATE_VERIFY_FAILED" in str(exc).upper():
                raise WebhookCertificateError("Webhook TLS certificate verification failed") from exc
            raise ConnectionError("Webhook connection failed") from exc
        raise ConnectionError("Webhook request failed") from exc
