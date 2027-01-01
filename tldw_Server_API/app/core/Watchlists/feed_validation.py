"""Recognize the feed formats Watchlists can read and verify submitted URLs."""

from __future__ import annotations

import asyncio
import codecs
from collections.abc import Iterable, Mapping
from contextlib import aclosing
from email.message import Message
from typing import TYPE_CHECKING

import httpx
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.exceptions import (
    EgressPolicyError,
    NetworkError,
    RetryExhaustedError,
    WatchlistFeedValidationError,
)
from tldw_Server_API.app.core.Security.egress import is_url_allowed_for_tenant

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element  # nosec B405 - type annotation only

ATOM = "{http://www.w3.org/2005/Atom}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
RSS1 = "{http://purl.org/rss/1.0/}"
FEED_ACCEPT = "application/atom+xml, application/rss+xml, application/xml;q=0.9, */*;q=0.8"
INVALID_FEED = "Enter a direct RSS or Atom feed URL, or choose Website for this page."
_MAX_FEED_BYTES = 8 * 1024 * 1024
_TIMEOUT = 8.0


def parse_feed_document(document: bytes | str, content_type: str = "") -> Element:
    """Return the root of a supported XML feed, including feeds with zero entries."""
    try:
        if (
            isinstance(document, bytes)
            and content_type
            and not document.startswith(
                (codecs.BOM_UTF8, codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE, codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)
            )
        ):
            media_type = Message()
            media_type["Content-Type"] = content_type
            if charset := media_type.get_content_charset():
                document = document.decode(charset)
        root: Element = ElementTree.fromstring(document)
    except (ElementTree.ParseError, DefusedXmlException, LookupError, ValueError) as exc:
        raise WatchlistFeedValidationError(INVALID_FEED) from exc
    if (
        (root.tag == "rss" and root.find("channel") is not None)
        or root.tag == ATOM + "feed"
        or (root.tag == RDF + "RDF" and root.find(RSS1 + "channel") is not None)
    ):
        return root
    raise WatchlistFeedValidationError(INVALID_FEED)


async def _read_feed_document(url: str, tenant_id: str) -> tuple[bytes, str]:
    """Stream one bounded document, applying the tenant's policy to every hop."""
    target = httpx.URL(url)
    response_headers: Mapping[str, str] = {}

    def capture_headers(_status: int, headers: Mapping[str, str]) -> None:
        nonlocal response_headers
        response_headers = headers

    async with http_client.create_async_client(timeout=_TIMEOUT) as client:
        # The default diagnostic hook buffers error bodies. This probe only needs headers.
        client.event_hooks["response"] = []
        for _hop in range(http_client.DEFAULT_MAX_REDIRECTS + 1):
            if target.scheme not in {"http", "https"} or not target.host:
                raise WatchlistFeedValidationError("Enter an HTTP or HTTPS feed URL.")
            if not await asyncio.to_thread(is_url_allowed_for_tenant, str(target), tenant_id):
                raise WatchlistFeedValidationError(
                    "The server cannot access this feed URL. Check the address and network policy."
                )
            try:
                chunks = http_client.astream_bytes(
                    method="GET",
                    url=str(target),
                    client=client,
                    headers={"Accept": FEED_ACCEPT, "Accept-Encoding": "identity"},
                    timeout=_TIMEOUT,
                    retry=http_client.RetryPolicy(attempts=1),
                    max_response_bytes=_MAX_FEED_BYTES,
                    sensitive_observability=True,
                    on_response=capture_headers,
                )
                body = bytearray()
                async with aclosing(chunks):
                    async for chunk in chunks:
                        if len(body) + len(chunk) > _MAX_FEED_BYTES:
                            raise WatchlistFeedValidationError("The feed exceeds the 8 MiB validation limit.")
                        body.extend(chunk)
                return bytes(body), response_headers.get("content-type", "")
            except NetworkError as exc:
                status = exc.status_code
                location = response_headers.get("location")
                if status in {301, 302, 303, 307, 308} and location:
                    target = target.join(location)
                    continue
                if status is None:
                    raise
                raise WatchlistFeedValidationError(
                    f"Could not retrieve the feed (HTTP {status}). Check the URL and try again."
                ) from exc
    raise WatchlistFeedValidationError("The feed URL redirects too many times. Enter its final URL.")


async def feed_validation_error(url: str, tenant_id: str) -> str | None:
    """Return an actionable reason for rejecting a feed, or None when it is readable."""
    try:
        document, content_type = await asyncio.wait_for(_read_feed_document(url, tenant_id), timeout=_TIMEOUT)
        await asyncio.to_thread(parse_feed_document, document, content_type)
    except WatchlistFeedValidationError as exc:
        return str(exc)
    except (
        asyncio.TimeoutError,
        EgressPolicyError,
        NetworkError,
        RetryExhaustedError,
        httpx.HTTPError,
        httpx.InvalidURL,
        OSError,
        ValueError,
    ):
        return "Could not retrieve the feed. Check the URL and try again."
    return None


async def feed_validation_errors(urls: Iterable[str], tenant_id: str) -> dict[str, str]:
    """Check distinct batch URLs in small groups and return only rejected URLs."""
    unique_urls = list(dict.fromkeys(urls))
    errors: dict[str, str] = {}
    for start in range(0, len(unique_urls), 8):
        batch = unique_urls[start : start + 8]
        reasons = await asyncio.gather(*(feed_validation_error(url, tenant_id) for url in batch))
        errors.update((url, reason) for url, reason in zip(batch, reasons, strict=True) if reason)
    return errors
