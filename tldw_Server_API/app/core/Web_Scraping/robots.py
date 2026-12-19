"""Bounded, operation-owned robots.txt documents and single-flight parsing."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser
from weakref import WeakValueDictionary


def robots_url(url: str) -> str:
    """Canonical HTTP origin, excluding credentials, query and fragment."""
    parts = urlsplit(url)
    host = parts.hostname
    if not host or parts.scheme not in {"http", "https"}:
        raise ValueError("Invalid robots origin")
    if ":" in host:
        host = f"[{host}]"
    else:
        host = host.encode("idna").decode("ascii").lower()
    port = parts.port
    if port is not None and port != (443 if parts.scheme == "https" else 80):
        host = f"{host}:{port}"
    return f"{parts.scheme}://{host}/robots.txt"


@dataclass(frozen=True, slots=True)
class RobotsDocument:
    """Rules and analyzer input only. Never hold request headers or response objects."""

    parser: RobotFileParser | None = None
    status: int = 0
    text: str = ""
    content_type: str = ""

    @classmethod
    def parse(cls, response: Any) -> RobotsDocument:
        if isinstance(response, Mapping):
            status = response.get("status")
            text = response.get("text")
            headers = response.get("headers")
        else:
            status = getattr(response, "status_code", getattr(response, "status", None))
            text = getattr(response, "text", None)
            headers = getattr(response, "headers", None)
        status = status if isinstance(status, int) else 200
        if status >= 400 or not text:
            return cls(status=status)
        content_type = next((str(v) for k, v in (headers or {}).items() if k.lower() == "content-type"), "")
        parser = RobotFileParser()
        parser.parse(text.splitlines())
        return cls(parser, status, text, content_type)


def _public_capture() -> bool:
    from tldw_Server_API.app.core.Security.egress import public_url_policy_active

    return public_url_policy_active()


@dataclass(frozen=True, slots=True)
class RobotsKey:
    """Partition documents by transport policy and approved address set."""

    url: str
    mode: str
    backend: str = "httpx"
    credential_free: bool = False
    addresses: tuple[str, ...] = ()
    public_capture: bool = field(default_factory=_public_capture)


class RobotsCache:
    """One crawl or standalone filter owns the cache. Only active requests own locks."""

    def __init__(self, max_entries: int = 64) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self.entries: OrderedDict[RobotsKey, tuple[float, RobotsDocument]] = OrderedDict()
        self.locks: WeakValueDictionary[RobotsKey, asyncio.Lock] = WeakValueDictionary()

    def lookup(self, key: RobotsKey) -> RobotsDocument | None:
        """Check freshness even when preflight follows admission after a delay."""
        now = time.monotonic()
        for stale in [k for k, (expiry, _) in self.entries.items() if expiry <= now]:
            del self.entries[stale]
        cached = self.entries.get(key)
        if cached is None:
            return None
        self.entries.move_to_end(key)
        return cached[1]

    async def get(
        self, key: RobotsKey, fetch: Callable[[str], Awaitable[RobotsDocument]], ttl_seconds: int = 1800
    ) -> RobotsDocument:
        """Serialize only matching lookups. A cancelled owner releases its waiters."""
        async with self.locks.setdefault(key, asyncio.Lock()):
            cached = self.lookup(key)
            if cached is not None:
                return cached
            document = await fetch(key.url)
            # Coalesce an outage without pinning a transient failure for half an hour.
            ttl = ttl_seconds if document.parser is not None else min(ttl_seconds, 5)
            if ttl > 0:
                self.entries[key] = (time.monotonic() + ttl, document)
                if len(self.entries) > self.max_entries:
                    self.entries.popitem(last=False)
            return document


@dataclass(frozen=True, slots=True)
class RobotsPage:
    """Bind a page's admission document to its preflight, including child tasks."""

    cache: RobotsCache
    admitted: RobotsKey | None = None

    def admission(self, url: str) -> RobotsDocument | None:
        """Resolve only a live entry from this page in its original policy scope."""
        key = self.admitted
        if key is None or key.url != url or key.public_capture != _public_capture():
            return None
        return self.cache.lookup(key)


current_robots_page: ContextVar[RobotsPage | None] = ContextVar("current_robots_page", default=None)


@contextmanager
def robots_page(cache: RobotsCache | None = None) -> Iterator[None]:
    """Use a fresh admission slot even when multiple pages share one crawl."""
    token = current_robots_page.set(RobotsPage(cache or RobotsCache()))
    try:
        yield
    finally:
        current_robots_page.reset(token)
