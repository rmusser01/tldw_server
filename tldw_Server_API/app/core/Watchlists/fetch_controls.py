"""Per-run Watchlist fetch budgets shared across source workers and nested feed pages."""

from __future__ import annotations

import asyncio
import json
import math
import os
from collections import deque
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from tldw_Server_API.app.core.exceptions import NetworkError, ResponseTooLargeError
from tldw_Server_API.app.core.Utils.backoff import parse_retry_after_seconds


class WatchlistFetchRetry(BaseModel):
    """Retries after the first GET. Server deferrals always take precedence."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    retries: int = Field(default=0, ge=0, le=5)
    backoff_seconds: float = Field(default=0.25, ge=0, le=60)


class JobFetchSettings(BaseModel):
    """The same bounds apply to stored settings and new API requests."""

    max_concurrency: int | None = Field(default=None, strict=True, ge=1, le=32)
    per_host_delay_ms: int | None = Field(default=None, strict=True, ge=0, le=60000)
    retry_policy: WatchlistFetchRetry | None = None


class FetchStopped(Exception):
    """The run was cancelled while waiting for a fetch slot."""


class FetchDeferred(Exception):
    """A host requested that the next poll be deferred."""

    def __init__(self, seconds: int) -> None:
        super().__init__("watchlist_fetch_deferred")
        self.seconds = seconds


def _host(url: str) -> str:
    """Share a delay across URLs of the same host regardless of port or scheme."""
    try:
        return (urlsplit(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""  # Let URL admission reject malformed targets in the normal path.


current_fetch_controls: ContextVar[RunFetchControls | None] = ContextVar("watchlist_run_fetch_controls", default=None)


class RunFetchControls:
    """One bounded pool and monotonic host clocks per run. Never retry ingestion."""

    def __init__(self, job: Any, cancelled: Callable[[], bool]) -> None:
        from tldw_Server_API.app.core.config import load_comprehensive_config

        config = load_comprehensive_config()
        settings = JobFetchSettings(
            max_concurrency=job.max_concurrency,
            per_host_delay_ms=job.per_host_delay_ms,
            retry_policy=json.loads(job.retry_policy_json or "null"),
        )

        def limit(key: str, default: int) -> int:
            raw = os.getenv(key)
            if raw is None:
                raw = config.get("watchlist", key, fallback=str(default))
            return int(raw)

        ceiling = max(1, limit("WATCHLIST_MAX_CONCURRENCY", 8))
        floor = max(0, limit("WATCHLIST_PER_HOST_DELAY_MS", 0))
        self.workers = min(settings.max_concurrency or 1, ceiling)
        self.interval = max(settings.per_host_delay_ms or 0, floor) / 1000
        from tldw_Server_API.app.core.http_client import RetryPolicy

        defaults = RetryPolicy()
        policy = settings.retry_policy
        self.explicit_retry = bool(policy and policy.model_fields_set)
        if policy and self.explicit_retry:
            self.retries = policy.retries
            self.base = policy.backoff_seconds
        else:
            self.retries = min(5, max(0, defaults.attempts - 1))
            self.base = defaults.backoff_base_ms / 1000
        self.retry_statuses = set(defaults.retry_on_status) - {429}
        self.cancelled = cancelled
        self.next_start: dict[str, float] = {}
        self.deferred: dict[str, float] = {}
        self.forum_lock = asyncio.Lock()

    def _check_cancelled(self) -> None:
        if self.cancelled():
            raise FetchStopped

    async def _sleep(self, seconds: float) -> None:
        # Poll persisted cancellation during longer delays. Task cancellation propagates.
        while seconds > 0:
            self._check_cancelled()
            chunk = min(1.0, seconds)
            await asyncio.sleep(chunk)
            seconds -= chunk
        self._check_cancelled()

    async def forum_delay(self, seconds: float) -> None:
        """Preserve the shared forum delay across parallel workers."""
        async with self.forum_lock:
            await self._sleep(seconds)

    async def admit(self, url: str) -> None:
        """Reserve the next start without blocking other hosts."""
        host = _host(url)
        loop = asyncio.get_running_loop()
        while True:
            self._check_cancelled()
            now = loop.time()
            remaining = self.deferred.get(host, 0) - now
            if remaining > 0:
                raise FetchDeferred(math.ceil(remaining))
            wait = self.next_start.get(host, 0) - now
            if wait <= 0:
                self.next_start[host] = now + self.interval
                return
            # Another source may have used this host while we were asleep.
            await self._sleep(wait)

    async def process(self, sources: list[Any], consume: Callable[[Any], Awaitable[None]]) -> None:
        """Dispatch distinct hosts first. Keep source order for the serial default."""
        if not sources:
            return
        queues: dict[str, deque[Any]] = {}
        for source in sources:
            key = _host(source.url) if self.workers > 1 else ""
            queues.setdefault(key, deque()).append(source)
        ready = deque(queues.values())

        async def worker() -> None:
            token = current_fetch_controls.set(self)
            try:
                while ready and not self.cancelled():
                    pending = ready.popleft()
                    await consume(pending.popleft())
                    if pending:
                        ready.append(pending)
            finally:
                current_fetch_controls.reset(token)

        tasks = [asyncio.create_task(worker()) for _ in range(min(self.workers, len(ready)))]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def fetch(
        self,
        url: str,
        operation: Callable[[], Awaitable[Any]],
        *,
        close: Callable[[Any], Awaitable[None]] | None = None,
    ) -> Any:
        """Pace each attempt and retry only transient failures before processing.

        HTTP operations supply a close callback. The governed extraction engine owns
        its internal network policy, so only explicit job retries apply to exceptions
        that escape extraction. Empty content is a final result.
        """
        retries = self.retries if self.explicit_retry or close else 0
        for attempt in range(retries + 1):
            await self.admit(url)
            try:
                response = await operation()
            except (NetworkError, ConnectionError, TimeoutError) as exc:
                status = getattr(exc, "status_code", None)
                if (
                    isinstance(exc, ResponseTooLargeError)
                    or (status and status not in self.retry_statuses)
                    or attempt == retries
                ):
                    raise
            else:
                if close is None:
                    return response
                status = response.status_code
                if status not in self.retry_statuses and status != 429:
                    return response
                retry_after = next(
                    (v for k, v in (getattr(response, "headers", {}) or {}).items() if k.lower() == "retry-after"),
                    None,
                )
                delay = parse_retry_after_seconds(retry_after)
                if status == 429 or (delay and math.isfinite(delay)):
                    await close(response)
                    seconds = math.ceil(delay) if delay and math.isfinite(delay) else 0
                    self.deferred[_host(url)] = asyncio.get_running_loop().time() + seconds
                    raise FetchDeferred(seconds)
                if attempt == retries:
                    return response
                await close(response)
            await self._sleep(min(60, self.base * 2**attempt))
        raise RuntimeError("unreachable Watchlist retry state")
