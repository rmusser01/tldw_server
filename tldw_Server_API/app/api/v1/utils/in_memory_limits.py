"""Process-local receipt and rate limits shared by API callers."""

from __future__ import annotations

import heapq
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


class TTLReceiptStore:
    """Deduplicate deliveries until their original receipt deadline."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[str, float] = {}
        self._expiries: list[tuple[float, str]] = []

    def clear(self) -> None:
        """Forget all deliveries and queued deadlines."""
        with self._lock:
            self._seen.clear()
            self._expiries.clear()

    def seen_or_store(self, key: str, ttl_seconds: int, now: float | None = None) -> bool:
        """Return true for a duplicate without extending the original TTL."""
        with self._lock:
            ts = now if now is not None else time.time()
            while self._expiries and self._expiries[0][0] <= ts:
                _, expired = heapq.heappop(self._expiries)
                del self._seen[expired]
            if key in self._seen:
                return True
            expiry = ts + max(1, ttl_seconds)
            self._seen[key] = expiry
            heapq.heappush(self._expiries, (expiry, key))
            return False


class SlidingWindowLimiter:
    """Keep one queued timestamp per active key, pointing at its oldest hit."""

    def __init__(self, window_seconds: float = 60.0, *, clock: Callable[[], float] | None = None) -> None:
        self._lock = threading.Lock()
        self._window_seconds = window_seconds
        self._clock = clock
        self._windows: dict[str, deque[float]] = {}
        self._oldest: list[tuple[float, str]] = []

    def __len__(self) -> int:
        """Return the number of retained windows."""
        with self._lock:
            return len(self._windows)

    def clear(self) -> None:
        """Reset both admission history and expiry order."""
        with self._lock:
            self._windows.clear()
            self._oldest.clear()

    def allow(self, key: str, limit_per_minute: int, now: float | None = None) -> tuple[bool, int]:
        """Consume a hit when allowed, otherwise return the existing integer retry delay."""
        limit = max(1, int(limit_per_minute))
        with self._lock:
            ts = now if now is not None else (self._clock or time.time)()
            cutoff = ts - self._window_seconds
            while self._oldest and self._oldest[0][0] <= cutoff:
                _, due_key = heapq.heappop(self._oldest)
                due = self._windows[due_key]
                while due and due[0] <= cutoff:
                    due.popleft()
                if due:
                    heapq.heappush(self._oldest, (due[0], due_key))
                else:
                    del self._windows[due_key]

            window = self._windows.get(key)
            if window is None:
                window = self._windows[key] = deque()
                heapq.heappush(self._oldest, (ts, key))
            if len(window) >= limit:
                retry_after = int(max(1, self._window_seconds - (ts - window[0])))
                return False, retry_after
            window.append(ts)
            return True, 0


@dataclass(slots=True)
class FallbackRateBucket:
    """Token bucket retained until both fully replenished and idle for one window."""

    tokens: float
    last_refill: float
    limit: int
    burst: int
    window_seconds: float

    @property
    def expires_at(self) -> float:
        """A burst above the window allowance may take several windows to refill."""
        refill_rate = self.limit / self.window_seconds
        seconds_to_full = max(0.0, self.burst - self.tokens) / refill_rate
        return self.last_refill + max(self.window_seconds, seconds_to_full)
