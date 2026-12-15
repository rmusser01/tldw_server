"""Bounded, round-robin cleanup for process-local MCP stores."""

from __future__ import annotations

from collections import OrderedDict
from typing import Protocol, TypeVar


class _Expiring(Protocol):
    @property
    def expires_at(self) -> float: ...


_Key = TypeVar("_Key")
_Entry = TypeVar("_Entry", bound=_Expiring)


class ExpirySweep:
    """Track the cleanup cadence of one store under that store's lock."""

    def __init__(self, interval: int, limit: int) -> None:
        self._interval = max(1, interval)
        self._limit = max(1, limit)
        self._remaining = self._interval

    def run(self, entries: OrderedDict[_Key, _Entry], *, now: float) -> None:
        """Visit at most one batch when due. Callers still check targeted entries."""
        self._remaining -= 1
        if self._remaining:
            return
        self._remaining = self._interval

        # OrderedDict gives constant-time access to the head even after many
        # deletions. Moving survivors advances the cursor without a second index.
        for _ in range(min(self._limit, len(entries))):
            key = next(iter(entries))
            if entries[key].expires_at <= now:
                del entries[key]
            else:
                entries.move_to_end(key)
