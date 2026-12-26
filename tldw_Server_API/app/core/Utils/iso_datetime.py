"""UTC-aware ISO-8601 timestamp helpers.

One rule for every caller: results are timezone-aware UTC. A naive input is
taken to already be UTC (what SQLite ``CURRENT_TIMESTAMP`` and the legacy
``datetime.utcnow()`` writers produce), whatever format it arrived in.
Unparseable input returns ``None``; the parser never substitutes "now", so the
caller decides what a missing timestamp means.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

from pydantic import AfterValidator


def utc_now_iso() -> str:
    """Current time as an aware UTC ISO-8601 string (``...+00:00``)."""
    return datetime.now(timezone.utc).isoformat()


class _DistinctInstants:
    """Remembers the last instant it gave out."""

    # ponytail: per process; two processes writing in one tick would need a version column.
    def __init__(self) -> None:
        self._last = datetime.min.replace(tzinfo=timezone.utc)
        self._lock = threading.Lock()

    def next(self, now: datetime) -> datetime:
        """Return ``now``, or just after the last result when the clock stood still or stepped back a little.

        For timestamps that are compared or sorted to tell writes apart: a Windows clock can stand still
        for 16 ms. A clock set back by a second or more is followed as is.
        """
        with self._lock:
            if timedelta(0) <= self._last - now < timedelta(seconds=1):
                now = self._last + timedelta(microseconds=1)
            self._last = now
        return now


distinct_instant = _DistinctInstants().next


def parse_iso_utc(value: Any) -> datetime | None:
    """Parse a datetime or ISO-8601 string into an aware UTC datetime.

    Accepts ``T`` or space separators, fractional seconds, a trailing ``Z`` and
    explicit offsets. Returns ``None`` for ``None``, blank or unparseable input.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError:
        # A valid local timestamp at year 1 or 9999 can fall outside the UTC datetime range.
        return None


# A response field that always leaves as aware UTC, so JSON carries the zone ("...Z"). A stored time without a
# zone is taken as UTC, as parse_iso_utc documents.
UtcDatetime = Annotated[datetime, AfterValidator(parse_iso_utc)]


def utc_iso_sort_key(value: Any) -> str | None:
    """Return a sortable UTC instant retaining all six fractional-second digits."""
    parsed = parse_iso_utc(value)
    return parsed.isoformat(timespec="microseconds") if parsed is not None else None
