"""Indexed UTC calendar-day predicates for the AuthNZ usage logs."""

from datetime import date, datetime, timezone

# SQLite's date functions can round fractional seconds into the next UTC day.
# Offsets are minute-granular, so dropping only fractional digits before applying
# the offset preserves day membership, including 23:59:59.999999.
_SQLITE_UTC_DAY = """
    DATE(CASE WHEN substr(ts, 20, 1) = '.'
              THEN substr(ts, 1, 19) || ltrim(substr(ts, 21), '0123456789')
              ELSE ts END)
"""


def usage_day_filter(day: date | None, *, postgres: bool) -> tuple[date | str, str, tuple[date | str, ...]]:
    """Return the rollup date, indexed predicate and bound arguments for a single UTC day."""
    target = day if isinstance(day, date) else datetime.now(timezone.utc).date()
    if isinstance(target, datetime):
        target = target.date()
    if postgres:
        # Both logs store naive UTC TIMESTAMP. Compare with calendar dates
        # directly, without routing the timestamp through the session zone.
        return target, "ts >= ?::date AND ts < ?::date + 1", (target, target)

    # Both space and T separators sort by local date. Include adjacent local
    # dates for +/- offsets, then check the exact UTC day only on candidates.
    # Z sorts after either separator, including for the last representable day.
    lower = date.fromordinal(max(date.min.toordinal(), target.toordinal() - 1)).isoformat()
    upper = date.fromordinal(min(date.max.toordinal(), target.toordinal() + 1)).isoformat() + "Z"
    return target.isoformat(), f"ts >= ? AND ts < ? AND {_SQLITE_UTC_DAY} = ?", (lower, upper, target.isoformat())
