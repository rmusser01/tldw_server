"""Indexed UTC calendar-day predicates for the AuthNZ usage logs."""

from datetime import date, datetime, timezone

from tldw_Server_API.app.core.DB_Management.router_quota import SQLITE_UTC_DAY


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
    return target.isoformat(), f"ts >= ? AND ts < ? AND {SQLITE_UTC_DAY} = ?", (lower, upper, target.isoformat())
