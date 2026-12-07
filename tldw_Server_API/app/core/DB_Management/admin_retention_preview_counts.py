from __future__ import annotations

from datetime import date, datetime

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool


def _cutoff_parameter(value: date | str, *, is_postgres: bool, is_date_column: bool) -> date | str:
    """Bind day aggregates as database dates and preserve the timestamp policy's existing precision."""
    if is_date_column:
        if isinstance(value, datetime):
            value = value.date()
        elif is_postgres and isinstance(value, str):
            value = datetime.fromisoformat(value).date()
    if isinstance(value, datetime) and is_postgres:
        return value.replace(tzinfo=None)
    if isinstance(value, date) and not is_postgres:
        return value.isoformat()
    return value


async def count_retention_window(
    *,
    table: str,
    column: str,
    older_than: date | str,
    not_older_than: date | str,
    is_date_column: bool = False,
) -> int:
    """Count rows in one retention window for a known table/column pair."""
    db_pool = await get_db_pool()
    is_postgres = bool(getattr(db_pool, "pool", None))

    older_than_param = _cutoff_parameter(older_than, is_postgres=is_postgres, is_date_column=is_date_column)
    not_older_than_param = _cutoff_parameter(not_older_than, is_postgres=is_postgres, is_date_column=is_date_column)

    if is_postgres:
        cast = "::date" if is_date_column else ""
        query = (
            f"SELECT COUNT(*) FROM {table} "  # nosec B608
            f"WHERE {column}{cast} < $1 AND {column}{cast} >= $2"  # nosec B608
        )
        total = await db_pool.fetchval(query, older_than_param, not_older_than_param)
    elif is_date_column:
        query = (
            f"SELECT COUNT(*) FROM {table} "  # nosec B608
            f"WHERE DATE({column}) < DATE(?) AND DATE({column}) >= DATE(?)"  # nosec B608
        )
        total = await db_pool.fetchval(query, older_than_param, not_older_than_param)
    else:
        query = (
            f"SELECT COUNT(*) FROM {table} "  # nosec B608
            f"WHERE datetime({column}) < datetime(?) AND datetime({column}) >= datetime(?)"  # nosec B608
        )
        total = await db_pool.fetchval(query, older_than_param, not_older_than_param)
    return int(total or 0)
