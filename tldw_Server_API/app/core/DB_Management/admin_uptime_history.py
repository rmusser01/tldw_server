"""AuthNZ persistence for admin dependency health observations."""

from datetime import datetime, timedelta, timezone
from typing import Any

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import affected_rows


def _postgres(pool: DatabasePool) -> bool:
    """Use the same backend selection as the AuthNZ pool."""
    return pool.pool is not None


def _sqlite_timestamp(instant: datetime) -> str:
    """Match SQLite CURRENT_TIMESTAMP in UTC while retaining fractional seconds."""
    return instant.astimezone(timezone.utc).replace(tzinfo=None).isoformat(sep=" ")


async def insert_probe(
    pool: DatabasePool,
    *,
    service_name: str,
    status: str,
    latency_ms: int | None,
    error_message: str | None,
    checked_at: datetime,
) -> None:
    """Store the observation time using the backend's native timestamp representation."""
    await pool.execute(
        """
        INSERT INTO admin_dependency_health_history
            (service_name, status, latency_ms, error_message, checked_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            service_name,
            status,
            latency_ms,
            error_message,
            checked_at if _postgres(pool) else _sqlite_timestamp(checked_at),
        ),
    )


async def probe_buckets(
    pool: DatabasePool, *, service_name: str | None, cutoff: datetime, bucket_hours: int
) -> list[Any]:
    """Aggregate one or all services by UTC interval in a single read."""
    if _postgres(pool):
        return await pool.fetchall(
            """
            SELECT service_name,
                   DATE_BIN($2::interval, checked_at, TIMESTAMPTZ '1970-01-01T00:00:00Z') AS bucket,
                   COUNT(*) AS probes,
                   COUNT(*) FILTER (WHERE status = 'healthy') AS healthy_count
            FROM admin_dependency_health_history
            WHERE ($1::text IS NULL OR service_name = $1) AND checked_at >= $3
            GROUP BY service_name, bucket
            ORDER BY service_name, bucket
            """,
            (service_name, timedelta(hours=bucket_hours), cutoff),
        )
    # Migration 081 defaults to a space separator. Older record_probe writes
    # used ISO UTC with T and +00:00. Normalize both without rounding to milliseconds.
    return await pool.fetchall(
        """
        SELECT service_name,
               datetime((CAST(strftime('%s', substr(checked_at, 1, 19)) AS INTEGER) / ?2) * ?2, 'unixepoch') AS bucket,
               COUNT(*) AS probes,
               SUM(CASE WHEN status = 'healthy' THEN 1 ELSE 0 END) AS healthy_count
        FROM admin_dependency_health_history
        WHERE (?1 IS NULL OR service_name = ?1)
          AND replace(replace(checked_at, 'T', ' '), '+00:00', '') >= ?3
        GROUP BY service_name, bucket
        ORDER BY service_name, bucket
        """,
        (service_name, bucket_hours * 3600, _sqlite_timestamp(cutoff)),
    )


async def delete_old_probes(pool: DatabasePool, cutoff: datetime) -> int:
    """Delete only observations strictly before the same UTC boundary used by reads."""
    if _postgres(pool):
        result = await pool.execute("DELETE FROM admin_dependency_health_history WHERE checked_at < ?", (cutoff,))
    else:
        result = await pool.execute(
            """
            DELETE FROM admin_dependency_health_history
            WHERE replace(replace(checked_at, 'T', ' '), '+00:00', '') < ?
            """,
            (_sqlite_timestamp(cutoff),),
        )
    return affected_rows(result)
