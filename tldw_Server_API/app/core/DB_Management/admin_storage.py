"""AuthNZ storage for persisted admin settings and dependency health history."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.postgresql_locks import acquire_schema_lock
from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL
from tldw_Server_API.app.core.exceptions import DatabaseError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def ensure_admin_storage_pg(pool: DatabasePool) -> bool:
    """Install the PostgreSQL equivalents of SQLite migrations 081 and 082 atomically."""
    try:
        async with pool.transaction() as conn:
            if not await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL):
                return False
            await acquire_schema_lock(conn.execute, "authnz", "admin_storage")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS public.admin_settings (
                    setting_key TEXT PRIMARY KEY,
                    value_json JSONB NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS public.admin_dependency_health_history (
                    id BIGSERIAL PRIMARY KEY,
                    service_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    latency_ms INTEGER,
                    error_message TEXT,
                    checked_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_admin_dep_health_service_checked
                    ON public.admin_dependency_health_history(service_name, checked_at DESC)
                """
            )
    except DatabaseError:
        logger.warning("PostgreSQL admin settings and dependency history setup failed")
        return False
    return True


def _is_postgres(pool: DatabasePool) -> bool:
    """Distinguish the two AuthNZ pool backends."""
    sqlite_hint = getattr(pool, "_is_sqlite", None)
    if isinstance(sqlite_hint, bool):
        return not sqlite_hint
    return getattr(pool, "pool", None) is not None


def _timestamp(pool: DatabasePool) -> datetime | str:
    """Bind aware UTC values to asyncpg and retain ISO text on SQLite."""
    now = datetime.now(timezone.utc)
    return now if _is_postgres(pool) else now.isoformat()


async def read_setting(pool: DatabasePool, key: str) -> Any:
    """Read a serialized setting or return None when absent."""
    row = await pool.fetchone("SELECT value_json FROM admin_settings WHERE setting_key = ?", key)
    return row["value_json"] if row else None


async def write_setting(pool: DatabasePool, key: str, payload: str) -> None:
    """Upsert one serialized JSON setting."""
    await pool.execute(
        """
        INSERT INTO admin_settings (setting_key, value_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(setting_key) DO UPDATE SET
            value_json = excluded.value_json,
            updated_at = excluded.updated_at
        """,
        key,
        payload,
        _timestamp(pool),
    )


async def insert_probe(
    pool: DatabasePool, service_name: str, status: str, latency_ms: int | None, error_message: str | None,
) -> None:
    """Record a single dependency check."""
    await pool.execute(
        """
        INSERT INTO admin_dependency_health_history
            (service_name, status, latency_ms, error_message, checked_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (service_name, status, latency_ms, error_message, _timestamp(pool)),
    )


async def probe_buckets(
    pool: DatabasePool, service_name: str, bucket_hours: int, range_days: int,
) -> list[Any]:
    """Count probes in UTC intervals aligned to the Unix epoch."""
    if _is_postgres(pool):
        return await pool.fetchall(
            """
            SELECT
                DATE_BIN(make_interval(hours => $2), checked_at, TIMESTAMPTZ '1970-01-01T00:00:00+00:00') AS bucket,
                COUNT(*) AS probes,
                SUM(CASE WHEN status = 'healthy' THEN 1 ELSE 0 END) AS healthy_count
            FROM admin_dependency_health_history
            WHERE service_name = $1
              AND checked_at >= NOW() - make_interval(days => $3)
            GROUP BY bucket
            ORDER BY bucket ASC
            """,
            (service_name, bucket_hours, range_days),
        )
    return await pool.fetchall(
        """
        SELECT
            datetime((CAST(strftime('%s', checked_at) AS INTEGER) / ?2) * ?2, 'unixepoch') AS bucket,
            COUNT(*) AS probes,
            SUM(CASE WHEN status = 'healthy' THEN 1 ELSE 0 END) AS healthy_count
        FROM admin_dependency_health_history
        WHERE service_name = ?1
          AND datetime(checked_at) >= datetime('now', ?3)
        GROUP BY bucket
        ORDER BY bucket ASC
        """,
        (service_name, bucket_hours * 3600, f"-{range_days} days"),
    )


async def recent_services(pool: DatabasePool, range_days: int) -> list[str]:
    """Find services with observations in the requested window."""
    if _is_postgres(pool):
        rows = await pool.fetchall(
            """
            SELECT DISTINCT service_name FROM admin_dependency_health_history
            WHERE checked_at >= NOW() - make_interval(days => $1)
            """,
            (range_days,),
        )
    else:
        rows = await pool.fetchall(
            """
            SELECT DISTINCT service_name FROM admin_dependency_health_history
            WHERE datetime(checked_at) >= datetime('now', ?)
            """,
            (f"-{range_days} days",),
        )
    return [row["service_name"] for row in rows]


async def delete_old_probes(pool: DatabasePool, keep_days: int) -> int:
    """Delete expired observations and normalize the driver-specific row count."""
    from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import affected_rows

    if _is_postgres(pool):
        result = await pool.execute(
            "DELETE FROM admin_dependency_health_history WHERE checked_at < NOW() - make_interval(days => $1)",
            (keep_days,),
        )
    else:
        result = await pool.execute(
            "DELETE FROM admin_dependency_health_history WHERE datetime(checked_at) < datetime('now', ?)",
            (f"-{keep_days} days",),
        )
    return affected_rows(result)
