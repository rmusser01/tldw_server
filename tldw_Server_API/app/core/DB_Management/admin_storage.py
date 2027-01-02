"""AuthNZ storage for dependency health history."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.postgresql_locks import acquire_schema_lock
from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import (
    _COLUMNS_SQL,
    _INDEXES_SQL,
    POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL,
)
from tldw_Server_API.app.core.exceptions import DatabaseError, SchemaReadinessError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def ensure_admin_storage_pg(pool: DatabasePool) -> bool:
    """Install dependency history after core AuthNZ provisions admin settings."""
    try:
        async with pool.transaction() as conn:
            if not await conn.fetchval(POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL):
                return False
            await acquire_schema_lock(conn.execute, "authnz", "admin_storage")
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


_ADMIN_HEALTH_COLUMNS = frozenset({"id", "service_name", "status", "latency_ms", "error_message", "checked_at"})
_ADMIN_SETTINGS_COLUMNS = frozenset({"setting_key", "value_json", "updated_at"})


async def validate_admin_storage_pg(conn: Any) -> None:
    """Validate owner-provisioned admin settings and dependency health tables without DDL."""
    columns_by_table: dict[str, dict[str, str]] = {}
    for row in await conn.fetch(_COLUMNS_SQL):
        table = row["table_name"]
        if table in {"admin_dependency_health_history", "admin_settings"}:
            columns_by_table.setdefault(table, {})[row["column_name"]] = row["data_type"]

    health_cols = columns_by_table.get("admin_dependency_health_history", {})
    if not _ADMIN_HEALTH_COLUMNS.issubset(health_cols) or health_cols.get("checked_at") != "timestamptz":
        raise SchemaReadinessError("PostgreSQL admin dependency health history table requires owner migration")

    settings_cols = columns_by_table.get("admin_settings", {})
    if not _ADMIN_SETTINGS_COLUMNS.issubset(settings_cols):
        raise SchemaReadinessError("PostgreSQL admin_settings table requires owner migration")

    indexes = await conn.fetch(_INDEXES_SQL)
    if not any(
        row["table_name"] == "admin_dependency_health_history"
        and row["index_name"] == "idx_admin_dep_health_service_checked"
        and row["ready"]
        and row.get("predicate") is None
        and tuple(row["columns"]) == ("service_name", "checked_at")
        for row in indexes
    ):
        raise SchemaReadinessError("PostgreSQL admin dependency health index requires owner migration")
    if not any(
        row["table_name"] == "admin_settings"
        and row["ready"]
        and row.get("is_unique")
        and row.get("predicate") is None
        and tuple(row["columns"]) == ("setting_key",)
        for row in indexes
    ):
        raise SchemaReadinessError("PostgreSQL admin_settings unique key requires owner migration")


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
    if _is_postgres(pool):
        status = await pool.execute(
            "DELETE FROM admin_dependency_health_history WHERE checked_at < NOW() - make_interval(days => $1)",
            (keep_days,),
        )
        return int(status.removeprefix("DELETE "))

    cursor = await pool.execute(
        "DELETE FROM admin_dependency_health_history WHERE datetime(checked_at) < datetime('now', ?)",
        (f"-{keep_days} days",),
    )
    return int(cursor.rowcount)
