"""AuthNZ migration support for dependency health history."""
from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.postgresql_locks import acquire_schema_lock
from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import POSTGRES_AUTH_MIGRATION_AUTHORITY_SQL
from tldw_Server_API.app.core.exceptions import DatabaseError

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
