from __future__ import annotations

import asyncio
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path

import asyncpg
import pytest
from loguru import logger

from tldw_Server_API.tests.helpers.authnz_seed import (
    unmanaged_authnz_pg_connection as _legacy_conn,
)

pytestmark = [pytest.mark.integration, pytest.mark.postgres]

_POSTGRES_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "Databases" / "Postgres" / "Schema" / "postgresql_users.sql"
)


async def _legacy_execute(query: str, *args: object) -> None:
    async with _legacy_conn() as conn:
        await conn.execute(query, *args)


async def _insert_legacy_user(*, updated_at: datetime | None) -> int:
    username = f"profile-version-{uuid.uuid4().hex[:8]}"
    async with _legacy_conn() as conn:
        return int(
            await conn.fetchval(
                """
                INSERT INTO users (uuid, username, email, password_hash, updated_at)
                VALUES ($1, $2, $3, 'hash', $4)
                RETURNING id
                """,
                str(uuid.uuid4()),
                username,
                f"{username}@example.com",
                updated_at,
            )
        )


async def _reset_to_legacy_users_schema() -> None:
    await _legacy_execute("ALTER TABLE users DROP COLUMN IF EXISTS profile_version")
    await _legacy_execute(
        """
        ALTER TABLE users
        ALTER COLUMN updated_at TYPE TIMESTAMP WITHOUT TIME ZONE
        USING updated_at AT TIME ZONE 'UTC'
        """
    )

    await _legacy_execute("ALTER TABLE users ALTER COLUMN updated_at DROP NOT NULL")

def test_fresh_postgres_schema_declares_durable_profile_version() -> None:
    schema_sql = _POSTGRES_SCHEMA_PATH.read_text(encoding="utf-8").upper()

    assert "PROFILE_VERSION TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP" in schema_sql


@pytest.mark.parametrize("startup_path", ["pool", "core_tables"])
@pytest.mark.asyncio
async def test_authnz_startup_waits_for_profile_lock_before_organizations_ddl(
    pg_temp_db: dict[str, object], startup_path: str,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_authnz_core_tables_pg,
    )
    from tldw_Server_API.app.core.AuthNZ.postgres_profile_version_schema import (
        _PROFILE_VERSION_MIGRATION_LOCK_KEY,
    )
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    dsn = str(pg_temp_db["dsn"])
    pool = DatabasePool(
        Settings(
            AUTH_MODE="multi_user",
            DATABASE_URL=dsn,
            JWT_SECRET_KEY=secrets.token_hex(32),
        )
    )
    holder: asyncpg.Connection | None = None
    contender: asyncio.Task[bool | None] | None = None
    try:
        await pool.initialize()
        # The fixture owner can probe exact PostgreSQL lock modes without a schema write.
        holder = await asyncpg.connect(dsn, timeout=5)
        async with holder.transaction():
            await holder.fetchval(
                "SELECT pg_advisory_xact_lock($1)", _PROFILE_VERSION_MIGRATION_LOCK_KEY
            )
            startup = (
                pool._create_postgresql_schema()
                if startup_path == "pool"
                else ensure_authnz_core_tables_pg(pool)
            )
            contender = asyncio.create_task(startup)
            async with asyncio.timeout(10):
                while not await holder.fetchval(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM pg_locks AS waiting
                        JOIN pg_locks AS held USING (locktype, database, classid, objid, objsubid)
                        WHERE held.locktype = 'advisory' AND held.pid = pg_backend_pid()
                          AND held.granted AND NOT waiting.granted
                    )
                    """
                ):
                    assert not contender.done(), "startup never waited for the migration lock"
                    await asyncio.sleep(0.02)

            # The timestamp repair needs this mode while holding the advisory lock.
            await holder.execute("LOCK TABLE public.organizations IN ROW EXCLUSIVE MODE NOWAIT")
        assert await asyncio.wait_for(contender, timeout=20) is not False
    finally:
        if contender is not None:
            contender.cancel()
            await asyncio.gather(contender, return_exceptions=True)
        if holder is not None:
            await holder.close()
        await pool.close()


@pytest.mark.asyncio
async def test_postgres_upgrade_backfills_naive_updated_at_without_version_jump(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_user_profile_version_pg,
    )

    await _reset_to_legacy_users_schema()
    legacy_value = datetime(2026, 1, 2, 3, 4, 5, 123456)
    user_id = await _insert_legacy_user(updated_at=legacy_value)

    assert await ensure_user_profile_version_pg(test_db_pool) is True

    row = await test_db_pool.fetchrow(
        "SELECT updated_at, profile_version FROM users WHERE id = $1",
        user_id,
    )
    metadata = await test_db_pool.fetchrow(
        """
        SELECT data_type, is_nullable, column_default
        FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'users'
          AND column_name = 'profile_version'
        """
    )
    expected = legacy_value.replace(tzinfo=timezone.utc)
    assert row["updated_at"] == expected
    assert row["profile_version"] == expected
    assert metadata["data_type"] == "timestamp with time zone"
    assert metadata["is_nullable"] == "NO"
    assert "CURRENT_TIMESTAMP" in metadata["column_default"].upper()


@pytest.mark.asyncio
async def test_postgres_upgrade_preserves_aware_updated_at_and_is_idempotent(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_user_profile_version_pg,
    )

    await _legacy_execute("ALTER TABLE users DROP COLUMN IF EXISTS profile_version")
    await _legacy_execute(
        """
        ALTER TABLE users
        ALTER COLUMN updated_at TYPE TIMESTAMPTZ
        USING updated_at AT TIME ZONE 'UTC'
        """
    )
    aware_value = datetime(2026, 1, 2, 3, 4, 5, 654321, tzinfo=timezone.utc)
    user_id = await _insert_legacy_user(updated_at=aware_value)

    assert await ensure_user_profile_version_pg(test_db_pool) is True
    first_value = await test_db_pool.fetchval(
        "SELECT profile_version FROM users WHERE id = $1",
        user_id,
    )
    assert await ensure_user_profile_version_pg(test_db_pool) is True

    assert first_value == aware_value
    assert (
        await test_db_pool.fetchval(
            "SELECT profile_version FROM users WHERE id = $1",
            user_id,
        )
        == aware_value
    )


@pytest.mark.asyncio
async def test_postgres_upgrade_rejects_null_updated_at_and_rolls_back(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_user_profile_version_pg,
    )

    await _reset_to_legacy_users_schema()
    user_id = await _insert_legacy_user(updated_at=None)

    with pytest.raises(RuntimeError, match="profile_version"):
        await ensure_user_profile_version_pg(test_db_pool)

    exists = await test_db_pool.fetchval(
        """
        SELECT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'users'
              AND column_name = 'profile_version'
        )
        """
    )
    assert exists is False

    await _legacy_execute(
        "UPDATE users SET updated_at = $2 WHERE id = $1",
        user_id,
        datetime(2026, 1, 2, 3, 4, 5),
    )
    assert await ensure_user_profile_version_pg(test_db_pool) is True


@pytest.mark.asyncio
async def test_postgres_current_schema_corruption_fails_closed_at_startup(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_authnz_core_tables_pg,
        ensure_user_profile_version_pg,
    )

    assert await ensure_user_profile_version_pg(test_db_pool) is True
    user_id = await _insert_legacy_user(
        updated_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    )
    await _legacy_execute(
        "ALTER TABLE users ALTER COLUMN profile_version DROP NOT NULL"
    )
    await _legacy_execute(
        "UPDATE users SET profile_version = NULL WHERE id = $1",
        user_id,
    )

    # Fails closed: False makes startup refuse to boot (initialize.py raises),
    # and the operator log names the profile_version reason.
    warnings: list[str] = []
    sink_id = logger.add(lambda message: warnings.append(str(message)), level="WARNING")
    try:
        assert await ensure_authnz_core_tables_pg(test_db_pool) is False
    finally:
        logger.remove(sink_id)
    assert any(
        "Failed to ensure PostgreSQL AuthNZ core tables" in line
        and "AuthNZ profile_version readiness validation failed" in line
        for line in warnings
    ), warnings
    with pytest.raises(RuntimeError, match="profile_version"):
        await ensure_user_profile_version_pg(test_db_pool)

    await _legacy_execute(
        "UPDATE users SET profile_version = updated_at WHERE id = $1",
        user_id,
    )
    assert await ensure_user_profile_version_pg(test_db_pool) is True


@pytest.mark.asyncio
async def test_postgres_readiness_rejects_updatable_view_alias_to_users(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_user_profile_version_pg,
    )

    view_name = f"user_alias_{uuid.uuid4().hex[:8]}"
    nested_view_name = f"nested_user_alias_{uuid.uuid4().hex[:8]}"
    async with _legacy_conn() as raw_conn:
        await raw_conn.execute(
            f"CREATE VIEW public.{view_name} AS "
            "SELECT id, email FROM public.users"
        )
        await raw_conn.execute(
            f"CREATE VIEW public.{nested_view_name} AS "
            f"SELECT id, email FROM public.{view_name}"
        )
    try:
        with pytest.raises(RuntimeError, match="indirect.*users write"):
            await ensure_user_profile_version_pg(test_db_pool)
    finally:
        async with _legacy_conn() as raw_conn:
            await raw_conn.execute(f"DROP VIEW IF EXISTS public.{nested_view_name}")
            await raw_conn.execute(f"DROP VIEW IF EXISTS public.{view_name}")


@pytest.mark.asyncio
async def test_postgres_readiness_rejects_inherited_users_descendant(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_user_profile_version_pg,
    )

    table_name = f"user_child_{uuid.uuid4().hex[:8]}"
    async with _legacy_conn() as raw_conn:
        await raw_conn.execute(
            f"CREATE TABLE public.{table_name} () INHERITS (public.users)"
        )
    try:
        with pytest.raises(RuntimeError, match="indirect.*users write"):
            await ensure_user_profile_version_pg(test_db_pool)
    finally:
        async with _legacy_conn() as raw_conn:
            await raw_conn.execute(f"DROP TABLE IF EXISTS public.{table_name}")


@pytest.mark.asyncio
async def test_postgres_readiness_serializes_concurrent_legacy_upgrades(
    test_db_pool,
) -> None:  # noqa: ANN001
    from tldw_Server_API.app.core.AuthNZ.postgres_profile_version_schema import (
        ensure_postgres_profile_version_on_connection,
    )

    await _reset_to_legacy_users_schema()

    async def _upgrade() -> None:
        async with test_db_pool.pool.acquire() as raw_conn:
            async with raw_conn.transaction():
                await ensure_postgres_profile_version_on_connection(raw_conn)

    await asyncio.gather(_upgrade(), _upgrade())

    assert (
        await test_db_pool.fetchval(
            "SELECT COUNT(*) FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'users' "
            "AND column_name = 'profile_version'"
        )
        == 1
    )
