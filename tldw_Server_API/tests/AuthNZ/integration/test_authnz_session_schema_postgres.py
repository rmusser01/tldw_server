"""Verify production PostgreSQL bootstrap creates and upgrades session activity storage."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.integration


async def _seed_user(connection: asyncpg.Connection, username: str) -> int:
    """Insert a user for session schema checks in the fixture's isolated database."""
    return int(
        await connection.fetchval(
            """
            INSERT INTO users (uuid, username, email, password_hash)
            VALUES ($1, $2, $3, 'hash')
            RETURNING id
            """,
            uuid.uuid4(),
            username,
            f"{username}@example.test",
        )
    )


@pytest.mark.asyncio
async def test_postgres_production_bootstrap_creates_usable_session_activity_schema(
    isolated_test_environment: tuple[TestClient, str],
) -> None:
    """Fresh session tables support activity reads, touches, and token refreshes."""
    _client, _db_name = isolated_test_environment

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_authnz_core_tables_pg,
    )
    from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo

    pool = await get_db_pool()
    connection = await asyncpg.connect(pool.settings.DATABASE_URL)
    try:
        await connection.execute("DROP TABLE sessions")
    finally:
        await connection.close()

    assert await ensure_authnz_core_tables_pg(pool) is True

    connection = await asyncpg.connect(pool.settings.DATABASE_URL)
    try:
        user_id = await _seed_user(connection, "session-bootstrap-user")
        column = await connection.fetchrow(
            """
            SELECT data_type, column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'sessions'
              AND column_name = 'last_activity'
            """
        )
    finally:
        await connection.close()

    assert column is not None
    assert column["data_type"] == "timestamp without time zone"
    assert column["column_default"] is not None

    repo = AuthnzSessionsRepo(pool)
    now = datetime.now(timezone.utc)
    session_id = await repo.create_session_record(
        user_id=user_id,
        token_hash="bootstrap-access",
        refresh_token_hash="bootstrap-refresh",
        encrypted_token="encrypted-access",
        encrypted_refresh="encrypted-refresh",
        expires_at=now + timedelta(hours=1),
        refresh_expires_at=now + timedelta(days=1),
        ip_address="127.0.0.1",
        user_agent="pytest",
        device_id="bootstrap-device",
        access_jti="bootstrap-access-jti",
        refresh_jti="bootstrap-refresh-jti",
    )

    sessions = await repo.get_active_sessions_for_user(user_id)
    assert [session["id"] for session in sessions] == [session_id]
    assert sessions[0]["last_activity"] is not None

    connection = await asyncpg.connect(pool.settings.DATABASE_URL)
    try:
        old_activity = datetime(2000, 1, 1)
        await connection.execute(
            "UPDATE sessions SET last_activity = $1 WHERE id = $2",
            old_activity,
            session_id,
        )
    finally:
        await connection.close()

    await repo.update_last_activity(session_id)
    touched_activity = await pool.fetchval(
        "SELECT last_activity FROM sessions WHERE id = ?",
        session_id,
    )
    assert touched_activity > old_activity

    refreshed = await repo.update_session_tokens_for_refresh(
        session_id=session_id,
        expected_access_hash="bootstrap-access",
        expected_refresh_hash="bootstrap-refresh",
        new_access_hash="bootstrap-access-new",
        access_jti="bootstrap-access-jti-new",
        expires_at=now + timedelta(hours=2),
        encrypted_access_token="encrypted-access-new",
        refresh_hash_update="bootstrap-refresh-new",
        refresh_jti="bootstrap-refresh-jti-new",
        refresh_expires_at=now + timedelta(days=2),
        encrypted_refresh_token="encrypted-refresh-new",
    )
    assert refreshed is True
    assert (
        await pool.fetchval(
            "SELECT last_activity FROM sessions WHERE id = ?",
            session_id,
        )
        >= touched_activity
    )

    original = "bootstrap-access-new"
    normalized = f"normalized-{original}"
    assert await repo.normalize_session_token_hash(
        session_id=session_id,
        expected_token_hash=original,
        new_token_hash=normalized,
    )
    assert not await repo.normalize_session_token_hash(
        session_id=session_id,
        expected_token_hash=original,
        new_token_hash=original,
    )
    assert (
        await pool.fetchval("SELECT token_hash FROM sessions WHERE id = ?", session_id)
        == normalized
    )


@pytest.mark.asyncio
async def test_postgres_production_bootstrap_backfills_legacy_session_rows_idempotently(
    isolated_test_environment: tuple[TestClient, str],
) -> None:
    """Repeated bootstrap backfills missing activity without replacing existing values."""
    _client, _db_name = isolated_test_environment

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_authnz_core_tables_pg,
    )

    pool = await get_db_pool()
    connection = await asyncpg.connect(pool.settings.DATABASE_URL)
    try:
        await connection.execute("DROP TABLE sessions")
        await connection.execute(
            """
            CREATE TABLE sessions (
                id SERIAL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash VARCHAR(64) NOT NULL,
                expires_at TIMESTAMP NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        user_id = await _seed_user(connection, "session-upgrade-user")
        session_id = int(
            await connection.fetchval(
                """
                INSERT INTO sessions (user_id, token_hash, expires_at, created_at)
                VALUES ($1, 'legacy-access', '2030-01-01 00:00:00',
                        '2025-02-03 04:05:06')
                RETURNING id
                """,
                user_id,
            )
        )
    finally:
        await connection.close()

    assert await ensure_authnz_core_tables_pg(pool) is True

    connection = await asyncpg.connect(pool.settings.DATABASE_URL)
    try:
        backfilled = await connection.fetchval(
            "SELECT last_activity FROM sessions WHERE id = $1",
            session_id,
        )
        preserved = datetime(2025, 6, 7, 8, 9, 10)
        await connection.execute(
            "UPDATE sessions SET last_activity = $1 WHERE id = $2",
            preserved,
            session_id,
        )
    finally:
        await connection.close()

    assert backfilled == datetime(2025, 2, 3, 4, 5, 6)
    assert await ensure_authnz_core_tables_pg(pool) is True
    assert (
        await pool.fetchval(
            "SELECT last_activity FROM sessions WHERE id = ?",
            session_id,
        )
        == preserved
    )


@pytest.mark.asyncio
async def test_postgres_auth_times_use_utc_with_a_non_utc_database_default(
    pg_temp_db: dict[str, object],
) -> None:
    """PostgreSQL defaults and expiry checks must share the stored UTC convention."""
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
    from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
    from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    dsn = str(pg_temp_db["dsn"])
    setup = await asyncpg.connect(dsn)
    try:
        name = await setup.fetchval("SELECT quote_ident(current_database())")
        await setup.execute(f"ALTER DATABASE {name} SET TimeZone = 'Pacific/Kiritimati'")
    finally:
        await setup.close()
    control = await asyncpg.connect(dsn)
    try:
        assert await control.fetchval("SHOW TimeZone") == "Pacific/Kiritimati"  # nosec B101
    finally:
        await control.close()

    pool = DatabasePool(Settings(
        _env_file=None,
        AUTH_MODE="multi_user",
        DATABASE_URL=dsn,
        JWT_SECRET_KEY=uuid.uuid4().hex + uuid.uuid4().hex,
    ))
    try:
        await pool.initialize()
        assert await ensure_authnz_core_tables_pg(pool)  # nosec B101
        user_id = await ensure_test_user(pool, "utc-timestamp-test")
        # Compare database-generated timestamps against the same clock.
        utc_clock = "SELECT clock_timestamp() AT TIME ZONE 'UTC'"
        started_at = await pool.fetchval(utc_clock)
        expires_at = started_at.replace(tzinfo=timezone.utc) + timedelta(minutes=30)
        offset_expiry = expires_at.astimezone(timezone(timedelta(hours=4)))
        fixture_ciphertext = "fixture-value"
        sessions = AuthnzSessionsRepo(pool)
        session_id = await sessions.create_session_record(
            user_id=user_id,
            token_hash=uuid.uuid4().hex,
            refresh_token_hash=uuid.uuid4().hex,
            encrypted_token=fixture_ciphertext,
            encrypted_refresh=fixture_ciphertext,
            expires_at=offset_expiry,
            refresh_expires_at=offset_expiry,
            ip_address="127.0.0.1",
            user_agent="pytest",
            device_id="timezone-test",
            access_jti=None,
            refresh_jti=None,
        )
        await sessions.update_last_activity(session_id)

        keys = AuthnzApiKeysRepo(pool)
        await keys.ensure_tables()
        key_id = await keys.create_api_key_row(
            user_id=user_id,
            key_hash="timestamp-test-stored-hash",
            key_identifier=None,
            key_prefix="fixture",
            name="clock regression",
            description=None,
            scope="read",
            expires_at=offset_expiry,
            rate_limit=None,
            allowed_ips=None,
            metadata=None,
        )
        api_key = await keys.fetch_key_for_user(key_id, user_id)
        current_sessions = await sessions.get_active_sessions_for_user(user_id)
        timeline = (started_at, await pool.fetchval(utc_clock))

        assert api_key is not None  # nosec B101
        assert timeline[0] <= api_key["created_at"] <= timeline[1]  # nosec B101
        assert api_key["expires_at"] == expires_at.replace(tzinfo=None)  # nosec B101
        assert [row["id"] for row in current_sessions] == [session_id]  # nosec B101
        assert timeline[0] <= current_sessions[0]["created_at"] <= timeline[1]  # nosec B101
        assert timeline[0] <= current_sessions[0]["last_activity"] <= timeline[1]  # nosec B101
        assert current_sessions[0]["expires_at"] == expires_at.replace(tzinfo=None)  # nosec B101
        timezone_query = "SELECT current_setting('TimeZone')"
        assert await pool.fetchval(timezone_query) == "UTC"  # nosec B101
        async with pool.acquire_openai_credential_lock_connection() as connection:
            assert await connection.fetchval(timezone_query) == "UTC"  # nosec B101

        inspection_pool = DatabasePool(pool.settings)
        try:
            await inspection_pool.initialize(read_only=True)
            assert await inspection_pool.fetchval(timezone_query) == "UTC"  # nosec B101
            assert await inspection_pool.fetchval("SELECT current_setting('transaction_read_only')") == "on"  # nosec B101
        finally:
            await inspection_pool.close()
    finally:
        await pool.close()
