"""UsersDB.update_user must return the row written by its own transaction."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UserNotFoundError, UsersDB

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.mark.postgres
@pytest.mark.parametrize(
    ("capacity", "count"),
    [(2, 1), (1, 4), (2, 6)],
    ids=["committed-row", "one-connection", "concurrent-writers"],
)
async def test_postgres_update_returns_own_row_without_another_checkout(
    isolated_test_environment: tuple[object, str],
    capacity: int,
    count: int,
) -> None:
    """Exercise both stale reads with a spare checkout and starvation without one."""
    reader = await get_db_pool()
    # Production settings require at least five slots. Limit this test pool only,
    # keeping the fixture database and the real asyncpg transaction implementation.
    settings = reader.settings.model_copy(update={"DATABASE_POOL_MIN_SIZE": 1, "DATABASE_POOL_MAX_SIZE": capacity})
    writer = DatabasePool(settings)
    try:
        users = UsersDB(writer)
        await users.initialize()
        assert writer.pool is not None and writer.pool.get_max_size() == capacity  # nosec B101
        created = [
            await users.create_user(f"before_{index}", f"before_{index}@example.org", "unused")
            for index in range(count)
        ]

        async with asyncio.timeout(5):
            updated = await asyncio.gather(
                *(
                    users.update_user(
                        row["id"],
                        email=f"after_{index}@example.org",
                        role="admin",
                        is_active=False,
                    )
                    for index, row in enumerate(created)
                )
            )

        for index, (before, after) in enumerate(zip(created, updated, strict=True)):
            assert after["email"] == f"after_{index}@example.org"  # nosec B101
            assert after["role"] == "admin" and after["is_active"] is False  # nosec B101
            committed = await reader.fetchone("SELECT * FROM public.users WHERE id = ?", before["id"])
            assert after == committed  # nosec B101
        assert writer.pool.get_idle_size() == writer.pool.get_size()  # nosec B101
        with pytest.raises(UserNotFoundError):
            await users.update_user(-1, is_active=False)
    finally:
        await writer.close()


async def test_sqlite_update_preserves_public_boolean_fields_and_missing_user(tmp_path: Path) -> None:
    """SQLite integers normalize to the same flags as an independent public read."""
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}"))
    try:
        users = UsersDB(pool)
        created = await users.create_user("sqlite_reader", "before@example.org", "unused")
        updated = await users.update_user(
            created["id"],
            email="after@example.org",
            role="admin",
            is_active=False,
            is_superuser=True,
            email_verified=True,
            is_verified=True,
        )
        assert updated["email"] == "after@example.org" and updated["role"] == "admin"  # nosec B101
        assert updated["is_active"] is False and updated["is_superuser"] is True  # nosec B101
        assert updated["email_verified"] is True and updated["is_verified"] is True  # nosec B101
        assert updated == await users.get_user_by_id(created["id"])  # nosec B101
        with pytest.raises(UserNotFoundError):
            await users.update_user(-1, is_active=False)
    finally:
        await pool.close()
