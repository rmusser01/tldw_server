"""Persist the part of the AuthNZ storage counter attributable to active MediaFiles."""

from typing import Any

from tldw_Server_API.app.core.AuthNZ.exceptions import UserNotFoundError


async def ensure_media_original_usage(conn: Any, *, postgres: bool) -> None:
    """Upgrade pre-accounting accounts under the existing bootstrap serialization."""
    if postgres:
        if not await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' "
            "AND table_name = 'users' AND column_name = 'retained_media_bytes')"
        ):
            await conn.execute(
                "ALTER TABLE public.users ADD COLUMN IF NOT EXISTS retained_media_bytes BIGINT NOT NULL DEFAULT 0"
            )
    else:
        cursor = await conn.execute("SELECT name FROM pragma_table_info('users')")
        columns = {row[0] for row in await cursor.fetchall()}
        if columns and "retained_media_bytes" not in columns:
            await conn.execute("ALTER TABLE users ADD COLUMN retained_media_bytes INTEGER NOT NULL DEFAULT 0")


async def original_usage(pool: Any, user_id: int) -> tuple[int, int]:
    """Read the complete legacy charge and its retained original component in bytes."""
    row = await pool.fetchone(
        "SELECT storage_used_mb, retained_media_bytes FROM users WHERE id = ?", user_id,
    )
    if row is None:
        raise UserNotFoundError(str(user_id))
    return round(float(row["storage_used_mb"] or 0) * 1048576), int(row["retained_media_bytes"])


async def set_original_usage(pool: Any, user_id: int, *, total_bytes: int, original_bytes: int) -> None:
    """Write the reconciled counter and component with one profile-version update."""
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway

    postgres = pool.pool is not None
    gateway = VersionedUserWriteGateway("postgres" if postgres else "sqlite")
    async with pool.acquire() as conn:
        await gateway.execute_update(
            conn,
            user_id=user_id,
            profile_visible_fields=("storage_used_mb",),
            statement=(
                "UPDATE users SET storage_used_mb = $1, retained_media_bytes = $2 WHERE id = $3"
                if postgres else
                "UPDATE users SET storage_used_mb = ?, retained_media_bytes = ? WHERE id = ?"
            ),
            parameters=(total_bytes / 1048576, original_bytes, user_id),
        )
