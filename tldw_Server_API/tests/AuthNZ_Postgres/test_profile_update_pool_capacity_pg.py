"""Profile updates must fit within their existing PostgreSQL transaction slot."""

from __future__ import annotations

import asyncio
import uuid
from contextlib import AsyncExitStack

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileUpdateCommand
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileOutcome
from tldw_Server_API.tests.UserProfile.test_stage2_command_service import service

pytestmark = pytest.mark.postgres


async def _seed_user(test_db_pool, username: str, password_hash: str) -> int:
    seed = await asyncpg.connect(test_db_pool.settings.DATABASE_URL)
    try:
        return await seed.fetchval(
            """
            INSERT INTO users (uuid, username, email, password_hash, is_active)
            VALUES ($1, $2, $3, $4, TRUE)
            RETURNING id
            """,
            uuid.uuid4(),
            username,
            f"{username}@example.com",
            password_hash,
        )
    finally:
        await seed.close()


@pytest.mark.asyncio
async def test_profile_preference_update_completes_when_other_pool_slots_are_busy(
    test_db_pool,
) -> None:
    """Concurrent requests holding every other slot cannot block this write."""
    user_id = await _seed_user(test_db_pool, "profile-capacity", "unused-test-hash")
    key = "preferences.chat.default_character_id"
    async with AsyncExitStack() as slots:
        for _ in range(test_db_pool.pool.get_max_size() - 1):
            await slots.enter_async_context(test_db_pool.acquire())
        result = await asyncio.wait_for(
            service(test_db_pool).apply(
                ProfileUpdateCommand(
                    actor_user_id=user_id,
                    target_user_id=user_id,
                    updates=((key, "capacity-character"),),
                    roles=("user",),
                    dry_run=False,
                ),
            ),
            timeout=5,
        )
        assert result.outcome is ProfileOutcome.SUCCESS
        assert result.applied_keys == (key,)
        async with test_db_pool.acquire() as connection:
            saved = await connection.fetchval(
                "SELECT value_json FROM public.user_config_overrides WHERE user_id = $1 AND key = $2",
                user_id,
                key,
            )
            assert saved == '"capacity-character"'


@pytest.mark.asyncio
async def test_own_email_change_completes_when_other_pool_slots_are_busy(test_db_pool) -> None:
    """The password check and email write share the command's only pool slot."""
    user_id = await _seed_user(test_db_pool, "email-capacity", hash_password("Capacity-Pass-2026!"))
    async with AsyncExitStack() as slots:
        for _ in range(test_db_pool.pool.get_max_size() - 1):
            await slots.enter_async_context(test_db_pool.acquire())
        result = await asyncio.wait_for(
            service(test_db_pool).apply(
                ProfileUpdateCommand(
                    actor_user_id=user_id,
                    target_user_id=user_id,
                    updates=(("identity.email", "email-capacity-new@example.com"),),
                    roles=("user",),
                    dry_run=False,
                    current_password="Capacity-Pass-2026!",
                ),
            ),
            timeout=5,
        )
        assert result.outcome is ProfileOutcome.SUCCESS
        assert result.applied_keys == ("identity.email",)
        async with test_db_pool.acquire() as connection:
            row = await connection.fetchrow("SELECT email, previous_email FROM users WHERE id = $1", user_id)
            assert (row["email"], row["previous_email"]) == (
                "email-capacity-new@example.com",
                "email-capacity@example.com",
            )
