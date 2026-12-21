"""Password reset claims and history must commit or roll back together."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import auth_service
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.asyncio


async def test_history_write_failure_aborts_password_update():
    db = AsyncMock()
    db.execute.side_effect = [None, RuntimeError("history unavailable")]
    with pytest.raises(RuntimeError):
        await PasswordService().set_password(9, "mock hash", db, is_postgres=False)


@pytest.mark.parametrize("state", ["wrong_owner", "expired", "used", "valid"])
async def test_only_live_reset_owned_by_account_can_commit(tmp_path, state):
    settings = Settings(
        AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'reset.db'}", JWT_SECRET_KEY="x" * 32
    )
    pool = DatabasePool(settings)
    await pool.initialize()
    try:
        owner = await ensure_test_user(pool, "requester")
        target = await ensure_test_user(pool, "another") if state == "wrong_owner" else owner
        fixture_token_hash = uuid4().hex
        fixture_new_password_hash = uuid4().hex
        now = datetime.now(timezone.utc)
        async with pool.transaction() as conn:
            await auth_service.store_password_reset_token(
                conn,
                user_id=owner,
                token_hash=fixture_token_hash,
                ip_address="127.0.0.1",
                expires_at=now + timedelta(hours=-1 if state == "expired" else 1),
            )
            record_id, _ = await auth_service.fetch_password_reset_token_record(
                conn, user_id=owner, hash_candidates=[fixture_token_hash]
            )
            if state == "used":
                await conn.execute("UPDATE password_reset_tokens SET used_at = CURRENT_TIMESTAMP")

        async with pool.transaction() as conn:
            reset = auth_service.apply_password_reset(
                conn,
                user_id=target,
                new_password_hash=fixture_new_password_hash,
                token_record_id=record_id,
                now_utc=now,
            )
            if state == "valid":
                await reset
            else:
                with pytest.raises(auth_service.InvalidPasswordReset):
                    await reset
        count = await pool.fetchval("SELECT COUNT(*) FROM password_history WHERE user_id = ?", (target,))
        assert count == int(state == "valid")
        current = await pool.fetchval("SELECT password_hash FROM users WHERE id = ?", (target,))
        assert current == (fixture_new_password_hash if state == "valid" else "x")
    finally:
        await pool.close()
