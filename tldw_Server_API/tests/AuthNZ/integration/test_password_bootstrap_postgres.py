"""Exercise password tables without the AuthNZ fixture's substitute schema."""

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import reset_users_db
from tldw_Server_API.tests.AuthNZ.conftest import (
    _isolated_auth_test_client,
    _isolated_auth_test_database,
    _pg_test_dsn,
)
from tldw_Server_API.tests.AuthNZ_SQLite import _account_lock_fixtures
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import FIRST, OWNER_PASSWORD, SECOND
from tldw_Server_API.tests.AuthNZ_SQLite.test_password_reset_sqlite import FORGOT, RESET

lockable = _account_lock_fixtures.lockable
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

_EMAIL = "recovery@example.com"


async def _bootstrap(db_name, monkeypatch):
    """Run supported setup on a pristine database before opening the HTTP client."""
    for variable in ("DATABASE_URL", "TEST_DATABASE_URL"):
        monkeypatch.setenv(variable, _pg_test_dsn(db_name))
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()
    try:
        pool = await get_db_pool()
        assert await pool.fetchval("SELECT current_database()") == db_name
        assert await pool.fetchval("SELECT to_regclass('public.password_history')") is None
        assert await pool.fetchval("SELECT to_regclass('public.password_reset_tokens')") is None
        assert await setup_database()
        assert await pool.fetchval("SELECT count(*) FROM password_history") == 0
        assert await pool.fetchval("SELECT count(*) FROM password_reset_tokens") == 0
        return await create_authnz_test_user(
            pool,
            username="recovery",
            email=_EMAIL,
            password_hash=hash_password(OWNER_PASSWORD),
            is_verified=True,
        )
    finally:
        await reset_users_db()
        await reset_db_pool()
        reset_settings()


async def _verify_upgrades(user_id: int) -> None:
    """Re-run setup while the changed password and its reset link are live."""
    pool = await get_db_pool()
    query = (
        "SELECT h.password_hash, h.created_at, t.token_hash, t.expires_at, t.used_at "
        "FROM password_history h JOIN password_reset_tokens t USING (user_id) "
        "WHERE h.user_id = $1"
    )
    before = await pool.fetch(query, user_id)
    assert len(before) == 1 and before[0]["used_at"] is None
    for _ in range(2):
        assert await setup_database()
        assert await pool.fetch(query, user_id) == before
    indexes = await pool.fetch(
        "SELECT indexname FROM pg_indexes WHERE schemaname = 'public' "
        "AND tablename IN ('password_history', 'password_reset_tokens')"
    )
    assert {"idx_password_history_user_created_at", "idx_reset_tokens_user"} <= {row["indexname"] for row in indexes}
    assert (
        await pool.fetchval(
            "SELECT count(DISTINCT conrelid) FROM pg_constraint WHERE contype = 'f' "
            "AND confrelid = 'users'::regclass AND confdeltype = 'c' "
            "AND conrelid IN ('password_history'::regclass, 'password_reset_tokens'::regclass)"
        )
        == 2
    )
    with pytest.raises(asyncpg.UniqueViolationError):
        await pool.execute(
            "INSERT INTO password_reset_tokens (user_id, token_hash, expires_at) "
            "SELECT user_id, token_hash, expires_at FROM password_reset_tokens WHERE user_id = $1",
            user_id,
        )


async def test_password_change_and_recovery_across_upgrades(monkeypatch, tmp_path, lockable):
    async with _isolated_auth_test_database() as db_name:
        user_id = await _bootstrap(db_name, monkeypatch)
        async with _isolated_auth_test_client(monkeypatch, tmp_path, db_name) as client:
            tokens = login(client, "recovery", OWNER_PASSWORD)
            changed = client.post(
                "/api/v1/users/change-password",
                json={"current_password": OWNER_PASSWORD, "new_password": FIRST},
                headers=bearer(tokens),
            )
            assert changed.status_code == 200
            assert login(client, "recovery", FIRST)["access_token"]
            assert client.post(FORGOT, json={"email": _EMAIL}).status_code == 200
            token = _account_lock_fixtures.unlock_token_from(lockable, _EMAIL)
            client.portal.call(_verify_upgrades, user_id)
            body = {"token": token, "new_password": SECOND}
            assert client.post(RESET, json=body).status_code == 200
            assert client.post(RESET, json=body).status_code == 400
            assert login(client, "recovery", SECOND)["access_token"]


async def _expire_link(user_id: int) -> None:
    pool = await get_db_pool()
    await pool.execute("UPDATE password_reset_tokens SET expires_at = CURRENT_TIMESTAMP WHERE user_id = $1", user_id)


async def test_stored_expiry_refuses_a_still_signed_link(monkeypatch, tmp_path, lockable):
    async with _isolated_auth_test_database() as db_name:
        user_id = await _bootstrap(db_name, monkeypatch)
        async with _isolated_auth_test_client(monkeypatch, tmp_path, db_name) as client:
            assert client.post(FORGOT, json={"email": _EMAIL}).status_code == 200
            token = _account_lock_fixtures.unlock_token_from(lockable, _EMAIL)
            client.portal.call(_expire_link, user_id)
            result = client.post(RESET, json={"token": token, "new_password": SECOND})
            assert result.status_code == 400
            assert result.json()["detail"] == "Invalid or expired reset token"
            assert login(client, "recovery", OWNER_PASSWORD)["access_token"]
