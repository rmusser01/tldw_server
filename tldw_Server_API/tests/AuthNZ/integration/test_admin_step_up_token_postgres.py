"""TASK-15682 on PostgreSQL: the admin step-up token is used up, and only once.

The first three tests are the SQLite module's, imported below and run here through this module's
``two_user_client`` (the insert's statement and its answer differ per backend).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import SessionsCtx, bearer, login
from tldw_Server_API.tests.AuthNZ_SQLite.test_admin_step_up_token_sqlite import (  # noqa: F401 - collected here
    admin_client,
    test_step_up_token_is_used_up_under_a_request_transaction,
    test_step_up_token_is_used_up_under_a_service_transaction,
    test_step_up_token_is_used_up_without_a_transaction,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PASSWORD = "Kq7#vLm2$Zp9wRt"


@pytest.fixture
async def two_user_client(isolated_test_environment):
    """alice and bob, registered through the API on PostgreSQL."""
    client, _db_name = isolated_test_environment
    ids = {}
    for name in ("alice", "bob"):
        registered = client.post(
            "/api/v1/auth/register", json={"username": name, "email": f"{name}@example.com", "password": PASSWORD}
        )
        assert registered.status_code in (200, 201), registered.text
        ids[name] = client.get("/api/v1/users/me", headers=bearer(login(client, name, PASSWORD))).json()["id"]
    return SessionsCtx(client, ids["alice"], ids["bob"], PASSWORD)


async def test_step_up_token_cannot_be_used_twice_at_once_postgres(isolated_test_environment) -> None:
    """Two uses of one token at once: the second waits for the first's row and is refused once it commits."""
    pool = await get_db_pool()
    blacklist = get_token_blacklist()
    use = {
        "jti": "step-up-race",
        "expires_at": datetime.now(timezone.utc) + timedelta(minutes=5),
        "user_id": None,
        "token_type": "admin_reauth",
        "reason": "admin_reauth_used",
    }
    async with pool.acquire() as other:
        async with pool.transaction() as first:
            assert await blacklist.use_once(**use, conn=first) is True
            second = asyncio.create_task(blacklist.use_once(**use, conn=other))
            await _until_blocked(pool, other.get_server_pid())
        assert await asyncio.wait_for(second, timeout=10) is False


async def _until_blocked(pool, pid: int) -> None:
    """Return once backend ``pid`` waits on a lock another backend holds (polled on a connection of its own)."""
    for _ in range(200):  # 10 s
        if await pool.fetchval("SELECT cardinality(pg_blocking_pids($1)) > 0", pid):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the second use never waited for the first one's row")
