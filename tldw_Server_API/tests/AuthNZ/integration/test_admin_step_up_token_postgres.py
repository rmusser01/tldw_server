"""TASK-15682 on PostgreSQL: the admin step-up token is used up, and only once. TASK-16076: two
administrators acting on each other at the same moment do not deadlock.

The service and HTTP tests are the SQLite module's, imported below and run here through this module's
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
    test_step_up_authorizes_one_action_across_workers,
    test_step_up_denies_action_without_live_recorded_approval,
    test_step_up_token_is_used_up_in_the_unlock_step_up_transaction,
    test_step_up_token_is_used_up_under_a_request_transaction,
    test_step_up_token_is_used_up_under_a_service_transaction,
    test_wrong_step_up_passwords_are_counted_on_every_route_and_shared,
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


_TEMPORARY = "Tmp-Str0ng-Pass!2026"
# route -> (method, path suffix under /api/v1/admin/users/{other}, body extras, stored check SQL, expected)
_ADMIN_MEMBERSHIPS = (
    "SELECT count(*) FROM user_roles ur JOIN roles r ON r.id = ur.role_id WHERE ur.user_id = $1 AND r.name = 'admin'"
)
_MUTUAL = {
    # users.role is already "user" at registration; the write replaces the membership, so the admin one is what goes
    "role": ("PUT", "", {"role": "user"}, _ADMIN_MEMBERSHIPS, 0),
    "reset-password": (
        "POST", "/reset-password", {"temporary_password": _TEMPORARY}, "SELECT password_hash FROM users WHERE id = $1", None
    ),
    "mfa-require": (
        "POST", "/mfa/require", {"require_mfa": True}, "SELECT metadata->>'require_mfa' FROM users WHERE id = $1", "true"
    ),
    "deactivate": ("DELETE", "", {}, "SELECT is_active FROM users WHERE id = $1", False),
}


async def _until_both_wait_on_a_row_lock(watcher, blocker_pid: int) -> None:
    """Wait until two other sessions wait on a row lock held by someone else.

    ``test_account_lock_postgres._until_blocked_by`` is not reused: it matches only ``FOR NO KEY UPDATE``, so on
    dev (``FOR UPDATE``) it never fires, and that module imports this one (circular import).
    """
    for _ in range(200):  # 10 s
        if await watcher.fetchval(
            "SELECT count(*) >= 2 FROM pg_stat_activity WHERE datname = current_database() AND pid <> $1 "
            "AND cardinality(pg_blocking_pids(pid)) > 0 AND query ~ 'FOR (NO KEY )?UPDATE'",
            blocker_pid,
        ):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the two requests never both waited on their target's row")


@pytest.mark.parametrize("route", sorted(_MUTUAL))
async def test_admins_acting_on_each_other_at_once_both_succeed_pg(
    two_user_client, isolated_test_environment, route
) -> None:
    """Two administrators act on each other's accounts at once: both succeed (TASK-16076)."""
    import asyncpg

    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    ctx = two_user_client
    client, db_name = isolated_test_environment
    method, suffix, extra, check_sql, expected = _MUTUAL[route]
    ids = {"alice": ctx.alice_id, "bob": ctx.bob_id}
    repo = AuthnzUsersRepo(await get_db_pool())
    for uid in ids.values():
        await repo.assign_role_if_missing(user_id=uid, role_name="admin")
    pool = await get_db_pool()
    assert [await pool.fetchval(_ADMIN_MEMBERSHIPS, uid) for uid in ids.values()] == [1, 1]
    calls = []
    for name, other in (("bob", "alice"), ("alice", "bob")):
        body = {
            "reason": "owner called support",
            "admin_reauth_token": get_jwt_service().create_admin_reauth_token(
                email=f"{name}@example.com", user_id=ids[name]
            ),
            **extra,
        }
        calls.append((f"/api/v1/admin/users/{ids[other]}{suffix}", body, bearer(login(client, name, PASSWORD))))

    pg = get_pg_env()
    dsn = {"host": pg.host, "port": int(pg.port), "user": pg.user, "password": pg.password, "database": db_name}
    blocker, watcher = await asyncpg.connect(**dsn), await asyncpg.connect(**dsn)
    tasks = []
    try:
        tx = blocker.transaction()
        await tx.start()
        await blocker.execute(
            "SELECT 1 FROM users WHERE id = ANY($1::bigint[]) FOR NO KEY UPDATE", list(ids.values())
        )
        tasks = [
            asyncio.create_task(asyncio.to_thread(client.request, method, url, json=body, headers=headers))
            for url, body, headers in calls
        ]
        await _until_both_wait_on_a_row_lock(watcher, blocker.get_server_pid())
        await tx.commit()
    finally:
        await blocker.close()
        await watcher.close()
        pending: set = set()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=30)
    assert not pending, f"{method} {suffix or '/'} (route {route}) still hanging after 30 s: the two administrators deadlocked"
    responses = [task.result() for task in tasks]
    pool = await get_db_pool()
    stored = [await pool.fetchval(check_sql, uid) for uid in ids.values()]

    assert sorted(r.status_code for r in responses) == [200, 200], [r.text for r in responses]
    if route == "reset-password":
        assert all(PasswordService().verify_password(_TEMPORARY, h)[0] for h in stored)
    else:
        assert stored == [expected, expected]
