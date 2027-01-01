"""The admin step-up token is used up, whatever holds the write lock when it is recorded (TASK-15682)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.AuthNZ.account_lock import set_lock
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.password_service import verify_password
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.token_blacklist import TokenBlacklist, get_token_blacklist, reset_token_blacklist
from tldw_Server_API.app.services import admin_guardrails_service as guard
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import api_key_for, bearer, login

pytestmark = pytest.mark.asyncio

STEP_UP_TYPE = "admin_reauth"
REASON = "owner called support"
REFUSED = (403, {"detail": "Admin reauthentication failed"})
WRONG = "Wrong-Pass-2026!"
LIMITED = (429, {"detail": "Too many wrong passwords. Try again later."})
TEMPORARY = "Tmp-Str0ng-Pass!2026"


@pytest.fixture
async def admin_client(two_user_client):
    """``two_user_client`` with bob holding the ``admin`` role."""
    await AuthnzUsersRepo(await get_db_pool()).assign_role_if_missing(user_id=two_user_client.bob_id, role_name="admin")
    return two_user_client


def _token(ctx) -> str:
    return get_jwt_service().create_admin_reauth_token(email="bob@example.com", user_id=ctx.bob_id)


async def _used_tokens() -> list[tuple]:
    rows = await (await get_db_pool()).fetchall(
        "SELECT reason, revoked_by FROM token_blacklist WHERE token_type = 'admin_reauth'"
    )
    return [(row["reason"], row["revoked_by"]) for row in rows]


def _as_another_worker() -> None:
    """Another worker, or this one after a restart, has no in-process record of the used token."""
    get_token_blacklist()._local_cache.clear()


async def _use_then_replay(ctx, headers: dict, path: str, body: dict, *, before_replay=None) -> tuple:
    """Call a privileged route with a step-up token, then again with the same token; return both answers."""
    payload = {"reason": REASON, "admin_reauth_token": _token(ctx), **body}
    first = ctx.client.post(path, json=payload, headers=headers)
    used = await _used_tokens()
    _as_another_worker()
    if before_replay is not None:
        await before_replay()
    replay = ctx.client.post(path, json=payload, headers=headers)
    return first, used, (replay.status_code, replay.json())


async def test_step_up_token_is_used_up_under_a_request_transaction(admin_client) -> None:
    """``mfa/require`` holds the request transaction while the step-up records the token."""
    ctx = admin_client
    admin = bearer(login(ctx.client, "bob", ctx.password))
    first, used, replay = await _use_then_replay(
        ctx, admin, f"/api/v1/admin/users/{ctx.alice_id}/mfa/require", {"require_mfa": True}
    )
    assert first.status_code == 200, first.text
    assert used == [("admin_reauth_used", ctx.bob_id)]
    assert replay == REFUSED


async def test_step_up_token_is_used_up_under_a_service_transaction(admin_client) -> None:
    """``sessions/revoke-all`` takes the pool; its service opens the transaction around the step-up."""
    ctx = admin_client
    admin = bearer(login(ctx.client, "bob", ctx.password))
    first, used, replay = await _use_then_replay(
        ctx, admin, f"/api/v1/admin/users/{ctx.alice_id}/sessions/revoke-all", {}
    )
    assert first.status_code == 200, first.text
    assert used == [("admin_reauth_used", ctx.bob_id)]
    assert replay == REFUSED


async def test_step_up_token_is_used_up_in_the_unlock_step_up_transaction(admin_client) -> None:
    """``security-unlock`` runs the step-up in its own short transaction, committed before ``clear_lock``: the record
    must still be stored."""
    ctx = admin_client
    admin = bearer(login(ctx.client, "bob", ctx.password))
    await set_lock(ctx.alice_id)

    async def lock_again() -> None:
        await set_lock(ctx.alice_id)

    first, used, replay = await _use_then_replay(
        ctx, admin, f"/api/v1/admin/users/{ctx.alice_id}/security-unlock", {}, before_replay=lock_again
    )
    assert first.status_code == 200, first.text
    assert used == [("admin_reauth_used", ctx.bob_id)]
    assert replay == REFUSED


async def test_a_second_use_of_one_token_is_told_apart_by_the_insert(two_user_client) -> None:
    """Two uses at once both pass the blacklist lookup; the insert itself (INSERT OR IGNORE) refuses the second."""
    ctx = two_user_client
    pool = await get_db_pool()
    use = {
        "jti": "step-up-twice",
        "expires_at": datetime.now(timezone.utc) + timedelta(minutes=5),
        "user_id": ctx.bob_id,
        "token_type": "admin_reauth",
        "reason": "admin_reauth_used",
    }
    results = []
    for _ in range(2):
        async with pool.transaction() as conn:
            results.append(await get_token_blacklist().use_once(**use, conn=conn))
    assert results == [True, False]


async def test_step_up_token_works_as_the_first_blacklist_use_of_the_process(admin_client) -> None:
    """An API key needs no blacklist check, so the step-up is the first thing to set the blacklist up."""
    ctx = admin_client
    key = api_key_for(ctx.client, login(ctx.client, "bob", ctx.password))
    await reset_token_blacklist()
    first = ctx.client.post(
        f"/api/v1/admin/users/{ctx.alice_id}/mfa/require",
        json={"reason": REASON, "admin_reauth_token": _token(ctx), "require_mfa": True},
        headers={"X-API-KEY": key},
    )
    assert first.status_code == 200, first.text
    assert await _used_tokens() == [("admin_reauth_used", ctx.bob_id)]


async def test_wrong_step_up_passwords_are_counted_on_every_route_and_shared(admin_client) -> None:
    """Five wrong step-up passwords, on each kind of connection the step-up runs on, stop the password check for
    15 minutes on every privileged route and on change-password, also for the right password; a right one counts
    nothing, and the mailed step-up token still works (TASK-16022)."""
    ctx = admin_client
    admin = bearer(login(ctx.client, "bob", ctx.password))
    alice = f"/api/v1/admin/users/{ctx.alice_id}"

    def step_up(method: str, path: str, password: str, **body):
        payload = {"reason": REASON, "admin_password": password, **body}
        return ctx.client.request(method, path, json=payload, headers=admin)

    wrong_before = [
        step_up("PUT", alice, WRONG, role="user"),  # request transaction
        step_up("POST", f"{alice}/reset-password", WRONG, temporary_password=TEMPORARY),  # request transaction
    ]
    right_between = step_up("POST", f"{alice}/mfa/require", ctx.password, require_mfa=True)
    wrong_after = [
        step_up("POST", f"{alice}/mfa/require", WRONG, require_mfa=True),  # request transaction
        step_up("DELETE", alice, WRONG),  # the deactivation's transaction
        step_up("POST", f"{alice}/security-unlock", WRONG),  # step_up_transaction
    ]
    limited = [
        step_up("POST", f"{alice}/sessions/revoke-all", WRONG),
        ctx.client.post(
            "/api/v1/users/change-password",
            json={"current_password": ctx.password, "new_password": "N3w-Harbor-Quartz!"},
            headers=admin,
        ),
        step_up("POST", f"{alice}/mfa/require", ctx.password, require_mfa=True),
    ]
    token = ctx.client.post(
        f"{alice}/mfa/require",
        json={"reason": REASON, "admin_reauth_token": _token(ctx), "require_mfa": True},
        headers=admin,
    )

    assert right_between.status_code == 200, right_between.text
    assert [(r.status_code, r.json()) for r in wrong_before + wrong_after] == [REFUSED] * 5
    assert [(r.status_code, r.json()) for r in limited] == [LIMITED] * 3
    assert all(1 <= int(r.headers["Retry-After"]) <= 900 for r in limited)
    assert token.status_code == 200, token.text
    # A refusal commits on these routes, so a write made before the step-up would survive it (TASK-16022).
    row = await (await get_db_pool()).fetchone("SELECT is_active, password_hash FROM users WHERE id = ?", ctx.alice_id)
    assert row["is_active"], "the refused DELETE deactivated alice"
    assert verify_password(ctx.password, row["password_hash"])[0], "the refused reset-password changed her password"


async def _attempt_step_up(pool, actor_id: int, token: str, action: Mock) -> int:
    """Run the protected action only after the service grants approval."""
    principal = AuthPrincipal(kind="user", user_id=actor_id, subject=f"user:{actor_id}", is_admin=True)
    async with pool.acquire() as conn:
        try:
            await guard.verify_privileged_action(
                principal, conn, Mock(), reason=REASON, admin_password=None, admin_reauth_token=token
            )
        except HTTPException as exc:
            return exc.status_code
        action()
        return 200


async def test_step_up_authorizes_one_action_across_workers(admin_client, monkeypatch) -> None:
    """Both workers finish verification before either sees the other's database write."""
    pool = await get_db_pool()
    actor_id = admin_client.bob_id
    workers = [TokenBlacklist(pool), TokenBlacklist(pool)]
    for worker in workers:
        await worker.initialize()
    rendezvous = asyncio.Barrier(2)
    token = _token(admin_client)
    jwt = get_jwt_service()
    claims = await jwt.verify_token_async(token, token_type=STEP_UP_TYPE)

    async def verify(token: str, token_type: str) -> dict:
        payload = await jwt.verify_token_async(token, token_type=token_type)
        await asyncio.wait_for(rendezvous.wait(), timeout=10)
        return payload

    monkeypatch.setattr(guard, "get_jwt_service", lambda: Mock(verify_token_async=verify))
    monkeypatch.setattr(guard, "get_token_blacklist", iter(workers).__next__)
    action = Mock()
    outcomes = await asyncio.gather(*(_attempt_step_up(pool, actor_id, token, action) for _ in workers))
    assert sorted(outcomes) == [200, 403]
    action.assert_called_once_with()
    assert await _used_tokens() == [("admin_reauth_used", actor_id)]
    assert await TokenBlacklist(pool).is_blacklisted(claims["jti"])


@pytest.mark.parametrize("failure", ["expired", "expires_during_write", "write_failed"])
async def test_step_up_denies_action_without_live_recorded_approval(admin_client, monkeypatch, failure) -> None:
    """Simulate expiry before or during the write and loss of the persistence layer."""
    pool = await get_db_pool()
    actor_id = admin_client.bob_id
    token = _token(admin_client)
    payload = await get_jwt_service().verify_token_async(token, token_type=STEP_UP_TYPE)
    expiry = datetime.fromtimestamp(payload["exp"], tz=timezone.utc)
    clock = Mock(wraps=datetime)
    clock.now.return_value = expiry if failure == "expired" else expiry - timedelta(seconds=1)
    monkeypatch.setattr(guard, "datetime", clock)
    insert = AuthnzTokenBlacklistRepo.insert_blacklisted_token

    async def record(repo, **kwargs) -> bool:
        if failure == "write_failed":
            raise DatabaseError("write unavailable")
        inserted = await insert(repo, **kwargs)
        clock.now.return_value = expiry
        return inserted

    monkeypatch.setattr(AuthnzTokenBlacklistRepo, "insert_blacklisted_token", record)
    action = Mock()
    assert await _attempt_step_up(pool, actor_id, token, action) == 403
    action.assert_not_called()
    if failure != "expired":
        assert await get_token_blacklist().is_blacklisted(payload["jti"])
    expected = [("admin_reauth_used", actor_id)] if failure == "expires_during_write" else []
    assert await _used_tokens() == expected
