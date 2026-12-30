"""Per-user limits on wrong current passwords and on self-service email changes (TASK-15641)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pyotp
import pytest

from tldw_Server_API.app.core.AuthNZ import account_lock, identity_write_limits
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login, turn_mfa_on

pytestmark = pytest.mark.asyncio

WRONG = "Wrong-Pass-2026!"
NEW_PASSWORD = "N3w-Harbor-Quartz!"
TOO_MANY_PASSWORDS = "Too many wrong passwords. Try again later."
WRONG_PASSWORD_ANSWER = (401, {"detail": "Current password is incorrect"})
IN_USE = "This address is already used by another account."


def _change_password(ctx, headers: dict, current: str):
    return ctx.client.post(
        "/api/v1/users/change-password",
        json={"current_password": current, "new_password": NEW_PASSWORD},
        headers=headers,
    )


def _put_email(ctx, headers: dict, email: str, password: str | None):
    body = {"email": email, **({"current_password": password} if password else {})}
    return ctx.client.put("/api/v1/users/me", json=body, headers=headers)


def _patch_email(ctx, headers: dict, email: str, password: str | None, *, version: str = "v1"):
    body = {
        "updates": [{"key": "identity.email", "value": email}],
        **({"current_password": password} if password else {}),
    }
    return ctx.client.patch(f"/api/{version}/users/me/profile", json=body, headers=headers)


def _answer(response) -> tuple:
    return response.status_code, response.json()


def _wait(response) -> int:
    """The seconds a refusal tells the client to wait; 0 when it names none."""
    return int(response.headers.get("Retry-After", 0))


async def _age(user_id: int, kind: str, *, hours: int) -> None:
    """Move the user's count and its wait ``hours`` into the past, as the passage of time would."""
    past = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    key = (past, f"user:{user_id}", kind)
    with sqlite3.connect((await get_db_pool()).db_path) as conn:
        conn.execute("UPDATE failed_attempts SET window_start = ? WHERE identifier = ? AND attempt_type = ?", key)
        conn.execute("UPDATE account_lockouts SET locked_until = ? WHERE identifier = ? AND attempt_type = ?", key)


def _stored_email(ctx, headers: dict) -> str:
    """The address the server holds, read through the API so the test also runs on PostgreSQL."""
    return ctx.client.get("/api/v1/users/me", headers=headers).json()["email"]


async def test_sixth_wrong_password_on_change_password_is_refused(two_user_client):
    """Five wrong passwords are answered as before; then the check is refused, also for the right password."""
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    wrong = [_change_password(ctx, alice, WRONG) for _ in range(5)]
    sixth = _change_password(ctx, alice, WRONG)
    right = _change_password(ctx, alice, ctx.password)
    assert [_answer(response) for response in wrong] == [WRONG_PASSWORD_ANSWER] * 5
    assert [_answer(response) for response in (sixth, right)] == [(429, {"detail": TOO_MANY_PASSWORDS})] * 2
    assert all(1 <= _wait(response) <= 900 for response in (sixth, right))


async def test_wrong_passwords_count_across_the_profile_routes_and_change_password(two_user_client):
    """One count for the user, whichever route checked the password."""
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    put = _put_email(ctx, alice, "new@example.com", WRONG)
    v1 = [_patch_email(ctx, alice, "new@example.com", WRONG) for _ in range(2)]
    v2 = _patch_email(ctx, alice, "new@example.com", WRONG, version="v2")
    change = _change_password(ctx, alice, WRONG)
    limited_v2 = _patch_email(ctx, alice, "new@example.com", WRONG, version="v2")
    limited_put = _put_email(ctx, alice, "new@example.com", ctx.password)
    counted = [(r.status_code, r.json()["error_code"]) for r in (put, *v1)]
    assert counted == [(403, "current_password_invalid")] * 3
    assert (v2.status_code, v2.json()["detail"]["error_code"]) == (403, "current_password_invalid")
    assert _answer(change) == WRONG_PASSWORD_ANSWER
    assert (limited_v2.status_code, limited_v2.json()["detail"]["error_code"]) == (429, "current_password_rate_limited")
    assert (limited_put.status_code, limited_put.json()["error_code"]) == (429, "current_password_rate_limited")
    assert all(1 <= _wait(response) <= 900 for response in (limited_v2, limited_put))
    assert _stored_email(ctx, alice) == "alice@example.com"


async def test_the_limit_does_not_lock_the_account_or_sign_in(two_user_client):
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    refusals = [_change_password(ctx, alice, WRONG) for _ in range(6)]
    signed_in = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert _answer(refusals[-1]) == (429, {"detail": TOO_MANY_PASSWORDS})
    assert signed_in.status_code == 200 and signed_in.json()["access_token"]
    assert await account_lock.is_user_security_locked(ctx.alice_id) is False


async def test_the_limit_is_per_user(two_user_client):
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    bob = bearer(login(ctx.client, "bob", ctx.password))
    alice_refusals = [_change_password(ctx, alice, WRONG) for _ in range(6)]
    bob_wrong = _change_password(ctx, bob, WRONG)
    bob_right = _change_password(ctx, bob, ctx.password)
    assert _answer(alice_refusals[-1]) == (429, {"detail": TOO_MANY_PASSWORDS})
    assert _answer(bob_wrong) == WRONG_PASSWORD_ANSWER
    assert bob_right.json()["message"] == "Password changed successfully"


async def test_the_limit_lifts_after_the_wait(two_user_client):
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    refusals = [_change_password(ctx, alice, WRONG) for _ in range(6)]
    await _age(ctx.alice_id, "current_password", hours=1)
    wrong = _change_password(ctx, alice, WRONG)
    right = _change_password(ctx, alice, ctx.password)
    assert _answer(refusals[-1]) == (429, {"detail": TOO_MANY_PASSWORDS})
    assert _answer(wrong) == WRONG_PASSWORD_ANSWER
    assert right.json()["message"] == "Password changed successfully"


# The cap on self-service email changes: 2 in 24 hours.


async def test_third_email_change_in_a_day_is_refused(two_user_client):
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    first = _put_email(ctx, alice, "one@example.com", ctx.password)
    second = _patch_email(ctx, alice, "two@example.com", ctx.password)
    third = [
        _put_email(ctx, alice, "three@example.com", ctx.password),
        _patch_email(ctx, alice, "three@example.com", ctx.password),
        _patch_email(ctx, alice, "three@example.com", ctx.password, version="v2"),
    ]
    codes = [third[0].json()["error_code"], third[1].json()["error_code"], third[2].json()["detail"]["error_code"]]
    assert first.json()["email"] == "one@example.com" and "identity.email" in second.json()["applied"]
    assert [response.status_code for response in third] == [429] * 3
    assert codes == ["email_change_rate_limited"] * 3
    assert all(1 <= _wait(response) <= 86400 for response in third)
    assert _stored_email(ctx, alice) == "two@example.com"


async def test_unchanged_or_refused_changes_are_not_counted(two_user_client):
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    unchanged = _patch_email(ctx, alice, "alice@example.com", None)
    refused = _patch_email(ctx, alice, "one@example.com", WRONG)
    first = _put_email(ctx, alice, "one@example.com", ctx.password)
    second = _put_email(ctx, alice, "two@example.com", ctx.password)
    assert unchanged.status_code == 200 and refused.json()["error_code"] == "current_password_invalid"
    assert (first.json()["email"], second.json()["email"]) == ("one@example.com", "two@example.com")
    assert _stored_email(ctx, alice) == "two@example.com"


async def test_the_email_change_cap_lifts_after_a_day(two_user_client):
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    changes = [_put_email(ctx, alice, address, ctx.password) for address in ("one@example.com", "two@example.com")]
    await _age(ctx.alice_id, "email_change", hours=25)
    third = _put_email(ctx, alice, "three@example.com", ctx.password)
    assert [change.json()["email"] for change in changes] == ["one@example.com", "two@example.com"]
    assert third.json()["email"] == "three@example.com"
    assert _stored_email(ctx, alice) == "three@example.com"


def _in_use(key: str) -> dict:
    """The 409 body of every email_in_use refusal; ``key`` names the refused field (TASK-16023)."""
    return {"error_code": "email_in_use", "detail": IN_USE, "errors": [{"key": key, "message": "email_in_use"}]}


async def test_email_change_to_an_address_in_use_is_refused_on_every_route(two_user_client):
    """409 email_in_use on PUT and both PATCH versions; nothing is stored and the cap is not used (TASK-16023)."""
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    wrong = _put_email(ctx, alice, "Bob@Example.com", "not-the-password")  # the password check comes first
    put = _put_email(ctx, alice, "Bob@Example.com", ctx.password)
    v1 = _patch_email(ctx, alice, "Bob@Example.com", ctx.password)
    v2 = _patch_email(ctx, alice, "Bob@Example.com", ctx.password, version="v2")
    stored = _stored_email(ctx, alice)
    free = _put_email(ctx, alice, "one@example.com", ctx.password)

    assert (wrong.status_code, wrong.json()["error_code"]) == (403, "current_password_invalid")
    assert _answer(put) == (409, _in_use("email"))
    assert _answer(v1) == (409, _in_use("identity.email"))
    assert _answer(v2) == (409, {"detail": _in_use("identity.email")})
    assert stored == "alice@example.com"
    assert (free.status_code, free.json()["email"]) == (200, "one@example.com")


async def _as_admin(ctx) -> dict:
    """bob, given the admin role, signed in; the headers to send."""
    await AuthnzUsersRepo(await get_db_pool()).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    return bearer(login(ctx.client, "bob", ctx.password))


async def test_admin_email_change_to_an_address_in_use_answers_409(two_user_client):
    """PUT /admin/users/{id}, the administrator's own id included, answers PUT /users/me's 409 (TASK-16023)."""
    ctx = two_user_client
    bob = await _as_admin(ctx)
    step_up = {"reason": "owner asked for it", "admin_password": ctx.password}
    own = ctx.client.put(f"/api/v1/admin/users/{ctx.bob_id}", json={"email": "alice@example.com", **step_up}, headers=bob)
    other = ctx.client.put(f"/api/v1/admin/users/{ctx.alice_id}", json={"email": "Bob@Example.com"}, headers=bob)
    bare = ctx.client.put(f"/api/v1/admin/users/{ctx.bob_id}", json={"email": "alice@example.com"}, headers=bob)
    stored = [_stored_email(ctx, bob), _stored_email(ctx, bearer(login(ctx.client, "alice", ctx.password)))]
    free = ctx.client.put(f"/api/v1/admin/users/{ctx.alice_id}", json={"email": "carol@example.com"}, headers=bob)

    assert [_answer(own), _answer(other)] == [(409, _in_use("email"))] * 2
    assert _answer(bare) == (400, {"detail": "Reason is required for this action"})  # step-up first
    assert stored == ["bob@example.com", "alice@example.com"]
    assert _answer(free) == (200, {"message": f"User {ctx.alice_id} updated successfully", "details": None})


async def test_admin_profile_patch_to_an_address_in_use_answers_409(two_user_client):
    """PATCH /admin/users/{id}/profile of another user answers the v1 self-service PATCH's 409 (TASK-16023)."""
    ctx = two_user_client
    bob = await _as_admin(ctx)
    path = f"/api/v1/admin/users/{ctx.alice_id}/profile"
    taken = ctx.client.patch(path, json={"updates": [{"key": "identity.email", "value": "Bob@Example.com"}]}, headers=bob)
    stored = _stored_email(ctx, bearer(login(ctx.client, "alice", ctx.password)))
    free = ctx.client.patch(path, json={"updates": [{"key": "identity.email", "value": "carol@example.com"}]}, headers=bob)

    assert _answer(taken) == (409, _in_use("identity.email"))
    assert stored == "alice@example.com"
    assert (free.status_code, free.json()["applied"]) == (200, ["identity.email"])


# The sign-in lockout stands on the same counter (MAX_LOGIN_ATTEMPTS 5, LOCKOUT_DURATION_MINUTES 15).


async def test_sign_in_locks_after_five_wrong_passwords(two_user_client):
    """On SQLite the counter now counts, so the fifth wrong password locks alice's sign-in, also for the right one."""
    ctx = two_user_client

    def sign_in(password: str):
        return ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": password})

    wrong = [sign_in(WRONG).status_code for _ in range(5)]
    right = sign_in(ctx.password)
    assert wrong == [401, 401, 401, 401, 429]
    assert right.status_code == 429 and "Too many failed login attempts" in right.json()["detail"]
    assert login(ctx.client, "bob", ctx.password)["access_token"]


# The wrong-MFA-code counter stands on the same counter (10 in 15 minutes) and does not need the Resource Governor.


async def test_eleventh_mfa_code_is_refused_without_the_resource_governor(two_user_client, monkeypatch):
    monkeypatch.delenv("RG_ENABLED", raising=False)
    ctx = two_user_client
    secret = turn_mfa_on(ctx)
    challenge = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert challenge.status_code == 202, challenge.text
    token = challenge.json()["session_token"]
    before = len(await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(ctx.alice_id))

    def mfa_login(code: str):
        return ctx.client.post("/api/v1/auth/mfa/login", json={"session_token": token, "mfa_token": code})

    assert [mfa_login("000000").status_code for _ in range(10)] == [401] * 10
    eleventh = mfa_login(pyotp.TOTP(secret).now())
    assert (eleventh.status_code, eleventh.json()) == (429, {"detail": "Too many MFA attempts. Please try again later."})
    assert 1 <= int(eleventh.headers["Retry-After"]) <= 900
    pool = await get_db_pool()  # fetched again: a pool taken before the requests can be a stale one
    assert len(await AuthnzSessionsRepo(pool).get_active_sessions_for_user(ctx.alice_id)) == before
    # The counter's own 429, not the Resource Governor's, whose text is the same.
    async with pool.acquire() as conn:
        assert await identity_write_limits.seconds_until_allowed(
            conn, ctx.alice_id, identity_write_limits.WRONG_MFA_CODE
        )
