"""TASK-15679: no token or sign-in of a locked account works, and an unlock does not revive old tokens."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Any

import httpx
import pyotp
import pytest
from argon2 import PasswordHasher
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    get_auth_principal,
    get_password_service_dep,
    require_expected_user,
)
from tldw_Server_API.app.api.v1.API_Deps.guardian_deps import get_guardian_db_for_user_id
from tldw_Server_API.app.api.v1.endpoints import auth, family_wizard
from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType
from tldw_Server_API.app.core.AuthNZ import api_key_audit
from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module
from tldw_Server_API.app.core.AuthNZ.account_lock import AccountSecurityLockedError, clear_lock, set_lock
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.email_change import authorize_own_email_change
from tldw_Server_API.app.core.AuthNZ.password_service import get_password_service
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist, reset_token_blacklist
from tldw_Server_API.app.core.DB_Management.user_profile_writes import update_user_email
from tldw_Server_API.app.services import auth_service, registration_service
from tldw_Server_API.app.services.auth_service import store_password_reset_token
from tldw_Server_API.app.services.registration_service import get_registration_service
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (
    assert_locked,
    lock_user,
    take_back_before_the_next_session,
    unlock_user,
)
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import api_key_for, bearer, login, session_id_of
from tldw_Server_API.tests.AuthNZ_SQLite.test_mfa_login_sqlite import PASSWORD as MFA_PASSWORD, _mfa_user

pytestmark = pytest.mark.asyncio

CREDENTIALS = ["access_token", "refresh_token", "virtual_jwt", "impersonation_jwt", "password"]
VIRTUAL_KEY_ROUTE = "/api/v1/scheduler/workflows"  # guarded by require_token_scope("workflows")
PROFILE_ROUTE = "/api/v1/users/me/profile"
NEW_PASSWORD = "N3w-Str0ng-Pass!2026"
DEAD_TOKEN = {"detail": "Could not validate credentials"}


def _virtual_jwt(ctx) -> dict:
    token = get_jwt_service().create_virtual_access_token(
        user_id=ctx.alice_id, username="alice", role="user", scope="workflows"
    )
    return {"Authorization": f"Bearer {token}"}


def _impersonation_jwt(ctx) -> dict:
    """Bob impersonating alice, minted as admin_impersonation.create_impersonation_token mints it."""
    token = get_jwt_service().create_access_token(
        user_id=ctx.alice_id,
        username="alice",
        role="user",
        expires_delta=timedelta(minutes=15),
        additional_claims={"impersonated_by": ctx.bob_id, "impersonation": True},
    )
    return {"Authorization": f"Bearer {token}"}


def _credential(ctx, kind: str):
    """Arrange one of alice's credentials (before any lock); return the request that uses it."""
    client = ctx.client
    if kind == "password":
        return lambda: client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    if kind == "access_token":
        tokens = login(client, "alice", ctx.password)
        return lambda: client.get("/api/v1/auth/sessions", headers=bearer(tokens))
    if kind == "refresh_token":
        tokens = login(client, "alice", ctx.password)
        return lambda: client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    if kind == "virtual_jwt":
        headers = _virtual_jwt(ctx)
        return lambda: client.get(VIRTUAL_KEY_ROUTE, headers=headers)
    headers = _impersonation_jwt(ctx)
    return lambda: client.get(PROFILE_ROUTE, headers=headers)


async def _password_hash(user_id: int) -> str:
    row = await (await get_db_pool()).fetchone("SELECT password_hash FROM users WHERE id = ?", user_id)
    return row["password_hash"]


async def test_sign_in_still_rehashes_an_out_of_date_hash(two_user_client) -> None:
    ctx, s = two_user_client, get_settings()
    old = PasswordHasher(time_cost=s.ARGON2_TIME_COST + 1, memory_cost=s.ARGON2_MEMORY_COST,
                         parallelism=s.ARGON2_PARALLELISM).hash(ctx.password)
    await (await get_db_pool()).execute("UPDATE users SET password_hash = ? WHERE id = ?", old, ctx.alice_id)
    assert login(ctx.client, "alice", ctx.password)["access_token"]
    stored = await _password_hash(ctx.alice_id)
    assert stored != old and get_password_service().verify_password(ctx.password, stored) == (True, False)


async def _reset_token(user_id: int, email: str) -> str:
    """A reset token and its stored record, as forgot-password makes them."""
    jwt_service = get_jwt_service()
    token = jwt_service.create_password_reset_token(user_id=user_id, email=email, expires_in_hours=1)
    async with (await get_db_pool()).transaction() as conn:
        await store_password_reset_token(
            conn,
            user_id=user_id,
            token_hash=jwt_service.hash_password_reset_token(token),
            expires_at=datetime.utcnow() + timedelta(hours=1),
            ip_address="127.0.0.1",
        )
    return token


def _reset(client, token: str):
    return client.post("/api/v1/auth/reset-password", json={"token": token, "new_password": NEW_PASSWORD})


async def _live_sessions(user_id: int) -> list[dict]:
    return await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(user_id)


@pytest.mark.parametrize("kind", CREDENTIALS)
async def test_no_credential_works_while_locked(two_user_client, kind) -> None:
    use = _credential(two_user_client, kind)
    await lock_user(two_user_client.alice_id)
    assert_locked(use())


async def test_virtual_and_impersonation_jwts_work_before_the_lock(two_user_client) -> None:
    """The routes the lock tests use accept these tokens, so the refusals above are the lock's."""
    ctx = two_user_client
    assert ctx.client.get(VIRTUAL_KEY_ROUTE, headers=_virtual_jwt(ctx)).json() == []
    profile = ctx.client.get(PROFILE_ROUTE, headers=_impersonation_jwt(ctx))
    assert profile.status_code == 200 and profile.json()["user"]["id"] == ctx.alice_id


async def test_wrong_password_on_a_locked_account_answers_like_any_wrong_password(two_user_client) -> None:
    await lock_user(two_user_client.alice_id)
    response = two_user_client.client.post(
        "/api/v1/auth/login", data={"username": "alice", "password": "Wrong-Pass-2026!"}
    )
    assert response.status_code == 401 and response.json()["detail"] == "Incorrect username or password"


async def test_token_minted_before_unlock_stays_dead_after_unlock(two_user_client) -> None:
    ctx = two_user_client
    virtual, impersonation = _virtual_jwt(ctx), _impersonation_jwt(ctx)
    pre_lock = login(ctx.client, "alice", ctx.password)
    await lock_user(ctx.alice_id)
    await unlock_user(ctx.alice_id)

    for route, headers in ((VIRTUAL_KEY_ROUTE, virtual), (PROFILE_ROUTE, impersonation)):
        response = ctx.client.get(route, headers=headers)
        assert response.status_code == 401 and response.json() == DEAD_TOKEN, route
    # Its blacklist reason is still "account_locked", but the account is no longer locked.
    old_session = ctx.client.get("/api/v1/auth/sessions", headers=bearer(pre_lock))
    assert old_session.status_code == 401 and old_session.json() == DEAD_TOKEN

    fresh = login(ctx.client, "alice", ctx.password)
    sessions = ctx.client.get("/api/v1/auth/sessions", headers=bearer(fresh))
    assert sessions.status_code == 200 and [s["id"] for s in sessions.json()] == [session_id_of(fresh)]


async def test_refresh_of_a_locked_account_is_423_not_500(two_user_client) -> None:
    """The lock only: the refresh token is not revoked, so the refusal comes after the user fetch."""
    tokens = login(two_user_client.client, "alice", two_user_client.password)
    await set_lock(two_user_client.alice_id)
    assert_locked(two_user_client.client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}))


async def test_mfa_sign_in_of_an_account_locked_after_the_password_step_is_423(two_user_client, monkeypatch) -> None:
    """The password step left an MFA challenge; the account is locked before the second factor is sent. The
    route refuses before it checks the code (the session insert would refuse too, so that is asserted)."""
    ctx = two_user_client
    monkeypatch.setattr(mfa_module, "_mfa_service", None)  # a service on this test's database
    mfa = mfa_module.get_mfa_service()
    await mfa.initialize()
    secret = pyotp.random_base32()
    assert await mfa.enable_mfa(ctx.alice_id, secret, ["backup-code-1"])
    challenge = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert challenge.status_code == 202 and challenge.json()["mfa_required"] is True, challenge.text
    await lock_user(ctx.alice_id)
    checked: list[str] = []
    verify_totp = mfa_module.MFAService.verify_totp

    def _record_second_factor_check(self, totp_secret, token, window=None):
        checked.append(token)
        return verify_totp(self, totp_secret, token, window)

    monkeypatch.setattr(mfa_module.MFAService, "verify_totp", _record_second_factor_check)
    response = ctx.client.post(
        "/api/v1/auth/mfa/login",
        json={"session_token": challenge.json()["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
    )
    assert_locked(response)
    assert checked == []  # refused before the second factor was verified
    assert await _live_sessions(ctx.alice_id) == []


async def test_password_sign_in_that_read_the_account_before_a_take_back_gets_no_session(
    two_user_client, monkeypatch
) -> None:
    ctx = two_user_client
    async with (await get_db_pool()).transaction() as conn:  # alice@example.com becomes the previous address
        await update_user_email(conn, backend="sqlite", user_id=ctx.alice_id, email="alice-new@example.com")
    took_back = take_back_before_the_next_session(monkeypatch, ctx.alice_id, "alice@example.com")
    response = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == {"detail": "Incorrect username or password"}
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert await _live_sessions(ctx.alice_id) == []


async def test_password_sign_in_whose_account_read_was_followed_by_a_take_back_gets_no_session(
    two_user_client, monkeypatch
) -> None:
    """The take-back completes right after the sign-in read the account, before its password is verified: the
    sign-in's time must be taken before that read, not anywhere after it."""
    ctx = two_user_client
    async with (await get_db_pool()).transaction() as conn:  # alice@example.com becomes the previous address
        await update_user_email(conn, backend="sqlite", user_id=ctx.alice_id, email="alice-new@example.com")
    real_read = auth_service.fetch_user_by_login_identifier
    took_back: list = []

    async def _take_back_after_the_read(*args, **kwargs):
        user = await real_read(*args, **kwargs)  # the row still has alice's password and no lock
        if not took_back:
            took_back.append(await clear_lock(ctx.alice_id, take_back="alice@example.com"))
        return user

    monkeypatch.setattr(auth_service, "fetch_user_by_login_identifier", _take_back_after_the_read)
    response = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == {"detail": "Incorrect username or password"}
    assert await _live_sessions(ctx.alice_id) == []


MFA_OWNER = "mfa-user@example.com"  # _mfa_user's address


async def _mfa_user_who_changed_address(tmp_path, monkeypatch):
    """test_mfa_login_sqlite's MFA user, moved to a new address: a take-back restores ``MFA_OWNER``."""
    pool, user_id, secret = await _mfa_user(tmp_path, monkeypatch)
    async with pool.transaction() as conn:
        await update_user_email(conn, backend="sqlite", user_id=user_id, email="mfa-new@example.com")
    return pool, user_id, secret


async def test_mfa_sign_in_whose_second_step_straddles_a_take_back_gets_no_session(
    tmp_path, monkeypatch, fresh_services
) -> None:
    pool, user_id, secret = await _mfa_user_who_changed_address(tmp_path, monkeypatch)
    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        challenge = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": MFA_PASSWORD})
        assert challenge.status_code == 202, challenge.text
        took_back = take_back_before_the_next_session(monkeypatch, user_id, MFA_OWNER)
        response = client.post(
            "/api/v1/auth/mfa/login",
            json={"session_token": challenge.json()["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
        )
    assert took_back[0] is not None
    assert response.status_code == 400 and response.json() == {"detail": "MFA session expired or invalid"}
    assert await AuthnzSessionsRepo(pool).get_active_sessions_for_user(user_id) == []


def _take_back_at_the_mfa_status_read(monkeypatch, user_id: int, *, after_the_read: bool) -> list:
    """The password step's MFA status read runs a take-back once, right after or right before the real read."""
    real_status = mfa_module.MFAService.get_user_mfa_status
    took_back: list = []

    async def _status(self, *args, **kwargs):
        before = await real_status(self, *args, **kwargs)
        if took_back:
            return before
        took_back.append(await clear_lock(user_id, take_back=MFA_OWNER))
        return before if after_the_read else await real_status(self, *args, **kwargs)

    monkeypatch.setattr(mfa_module.MFAService, "get_user_mfa_status", _status)
    return took_back


async def test_mfa_challenge_from_a_password_step_that_straddled_a_take_back_is_refused(
    tmp_path, monkeypatch, fresh_services
) -> None:
    """The take-back completes after the password step read MFA as on and before it minted the challenge."""
    pool, user_id, secret = await _mfa_user_who_changed_address(tmp_path, monkeypatch)
    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        took_back = _take_back_at_the_mfa_status_read(monkeypatch, user_id, after_the_read=True)
        challenge = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": MFA_PASSWORD})
        assert challenge.status_code == 202, challenge.text  # the password step verified before the take-back
        response = client.post(
            "/api/v1/auth/mfa/login",
            json={"session_token": challenge.json()["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
        )
    assert took_back[0] is not None
    assert response.status_code == 400 and response.json() == {"detail": "MFA session expired or invalid"}
    assert await AuthnzSessionsRepo(pool).get_active_sessions_for_user(user_id) == []


async def test_password_step_that_reads_mfa_as_off_after_a_take_back_gets_no_session(
    tmp_path, monkeypatch, fresh_services
) -> None:
    """The take-back completes after the password verified and before MFA is read. It turned MFA off, so the step
    asks for no code: the session insert must still refuse the password the take-back replaced."""
    pool, user_id, _secret = await _mfa_user_who_changed_address(tmp_path, monkeypatch)
    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        took_back = _take_back_at_the_mfa_status_read(monkeypatch, user_id, after_the_read=False)
        response = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": MFA_PASSWORD})
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == {"detail": "Incorrect username or password"}
    assert await AuthnzSessionsRepo(pool).get_active_sessions_for_user(user_id) == []


async def test_reset_password_token_minted_before_the_lock_is_refused_while_locked(two_user_client) -> None:
    ctx = two_user_client
    token = await _reset_token(ctx.alice_id, "alice@example.com")
    before = await _password_hash(ctx.alice_id)
    await lock_user(ctx.alice_id)
    assert_locked(_reset(ctx.client, token))
    assert await _password_hash(ctx.alice_id) == before


async def test_reset_token_minted_before_unlock_is_refused_after_unlock(two_user_client) -> None:
    ctx = two_user_client
    token = await _reset_token(ctx.alice_id, "alice@example.com")
    before = await _password_hash(ctx.alice_id)
    await lock_user(ctx.alice_id)
    await unlock_user(ctx.alice_id)
    response = _reset(ctx.client, token)
    assert response.status_code == 400 and response.json()["detail"] == "Invalid or expired reset token"
    assert await _password_hash(ctx.alice_id) == before


async def test_reset_token_for_an_address_the_account_no_longer_has_is_refused(two_user_client) -> None:
    ctx = two_user_client
    token = await _reset_token(ctx.alice_id, "alice@example.com")
    before = await _password_hash(ctx.alice_id)
    async with (await get_db_pool()).transaction() as conn:
        await update_user_email(conn, backend="sqlite", user_id=ctx.alice_id, email="other@example.com")
    response = _reset(ctx.client, token)
    assert response.status_code == 400 and response.json()["detail"] == "Invalid or expired reset token"
    assert await _password_hash(ctx.alice_id) == before


async def _reset_signs_alice_out(ctx, *, cold_blacklist: bool) -> None:
    """A reset token for the current address resets the password and signs every session out."""
    signed_in = login(ctx.client, "alice", ctx.password)
    token = await _reset_token(ctx.alice_id, "Alice@Example.com")
    before = await _password_hash(ctx.alice_id)
    if cold_blacklist:
        await reset_token_blacklist()  # the reset is the process's first use of the blacklist
    else:
        ctx.client.portal.call(get_token_blacklist().initialize)
    response = _reset(ctx.client, token)
    assert response.status_code == 200, response.text
    assert response.json() == {"message": "Password has been reset successfully"}
    assert await _password_hash(ctx.alice_id) != before
    old = ctx.client.get("/api/v1/auth/sessions", headers=bearer(signed_in))
    assert old.status_code == 401 and old.json() == DEAD_TOKEN
    rows = await (await get_db_pool()).fetchall(
        "SELECT is_revoked, revoke_reason FROM sessions WHERE user_id = ?", ctx.alice_id
    )
    assert [(bool(r["is_revoked"]), r["revoke_reason"]) for r in rows] == [(True, "Password reset")]


async def test_reset_token_still_works_for_an_unlocked_account(two_user_client) -> None:
    """The new checks refuse only what they must: a current token for the current address passes."""
    await _reset_signs_alice_out(two_user_client, cold_blacklist=False)


async def test_reset_password_works_as_the_first_blacklist_use_of_the_process(two_user_client) -> None:
    await _reset_signs_alice_out(two_user_client, cold_blacklist=True)


@contextmanager
def _overridden(ctx, dependency, override):
    ctx.client.app.dependency_overrides[dependency] = override
    try:
        yield
    finally:
        ctx.client.app.dependency_overrides.pop(dependency, None)


async def _email(user_id: int) -> str:
    return (await (await get_db_pool()).fetchone("SELECT email FROM users WHERE id = ?", user_id))["email"]


async def test_change_password_started_before_a_lock_is_refused_at_its_write(two_user_client) -> None:
    """The lock lands after the request is signed in and before its transaction begins (the route resolves
    the password service between the two)."""
    ctx = two_user_client
    tokens = login(ctx.client, "alice", ctx.password)
    before = await _password_hash(ctx.alice_id)

    async def _lock_then_the_password_service():
        await set_lock(ctx.alice_id)
        return get_password_service()

    with _overridden(ctx, get_password_service_dep, _lock_then_the_password_service):
        response = ctx.client.post(
            "/api/v1/users/change-password",
            json={"current_password": ctx.password, "new_password": NEW_PASSWORD},
            headers=bearer(tokens),
        )
    assert_locked(response)
    assert await _password_hash(ctx.alice_id) == before


async def test_email_change_is_refused_while_locked(two_user_client) -> None:
    """At the route (the lock lands between sign-in and the transaction: ``require_expected_user`` resolves
    there), then the gate itself on a transaction of the now locked account."""
    ctx = two_user_client
    tokens = login(ctx.client, "alice", ctx.password)

    async def _lock_once_signed_in(principal=Depends(get_auth_principal)) -> None:
        await set_lock(ctx.alice_id)

    with _overridden(ctx, require_expected_user, _lock_once_signed_in):
        response = ctx.client.patch(
            PROFILE_ROUTE,
            json={
                "updates": [{"key": "identity.email", "value": "alice2@example.com"}],
                "current_password": ctx.password,
            },
            headers=bearer(tokens),
        )
    assert_locked(response)
    assert await _email(ctx.alice_id) == "alice@example.com"
    async with (await get_db_pool()).transaction() as conn:
        with pytest.raises(AccountSecurityLockedError):
            await authorize_own_email_change(
                db_conn=conn, is_postgres=False, user_id=ctx.alice_id,
                new_emails=("alice2@example.com",), current_password=ctx.password,
            )


async def test_admin_cannot_impersonate_a_locked_user(two_user_client) -> None:
    ctx = two_user_client
    await AuthnzUsersRepo(await get_db_pool()).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    admin = bearer(login(ctx.client, "bob", ctx.password))
    await lock_user(ctx.alice_id)
    assert_locked(ctx.client.post(f"/api/v1/admin/impersonate/{ctx.alice_id}/token", headers=admin))


async def _move_alices_address(alice_id: int) -> str:
    """alice's address moves, so a take-back can restore it; returns the old one, read from her row."""
    pool = await get_db_pool()
    users = AuthnzUsersRepo(pool)
    old = (await users.get_user_by_id(alice_id))["email"]
    backend = "postgres" if users._is_postgres_backend() else "sqlite"
    async with pool.transaction() as conn:
        await update_user_email(conn, backend=backend, user_id=alice_id, email="alice-new@example.com")
    return old


@pytest.mark.parametrize("credential", ["bearer", "x_api_key"])
async def test_virtual_key_minted_by_a_request_checked_before_a_take_back_is_refused(
    two_user_client, monkeypatch, credential
) -> None:
    """The take-back completes after the mint request checked alice's credential and before it minted: the
    minted token's iat is that check, not the mint."""
    ctx = two_user_client
    old = await _move_alices_address(ctx.alice_id)
    tokens = login(ctx.client, "alice", ctx.password)  # sign-in builds scope claims too, so patch after it
    headers = bearer(tokens) if credential == "bearer" else {"X-API-KEY": api_key_for(ctx.client, tokens)}
    real_scope_claims = auth._build_scope_claims
    took_back: list = []

    async def _take_back_first(user_id):
        if not took_back:
            took_back.append(await clear_lock(ctx.alice_id, take_back=old))
        return await real_scope_claims(user_id)

    monkeypatch.setattr(auth, "_build_scope_claims", _take_back_first)
    minted = ctx.client.post(
        "/api/v1/auth/virtual-key", json={"scope": "workflows", "ttl_minutes": 5}, headers=headers
    )
    assert minted.status_code == 200, minted.text
    assert took_back[0] is not None
    used = ctx.client.get(VIRTUAL_KEY_ROUTE, headers={"Authorization": f"Bearer {minted.json()['token']}"})
    assert used.status_code == 401 and used.json() == DEAD_TOKEN, used.text


async def test_impersonation_token_minted_before_a_take_back_completed_is_refused(
    two_user_client, monkeypatch
) -> None:
    """The take-back completes right after the mint read alice's row, so the row the mint checks is the one
    before it."""
    ctx = two_user_client
    old = await _move_alices_address(ctx.alice_id)
    await AuthnzUsersRepo(await get_db_pool()).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    admin = bearer(login(ctx.client, "bob", ctx.password))
    real_get = AuthnzUsersRepo.get_user_by_id
    armed = {"on": False, "fired": False}
    took_back: list = []

    async def _take_back_after_the_target_read(self, user_id):
        if armed["on"] and not armed["fired"] and int(user_id) == ctx.alice_id:
            armed["fired"] = True  # first: clear_lock reads the same row
            row = await real_get(self, user_id)
            took_back.append(await clear_lock(ctx.alice_id, take_back=old))
            return row
        return await real_get(self, user_id)

    monkeypatch.setattr(AuthnzUsersRepo, "get_user_by_id", _take_back_after_the_target_read)
    armed["on"] = True
    minted = ctx.client.post(f"/api/v1/admin/impersonate/{ctx.alice_id}/token", headers=admin)
    armed["on"] = False
    assert minted.status_code == 200, minted.text
    assert took_back[0] is not None
    used = ctx.client.get(PROFILE_ROUTE, headers={"Authorization": f"Bearer {minted.json()['token']}"})
    assert used.status_code == 401 and used.json() == DEAD_TOKEN, used.text


async def _users_with_email(address: str) -> int:
    row = await (await get_db_pool()).fetchone(
        "SELECT COUNT(*) AS n FROM users WHERE LOWER(email) = ?", address.lower()
    )
    return row["n"]


async def test_registration_and_magic_link_refuse_an_address_another_account_just_released(
    two_user_client, monkeypatch
) -> None:
    """Answered as an address in use, or an inactive account: an anonymous caller is not told why (TASK-15685).
    An administrator still creates an account on it."""
    ctx = two_user_client
    monkeypatch.setenv("ENABLE_REGISTRATION", "true")
    monkeypatch.setenv("REQUIRE_REGISTRATION_CODE", "false")
    reset_settings()
    monkeypatch.setattr(registration_service, "_registration_service", None)
    old = ctx.client.portal.call(_move_alices_address, ctx.alice_id)

    register = ctx.client.post(
        "/api/v1/auth/register", json={"username": "carol", "email": old, "password": NEW_PASSWORD}
    )
    assert (register.status_code, register.json()) == (409, {"detail": "Username or email already exists."})
    link = get_jwt_service().create_magic_link_token(email=old, expires_in_minutes=5)
    verify = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert (verify.status_code, verify.json()) == (401, {"detail": "Invalid or inactive user"})
    again = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert (again.status_code, again.json()) == (400, {"detail": "Invalid magic link token"})
    assert ctx.client.portal.call(_users_with_email, old) == 0

    async def _admin_creates() -> dict:
        return await (await get_registration_service()).register_user(
            username="dave", email=old, password=NEW_PASSWORD, created_by=ctx.bob_id
        )

    ctx.client.portal.call(_admin_creates)
    assert ctx.client.portal.call(_users_with_email, old) == 1


def _household_invite(bob_id: int) -> tuple[Any, str]:
    guardian = get_guardian_db_for_user_id(str(bob_id))
    draft_id = guardian.create_household_draft(owner_user_id=str(bob_id), mode="family", name="Home")
    member_id = guardian.add_household_member_draft(
        draft_id, role="dependent", display_name="Carol", email="carol@example.com", account_mode="invite_new"
    )
    invite_id = guardian.create_household_member_invite(
        household_draft_id=draft_id,
        member_draft_id=member_id,
        delivery_channel="email",
        delivery_target="carol@example.com",
    )
    return guardian, guardian.get_household_member_invite(invite_id)["invite_token"]


async def _redeem(body: dict) -> tuple[int, dict]:
    """Redeem a household invite through the real route on its own small app.

    The main app mounts the guardian routes only when it is first imported inside a test, and this must run on
    ``ctx.client.portal``, the loop that owns the AuthNZ pool: a second TestClient would start its own loop, and
    on PostgreSQL ``get_db_pool`` would rebuild the pool for it. ASGITransport re-raises an unhandled app
    exception, so a 500 surfaces as the exception.
    """
    app = FastAPI()
    app.include_router(family_wizard.router, prefix="/api/v1/guardian")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/v1/guardian/wizard/invites/accept/register", json=body)
    return response.status_code, response.json()


def _registration(monkeypatch, *, enabled: bool = True, code_required: bool = False) -> None:
    monkeypatch.setenv("ENABLE_REGISTRATION", "true" if enabled else "false")
    monkeypatch.setenv("REQUIRE_REGISTRATION_CODE", "true" if code_required else "false")
    reset_settings()
    monkeypatch.setattr(registration_service, "_registration_service", None)


async def test_household_invite_answers_registration_refusals_as_register_does(two_user_client, monkeypatch) -> None:
    """Each refusal answers what /register answers, not 500, and the invite stays redeemable (TASK-16141)."""
    ctx = two_user_client
    guardian, token = _household_invite(ctx.bob_id)
    old = ctx.client.portal.call(_move_alices_address, ctx.alice_id)

    def redeem(username: str, email: str, password: str = NEW_PASSWORD) -> tuple[int, dict]:
        body = {"token": token, "username": username, "email": email, "password": password}
        return ctx.client.portal.call(_redeem, body)

    _registration(monkeypatch)
    taken = redeem("carol", "Bob@Example.com")
    released = redeem("dave", old)
    weak = redeem("carol", "carol@example.com", "weakpassword")
    _registration(monkeypatch, code_required=True)
    no_code = redeem("carol", "carol@example.com")
    _registration(monkeypatch, enabled=False)
    closed = redeem("carol", "carol@example.com")

    assert [taken, released] == [(409, {"detail": "Username or email already exists."})] * 2
    assert weak == (400, {"detail": "Password does not meet requirements."})
    assert no_code == (400, {"detail": "Invalid registration code."})
    assert closed == (400, {"detail": "Registration failed."})
    assert guardian.get_household_member_invite_by_token(token)["status"] == "ready"
    assert [ctx.client.portal.call(_users_with_email, a) for a in (old, "carol@example.com")] == [0, 0]


async def test_an_account_created_during_a_links_registration_is_not_signed_in(
    two_user_client, monkeypatch
) -> None:
    """An account that appears between the link's lookup and its registration passed none of this route's checks
    (address, lock, MFA): the route refuses it, as for a recently released address (TASK-15902)."""
    ctx = two_user_client
    monkeypatch.setenv("ENABLE_REGISTRATION", "true")
    monkeypatch.setenv("REQUIRE_REGISTRATION_CODE", "false")
    reset_settings()
    monkeypatch.setattr(registration_service, "_registration_service", None)
    before = len(ctx.client.portal.call(_live_sessions, ctx.alice_id))
    real_read = auth_service.fetch_user_by_login_identifier
    calls: list = []

    async def _missed_first(db, identifier):
        calls.append(identifier)
        return None if len(calls) == 1 else await real_read(db, identifier)

    monkeypatch.setattr(auth_service, "fetch_user_by_login_identifier", _missed_first)
    link = get_jwt_service().create_magic_link_token(email="alice@example.com", expires_in_minutes=5)
    verify = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert (verify.status_code, verify.json()) == (401, {"detail": "Invalid or inactive user"})
    assert len(ctx.client.portal.call(_live_sessions, ctx.alice_id)) == before


async def test_capped_insert_refuses_a_locked_user(two_user_client) -> None:
    ctx = two_user_client
    login(ctx.client, "alice", ctx.password)
    count_before = len(await _live_sessions(ctx.alice_id))
    await set_lock(ctx.alice_id)  # the lock only, sessions untouched
    with pytest.raises(AccountSecurityLockedError):
        await (await get_session_manager()).create_session(user_id=ctx.alice_id, access_token="a", refresh_token="r")
    assert len(await _live_sessions(ctx.alice_id)) == count_before == 1


@pytest.mark.real_audit
async def test_cap_eviction_is_audited(real_audit_service, two_user_client) -> None:
    ctx = two_user_client
    signed_in = [login(ctx.client, "alice", ctx.password, device=f"lock-dev-{i:05d}") for i in range(5)]

    async def _evicted_events() -> list[dict]:
        service = await api_key_audit._get_or_create_audit_service(ctx.alice_id)
        return await service.query_events(
            user_id=str(ctx.alice_id), event_types=[AuditEventType.AUTH_SESSION_EVICTED]
        )

    events = ctx.client.portal.call(_evicted_events)
    assert [(e["context_session_id"], json.loads(e["metadata"])) for e in events] == [
        (str(session_id_of(signed_in[-1])), {"evicted_session_ids": [session_id_of(signed_in[0])]})
    ]


async def test_other_user_is_untouched_by_alices_lock(two_user_client) -> None:
    ctx = two_user_client
    bob = login(ctx.client, "bob", ctx.password)
    await lock_user(ctx.alice_id)
    bob_sessions_response = ctx.client.get("/api/v1/auth/sessions", headers=bearer(bob))
    assert bob_sessions_response.status_code == 200 and len(bob_sessions_response.json()) == 1
