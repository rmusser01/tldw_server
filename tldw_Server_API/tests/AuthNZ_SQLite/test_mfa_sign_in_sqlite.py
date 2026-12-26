"""MFA at password, SSO and link sign-in over HTTP (TASK-15900, TASK-15901)."""

from __future__ import annotations

from datetime import datetime, timezone

import pyotp
import pytest
from jose import jwt as jose_jwt

from tldw_Server_API.app.core.AuthNZ import identity_write_limits
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo, MFAAlreadySetError
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login, turn_mfa_on

pytestmark = pytest.mark.asyncio


async def test_a_failed_mfa_lookup_on_password_sign_in_fails_closed(two_user_client, monkeypatch):
    ctx = two_user_client
    before = len(await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(ctx.alice_id))

    async def _down(self, user_id):
        raise OSError("database is down")

    monkeypatch.setattr(AuthnzMfaRepo, "get_mfa_status_row", _down)
    r = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert (r.status_code, r.json()) == (503, {"detail": "Sign-in is temporarily unavailable"})
    after = len(await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(ctx.alice_id))
    assert after == before


async def test_wrong_mfa_codes_count_across_the_link_and_mfa_login(two_user_client, monkeypatch):
    monkeypatch.delenv("RG_ENABLED", raising=False)
    ctx = two_user_client
    secret = turn_mfa_on(ctx)
    challenge = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert challenge.status_code == 202, challenge.text
    token = challenge.json()["session_token"]
    wrong = [
        ctx.client.post("/api/v1/auth/mfa/login", json={"session_token": token, "mfa_token": "000000"})
        for _ in range(5)
    ]
    assert [r.status_code for r in wrong] == [401] * 5
    link = get_jwt_service().create_magic_link_token(
        email="alice@example.com", user_id=ctx.alice_id, expires_in_minutes=5
    )

    def verify(code: str):
        return ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link, "mfa_token": code})

    refused = [verify("000000") for _ in range(5)]
    assert [(r.status_code, r.json()["detail"]["code"]) for r in refused] == [(401, "mfa_invalid")] * 5
    last = verify(pyotp.TOTP(secret).now())
    assert last.status_code == 429 and int(last.headers["Retry-After"]) >= 1
    jti = jose_jwt.get_unverified_claims(link)["jti"]
    pool = await get_db_pool()
    # The counter's own 429, not the Resource Governor's, whose text is the same.
    async with pool.acquire() as conn:
        assert await identity_write_limits.seconds_until_allowed(
            conn, ctx.alice_id, identity_write_limits.WRONG_MFA_CODE
        )
    assert await pool.fetchval("SELECT count(*) FROM token_blacklist WHERE jti = ?", jti) == 0


async def _require_mfa(ctx, user_id: int, *, required: bool = True) -> None:
    """Flag ``user_id`` through the admin route, signed in as bob, whom this makes an admin."""
    await AuthnzUsersRepo(await get_db_pool()).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    r = ctx.client.post(
        f"/api/v1/admin/users/{user_id}/mfa/require",
        json={"require_mfa": required, "reason": "team security policy", "admin_password": ctx.password},
        headers=bearer(login(ctx.client, "bob", ctx.password)),
    )
    assert r.status_code == 200, r.text
    assert r.json()["require_mfa"] is required
    assert r.json()["mfa_required"] is True


def _sign_in(ctx):
    return ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})


def _complete(ctx, token: str, code: str):
    return ctx.client.post("/api/v1/auth/mfa/login", json={"session_token": token, "mfa_token": code})


async def test_admin_required_mfa_enrols_at_password_sign_in(two_user_client):
    ctx = two_user_client
    await _require_mfa(ctx, ctx.alice_id)
    first, second = _sign_in(ctx), _sign_in(ctx)
    assert (first.status_code, second.status_code) == (202, 202)
    b1, b2 = first.json(), second.json()
    assert b1["enrollment"]["secret"] and len(b1["enrollment"]["backup_codes"]) == 8
    assert "access_token" not in b1
    secret1, secret2 = b1["enrollment"]["secret"], b2["enrollment"]["secret"]
    assert secret1 != secret2
    wrong = _complete(ctx, b1["session_token"], "000000")
    assert (wrong.status_code, wrong.json()) == (401, {"detail": "Invalid MFA token"})
    done = _complete(ctx, b1["session_token"], pyotp.TOTP(secret1).now())
    assert done.status_code == 200 and done.json()["access_token"]
    late = _complete(ctx, b2["session_token"], pyotp.TOTP(secret2).now())
    assert (late.status_code, late.json()) == (400, {"detail": "MFA session expired or invalid"})
    # The write a second completion makes after both passed the status read: pinned directly, as a true race
    # cannot be made deterministic without hooks in the route.
    with pytest.raises(MFAAlreadySetError):
        await AuthnzMfaRepo(await get_db_pool()).set_mfa_config(
            user_id=ctx.alice_id,
            encrypted_secret="not-a-secret",
            backup_codes_json="[]",
            updated_at=datetime.now(timezone.utc),
            only_if_unset=True,
        )
    third = _sign_in(ctx)
    assert third.status_code == 202 and third.json().get("enrollment") is None
    assert _complete(ctx, third.json()["session_token"], pyotp.TOTP(secret1).now()).status_code == 200
    disable = ctx.client.post(
        "/api/v1/auth/mfa/disable",
        headers=bearer(done.json()),
        data={"password": ctx.password},
    )
    assert disable.status_code == 403 and disable.json()["detail"]["code"] == "mfa_required_by_admin"
    repo_ = AuthnzMfaRepo(await get_db_pool())
    # Without the guard the write replaces the stored secret.
    await repo_.set_mfa_config(
        user_id=ctx.alice_id,
        encrypted_secret="replaced-secret",
        backup_codes_json="[]",
        updated_at=datetime.now(timezone.utc),
        only_if_unset=False,
    )
    assert await repo_.get_encrypted_totp_secret(ctx.alice_id) == "replaced-secret"


async def test_a_second_enrolment_cannot_replace_a_stored_secret_even_past_the_status_check(
    two_user_client, monkeypatch
):
    ctx = two_user_client
    await _require_mfa(ctx, ctx.alice_id)
    first, second = _sign_in(ctx), _sign_in(ctx)
    secret1 = first.json()["enrollment"]["secret"]
    secret2 = second.json()["enrollment"]["secret"]
    assert _complete(ctx, first.json()["session_token"], pyotp.TOTP(secret1).now()).status_code == 200

    async def _reports_mfa_off(self, user_id):
        return {"two_factor_enabled": False, "has_secret": False, "has_backup_codes": False}

    # A second completion that read the status before the first one wrote: only the conditional write refuses it.
    with monkeypatch.context() as stale:
        stale.setattr(AuthnzMfaRepo, "get_mfa_status_row", _reports_mfa_off)
        late = _complete(ctx, second.json()["session_token"], pyotp.TOTP(secret2).now())
    assert (late.status_code, late.json()) == (400, {"detail": "MFA session expired or invalid"})
    third = _sign_in(ctx)
    assert third.status_code == 202, third.text
    assert _complete(ctx, third.json()["session_token"], pyotp.TOTP(secret1).now()).status_code == 200


async def test_an_enrolment_challenge_dies_with_a_password_reset(two_user_client):
    ctx = two_user_client
    await _require_mfa(ctx, ctx.alice_id)
    challenge = _sign_in(ctx)
    assert challenge.status_code == 202, challenge.text
    secret = challenge.json()["enrollment"]["secret"]
    reset = ctx.client.post(
        f"/api/v1/admin/users/{ctx.alice_id}/reset-password",
        json={
            "temporary_password": "N3w-Harbor-Quartz!9",
            "force_password_change": False,
            "reason": "owner called support",
            "admin_password": ctx.password,
        },
        headers=bearer(login(ctx.client, "bob", ctx.password)),
    )
    assert reset.status_code == 200, reset.text
    done = _complete(ctx, challenge.json()["session_token"], pyotp.TOTP(secret).now())
    assert (done.status_code, done.json()) == (400, {"detail": "MFA session expired or invalid"})
    again = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": "N3w-Harbor-Quartz!9"})
    assert again.status_code == 202 and again.json()["enrollment"]


async def test_a_link_to_an_account_that_must_enrol_is_refused_unspent(two_user_client):
    ctx = two_user_client
    await _require_mfa(ctx, ctx.alice_id)
    link = get_jwt_service().create_magic_link_token(
        email="alice@example.com", user_id=ctx.alice_id, expires_in_minutes=5
    )
    r = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert r.status_code == 401, r.text
    assert r.json()["detail"]["code"] == "mfa_enrollment_required"
    jti = jose_jwt.get_unverified_claims(link)["jti"]
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT count(*) FROM token_blacklist WHERE jti = ?", jti) == 0

@pytest.mark.parametrize("state", ["missing", "unknown", "probe"])
async def test_inconclusive_mfa_state_is_unavailable(two_user_client, monkeypatch, state):
    from tldw_Server_API.app.core.AuthNZ.mfa_service import MFAService, get_mfa_service

    async def incomplete(self, user_id):
        return None if state == "missing" else {"two_factor_enabled": None}

    def unavailable(self):
        raise OSError("fixture failure")

    ctx = two_user_client
    repo = AuthnzSessionsRepo(await get_db_pool())
    before = await repo.get_active_sessions_for_user(ctx.alice_id)
    if state == "probe":
        monkeypatch.setattr(MFAService, "supports_backend", unavailable)
    else:
        monkeypatch.setattr(AuthnzMfaRepo, "get_mfa_status_row", incomplete)
        status = await get_mfa_service().get_user_mfa_status(ctx.alice_id)
        assert status["available"] is False
    response = _sign_in(ctx)
    assert (response.status_code, response.json()) == (503, {"detail": "Sign-in is temporarily unavailable"})
    assert await AuthnzSessionsRepo(await get_db_pool()).get_active_sessions_for_user(ctx.alice_id) == before


async def test_removing_admin_requirement_keeps_enrolled_factor_after_restart(two_user_client):
    ctx = two_user_client
    await _require_mfa(ctx, ctx.alice_id)
    await reset_db_pool()
    challenge = _sign_in(ctx).json()
    secret = challenge["enrollment"]["secret"]
    assert _complete(ctx, challenge["session_token"], pyotp.TOTP(secret).now()).status_code == 200
    await _require_mfa(ctx, ctx.alice_id, required=False)
    await reset_db_pool()
    response = _sign_in(ctx)
    assert response.status_code == 202
    assert not response.json().get("enrollment")

async def test_profile_reports_unknown_when_mfa_is_unavailable(two_user_client, monkeypatch):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileSecurity
    from tldw_Server_API.app.core.UserProfiles.service import UserProfileService

    async def unavailable(self, user_id):
        raise OSError("fixture failure")

    monkeypatch.setattr(AuthnzMfaRepo, "get_mfa_status_row", unavailable)
    sessions, keys = AsyncMock(), AsyncMock()
    sessions.get_user_sessions.return_value = []
    keys.list_user_keys.return_value = []
    security = await UserProfileService(await get_db_pool()).build_security(
        user_id=two_user_client.alice_id, session_manager=sessions, api_key_manager=keys
    )
    assert UserProfileSecurity.model_validate(security).mfa_enabled is None
