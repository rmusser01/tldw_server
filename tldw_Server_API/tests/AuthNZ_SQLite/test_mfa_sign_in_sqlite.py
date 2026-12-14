"""MFA at password, SSO and link sign-in over HTTP (TASK-15900, TASK-15901)."""

from __future__ import annotations

import pyotp
import pytest
from jose import jwt as jose_jwt

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import turn_mfa_on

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


async def test_wrong_mfa_codes_count_across_the_link_and_mfa_login(two_user_client):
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
    assert await pool.fetchval("SELECT count(*) FROM token_blacklist WHERE jti = ?", jti) == 0
