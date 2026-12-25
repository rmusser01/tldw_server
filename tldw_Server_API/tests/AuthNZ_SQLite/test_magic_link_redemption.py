"""One-time magic-link redemption over HTTP against a real SQLite database."""

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pyotp
import pytest
from fastapi import FastAPI
from jose import jwt as jose_jwt

from tldw_Server_API.app.api.v1.endpoints import auth
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import enable_mfa_for
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user


@pytest.fixture
async def sign_in(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'magic.db'}")
    monkeypatch.setenv("JWT_SECRET_KEY", "synthetic-signing-key-for-regression-tests-only")
    monkeypatch.setenv("REDIS_URL", "")
    reset_settings()
    pool = await get_db_pool()
    email = "reader@example.test"
    user_id = await create_authnz_test_user(pool, username="reader", email=email, is_verified=True)
    jwt = JWTService()

    def new_link() -> str:
        return jwt.create_magic_link_token(email=email, user_id=user_id, expires_in_minutes=5)

    token = new_link()
    app = FastAPI()
    app.include_router(auth.router, prefix="/api/v1")
    app.dependency_overrides[auth.get_jwt_service_dep] = lambda: jwt
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test",
        ) as client:
            async def submit(headers=None, token=token, mfa_token=None):
                body = {"token": token} if mfa_token is None else {"token": token, "mfa_token": mfa_token}
                return await client.post("/api/v1/auth/magic-link/verify", json=body, headers=headers)

            yield SimpleNamespace(
                submit=submit, pool=pool, jwt=jwt, user_id=user_id, token=token, new_link=new_link, app=app
            )
    finally:
        reset_settings()


@pytest.mark.asyncio
async def test_concurrent_verified_submissions_create_one_session(sign_in, monkeypatch):
    verify = sign_in.jwt.verify_token_async
    both_verified = asyncio.Event()
    arrivals = 0

    async def verify_before_claim(*args, **kwargs):
        nonlocal arrivals
        claims = await verify(*args, **kwargs)
        arrivals += 1
        if arrivals == 2:
            both_verified.set()
        await asyncio.wait_for(both_verified.wait(), timeout=5)
        return claims

    monkeypatch.setattr(sign_in.jwt, "verify_token_async", verify_before_claim)
    results = await asyncio.gather(sign_in.submit(), sign_in.submit())
    assert sorted(result.status_code for result in results) == [200, 400]
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 1
    assert (await sign_in.submit()).status_code == 400


@pytest.mark.asyncio
async def test_blacklist_write_failure_cannot_grant_credentials(sign_in):
    # Raise only on insertion: JWT verification still sees a healthy blacklist.
    with sqlite3.connect(sign_in.pool.db_path) as db:
        db.execute(
            "CREATE TRIGGER reject_claim BEFORE INSERT ON token_blacklist "
            "BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END"
        )
    response = await sign_in.submit()
    assert response.status_code == 503
    assert "access_token" not in response.json()
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0
    assert await sign_in.pool.fetchval("SELECT last_login FROM users WHERE id = ?", sign_in.user_id) is None
    with sqlite3.connect(sign_in.pool.db_path) as db:
        db.execute("DROP TRIGGER reject_claim")
    assert (await sign_in.submit()).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", ["jti", "exp"])
async def test_missing_redemption_claim_denies_sign_in(sign_in, monkeypatch, claim):
    verify = sign_in.jwt.verify_token_async

    async def verify_without_claim(*args, **kwargs):
        claims = await verify(*args, **kwargs)
        del claims[claim]
        return claims

    monkeypatch.setattr(sign_in.jwt, "verify_token_async", verify_without_claim)
    assert (await sign_in.submit()).status_code == 400
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0


@pytest.mark.asyncio
async def test_link_expiring_during_claim_cannot_grant_credentials(sign_in, monkeypatch):
    expires_at = datetime(2030, 1, 1, tzinfo=timezone.utc)
    now = expires_at - timedelta(seconds=1)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

        @classmethod
        def utcnow(cls):
            return now.replace(tzinfo=None)

    async def claim_at_expiry(*args, **kwargs):
        nonlocal now
        now = expires_at
        return True

    monkeypatch.setattr(auth, "datetime", Clock)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.consume_magic_link", claim_at_expiry)
    monkeypatch.setattr(sign_in.jwt, "verify_token_async", AsyncMock(return_value={
        "jti": "synthetic-expiring-link", "exp": expires_at.timestamp(), "user_id": sign_in.user_id,
        "email": "reader@example.test",  # every minted link carries it; one without it is refused before the claim
    }))

    response = await sign_in.submit()

    assert now == expires_at
    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid magic link token"}
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0
    assert await sign_in.pool.fetchval("SELECT last_login FROM users WHERE id = ?", sign_in.user_id) is None


@pytest.mark.asyncio
async def test_downstream_failure_leaves_link_spent(sign_in, monkeypatch):
    async def unavailable(*args):
        raise RuntimeError("synthetic membership failure")

    with monkeypatch.context() as patch:
        patch.setattr(auth, "_ensure_user_org_membership", unavailable)
        assert (await sign_in.submit()).status_code == 500
    assert (await sign_in.submit()).status_code == 400
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", ["postgres", "sqlite"])
async def test_unconfirmed_insert_result_is_unavailable(sign_in, monkeypatch, driver):
    from tldw_Server_API.app.services.auth_service import consume_magic_link

    consume = consume_magic_link
    result = "UNKNOWN" if driver == "postgres" else SimpleNamespace(rowcount=-1, close=AsyncMock())

    async def consume_with_unknown_result(db, **kwargs):
        return await consume(SimpleNamespace(execute=AsyncMock(return_value=result)), **kwargs)

    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.consume_magic_link", consume_with_unknown_result)
    assert (await sign_in.submit()).status_code == 503
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0


@pytest.mark.asyncio
async def test_magic_link_session_stores_the_install_id(sign_in):
    response = await sign_in.submit({"X-TLDW-Device-Id": "dev-magic-0001"})
    assert response.status_code == 200, response.text
    assert await sign_in.pool.fetchval(
        "SELECT device_id FROM sessions WHERE user_id = ?", sign_in.user_id
    ) == "dev-magic-0001"


# An account with MFA on (TASK-15680): the emailed link is one factor, the code is the second. Every refusal
# leaves the link unspent, so the owner can enter the code and use the same link.


async def _spent(sign_in, token: str) -> bool:
    jti = jose_jwt.get_unverified_claims(token)["jti"]
    return bool(await sign_in.pool.fetchval("SELECT count(*) FROM token_blacklist WHERE jti = ?", jti))


@pytest.mark.asyncio
async def test_link_to_an_mfa_account_asks_for_the_code_and_stays_unspent(sign_in, monkeypatch):
    secret = await enable_mfa_for(sign_in.user_id, monkeypatch)
    refused = await sign_in.submit()
    assert (refused.status_code, refused.json()["detail"]["code"]) == (401, "mfa_required"), refused.text
    assert not await _spent(sign_in, sign_in.token)
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0
    assert (await sign_in.submit(mfa_token=pyotp.TOTP(secret).now())).status_code == 200
    assert await _spent(sign_in, sign_in.token)


@pytest.mark.asyncio
async def test_wrong_code_is_refused_unspent_and_a_backup_code_works_once(sign_in, monkeypatch):
    await enable_mfa_for(sign_in.user_id, monkeypatch)
    wrong = await sign_in.submit(mfa_token="000000")
    assert (wrong.status_code, wrong.json()["detail"]["code"]) == (401, "mfa_invalid"), wrong.text
    assert not await _spent(sign_in, sign_in.token)
    assert (await sign_in.submit(mfa_token=" backup-code-1 ")).status_code == 200  # spaces around it are dropped
    again = await sign_in.submit(token=sign_in.new_link(), mfa_token="backup-code-1")
    assert (again.status_code, again.json()["detail"]["code"]) == (401, "mfa_invalid"), again.text


@pytest.mark.asyncio
async def test_spent_link_of_an_mfa_account_is_refused_before_the_code_step(sign_in, monkeypatch):
    # A used link must never be a way to test codes: it is answered as a used link whatever code comes with it.
    secret = await enable_mfa_for(sign_in.user_id, monkeypatch)
    assert (await sign_in.submit(mfa_token=pyotp.TOTP(secret).now())).status_code == 200
    for code in (None, "000000"):
        reused = await sign_in.submit(mfa_token=code)
        assert (reused.status_code, reused.json()) == (400, {"detail": "Invalid magic link token"})


@pytest.mark.asyncio
async def test_a_failed_mfa_lookup_on_a_link_fails_closed(sign_in, monkeypatch):
    # Injected below the service: its status read answers "MFA off" on an error unless it is asked strictly.
    async def _down(self, user_id):
        raise OSError("database is down")

    monkeypatch.setattr(AuthnzMfaRepo, "get_mfa_status_row", _down)
    refused = await sign_in.submit()
    assert refused.status_code == 503 and "access_token" not in refused.json()
    assert not await _spent(sign_in, sign_in.token)
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0


@pytest.mark.asyncio
async def test_a_secret_that_cannot_be_read_fails_closed(sign_in, monkeypatch):
    secret = await enable_mfa_for(sign_in.user_id, monkeypatch)

    async def _down(self, user_id):
        raise OSError("database is down")

    monkeypatch.setattr(AuthnzMfaRepo, "get_encrypted_totp_secret", _down)
    refused = await sign_in.submit(mfa_token=pyotp.TOTP(secret).now())
    assert refused.status_code == 503 and "access_token" not in refused.json()
    assert not await _spent(sign_in, sign_in.token)
    assert await sign_in.pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", sign_in.user_id) == 0


@pytest.mark.asyncio
async def test_the_code_step_is_limited_per_account_before_the_code_is_checked(sign_in, monkeypatch):
    secret = await enable_mfa_for(sign_in.user_id, monkeypatch)
    monkeypatch.setenv("RG_ENABLED", "1")
    asked: list[tuple[str, str]] = []

    async def _refuse(request, *, op_id):
        asked.append((request.entity, request.tags["policy_id"]))
        return SimpleNamespace(allowed=False, retry_after=42), None

    sign_in.app.state.rg_governor = SimpleNamespace(reserve=_refuse)
    refused = await sign_in.submit(mfa_token=pyotp.TOTP(secret).now())  # the right code, and still refused
    assert (refused.status_code, refused.headers.get("Retry-After")) == (429, "42"), refused.text
    assert asked == [(f"user:{sign_in.user_id}", "authnz.mfa.login")]
    assert not await _spent(sign_in, sign_in.token)
    no_code = await sign_in.submit()  # asking which accounts need a code spends nothing of that limit
    assert no_code.json()["detail"]["code"] == "mfa_required" and len(asked) == 1
