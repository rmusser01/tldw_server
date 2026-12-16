"""MFA login over HTTP on SQLite: the real request-transaction path.

Regression: ``/auth/mfa/login`` took ``get_db_transaction`` (BEGIN IMMEDIATE) and then
the session manager wrote on a second connection, deadlocking on the SQLite write lock.
"""

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyotp
import pytest
from fastapi.testclient import TestClient
from jose import jwt as jose_jwt

from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo

PASSWORD = "Kq7#vLm2$Zp9wRt"


async def _mfa_user(tmp_path, monkeypatch, *, enabled: bool = True):
    """Return ``(pool, user_id, secret)`` for a fresh SQLite user, with TOTP enabled unless ``enabled`` is False."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("JWT_SECRET_KEY", "test-secret-jwt-key-please-change-1234567890")
    monkeypatch.setenv("TOTP_ENCRYPTION_KEY", "")
    monkeypatch.setenv("CSRF_ENABLED", "false")
    monkeypatch.delenv("REDIS_URL", raising=False)
    # Reach the real get_db_transaction instead of the test-mode adapter.
    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)

    from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB, reset_users_db
    from tldw_Server_API.app.core.Utils.app_services import app_services

    reset_settings()
    app_services().jwt_service = None
    # The MFA service caches its pool; a previous test's would point at another file.
    monkeypatch.setattr(mfa_module, "_mfa_service", None)
    await reset_db_pool()
    await reset_users_db()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    users_db = UsersDB(pool)
    await users_db.initialize()

    user = await users_db.create_user(
        username="mfa-user",
        email="mfa-user@example.com",
        password_hash=PasswordService().hash_password(PASSWORD),
        role="user",
        is_active=True,
        is_verified=True,
        is_superuser=False,
        storage_quota_mb=5120,
        uuid_value=uuid.uuid4(),
    )
    secret = pyotp.random_base32()
    mfa = mfa_module.get_mfa_service()
    await mfa.initialize()
    if enabled:
        assert await mfa.enable_mfa(int(user["id"]), secret, ["backup-code-1"])
    return pool, int(user["id"]), secret


@pytest.mark.asyncio
async def test_mfa_login_http_sqlite(tmp_path, monkeypatch):
    pool, uid, secret = await _mfa_user(tmp_path, monkeypatch)
    sessions = AuthnzSessionsRepo(pool)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        r = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": PASSWORD})
        assert r.status_code in (200, 202), r.text
        body = r.json()
        assert body.get("mfa_required") is True, body
        # The password step alone holds no session row.
        assert await sessions.get_active_sessions_for_user(uid) == []
        r = client.post(
            "/api/v1/auth/mfa/login",
            json={"session_token": body["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
        )
        assert r.status_code == 200, r.text
        tokens = r.json()
        assert tokens["access_token"] and tokens["refresh_token"]
        live = await sessions.get_active_sessions_for_user(uid)
        assert len(live) == 1
        assert live[0]["id"] == jose_jwt.get_unverified_claims(tokens["access_token"])["session_id"]


@pytest.mark.asyncio
async def test_password_step_without_second_factor_evicts_nothing(tmp_path, monkeypatch):
    # With a cap of one, any row the password step created would evict the live session.
    monkeypatch.setenv("MAX_SESSIONS_PER_USER", "1")
    pool, uid, _secret = await _mfa_user(tmp_path, monkeypatch)
    sessions = AuthnzSessionsRepo(pool)
    now = datetime.now(timezone.utc)
    existing = await sessions.create_session_record(
        user_id=uid,
        token_hash="h-existing",
        refresh_token_hash="r-existing",
        encrypted_token="enc",
        encrypted_refresh="enc",
        expires_at=now + timedelta(hours=1),
        refresh_expires_at=now + timedelta(days=1),
        ip_address="127.0.0.1",
        user_agent="pytest",
        device_id=None,
        access_jti="aj-existing",
        refresh_jti="rj-existing",
    )

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        r = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": PASSWORD})
        assert r.status_code == 202, r.text
        assert [row["id"] for row in await sessions.get_active_sessions_for_user(uid)] == [existing]


@pytest.mark.asyncio
async def test_wrong_mfa_code_leaves_the_challenge_usable_and_completion_stores_the_install_id(
    tmp_path, monkeypatch
):
    pool, uid, secret = await _mfa_user(tmp_path, monkeypatch)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        r = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": PASSWORD})
        challenge = r.json()["session_token"]
        wrong = client.post(
            "/api/v1/auth/mfa/login", json={"session_token": challenge, "mfa_token": "000000"}
        )
        assert wrong.status_code == 401 and wrong.json()["detail"] == "Invalid MFA token"
        assert await AuthnzSessionsRepo(pool).get_active_sessions_for_user(uid) == []

        ok = client.post(
            "/api/v1/auth/mfa/login",
            json={"session_token": challenge, "mfa_token": pyotp.TOTP(secret).now()},
            headers={"X-TLDW-Device-Id": "dev-mfa-00001"},
        )
        assert ok.status_code == 200, ok.text
        assert [s["device_id"] for s in await AuthnzSessionsRepo(pool).get_active_sessions_for_user(uid)] == [
            "dev-mfa-00001"
        ]


# Turning MFA on (TASK-15680): a session alone is not enough, the route asks for the password.


def _start_enrolment(client) -> tuple[dict[str, str], str]:
    """Sign in with the password and start MFA setup: (the bearer headers, the TOTP secret)."""
    signed_in = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    headers = {"Authorization": f"Bearer {signed_in.json()['access_token']}"}
    setup = client.post("/api/v1/auth/mfa/setup", headers=headers)
    assert setup.status_code == 200, setup.text
    return headers, setup.json()["secret"]


async def _mfa_is_on(pool, user_id: int) -> bool:
    from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo

    return bool((await AuthnzMfaRepo(pool).get_mfa_status_row(user_id))["two_factor_enabled"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("password_field", "code"),
    [({}, "current_password_required"), ({"current_password": "not-the-password"}, "current_password_invalid")],
    ids=["without-the-password", "with-a-wrong-password"],
)
async def test_turning_mfa_on_is_refused(tmp_path, monkeypatch, password_field, code):
    pool, uid, _unused = await _mfa_user(tmp_path, monkeypatch, enabled=False)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers, secret = _start_enrolment(client)
        refused = client.post(
            "/api/v1/auth/mfa/verify", headers=headers, json={"token": pyotp.TOTP(secret).now(), **password_field}
        )
        assert (refused.status_code, refused.json()["detail"]["code"]) == (403, code), refused.text
        assert not await _mfa_is_on(pool, uid)


@pytest.mark.asyncio
async def test_turning_mfa_on_is_refused_for_a_locked_account_before_the_password_is_looked_at(tmp_path, monkeypatch):
    # The route itself takes the identity-write guard, first: a wrong password on a locked account answers 423,
    # not 403. (A lock set after the sign-in, as a take-back's is; the session is not what stops this request.)
    pool, uid, _unused = await _mfa_user(tmp_path, monkeypatch, enabled=False)
    from tldw_Server_API.app.core.AuthNZ import account_lock
    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers, secret = _start_enrolment(client)

        async def _locked(_connection, *, backend, user_id):
            return {"security_locked_at": "2026-11-30T00:00:00+00:00", "credentials_valid_after": None}

        monkeypatch.setattr(account_lock, "read_lock_state_for_identity_write", _locked)
        refused = client.post(
            "/api/v1/auth/mfa/verify",
            headers=headers,
            json={"token": pyotp.TOTP(secret).now(), "current_password": "not-the-password"},
        )
        assert (refused.status_code, refused.json()["detail"]["code"]) == (423, "account_locked"), refused.text
        assert not await _mfa_is_on(pool, uid)


@pytest.mark.asyncio
async def test_turning_mfa_on_with_the_password_works(tmp_path, monkeypatch):
    pool, uid, _unused = await _mfa_user(tmp_path, monkeypatch, enabled=False)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers, secret = _start_enrolment(client)
        done = client.post(
            "/api/v1/auth/mfa/verify",
            headers=headers,
            json={"token": pyotp.TOTP(secret).now(), "current_password": PASSWORD},
        )
        assert done.status_code == 200, done.text
        assert await _mfa_is_on(pool, uid)


@pytest.mark.asyncio
async def test_turning_mfa_on_succeeds_when_the_mail_fails(tmp_path, monkeypatch):
    pool, uid, _unused = await _mfa_user(tmp_path, monkeypatch, enabled=False)
    from tldw_Server_API.app.core.AuthNZ import email_service as email_service_module

    asked: list[str] = []

    async def _smtp_down(self, *, to_email, **_kwargs):
        asked.append(to_email)
        raise RuntimeError("smtp down")

    monkeypatch.setattr(email_service_module.EmailService, "send_mfa_enabled_email", _smtp_down)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers, secret = _start_enrolment(client)
        done = client.post(
            "/api/v1/auth/mfa/verify",
            headers=headers,
            json={"token": pyotp.TOTP(secret).now(), "current_password": PASSWORD},
        )
        assert done.status_code == 200, done.text
        assert asked == ["mfa-user@example.com"] and await _mfa_is_on(pool, uid)


# The wrong-password limit on the two MFA routes (TASK-15641).

TOO_MANY_PASSWORDS = "Too many wrong passwords. Try again later."


def _sign_in(client) -> dict[str, str]:
    signed_in = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": PASSWORD})
    assert signed_in.status_code == 200, signed_in.text
    return {"Authorization": f"Bearer {signed_in.json()['access_token']}"}


@pytest.mark.asyncio
async def test_mfa_verify_counts_wrong_passwords(tmp_path, monkeypatch):
    """Five wrong passwords, then the check is refused, also for the right password. A request without a
    password is still told that one is needed."""
    pool, uid, _unused = await _mfa_user(tmp_path, monkeypatch, enabled=False)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers, secret = _start_enrolment(client)

        def _verify(**password_field):
            return client.post(
                "/api/v1/auth/mfa/verify", headers=headers, json={"token": pyotp.TOTP(secret).now(), **password_field}
            )

        wrong = [_verify(current_password="not-the-password") for _ in range(5)]
        sixth = _verify(current_password=PASSWORD)
        without = _verify()
        assert [(r.status_code, r.json()["detail"]["code"]) for r in wrong] == [(403, "current_password_invalid")] * 5
        assert (sixth.status_code, sixth.json()["detail"]) == (
            429,
            {"code": "current_password_rate_limited", "message": TOO_MANY_PASSWORDS},
        )
        assert 1 <= int(sixth.headers["Retry-After"]) <= 900
        assert (without.status_code, without.json()["detail"]["code"]) == (403, "current_password_required")
        assert not await _mfa_is_on(pool, uid)


@pytest.mark.asyncio
async def test_mfa_disable_counts_wrong_passwords(tmp_path, monkeypatch):
    """A wrong password is answered 401 (it was an unhandled error) and counted; then the check is refused."""
    await _mfa_user(tmp_path, monkeypatch, enabled=False)

    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers = _sign_in(client)

        def _disable(password: str):
            return client.post("/api/v1/auth/mfa/disable", headers=headers, data={"password": password})

        wrong = [_disable("not-the-password") for _ in range(5)]
        sixth = _disable(PASSWORD)
        assert [(r.status_code, r.json()) for r in wrong] == [(401, {"detail": "Invalid credentials"})] * 5
        assert (sixth.status_code, sixth.json()) == (429, {"detail": TOO_MANY_PASSWORDS})
        assert 1 <= int(sixth.headers["Retry-After"]) <= 900


@pytest.mark.asyncio
async def test_mfa_disable_with_the_password_works(tmp_path, monkeypatch):
    """The write joins the request's transaction: on a connection of its own SQLite refused it (database is locked)."""
    pool, uid, secret = await _mfa_user(tmp_path, monkeypatch, enabled=False)

    from tldw_Server_API.app.core.AuthNZ.mfa_service import get_mfa_service
    from tldw_Server_API.app.main import app

    with TestClient(app) as client:
        headers = _sign_in(client)
        assert await get_mfa_service().enable_mfa(uid, secret, ["backup-code-1"])
        done = client.post("/api/v1/auth/mfa/disable", headers=headers, data={"password": PASSWORD})
        assert (done.status_code, done.json()) == (200, {"message": "MFA has been disabled"}), done.text
        assert not await _mfa_is_on(pool, uid)


@pytest.mark.asyncio
async def test_the_mfa_service_follows_the_current_pool(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.main import app

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    await _mfa_user(tmp_path / "a", monkeypatch)
    stale = mfa_module.get_mfa_service()
    await _mfa_user(tmp_path / "b", monkeypatch, enabled=False)
    monkeypatch.setattr(mfa_module, "_mfa_service", stale)

    assert mfa_module.get_mfa_service().db_pool is await get_db_pool()
    with TestClient(app) as client:
        r = client.post("/api/v1/auth/login", data={"username": "mfa-user", "password": PASSWORD})
    assert r.status_code == 200 and "access_token" in r.json()
