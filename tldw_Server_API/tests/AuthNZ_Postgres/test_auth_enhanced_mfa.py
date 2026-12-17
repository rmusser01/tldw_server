from types import SimpleNamespace
import os
import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings


@pytest.mark.asyncio
async def test_mfa_setup_and_verify_roundtrip_pg(monkeypatch, setup_test_database):
    """MFA must only work on PostgreSQL.

    This test runs in the AuthNZ_Postgres suite, which requires a real
    PostgreSQL DSN via TEST_DATABASE_URL/DATABASE_URL. No monkeypatching of
    backend detection is allowed here.
    """
    # Enforce multi-user mode; DATABASE_URL is set by setup_test_database
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()

    enabled: list[bool] = []

    # Stub MFA + Email services by preloading modules (behavioral unit-style)
    class _StubMFA:
        def generate_secret(self) -> str:
            return "SECRETPAD"

        def generate_totp_uri(self, secret: str, username: str) -> str:
            return f"otpauth://totp/{username}?secret={secret}&issuer=TLDW"

        def generate_qr_code(self, totp_uri: str) -> bytes:
            return b"PNGDATA"

        def generate_backup_codes(self):

            return ["code1", "code2", "code3"]

        def totp_step(self, secret: str, token: str) -> int | None:
            return 1 if token == "000000" else None

        async def record_totp_step(self, user_id: int, step: int, *, conn) -> bool:
            return True

        async def enable_mfa(self, user_id: int, secret: str, backup_codes: list[str], *, conn=None) -> bool:
            enabled.append(conn is not None)  # the write joins the route's transaction
            return True

        async def get_user_mfa_status(self, user_id: int):
            return {"enabled": False}

    class _StubEmail:
        async def send_mfa_enabled_email(self, to_email: str, username: str, ip_address: str):
            return True

    class _StubSessionManager:
        """Minimal ephemeral storage stub to satisfy MFA cache requirements."""

        def __init__(self) -> None:
            # Non-None redis_client signals cache availability to the guard.
            self.redis_client = object()
            self._values: dict[str, str] = {}

        async def initialize(self) -> None:  # pragma: no cover - defensive parity
            return None

        async def store_ephemeral_value(self, key: str, value: str, ttl_seconds: int) -> None:
            self._values[key] = value

        async def get_ephemeral_value(self, key: str):
            return self._values.get(key)

        async def delete_ephemeral_value(self, key: str) -> None:
            self._values.pop(key, None)

    import sys, types

    # The account the route reads: its row is locked and its password checked on the route's transaction.
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    pool = await get_db_pool()
    assert await ensure_authnz_core_tables_pg(pool)
    password = "Alice-Pass-2026!"
    user_id = await create_authnz_test_user(
        pool, username="alice", email="alice@example.com", password_hash=hash_password(password)
    )
    alice = User(id=user_id, username="alice", email="alice@example.com", is_active=True)

    # monkeypatch.setitem puts the real modules back afterwards (TASK-15687: the stubs used to stay).
    mfa_stub = types.ModuleType("mfa_service")
    setattr(mfa_stub, "get_mfa_service", lambda: _StubMFA())
    monkeypatch.setitem(sys.modules, 'tldw_Server_API.app.core.AuthNZ.mfa_service', mfa_stub)
    email_stub = types.ModuleType("email_service")
    setattr(email_stub, "get_email_service", lambda: _StubEmail())
    monkeypatch.setitem(sys.modules, 'tldw_Server_API.app.core.AuthNZ.email_service', email_stub)

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    session_manager = _StubSessionManager()

    # Unit-style call: setup_mfa (allowed only because PG is real)
    res = await auth.setup_mfa(
        current_user=alice,
        db=SimpleNamespace(),
        session_manager=session_manager,
    )
    assert res.secret == "SECRETPAD"
    assert res.qr_code.startswith("data:image/png;base64,")
    assert len(res.backup_codes) >= 2

    # Unit-style call: verify_mfa_setup
    req = SimpleNamespace(headers={"X-MFA-Secret": res.secret}, client=SimpleNamespace(host="127.0.0.1"))
    with pytest.raises(HTTPException) as refused:  # a session alone does not turn MFA on (TASK-15680)
        await auth.verify_mfa_setup(
            data=auth.MFAVerifyRequest(token="000000"),
            request=req,
            current_user=alice,
            session_manager=session_manager,
            db_pool=pool,
        )
    assert (refused.value.status_code, refused.value.detail["code"]) == (403, "current_password_required")
    assert enabled == []
    out = await auth.verify_mfa_setup(
        data=auth.MFAVerifyRequest(token="000000", current_password=password),
        request=req,
        current_user=alice,
        session_manager=session_manager,
        db_pool=pool,
    )
    assert out.get("message")
    assert len(out.get("backup_codes", [])) >= 2
    assert enabled == [True]

    reset_settings()
