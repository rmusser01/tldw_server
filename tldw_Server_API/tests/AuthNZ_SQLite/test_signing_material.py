"""Server signing KDF reuse across real AuthNZ request paths."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import threading
from collections import Counter

import pytest
from fastapi import FastAPI, Request
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_jwt_service_dep
from tldw_Server_API.app.core.AuthNZ import crypto_utils, mfa_service
from tldw_Server_API.app.core.AuthNZ.api_key_manager import get_api_key_manager, reset_api_key_manager
from tldw_Server_API.app.core.AuthNZ.csrf_protection import CSRFProtectionMiddleware, CSRFTokenManager
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService, get_jwt_service
from tldw_Server_API.app.core.AuthNZ.key_resolution import resolve_api_key_by_hash
from tldw_Server_API.app.core.AuthNZ.session_manager import SessionManager, get_session_manager
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.Utils.app_services import app_services
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
_PRIMARY = "fixture-primary-" * 4
_SECONDARY = "fixture-secondary-" * 4
_NEXT = "fixture-replacement-" * 4
_KDF = hashlib.pbkdf2_hmac


def _expected(*secrets: str) -> list[bytes]:
    keys = []
    for secret in secrets:
        source = secret.encode()
        salt = hashlib.sha256(b"tldw_authnz_hmac_kdf_v2:" + hashlib.sha256(source).digest()).digest()
        for variant in (salt, b"tldw_authnz_hmac_kdf_v1"):
            keys.append(_KDF("sha256", source, variant, 100_000, dklen=32))
    return keys


@pytest.fixture
async def signing_context(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'signing.db'}")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JWT_SECRET_KEY", _PRIMARY)
    monkeypatch.setenv("JWT_SECONDARY_SECRET", _SECONDARY)
    monkeypatch.setenv("SESSION_ENCRYPTION_KEY", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
    monkeypatch.setenv("CSRF_BIND_TO_USER", "true")
    monkeypatch.setenv("CSRF_ENABLED", "true")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("API_KEY_PEPPER", raising=False)
    monkeypatch.setattr(mfa_service, "_mfa_service", None)
    reset_settings()
    await reset_api_key_manager()
    pool = await get_db_pool()
    user_id = await create_authnz_test_user(pool, username="signing", email="signing@example.com")
    try:
        yield pool, user_id
    finally:
        await reset_api_key_manager()
        reset_settings()


@pytest.fixture
def signing_calls(monkeypatch):
    """Count only server KDFs, independently of per-presented-credential work."""
    calls = []

    def tracked(name, source, salt, iterations, **kwargs):
        result = _KDF(name, source, salt, iterations, **kwargs)
        if iterations == 100_000 and source in {_PRIMARY.encode(), _SECONDARY.encode(), _NEXT.encode()}:
            calls.append((result, threading.get_ident()))
        return result

    monkeypatch.setattr(hashlib, "pbkdf2_hmac", tracked)
    crypto_utils.reset_hmac_key_cache()
    yield calls
    crypto_utils.reset_hmac_key_cache()


def _assert_once_off_loop(calls, expected):
    assert Counter(key for key, _ in calls) == Counter(expected)
    assert all(worker != threading.get_ident() for _, worker in calls)


async def test_real_session_lookup_accepts_legacy_secondary_and_returns_primary(signing_context, signing_calls):
    pool, user_id = signing_context
    settings = get_settings()
    manager = await asyncio.to_thread(SessionManager, pool, settings)
    await manager.initialize()
    try:
        jwt = await get_jwt_service_dep()
        access = jwt.create_access_token(user_id=user_id, username="signing", role="user")
        refresh = jwt.create_refresh_token(user_id=user_id, username="signing")
        keys = _expected(_PRIMARY, _SECONDARY)
        hashes = [hmac.digest(key, access.encode(), "sha256").hex() for key in keys]
        session = await manager.create_session(user_id, access, refresh)
        await pool.execute("UPDATE sessions SET token_hash = ? WHERE id = ?", hashes[-1], session["session_id"])
        crypto_utils.reset_hmac_key_cache()
        signing_calls.clear()
        for _ in range(2):
            result = await manager.validate_session(access, raise_on_error=True)
            assert result["user_id"] == user_id
            assert jwt.hash_token_candidates(access) == hashes
            assert manager._token_hash_candidates(access) == hashes
            assert (await jwt.verify_token_async(access, "access"))["sub"] == str(user_id)
            assert result["token_hash"] == hashes[0]
        _assert_once_off_loop(signing_calls, keys)
    finally:
        await manager.shutdown()


async def test_secondary_only_rotation_replaces_stale_managers(signing_context, signing_calls, monkeypatch):
    manager = await get_api_key_manager()
    jwt = await get_jwt_service_dep()
    mfa = mfa_service.get_mfa_service()
    assert await get_api_key_manager() is manager
    monkeypatch.setenv("JWT_SECONDARY_SECRET", _NEXT)
    reset_settings()
    replacement = await get_api_key_manager()
    assert replacement is not manager
    assert replacement.settings.JWT_SECONDARY_SECRET == _NEXT
    assert (await get_jwt_service_dep()).settings.JWT_SECONDARY_SECRET == _NEXT
    assert mfa_service.get_mfa_service().settings.JWT_SECONDARY_SECRET == _NEXT
    assert jwt.settings is not replacement.settings and mfa.settings is not replacement.settings
    assert crypto_utils.derive_hmac_key_candidates() == _expected(_PRIMARY, _NEXT)
    _assert_once_off_loop(signing_calls, _expected(_PRIMARY, _SECONDARY, _NEXT))


async def test_concurrent_legacy_api_key_lookups_share_cold_derivations(signing_context, signing_calls):
    pool, user_id = signing_context
    manager = await get_api_key_manager()
    created = await manager.create_api_key(user_id=user_id, name="legacy")
    legacy = "legacy-" + str(created["id"])
    keys = _expected(_PRIMARY, _SECONDARY)
    digest = hmac.digest(keys[-1], legacy.encode(), "sha256").hex()
    await pool.execute("UPDATE api_keys SET key_hash = ? WHERE id = ?", digest, created["id"])
    crypto_utils.reset_hmac_key_cache()
    signing_calls.clear()
    results = await asyncio.gather(*(resolve_api_key_by_hash(legacy) for _ in range(6)))
    assert results == [{"id": created["id"], "user_id": user_id}] * 6
    assert (await manager.validate_api_key(legacy))["id"] == created["id"]
    assert await get_api_key_manager() is manager
    _assert_once_off_loop(signing_calls, keys)


async def test_mfa_and_csrf_binding_share_server_keys(signing_context, signing_calls):
    _, user_id = signing_context
    mfa = mfa_service.get_mfa_service()
    secret = mfa.generate_secret()
    assert await mfa.enable_mfa(user_id, secret, mfa.generate_backup_codes())
    assert await mfa.get_user_totp_secret(user_id) == secret
    refreshed = await mfa.regenerate_backup_codes(user_id)
    assert refreshed and await mfa.verify_backup_code(user_id, refreshed[0])
    keys = _expected(_PRIMARY, _SECONDARY)
    _assert_once_off_loop(signing_calls, keys)
    app = FastAPI()
    app.add_middleware(CSRFProtectionMiddleware)

    @app.get("/bound")
    async def bound(request: Request):
        request.state.user_id = user_id
        return {}

    crypto_utils.reset_hmac_key_cache()
    signing_calls.clear()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client:
        response = await client.get("/bound")
        token = response.headers["x-csrf-token"]
        assert CSRFTokenManager().validate_token(token, token, user_id)
        assert not CSRFTokenManager().validate_token(token, token, user_id + 1)
    _assert_once_off_loop(signing_calls, keys)


async def test_shared_session_manager_honors_primary_change_and_dropped_secondary(
    signing_context, signing_calls, monkeypatch
):
    _, user_id = signing_context
    sessions = await get_session_manager()
    jwt = await get_jwt_service_dep()
    access = jwt.create_access_token(user_id=user_id, username="signing", role="user")
    refresh = jwt.create_refresh_token(user_id=user_id, username="signing")
    await sessions.create_session(user_id, access, refresh)
    monkeypatch.setenv("JWT_SECRET_KEY", _NEXT)
    monkeypatch.delenv("JWT_SECONDARY_SECRET")
    reset_settings()
    assert await sessions.validate_session(access, raise_on_error=True) is None
    keys = _expected(_NEXT)
    assert sessions._token_hash_candidates(access) == [hmac.digest(key, access.encode(), "sha256").hex() for key in keys]
    _assert_once_off_loop(signing_calls, _expected(_PRIMARY, _SECONDARY, _NEXT))


async def test_settings_reset_preserves_explicit_service_injection(signing_context, monkeypatch):
    settings = get_settings()
    jwt = JWTService(settings)
    mfa = mfa_service.MFAService(settings=settings)
    monkeypatch.setattr(app_services(), "jwt_service", jwt)
    monkeypatch.setattr(mfa_service, "_mfa_service", mfa)
    reset_settings()
    assert get_jwt_service() is jwt
    assert mfa_service.get_mfa_service() is mfa
