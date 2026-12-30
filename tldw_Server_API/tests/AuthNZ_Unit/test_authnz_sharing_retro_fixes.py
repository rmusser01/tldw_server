"""Regression tests for AuthNZ & Sharing retro Important findings (TASK-17902)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import auth as auth_endpoints
from tldw_Server_API.app.core.AuthNZ import auth_governor as auth_governor_mod
from tldw_Server_API.app.core.AuthNZ import reset_admin_password
from tldw_Server_API.app.core.AuthNZ.auth_governor import AuthGovernor
from tldw_Server_API.app.core.AuthNZ.data_subject_request_schema import DataSubjectRequestSchema
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.federation import oidc_metadata as oidc_metadata_mod
from tldw_Server_API.app.core.AuthNZ.federation.oidc_metadata import OIDCMetadataCache
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.exceptions import MembershipReadError, SchemaReadinessError
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.services.jobs_worker import (
    _bounded_optimization_error,
)
from tldw_Server_API.app.core.Sharing.unified_share_audit import UnifiedShareAuditWriter

pytestmark = pytest.mark.unit


# --- #4803: OIDCMetadataCache forced refresh failure preserves cache & enforces cooldown ---


@pytest.mark.asyncio
async def test_oidc_forced_refresh_failure_preserves_cache_and_throttles_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1000.0
    monkeypatch.setattr(oidc_metadata_mod, "monotonic", lambda: now)

    cache = OIDCMetadataCache()
    calls = 0
    initial = {"keys": [{"kty": "RSA", "kid": "k1", "n": "n1", "e": "AQAB"}]}
    rotated = {"keys": [{"kty": "RSA", "kid": "k2", "n": "n2", "e": "AQAB"}]}

    async def _initial_load() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return initial

    value, warm = await cache.read(("jwks", "https://issuer.example"), _initial_load)
    assert value is initial
    assert warm is False
    assert calls == 1

    async def _failing_load() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise RuntimeError("upstream jwks unavailable")

    # Forced refresh fails, propagating the error to the triggering caller...
    with pytest.raises(RuntimeError, match="upstream jwks unavailable"):
        await cache.read(("jwks", "https://issuer.example"), _failing_load, refresh=initial)
    assert calls == 2

    # ...but preserves the unexpired cached JWKS for normal reads...
    preserved, warm2 = await cache.read(("jwks", "https://issuer.example"), _failing_load)
    assert preserved is initial
    assert warm2 is True
    assert calls == 2

    # ...and applies the refresh_after cooldown so immediate forced refreshes do not hammer upstream.
    throttled, warm3 = await cache.read(("jwks", "https://issuer.example"), _failing_load, refresh=initial)
    assert throttled is initial
    assert warm3 is True
    assert calls == 2

    # Once the cooldown expires, a forced refresh retries and updates the cache.
    now += oidc_metadata_mod._REFRESH_COOLDOWN_SECONDS + 1.0

    async def _recovered_load() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return rotated

    refreshed, warm4 = await cache.read(("jwks", "https://issuer.example"), _recovered_load, refresh=initial)
    assert refreshed is rotated
    assert warm4 is False
    assert calls == 3


# --- #4792: AuthGovernor does not swallow ValueError under fail_open=True ---


@pytest.mark.asyncio
async def test_auth_governor_does_not_fail_open_on_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    principal = AuthPrincipal(
        kind="api_key",
        user_id=1,
        api_key_id=42,
        subject=None,
        token_type="api_key",  # nosec B106 - non-secret principal token_type enum value
        jti=None,
        roles=[],
        permissions=[],
        is_admin=False,
        org_ids=[],
        team_ids=[],
    )

    gov = AuthGovernor()
    # Real is_key_over_budget raises ValueError on mismatched preloaded limits even under AUTH_BUDGET_FAIL_OPEN=1.
    monkeypatch.setenv("AUTH_BUDGET_FAIL_OPEN", "1")
    with pytest.raises(ValueError, match="limits"):
        await gov.check_llm_budget_for_api_key(principal, 42, limits={"id": 99})

    async def _mismatch(_api_key_id: int, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("limits belong to a different api key")

    monkeypatch.setattr(auth_governor_mod, "is_key_over_budget", _mismatch)
    with pytest.raises(ValueError, match="different api key"):
        await gov.check_llm_budget_for_api_key(principal, 42, fail_open=True, limits={"api_key_id": 99})

    # Non-ValueError transient failures still obey fail_open=True.
    async def _transient(_api_key_id: int, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("transient db blip")

    monkeypatch.setattr(auth_governor_mod, "is_key_over_budget", _transient)
    result = await gov.check_llm_budget_for_api_key(principal, 42, fail_open=True)
    assert result["over"] is False


# --- #4790: DatabasePool.close() clears SQLite paths & DSR schema coalesces failure without N retries ---


@pytest.mark.asyncio
async def test_database_pool_close_clears_sqlite_paths_and_dsr_schema_rejects_uninitialized(tmp_path: Path) -> None:
    db_path = tmp_path / "auth.db"
    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{db_path}"))
    await pool.initialize()
    assert pool.db_path is not None
    assert pool._sqlite_fs_path is not None

    await pool.close()
    assert pool.db_path is None
    assert pool._sqlite_fs_path is None
    assert pool._sqlite_uri is False
    assert pool._initialized is False

    with pytest.raises(SchemaReadinessError, match="not initialized"):
        await pool.data_subject_requests_schema.ensure(pool)
    assert pool.data_subject_requests_schema._ready is False


@pytest.mark.asyncio
async def test_dsr_schema_coalesced_failure_does_not_amplify_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = DataSubjectRequestSchema()
    started = asyncio.Event()
    release = asyncio.Event()
    attempts = 0

    class _FakePool:
        _initialized = True
        data_subject_requests_schema = schema

    async def _flaky_prepare(_pool: Any) -> None:
        nonlocal attempts
        attempts += 1
        started.set()
        await release.wait()
        if attempts == 1:
            raise SchemaReadinessError("transient schema failure")

    monkeypatch.setattr(DataSubjectRequestSchema, "_prepare", staticmethod(_flaky_prepare))

    pool = cast(Any, _FakePool())
    t1 = asyncio.create_task(schema.ensure(pool))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    t2 = asyncio.create_task(schema.ensure(pool))
    t3 = asyncio.create_task(schema.ensure(pool))
    await asyncio.sleep(0)
    release.set()

    results = await asyncio.gather(t1, t2, t3, return_exceptions=True)
    assert all(isinstance(r, SchemaReadinessError) for r in results)
    assert attempts == 1
    assert schema._ready is False

    # A subsequent retry after the failure still recovers cleanly.
    await schema.ensure(pool)
    assert attempts == 2
    assert schema._ready is True


@pytest.mark.asyncio
async def test_dsr_schema_recovers_after_leader_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    schema = DataSubjectRequestSchema()
    started = asyncio.Event()
    attempts = 0

    class _FakePool:
        _initialized = True
        data_subject_requests_schema = schema

    async def _cancellable_prepare(_pool: Any) -> None:
        nonlocal attempts
        attempts += 1
        started.set()
        if attempts == 1:
            await asyncio.sleep(10)

    monkeypatch.setattr(DataSubjectRequestSchema, "_prepare", staticmethod(_cancellable_prepare))
    pool = cast(Any, _FakePool())

    leader = asyncio.create_task(schema.ensure(pool))
    await asyncio.wait_for(started.wait(), timeout=1.0)
    waiter = asyncio.create_task(schema.ensure(pool))
    await asyncio.sleep(0)

    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader
    # Surviving waiter automatically takes over and succeeds without raising CancelledError.
    await asyncio.wait_for(waiter, timeout=1.0)
    assert attempts == 2
    assert schema._ready is True


# --- #4789: reset_user_password initializes TokenBlacklist before opening write transaction ---


@pytest.mark.asyncio
async def test_reset_user_password_initializes_token_blacklist_before_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    class _FakeTx:
        async def __aenter__(self) -> object:
            order.append("tx.enter")
            return object()

        async def __aexit__(self, *_a: Any) -> bool:
            order.append("tx.exit")
            return False

    class _FakePool:
        def transaction(self) -> _FakeTx:
            return _FakeTx()

    class _FakeUsersDB:
        db_pool = _FakePool()

        async def get_user_by_username(self, username: str) -> dict[str, Any]:
            return {"id": 7, "username": username, "role": "admin"}

    class _FakeBlacklist:
        async def initialize(self) -> None:
            order.append("blacklist.initialize")

    async def _fake_replace(*_args: Any, **_kwargs: Any) -> None:
        order.append("replace_password_and_revoke_sessions")

    monkeypatch.setattr(reset_admin_password, "get_settings", lambda: Settings(AUTH_MODE="multi_user"))
    monkeypatch.setattr(reset_admin_password, "get_users_db", AsyncMock(return_value=_FakeUsersDB()))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist",
        lambda: _FakeBlacklist(),
    )
    monkeypatch.setattr(reset_admin_password, "replace_password_and_revoke_sessions", _fake_replace)
    monkeypatch.setattr(reset_admin_password, "clear_lock", AsyncMock(return_value=None))

    password = PasswordService().generate_secure_password(length=24, username="admin")
    ok = await reset_admin_password.reset_user_password("admin", password)
    assert ok is True
    assert order == [
        "blacklist.initialize",
        "tx.enter",
        "replace_password_and_revoke_sessions",
        "tx.exit",
    ]


# --- #4785: Generated passwords deterministically pass PasswordService strength validation ---


def test_generated_passwords_pass_strength_validation() -> None:
    svc = PasswordService()
    for _ in range(50):
        pw = svc.generate_secure_password(length=24, username="pgretention")
        svc.validate_password_strength(pw, username="pgretention")


# --- #4782: _build_scope_claims catches MembershipReadError cleanly ---


@pytest.mark.asyncio
async def test_build_scope_claims_catches_membership_read_error(monkeypatch: pytest.MonkeyPatch) -> None:
    err = MembershipReadError()

    async def _fail(_user_id: int) -> list[dict[str, Any]]:
        raise err

    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.orgs_teams.list_active_scope_memberships_for_user",
        _fail,
    )
    assert await auth_endpoints._build_scope_claims(99) == {}


# --- #4780: Prompt Studio _bounded_optimization_error marks HTTP 503 RBAC outages retryable ---


def test_prompt_studio_bounded_optimization_error_retries_http_503() -> None:
    err_503 = _bounded_optimization_error(HTTPException(status_code=503, detail="Unable to resolve permissions"))
    assert err_503.retryable is True
    assert err_503.failure_code == "auth_service_unavailable"

    err_403 = _bounded_optimization_error(HTTPException(status_code=403, detail="Forbidden"))
    assert err_403.retryable is False


# --- #4768: UnifiedShareAuditWriter.initialize serializes first-use & recovers from transient errors ---


@pytest.mark.asyncio
async def test_unified_share_audit_writer_initialize_serializes_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = UnifiedShareAuditWriter(db_path=str(tmp_path / "share_audit.db"))
    compat_started = asyncio.Event()
    release_compat = asyncio.Event()
    compat_calls = 0
    service_init_calls = 0

    real_service_init = writer._service.initialize
    real_ensure_compat = writer._ensure_compatibility_state

    async def _counting_service_init(*args: Any, **kwargs: Any) -> Any:
        nonlocal service_init_calls
        service_init_calls += 1
        return await real_service_init(*args, **kwargs)

    async def _controlled_compat() -> None:
        nonlocal compat_calls
        compat_calls += 1
        if compat_calls == 1:
            raise RuntimeError("transient sqlite lock")
        compat_started.set()
        await release_compat.wait()
        await real_ensure_compat()

    monkeypatch.setattr(writer._service, "initialize", _counting_service_init)
    monkeypatch.setattr(writer, "_ensure_compatibility_state", _controlled_compat)

    try:
        # 1. Transient failure in _ensure_compatibility_state leaves _initialized=False (no lock-out).
        with pytest.raises(RuntimeError, match="transient sqlite lock"):
            await writer.initialize()
        assert writer._initialized is False
        assert writer._service_started is True
        assert service_init_calls == 1

        # 2. Concurrent callers serialize behind _init_lock until compatibility setup finishes.
        t1 = asyncio.create_task(writer.initialize())
        await asyncio.wait_for(compat_started.wait(), timeout=2.0)
        t2 = asyncio.create_task(writer.initialize())
        await asyncio.sleep(0)
        assert not t2.done()
        assert writer._initialized is False

        release_compat.set()
        await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
        assert writer._initialized is True
        assert service_init_calls == 1
        assert compat_calls == 2
    finally:
        await writer.stop()
    assert writer._initialized is False
    assert writer._service_started is False


@pytest.mark.asyncio
async def test_unified_share_audit_writer_stop_serializes_with_in_flight_initialize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = UnifiedShareAuditWriter(db_path=str(tmp_path / "share_audit_stop.db"))
    compat_started = asyncio.Event()
    release_compat = asyncio.Event()
    real_ensure_compat = writer._ensure_compatibility_state

    async def _gated_compat() -> None:
        compat_started.set()
        await release_compat.wait()
        await real_ensure_compat()

    monkeypatch.setattr(writer, "_ensure_compatibility_state", _gated_compat)

    init_task = asyncio.create_task(writer.initialize())
    await asyncio.wait_for(compat_started.wait(), timeout=2.0)
    stop_task = asyncio.create_task(writer.stop())
    await asyncio.sleep(0)
    assert not stop_task.done()

    release_compat.set()
    await asyncio.wait_for(asyncio.gather(init_task, stop_task), timeout=2.0)
    assert writer._initialized is False
    assert writer._service_started is False
