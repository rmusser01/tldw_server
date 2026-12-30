import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Response
from pydantic import ValidationError
from starlette.requests import Request

from tldw_Server_API.app.core.AuthNZ.interactive_session import InteractiveSession
from tldw_Server_API.app.core.AuthNZ.lockout_tracker import (
    build_login_client_lockout_key,
    validate_login_client_lockout_key,
)
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

pytestmark = pytest.mark.unit


def test_login_client_lockout_key_has_stable_known_vector():
    assert build_login_client_lockout_key("203.0.113.9", " Alice@Example.COM ") == (
        "login-client-v1:5573603ba3e0013f1788b2e3e4b7d67553500401252965ad3f2189a1a352b014"
    )


def test_login_client_lockout_key_normalizes_identifier_but_preserves_aliases():
    by_email = build_login_client_lockout_key("2001:db8::9", " USER@example.com ")
    assert by_email == build_login_client_lockout_key("2001:db8::9", "user@example.com")
    assert by_email != build_login_client_lockout_key("2001:db8::9", "user")
    assert build_login_client_lockout_key(None, "user").startswith("login-client-v1:")


@pytest.mark.parametrize(
    "value",
    [None, "", "login-client-v1:", "login-client-v1:" + "A" * 64,
     "login-client-v2:" + "a" * 64, "login-client-v1:" + "a" * 63,
     "login-client-v1:" + "g" * 64],
)
def test_validated_login_client_lockout_key_rejects_noncanonical_values(value):
    assert validate_login_client_lockout_key(value) is None


def test_auth_request_client_ip_uses_unknown_for_invalid_physical_peer(monkeypatch):
    monkeypatch.setenv("AUTH_TRUST_X_FORWARDED_FOR", "true")
    monkeypatch.setenv("AUTH_TRUSTED_PROXY_IPS", "10.0.0.0/8")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": [(b"x-forwarded-for", b"198.51.100.77, 10.1.2.3")],
        "client": ("testclient", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }

    assert auth._auth_request_client_ip(Request(scope)) == "unknown"


@pytest.mark.asyncio
async def test_org_bootstrap_uses_atomic_owner_creation(monkeypatch):
    import tldw_Server_API.app.api.v1.endpoints.auth as auth
    import tldw_Server_API.app.core.AuthNZ.database as database_module
    import tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo as repo_module

    observed = {}

    async def _no_memberships(_user_id):
        return []

    async def _pool():
        return object()

    class _Repo:
        def __init__(self, *, db_pool):
            observed["pool"] = db_pool

        async def create_personal_organization_if_needed(self, **kwargs):
            observed["kwargs"] = kwargs
            return {"id": 11}

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.orgs_teams.list_active_scope_memberships_for_user", _no_memberships)
    monkeypatch.setattr(database_module, "get_db_pool", _pool)
    monkeypatch.setattr(repo_module, "AuthnzOrgsTeamsRepo", _Repo)

    await auth._ensure_user_org_membership(7, "alice")

    assert observed["kwargs"]["name"] == "alice Workspace"
    assert observed["kwargs"]["owner_user_id"] == 7
    assert observed["kwargs"]["context"].trusted_reason.value == "bootstrap"


@pytest.mark.asyncio
async def test_is_mfa_backend_supported_prefers_mfa_service_capability(monkeypatch):
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _Svc:
        def __init__(self):
            self.init_calls = 0

        async def initialize(self):
            self.init_calls += 1

        def supports_backend(self):
            return True

    svc = _Svc()

    async def _should_not_be_called():
        raise AssertionError("is_postgres_backend fallback should not be used when service supports_backend exists")

    monkeypatch.setattr(auth, "_get_mfa_service", lambda: svc)
    monkeypatch.setattr(auth, "is_postgres_backend", _should_not_be_called)

    assert await auth._is_mfa_backend_supported() is True
    assert svc.init_calls == 1


@pytest.mark.asyncio
async def test_reset_password_weak_and_success(monkeypatch):
    reset_settings()
    # Stub DB adapter expected by endpoint (fetchval/execute/commit)
    class _StubDB:
        async def fetchval(self, *args, **kwargs):
            return None

        async def execute(self, query, *args, **kwargs):
            # The account-lock read (security_locked_at, credentials_valid_after): not locked.
            row = (None, None) if "security_locked_at" in str(query) else (1, None)

            class _C:
                rowcount = 1

                lastrowid = 1
                rowcount = 1  # the reset's compare-and-set on the token claims one row

                async def fetchone(self):
                    # Simulate existing reset token record
                    return row

            return _C()

        async def commit(self):
            return True

    class _StubJWT:
        def verify_token(self, token: str, token_type: str | None = None):
            return {"sub": 42}

        def hash_token_candidates(self, token: str) -> list[str]:
            return ["htok"]

        def hash_token(self, token: str) -> str:
            return "htok"

    class _StubPwd:
        def __init__(self, weak: bool = False):
            self.weak = weak
        def validate_password_strength(self, new_password: str, username: str | None = None):
            if self.weak:
                from tldw_Server_API.app.core.AuthNZ.exceptions import WeakPasswordError
                raise WeakPasswordError("Password too weak")
        async def check_password_history(self, *args, **kwargs) -> bool:
            return True

        def hash_password(self, pwd: str) -> str:
            return "HASHED"

    import tldw_Server_API.app.api.v1.endpoints.auth as _auth

    async def _fake_is_pg() -> bool:
        return False

    revoked: list[tuple] = []

    class _StubBlacklist:
        async def revoke_all_user_tokens(self, *args, **_kwargs):
            revoked.append(args)
            return 0

    monkeypatch.setattr(_auth, "is_postgres_backend", _fake_is_pg)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: _StubBlacklist())

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/reset-password",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    # Weak password
    with pytest.raises(ValidationError):
        await _auth.reset_password(
            data=_auth.ResetPasswordRequest(token="tok", new_password="weak"),
            request=request,
            rg=(True, None),
            db=_StubDB(),
            jwt_service=_StubJWT(),
            password_service=_StubPwd(weak=True),
        )

    # Success path
    request_data = _auth.ResetPasswordRequest(token="tok", new_password="Strong@12345")
    out = await _auth.reset_password(
        data=request_data,
        request=request,
        rg=(True, None),
        db=_StubDB(),
        jwt_service=_StubJWT(),
        password_service=_StubPwd(weak=False),
    )
    assert "success" in out.get("message", "").lower()
    # No request transaction owns an after-commit scope here, so the revoke runs inside the call.
    assert revoked == [(42, "Password reset")]

    async def _lost_claim(*args, **kwargs):
        raise _auth._auth_service.InvalidPasswordReset()

    monkeypatch.setattr(_auth, "_apply_password_reset", _lost_claim)
    with pytest.raises(_auth.HTTPException) as lost:
        await _auth.reset_password(
            data=request_data,
            request=request,
            rg=(True, None),
            db=_StubDB(),
            jwt_service=_StubJWT(),
            password_service=_StubPwd(weak=False),
        )
    assert lost.value.status_code == 400
    assert revoked == [(42, "Password reset")]


@pytest.mark.asyncio
async def test_forgot_password_rate_limited_returns_generic_message():
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/forgot-password",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    out = await auth.forgot_password(
        request=request,
        data=auth.ForgotPasswordRequest(email="rate@example.com"),
        rg=(False, 1),
        db=object(),
        jwt_service=object(),
    )
    assert out["message"] == "If the email exists, a reset link has been sent"


@pytest.mark.asyncio
async def test_reserve_auth_rg_requests_uses_diagnostics_only_shim_when_governor_missing(monkeypatch):
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _no_governor(_request):
        return None

    monkeypatch.setattr(auth, "_get_auth_endpoint_rg_governor", _no_governor)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/magic-link/request",
        "headers": [],
        "client": ("203.0.113.21", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
        "state": {},
        "app": SimpleNamespace(state=SimpleNamespace()),
    }
    request = Request(scope)

    allowed, retry_after = await auth._reserve_auth_rg_requests(
        request,
        policy_id="authnz.magic_link.request",
        entity="ip:203.0.113.21",
    )
    assert allowed is True
    assert retry_after is None


@pytest.mark.asyncio
async def test_reserve_auth_rg_requests_uses_diagnostics_only_shim_when_policy_missing(monkeypatch):
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubGovernor:
        async def reserve(self, *_args, **_kwargs):  # pragma: no cover
            raise AssertionError("reserve should not run when RG policy is missing")

    async def _governor(_request):
        return _StubGovernor()

    monkeypatch.setattr(auth, "_get_auth_endpoint_rg_governor", _governor)
    monkeypatch.setattr(auth, "_auth_rg_policy_defined", lambda *_args, **_kwargs: False)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/magic-link/request",
        "headers": [],
        "client": ("203.0.113.22", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
        "state": {},
        "app": SimpleNamespace(state=SimpleNamespace()),
    }
    request = Request(scope)

    allowed, retry_after = await auth._reserve_auth_rg_requests(
        request,
        policy_id="authnz.magic_link.request",
        entity="ip:203.0.113.22",
    )

    assert allowed is True
    assert retry_after is None


@pytest.mark.asyncio
async def test_reserve_auth_rg_requests_uses_diagnostics_only_shim_when_rg_reserve_fails(monkeypatch):
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _BrokenGovernor:
        async def reserve(self, *_args, **_kwargs):
            raise RuntimeError("reserve failed")

    async def _governor(_request):
        return _BrokenGovernor()

    monkeypatch.setattr(auth, "_get_auth_endpoint_rg_governor", _governor)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/magic-link/request",
        "headers": [],
        "client": ("203.0.113.23", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
        "state": {},
        "app": SimpleNamespace(state=SimpleNamespace()),
    }
    request = Request(scope)

    allowed, retry_after = await auth._reserve_auth_rg_requests(
        request,
        policy_id="authnz.magic_link.request",
        entity="ip:203.0.113.23",
    )

    assert allowed is True
    assert retry_after is None


@pytest.mark.asyncio
async def test_request_admin_reauth_uses_dedicated_token_and_email_helpers(monkeypatch):
    reset_settings()
    monkeypatch.setenv("AUTH_MODE", "multi_user")

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    created: dict[str, object] = {}
    sent: dict[str, object] = {}

    class _StubJWT:
        def create_admin_reauth_token(self, **kwargs):  # noqa: ANN003
            created.update(kwargs)
            return "admin-reauth-token"

    class _StubEmailService:
        async def send_admin_reauth_email(self, **kwargs):  # noqa: ANN003
            sent.update(kwargs)
            return True

    monkeypatch.setattr(auth, "_get_email_service", lambda: _StubEmailService())

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/admin/reauth/request",
        "headers": [],
        "client": ("203.0.113.50", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    out = await auth.request_admin_reauth(
        request=request,
        current_user=auth.AuthPrincipal(
            kind="user",
            user_id=7,
            subject="user:7",
            username="alice",
            email="alice@example.com",
            roles=["admin"],
            is_admin=True,
        ),
        db=object(),
        jwt_service=_StubJWT(),
    )

    assert out.message == "Admin reauthentication link sent"
    assert created["email"] == "alice@example.com"
    assert created["user_id"] == 7
    assert created["expires_in_minutes"] == 10
    assert sent["to_email"] == "alice@example.com"
    assert sent["username"] == "alice"


@pytest.mark.asyncio
async def test_request_admin_reauth_requires_admin_claims(monkeypatch):
    reset_settings()
    monkeypatch.setenv("AUTH_MODE", "multi_user")

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/admin/reauth/request",
        "headers": [],
        "client": ("203.0.113.51", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    with pytest.raises(HTTPException) as excinfo:
        await auth.request_admin_reauth(
            request=request,
            current_user=auth.AuthPrincipal(
                kind="user",
                user_id=7,
                subject="user:7",
                username="alice",
                email="alice@example.com",
                roles=["user"],
                is_admin=False,
            ),
            db=object(),
            jwt_service=object(),
        )

    assert excinfo.value.status_code == 403
    assert excinfo.value.detail == "Admin reauthentication is only available to administrators"


@pytest.mark.asyncio
async def test_verify_magic_link_rejects_admin_reauth_purpose(monkeypatch):
    reset_settings()
    monkeypatch.setenv("AUTH_MODE", "multi_user")

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubJWT:
        async def verify_token_async(self, token: str, token_type: str | None = None):
            assert token == "admin-reauth-token"
            assert token_type == "magic_link"
            if token_type != "magic_link":
                raise ValueError("unexpected token type")
            return {
                "email": "alice@example.com",
                "user_id": 7,
                "purpose": "admin_reauth",
                "type": "admin_reauth",
            }

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/magic-link/verify",
        "headers": [],
        "client": ("203.0.113.52", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    with pytest.raises(HTTPException) as excinfo:
        await auth.verify_magic_link(
            data=auth.MagicLinkVerifyRequest(token="admin-reauth-token"),
            request=request,
            db=object(),
            jwt_service=_StubJWT(),
            session_manager=object(),
            registration_service=object(),
        )

    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "Admin reauthentication tokens cannot be used for sign-in"


@pytest.mark.asyncio
async def test_login_lockout_uses_trusted_forwarded_client_login_key(monkeypatch):
    monkeypatch.setenv("AUTH_TRUST_X_FORWARDED_FOR", "true")
    monkeypatch.setenv("AUTH_TRUSTED_PROXY_IPS", "10.0.0.0/8")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    captured: dict[str, str] = {}

    class _StubGov:
        async def check_lockout(self, identifier: str, *, attempt_type: str = "login", rate_limiter=None):
            _ = attempt_type
            _ = rate_limiter
            captured["identifier"] = identifier
            return True, datetime.now(timezone.utc) + timedelta(minutes=15)

        async def record_auth_failure(self, *args, **kwargs):
            _ = args
            _ = kwargs
            return {"is_locked": False, "remaining_attempts": 5}

    class _StubLimiter:
        enabled = True

    async def _fake_get_auth_governor():
        return _StubGov()

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.auth_governor.get_auth_governor", _fake_get_auth_governor)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": [(b"x-forwarded-for", b"198.51.100.77, 10.1.2.3")],
        "client": ("10.1.2.3", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    response = Response()
    form_data = SimpleNamespace(username="user1", password="wrong-password")

    with pytest.raises(auth.HTTPException) as exc:
        await auth.login(
            request=request,
            response=response,
            form_data=form_data,
            db=object(),
            jwt_service=object(),
            password_service=object(),
            session_manager=object(),
            rate_limiter=_StubLimiter(),
            settings=auth.get_settings(),
        )

    assert exc.value.status_code == 429
    assert captured["identifier"] == build_login_client_lockout_key(
        "198.51.100.77", "user1"
    )


@pytest.mark.asyncio
async def test_login_unknown_user_records_only_client_login_lockout_key(monkeypatch):
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    checked = []
    recorded_unknown = []

    class _StubGov:
        async def check_lockout(self, identifier: str, *, attempt_type: str, rate_limiter):
            checked.append((identifier, attempt_type))
            return False, None

        async def record_auth_failure(self, *, identifier: str, attempt_type: str, rate_limiter):
            recorded_unknown.append((identifier, attempt_type))
            return {"is_locked": False, "remaining_attempts": 5}

    class _StubLimiter:
        enabled = True

    async def _fake_get_auth_governor():
        return _StubGov()

    async def _no_user(db, identifier: str):
        assert identifier == "alice@example.com"
        return None

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.auth_governor.get_auth_governor", _fake_get_auth_governor)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_user_by_login_identifier", _no_user)
    request = Request({
        "type": "http", "method": "POST", "path": "/api/v1/auth/login", "headers": [],
        "client": ("203.0.113.9", 1234), "scheme": "http", "query_string": b"",
        "server": ("testserver", 80),
    })
    composite_key = build_login_client_lockout_key("203.0.113.9", "alice@example.com")

    with pytest.raises(HTTPException) as excinfo:
        await auth.login(
            request=request, response=Response(),
            form_data=SimpleNamespace(username=" Alice@Example.COM ", password="wrong"),
            db=object(), jwt_service=object(), password_service=object(), session_manager=object(),
            rate_limiter=_StubLimiter(), settings=auth.get_settings(),
        )

    assert excinfo.value.status_code == 401
    assert checked == [(composite_key, "login")]
    assert recorded_unknown == [(composite_key, "login")]


@pytest.mark.asyncio
@pytest.mark.parametrize("login_identifier", ["stored_username", "stored@example.com"])
async def test_login_bad_password_uses_client_and_account_lockout_buckets(
    monkeypatch, login_identifier
):
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    checked = []
    recorded_bad_password = []

    class _StubGov:
        async def check_lockout(self, identifier: str, *, attempt_type: str, rate_limiter):
            checked.append((identifier, attempt_type))
            return False, None

        async def record_auth_failure(self, *, identifier: str, attempt_type: str, rate_limiter):
            recorded_bad_password.append((identifier, attempt_type))
            return {"is_locked": False, "remaining_attempts": 5}

    class _StubLimiter:
        enabled = True

    class _StubPasswordService:
        def verify_password(self, password: str, password_hash: str):
            return False, False

    class _StubAuditService:
        async def log_login(self, **kwargs):
            return None

        async def flush(self):
            return None

    async def _fake_get_auth_governor():
        return _StubGov()

    async def _user(db, identifier: str):
        return {
            "id": 1, "username": "stored_username", "password_hash": "hash",
            "role": "user", "is_active": True,
        }

    async def _fake_audit_service(user_id: int):
        return _StubAuditService()

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.auth_governor.get_auth_governor", _fake_get_auth_governor)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_user_by_login_identifier", _user)
    monkeypatch.setattr(auth, "get_or_create_audit_service_for_user_id", _fake_audit_service)
    request = Request({
        "type": "http", "method": "POST", "path": "/api/v1/auth/login", "headers": [],
        "client": ("203.0.113.9", 1234), "scheme": "http", "query_string": b"",
        "server": ("testserver", 80),
    })
    composite_key = build_login_client_lockout_key("203.0.113.9", login_identifier)

    with pytest.raises(HTTPException) as excinfo:
        await auth.login(
            request=request, response=Response(),
            form_data=SimpleNamespace(username=login_identifier, password="wrong"),
            db=object(), jwt_service=object(), password_service=_StubPasswordService(),
            session_manager=object(), rate_limiter=_StubLimiter(), settings=auth.get_settings(),
        )

    assert excinfo.value.status_code == 401
    assert checked[0] == (composite_key, "login")
    assert checked[1] == ("stored_username", "login")
    assert recorded_bad_password == [
        (composite_key, "login"),
        ("stored_username", "login"),
    ]


@pytest.mark.asyncio
async def test_login_success_resets_client_and_account_lockout_buckets(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key")
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    checked = []
    reset_on_success = []

    class _StubGov:
        async def check_lockout(self, identifier: str, *, attempt_type: str, rate_limiter):
            checked.append((identifier, attempt_type))
            return False, None

    class _StubLimiter:
        enabled = True

        async def reset_failed_attempts(self, identifier: str, attempt_type: str):
            reset_on_success.append((identifier, attempt_type))

    class _StubPasswordService:
        def verify_password(self, password: str, password_hash: str):
            return True, False

    class _StubSessionManager:
        async def create_session(self, **kwargs):
            return {"session_id": 1}

    class _StubAuditService:
        async def log_login(self, **kwargs):
            return None

        async def flush(self):
            return None

    async def _fake_get_auth_governor():
        return _StubGov()

    async def _user(db, identifier: str):
        return {
            "id": 1, "username": "stored_username", "password_hash": "hash",
            "role": "user", "is_active": True,
        }

    async def _noop(*args, **kwargs):
        return None

    async def _fake_audit_service(user_id: int):
        return _StubAuditService()

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.auth_governor.get_auth_governor", _fake_get_auth_governor)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_user_by_login_identifier", _user)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.update_user_last_login", _noop)
    monkeypatch.setattr(auth, "get_or_create_audit_service_for_user_id", _fake_audit_service)
    request = Request({
        "type": "http", "method": "POST", "path": "/api/v1/auth/login", "headers": [],
        "client": ("203.0.113.9", 1234), "scheme": "http", "query_string": b"",
        "server": ("testserver", 80),
    })
    composite_key = build_login_client_lockout_key("203.0.113.9", "alice")

    result = await auth.login(
        request=request, response=Response(),
        form_data=SimpleNamespace(username=" Alice ", password="correct"),
        db=object(), jwt_service=object(), password_service=_StubPasswordService(),
        session_manager=_StubSessionManager(), rate_limiter=_StubLimiter(), settings=auth.get_settings(),
    )

    assert result.access_token == "test-api-key"
    assert checked == [(composite_key, "login"), ("stored_username", "login")]
    assert reset_on_success == [
        (composite_key, "login"),
        ("stored_username", "login"),
    ]
    assert build_login_client_lockout_key("203.0.113.9", "alice") != build_login_client_lockout_key(
        "203.0.113.9", "bob"
    )


@pytest.mark.asyncio
async def test_reserve_auth_rg_requests_ignores_untrusted_forwarded_ip(monkeypatch):
    monkeypatch.setenv("AUTH_TRUST_X_FORWARDED_FOR", "true")
    monkeypatch.setenv("AUTH_TRUSTED_PROXY_IPS", "10.0.0.0/8")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubGovernor:
        def __init__(self):
            self.entities = []

        async def reserve(self, request_obj, op_id: str):
            _ = op_id
            self.entities.append(request_obj.entity)
            return SimpleNamespace(allowed=True, retry_after=None), None

    governor = _StubGovernor()

    async def _get_governor(_request):
        return governor

    monkeypatch.setattr(auth, "_get_auth_endpoint_rg_governor", _get_governor)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/forgot-password",
        "headers": [(b"x-forwarded-for", b"198.51.100.88, 203.0.113.9")],
        "client": ("203.0.113.9", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
        "state": {},
        "app": SimpleNamespace(state=SimpleNamespace()),
    }
    request = Request(scope)

    allowed, retry_after = await auth._reserve_auth_rg_requests(
        request,
        policy_id="authnz.forgot_password",
    )

    assert allowed is True
    assert retry_after is None
    assert governor.entities == ["ip:203.0.113.9"]


@pytest.mark.asyncio
async def test_reset_password_rate_limited_returns_429():
    reset_settings()
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/reset-password",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    with pytest.raises(auth.HTTPException) as exc:
        await auth.reset_password(
            data=auth.ResetPasswordRequest(token="tok", new_password="Strong@12345"),
            request=request,
            rg=(False, 7),
            db=object(),
            jwt_service=object(),
            password_service=object(),
        )

    assert exc.value.status_code == 429
    assert exc.value.headers.get("Retry-After") == "7"


@pytest.mark.asyncio
async def test_logout_uses_utc_expiry(monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("tzset not available on this platform")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    exp_ts = 1_700_000_000
    captured = {"expires_at": None, "revoked_sessions": []}

    class StubJWT:
        def __init__(self):
            pass

        def extract_jti(self, token: str) -> str:
            return "jti-123"

        def verify_token(self, token: str):
            return {"exp": exp_ts, "session_id": 777}

    class StubBlacklist:
        async def revoke_all_user_tokens(self, **kwargs):
            return 0

        async def revoke_token(
            self,
            *,
            jti,
            expires_at,
            user_id,
            token_type,
            reason,
            revoked_by=None,
            ip_address=None,
        ):
            captured["expires_at"] = expires_at
            captured["token_type"] = token_type
            captured["ip_address"] = ip_address
            return True

    class StubSessionManager:
        async def revoke_all_user_sessions(self, **kwargs):
            captured["revoked_sessions"].append(("all", kwargs))

        async def revoke_session(self, *, session_id, revoked_by=None, reason=None, expected_user_id=None):
            captured["revoked_sessions"].append(
                ("single", {"session_id": session_id, "revoked_by": revoked_by, "reason": reason, "owner": expected_user_id})
            )

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.jwt_service.JWTService", StubJWT)
    stub_blacklist = StubBlacklist()
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: stub_blacklist)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/logout",
        "headers": [(b"authorization", b"Bearer my-token")],
        "client": ("203.0.113.5", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    data = auth.LogoutRequest(all_devices=False)
    current_user = SimpleNamespace(id=99)
    session_manager = StubSessionManager()
    jwt_service = StubJWT()

    original_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "US/Pacific"
        time.tzset()
        result = await auth.logout(
            data=data,
            request=request,
            current_user=current_user,
            session_manager=session_manager,
            jwt_service=jwt_service,
        )
    finally:
        if original_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original_tz
        time.tzset()

    assert result.message == "Successfully logged out"
    assert captured["expires_at"] == datetime.utcfromtimestamp(exp_ts)
    assert captured["token_type"] == "access"
    assert captured["revoked_sessions"][0][0] == "single"
    assert captured["revoked_sessions"][0][1]["owner"] == 99


@pytest.mark.asyncio
async def test_login_returns_mfa_challenge_when_enabled(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("MFA_LOGIN_TTL_SECONDS", "300")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubMFA:
        def supports_backend(self):
            return True
        async def get_user_mfa_status(self, user_id: int, *, strict: bool = False):
            return {"enabled": True}

    async def _fake_fetch_user(db, identifier: str):
        return {
            "id": 5,
            "username": "mfa_user",
            "email": "mfa@example.com",
            "password_hash": "HASHED",
            "role": "user",
            "is_active": True,
        }

    class _StubPwd:
        def verify_password(self, password: str, password_hash: str):
            return True, False

    class _StubSessionManager:
        def __init__(self):
            self.cached = {}
            self.stored_value = None
            self.redis_client = object()

        async def create_session(self, **kwargs):
            raise AssertionError("no session row before MFA completes")

        async def store_ephemeral_value(self, key: str, value: str, ttl_seconds: int):
            self.stored_value = value
            self.cached[key] = (value, ttl_seconds)

        async def update_session_tokens(self, **kwargs):
            raise AssertionError("update_session_tokens should not run for MFA-required login")

    class _StubLimiter:
        enabled = False

    class _StubGov:
        async def check_lockout(self, *args, **kwargs):
            return False, None

        async def record_auth_failure(self, *args, **kwargs):
            return {"is_locked": False, "remaining_attempts": 5}

    async def _fake_get_auth_governor():
        return _StubGov()

    monkeypatch.setattr(auth, "_get_mfa_service", lambda: _StubMFA())
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_user_by_login_identifier", _fake_fetch_user)
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.auth_governor.get_auth_governor", _fake_get_auth_governor)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": [],
        "client": ("203.0.113.9", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    response = Response()
    form_data = SimpleNamespace(username="mfa_user", password="password")
    session_manager = _StubSessionManager()
    started = int(time.time())

    result = await auth.login(
        request=request,
        response=response,
        form_data=form_data,
        db=None,
        jwt_service=object(),
        password_service=_StubPwd(),
        session_manager=session_manager,
        rate_limiter=_StubLimiter(),
        settings=auth.get_settings(),
    )

    assert response.status_code == 202
    assert result.mfa_required is True
    assert result.expires_in == 300
    assert result.session_token
    assert session_manager.cached
    cached = json.loads(session_manager.stored_value)
    # issued_at: an unlock refuses a challenge started before it (TASK-15679).
    assert started <= cached.pop("issued_at") <= int(time.time())
    assert cached == {"user_id": 5, "login_lockout_key": build_login_client_lockout_key("203.0.113.9", "mfa_user")}
    assert "203.0.113.9" not in session_manager.stored_value
    assert "mfa_user" not in session_manager.stored_value


class _MFALoginSessionManager:
    def __init__(self):
        self.ephemeral = {}
        self.updated = {}
        self.consumed = []
        self.created_calls = []
        self.revoked = []
        self.redis_client = object()

    @property
    def created(self):
        return self.created_calls[-1]

    async def get_ephemeral_value(self, key: str):
        return self.ephemeral.get(key)

    async def consume_ephemeral_value(self, key: str):
        self.consumed.append(key)
        return self.ephemeral.pop(key, None)

    async def create_session(self, **kwargs):
        self.created_calls.append(kwargs)
        access, refresh = kwargs["token_factory"](56)
        await self.update_session_tokens(session_id=56, access_token=access, refresh_token=refresh)
        return {"session_id": 56, "access_token": access, "refresh_token": refresh}

    @asynccontextmanager
    async def revoke_on_failure(self, session_id, user_id):
        try:
            yield
        except Exception:
            self.revoked.append((session_id, user_id))
            raise

    async def update_session_tokens(self, **kwargs):
        self.updated.update(kwargs)


class _MFALoginLimiter:
    enabled = True

    def __init__(self):
        self.reset_calls = []

    async def check_user_rate_limit(self, user_id: int, endpoint: str):
        return True, {}

    async def reset_failed_attempts(self, identifier: str, attempt_type: str):
        self.reset_calls.append((identifier, attempt_type))


def _patch_mfa_login(monkeypatch, *, status_error: Exception | None = None):
    """Stub everything ``mfa_login`` touches except the session manager and limiter."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _fake_mfa_supported() -> bool:
        return True

    async def _fake_fetch_active_user(db, user_id: int):
        return {
            "id": user_id,
            "username": "mfa_user",
            "email": "mfa@example.com",
            "role": "user",
            "is_active": True,
        }

    class _StubMFA:
        async def get_user_mfa_status(self, user_id: int, *, strict: bool = False):
            if status_error is not None:
                raise status_error
            return {"enabled": True}

        async def get_user_totp_secret(self, user_id: int):
            return "SECRET"

        def verify_totp(self, secret: str, token: str) -> bool:
            return token == "123456"

        async def verify_backup_code(self, user_id: int, code: str) -> bool:
            return False

    async def _noop_async(*args, **kwargs):
        return None

    async def _noop_claims(*args, **kwargs):
        return {}

    class _StubAuditService:
        async def log_login(self, *args, **kwargs):
            return None

        async def flush(self):
            return None

    async def _fake_audit_service(*args, **kwargs):
        return _StubAuditService()

    monkeypatch.setattr(auth, "_is_mfa_backend_supported", _fake_mfa_supported)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_active_user_by_id", _fake_fetch_active_user)
    monkeypatch.setattr(auth, "_get_mfa_service", lambda: _StubMFA())
    # The wrong-code counter reads and writes the database; the stub path has none.
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.identity_write_limits.seconds_until_allowed", _noop_async
    )
    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.identity_write_limits.count", _noop_async)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.update_user_last_login", _noop_async)
    monkeypatch.setattr(auth, "_build_scope_claims", _noop_claims)
    monkeypatch.setattr(auth, "get_or_create_audit_service_for_user_id", _fake_audit_service)
    return auth


async def _submit_mfa_login(auth, session_manager, limiter, token: str):
    class _StubJWT:
        def create_access_token(self, **kwargs):
            return "ACCESS"

        def create_refresh_token(self, **kwargs):
            return "REFRESH"

    request = Request({
        "type": "http", "method": "POST", "path": "/api/v1/auth/mfa/login", "headers": [],
        "client": ("198.51.100.44", 1234), "scheme": "http", "query_string": b"",
        "server": ("testserver", 80),
    })
    return await auth.mfa_login(
        data=auth.MFALoginRequest(session_token=token, mfa_token="123456"),
        request=request,
        response=Response(),
        db=None,
        jwt_service=_StubJWT(),
        session_manager=session_manager,
        rate_limiter=limiter,
        settings=auth.get_settings(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_payload", [False, True])
async def test_mfa_login_completes_tokens(monkeypatch, legacy_payload):
    auth = _patch_mfa_login(monkeypatch)
    session_manager = _MFALoginSessionManager()
    limiter = _MFALoginLimiter()
    token = "mfa-session-token"
    cache_key = auth._mfa_login_cache_key(token)
    original_login_lockout_key = build_login_client_lockout_key("203.0.113.9", "mfa_user")
    # A legacy payload's session_id (the removed placeholder row) is ignored.
    cached_payload = {
        "user_id": 5,
        "session_id": 55,
    }
    if not legacy_payload:
        cached_payload["login_lockout_key"] = original_login_lockout_key
    session_manager.ephemeral[cache_key] = json.dumps(cached_payload)

    result = await _submit_mfa_login(auth, session_manager, limiter, token)

    assert result.access_token == "ACCESS"
    assert result.refresh_token == "REFRESH"
    assert session_manager.created["user_id"] == 5
    assert session_manager.updated["session_id"] == 56
    assert cache_key in session_manager.consumed
    assert limiter.reset_calls == (
        [("mfa_user", "login")]
        if legacy_payload
        else [
            (original_login_lockout_key, "login"),
            ("mfa_user", "login"),
        ]
    )
    assert all(identifier != "198.51.100.44" for identifier, _ in limiter.reset_calls)


@pytest.mark.asyncio
async def test_mfa_login_requires_a_new_challenge_after_failed_publication(monkeypatch):
    auth = _patch_mfa_login(monkeypatch)
    session_manager = _MFALoginSessionManager()
    token = "mfa-session-token"
    session_manager.ephemeral[auth._mfa_login_cache_key(token)] = json.dumps({"user_id": 5})

    async def _fail(**kwargs):
        raise RuntimeError("token update failed")

    session_manager.update_session_tokens = _fail

    with pytest.raises(auth.HTTPException) as exc:
        await _submit_mfa_login(auth, session_manager, _MFALoginLimiter(), token)
    assert exc.value.status_code == 500
    assert not session_manager.revoked
    with pytest.raises(auth.HTTPException) as retry:
        await _submit_mfa_login(auth, session_manager, _MFALoginLimiter(), token)
    assert retry.value.status_code == 400
    assert len(session_manager.created_calls) == 1


@pytest.mark.asyncio
async def test_mfa_login_is_single_use(monkeypatch):
    auth = _patch_mfa_login(monkeypatch)
    session_manager = _MFALoginSessionManager()
    token = "mfa-session-token"
    payload = json.dumps({"user_id": 5})
    session_manager.ephemeral[auth._mfa_login_cache_key(token)] = payload

    barrier = asyncio.Barrier(2)

    async def _read_before_either_consumed(key: str):
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return payload

    session_manager.get_ephemeral_value = _read_before_either_consumed
    results = await asyncio.gather(
        *(_submit_mfa_login(auth, session_manager, _MFALoginLimiter(), token) for _ in range(2)),
        return_exceptions=True,
    )
    assert [r.status_code for r in results if isinstance(r, auth.HTTPException)] == [400]
    assert [r.access_token for r in results if not isinstance(r, BaseException)] == ["ACCESS"]
    assert len(session_manager.created_calls) == 1


@pytest.mark.asyncio
async def test_mfa_login_answers_503_when_the_mfa_status_cannot_be_read(monkeypatch):
    auth = _patch_mfa_login(monkeypatch, status_error=RuntimeError("mfa store down"))
    session_manager = _MFALoginSessionManager()
    token = "mfa-session-token"
    session_manager.ephemeral[auth._mfa_login_cache_key(token)] = json.dumps({"user_id": 5})

    with pytest.raises(auth.HTTPException) as exc:
        await _submit_mfa_login(auth, session_manager, _MFALoginLimiter(), token)
    assert exc.value.status_code == 503
    assert not session_manager.created_calls


@pytest.mark.asyncio
async def test_mfa_login_answers_503_when_the_mfa_status_cannot_be_read(monkeypatch):
    auth = _patch_mfa_login(monkeypatch, status_error=RuntimeError("mfa store down"))
    session_manager = _MFALoginSessionManager()
    token = "mfa-session-token"
    session_manager.ephemeral[auth._mfa_login_cache_key(token)] = json.dumps({"user_id": 5})

    with pytest.raises(auth.HTTPException) as exc:
        await _submit_mfa_login(auth, session_manager, _MFALoginLimiter(), token)
    assert exc.value.status_code == 503
    assert not session_manager.created_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"user_id": 5, "session_id": 55, "login_lockout_key": "203.0.113.9"},
        {"user_id": 5, "session_id": 55, "login_lockout_key": "login-client-v2:" + "a" * 64},
        {"user_id": 5, "session_id": 55, "login_lockout_key": "login-client-v1:" + "A" * 64},
        {"user_id": 5, "session_id": 55, "login_lockout_key": "login-client-v1:" + "a" * 63},
        {"user_id": 5, "session_id": 55, "login_lockout_key": 123},
    ],
)
async def test_mfa_login_rejects_invalid_cached_lockout_keys_before_user_lookup(monkeypatch, payload):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubSessionManager:
        redis_client = object()
        updated = {}

        async def get_ephemeral_value(self, _key: str):
            return json.dumps(payload)

        async def update_session_tokens(self, **kwargs):
            self.updated.update(kwargs)

    reset_calls = []

    class _StubLimiter:
        enabled = True

        async def reset_failed_attempts(self, identifier: str, attempt_type: str):
            reset_calls.append((identifier, attempt_type))

    async def _unexpected(*args, **kwargs):
        raise AssertionError("invalid cached key must be rejected before this call")

    async def _noop_async(*args, **kwargs):
        return None

    monkeypatch.setattr(auth, "_ensure_mfa_available", _noop_async)
    monkeypatch.setattr(auth, "_ensure_mfa_cache_available", _noop_async)
    monkeypatch.setattr(auth, "_reserve_auth_rg_requests", _unexpected)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_active_user_by_id", _unexpected)

    request = Request({
        "type": "http", "method": "POST", "path": "/api/v1/auth/mfa/login", "headers": [],
        "client": ("198.51.100.44", 1234), "scheme": "http", "query_string": b"",
        "server": ("testserver", 80),
    })
    session_manager = _StubSessionManager()

    with pytest.raises(auth.HTTPException) as excinfo:
        await auth.mfa_login(
            data=auth.MFALoginRequest(session_token="session-token", mfa_token="123456"),
            request=request,
            response=Response(),
            db=object(),
            jwt_service=object(),
            session_manager=session_manager,
            rate_limiter=_StubLimiter(),
            settings=auth.get_settings(),
        )

    assert excinfo.value.status_code == 400
    assert excinfo.value.detail == "MFA session expired or invalid"
    assert reset_calls == []
    assert session_manager.updated == {}


@pytest.mark.asyncio
async def test_setup_mfa_accepts_dict_current_user(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _fake_mfa_supported() -> bool:
        return True

    class _StubMFA:
        async def get_user_mfa_status(self, user_id: int, *, strict: bool = False):
            return {"enabled": False}

        def generate_secret(self) -> str:
            return "DICTSECRET"

        def generate_totp_uri(self, secret: str, username: str) -> str:
            return f"otpauth://totp/{username}?secret={secret}"

        def generate_qr_code(self, _uri: str) -> bytes:
            return b"png"

        def generate_backup_codes(self) -> list[str]:
            return ["code-a", "code-b"]

    class _StubSessionManager:
        def __init__(self):
            self.redis_client = object()
            self.cached = {}

        async def initialize(self):
            return None

        async def store_ephemeral_value(self, key: str, value: str, ttl_seconds: int):
            self.cached[key] = (value, ttl_seconds)

    monkeypatch.setattr(auth, "_is_mfa_backend_supported", _fake_mfa_supported)
    monkeypatch.setattr(auth, "_get_mfa_service", lambda: _StubMFA())
    sm = _StubSessionManager()

    out = await auth.setup_mfa(
        current_user={
            "id": 7,
            "username": "dictuser",
            "email": "dict@example.com",
            "is_active": True,
            "is_verified": True,
        },
        db=None,
        session_manager=sm,
    )

    assert out.secret == "DICTSECRET"
    assert out.qr_code.startswith("data:image/png;base64,")
    assert len(out.backup_codes) == 2
    assert auth._mfa_setup_cache_key(7) in sm.cached


# The mail-failure case of /auth/mfa/verify is tested over HTTP on a real database since the route checks the
# password on a transaction (TASK-15680): tests/AuthNZ_SQLite/test_mfa_login_sqlite.py,
# test_turning_mfa_on_succeeds_when_the_mail_fails.


@pytest.mark.asyncio
async def test_verify_mfa_setup_rate_limited_returns_429(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _fake_mfa_supported() -> bool:
        return True

    class _StubSessionManager:
        def __init__(self):
            self.redis_client = object()
            self.values = {auth._mfa_setup_cache_key(9): json.dumps({"secret": "SECRET"})}

        async def initialize(self):
            return None

        async def get_ephemeral_value(self, key: str):
            return self.values.get(key)

    class _StubMFA:
        def verify_totp(self, _secret: str, _token: str) -> bool:
            return True

    async def _deny_rg(*args, **kwargs):
        return False, 3

    monkeypatch.setattr(auth, "_is_mfa_backend_supported", _fake_mfa_supported)
    monkeypatch.setattr(auth, "_get_mfa_service", lambda: _StubMFA())
    monkeypatch.setattr(auth, "_reserve_auth_rg_requests", _deny_rg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/mfa/verify",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    with pytest.raises(auth.HTTPException) as exc:
        await auth.verify_mfa_setup(
            data=auth.MFAVerifyRequest(token="123456"),
            request=request,
            current_user={"id": 9, "username": "u9", "email": "u9@example.com"},
            session_manager=_StubSessionManager(),
        )

    assert exc.value.status_code == 429
    assert exc.value.headers.get("Retry-After") == "3"


@pytest.mark.asyncio
async def test_mfa_login_rate_limited_returns_429(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _fake_mfa_supported() -> bool:
        return True

    class _StubSessionManager:
        def __init__(self):
            self.redis_client = object()
            self.ephemeral = {
                auth._mfa_login_cache_key("session-token"): json.dumps({
                    "user_id": 5,
                    "session_id": 55,
                    "login_lockout_key": build_login_client_lockout_key("203.0.113.10", "mfa_user"),
                })
            }

        async def initialize(self):
            return None

        async def get_ephemeral_value(self, key: str):
            return self.ephemeral.get(key)

    class _StubLimiter:
        enabled = False

        async def reset_failed_attempts(self, *args, **kwargs):
            return None

    async def _deny_rg(*args, **kwargs):
        return False, 9

    monkeypatch.setattr(auth, "_is_mfa_backend_supported", _fake_mfa_supported)
    monkeypatch.setattr(auth, "_reserve_auth_rg_requests", _deny_rg)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/mfa/login",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    response = Response()

    with pytest.raises(auth.HTTPException) as exc:
        await auth.mfa_login(
            data=auth.MFALoginRequest(session_token="session-token", mfa_token="123456"),
            request=request,
            response=response,
            db=object(),
            jwt_service=object(),
            session_manager=_StubSessionManager(),
            rate_limiter=_StubLimiter(),
            settings=auth.get_settings(),
        )

    assert exc.value.status_code == 429
    assert exc.value.headers.get("Retry-After") == "9"


@pytest.mark.asyncio
async def test_logout_accepts_lowercase_bearer(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    captured = {"revoked": False}

    class StubJWT:
        def extract_jti(self, token: str) -> str:
            return "jti-abc"

        def verify_token(self, token: str):
            return {"exp": 1_700_000_000, "session_id": 123}

    class StubBlacklist:
        async def revoke_all_user_tokens(self, **kwargs):
            return 0

        async def revoke_token(self, **kwargs):
            captured["revoked"] = True
            return True

    class StubSessionManager:
        async def revoke_all_user_sessions(self, **kwargs):
            return None

        async def revoke_session(self, **kwargs):
            return None

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: StubBlacklist())

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/logout",
        "headers": [(b"authorization", b"bearer my-token")],
        "client": ("203.0.113.5", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    data = auth.LogoutRequest(all_devices=False)
    current_user = SimpleNamespace(id=99)
    session_manager = StubSessionManager()
    jwt_service = StubJWT()

    result = await auth.logout(
        data=data,
        request=request,
        current_user=current_user,
        session_manager=session_manager,
        jwt_service=jwt_service,
    )

    assert result.message == "Successfully logged out"
    assert captured["revoked"] is True


def _interactive_logout_args(session_id: int = 5, user_id: int = 12):
    """A browser-session principal plus a request whose bearer carries a ``session_id`` claim."""
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal

    token = get_jwt_service().create_access_token(
        user_id, "alice", "user", additional_claims={"session_id": session_id}
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/logout",
            "headers": [(b"authorization", f"Bearer {token}".encode())],
            "client": ("203.0.113.5", 1234),
            "scheme": "http",
            "query_string": b"",
            "server": ("testserver", 80),
        }
    )
    principal = AuthPrincipal(kind="user", user_id=user_id, token_type="access")
    return request, principal


@pytest.mark.asyncio
async def test_logout_all_devices_uses_session_manager_only(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    captured = {"calls": 0, "user_id": None, "reason": None}

    class _StubSessionManager:
        async def get_user_sessions(self, user_id, strict=False):
            return [{"id": 5}]

        async def revoke_all_user_sessions(
            self,
            *,
            user_id: int,
            except_session_id: int | None = None,
            reason: str = "",
        ) -> int:
            captured["calls"] += 1
            captured["user_id"] = user_id
            captured["reason"] = reason
            return 4

    class _BlacklistShouldNotBeCalled:
        async def revoke_all_user_tokens(self, **kwargs):
            raise AssertionError("logout(all_devices=true) should not call revoke_all_user_tokens directly")

        async def revoke_token(self, **kwargs):
            raise AssertionError("single-token revoke path should not run for logout(all_devices=true)")

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: _BlacklistShouldNotBeCalled())

    request, principal = _interactive_logout_args()

    result = await auth.logout(
        data=auth.LogoutRequest(all_devices=True),
        request=request,
        current_user=principal,
        session_manager=_StubSessionManager(),
        jwt_service=object(),
    )

    assert result.message == "Logged out from 4 device(s)"
    assert captured["calls"] == 1
    assert captured["user_id"] == 12
    assert captured["reason"] == "User requested logout from all devices"


@pytest.mark.asyncio
async def test_logout_rejects_api_key_authenticated_current_session_logout(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubBlacklist:
        async def revoke_all_user_tokens(self, **kwargs):
            raise AssertionError("current-session API-key logout should fail before token revocation")

        async def revoke_token(self, **kwargs):
            raise AssertionError("current-session API-key logout should fail before access token revocation")

    class _StubSessionManager:
        def __init__(self):
            self.calls = []

        async def revoke_all_user_sessions(self, **kwargs):
            self.calls.append(("all", kwargs))
            return 0

        async def revoke_session(self, **kwargs):
            self.calls.append(("single", kwargs))
            return None

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: _StubBlacklist())

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/logout",
        "headers": [(b"x-api-key", b"test-api-key-123")],
        "client": ("203.0.113.5", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    session_manager = _StubSessionManager()

    with pytest.raises(auth.HTTPException) as exc:
        await auth.logout(
            data=auth.LogoutRequest(all_devices=False),
            request=request,
            current_user=SimpleNamespace(user_id=12, kind="api_key"),
            session_manager=session_manager,
            jwt_service=object(),
        )

    assert exc.value.status_code == 400
    assert "bearer token" in exc.value.detail.lower()
    assert session_manager.calls == []


@pytest.mark.asyncio
async def test_logout_all_devices_ignores_blacklist_factory_failure(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubSessionManager:
        async def get_user_sessions(self, user_id, strict=False):
            return [{"id": 5}]

        async def revoke_all_user_sessions(
            self,
            *,
            user_id: int,
            except_session_id: int | None = None,
            reason: str = "",
        ) -> int:
            return 1

    def _failing_blacklist_factory():
        raise RuntimeError("blacklist unavailable")

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", _failing_blacklist_factory)

    request, principal = _interactive_logout_args()

    result = await auth.logout(
        data=auth.LogoutRequest(all_devices=True),
        request=request,
        current_user=principal,
        session_manager=_StubSessionManager(),
        jwt_service=object(),
    )

    assert result.message == "Logged out from 1 device(s)"


@pytest.mark.asyncio
async def test_logout_all_devices_raises_when_session_revoke_fails(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _FailingSessionManager:
        async def get_user_sessions(self, user_id, strict=False):
            return [{"id": 5}]

        async def revoke_all_user_sessions(
            self,
            *,
            user_id: int,
            except_session_id: int | None = None,
            reason: str = "",
        ) -> int:
            raise RuntimeError("session revoke failed")

    request, principal = _interactive_logout_args()

    with pytest.raises(auth.HTTPException) as exc:
        await auth.logout(
            data=auth.LogoutRequest(all_devices=True),
            request=request,
            current_user=principal,
            session_manager=_FailingSessionManager(),
            jwt_service=object(),
        )

    assert exc.value.status_code == 500
    assert "revoke sessions" in exc.value.detail.lower()


@pytest.mark.asyncio
async def test_revoke_all_sessions_returns_revoked_count():
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    captured = {}

    class _StubSessionManager:
        async def revoke_all_user_sessions(
            self,
            *,
            user_id: int,
            except_session_id: int | None = None,
            reason: str = "",
        ) -> int:
            captured["user_id"] = user_id
            captured["except_session_id"] = except_session_id
            captured["reason"] = reason
            return 3

    result = await auth.revoke_all_sessions(
        current_user={"id": 77, "username": "carol"},
        session_manager=_StubSessionManager(),
        keep_current=False,
        interactive=InteractiveSession(user_id=77, session_id=5),
    )

    assert result.message == "Successfully revoked 3 sessions"
    assert result.details == {"sessions_revoked": 3}
    assert captured["user_id"] == 77
    assert captured["except_session_id"] is None
    assert captured["reason"] == "User requested logout from all devices"


@pytest.mark.asyncio
async def test_list_user_sessions_sanitizes_backend_error_in_test_mode(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _FailingSessionManager:
        async def get_user_sessions(self, user_id: int):
            raise RuntimeError(f"session backend exploded for user {user_id}")


    with pytest.raises(HTTPException) as exc:
        await auth.list_user_sessions(
            current_user=SimpleNamespace(id=77),
            session_manager=_FailingSessionManager(),
            current_session_id=None,
        )

    assert exc.value.status_code == 500
    assert exc.value.detail == "Failed to retrieve sessions"


@pytest.mark.asyncio
async def test_logout_raises_when_access_token_revoke_fails(monkeypatch):
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _StubJWT:
        def extract_jti(self, token: str) -> str:
            return "jti-fail"

        def verify_token(self, token: str):
            return {"exp": 1_700_000_000, "session_id": 456}

    class _FailingBlacklist:
        async def revoke_all_user_tokens(self, **kwargs):
            return 0

        async def revoke_token(self, **kwargs):
            raise RuntimeError("blacklist write failed")

    class _StubSessionManager:
        async def revoke_all_user_sessions(self, **kwargs):
            return None

        async def revoke_session(self, **kwargs):
            return None

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.token_blacklist.get_token_blacklist", lambda: _FailingBlacklist())

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/logout",
        "headers": [(b"authorization", b"Bearer token-to-revoke")],
        "client": ("203.0.113.5", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)

    with pytest.raises(auth.HTTPException) as exc:
        await auth.logout(
            data=auth.LogoutRequest(all_devices=False),
            request=request,
            current_user=SimpleNamespace(id=42),
            session_manager=_StubSessionManager(),
            jwt_service=_StubJWT(),
        )

    assert exc.value.status_code == 500
    assert "revoke access token" in exc.value.detail.lower()


@pytest.mark.asyncio
async def test_refresh_single_user_respects_ip_allowlist(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "single-key")
    monkeypatch.setenv("SINGLE_USER_ALLOWED_IPS", "127.0.0.1")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _fake_fetch_active_user_by_id(db, user_id: int):
        return {
            "id": user_id,
            "username": "single_user",
            "email": "single@example.com",
            "role": "admin",
            "is_active": True,
        }

    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_active_user_by_id", _fake_fetch_active_user_by_id)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/refresh",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    }
    request = Request(scope)
    response = Response()

    with pytest.raises(auth.HTTPException) as exc:
        await auth.refresh_token(
            payload=auth.RefreshTokenRequest(refresh_token="single-key"),
            response=response,
            http_request=request,
            jwt_service=object(),
            session_manager=object(),
            db=None,
            settings=auth.get_settings(),
    )
    assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_login_rejects_single_user_mode_for_enterprise_admin_ui(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "single-key")
    monkeypatch.setenv("ADMIN_UI_ENTERPRISE_MODE", "true")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    async def _fake_get_auth_governor():
        return SimpleNamespace()

    async def _fake_fetch_user_by_login_identifier(_db, _identifier: str):
        return {
            "id": 42,
            "username": "admin",
            "email": "admin@example.com",
            "role": "admin",
            "is_active": True,
            "password_hash": "hashed-password",
        }

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.auth_governor.get_auth_governor", _fake_get_auth_governor)
    monkeypatch.setattr("tldw_Server_API.app.services.auth_service.fetch_user_by_login_identifier", _fake_fetch_user_by_login_identifier)

    request = Request({
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": [],
        "client": ("203.0.113.10", 1234),
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
    })
    response = Response()

    password_service = SimpleNamespace(
        verify_password=lambda _password, _hash: (True, False),
    )
    rate_limiter = SimpleNamespace(enabled=False)

    with pytest.raises(auth.HTTPException) as exc:
        await auth.login(
            request=request,
            response=response,
            form_data=SimpleNamespace(username="admin", password="password123"),
            db=None,
            jwt_service=object(),
            password_service=password_service,
            session_manager=SimpleNamespace(),
            rate_limiter=rate_limiter,
            settings=auth.get_settings(),
        )

    assert exc.value.status_code == 403
    assert "enterprise admin ui" in exc.value.detail.lower()


@pytest.mark.asyncio
async def test_mfa_routes_answer_503_when_the_mfa_store_cannot_be_reached(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()

    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    class _Unreachable:
        async def initialize(self):
            raise OSError("database is down")

    monkeypatch.setattr("tldw_Server_API.app.core.AuthNZ.mfa_service.get_mfa_service", lambda: _Unreachable())
    with pytest.raises(HTTPException) as exc:
        await auth._ensure_mfa_available()
    assert (exc.value.status_code, exc.value.detail) == (503, "Two-factor authentication is temporarily unavailable")
