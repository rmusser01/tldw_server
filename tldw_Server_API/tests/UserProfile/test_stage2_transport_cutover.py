"""Real HTTP serialization of the strict, apply-only initialized capability."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import users
from tldw_Server_API.app.api.v1.endpoints.admin import admin_profiles
from tldw_Server_API.app.api.v1.utils.exception_handlers import global_unhandled_exception_handler
from tldw_Server_API.app.api.v2.endpoints import user_profiles as v2
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import ProfileCommandResult, ProfileRejection
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import (
    ProfileErrorCode,
    ProfileFailureCode,
    ProfileOutcome,
)
from tldw_Server_API.app.services import admin_profiles_service as admin

pytestmark = pytest.mark.unit
VERSION = datetime(2026, 7, 25, tzinfo=timezone.utc)
PATHS = ("/api/v1/users/me/profile", "/api/v2/users/me/profile", "/api/v1/admin/users/7/profile")


@pytest.fixture
def transport(monkeypatch):
    app = FastAPI()
    app.include_router(users.router, prefix="/api/v1")
    app.include_router(v2.router, prefix="/api/v2")
    app.include_router(admin_profiles.router, prefix="/api/v1/admin")
    app.add_exception_handler(Exception, global_unhandled_exception_handler)
    principal = AuthPrincipal(kind="user", user_id=7, roles=["admin", "user"], is_admin=True)
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: principal
    app.dependency_overrides[auth_deps.check_rate_limit] = lambda: None
    app.dependency_overrides[auth_deps.require_expected_user] = lambda: None

    def transaction_trap():
        pytest.fail("Request-owned transaction remains on a single caller")

    app.dependency_overrides[auth_deps.get_db_transaction] = transaction_trap
    context = {"id": 7, "is_active": True, "is_verified": True}
    monkeypatch.setattr(users, "_resolve_user_context", AsyncMock(return_value=context))
    monkeypatch.setattr(v2, "_require_principal_active_verified", AsyncMock(return_value=context))
    monkeypatch.setattr(admin.admin_scope_service, "enforce_admin_user_scope", AsyncMock())
    monkeypatch.setattr(
        admin.AuthnzUsersRepo,
        "from_pool",
        AsyncMock(return_value=SimpleNamespace(get_user_by_id=AsyncMock(return_value=context))),
    )
    pool = object()
    app.dependency_overrides[v2.get_db_pool] = lambda: pool
    for module in (users, admin):
        monkeypatch.setattr(module, "get_db_pool", AsyncMock(return_value=pool))
    audits = AsyncMock()
    monkeypatch.setattr(users, "_emit_user_profile_audit_event", audits)
    monkeypatch.setattr(v2, "_emit_user_profile_audit_event", audits)
    monkeypatch.setattr(admin_profiles, "_get_emit_admin_audit_event", lambda: audits)
    state = SimpleNamespace(result=None, commands=[], audits=audits)

    class StrictService:
        async def apply(self, command):
            state.commands.append(command)
            return state.result

    service = StrictService()
    for module in (users, v2, admin):

        def accessor(p):
            assert p is pool
            return service

        monkeypatch.setattr(module, "get_initialized_profile_service", accessor)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, state


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("retry", [0, 86401])
def test_busy_exact_retry_plain_detail_no_audit(transport, path, retry):
    client, state = transport
    state.result = ProfileCommandResult(
        outcome=ProfileOutcome.DATABASE_BUSY, failure_code=ProfileFailureCode.DATABASE_BUSY, retry_after_seconds=retry
    )
    response = client.patch(path, json={"updates": [{"key": "identity.email", "value": "private@example.com"}]})
    assert response.status_code == 503
    assert response.json() == {"detail": "Authentication database is busy. Please retry shortly."}
    assert response.headers["Retry-After"] == str(retry)
    state.audits.assert_not_awaited()


@pytest.mark.parametrize("path", PATHS)
def test_execution_failure_reaches_existing_global_handler_with_request_id(transport, path):
    client, state = transport
    state.result = ProfileCommandResult(
        outcome=ProfileOutcome.EXECUTION_FAILED, failure_code=ProfileFailureCode.EXECUTION_FAILED
    )
    response = client.patch(
        path,
        headers={"X-Request-ID": "task16-request"},
        json={"updates": [{"key": "identity.email", "value": "private@example.com"}]},
    )
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_server_error", "message": "Internal server error", "request_id": "task16-request"}
    }
    assert response.headers["X-Request-ID"] == "task16-request"
    state.audits.assert_not_awaited()


@pytest.mark.parametrize("path", PATHS)
def test_nested_domain_error_serializes_read_only_containers(transport, path):
    client, state = transport
    state.result = ProfileCommandResult(
        outcome=ProfileOutcome.PLAN_REJECTED,
        failure_code=ProfileFailureCode.UNKNOWN_KEY,
        rejections=(ProfileRejection(key="", ordinal=0, code=ProfileErrorCode.UNKNOWN_KEY),),
    )
    response = client.patch(path, json={"updates": [{"key": "", "value": "private"}]})
    expected = {
        "error_code": "profile_update_unknown_key",
        "detail": "One or more keys are not recognized",
        "errors": [{"key": "", "message": "unknown_key"}],
    }
    assert response.status_code == 400
    assert response.json() == ({"detail": expected} if "/v2/" in path else expected)
    state.audits.assert_not_awaited()


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("dry_run", [False, True])
def test_order_naive_transport_version_and_committed_only_self_audit(transport, path, dry_run):
    client, state = transport
    keys = ("preferences.ui.theme", "preferences.ui.theme")
    state.result = ProfileCommandResult(
        outcome=ProfileOutcome.DRY_RUN_ACCEPTED if dry_run else ProfileOutcome.SUCCESS,
        profile_version=VERSION,
        accepted_keys=keys,
        applied_keys=() if dry_run else keys,
    )
    response = client.patch(
        path,
        json={
            "dry_run": dry_run,
            "profile_version": "2026-07-25T00:00:00",
            "updates": [{"key": keys[0], "value": "private1"}, {"key": keys[1], "value": "private2"}],
        },
    )
    assert response.status_code == 200
    assert response.json()["applied"] == list(keys)
    assert state.commands[0].expected_version == VERSION
    assert state.commands[0].updates == ((keys[0], "private1"), (keys[1], "private2"))
    assert state.audits.await_count == (1 if not dry_run or "/admin/" in path else 0)
    assert "private" not in str(state.audits.call_args_list)
