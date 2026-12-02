"""Tests for JWT membership and impersonation claim validation."""

import secrets
from hashlib import sha256
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as user_handling


def _build_request(client_ip: str = "127.0.0.1") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/test",
        "headers": [],
        "client": (client_ip, 0),
    }
    return Request(scope)


def _install_valid_jwt_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, object],
) -> None:
    """Install valid repository collaborators around a supplied JWT payload."""

    class _StubJWT:
        def decode_access_token(self, _token: str) -> dict[str, object]:
            """Return the configured decoded token."""
            return payload

    class _StubUsersRepo:
        async def get_user_by_id(self, user_id: int) -> dict[str, object]:
            """Return the fixture user by numeric ID."""
            return {
                "id": user_id,
                "username": "targetuser",
                "email": "target@example.com",
                "is_active": True,
                "role": "user",
            }

        async def get_user_by_uuid(self, _identifier: str) -> None:
            """Return no UUID match for this fixture."""
            return None

        async def get_user_by_username(self, _username: str) -> None:
            """Return no username match for this fixture."""
            return None

    async def _from_pool() -> _StubUsersRepo:
        """Return the fixture repository."""
        return _StubUsersRepo()

    async def _list_memberships(_user_id: int) -> list[object]:
        """Return no scoped memberships."""
        return []

    async def _apply_scoped_permissions(**kwargs: Any) -> SimpleNamespace:
        """Preserve the base permissions in a neutral scope."""
        return SimpleNamespace(
            permissions=list(kwargs.get("base_permissions") or []),
            active_org_id=None,
            active_team_id=None,
        )

    class _StubSessionManager:
        async def is_token_blacklisted(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> bool:
            """Treat the fixture token as active."""
            return False

    async def _get_session_manager() -> _StubSessionManager:
        """Return the fixture session manager."""
        return _StubSessionManager()

    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: _StubJWT())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.users_repo.AuthnzUsersRepo.from_pool",
        _from_pool,
    )
    monkeypatch.setattr(user_handling, "list_memberships_for_user", _list_memberships)
    monkeypatch.setattr(user_handling, "apply_scoped_permissions", _apply_scoped_permissions)
    monkeypatch.setattr(user_handling, "get_session_manager", _get_session_manager)
    monkeypatch.setattr(
        user_handling,
        "_enrich_user_with_rbac",
        lambda *_args, **_kwargs: (["user"], [], False),
    )
    monkeypatch.setattr(user_handling, "set_scope", lambda *_, **__: None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claims", "unscoped"),
    [
        ({}, True),
        ({"scope": "an-existing-operation"}, False),
        ({"allowed_paths": ["/an-existing-operation"]}, False),
        ({"impersonation": True, "impersonated_by": 5}, False),
    ],
)
async def test_only_verified_unscoped_personal_access_sets_preview_authority(monkeypatch, claims, unscoped):
    _install_valid_jwt_dependencies(monkeypatch, {"sub": "1", **claims})
    request = _build_request()
    # A scoped access token may already have passed its own route guard. It is still not preview authority.
    request.state._token_scope_enforced = True
    request.state._verified_unscoped_access_principal = object()
    request.state._verified_unscoped_access_bearer_digest = b"prior evidence"

    jwt_value = ".".join(("fake", "jwt", "token"))
    await user_handling.verify_jwt_and_fetch_user(request, token=jwt_value)

    evidence = request.state._verified_unscoped_access_principal
    if unscoped:
        principal = request.state.auth.principal
        assert evidence == principal and evidence is not principal
        principal.permissions.append("mcp:*")
        assert "mcp:*" not in evidence.permissions
        assert request.state._verified_unscoped_access_bearer_digest == sha256(jwt_value.encode()).digest()
    else:
        assert evidence is None
        assert request.state._verified_unscoped_access_bearer_digest is None


@pytest.mark.asyncio
async def test_verify_jwt_rejects_stale_token_org_team_claims(monkeypatch):
    payload = {
        "sub": "1",
        "org_ids": [999],
        "team_ids": [888],
        "active_org_id": 999,
        "active_team_id": 888,
    }

    class _StubJWT:
        def decode_access_token(self, _token: str):
            return payload

    class _StubUsersRepo:
        async def get_user_by_id(self, _user_id: int):
            return {
                "id": 1,
                "username": "tester",
                "email": "tester@example.com",
                "is_active": True,
                "role": "user",
            }

        async def get_user_by_uuid(self, _identifier: str):
            return None

        async def get_user_by_username(self, _username: str):
            return None

    async def _fake_from_pool():
        return _StubUsersRepo()

    async def _fake_list_memberships(_user_id: int):
        return [
            {"org_id": 1, "team_id": 10},
            {"org_id": 2, "team_id": 20},
        ]

    class _StubSessionManager:
        async def is_token_blacklisted(self, *_args, **_kwargs):
            return False

    async def _fake_get_session_manager():
        return _StubSessionManager()

    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: _StubJWT())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.users_repo.AuthnzUsersRepo.from_pool",
        _fake_from_pool,
    )
    monkeypatch.setattr(user_handling, "list_memberships_for_user", _fake_list_memberships)
    monkeypatch.setattr(user_handling, "get_session_manager", _fake_get_session_manager)
    monkeypatch.setattr(
        user_handling,
        "_enrich_user_with_rbac",
        lambda *_args, **_kwargs: (["user"], [], False),
    )
    monkeypatch.setattr(user_handling, "set_scope", lambda *_, **__: None)

    request = _build_request()
    jwt_value = ".".join(("fake", "jwt", "token"))

    with pytest.raises(HTTPException) as exc_info:
        await user_handling.verify_jwt_and_fetch_user(request, token=jwt_value)

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_verify_jwt_denies_when_membership_lookup_fails(monkeypatch):
    payload = {"sub": "1"}

    class _StubJWT:
        def decode_access_token(self, _token: str):
            return payload

    class _StubUsersRepo:
        async def get_user_by_id(self, _user_id: int):
            return {
                "id": 1,
                "username": "tester",
                "email": "tester@example.com",
                "is_active": True,
                "role": "user",
            }

        async def get_user_by_uuid(self, _identifier: str):
            return None

        async def get_user_by_username(self, _username: str):
            return None

    async def _fake_from_pool():
        return _StubUsersRepo()

    async def _failing_memberships(_user_id: int):
        raise RuntimeError("membership backend down")

    async def _unexpected_apply_scoped_permissions(**_kwargs):
        raise AssertionError("apply_scoped_permissions should not run after membership failure")

    class _StubSessionManager:
        async def is_token_blacklisted(self, *_args, **_kwargs):
            return False

    async def _fake_get_session_manager():
        return _StubSessionManager()

    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: _StubJWT())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.users_repo.AuthnzUsersRepo.from_pool",
        _fake_from_pool,
    )
    monkeypatch.setattr(user_handling, "list_memberships_for_user", _failing_memberships)
    monkeypatch.setattr(user_handling, "apply_scoped_permissions", _unexpected_apply_scoped_permissions)
    monkeypatch.setattr(user_handling, "get_session_manager", _fake_get_session_manager)
    monkeypatch.setattr(user_handling, "_enrich_user_with_rbac", lambda *_args, **_kwargs: (["user"], [], False))
    monkeypatch.setattr(user_handling, "set_scope", lambda *_, **__: None)

    request = _build_request()

    with pytest.raises(HTTPException) as exc_info:
        await user_handling.verify_jwt_and_fetch_user(request, token="fake.jwt.token")

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == "Token membership could not be validated"


@pytest.mark.asyncio
async def test_verify_jwt_sanitizes_user_model_validation_failure(monkeypatch):
    payload = {"sub": "1"}

    class _StubJWT:
        def decode_access_token(self, _token: str):
            return payload

    class _StubUsersRepo:
        async def get_user_by_id(self, _user_id: int):
            return {
                "id": 1,
                "email": "tester@example.com",
                "is_active": True,
                "role": "user",
            }

        async def get_user_by_uuid(self, _identifier: str):
            return None

        async def get_user_by_username(self, _username: str):
            return None

    async def _fake_from_pool():
        return _StubUsersRepo()

    class _StubSessionManager:
        async def is_token_blacklisted(self, *_args, **_kwargs):
            return False

    async def _fake_get_session_manager():
        return _StubSessionManager()

    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: _StubJWT())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.users_repo.AuthnzUsersRepo.from_pool",
        _fake_from_pool,
    )
    monkeypatch.setattr(user_handling, "get_session_manager", _fake_get_session_manager)
    monkeypatch.setattr(
        user_handling,
        "_enrich_user_with_rbac",
        lambda *_args, **_kwargs: (["user"], [], False),
    )

    request = _build_request()
    jwt_value = ".".join(("fake", "jwt", "token"))

    with pytest.raises(HTTPException) as exc_info:
        await user_handling.verify_jwt_and_fetch_user(request, token=jwt_value)

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Error processing user data: Invalid format."
    assert "username" not in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_verify_jwt_accepts_valid_membership_claims(monkeypatch):
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import (
        _request_principal,
        serve_workspace_tool_preview,
        workspace_preview_bearer,
    )
    from tldw_Server_API.app.core.AuthNZ import jwt_service
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_operation_is_open
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.services import admin_system_ops_service

    jwt = JWTService(Settings(
        _env_file=None, AUTH_MODE="multi_user", DATABASE_URL="sqlite:///:memory:",
        JWT_ALGORITHM="HS256", JWT_SECRET_KEY=secrets.token_urlsafe(48),
    ))
    claims = {
        "org_ids": [1],
        "team_ids": [10],
        "active_org_id": 1,
        "active_team_id": 10,
    }

    class _StubUsersRepo:
        async def get_user_by_id(self, _user_id: int):
            return {
                "id": 1,
                "username": "tester",
                "email": "tester@example.com",
                "is_active": True,
                "role": "user",
            }

        async def get_user_by_uuid(self, _identifier: str):
            return None

        async def get_user_by_username(self, _username: str):
            return None

    async def _fake_from_pool():
        return _StubUsersRepo()

    async def _fake_list_memberships(_user_id: int):
        return [
            {"org_id": 1, "team_id": 10},
            {"org_id": 2, "team_id": 20},
        ]

    async def _fake_apply_scoped_permissions(**kwargs):
        return SimpleNamespace(
            permissions=list(kwargs.get("base_permissions") or []) + ["media.read"],
            active_org_id=1,
            active_team_id=10,
        )

    class _StubSessionManager:
        async def is_token_blacklisted(self, *_args, **_kwargs):
            return False

    async def _fake_get_session_manager():
        return _StubSessionManager()

    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.users_repo.AuthnzUsersRepo.from_pool",
        _fake_from_pool,
    )
    monkeypatch.setattr(user_handling, "list_memberships_for_user", _fake_list_memberships)
    monkeypatch.setattr(user_handling, "apply_scoped_permissions", _fake_apply_scoped_permissions)
    monkeypatch.setattr(user_handling, "get_session_manager", _fake_get_session_manager)
    monkeypatch.setattr(user_handling, "_enrich_user_with_rbac", lambda *_args, **_kwargs: (["user"], [], False))

    jwt_value = jwt.create_access_token(1, "tester", "user", additional_claims=claims)
    headers = [(b"authorization", f"Bearer {jwt_value}".encode()), (b"content-type", b"application/json")]
    body_read = False

    async def receive():
        nonlocal body_read
        body_read = True
        return {"type": "http.request", "body": b'{"conversation_id":"saved-chat"}'}

    monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(user_handling.get_settings(), "AUTH_MODE", "multi_user")
    monkeypatch.setattr(admin_system_ops_service, "get_maintenance_state", lambda **_: {"enabled": False})

    async def terminal(scope, receive, send):
        request = Request(scope, receive)
        assert current_operation_is_open()
        assert request.state.rg_ingress_entity == "user:1"
        assert (await serve_workspace_tool_preview(request)).status_code == 401
        assert not body_read

        bearer = workspace_preview_bearer(request)
        assert bearer == jwt_value
        with scoped_context(user_id=None):
            user = await user_handling.verify_jwt_and_fetch_user(request, token=bearer)
            principal = _request_principal(request)
            assert principal is request.state.auth.principal
            assert request.state._verified_unscoped_access_bearer_digest == sha256(bearer.encode()).digest()
            assert (principal.org_ids, principal.active_org_id) == ([1], 1)
            assert (principal.team_ids, principal.active_team_id) == ([10], 10)
            response = await serve_workspace_tool_preview(request)
        assert body_read  # Canonical auth passed. This worker has no preview stores.
        assert user.id == 1 and user.username == "tester" and "media.read" in list(user.permissions or [])
        assert (user.org_ids, user.active_org_id) == ([1], 1)
        assert (user.team_ids, user.active_team_id) == ([10], 10)
        assert (request.state.org_ids, request.state.team_ids) == ([1], [10])
        await response(scope, receive, send)

    assert await _call_preview_ingress(terminal, headers, receive, monkeypatch) == 503


async def _call_preview_ingress(terminal, headers, receive, monkeypatch) -> int:
    """Run the two admission layers in their assembled order, with no router or socket."""
    from starlette.applications import Starlette

    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
    from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
    from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware

    monkeypatch.delenv("RG_POLICY_PATH", raising=False)
    path = "/api/v1/__verification__"
    loader = SimpleNamespace(
        get_snapshot=lambda: SimpleNamespace(route_map={"by_path": {path: "probe"}}, tenant={}, policies={}),
        get_policy=lambda _: {"requests": {"rpm": 60, "burst": 60}, "scopes": ["user", "ip"]},
    )
    app = Starlette()
    app.state.rg_policy_loader = loader
    app.state.rg_governor = MemoryResourceGovernor(policy_loader=loader)
    status_codes = []

    async def send(message):
        if message["type"] == "http.response.start":
            status_codes.append(message["status"])

    await ChaChaOperationMiddleware(RGSimpleMiddleware(terminal))({
        **_build_request().scope, "method": "POST", "app": app, "path": path,
        "scheme": "http", "headers": headers,
    }, receive, send)
    assert len(status_codes) == 1
    return status_codes[0]


@pytest.mark.asyncio
async def test_preview_bearer_gate_is_later_than_ingress_key_resolution(monkeypatch):
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import serve_workspace_tool_preview
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    monkeypatch.setattr(user_handling.get_settings(), "AUTH_MODE", "multi_user")
    events = []

    async def rejected_key_lookup(request, _key):
        assert getattr(request.state, user_handling.API_KEY_USAGE_DEFERRED)
        events.append("ingress lookup")
        raise HTTPException(status_code=401)

    async def receive():
        pytest.fail("The unsupported credential must be rejected before reading its body")

    async def terminal(scope, receive, send):
        events.append("bearer gate")
        response = await serve_workspace_tool_preview(Request(scope, receive))
        await response(scope, receive, send)

    monkeypatch.setattr(user_handling, "authenticate_api_key_user", rejected_key_lookup)
    with scoped_context(user_id=None):
        assert await _call_preview_ingress(terminal, [(b"x-api-key", b"test-only-key")], receive, monkeypatch) == 401
    assert events == ["ingress lookup", "bearer gate"]


@pytest.mark.asyncio
async def test_verify_jwt_preserves_strict_impersonation_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve a valid strict impersonation claim pair."""
    _install_valid_jwt_dependencies(
        monkeypatch,
        {
            "sub": "42",
            "username": "targetuser",
            "impersonation": True,
            "impersonated_by": 1,
        },
    )

    request = _build_request()
    user = await user_handling.verify_jwt_and_fetch_user(request, token="fake.jwt.token")

    assert user.impersonation is True
    assert user.impersonated_by == 1
    principal = request.state.auth.principal
    assert principal.user_id == 42
    assert principal.impersonation is True
    assert principal.impersonated_by == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims",
    [
        pytest.param({"impersonation": True}, id="true-without-actor"),
        pytest.param({"impersonation": True, "impersonated_by": "1"}, id="actor-string"),
        pytest.param({"impersonation": True, "impersonated_by": True}, id="actor-bool"),
        pytest.param({"impersonation": "true", "impersonated_by": 1}, id="flag-string"),
        pytest.param({"impersonation": 1, "impersonated_by": 1}, id="flag-int"),
        pytest.param({"impersonation": False, "impersonated_by": 1}, id="false-with-actor"),
        pytest.param({"impersonated_by": 1}, id="actor-without-flag"),
    ],
)
async def test_verify_jwt_rejects_malformed_impersonation_claim_pairs(
    monkeypatch: pytest.MonkeyPatch,
    claims: dict[str, object],
) -> None:
    """Reject malformed impersonation flag and actor combinations."""
    _install_valid_jwt_dependencies(
        monkeypatch,
        {"sub": "42", "username": "targetuser", **claims},
    )

    with pytest.raises(HTTPException) as exc_info:
        await user_handling.verify_jwt_and_fetch_user(_build_request(), token="fake.jwt.token")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Could not validate credentials"


@pytest.mark.asyncio
async def test_verify_jwt_accepts_non_impersonation_token_without_actor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accept a non-impersonation token that omits the actor."""
    _install_valid_jwt_dependencies(
        monkeypatch,
        {"sub": "42", "username": "targetuser", "impersonation": False},
    )

    request = _build_request()
    user = await user_handling.verify_jwt_and_fetch_user(request, token="fake.jwt.token")

    assert user.impersonation is False
    assert user.impersonated_by is None
    assert request.state.auth.principal.impersonation is False
    assert request.state.auth.principal.impersonated_by is None


def test_legacy_user_adapter_preserves_validated_impersonation_context() -> None:
    """Preserve validated impersonation context in the legacy adapter."""
    request = _build_request()
    user = user_handling.User(
        id=42,
        username="targetuser",
        impersonation=True,
        impersonated_by=1,
    )

    principal = auth_deps._principal_from_legacy_active_user_override(request, user)

    assert principal.impersonation is True
    assert principal.impersonated_by == 1
