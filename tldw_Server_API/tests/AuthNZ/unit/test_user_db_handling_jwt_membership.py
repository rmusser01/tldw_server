"""Tests for JWT membership and impersonation claim validation."""

import builtins
import secrets
from hashlib import sha256
from types import SimpleNamespace
from typing import Any

import pytest
from anyio import sleep_forever
from fastapi import HTTPException
from starlette.requests import ClientDisconnect, Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as user_handling
from tldw_Server_API.app.core.exceptions import MembershipReadError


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
    monkeypatch.setattr(user_handling, "list_active_scope_memberships_for_user", _list_memberships)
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
    monkeypatch.setattr(user_handling, "list_active_scope_memberships_for_user", _fake_list_memberships)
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
@pytest.mark.parametrize("error", [RuntimeError("membership backend down"), MembershipReadError()])
async def test_verify_jwt_denies_when_membership_lookup_fails(monkeypatch, error):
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
        raise error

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
    monkeypatch.setattr(user_handling, "list_active_scope_memberships_for_user", _failing_memberships)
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
@pytest.mark.parametrize("admission", ["unready", "maintenance", "revoked", "single-user", "stale-verifier"])
async def test_preview_ingress_preserves_canonical_membership_and_revocation(
    monkeypatch, ingress_fallback_lookups, admission,
):
    from tldw_Server_API.app.api.v1.API_Deps import workspace_tool_preview as preview_http
    from tldw_Server_API.app.core.AuthNZ import jwt_service
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_operation_is_open
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
    from tldw_Server_API.app.services import admin_system_ops_service

    jwt = JWTService(Settings(
        _env_file=None, AUTH_MODE="single_user" if admission == "stale-verifier" else "multi_user",
        DATABASE_URL="sqlite:///:memory:", JWT_ALGORITHM="HS256",
        JWT_SECRET_KEY=secrets.token_urlsafe(48), SINGLE_USER_API_KEY=secrets.token_urlsafe(48),
    ))
    monkeypatch.setattr(user_handling.get_settings(), "AUTH_MODE", "single_user" if admission == "single-user" else "multi_user")
    # The ingress middleware derives CSRF keys from the shared settings, not the verifier above.
    monkeypatch.setattr(user_handling.get_settings(), "API_KEY_PEPPER", secrets.token_urlsafe(48))
    claims = {
        "org_ids": [1],
        "team_ids": [10],
        "active_org_id": 1,
        "active_team_id": 10,
    }
    events = []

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
        events.append("user")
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
        async def is_token_blacklisted(self, bearer, _jti):
            assert bearer == jwt_value
            events.append("revocation")
            return admission == "revoked"

        async def revoked_token_exception(self, _bearer, denied):
            return denied

    async def _fake_get_session_manager():
        return _StubSessionManager()

    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.AuthNZ.repos.users_repo.AuthnzUsersRepo.from_pool",
        _fake_from_pool,
    )
    monkeypatch.setattr(user_handling, "list_active_scope_memberships_for_user", _fake_list_memberships)
    monkeypatch.setattr(user_handling, "apply_scoped_permissions", _fake_apply_scoped_permissions)
    monkeypatch.setattr(user_handling, "get_session_manager", _fake_get_session_manager)
    monkeypatch.setattr(user_handling, "_enrich_user_with_rbac", lambda *_args, **_kwargs: (["user"], [], False))

    jwt_value = jwt.create_access_token(1, "tester", "user", additional_claims=claims)
    session_name = user_handling.get_settings().SINGLE_USER_SESSION_COOKIE_NAME
    headers = [(b"authorization", f"Bearer {jwt_value}".encode()), (b"content-type", b"application/json"),
               (b"cookie", f"{session_name}=ignored".encode())]
    body_read = False

    async def receive():
        nonlocal body_read
        if body_read:
            await sleep_forever()
        body_read = True
        return {"type": "http.request", "body": b'{"conversation_id":"saved-chat"}'}

    def maintenance_state(*, strict):
        assert strict is True
        events.append("maintenance")
        return {"enabled": admission == "maintenance"}

    def missing_resources(_request, owner_id):
        assert owner_id == "1"
        events.append("resources")
        return None

    serve_verified = preview_http._serve_verified_preview

    async def observe_adapter(request, *, ingress_path=None):
        if ingress_path is None:
            return await serve_verified(request)
        principal = preview_http._request_principal(request)
        assert principal is request.state.auth.principal
        assert request.state._verified_unscoped_access_bearer_digest == sha256(jwt_value.encode()).digest()
        assert (principal.org_ids, principal.active_org_id) == ([1], 1)
        assert (principal.team_ids, principal.active_team_id) == ([10], 10)
        assert principal.user_id == 1 and principal.username == "tester" and "media.read" in principal.permissions
        return await serve_verified(request, ingress_path=ingress_path)

    monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(admin_system_ops_service, "get_maintenance_state", maintenance_state)
    monkeypatch.setattr(preview_http, "_serve_verified_preview", observe_adapter)
    monkeypatch.setattr(preview_http, "_published_resources", missing_resources)

    async def terminal(scope, receive, send):
        request = Request(scope, receive)
        assert current_operation_is_open()
        assert request.state.rg_ingress_entity == (
            "ip:127.0.0.1" if admission in {"single-user", "stale-verifier"} else "user:1"
        )
        assert (await preview_http.serve_workspace_tool_preview(request)).status_code == 401
        assert not body_read
        inherited_scope = get_scope()
        response = await preview_http.serve_workspace_tool_preview_ingress(request)
        assert response.headers["cache-control"] == "no-store"
        assert get_scope() is inherited_scope
        await response(scope, receive, send)

    denied = admission in {"revoked", "single-user", "stale-verifier"}
    assert await _call_preview_ingress(terminal, headers, receive, monkeypatch, declare_preview=True) == (
        [401] if denied else [503]
    )
    assert events == ({"revoked": ["revocation"], "single-user": [], "stale-verifier": []}.get(
        admission, ["revocation", "user", "maintenance"] + (["resources"] if admission == "unready" else []),
    ))
    assert body_read == (admission == "unready")
    assert ingress_fallback_lookups == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("post_body", "expected_status"), [("extra", 503), ("disconnect", 499), ("mixed", None)])
async def test_preview_post_body_receive_through_ingress_middleware(
    monkeypatch, ingress_fallback_lookups, post_body, expected_status,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps import workspace_tool_preview
    from tldw_Server_API.app.api.v1.utils.exception_handlers import client_disconnect_handler

    frames = [b'{"conversation_id":', b'"saved-chat"}']
    reads = 0

    async def receive():
        nonlocal reads
        reads += 1
        if frames:
            return {"type": "http.request", "body": frames.pop(0), "more_body": bool(frames)}
        assert reads == 3, "Expected exactly one receive after the final body frame"
        if post_body == "disconnect":
            raise ClientDisconnect()
        if post_body == "mixed":
            raise builtins.ExceptionGroup("transport", [OSError("connection lost"), ValueError("unexpected error")])
        return {"type": "http.request", "body": b""}

    async def terminal(scope, receive, send):
        request = Request(scope, receive)
        assert await request.body() == b'{"conversation_id":"saved-chat"}'

        async def read(*_admission):
            await sleep_forever()

        try:
            response = await workspace_tool_preview._run_preview_while_connected(request, read)
        except ClientDisconnect as exc:
            response = await client_disconnect_handler(request, exc)
        if response.status_code == 503:
            assert response.headers["cache-control"] == "no-store"
        await response(scope, receive, send)

    call = _call_preview_ingress(terminal, [], receive, monkeypatch, declare_preview=True)
    if expected_status is None:
        with pytest.raises(builtins.ExceptionGroup) as caught:
            await call
        assert caught.value.subgroup(ValueError) is not None
    else:
        assert await call == [expected_status]
    assert reads == 3 and not ingress_fallback_lookups


_PROBE_PATH = "/api/v1/__verification__"


async def _call_preview_ingress(
    terminal, headers, receive, monkeypatch, *, declare_preview=False, path=_PROBE_PATH, root_path="",
    draining=False, policy_available=True, rpm=60, repeat=1,
) -> list[int]:
    """Run the admission layers in their assembled order, with no routes or socket."""
    from starlette.applications import Starlette

    from tldw_Server_API.app.core.AuthNZ.csrf_protection import CSRFProtectionMiddleware
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
    from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
    from tldw_Server_API.app.core.Resource_Governance.middleware_simple import RGSimpleMiddleware
    from tldw_Server_API.app.core.Security.drain_gate_middleware import DrainGateMiddleware
    from tldw_Server_API.app.core.Usage.llm_budget_middleware import LLMBudgetMiddleware
    from tldw_Server_API.app.services.app_lifecycle import get_or_create_lifecycle_state

    monkeypatch.delenv("RG_POLICY_PATH", raising=False)
    loader = SimpleNamespace(
        get_snapshot=lambda: SimpleNamespace(route_map={"by_path": {
            _PROBE_PATH if declare_preview else path: "probe",
        }}, tenant={}, policies={}),
        get_policy=lambda _: {"requests": {"rpm": rpm, "burst": rpm}, "scopes": ["user", "ip"]},
    )
    app = Starlette()
    app.state.rg_policy_loader = loader if policy_available else None
    app.state.rg_governor = MemoryResourceGovernor(policy_loader=loader)
    if declare_preview:
        app.state._tldw_bearer_only_ingress_path = _PROBE_PATH
    get_or_create_lifecycle_state(app).draining = draining
    ingress = DrainGateMiddleware(ChaChaOperationMiddleware(
        CSRFProtectionMiddleware(LLMBudgetMiddleware(RGSimpleMiddleware(terminal))),
    ))
    status_codes = []

    async def send(message):
        if message["type"] == "http.response.start":
            status_codes.append(message["status"])

    for _ in range(repeat):
        await ingress({
            **_build_request().scope, "method": "POST", "app": app, "path": path,
            "root_path": root_path, "scheme": "http", "headers": headers,
        }, receive, send)
    assert len(status_codes) == repeat
    return status_codes


@pytest.fixture
def ingress_fallback_lookups(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import api_key_manager, auth_principal_resolver, csrf_protection, jwt_service
    from tldw_Server_API.app.core.AuthNZ.exceptions import InvalidTokenError
    from tldw_Server_API.app.core.Usage import llm_budget_middleware

    lookups = []

    async def key_hash(*_args, **_kwargs):
        lookups.append("key hash")
        return None

    async def key_manager(*_args, **_kwargs):
        lookups.append("key manager")
        return SimpleNamespace(validate_api_key=key_hash)

    async def key_auth(*_args, **_kwargs):
        lookups.append("key authentication")
        raise HTTPException(status_code=401)

    async def browser_session(*_args, **_kwargs):
        lookups.append("cookie session")
        return None

    def decode_invalid(_token):
        raise InvalidTokenError("Unsigned test credential")

    monkeypatch.setattr(api_key_manager, "get_api_key_manager", key_manager)
    monkeypatch.setattr(llm_budget_middleware, "resolve_api_key_by_hash", key_hash)
    monkeypatch.setattr(user_handling, "authenticate_api_key_user", key_auth)
    monkeypatch.setattr(auth_principal_resolver, "validate_single_user_session", browser_session)
    monkeypatch.setattr(csrf_protection, "validate_single_user_session", browser_session)
    monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: SimpleNamespace(
        decode_access_token=decode_invalid, has_multi_user_signing_authority=True,
    ))
    monkeypatch.setattr(user_handling, "get_jwt_service", jwt_service.get_jwt_service)
    monkeypatch.setenv("CSRF_ENABLED", "1")
    settings = user_handling.get_settings()
    monkeypatch.setattr(settings, "AUTH_MODE", "single_user")
    monkeypatch.setattr(settings, "CSRF_BIND_TO_USER", True)
    monkeypatch.setattr(settings, "VIRTUAL_KEYS_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_BUDGET_ENFORCE", True)
    monkeypatch.setattr(settings, "LLM_BUDGET_ENDPOINTS", ["/deploy/api/v1/", "/api/v1/"])
    return lookups


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", ["x-api-key", "bearer-key", "mixed", "cookie", "duplicate", "invalid", "padded"])
async def test_reserved_preview_path_rates_unsupported_credentials_without_fallback(
    monkeypatch, ingress_fallback_lookups, credential,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps import workspace_tool_preview as preview_http
    from tldw_Server_API.app.core.AuthNZ import jwt_service
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    jwt = jwt_service.JWTService(Settings(
        _env_file=None, AUTH_MODE="multi_user", DATABASE_URL="sqlite:///:memory:",
        JWT_ALGORITHM="HS256", JWT_SECRET_KEY=secrets.token_urlsafe(48),
    ))
    signed_header = (b"authorization", f"Bearer {jwt.create_access_token(1, 'tester', 'user')}".encode())
    if credential in {"mixed", "duplicate", "padded"}:
        monkeypatch.setattr(user_handling.get_settings(), "AUTH_MODE", "multi_user")
        monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: pytest.fail("RG must not decode this input"))

        async def forbid_verification(*_args, **_kwargs):
            pytest.fail("The adapter must not verify this input")

        monkeypatch.setattr(preview_http, "verify_jwt_and_fetch_user", forbid_verification)

    session_name = user_handling.get_settings().SINGLE_USER_SESSION_COOKIE_NAME
    credential_headers = {
        "x-api-key": [(b"x-api-key", b"fixture-key")],
        "bearer-key": [(b"authorization", b"Bearer fixture-key")],
        "mixed": [(b"x-api-key", b""), signed_header],
        "cookie": [(b"cookie", f"{session_name}=fixture; csrf_token=fixture.unbound".encode()),
                   (b"x-csrf-token", b"fixture.unbound")],
        "duplicate": [signed_header, signed_header],
        "invalid": [(b"authorization", b"Bearer YQ.Yg.Yw")],
        "padded": [(b"authorization", b"Bearer YQ==.Yg.Yw")],
    }

    async def receive():
        pytest.fail("Unsupported credentials must not admit the preview body")

    reached = []

    async def terminal(scope, receive, send):
        request = Request(scope, receive)
        reached.append(getattr(request.state, "rg_ingress_entity", None))
        response = await preview_http.serve_workspace_tool_preview_ingress(request)
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.headers["cache-control"] == "no-store"
        await response(scope, receive, send)

    responses = await _call_preview_ingress(
        terminal, [(b"content-type", b"application/json"), *credential_headers[credential]], receive, monkeypatch,
        declare_preview=True, path="/deploy" + _PROBE_PATH + "/", root_path="/deploy", rpm=1, repeat=2,
    )
    assert ingress_fallback_lookups == []
    assert responses == [401, 429]
    assert reached == ["ip:127.0.0.1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_by", ["drain", "csrf", "missing-policy"])
async def test_reserved_preview_path_keeps_outer_rejections(monkeypatch, ingress_fallback_lookups, blocked_by):
    session_name = user_handling.get_settings().SINGLE_USER_SESSION_COOKIE_NAME
    headers = [(b"cookie", f"{session_name}=fixture".encode()), (b"content-type", b"application/json")]
    if blocked_by == "missing-policy":
        headers.append((b"x-api-key", b"fixture-key"))

    async def receive():
        pytest.fail("The request must be rejected before its body is read")

    async def terminal(_scope, _receive, _send):
        pytest.fail("A rejected request must not reach bearer verification")

    assert await _call_preview_ingress(
        terminal, headers, receive, monkeypatch, declare_preview=True, draining=blocked_by == "drain",
        policy_available=blocked_by != "missing-policy", rpm=1, repeat=2,
    ) == ([403, 403] if blocked_by == "csrf" else [503, 503])
    assert ingress_fallback_lookups == []


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", ["key", "cookie"])
@pytest.mark.parametrize(("path", "root_path"), [(_PROBE_PATH + "-neighbor", ""), (_PROBE_PATH, _PROBE_PATH)])
async def test_ordinary_ingress_still_resolves_credentials_next_to_the_reserved_path(
    monkeypatch, ingress_fallback_lookups, credential, path, root_path,
):
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import serve_workspace_tool_preview

    headers = [(b"x-bearer-only-ingress", b"1"), (b"content-type", b"application/json")]
    if credential == "key":
        headers.append((b"x-api-key", b"fixture-key"))
        expected_lookup = ["key hash", "key manager", "key hash", "key authentication"]
    else:
        session_name = user_handling.get_settings().SINGLE_USER_SESSION_COOKIE_NAME
        headers.extend([(b"cookie", f"{session_name}=fixture; csrf_token=fixture.unbound".encode()),
                        (b"x-csrf-token", b"fixture.unbound")])
        expected_lookup = ["cookie session", "cookie session"]

    async def receive():
        pytest.fail("The unsupported credential must be rejected before reading its body")

    async def terminal(scope, receive, send):
        assert ingress_fallback_lookups == expected_lookup
        response = await serve_workspace_tool_preview(Request(scope, receive))
        await response(scope, receive, send)

    assert await _call_preview_ingress(
        terminal, headers, receive, monkeypatch, declare_preview=True, path=path, root_path=root_path,
    ) == [401]


@pytest.mark.asyncio
@pytest.mark.parametrize(("declaration", "method", "verifier_error", "signal", "expected"), [
    ("absent", "POST", 401, None, 503),
    ("child", "POST", 401, None, 503),
    ("outer", "GET", 401, None, 405),
    ("outer", "POST", 401, "session_replaced", 401),
    ("outer", "POST", 403, None, 403),
    ("outer", "POST", 423, "account_locked", 423),
    ("outer", "POST", "inactive", None, 400),
    ("outer", "POST", "config", None, 503),
    ("outer", "POST", 500, None, 503),
])
async def test_preview_ingress_refuses_before_body_and_redacts_verifier_errors(
    monkeypatch, declaration, method, verifier_error, signal, expected,
):
    from starlette.applications import Starlette

    from tldw_Server_API.app.api.v1.API_Deps import workspace_tool_preview as preview_http
    from tldw_Server_API.app.core.AuthNZ.exceptions import ConfigurationError
    from tldw_Server_API.app.core.exceptions import InactiveUserError
    from tldw_Server_API.app.core.Security.drain_gate_middleware import DrainGateMiddleware

    attempts = []
    responses = []

    async def verify(_request, token):
        attempts.append(token)
        if verifier_error == "inactive":
            raise InactiveUserError("private verifier information")
        if verifier_error == "config":
            raise ConfigurationError("fixture", "private verifier information")
        raise HTTPException(status_code=verifier_error, detail={"code": signal, "message": "private verifier information"})

    async def receive():
        pytest.fail("The rejected request must not read its body")

    async def send(_message):
        pass

    async def terminal(scope, receive, send):
        response = await preview_http.serve_workspace_tool_preview_ingress(Request(scope, receive))
        responses.append(response)
        await response(scope, receive, send)

    async def after_outer_app(scope, receive, send):
        if declaration == "child":
            child = Starlette()
            child.state._tldw_bearer_only_ingress_path = _PROBE_PATH
            await DrainGateMiddleware(terminal)({**scope, "app": child}, receive, send)
        else:
            await terminal(scope, receive, send)

    monkeypatch.setattr(preview_http, "verify_jwt_and_fetch_user", verify)
    monkeypatch.setattr(user_handling.get_settings(), "AUTH_MODE", "multi_user")
    app = Starlette()
    if declaration == "outer":
        app.state._tldw_bearer_only_ingress_path = _PROBE_PATH
    await DrainGateMiddleware(after_outer_app)({
        **_build_request().scope, "method": method, "app": app, "path": _PROBE_PATH,
        "headers": [(b"authorization", b"Bearer YQ.Yg.Yw")],
    }, receive, send)
    response, = responses
    assert response.status_code == expected
    assert response.headers["cache-control"] == "no-store"
    assert b"private verifier information" not in response.body
    if signal is not None:
        assert response.body == b'{"detail":{"code":"' + signal.encode() + b'"}}'
    assert attempts == (["YQ.Yg.Yw"] if declaration == "outer" and method == "POST" else [])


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
