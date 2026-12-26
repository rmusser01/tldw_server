"""Exercise the mounted evaluation auth dependencies with signed JWTs and counted storage boundaries."""

import secrets
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_auth as auth
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_crud as crud
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as users
from tldw_Server_API.app.core.AuthNZ import auth_principal_resolver, jwt_service, settings
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service

pytestmark = pytest.mark.integration
LIST = "/api/v1/evaluations/"


class _Signed(SimpleNamespace):
    def __repr__(self) -> str:
        return "<signed JWT fixture>"


@pytest.fixture
def signed(monkeypatch: pytest.MonkeyPatch):
    """Keep signature validation, membership filtering and the dependency graph real."""
    config = settings.Settings(
        _env_file=None,
        AUTH_MODE="multi_user",
        DATABASE_URL="sqlite:///:memory:",
        JWT_ALGORITHM="HS256",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        SINGLE_USER_API_KEY=secrets.token_urlsafe(48),
    )
    jwt = jwt_service.JWTService(config)
    decoder = Mock(wraps=jwt.decode_access_token)
    monkeypatch.setattr(jwt, "decode_access_token", decoder)
    monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(users, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(users, "get_settings", lambda: config)
    monkeypatch.setattr(auth_principal_resolver, "get_settings", lambda: config)
    monkeypatch.setattr(settings, "get_settings", lambda: config)
    session = SimpleNamespace(is_token_blacklisted=AsyncMock(return_value=False))
    monkeypatch.setattr(users, "get_session_manager", AsyncMock(return_value=session))
    lookup = AsyncMock(return_value={"id": 17, "username": "reader", "is_active": True})
    monkeypatch.setattr(AuthnzUsersRepo, "from_pool", AsyncMock(return_value=SimpleNamespace(get_user_by_id=lookup)))
    roles = Mock(return_value=(["user"], ["evals.read"], False))
    monkeypatch.setattr(users, "_enrich_user_with_rbac", roles)
    memberships = AsyncMock(return_value=[])
    monkeypatch.setattr(users, "list_active_scope_memberships_for_user", memberships)
    permissions = AsyncMock(
        side_effect=lambda **kwargs: SimpleNamespace(
            permissions=kwargs["base_permissions"], active_org_id=None, active_team_id=None
        )
    )
    monkeypatch.setattr(users, "apply_scoped_permissions", permissions)
    service = SimpleNamespace(list_evaluations=AsyncMock(return_value=([], False)))
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda _: service)
    bearer = jwt.create_access_token(17, "reader", "user")
    return _Signed(
        jwt=jwt,
        config=config,
        session=session,
        decoder=decoder,
        lookup=lookup,
        roles=roles,
        memberships=memberships,
        permissions=permissions,
        service=service,
        bearer=bearer,
        headers={"Authorization": f"Bearer {bearer}"},
    )


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(crud.crud_router, prefix=LIST.rstrip("/"))

    @app.get("/combined", dependencies=[Depends(auth.require_eval_permissions("evals.read"))])
    async def combined(
        request: Request,
        subject: str = Depends(auth.verify_api_key),
        user: users.User = Depends(auth.get_eval_request_user),
        common: users.User = Depends(users.get_request_user),
    ):
        return {
            "subject": subject,
            "shared": user is common is request.state._auth_user,
            "principal": request.state.auth.principal.user_id,
        }

    return app


@pytest.mark.parametrize("prior", ["none", "user", "principal"])
def test_verified_jwt_resolves_once_across_permissions_and_request_caches(signed, prior: str) -> None:
    app = _app()

    @app.middleware("http")
    async def resolve_first(request: Request, call_next):
        if prior == "user":
            await users.get_request_user(request, api_key=None, token=signed.bearer, legacy_token_header=None)
        if prior == "principal":
            await auth_principal_resolver.get_auth_principal(request)
        return await call_next(request)

    with TestClient(app) as client:
        response = client.get("/combined", headers=signed.headers)
    assert response.status_code == 200
    assert response.json() == {"subject": "user_17", "shared": True, "principal": 17}
    assert signed.decoder.call_count == signed.session.is_token_blacklisted.await_count == 1
    assert signed.lookup.await_count == signed.roles.call_count == signed.permissions.await_count == 1
    signed.memberships.assert_awaited_once_with(17)


def test_mounted_list_rechecks_permissions_on_each_request(signed) -> None:
    with TestClient(_app()) as client:
        assert client.get(LIST, headers=signed.headers).status_code == 200
        signed.roles.return_value = (["user"], [], False)
        denied = client.get(LIST, headers=signed.headers)
    assert denied.status_code == 403
    assert denied.json()["detail"] == "Permission denied: missing evals.read"
    assert signed.service.list_evaluations.await_count == 1
    assert signed.service.list_evaluations.await_args.kwargs["created_by"] == "17"
    assert signed.decoder.call_count == signed.lookup.await_count == signed.memberships.await_count == 2


@pytest.mark.parametrize(
    ("case", "status", "code", "message"),
    [
        ("missing", 401, "missing_credentials", "Missing API key or token"),
        ("api_key", 401, "missing_credentials", "Missing API key or token"),
        ("malformed", 401, "invalid_token", "An error occurred during authentication"),
        ("expired", 401, "token_expired", "Token has expired"),
        ("inactive", 400, "inactive_user", "Inactive user"),
        ("scoped", 401, "invalid_credentials", "Invalid API key or token"),
        ("revoked", 401, "invalid_credentials", "Invalid API key or token"),
    ],
)
def test_mounted_auth_errors_preserve_evaluation_contract_in_test_mode(
    signed, monkeypatch: pytest.MonkeyPatch, case: str, status: int, code: str, message: str
) -> None:
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setenv("EVALS_HEAVY_ADMIN_ONLY", "false")
    headers = signed.headers
    if case == "missing":
        headers = {}
    elif case == "api_key":
        headers = {"X-API-KEY": signed.config.SINGLE_USER_API_KEY}
    elif case == "malformed":
        headers = {"Authorization": "Bearer malformed"}
    elif case == "expired":
        expired = signed.jwt.create_access_token(17, "reader", "user", expires_delta=-timedelta(hours=1))
        headers = {"Authorization": f"Bearer {expired}"}
    elif case == "inactive":
        signed.lookup.return_value["is_active"] = False
    elif case == "scoped":
        scoped = signed.jwt.create_access_token(17, "reader", "user", additional_claims={"scope": "workflows"})
        headers = {"Authorization": f"Bearer {scoped}"}
    elif case == "revoked":
        signed.session.is_token_blacklisted.return_value = True
        signed.session.revoked_token_exception = AsyncMock(side_effect=lambda _, exc: exc)
    with TestClient(_app()) as client:
        response = client.get(LIST, headers=headers)
    assert response.status_code == status
    assert response.json()["detail"]["error"] == {"message": message, "type": "authentication_error", "code": code}
    assert signed.decoder.call_count == (0 if case in ("missing", "api_key") else 1)
    assert signed.lookup.await_count == (1 if case == "inactive" else 0)
    signed.service.list_evaluations.assert_not_awaited()


def test_verified_cache_is_bound_to_the_actual_bearer(signed) -> None:
    app = _app()

    @app.middleware("http")
    async def preload_other_credential(request: Request, call_next):
        await users.get_request_user(request, api_key=None, token=signed.bearer, legacy_token_header=None)
        return await call_next(request)

    with TestClient(app) as client:
        response = client.get(LIST, headers={"Authorization": "Bearer malformed"})
    assert response.status_code == 401
    assert response.json()["detail"]["error"]["code"] == "invalid_token"
    signed.service.list_evaluations.assert_not_awaited()


@pytest.mark.parametrize("change", ["context", "principal", "permissions", "user"])
def test_replaced_context_is_revalidated_before_evaluation_permissions(signed, change: str) -> None:
    app = _app()

    @app.middleware("http")
    async def replace_context(request: Request, call_next):
        await users.get_request_user(request, api_key=None, token=signed.bearer, legacy_token_header=None)
        if change == "context":
            request.state.auth = request.state.auth.model_copy(deep=True)
        elif change == "principal":
            request.state.auth.principal.user_id = 99
        elif change == "permissions":
            request.state._auth_user.permissions.append("system.configure")
        else:
            request.state._auth_user = request.state._auth_user.model_copy(deep=True)
        signed.roles.return_value = (["user"], [], False)
        return await call_next(request)

    with TestClient(app) as client:
        response = client.get(LIST, headers=signed.headers)
    assert response.status_code == 403
    assert signed.decoder.call_count == signed.lookup.await_count == 2
    signed.service.list_evaluations.assert_not_awaited()


def test_non_evaluation_dependencies_keep_the_standard_bearer_challenge(signed) -> None:
    app = FastAPI()

    @app.get("/common")
    async def common(user: users.User = Depends(users.get_request_user)):
        return user.id_str

    with TestClient(app) as client:
        response = client.get("/common", headers={"Authorization": "Bearer malformed.jwt.value"})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Could not validate credentials"}
    signed.lookup.assert_not_awaited()
