from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import URL

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    check_auth_rate_limit,
    get_auth_principal,
)
from tldw_Server_API.app.core.AuthNZ.membership_writer import (
    TrustedMembershipReason,
    TrustedMembershipWriteContext,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings, reset_settings

pytestmark = pytest.mark.integration
_BOOTSTRAP_MEMBERSHIP_CONTEXT = TrustedMembershipWriteContext(
    trusted_reason=TrustedMembershipReason.BOOTSTRAP,
)


def test_build_federation_redirect_uri_uses_public_base_without_request_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_SECRET_KEY", "x" * 32)
    monkeypatch.setenv("PUBLIC_WEB_BASE_URL", "https://app.example.com")
    reset_settings()

    from tldw_Server_API.app.api.v1.endpoints.auth import _build_federation_redirect_uri

    def _url_for(name: str, *, provider_slug: str) -> URL:
        assert name == "federation_callback"
        return URL(f"http://attacker.example/api/v1/auth/federation/{provider_slug}/callback")

    request = SimpleNamespace(url_for=_url_for)

    assert _build_federation_redirect_uri(request, "corp") == (
        "https://app.example.com/api/v1/auth/federation/corp/callback"
    )


@pytest.fixture
def federation_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path, fresh_services,
):
    db_path = tmp_path / "oidc_login_flow.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    # These tests exercise the OIDC login flow, not CSRF; CSRF is on by default since TASK-13950.19 PR 4.
    monkeypatch.setenv("CSRF_ENABLED", "false")
    monkeypatch.setenv("JWT_SECRET_KEY", "x" * 32)
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("AUTH_FEDERATION_ENABLED", "true")
    monkeypatch.setattr(
        Settings,
        "enterprise_federation_supported",
        property(lambda self: True),
        raising=False,
    )

    reset_settings()

    from tldw_Server_API.app.main import app as fastapi_app

    async def _override_principal(request=None) -> AuthPrincipal:
        principal = AuthPrincipal(
            kind="user",
            user_id=1,
            api_key_id=None,
            subject="test-admin",
            token_type="test",
            jti=None,
            roles=["admin"],
            permissions=["claims.admin"],
            is_admin=True,
            org_ids=[],
            team_ids=[],
        )
        if request is not None:
            request.state.auth = AuthContext(
                principal=principal,
                ip=None,
                user_agent=None,
                request_id=None,
            )
        return principal

    fastapi_app.dependency_overrides[get_auth_principal] = _override_principal

    try:
        with TestClient(fastapi_app) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.pop(get_auth_principal, None)
        reset_settings()


def test_federation_login_redirects_to_provider_authorization_url(
    federation_client: TestClient,
) -> None:
    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
            },
            "provisioning_policy": {
                "jit_create": True,
                "allow_email_account_linking": True,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text

    response = federation_client.get(
        "/api/v1/auth/federation/corp/login",
        follow_redirects=False,
    )
    assert response.status_code == 307, response.text

    location = response.headers["location"]
    parsed = urlparse(location)
    query = parse_qs(parsed.query)

    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == "https://issuer.example.com/oauth2/authorize"
    assert query["response_type"] == ["code"]
    assert query["client_id"] == ["client-123"]
    assert query["scope"] == ["openid email profile"]
    assert query["code_challenge_method"] == ["S256"]
    assert len(query["code_challenge"][0]) >= 32
    assert len(query["state"][0]) >= 20
    assert query["redirect_uri"] == ["http://testserver/api/v1/auth/federation/corp/callback"]


def test_federation_login_uses_public_web_base_url_for_redirect_uri(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PUBLIC_WEB_BASE_URL", "https://app.example.com")
    reset_settings()

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp-public-base",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
            },
            "provisioning_policy": {
                "jit_create": True,
                "allow_email_account_linking": True,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text

    response = federation_client.get(
        "/api/v1/auth/federation/corp-public-base/login",
        headers={"host": "attacker.example"},
        follow_redirects=False,
    )
    assert response.status_code == 307, response.text

    query = parse_qs(urlparse(response.headers["location"]).query)
    assert query["redirect_uri"] == [
        "https://app.example.com/api/v1/auth/federation/corp-public-base/callback"
    ]


def test_federation_callback_supports_org_scoped_provider_resolution(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.orgs_teams import create_organization
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    async def _seed_org_scoped_user() -> tuple[int, int]:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        password_hash = PasswordService(get_settings()).hash_password("OrgScoped!7Qx")
        user = await users_db.create_user(
            username="org-alice",
            email="org-alice@example.com",
            password_hash=password_hash,
            is_active=True,
            is_verified=True,
        )
        org = await create_organization(name="Org Scoped SSO Org", owner_user_id=None)
        return int(user["id"]), int(org["id"])

    existing_user_id, org_id = asyncio.run(_seed_org_scoped_user())

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp-org",
            "provider_type": "oidc",
            "owner_scope_type": "org",
            "owner_scope_id": org_id,
            "enabled": True,
            "display_name": "Corp Org SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
            },
            "provisioning_policy": {
                "jit_create": True,
                "allow_email_account_linking": True,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text
    created_provider = create_response.json()

    login_response = federation_client.get(
        f"/api/v1/auth/federation/corp-org/login?org_id={org_id}",
        follow_redirects=False,
    )
    assert login_response.status_code == 307, login_response.text
    login_query = parse_qs(urlparse(login_response.headers["location"]).query)
    state = login_query["state"][0]

    async def _fake_exchange(
        self,
        *,
        provider: dict,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        nonce: str | None = None,
    ) -> dict:
        assert int(provider["id"]) == int(created_provider["id"])
        assert code == "code-org-123"
        assert redirect_uri == "http://testserver/api/v1/auth/federation/corp-org/callback"
        assert code_verifier
        return {
            "sub": "external-org-subject-123",
            "email_verified": True,
            "email": "org-alice@example.com",
            "email_verified": True,
            "preferred_username": "org.alice.sso",
            "iss": "https://issuer.example.com",
        }

    monkeypatch.setattr(
        OIDCFederationService,
        "exchange_authorization_code",
        _fake_exchange,
        raising=False,
    )

    callback_response = federation_client.get(
        f"/api/v1/auth/federation/corp-org/callback?state={state}&code=code-org-123",
    )
    assert callback_response.status_code == 200, callback_response.text
    body = callback_response.json()
    payload = JWTService(get_settings()).verify_token(body["access_token"], token_type="access")
    assert int(payload["sub"]) == existing_user_id


def test_federation_callback_uses_auth_rate_limit_dependency(
    federation_client: TestClient,
) -> None:
    async def _block_rate_limit() -> None:
        raise HTTPException(status_code=429, detail="Too many requests")

    federation_client.app.dependency_overrides[check_auth_rate_limit] = _block_rate_limit
    try:
        response = federation_client.get(
            "/api/v1/auth/federation/corp/callback?state=test-state&code=test-code",
        )
    finally:
        federation_client.app.dependency_overrides.pop(check_auth_rate_limit, None)

    assert response.status_code == 429, response.text
    assert response.json()["detail"] == "Too many requests"


def test_federation_login_uses_auth_rate_limit_dependency(
    federation_client: TestClient,
) -> None:
    async def _block_rate_limit() -> None:
        raise HTTPException(status_code=429, detail="Too many requests")

    federation_client.app.dependency_overrides[check_auth_rate_limit] = _block_rate_limit
    try:
        response = federation_client.get(
            "/api/v1/auth/federation/corp/login",
            follow_redirects=False,
        )
    finally:
        federation_client.app.dependency_overrides.pop(check_auth_rate_limit, None)

    assert response.status_code == 429, response.text
    assert response.json()["detail"] == "Too many requests"


def test_federation_login_respects_auth_resource_governor_limits(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp-rg-login",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
            },
            "provisioning_policy": {
                "jit_create": True,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text

    async def _deny_rg(*args, **kwargs):  # noqa: ANN002, ANN003
        return False, 11

    monkeypatch.setattr(auth, "_reserve_auth_rg_requests", _deny_rg)

    response = federation_client.get(
        "/api/v1/auth/federation/corp-rg-login/login",
        follow_redirects=False,
    )

    assert response.status_code == 429, response.text
    assert response.headers["Retry-After"] == "11"


def test_federation_callback_respects_auth_resource_governor_limits(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tldw_Server_API.app.api.v1.endpoints.auth as auth

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp-rg-callback",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
            },
            "provisioning_policy": {
                "jit_create": True,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text

    login_response = federation_client.get(
        "/api/v1/auth/federation/corp-rg-callback/login",
        follow_redirects=False,
    )
    assert login_response.status_code == 307, login_response.text
    state = parse_qs(urlparse(login_response.headers["location"]).query)["state"][0]

    async def _deny_rg(*args, **kwargs):  # noqa: ANN002, ANN003
        return False, 13

    monkeypatch.setattr(auth, "_reserve_auth_rg_requests", _deny_rg)

    response = federation_client.get(
        f"/api/v1/auth/federation/corp-rg-callback/callback?state={state}&code=test-code",
    )

    assert response.status_code == 429, response.text
    assert response.headers["Retry-After"] == "13"


@pytest.mark.parametrize("verified", [True, "true", False, None, "false", 1])
def test_federation_callback_links_existing_user_and_returns_tokens(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    verified,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    async def _seed_existing_user() -> int:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        password_hash = PasswordService(get_settings()).hash_password("FedLink!7Qx")
        user = await users_db.create_user(
            username="alice",
            email="alice@example.com",
            password_hash=password_hash,
            is_active=True,
            is_verified=True,
        )
        return int(user["id"])

    existing_user_id = asyncio.run(_seed_existing_user())

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
            },
            "provisioning_policy": {
                "jit_create": True,
                "allow_email_account_linking": True,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text
    provider = create_response.json()
    provider_id = int(provider["id"])

    login_response = federation_client.get(
        "/api/v1/auth/federation/corp/login",
        follow_redirects=False,
    )
    assert login_response.status_code == 307, login_response.text
    login_query = parse_qs(urlparse(login_response.headers["location"]).query)
    state = login_query["state"][0]

    async def _fake_exchange(
        self,
        *,
        provider: dict,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        nonce: str | None = None,
    ) -> dict:
        assert int(provider["id"]) == provider_id
        assert code == "code-123"
        assert redirect_uri == "http://testserver/api/v1/auth/federation/corp/callback"
        assert code_verifier
        return {
            "sub": "external-subject-123",
            "email": "alice@example.com",
            **({"email_verified": verified} if verified is not None else {}),
            "preferred_username": "alice.sso",
            "iss": "https://issuer.example.com",
        }

    monkeypatch.setattr(
        OIDCFederationService,
        "exchange_authorization_code",
        _fake_exchange,
        raising=False,
    )

    callback_response = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123",
    )
    if not (verified is True or verified == "true"):
        assert callback_response.status_code == 403
        assert "access_token" not in callback_response.json()
        return
    assert callback_response.status_code == 200, callback_response.text
    body = callback_response.json()

    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["refresh_token"]
    assert body["expires_in"] > 0

    payload = JWTService(get_settings()).verify_token(body["access_token"], token_type="access")
    assert int(payload["sub"]) == existing_user_id
    assert payload["username"] == "alice"

    async def _fetch_link() -> dict | None:
        pool = await get_db_pool()
        links_repo = FederatedIdentityRepo(db_pool=pool)
        await links_repo.ensure_tables()
        return await links_repo.get_by_provider_subject(
            identity_provider_id=int(provider["id"]),
            external_subject="external-subject-123",
        )

    link = asyncio.run(_fetch_link())
    assert link is not None
    assert int(link["user_id"]) == existing_user_id
    assert link["external_email"] == "alice@example.com"


def _create_corp_provider(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {"subject": "sub", "email": "email", "username": "preferred_username"},
            "provisioning_policy": {"jit_create": True, "allow_email_account_linking": True},
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _new_state(client: TestClient) -> str:
    login = client.get("/api/v1/auth/federation/corp/login", follow_redirects=False)
    assert login.status_code == 307, login.text
    return parse_qs(urlparse(login.headers["location"]).query)["state"][0]


@pytest.mark.parametrize("account_exists", [True, False])
def test_federation_callback_refuses_an_unverified_email_whether_or_not_the_account_exists(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    account_exists: bool,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import UNVERIFIED_EMAIL_REFUSAL
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    if account_exists:
        async def _seed() -> None:
            pool = await get_db_pool()
            users_db = UsersDB(pool)
            await users_db.initialize()
            await users_db.create_user(
                username="alice",
                email="alice@example.com",
                password_hash=PasswordService(get_settings()).hash_password("FedLink!7Qx"),
                is_active=True,
                is_verified=True,
            )

        asyncio.run(_seed())

    provider = _create_corp_provider(federation_client)
    state = _new_state(federation_client)

    async def _claims(self, **_kwargs: Any) -> dict:
        return {"sub": "external-subject-123", "email": "alice@example.com", "iss": "https://issuer.example.com"}

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _claims, raising=False)

    r = federation_client.get(f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123")

    assert (r.status_code, r.json()) == (403, {"detail": UNVERIFIED_EMAIL_REFUSAL})

    async def _read() -> tuple[dict | None, dict | None]:
        pool = await get_db_pool()
        links_repo = FederatedIdentityRepo(db_pool=pool)
        await links_repo.ensure_tables()
        link = await links_repo.get_by_provider_subject(
            identity_provider_id=int(provider["id"]),
            external_subject="external-subject-123",
        )
        return link, await AuthnzUsersRepo(db_pool=pool).get_user_by_email("alice@example.com")

    link, user = asyncio.run(_read())
    assert link is None
    if not account_exists:
        assert user is None


def test_federation_callback_keeps_an_existing_subject_link_without_email_verified(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    async def _seed() -> int:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        user = await users_db.create_user(
            username="alice",
            email="alice@example.com",
            password_hash=PasswordService(get_settings()).hash_password("FedLink!7Qx"),
            is_active=True,
            is_verified=True,
        )
        return int(user["id"])

    user_id = asyncio.run(_seed())
    _create_corp_provider(federation_client)
    claims: dict[str, Any] = {
        "sub": "external-subject-123",
        "email": "alice@example.com",
        "email_verified": True,
        "iss": "https://issuer.example.com",
    }

    async def _claims(self, **_kwargs: Any) -> dict:
        return dict(claims)

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _claims, raising=False)

    first = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={_new_state(federation_client)}&code=code-123"
    )
    assert first.status_code == 200, first.text

    del claims["email_verified"]
    second = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={_new_state(federation_client)}&code=code-123"
    )

    assert second.status_code == 200, second.text
    payload = JWTService(get_settings()).verify_token(second.json()["access_token"], token_type="access")
    assert int(payload["sub"]) == user_id


def test_federation_callback_asks_for_the_code_of_an_account_with_mfa_on(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15901: SSO into an account with app MFA on answers 202 and opens no session until /auth/mfa/login."""
    import pyotp

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.mfa_service import MFAService
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    monkeypatch.delenv("REDIS_URL", raising=False)
    reset_settings()
    secret = pyotp.random_base32()

    async def _seed_user_with_mfa() -> int:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        user = await users_db.create_user(
            username="alice",
            email="alice@example.com",
            password_hash=PasswordService(get_settings()).hash_password("FedLink!7Qx"),
            is_active=True,
            is_verified=True,
        )
        uid = int(user["id"])
        assert await MFAService(db_pool=pool).enable_mfa(uid, secret, ["backup-code-1"])
        return uid

    async def _session_count(uid: int) -> int:
        pool = await get_db_pool()
        return int(await pool.fetchval("SELECT count(*) FROM sessions WHERE user_id = ?", uid))

    uid = asyncio.run(_seed_user_with_mfa())

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {"subject": "sub", "email": "email", "username": "preferred_username"},
            "provisioning_policy": {"jit_create": True, "allow_email_account_linking": True},
        },
    )
    assert create_response.status_code == 200, create_response.text
    login_response = federation_client.get("/api/v1/auth/federation/corp/login", follow_redirects=False)
    assert login_response.status_code == 307, login_response.text
    state = parse_qs(urlparse(login_response.headers["location"]).query)["state"][0]

    async def _fake_exchange(self, **_kwargs: Any) -> dict:
        return {
            "sub": "external-subject-123",
            "email": "alice@example.com",
            "email_verified": True,
            "iss": "https://issuer.example.com",
        }

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _fake_exchange, raising=False)

    callback = federation_client.get(f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123")
    assert callback.status_code == 202, callback.text
    challenge = callback.json()
    assert challenge["mfa_required"] is True
    assert challenge["session_token"]
    assert "access_token" not in challenge
    assert asyncio.run(_session_count(uid)) == 0

    wrong = federation_client.post(
        "/api/v1/auth/mfa/login",
        json={"session_token": challenge["session_token"], "mfa_token": "000000"},
    )
    assert wrong.status_code == 401, wrong.text
    assert asyncio.run(_session_count(uid)) == 0

    done = federation_client.post(
        "/api/v1/auth/mfa/login",
        json={"session_token": challenge["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
    )
    assert done.status_code == 200, done.text
    payload = JWTService(get_settings()).verify_token(done.json()["access_token"], token_type="access")
    assert int(payload["sub"]) == uid


def test_federation_callback_enrols_an_account_the_admin_flagged(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The require-MFA flag: SSO into a flagged account without MFA answers 202 with an enrolment, no tokens."""
    import json

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    monkeypatch.delenv("REDIS_URL", raising=False)
    reset_settings()

    async def _seed_flagged_user() -> None:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        user = await users_db.create_user(
            username="alice",
            email="alice@example.com",
            password_hash=PasswordService(get_settings()).hash_password("FedLink!7Qx"),
            is_active=True,
            is_verified=True,
        )
        await pool.execute(
            "UPDATE users SET metadata = ? WHERE id = ?", json.dumps({"require_mfa": True}), int(user["id"])
        )

    asyncio.run(_seed_flagged_user())

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {"subject": "sub", "email": "email", "username": "preferred_username"},
            "provisioning_policy": {"jit_create": True, "allow_email_account_linking": True},
        },
    )
    assert create_response.status_code == 200, create_response.text
    login_response = federation_client.get("/api/v1/auth/federation/corp/login", follow_redirects=False)
    state = parse_qs(urlparse(login_response.headers["location"]).query)["state"][0]

    async def _fake_exchange(self, **_kwargs: Any) -> dict:
        return {
            "sub": "external-subject-123",
            "email": "alice@example.com",
            "email_verified": True,
            "iss": "https://issuer.example.com",
        }

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _fake_exchange, raising=False)

    callback = federation_client.get(f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123")
    assert callback.status_code == 202, callback.text
    body = callback.json()
    assert body["enrollment"]["secret"]
    assert "access_token" not in body
    # The enrolment completes: the SSO user carries the password hash its fingerprint was taken from.
    import pyotp

    done = federation_client.post(
        "/api/v1/auth/mfa/login",
        json={"session_token": body["session_token"], "mfa_token": pyotp.TOTP(body["enrollment"]["secret"]).now()},
    )
    assert done.status_code == 200, done.text
    assert done.json()["access_token"]


def test_federation_callback_answers_503_when_the_mfa_status_cannot_be_read(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15901: SSO sign-in fails closed when the account's MFA status read fails."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    monkeypatch.delenv("REDIS_URL", raising=False)
    reset_settings()

    async def _seed_user() -> None:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        await users_db.create_user(
            username="alice",
            email="alice@example.com",
            password_hash=PasswordService(get_settings()).hash_password("FedLink!7Qx"),
            is_active=True,
            is_verified=True,
        )

    asyncio.run(_seed_user())
    _create_corp_provider(federation_client)
    state = _new_state(federation_client)

    async def _fake_exchange(self, **_kwargs: Any) -> dict:
        return {
            "sub": "external-subject-123",
            "email": "alice@example.com",
            "email_verified": True,
            "iss": "https://issuer.example.com",
        }

    async def _down(self, user_id):
        raise OSError("database is down")

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _fake_exchange, raising=False)
    monkeypatch.setattr(AuthnzMfaRepo, "get_mfa_status_row", _down)

    callback = federation_client.get(f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123")
    assert (callback.status_code, callback.json()) == (503, {"detail": "Sign-in is temporarily unavailable"})
    assert "access_token" not in callback.text


def test_federation_callback_refuses_a_locked_account_before_linking_it(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15679: SSO into a security-locked account answers 423 and adds no identity link."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import set_lock
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
    from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import assert_locked
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    async def _seed_locked_user() -> int:
        user_id = await create_authnz_test_user(
            await get_db_pool(), username="alice", email="alice@example.com", is_verified=True
        )
        assert await set_lock(user_id) is not None
        return user_id

    user_id = asyncio.run(_seed_locked_user())
    created = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {"subject": "sub", "email": "email"},
            "provisioning_policy": {"allow_email_account_linking": True},
        },
    )
    assert created.status_code == 200, created.text
    login = federation_client.get("/api/v1/auth/federation/corp/login", follow_redirects=False)
    state = parse_qs(urlparse(login.headers["location"]).query)["state"][0]

    async def _claims(self, **_kwargs: Any) -> dict:
        return {"sub": "external-subject-123", "email": "alice@example.com", "email_verified": True, "iss": "https://issuer.example.com"}

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _claims, raising=False)
    assert_locked(federation_client.get(f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123"))

    async def _links() -> list[dict]:
        return await FederatedIdentityRepo(db_pool=await get_db_pool()).list_for_user(user_id=user_id)

    assert asyncio.run(_links()) == []


def _sso_sign_in_of_a_user_who_changed_address(federation_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Alice moved from alice@example.com to new@example.com; an IdP that links by email answers as new@example.com.

    Returns alice's id and the callback URL of a started SSO sign-in.
    """
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.DB_Management.user_profile_writes import update_user_email
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    async def _seed_user_who_changed_address() -> int:
        pool = await get_db_pool()
        user_id = await create_authnz_test_user(pool, username="alice", email="alice@example.com", is_verified=True)
        async with pool.transaction() as conn:  # alice@example.com becomes the previous address
            await update_user_email(conn, backend="sqlite", user_id=user_id, email="new@example.com")
        return user_id

    user_id = asyncio.run(_seed_user_who_changed_address())
    created = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {"subject": "sub", "email": "email"},
            "provisioning_policy": {"allow_email_account_linking": True},
        },
    )
    assert created.status_code == 200, created.text
    login = federation_client.get("/api/v1/auth/federation/corp/login", follow_redirects=False)
    state = parse_qs(urlparse(login.headers["location"]).query)["state"][0]

    async def _claims(self, **_kwargs: Any) -> dict:
        return {"sub": "external-subject-123", "email": "new@example.com", "email_verified": True, "iss": "https://issuer.example.com"}

    monkeypatch.setattr(OIDCFederationService, "exchange_authorization_code", _claims, raising=False)
    return user_id, f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123"


def _sessions_and_links(user_id: int) -> tuple[list[dict], list[dict]]:
    """Alice's live sessions and SSO links."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
    from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo

    async def _read() -> tuple[list[dict], list[dict]]:
        pool = await get_db_pool()
        sessions = await AuthnzSessionsRepo(pool).get_active_sessions_for_user(user_id)
        return sessions, await FederatedIdentityRepo(db_pool=pool).list_for_user(user_id=user_id)

    return asyncio.run(_read())


_SIGN_IN_EXPIRED = {"detail": "Sign-in expired. Please sign in again."}


def test_federation_callback_that_resolved_before_a_take_back_gets_no_session(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15681: the callback links the intruder's address, then a take-back completes before its session."""
    from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import take_back_before_the_next_session

    user_id, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)
    took_back = take_back_before_the_next_session(monkeypatch, user_id, "alice@example.com")
    response = federation_client.get(callback)
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == _SIGN_IN_EXPIRED
    assert _sessions_and_links(user_id) == ([], [])  # the take-back dropped the new link


def test_federation_callback_whose_link_was_followed_by_a_take_back_gets_no_session(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15681: the take-back completes right after the callback resolved the account and wrote its link (the
    earliest point after the account read whose link the take-back still drops): the callback's time must be taken
    before that read."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock
    from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import FederationProvisioningService

    user_id, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)
    real_upsert = FederationProvisioningService.upsert_identity_link
    took_back: list = []

    async def _take_back_after_the_link(self, **kwargs: Any) -> dict:
        link = await real_upsert(self, **kwargs)
        if not took_back:
            took_back.append(await clear_lock(user_id, take_back="alice@example.com"))
        return link

    monkeypatch.setattr(FederationProvisioningService, "upsert_identity_link", _take_back_after_the_link)
    response = federation_client.get(callback)
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == _SIGN_IN_EXPIRED
    assert _sessions_and_links(user_id) == ([], [])


def test_federation_callback_whose_account_read_was_followed_by_a_take_back_gets_no_session(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15681: the take-back completes right after the callback read the account, before its lock check: the
    callback's time must be taken before that read, not after it."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock
    from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import FederationProvisioningService

    user_id, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)
    real_resolve = FederationProvisioningService.resolve_user_for_login
    took_back: list = []

    async def _take_back_after_the_read(self, **kwargs: Any) -> dict | None:
        user = await real_resolve(self, **kwargs)  # the row still has the intruder's address and no lock
        if not took_back:
            took_back.append(await clear_lock(user_id, take_back="alice@example.com"))
        return user

    monkeypatch.setattr(FederationProvisioningService, "resolve_user_for_login", _take_back_after_the_read)
    response = federation_client.get(callback)
    assert took_back[0] is not None
    assert response.status_code == 401 and response.json() == _SIGN_IN_EXPIRED
    assert _sessions_and_links(user_id) == ([], [])


def test_federation_callback_whose_account_read_was_followed_by_a_lock_gets_423_and_no_link(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-15685 #12: the owner locks the account right after the callback read it: the link write sees the lock."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import set_lock
    from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import FederationProvisioningService
    from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import assert_locked

    user_id, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)
    real_resolve = FederationProvisioningService.resolve_user_for_login
    locked: list = []

    async def _lock_after_the_read(self, **kwargs: Any) -> dict | None:
        user = await real_resolve(self, **kwargs)  # the row has no lock yet
        if not locked:
            locked.append(await set_lock(user_id))
        return user

    monkeypatch.setattr(FederationProvisioningService, "resolve_user_for_login", _lock_after_the_read)
    assert_locked(federation_client.get(callback))
    assert locked[0] is not None
    assert _sessions_and_links(user_id) == ([], [])


def test_federation_callback_jit_creates_user_when_policy_allows(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
            },
            "provisioning_policy": {
                "jit_create": True,
                "allow_email_account_linking": False,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text
    provider = create_response.json()

    login_response = federation_client.get(
        "/api/v1/auth/federation/corp/login",
        follow_redirects=False,
    )
    assert login_response.status_code == 307, login_response.text
    login_query = parse_qs(urlparse(login_response.headers["location"]).query)
    state = login_query["state"][0]

    async def _fake_exchange(
        self,
        *,
        provider: dict,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        nonce: str | None = None,
    ) -> dict:
        assert code == "code-create-123"
        assert redirect_uri == "http://testserver/api/v1/auth/federation/corp/callback"
        assert code_verifier
        return {
            "sub": "external-create-subject-123",
            "email_verified": True,
            "email": "newuser@example.com",
            "email_verified": True,
            "preferred_username": "newuser_sso",
            "iss": "https://issuer.example.com",
        }

    monkeypatch.setattr(
        OIDCFederationService,
        "exchange_authorization_code",
        _fake_exchange,
        raising=False,
    )

    callback_response = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={state}&code=code-create-123",
    )
    assert callback_response.status_code == 200, callback_response.text
    body = callback_response.json()
    assert body["access_token"]
    assert body["refresh_token"]

    async def _fetch_created_user() -> dict | None:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        return await users_db.get_user_by_email("newuser@example.com")

    created_user = asyncio.run(_fetch_created_user())
    assert created_user is not None
    assert created_user["username"] == "newuser_sso"
    assert bool(created_user["is_verified"]) is True

    payload = JWTService(get_settings()).verify_token(body["access_token"], token_type="access")
    assert int(payload["sub"]) == int(created_user["id"])

    async def _fetch_link() -> dict | None:
        pool = await get_db_pool()
        links_repo = FederatedIdentityRepo(db_pool=pool)
        await links_repo.ensure_tables()
        return await links_repo.get_by_provider_subject(
            identity_provider_id=int(provider["id"]),
            external_subject="external-create-subject-123",
        )

    link = asyncio.run(_fetch_link())
    assert link is not None
    assert int(link["user_id"]) == int(created_user["id"])


def test_federated_password_generation_retries_until_policy_accepts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.exceptions import WeakPasswordError
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    password_service = PasswordService(get_settings())
    validate_password = password_service.validate_password_strength
    attempts = 0

    def _reject_first_candidate(password: str, username: str | None = None) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise WeakPasswordError("synthetic policy rejection")
        validate_password(password, username)

    monkeypatch.setattr(
        password_service,
        "validate_password_strength",
        _reject_first_candidate,
    )

    password = password_service.generate_secure_password(username="federated-user")

    assert attempts >= 2
    validate_password(password, "federated-user")


def test_federated_provisioning_fails_closed_when_password_policy_rejects_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.auth import _provision_federated_user
    from tldw_Server_API.app.core.AuthNZ.exceptions import WeakPasswordError
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    password_service = PasswordService(get_settings())

    def _reject_candidate(_password: str, _username: str | None = None) -> None:
        raise WeakPasswordError("synthetic policy rejection")

    monkeypatch.setattr(
        password_service,
        "validate_password_strength",
        _reject_candidate,
    )

    class _RegistrationService:
        def __init__(self) -> None:
            self.password_service = password_service
            self.register_calls = 0

        async def register_user(self, **_kwargs: Any) -> dict[str, Any]:
            self.register_calls += 1
            return {
                "user_id": 1,
                "username": "federated-user",
                "email": "federated@example.com",
                "role": "user",
            }

    registration_service = _RegistrationService()

    with pytest.raises(
        RuntimeError,
        match="Unable to generate a password that satisfies the configured policy",
    ):
        asyncio.run(
            _provision_federated_user(
                mapped_claims={
                    "email_verified": True,
                    "email": "federated@example.com",
                    "username": "federated-user",
                },
                registration_service=registration_service,  # type: ignore[arg-type]
                default_role="user",
            )
        )

    assert registration_service.register_calls == 0


def test_federation_callback_applies_mapped_grants_in_jit_grant_only_mode(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
    from tldw_Server_API.app.core.AuthNZ.orgs_teams import (
        create_organization,
        create_team,
        list_memberships_for_user,
        list_org_memberships_for_user,
    )
    from tldw_Server_API.app.core.AuthNZ.repos.rbac_repo import AuthnzRbacRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    async def _seed_user_and_scope() -> tuple[int, int, int]:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        user = await users_db.create_user(
            username="carol",
            email="carol@example.com",
            password_hash="not-a-real-password-hash",
            is_active=True,
            is_verified=True,
        )
        org = await create_organization(name="Federated Grants Org", owner_user_id=None)
        team = await create_team(org_id=int(org["id"]), name="Federated Grants Team")
        return int(user["id"]), int(org["id"]), int(team["id"])

    existing_user_id, mapped_org_id, mapped_team_id = asyncio.run(_seed_user_and_scope())

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
                "default_roles": ["admin"],
                "default_org_ids": [mapped_org_id],
                "default_team_ids": [mapped_team_id],
            },
            "provisioning_policy": {
                "jit_create": False,
                "allow_email_account_linking": True,
                "mode": "jit_grant_only",
            },
        },
    )
    assert create_response.status_code == 200, create_response.text

    login_response = federation_client.get(
        "/api/v1/auth/federation/corp/login",
        follow_redirects=False,
    )
    assert login_response.status_code == 307, login_response.text
    login_query = parse_qs(urlparse(login_response.headers["location"]).query)
    state = login_query["state"][0]

    async def _fake_exchange(
        self,
        *,
        provider: dict,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        nonce: str | None = None,
    ) -> dict:
        assert code == "code-grants-123"
        assert redirect_uri == "http://testserver/api/v1/auth/federation/corp/callback"
        assert code_verifier
        return {
            "sub": "external-grants-subject-123",
            "email_verified": True,
            "email": "carol@example.com",
            "email_verified": True,
            "preferred_username": "carol.sso",
            "iss": "https://issuer.example.com",
        }

    monkeypatch.setattr(
        OIDCFederationService,
        "exchange_authorization_code",
        _fake_exchange,
        raising=False,
    )

    callback_response = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={state}&code=code-grants-123",
    )
    assert callback_response.status_code == 200, callback_response.text
    body = callback_response.json()

    payload = JWTService(get_settings()).verify_token(body["access_token"], token_type="access")
    assert int(payload["sub"]) == existing_user_id
    assert mapped_org_id in payload["org_ids"]
    assert mapped_team_id in payload["team_ids"]

    async def _fetch_grants() -> tuple[list[dict], list[dict], list[str]]:
        org_memberships = await list_org_memberships_for_user(existing_user_id)
        team_memberships = await list_memberships_for_user(existing_user_id)
        role_rows = AuthnzRbacRepo().get_user_roles(existing_user_id)
        return org_memberships, team_memberships, [str(row["name"]) for row in role_rows]

    org_memberships, team_memberships, role_names = asyncio.run(_fetch_grants())
    assert any(int(row["org_id"]) == mapped_org_id for row in org_memberships)
    assert any(int(row["team_id"]) == mapped_team_id for row in team_memberships)
    assert "admin" in role_names


@pytest.mark.parametrize("provisioning_mode", ["jit_grant_and_revoke", "sync_managed_only"])
def test_federation_callback_revokes_only_provider_managed_grants_in_safe_revoke_modes(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    provisioning_mode: str,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.federation.oidc_service import OIDCFederationService
    from tldw_Server_API.app.core.AuthNZ.orgs_teams import (
        add_org_member,
        add_team_member,
        create_organization,
        create_team,
        list_memberships_for_user,
        list_org_memberships_for_user,
    )
    from tldw_Server_API.app.core.AuthNZ.repos.rbac_repo import AuthnzRbacRepo
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    async def _seed_user_and_scope() -> tuple[int, int, int, int, int]:
        pool = await get_db_pool()
        users_db = UsersDB(pool)
        await users_db.initialize()
        user = await users_db.create_user(
            username="dana",
            email="dana@example.com",
            password_hash="not-a-real-password-hash",
            is_active=True,
            is_verified=True,
        )
        managed_org = await create_organization(name="Federated Managed Org", owner_user_id=None)
        managed_team = await create_team(org_id=int(managed_org["id"]), name="Federated Managed Team")
        manual_org = await create_organization(name="Federated Manual Org", owner_user_id=None)
        manual_team = await create_team(org_id=int(manual_org["id"]), name="Federated Manual Team")
        await add_org_member(org_id=int(manual_org["id"]), user_id=int(user["id"]), role="member", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)
        await add_team_member(team_id=int(manual_team["id"]), user_id=int(user["id"]), role="member", context=_BOOTSTRAP_MEMBERSHIP_CONTEXT)
        return (
            int(user["id"]),
            int(managed_org["id"]),
            int(managed_team["id"]),
            int(manual_org["id"]),
            int(manual_team["id"]),
        )

    user_id, managed_org_id, managed_team_id, manual_org_id, manual_team_id = asyncio.run(_seed_user_and_scope())

    create_response = federation_client.post(
        "/api/v1/admin/identity/providers",
        json={
            "slug": "corp",
            "provider_type": "oidc",
            "owner_scope_type": "global",
            "enabled": True,
            "display_name": "Corp SSO",
            "issuer": "https://issuer.example.com",
            "authorization_url": "https://issuer.example.com/oauth2/authorize",
            "token_url": "https://issuer.example.com/oauth2/token",
            "jwks_url": "https://issuer.example.com/.well-known/jwks.json",
            "client_id": "client-123",
            "claim_mapping": {
                "subject": "sub",
                "email": "email",
                "username": "preferred_username",
                "groups": "groups",
                "role_mappings": {
                    "eng-admins": "admin",
                },
                "org_mappings": {
                    "eng-admins": managed_org_id,
                },
                "team_mappings": {
                    "eng-admins": managed_team_id,
                },
            },
            "provisioning_policy": {
                "jit_create": False,
                "allow_email_account_linking": True,
                "mode": provisioning_mode,
            },
        },
    )
    assert create_response.status_code == 200, create_response.text

    async def _fake_exchange(
        self,
        *,
        provider: dict,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        nonce: str | None = None,
    ) -> dict:
        assert redirect_uri == "http://testserver/api/v1/auth/federation/corp/callback"
        assert code_verifier
        if code == "code-managed-grants":
            return {
                "sub": "external-revoke-subject-123",
                "email_verified": True,
                "email": "dana@example.com",
                "email_verified": True,
                "preferred_username": "dana.sso",
                "groups": ["eng-admins"],
                "iss": "https://issuer.example.com",
            }
        if code == "code-managed-revoke":
            return {
                "sub": "external-revoke-subject-123",
                "email_verified": True,
                "email": "dana@example.com",
                "email_verified": True,
                "preferred_username": "dana.sso",
                "groups": [],
                "iss": "https://issuer.example.com",
            }
        raise AssertionError(f"Unexpected code {code}")

    monkeypatch.setattr(
        OIDCFederationService,
        "exchange_authorization_code",
        _fake_exchange,
        raising=False,
    )

    first_login = federation_client.get(
        "/api/v1/auth/federation/corp/login",
        follow_redirects=False,
    )
    assert first_login.status_code == 307, first_login.text
    first_state = parse_qs(urlparse(first_login.headers["location"]).query)["state"][0]
    first_callback = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={first_state}&code=code-managed-grants",
    )
    assert first_callback.status_code == 200, first_callback.text

    async def _fetch_grants() -> tuple[list[dict], list[dict], list[str]]:
        org_memberships = await list_org_memberships_for_user(user_id)
        team_memberships = await list_memberships_for_user(user_id)
        role_rows = AuthnzRbacRepo().get_user_roles(user_id)
        return org_memberships, team_memberships, [str(row["name"]) for row in role_rows]

    org_memberships, team_memberships, role_names = asyncio.run(_fetch_grants())
    assert any(int(row["org_id"]) == managed_org_id for row in org_memberships)
    assert any(int(row["team_id"]) == managed_team_id for row in team_memberships)
    assert any(int(row["org_id"]) == manual_org_id for row in org_memberships)
    assert any(int(row["team_id"]) == manual_team_id for row in team_memberships)
    assert "admin" in role_names

    second_login = federation_client.get(
        "/api/v1/auth/federation/corp/login",
        follow_redirects=False,
    )
    assert second_login.status_code == 307, second_login.text
    second_state = parse_qs(urlparse(second_login.headers["location"]).query)["state"][0]
    second_callback = federation_client.get(
        f"/api/v1/auth/federation/corp/callback?state={second_state}&code=code-managed-revoke",
    )
    assert second_callback.status_code == 200, second_callback.text

    org_memberships, team_memberships, role_names = asyncio.run(_fetch_grants())
    assert not any(int(row["org_id"]) == managed_org_id for row in org_memberships)
    assert not any(int(row["team_id"]) == managed_team_id for row in team_memberships)
    assert any(int(row["org_id"]) == manual_org_id for row in org_memberships)
    assert any(int(row["team_id"]) == manual_team_id for row in team_memberships)
    assert "admin" not in role_names


def test_federation_callback_losing_the_subject_returns_conflict_without_a_session(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another sign-in bound the subject after this callback resolved an email."""
    from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import FederationProvisioningService
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    losing_user, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)
    resolve = FederationProvisioningService.resolve_user_for_login
    winner = []

    async def resolve_then_link_elsewhere(self, *, provider, mapped_claims):
        user = await resolve(self, provider=provider, mapped_claims=mapped_claims)
        owner = await ensure_test_user(self.db_pool, "other-owner")
        winner.append(
            await self.upsert_identity_link(
                provider=provider,
                mapped_claims={"subject": mapped_claims["subject"]},
                raw_claims={},
                user_id=owner,
            )
        )
        return user

    monkeypatch.setattr(FederationProvisioningService, "resolve_user_for_login", resolve_then_link_elsewhere)
    response = federation_client.get(callback)
    assert response.status_code == 409
    assert response.json() == {"detail": "Federated account link conflict"}
    assert _sessions_and_links(losing_user) == ([], [])
    assert _sessions_and_links(winner[0]["user_id"]) == ([], winner)


def test_federation_signing_failure_leaves_no_session_and_a_fresh_sign_in_works(
    federation_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.AuthNZ.exceptions import SessionError
    from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService

    user_id, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("signer unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(JWTService, "create_refresh_token", fail)
        with pytest.raises(SessionError):
            federation_client.get(callback)
    assert not _sessions_and_links(user_id)[0]

    login = federation_client.get("/api/v1/auth/federation/corp/login", follow_redirects=False)
    state = parse_qs(urlparse(login.headers["location"]).query)["state"][0]
    response = federation_client.get(f"/api/v1/auth/federation/corp/callback?state={state}&code=code-123")
    assert response.status_code == 200
    assert len(_sessions_and_links(user_id)[0]) == 1


@pytest.mark.parametrize("require_mfa", [False, True])
def test_federation_callback_refuses_user_with_forced_password_change(
    federation_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    require_mfa: bool,
) -> None:
    import json
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool

    user_id, callback = _sso_sign_in_of_a_user_who_changed_address(federation_client, monkeypatch)

    async def _set_forced_reset() -> None:
        pool = await get_db_pool()
        meta = json.dumps(
            {
                "force_password_change": True,
                "password_reset_at": "2026-12-30T00:00:00+00:00",
                **({"require_mfa": True} if require_mfa else {}),
            }
        )
        await pool.execute("UPDATE users SET metadata = ? WHERE id = ?", meta, user_id)

    asyncio.run(_set_forced_reset())
    response = federation_client.get(callback)
    assert response.status_code == 401
    assert response.json() == {"detail": "Password change required before sign-in"}
    assert _sessions_and_links(user_id) == ([], [])
