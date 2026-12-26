"""Shared contracts for production AuthNZ database dependencies on both backends."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import auth, org_invites, users
from tldw_Server_API.app.api.v2.endpoints import user_profiles
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.services.org_invite_service import OrgInviteService
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

PASSWORD = "Test@Pass#2024!"


class AuthCheckoutCases:
    @pytest.fixture
    async def actor(self, checkout_pool):
        user_id = await create_authnz_test_user(
            checkout_pool,
            username="checkout",
            email="checkout@example.com",
            password_hash=PasswordService().hash_password(PASSWORD),
            is_verified=True,
        )
        return users.AuthPrincipal(kind="user", user_id=user_id, username="checkout")

    @pytest.fixture
    def app(self, actor):
        app = FastAPI()
        app.include_router(users.router)
        app.include_router(user_profiles.router, prefix="/v2")
        app.include_router(org_invites.router)
        app.include_router(auth.router)
        app.dependency_overrides[users.get_auth_principal] = lambda: actor
        app.dependency_overrides[users.require_expected_user] = lambda: None
        app.dependency_overrides[user_profiles.check_rate_limit] = lambda: None
        app.dependency_overrides[auth.check_auth_rate_limit] = lambda: None
        return app

    @pytest.fixture
    async def client(self, app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client:
            yield client

    @pytest.mark.parametrize("prefix", ["", "/v2"])
    async def test_profile(self, client, prefix):
        response = await asyncio.wait_for(
            client.patch(
                f"{prefix}/users/me/profile",
                json={"updates": [{"key": "preferences.ui.theme", "value": "paper"}]},
            ),
            timeout=8,
        )
        assert response.status_code == 200, response.text
        assert response.json()["applied"] == ["preferences.ui.theme"]

    async def test_password(self, client, checkout_pool, actor):
        new_password = "Modified@Pass#2026!"
        response = await asyncio.wait_for(
            client.post(
                "/users/change-password",
                json={"current_password": PASSWORD, "new_password": new_password},
            ),
            timeout=8,
        )
        assert response.status_code == 200, response.text
        row = await checkout_pool.fetchone("SELECT password_hash FROM users WHERE id = ?", actor.user_id)
        assert PasswordService().verify_password(new_password, row["password_hash"])[0]

    async def test_concurrent_redemptions(self, app, client, checkout_pool, actor, monkeypatch):
        service = OrgInviteService(db_pool=checkout_pool)
        audit = AsyncMock()
        monkeypatch.setattr(org_invites, "get_or_create_audit_service_for_user_id", AsyncMock(return_value=audit))
        monkeypatch.setattr(org_invites._org_invite_service, "get_invite_service", AsyncMock(return_value=service))
        org = await AuthnzOrgsTeamsRepo(checkout_pool).create_organization(name="Checkout")

        async def invite(domain):
            created = await service.create_invite(
                org_id=org["id"],
                created_by=actor.user_id,
                allowed_email_domain=domain,
            )
            return created["code"]

        valid = await invite("example.com")
        wrong_domain = await invite("example.org")

        async def redeem(code):
            return await client.post("/invites/redeem", json={"code": code})

        success, missing, refused = await asyncio.wait_for(
            asyncio.gather(
                redeem(valid),
                redeem("nonexistent-invitation"),
                redeem(wrong_domain),
            ),
            timeout=8,
        )
        assert success.status_code == 200, success.text
        assert missing.status_code == 404, missing.text
        assert refused.status_code == 400, refused.text
        other = await create_authnz_test_user(
            checkout_pool,
            username="other",
            email="other@example.com",
        )
        app.dependency_overrides[users.get_auth_principal] = lambda: users.AuthPrincipal(kind="user", user_id=other)
        assert (await redeem(valid)).status_code == 410
        inactive = await create_authnz_test_user(
            checkout_pool,
            username="inactive",
            email="inactive@example.com",
            is_active=False,
        )
        app.dependency_overrides[users.get_auth_principal] = lambda: users.AuthPrincipal(kind="user", user_id=inactive)
        unavailable = await redeem(valid)
        assert unavailable.status_code == 404
        assert unavailable.json()["detail"] == "User not found"
        audit.log_event.assert_awaited_once()
        assert audit.log_event.await_args.kwargs["action"] == "org_invite.redeem"

    @pytest.mark.parametrize("method", ["password", "mfa", "federation"])
    async def test_session(self, method, app, client, checkout_pool, actor, monkeypatch):
        import pyotp

        from tldw_Server_API.app.core.AuthNZ import mfa_service
        from tldw_Server_API.app.core.AuthNZ.session_manager import SessionManager

        sessions = SessionManager(db_pool=checkout_pool)
        await sessions.initialize()
        app.dependency_overrides[auth.get_session_manager_dep] = lambda: sessions
        monkeypatch.setattr(auth, "get_or_create_audit_service_for_user_id", AsyncMock())
        monkeypatch.setattr(auth, "_reserve_auth_rg_requests", AsyncMock(return_value=(True, 0)))
        monkeypatch.setattr(mfa_service, "_mfa_service", None)
        monkeypatch.setenv("TOTP_ENCRYPTION_KEY", "")
        try:
            if method == "federation":
                self._configure_provider(app, checkout_pool, actor, monkeypatch)
                response = await asyncio.wait_for(
                    client.get(
                        "/auth/federation/local/callback",
                        params={"code": "test", "state": "test"},
                    ),
                    timeout=8,
                )
            else:
                if method == "mfa":
                    secret = pyotp.random_base32()
                    mfa = mfa_service.get_mfa_service()
                    await mfa.initialize()
                    assert await mfa.enable_mfa(actor.user_id, secret, ["backup-code-1"])
                response = await asyncio.wait_for(
                    client.post(
                        "/auth/login",
                        data={"username": actor.username, "password": PASSWORD},
                    ),
                    timeout=8,
                )
                if method == "mfa":
                    assert response.status_code == 202, response.text
                    response = await asyncio.wait_for(
                        client.post(
                            "/auth/mfa/login",
                            json={
                                "session_token": response.json()["session_token"],
                                "mfa_token": pyotp.TOTP(secret).now(),
                            },
                        ),
                        timeout=8,
                    )
            assert response.status_code == 200, response.text
            tokens = response.json()
            row = await checkout_pool.fetchone(
                "SELECT token_hash, refresh_token_hash FROM sessions WHERE user_id = ?",
                actor.user_id,
            )
            assert row["token_hash"] == sessions.hash_token(tokens["access_token"])
            assert row["refresh_token_hash"] == sessions.hash_token(tokens["refresh_token"])
            user = await checkout_pool.fetchone("SELECT last_login FROM users WHERE id = ?", actor.user_id)
            assert user["last_login"] is not None
        finally:
            await sessions.shutdown()

    @staticmethod
    def _configure_provider(app, pool, actor, monkeypatch):
        from tldw_Server_API.app.api.v1.API_Deps import federation_deps

        state = AsyncMock()
        state.consume_state.return_value = {
            "provider_id": 1,
            "code_verifier": "test",
            "redirect_uri": "https://test/auth/federation/local/callback",
        }
        providers = AsyncMock()
        providers.get_provider.return_value = {"slug": "local", "enabled": True}
        oidc = AsyncMock()
        oidc.exchange_authorization_code.return_value = {"sub": "test"}
        provision = AsyncMock(db_pool=pool)
        provision.resolve_user_for_login.return_value = {"id": actor.user_id, "username": actor.username}
        app.dependency_overrides[auth.get_federation_provisioning_service_dep] = lambda: provision
        config = SimpleNamespace(AUTH_FEDERATION_ENABLED=True, enterprise_federation_supported=True)
        monkeypatch.setattr(federation_deps, "get_settings", lambda: config)
        monkeypatch.setattr(auth, "_get_federation_state_repo", lambda _: state)
        monkeypatch.setattr(auth, "get_identity_provider_repo_dep", AsyncMock(return_value=providers))
        monkeypatch.setattr(auth, "get_oidc_federation_service_dep", lambda: oidc)
