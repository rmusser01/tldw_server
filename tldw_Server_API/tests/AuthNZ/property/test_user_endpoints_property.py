"""
Property-based tests for user endpoints.
"""

import contextlib
from datetime import timezone
from unittest.mock import AsyncMock

import pytest
from email_validator import EmailNotValidError, validate_email
from httpx import ASGITransport, AsyncClient
from hypothesis import HealthCheck, given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

from tldw_Server_API.app.main import app


@contextlib.contextmanager
def _no_identity_write_limit():
    """The fake connections of these tests hold no counter rows: no limit is reached and counts go nowhere
    (TASK-15641). A manual swap, because hypothesis forbids the function-scoped monkeypatch fixture."""
    from tldw_Server_API.app.core.AuthNZ import identity_write_limits

    async def _not_limited(_conn, _user_id, _kind):
        return None

    async def _count_nothing(_conn, _user_id, _kind):
        return None

    originals = (identity_write_limits.seconds_until_allowed, identity_write_limits.count)
    identity_write_limits.seconds_until_allowed, identity_write_limits.count = _not_limited, _count_nothing
    try:
        yield
    finally:
        identity_write_limits.seconds_until_allowed, identity_write_limits.count = originals


class TestUserEndpointsProperty:
    """Property-based tests for user endpoints."""

    @pytest.mark.asyncio
    @given(email=st.emails())
    @hypothesis_settings(
        max_examples=10,
        deadline=5000,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    async def test_update_profile_with_various_emails(
        self,
        email,
        mock_db_pool,
        test_user,
        valid_access_token,
    ):
        """Exercise profile updates across a wide range of email formats."""
        try:
            validation = validate_email(email, check_deliverability=False)
            normalized_email = validation.normalized.lower()
        except (EmailNotValidError, Exception):
            normalized_email = email.lower()

        updated_user = {**test_user, "email": normalized_email}

        from tldw_Server_API.app.api.v1.endpoints import users as users_endpoints

        # Email writes go through the profile-version gateway, which needs a
        # real users row; the endpoint contract is what is under test here.
        # (hypothesis forbids the function-scoped monkeypatch fixture.)
        original_update_email = users_endpoints.update_user_email
        users_endpoints.update_user_email = AsyncMock()

        mock_conn = AsyncMock()
        mock_conn.execute = AsyncMock(return_value="UPDATE 1")
        mock_conn.fetchrow = AsyncMock(return_value=updated_user)
        mock_conn.fetch = AsyncMock(
            return_value=[
                {
                    "source_tag": "user",
                    "source_id": test_user["id"],
                    "candidate_value": test_user["created_at"].replace(tzinfo=timezone.utc),
                }
            ]
        )
        mock_conn.commit = AsyncMock()

        mock_db_pool.transaction.return_value.__aenter__.return_value = mock_conn
        mock_db_pool.transaction.return_value.__aexit__.return_value = None

        from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
            get_current_active_user,
            get_db_transaction,
        )

        async def mock_get_current_active_user():
            return test_user

        app.dependency_overrides[get_current_active_user] = mock_get_current_active_user

        async def mock_get_db_transaction():
            yield mock_conn

        app.dependency_overrides[get_db_transaction] = mock_get_db_transaction

        try:
            with _no_identity_write_limit():
                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url="http://test",
                ) as client:
                    response = await client.put(
                        "/api/v1/users/me",
                        headers={"Authorization": f"Bearer {valid_access_token}"},
                        json={"email": email, "current_password": test_user["password"]},
                    )
        finally:
            users_endpoints.update_user_email = original_update_email

        if response.status_code == 400:
            assert "No updates provided" in response.json()["detail"]
        else:
            assert response.status_code == 200
            data = response.json()
            assert data["email"] == normalized_email

        app.dependency_overrides.clear()

    @pytest.mark.asyncio
    @given(
        new_password=st.text(min_size=8, max_size=100).filter(
            lambda x: not x.isspace() and any(c.isdigit() for c in x)
        )
    )
    @hypothesis_settings(
        max_examples=5,
        deadline=5000,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    async def test_change_password_various_formats(
        self,
        new_password,
        mock_db_pool,
        password_service,
        test_user,
        valid_access_token,
    ):
        """Changing passwords should succeed for a variety of valid strong inputs."""
        test_user_copy = test_user.copy()
        test_user_copy["password_hash"] = password_service.hash_password("Current@Pass#2024")

        mock_conn = AsyncMock()
        mock_conn.fetchval = AsyncMock(return_value=test_user_copy["password_hash"])
        # Eligibility and account-lock reads share the caller's request transaction.
        mock_conn.fetchrow = AsyncMock(
            side_effect=[
                {key: test_user_copy[key] for key in ("id", "username", "email", "is_active", "is_verified")},
                {"security_locked_at": None, "credentials_valid_after": None},
            ]
        )
        mock_conn.fetch = AsyncMock(return_value=[])
        mock_conn.execute = AsyncMock()
        mock_conn.commit = AsyncMock()

        mock_db_pool.transaction.return_value.__aenter__.return_value = mock_conn
        mock_db_pool.transaction.return_value.__aexit__.return_value = None

        from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
            get_auth_principal,
            get_current_active_user,
            get_db_transaction,
            get_password_service_dep,
        )
        from tldw_Server_API.app.api.v1.endpoints import users as users_endpoint

        async def mock_get_current_active_user():
            return test_user_copy

        app.dependency_overrides[get_current_active_user] = mock_get_current_active_user
        app.dependency_overrides[get_auth_principal] = lambda: users_endpoint.AuthPrincipal(
            kind="user", user_id=test_user_copy["id"], username=test_user_copy["username"]
        )

        async def mock_get_db_transaction():
            yield mock_conn

        app.dependency_overrides[get_db_transaction] = mock_get_db_transaction
        app.dependency_overrides[get_password_service_dep] = lambda: password_service

        with _no_identity_write_limit():
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                response = await client.post(
                    "/api/v1/users/change-password",
                    headers={"Authorization": f"Bearer {valid_access_token}"},
                    json={
                        "current_password": "Current@Pass#2024",
                        "new_password": new_password,
                    },
                )

        assert response.status_code in [200, 400, 422]

        if response.status_code == 200:
            assert "Password changed successfully" in response.json()["message"]

        app.dependency_overrides.clear()
