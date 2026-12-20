"""Owner bootstrap, warm PostgreSQL requests and atomic usage updates."""

import base64
from datetime import datetime, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.Provider_Credentials.repos.org_provider_secrets_repo import AuthnzOrgProviderSecretsRepo
from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import AuthnzUserProviderSecretsRepo
from tldw_Server_API.tests.AuthNZ_Postgres.test_byok_oauth_endpoints_pg import _create_postgres_runtime_scope
from tldw_Server_API.tests.helpers.byok_storage import check_warm_requests, observe_sql

pytestmark = [pytest.mark.asyncio, pytest.mark.integration, pytest.mark.postgres]


async def test_postgres_warm_requests(test_db_pool, monkeypatch):
    monkeypatch.setenv("BYOK_ENCRYPTION_KEY", base64.b64encode(b"k" * 32).decode("ascii"))
    settings.reset_settings()
    uid, org, team = await _create_postgres_runtime_scope(test_db_pool)
    await check_warm_requests(monkeypatch, test_db_pool, uid, org, team)


async def test_postgres_usage_update_is_conditional(test_db_pool, monkeypatch):
    uid, org, team = await _create_postgres_runtime_scope(test_db_pool)
    now = datetime(2024, 1, 1, tzinfo=timezone.utc)
    used = datetime(2024, 1, 2, tzinfo=timezone.utc)
    for scope, owner in (("user", uid), ("org", org), ("team", team)):
        if scope == "user":
            repo = AuthnzUserProviderSecretsRepo(test_db_pool)
            target = {"user_id": owner}
            args = (owner, "openai")
            read = repo.fetch_secret_for_user
        else:
            repo = AuthnzOrgProviderSecretsRepo(test_db_pool)
            target = {"scope_type": scope, "scope_id": owner}
            args = (scope, owner, "openai")
            read = repo.fetch_secret
        await repo.ensure_tables()
        stored = await repo.upsert_secret(
            **target, provider="openai", encrypted_blob="version-b", key_hint=None, metadata=None, updated_at=now
        )
        sql = observe_sql(monkeypatch)
        await repo.touch_last_used(*args, used, "version-a")
        assert len(sql) == 1 and sql[0].startswith("update ")
        assert (await read(*args))["last_used_at"] is None
        sql.clear()
        await repo.touch_last_used(*args, used, "version-b")
        assert len(sql) == 1 and sql[0].startswith("update ")
        unchanged = await read(*args)
        assert unchanged["last_used_at"] == used
        assert unchanged["updated_at"] == stored["updated_at"]


async def test_false_positive_bootstrap_is_not_cached(pg_temp_db, monkeypatch):
    """A nominal bootstrap success cannot cache readiness on an empty database."""
    from fastapi import HTTPException

    from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.services import admin_byok_service as admin

    config = settings.Settings(
        AUTH_MODE="multi_user",
        DATABASE_URL=pg_temp_db["dsn"],
        JWT_SECRET_KEY="test-secret-key-for-testing-only",
    )
    reader = DatabasePool(config)
    writer = DatabasePool(config)
    attempts = []

    async def get_reader():
        return reader

    async def report_success(pool):
        # Compatibility provisioning can report success after failed statements.
        attempts.append(pool)
        return True

    monkeypatch.setattr(admin, "get_db_pool", get_reader)
    try:
        # Open the empty test database without running the schema migrations.
        await reader.initialize(read_only=True)
        assert reader.pool is not None
        relation = "SELECT to_regclass('public.org_provider_secrets') IS NOT NULL"
        assert await reader.fetchval(relation) is False
        with monkeypatch.context() as patch:
            patch.setattr(pg_migrations_extra, "ensure_org_provider_secrets_pg", report_success)
            with pytest.raises(HTTPException) as error:
                await admin.get_shared_byok_repo()
            assert error.value.status_code == 500
            assert error.value.detail == "BYOK infrastructure is not available"
            assert attempts == [reader]

        await writer.initialize()
        assert await pg_migrations_extra.ensure_org_provider_secrets_pg(writer)
        assert await reader.fetchval(relation) is True
        with monkeypatch.context() as patch:
            patch.setattr(pg_migrations_extra, "ensure_org_provider_secrets_pg", report_success)
            repo = await admin.get_shared_byok_repo()
            assert await repo.list_secrets() == []
            assert attempts == [reader, reader]
    finally:
        await writer.close()
        await reader.close()
