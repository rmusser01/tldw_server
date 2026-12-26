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
        # The rest of the transaction only binds and clears the owner scope.
        assert [statement.split()[0] for statement in sql if "app.provider_scope" not in statement] == [
            "begin;", "update", "commit;"
        ]
        assert (await read(*args))["last_used_at"] is None
        sql.clear()
        await repo.touch_last_used(*args, used, "version-b")
        # The rest of the transaction only binds and clears the owner scope.
        assert [statement.split()[0] for statement in sql if "app.provider_scope" not in statement] == [
            "begin;", "update", "commit;"
        ]
        unchanged = await read(*args)
        assert unchanged["last_used_at"] == used
        assert unchanged["updated_at"] == stored["updated_at"]


async def test_false_positive_bootstrap_is_not_cached(test_db_pool, monkeypatch):
    # The compatibility bootstrap can return True after individual statements fail.
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from asyncpg import UndefinedTableError
    from fastapi import HTTPException

    from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra
    from tldw_Server_API.app.services import admin_byok_service as admin

    real_transaction = test_db_pool.transaction

    @asynccontextmanager
    async def missing_relation():
        async with real_transaction() as conn:
            wrapper = AsyncMock(wraps=conn)
            wrapper.fetchval = conn.fetchval
            wrapper.fetch = AsyncMock(side_effect=UndefinedTableError("org_provider_secrets"))
            yield wrapper

    monkeypatch.setattr(admin, "get_db_pool", AsyncMock(return_value=test_db_pool))
    with monkeypatch.context() as patch:
        patch.setattr(test_db_pool, "transaction", missing_relation)
        patch.setattr(pg_migrations_extra, "ensure_org_provider_secrets_pg", AsyncMock(return_value=True))
        with pytest.raises(HTTPException) as error:
            await admin.get_shared_byok_repo()
        assert error.value.detail == "BYOK infrastructure is not available"
    repo = await admin.get_shared_byok_repo()
    assert await repo.list_secrets() == []
