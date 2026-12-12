"""Exercise workspace storage through real AuthNZ pools and mounted integration routes."""

from __future__ import annotations

import asyncio
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import aiosqlite
import asyncpg
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.integrations_control_plane import router
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.telegram_approvals_repo import get_telegram_approvals_repo
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import get_telegram_runtime_repo
from tldw_Server_API.app.core.AuthNZ.repos.workspace_provider_installations_repo import (
    WorkspaceProviderInstallationsRepo,
    get_workspace_provider_installations_repo,
)

TABLES = {
    "workspace_provider_installations",
    "telegram_webhook_receipts",
    "telegram_pairing_codes",
    "telegram_actor_links",
    "telegram_pending_approvals",
}


async def prepare_legacy_database(pool: DatabasePool, statement: str) -> None:
    """Model missing legacy objects on the fixture-owned store before reopening it."""
    if pool.pool is None:
        async with aiosqlite.connect(pool.db_path) as connection:
            await connection.execute(statement)
            await connection.commit()
    else:
        connection = await asyncpg.connect(pool.settings.DATABASE_URL)
        try:
            await connection.execute(statement)
        finally:
            await connection.close()


def observe_schema(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, *, fail_once: bool = False) -> list[str]:
    """Observe integration DDL below the pool, including statements inside transactions.

    The endpoint also calls separate BYOK schema checks, which can emit unrelated
    AuthNZ DDL on PostgreSQL. Only the installation and Telegram stores are in scope.
    """
    seen: list[str] = []
    driver = asyncpg.Connection if pool.pool is not None else aiosqlite.Connection
    execute = driver.execute

    def recording_execute(connection: Any, sql: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal fail_once
        query = str(sql).strip().lower()
        if query.startswith(("create ", "drop ", "alter ")) and any(table in query for table in TABLES):
            seen.append(query)
            if fail_once and query.startswith("create index"):
                fail_once = False
                if driver is asyncpg.Connection:
                    raise asyncpg.PostgresError("interrupted workspace setup")
                raise sqlite3.OperationalError("interrupted workspace setup")
        return execute(connection, sql, *args, **kwargs)

    monkeypatch.setattr(driver, "execute", recording_execute)
    return seen


async def workspace_status(client: AsyncClient) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read the real workspace overview and Telegram link inventory."""
    status = await client.get("/api/v1/integrations/workspace")
    links = await client.get("/api/v1/integrations/workspace/telegram/linked-actors")
    status.raise_for_status()
    links.raise_for_status()
    return status.json(), links.json()


class TestWorkspaceIntegrationSchema:
    """Verify the same startup and request behavior on both supported engines."""

    async def test_warm_overview_and_telegram_requests(self, integration_pool: DatabasePool, monkeypatch) -> None:
        app = FastAPI()
        app.include_router(router, prefix="/api/v1")
        app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
            kind="user", user_id=33, roles=["admin"], is_admin=True, active_org_id=11, org_ids=[11]
        )
        installs = await get_workspace_provider_installations_repo()
        await installs.upsert_installation(org_id=11, provider="slack", external_id="team-one")
        runtime = await get_telegram_runtime_repo()
        await runtime.upsert_actor_link(scope_type="org", scope_id=11, telegram_user_id=19, auth_user_id=33)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            expected = await workspace_status(client)
            item = next(item for item in expected[0]["items"] if item["provider"] == "slack")
            assert item["metadata"]["external_ids"] == ["team-one"]
            assert expected[1]["items"][0]["telegram_user_id"] == 19
            ddl = observe_schema(integration_pool, monkeypatch)
            assert await workspace_status(client) == expected
            assert await workspace_status(client) == expected
            assert ddl == []

    async def test_warm_webhook_pairing_and_approval_access(self, integration_pool: DatabasePool, monkeypatch) -> None:
        now = datetime.now(timezone.utc)
        runtime = await get_telegram_runtime_repo()
        receipt = {
            "dedupe_key": "org:11:42",
            "scope_type": "org",
            "scope_id": 11,
            "update_id": 42,
            "expires_at": now + timedelta(minutes=5),
        }
        assert await runtime.store_webhook_receipt(**receipt)
        await runtime.create_pairing_code(
            pairing_code="ABCD2345",
            scope_type="org",
            scope_id=11,
            auth_user_id=33,
            expires_at=now + timedelta(minutes=5),
        )
        approvals = await get_telegram_approvals_repo()
        approval_token = secrets.token_urlsafe(18)
        await approvals.create_pending_approval(
            approval_token=approval_token,
            scope_type="org",
            scope_id=11,
            approval_policy_id=None,
            context_key="chat",
            conversation_id=None,
            tool_name="search",
            scope_key="search",
            initiating_auth_user_id=33,
            expires_at=now + timedelta(minutes=5),
        )
        ddl = observe_schema(integration_pool, monkeypatch)
        for first in (True, False):
            runtime = await get_telegram_runtime_repo()
            assert not await runtime.store_webhook_receipt(**receipt)
            result = await runtime.consume_pairing_code("ABCD2345", scope_type="org", scope_id=11)
            assert (result is not None) is first
            approvals = await get_telegram_approvals_repo()
            pending = await approvals.get_pending_approval_by_token(approval_token)
            assert pending["initiating_auth_user_id"] == 33
        assert ddl == []

    async def test_legacy_installations_survive_pool_replacement(self, integration_pool: DatabasePool) -> None:
        installs = await get_workspace_provider_installations_repo()
        first = await installs.upsert_installation(org_id=11, provider="slack", external_id="same", disabled=True)
        await installs.upsert_installation(org_id=12, provider="slack", external_id="same")
        index = "idx_workspace_provider_installations_external_id"
        await prepare_legacy_database(integration_pool, "DROP INDEX idx_workspace_provider_installations_external_id")
        replacement = DatabasePool(integration_pool.settings)
        try:
            await replacement.initialize()
            if replacement.pool is not None:
                assert await replacement.fetchval("SELECT to_regclass($1) IS NOT NULL", index)
            else:
                assert await replacement.fetchval("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", index)
            restored = WorkspaceProviderInstallationsRepo(replacement)
            assert await restored.list_installations(org_id=11) == [first]
            updated = await restored.upsert_installation(org_id=11, provider="slack", external_id="same")
            assert updated["id"] == first["id"] and not updated["disabled"]
            assert len(await restored.list_installations(org_id=12)) == 1
        finally:
            await replacement.close()

    async def test_concurrent_startup_retries_failed_schema(self, integration_pool: DatabasePool, monkeypatch) -> None:
        # Replace only the integration storage on the fixture-owned isolated target.
        await prepare_legacy_database(integration_pool, "DROP TABLE IF EXISTS workspace_provider_installations")
        pool = DatabasePool(integration_pool.settings)
        ddl = observe_schema(integration_pool, monkeypatch, fail_once=True)
        try:
            with pytest.raises(DatabaseError):
                await pool.initialize()
            if integration_pool.pool is not None:
                assert await integration_pool.fetchval("SELECT to_regclass('workspace_provider_installations') IS NULL")
            else:
                assert not await integration_pool.sqlite_has_table("workspace_provider_installations")
            ddl.clear()
            await asyncio.gather(*(pool.initialize() for _ in range(6)))
            assert sum("create table" in query for query in ddl) == len(TABLES)
            for table in TABLES - {"workspace_provider_installations", "telegram_actor_links"}:
                index = f"idx_{table}_retention"
                expected = "(expires_at, id)" if pool.pool is not None else "(datetime(expires_at), id)"
                assert sum(index in query and expected in query for query in ddl) == 1
            assert await WorkspaceProviderInstallationsRepo(pool).list_installations(org_id=11) == []
        finally:
            await pool.close()
