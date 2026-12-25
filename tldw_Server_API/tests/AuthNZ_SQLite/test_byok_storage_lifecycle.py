"""Validation must stamp the exact envelope that was tested."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints import shared_keys_scoped, user_keys
from tldw_Server_API.app.api.v1.schemas.user_keys import ProviderKeyTestRequest, SharedProviderKeyTestRequest
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Provider_Credentials import byok_testing
from tldw_Server_API.app.core.Provider_Credentials import user_provider_secrets as crypto
from tldw_Server_API.app.services import admin_byok_service as admin
from tldw_Server_API.tests.AuthNZ_SQLite.test_byok_endpoints_sqlite import _setup_byok_sqlite
from tldw_Server_API.tests.helpers.byok_storage import check_warm_requests, observe_sql

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.mark.parametrize("route", ["user", "org", "team", "admin"])
@pytest.mark.parametrize("rotate", ["during_validation", "before_update", "unchanged"])
async def test_usage_stamp_tracks_validated_envelope(tmp_path, monkeypatch, route, rotate):
    state = await _setup_byok_sqlite(tmp_path, monkeypatch)
    pool = state["pool"]
    scope = "org" if route == "admin" else route
    owner = int(state[scope]["id"])
    principal = AuthPrincipal(kind="user", user_id=int(state["user"]["id"]))
    request = Request({"type": "http", "headers": []})
    payload = ProviderKeyTestRequest(provider="openai")
    if scope == "user":
        repo = await admin.get_user_byok_repo()
        target = {"user_id": owner}
    else:
        repo = await admin.get_shared_byok_repo()
        target = {"scope_type": scope, "scope_id": owner}

    # Use the CI-approved literal to exercise real egress validation without DNS.
    async def store(version):
        sealed = crypto.dumps_envelope(
            crypto.encrypt_byok_payload(
                {"api_key": "inert-fixture", "credential_fields": {"base_url": f"https://93.184.216.34/v{version}"}}
            )
        )
        await repo.upsert_secret(
            **target,
            provider="openai",
            encrypted_blob=sealed,
            key_hint=None,
            metadata=None,
            updated_at=datetime(2023, 1, version, tzinfo=timezone.utc),
        )

    await store(1)
    original_execute = pool.execute
    updates = []

    async def intercept(sql, *args, **kwargs):
        if "SET last_used_at" in sql:
            updates.append(sql)
            if rotate == "before_update":
                await store(2)
        return await original_execute(sql, *args, **kwargs)

    validated_urls = []

    async def validate(*, credential_fields, **_kwargs):
        validated_urls.append(credential_fields.get("base_url"))
        if rotate == "during_validation":
            await store(2)
        return "fixture-model"

    monkeypatch.setattr(pool, "execute", intercept)
    for module in (byok_testing, shared_keys_scoped, admin):
        monkeypatch.setattr(module, "test_provider_credentials", validate)
    # Observe the actual decrypt shared by both service and endpoint imports.
    decrypt = crypto.decrypt_json_blob_with_key
    decrypted = []

    def observe_decrypt(envelope, key):
        payload = decrypt(envelope, key)
        decrypted.append(payload["credential_fields"]["base_url"])
        return payload

    monkeypatch.setattr(crypto, "decrypt_json_blob_with_key", observe_decrypt)
    sql = observe_sql(monkeypatch)
    if route == "admin":
        result = await admin.test_shared_key(principal, SharedProviderKeyTestRequest(**target, provider="openai"))
    elif route == "user":
        result = await user_keys.test_user_provider_key(payload, request, principal)
    elif route == "org":
        result = await shared_keys_scoped.test_org_shared_key(owner, payload, request, principal)
    else:
        result = await shared_keys_scoped.test_team_shared_key(owner, payload, request, principal)

    assert result.status == "valid"
    if rotate == "unchanged":
        assert sum(s.startswith("select") and "provider_secrets" in s for s in sql) == 1
    if scope == "user":
        row = await repo.fetch_secret_for_user(owner, "openai")
    else:
        row = await repo.fetch_secret(scope, owner, "openai")
    assert (row["last_used_at"] is not None) == (rotate == "unchanged")
    assert str(row["updated_at"]).startswith("2023-01-01" if rotate == "unchanged" else "2023-01-02")
    assert len(updates) == 1
    original_url = "https://93.184.216.34/v1"
    assert (decrypted, validated_urls) == ([original_url], [original_url if route == "admin" else None])


async def test_sqlite_warm_requests(tmp_path, monkeypatch):
    state = await _setup_byok_sqlite(tmp_path, monkeypatch)
    await check_warm_requests(monkeypatch, state["pool"], *(int(state[s]["id"]) for s in ("user", "org", "team")))


async def test_missing_schema_retries_and_rechecks_new_database(tmp_path, monkeypatch):
    import sqlite3

    from fastapi import HTTPException

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.migrations import migration_036_create_user_provider_secrets
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}"))
    await pool.initialize()
    monkeypatch.setattr(admin, "get_db_pool", AsyncMock(return_value=pool))
    try:
        await admin.get_user_byok_repo()
        pool.db_path = str(tmp_path / "replacement.db")
        with pytest.raises(HTTPException) as error:
            await admin.get_user_byok_repo()
        assert error.value.detail == "BYOK infrastructure is not available"
        with sqlite3.connect(pool.db_path) as conn:
            migration_036_create_user_provider_secrets(conn)
        await admin.get_user_byok_repo()
    finally:
        await pool.close()


async def test_previous_sqlite_usage_trigger_is_repaired_on_startup(tmp_path, monkeypatch):
    import sqlite3

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

    state = await _setup_byok_sqlite(tmp_path, monkeypatch)
    pool = state["pool"]
    uid = int(state["user"]["id"])
    with sqlite3.connect(pool.db_path) as conn:
        conn.executescript("""
            DROP TRIGGER IF EXISTS update_user_provider_secrets_timestamp;
            CREATE TRIGGER update_user_provider_secrets_timestamp
            AFTER UPDATE ON user_provider_secrets FOR EACH ROW BEGIN
                UPDATE user_provider_secrets SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
            END;
        """)
    reopened = DatabasePool(pool.settings)
    await reopened.initialize()
    try:
        monkeypatch.setattr(admin, "get_db_pool", AsyncMock(return_value=reopened))
        repo = await admin.get_user_byok_repo()
        await repo.upsert_secret(
            user_id=uid,
            provider="openai",
            encrypted_blob="version-a",
            key_hint=None,
            metadata=None,
            updated_at=datetime(2021, 1, 1, tzinfo=timezone.utc),
        )
        await repo.touch_last_used(uid, "openai", datetime.now(timezone.utc))
        assert str((await repo.fetch_secret_for_user(uid, "openai"))["updated_at"]).startswith("2021-01-01")
    finally:
        await reopened.close()


async def test_concurrent_cold_requests_share_one_successful_probe(tmp_path, monkeypatch):
    import asyncio

    await _setup_byok_sqlite(tmp_path, monkeypatch)
    sql = observe_sql(monkeypatch)
    await asyncio.gather(*(admin.get_user_byok_repo() for _ in range(8)))
    assert sum("sqlite_master" in s and "user_provider_secrets" in s for s in sql) == 1


async def test_authnz_migration_invalidates_repository_readiness(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.database import execute_migration

    await _setup_byok_sqlite(tmp_path, monkeypatch)
    await admin.get_user_byok_repo()
    assert await execute_migration(
        "CREATE INDEX IF NOT EXISTS idx_user_provider_secrets_provider ON user_provider_secrets(provider)"
    )
    sql = observe_sql(monkeypatch)
    await admin.get_user_byok_repo()
    assert sum("sqlite_master" in s and "user_provider_secrets" in s for s in sql) == 1


async def test_in_memory_sqlite_pool_caches_and_coalesces_readiness(monkeypatch):
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    settings = Settings(DATABASE_URL="sqlite:///:memory:")
    pool = DatabasePool(settings)
    await pool.initialize()
    try:
        monkeypatch.setattr(admin, "get_db_pool", AsyncMock(return_value=pool))
        sql = observe_sql(monkeypatch)
        await asyncio.gather(*(admin.get_user_byok_repo() for _ in range(8)))
        assert sum("sqlite_master" in s and "user_provider_secrets" in s for s in sql) == 1
        await admin.get_user_byok_repo()
        assert sum("sqlite_master" in s and "user_provider_secrets" in s for s in sql) == 1
    finally:
        await pool.close()
