"""Concurrent organization settings PATCH operations against real PostgreSQL transactions."""

import asyncio
import json
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.schemas.org_team_schemas import (
    OrganizationSTTSettingsUpdate,
    OrganizationWatchlistsSettingsUpdate,
)
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.services import admin_orgs_service as service
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = [pytest.mark.integration, pytest.mark.postgres, pytest.mark.asyncio]


@pytest.fixture
async def organization(test_db_pool):
    pool = test_db_pool
    await ensure_authnz_core_tables_pg(pool)
    owner = await ensure_test_user(pool, "org-policy-admin", role="admin")
    org_id = await pool.fetchval(
        """INSERT INTO organizations (uuid, name, slug, owner_user_id, is_active)
           VALUES ($1, 'Policy Org', $2, $3, TRUE) RETURNING id""",
        str(uuid4()),
        f"policy-{uuid4().hex}",
        owner,
    )
    return org_id, AuthPrincipal(kind="user", user_id=owner, roles=["admin"], is_admin=True)


async def interleave(pool, first_write, second_write):
    """Hold the first commit until PostgreSQL confirms that it blocks the second writer."""
    async with asyncio.timeout(15), pool.transaction() as second, asyncio.TaskGroup() as tasks:
        async with pool.transaction() as first:
            await first_write(first)
            waiter_pid = await second.fetchval("SELECT pg_backend_pid()")
            waiting = tasks.create_task(second_write(second))
            while not await first.fetchval("SELECT pg_backend_pid() = ANY(pg_blocking_pids($1))", waiter_pid):
                if waiting.done():
                    pytest.fail("second write completed without waiting for the first transaction")
                await asyncio.sleep(0.01)
    return waiting.result()


@pytest.mark.parametrize("existing", [False, True])
async def test_disjoint_speech_settings_patches_preserve_each_other(test_db_pool, organization, monkeypatch, existing):
    org_id, principal = organization
    defaults = {
        "delete_audio_after_success": True,
        "audio_retention_hours": 6.5,
        "redact_pii": True,
        "allow_unredacted_partials": True,
        "redact_categories": ["phone"],
    }
    monkeypatch.setattr(service, "get_stt_config", lambda: defaults)

    async with test_db_pool.transaction() as conn:
        if existing:
            await service.update_org_stt_settings(
                org_id, OrganizationSTTSettingsUpdate(allow_unredacted_partials=False), principal=principal, db=conn
            )
        initial = await service.get_org_stt_settings(org_id, principal=principal, db=conn)
        assert initial.model_dump() == {**defaults, "org_id": org_id, "allow_unredacted_partials": not existing}

    retention = OrganizationSTTSettingsUpdate(audio_retention_hours=12.0, redact_categories=[])
    deletion = OrganizationSTTSettingsUpdate(delete_audio_after_success=False)
    assert retention.model_fields_set.isdisjoint(deletion.model_fields_set)
    result = await interleave(
        test_db_pool,
        lambda conn: service.update_org_stt_settings(org_id, retention, principal=principal, db=conn),
        lambda conn: service.update_org_stt_settings(org_id, deletion, principal=principal, db=conn),
    )
    assert result.model_dump() == {
        **initial.model_dump(),
        "audio_retention_hours": 12.0,
        "redact_categories": [],
        "delete_audio_after_success": False,
    }
    async with test_db_pool.transaction() as conn:
        assert await service.get_org_stt_settings(org_id, principal=principal, db=conn) == result


async def test_watchlists_preserves_concurrent_organization_metadata(test_db_pool, organization):
    org_id, principal = organization
    metadata = {"billing": {"region": "west"}, "watchlists": {"label": "new", "require_include_default": True}}

    async def write_metadata(conn):
        await conn.execute("UPDATE organizations SET metadata = $1 WHERE id = $2", json.dumps(metadata), org_id)

    async def patch(conn):
        return await service.update_org_watchlists_settings(
            org_id, OrganizationWatchlistsSettingsUpdate(require_include_default=False), principal=principal, db=conn
        )

    async with test_db_pool.transaction() as conn:
        initial = await service.get_org_watchlists_settings(org_id, principal=principal, db=conn)
        assert initial.model_dump() == {"org_id": org_id, "require_include_default": None}
    result = await interleave(test_db_pool, write_metadata, patch)
    assert result.model_dump() == {"org_id": org_id, "require_include_default": False}
    persisted = await test_db_pool.fetchval("SELECT metadata FROM organizations WHERE id = $1", org_id)
    metadata["watchlists"]["require_include_default"] = False
    assert json.loads(persisted) == metadata
    async with test_db_pool.transaction() as conn:
        assert await service.get_org_watchlists_settings(org_id, principal=principal, db=conn) == result


async def test_watchlists_rejects_unmergeable_metadata(test_db_pool, organization):
    org_id, principal = organization
    metadata = {"watchlists": ["legacy"]}
    await test_db_pool.execute("UPDATE organizations SET metadata = $1 WHERE id = $2", json.dumps(metadata), org_id)
    with pytest.raises(HTTPException) as error:
        async with test_db_pool.transaction() as conn:
            await service.update_org_watchlists_settings(
                org_id, OrganizationWatchlistsSettingsUpdate(require_include_default=True), principal=principal, db=conn
            )
    assert (error.value.status_code, error.value.detail) == (409, "invalid_organization_metadata")
    persisted = await test_db_pool.fetchval("SELECT metadata FROM organizations WHERE id = $1", org_id)
    assert json.loads(persisted) == metadata
