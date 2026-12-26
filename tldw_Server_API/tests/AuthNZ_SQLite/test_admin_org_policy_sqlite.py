"""Organization settings PATCH behavior in request-scoped SQLite transactions."""

import json
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints.admin import admin_orgs
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services import admin_orgs_service
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
async def organization(tmp_path):
    path = tmp_path / "settings.db"
    ensure_authnz_tables(path)
    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{path}"))
    await pool.initialize()
    try:
        owner = await ensure_test_user(pool, "org-policy-admin", role="admin")
        await pool.execute(
            """INSERT INTO organizations (uuid, name, slug, owner_user_id, is_active)
               VALUES (?, 'Policy Org', 'policy-org', ?, 1)""",
            (str(uuid4()), owner),
        )
        org_id = await pool.fetchval("SELECT id FROM organizations WHERE slug = 'policy-org'")

        async def transaction():
            async with pool.transaction() as conn:
                yield conn

        app = FastAPI()
        app.include_router(admin_orgs.router)
        app.dependency_overrides[admin_orgs.get_auth_principal] = lambda: AuthPrincipal(
            kind="user", user_id=owner, roles=["admin"], is_admin=True
        )
        app.dependency_overrides[admin_orgs.get_db_transaction] = transaction
        app.dependency_overrides[admin_orgs.get_db_pool] = lambda: pool
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield org_id, pool, client
    finally:
        await pool.close()


async def test_partial_speech_patch_distinguishes_false_and_empty_from_omission(organization, monkeypatch):
    org_id, _, client = organization
    path = f"/orgs/{org_id}/stt/settings"
    defaults = {
        "delete_audio_after_success": True,
        "audio_retention_hours": 3.5,
        "redact_pii": True,
        "allow_unredacted_partials": True,
        "redact_categories": ["email"],
    }
    monkeypatch.setattr(admin_orgs_service, "get_stt_config", lambda: defaults)
    initial = (await client.get(path)).json()
    assert initial == {**defaults, "org_id": org_id}
    patch = {"delete_audio_after_success": False, "redact_categories": []}
    assert (await client.patch(path, json=patch)).json() == {**initial, **patch}
    result = await client.patch(path, json={"audio_retention_hours": 0})
    assert result.json() == {**initial, **patch, "audio_retention_hours": 0}
    assert (await client.get(path)).json() == result.json()


async def test_watchlists_merges_only_selected_flag_and_rejects_damaged_metadata(organization):
    org_id, pool, client = organization
    path = f"/orgs/{org_id}/watchlists/settings"
    assert (await client.get(path)).json() == {"org_id": org_id, "require_include_default": None}
    original = {"region": "west", "watchlists": {"labels": ["new"]}}
    update = "UPDATE organizations SET metadata = ? WHERE id = ?"
    read = "SELECT metadata FROM organizations WHERE id = ?"
    await pool.execute(update, (json.dumps(original), org_id))
    result = await client.patch(path, json={"require_include_default": False})
    assert result.json() == {"org_id": org_id, "require_include_default": False}
    assert (await client.get(path)).json() == result.json()
    original["watchlists"]["require_include_default"] = False
    assert json.loads(await pool.fetchval(read, org_id)) == original

    for damaged in (
        "{",
        "[]",
        "null",
        '{"watchlists":false}',
        '{"watchlists":null}',
        '{"watchlists":{"key":1,"key":2}}',
        '{"other":NaN}',
    ):
        await pool.execute(update, (damaged, org_id))
        response = await client.patch(path, json={"require_include_default": True})
        assert (response.status_code, response.json()) == (409, {"detail": "invalid_organization_metadata"})
        assert await pool.fetchval(read, org_id) == damaged
