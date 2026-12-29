"""Exercise repository and scoped admin requests on the same real AuthNZ pool."""

from unittest.mock import AsyncMock

from tldw_Server_API.app.api.v1.endpoints import shared_keys_scoped, user_keys
from tldw_Server_API.app.api.v1.endpoints.admin import admin_byok, admin_orgs
from tldw_Server_API.app.api.v1.schemas.org_team_schemas import OrganizationSTTSettingsUpdate
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.federation import oidc_service
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.secret_backends.local_encrypted import LocalEncryptedSecretBackend
from tldw_Server_API.app.core.UserProfiles.service import UserProfileService
from tldw_Server_API.app.services import admin_byok_service, admin_orgs_service


def observe_sql(monkeypatch):
    """Capture SQL text, never bound values, at the driver guard on both backends."""
    statements = []
    guard = database._guard_sql

    def observe(*args, **kwargs):
        sql = guard(*args, **kwargs)
        statements.append(" ".join(sql.lower().split()))
        return sql

    monkeypatch.setattr(database, "_guard_sql", observe)
    return statements


async def check_warm_requests(monkeypatch, pool, uid, org, team):
    for module in (admin_byok_service, user_keys, database, admin_byok, oidc_service):
        monkeypatch.setattr(module, "get_db_pool", AsyncMock(return_value=pool))
    monkeypatch.setattr(admin_orgs_service.admin_scope_service, "enforce_admin_org_access", AsyncMock())
    principal = AuthPrincipal(kind="user", user_id=uid, roles=["admin"])
    backend = LocalEncryptedSecretBackend(db_pool=pool)
    ref = await backend.store_ref(
        owner_scope_type="user", owner_scope_id=uid, provider_key="openai", payload={"api_key": "inert-fixture"}
    )
    profile = UserProfileService(pool)
    monkeypatch.setattr(profile, "_get_membership_ids", AsyncMock(return_value=([org], [team])))

    async def request_round():
        await (await admin_byok_service.get_user_byok_repo()).list_secrets_for_user(uid)
        await (await admin_byok_service.get_shared_byok_repo()).list_secrets(scope_type="org", scope_id=org)
        await (await user_keys._get_user_repo()).fetch_secret_for_user(uid, "openai")
        await (await shared_keys_scoped._get_shared_byok_repo()).list_secrets(scope_type="team", scope_id=team)
        await (await admin_byok._get_byok_validation_runs_repo()).list_runs(limit=10, offset=0)
        await (await admin_byok._get_byok_validation_runs_repo()).get_run("missing")
        await profile._build_raw_overrides(uid, mask_secrets=True)
        assert await oidc_service._resolve_byok_secret_ref(f"byok-user:{uid}:openai") == "inert-fixture"
        resolved = await LocalEncryptedSecretBackend(db_pool=pool).resolve_for_use(ref["id"])
        assert resolved["material"]["api_key"] == "inert-fixture"
        async with pool.transaction() as conn:
            await admin_orgs.admin_update_org_stt_settings(
                org, OrganizationSTTSettingsUpdate(redact_pii=True), principal, conn, pool
            )
        async with pool.transaction() as conn:
            assert (await admin_orgs.admin_get_org_stt_settings(org, principal, conn, pool)).redact_pii

    await request_round()
    sql = observe_sql(monkeypatch)
    for _ in range(2):
        await request_round()
    forbidden = [
        s
        for s in sql
        if s.startswith(("create ", "alter ", "drop ", "insert into secret_backends"))
        or any(
            token in s for token in ("sqlite_master", "sqlite_schema", "pg_catalog.", "pg_class", "information_schema.")
        )
    ]
    assert not forbidden, [s[:80] for s in forbidden[:10]]
    for table in (
        "org_stt_settings",
        "byok_validation_runs",
        "user_config_overrides",
        "org_config_overrides",
        "team_config_overrides",
        "org_provider_secrets",
        "user_provider_secrets",
    ):
        assert any(s.startswith("select") and table in s for s in sql), table
    assert sum("set last_used_at" in s for s in sql) == 4
    assert sum(s.startswith("update managed_secret_refs") for s in sql) == 2
