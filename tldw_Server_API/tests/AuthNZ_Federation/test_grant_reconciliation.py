"""Federation ownership and bounded reconciliation on the two supported AuthNZ stores."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import (
    _FEDERATION_MEMBERSHIP_CONTEXT,
    FederationProvisioningService,
)
from tldw_Server_API.app.core.AuthNZ.repos.federated_managed_grant_repo import FederatedManagedGrantRepo
from tldw_Server_API.app.core.AuthNZ.repos.identity_provider_repo import IdentityProviderRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _provider(pool: DatabasePool, slug: str) -> dict:
    repo = IdentityProviderRepo(pool)
    await repo.ensure_tables()
    return await repo.create_provider(
        slug=slug,
        provider_type="oidc",
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        issuer=f"https://{slug}.example.com",
        claim_mapping=None,
        provisioning_policy={"mode": "jit_grant_and_revoke"},
    )


async def _interrupt_ownership(pool, provider, org_id, team_id, monkeypatch):
    """A failed second write must roll back even if the insert itself already ran."""
    orgs = AuthnzOrgsTeamsRepo(pool)
    service = FederationProvisioningService(pool)
    users = AuthnzUsersRepo(pool)
    managed = FederatedManagedGrantRepo(pool)
    original = FederatedManagedGrantRepo.upsert_grant
    for kind, claims in (
        ("org", {"derived_org_ids": [org_id], "derived_team_ids": [team_id]}),
        ("team", {"derived_team_ids": [team_id]}),
        ("role", {"derived_roles": ["admin"]}),
    ):
        uid = await ensure_test_user(pool, f"interrupted-{kind}")
        context = {"provider": provider, "user_id": uid}

        async def interrupted(self, *, target=kind, **kwargs):
            if kwargs["grant_kind"] == target:
                if target == "role":
                    await original(self, **kwargs)
                raise RuntimeError("interrupted ownership DML")
            return await original(self, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(FederatedManagedGrantRepo, "upsert_grant", interrupted)
            await service.apply_mapped_grants(**context, mapped_claims=claims)
        rows = await managed.list_for_provider_user(identity_provider_id=provider["id"], user_id=uid)
        assert kind not in {row["grant_kind"] for row in rows}
        if kind == "org":
            assert await orgs.get_org_member(org_id, uid) is None
            assert await orgs.get_team_member(team_id, uid) is None
        elif kind == "team":
            assert await orgs.get_team_member(team_id, uid) is None
        else:
            assert not await users.has_role_assignment(user_id=uid, role_name="admin")
        await asyncio.gather(*(service.apply_mapped_grants(**context, mapped_claims=claims) for _ in range(2)))
        rows = await managed.list_for_provider_user(identity_provider_id=provider["id"], user_id=uid)
        assert [row["grant_kind"] for row in rows].count(kind) == 1
        revoked = await service.apply_mapped_grants(**context, mapped_claims={})
        assert revoked["applied"]
        assert not await users.has_role_assignment(user_id=uid, role_name="admin")
        assert await orgs.get_team_member(team_id, uid) is None
        assert await orgs.get_org_member(org_id, uid) is None
        assert not await managed.list_for_provider_user(identity_provider_id=provider["id"], user_id=uid)


async def _shared_and_manual(pool, provider, org_id, team_id):
    """Release only the caller's interest, keeping manual and elevated assignments intact."""
    other = await _provider(pool, "second")
    uid = await ensure_test_user(pool, "shared")
    service = FederationProvisioningService(pool)
    users = AuthnzUsersRepo(pool)
    orgs = AuthnzOrgsTeamsRepo(pool)
    await users.assign_role_if_missing(user_id=uid, role_name="user")
    claims = {"derived_team_ids": [team_id], "derived_roles": ["user", "admin"]}
    for source in (provider, other):
        result = await service.apply_mapped_grants(provider=source, user_id=uid, mapped_claims=claims)
        assert result["roles"] == ["admin"]
    preview = await service.preview_mapped_grants(provider=provider, user_id=uid, mapped_claims={})
    assert not preview["would_change"]
    await service.apply_mapped_grants(provider=provider, user_id=uid, mapped_claims={})
    assert await orgs.get_team_member(team_id, uid)
    assert await users.has_role_assignment(user_id=uid, role_name="admin")
    await orgs.update_org_member_role(org_id=org_id, user_id=uid, role="owner", context=_FEDERATION_MEMBERSHIP_CONTEXT)
    removed = await service.apply_mapped_grants(provider=other, user_id=uid, mapped_claims={})
    assert removed["revoked_org_ids"] == []
    assert removed["revoked_team_ids"] == [team_id]
    assert removed["revoked_roles"] == ["admin"]
    assert (await orgs.get_org_member(org_id, uid))["role"] == "owner"
    assert await users.has_role_assignment(user_id=uid, role_name="user")


@contextmanager
def _read_counts(pool, monkeypatch):
    """Measure SQL at the driver boundary, including reads inside managed transactions."""
    counts = []
    cls = database._GuardedAsyncpgConnection if pool.pool is not None else database._GuardedSQLiteConnection

    def wrap(method):
        async def measured(self, query, *args, **kwargs):
            normalized = " ".join(str(query).lower().split())
            if normalized.startswith("select") and any(
                name in normalized for name in ("teams", "user_roles", "org_members", "team_members", "managed_grants")
            ):
                counts.append(normalized)
            return await method(self, query, *args, **kwargs)

        return measured

    with monkeypatch.context() as patch:
        for name in ("fetch", "fetchrow", "fetchval", "execute") if pool.pool is not None else ("execute",):
            patch.setattr(cls, name, wrap(getattr(cls, name)))
        yield counts


async def _batch_reads(pool, provider, team_id, monkeypatch):
    service = FederationProvisioningService(pool)
    names = [f"grant-role-{i:03}" for i in range(100)]
    for name in names:
        await pool.execute("INSERT INTO roles (name, description) VALUES (?, ?)", name, "test")
    for n in (1, 100):
        uid = await ensure_test_user(pool, f"batch-{n}")
        context = {"provider": provider, "user_id": uid}
        claims = {"derived_roles": names[:n], "derived_team_ids": [-i for i in range(1, n + 1)]}
        with _read_counts(pool, monkeypatch) as queries:
            plan = await service.preview_mapped_grants(**context, mapped_claims=claims)
        assert 3 <= len(queries) <= 6
        assert len(plan["warnings"]) == n
        assert plan["grant_roles"] == names[:n]
        with _read_counts(pool, monkeypatch) as queries:
            changed = await service.apply_mapped_grants(**context, mapped_claims=claims)
        assert 3 <= len(queries) <= 6
        assert changed["roles"] == names[:n]
        with _read_counts(pool, monkeypatch) as queries:
            replay = await service.apply_mapped_grants(**context, mapped_claims=claims)
        assert 3 <= len(queries) <= 6
        assert replay == changed
        with _read_counts(pool, monkeypatch) as queries:
            removed = await service.apply_mapped_grants(**context, mapped_claims={})
        assert 3 <= len(queries) <= 6
        assert removed["revoked_roles"] == names[:n]
    preview = await service.preview_mapped_grants(
        provider=provider, user_id=None, mapped_claims={"derived_team_ids": [team_id, *range(-1200, 0)]}
    )
    assert preview["grant_team_ids"] == [team_id]
    assert len(preview["warnings"]) == 1200
    await _valid_team_batches(pool, provider, monkeypatch)


async def _valid_team_batches(pool, provider, monkeypatch):
    """Mutations keep the writer's lock checks. Reconciliation and replays stay batched."""
    orgs = AuthnzOrgsTeamsRepo(pool)
    service = FederationProvisioningService(pool)
    org_id = (await orgs.create_organization(name="Scale"))["id"]
    team_ids = [(await orgs.create_team(org_id=org_id, name=f"Mapped {index}"))["id"] for index in range(100)]
    for count in (1, 100):
        uid = await ensure_test_user(pool, f"teams-{count}")
        params = {"provider": provider, "user_id": uid, "mapped_claims": {"derived_team_ids": team_ids[:count]}}
        with _read_counts(pool, monkeypatch) as queries:
            preview = await service.preview_mapped_grants(**params)
        assert 3 <= len(queries) <= 6
        assert preview["grant_team_ids"] == team_ids[:count]
        assert preview["grant_org_ids"] == [org_id]
        changed = await service.apply_mapped_grants(**params)
        assert changed["team_ids"] == preview["grant_team_ids"]
        with _read_counts(pool, monkeypatch) as queries:
            assert await service.apply_mapped_grants(**params) == changed
        assert 3 <= len(queries) <= 6
        params["mapped_claims"] = {}
        with _read_counts(pool, monkeypatch) as queries:
            preview = await service.preview_mapped_grants(**params)
        assert 3 <= len(queries) <= 6
        assert preview["revoke_org_ids"] == [org_id]
        assert preview["revoke_team_ids"] == team_ids[:count]
        removed = await service.apply_mapped_grants(**params)
        assert removed["revoked_team_ids"] == preview["revoke_team_ids"]
        assert removed["revoked_org_ids"] == preview["revoke_org_ids"]


async def _mixed_scope(pool, provider, org_id, monkeypatch):
    """A failed team provision cannot steal a manual parent or leave evidence of a grant."""
    uid = await ensure_test_user(pool, "mixed")
    orgs = AuthnzOrgsTeamsRepo(pool)
    managed = FederatedManagedGrantRepo(pool)
    await orgs.add_org_member(org_id=org_id, user_id=uid, context=_FEDERATION_MEMBERSHIP_CONTEXT)
    active = (await orgs.create_team(org_id=org_id, name="Mapped"))["id"]
    inactive = (await orgs.create_team(org_id=org_id, name="Disabled"))["id"]
    await pool.execute("UPDATE teams SET is_active = FALSE WHERE id = ?", inactive)
    service = FederationProvisioningService(pool)
    args = {"provider": provider, "user_id": uid, "mapped_claims": {"derived_team_ids": [active, inactive]}}
    preview = await service.preview_mapped_grants(**args)
    assert preview["warnings"] == [f"Mapped team {inactive} is missing or inactive"]
    assert preview["grant_team_ids"] == [active]
    assert preview["grant_org_ids"] == []

    original = AuthnzOrgsTeamsRepo.add_team_member_on_connection

    async def interrupted(self, **kwargs):
        await original(self, **kwargs)
        raise RuntimeError("membership interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(AuthnzOrgsTeamsRepo, "add_team_member_on_connection", interrupted)
        assert not (await service.apply_mapped_grants(**args))["applied"]
    assert not await managed.list_for_provider_user(identity_provider_id=provider["id"], user_id=uid)
    assert not await orgs.get_team_member(active, uid)
    assert (await service.apply_mapped_grants(**args))["team_ids"] == [active]
    args["mapped_claims"] = {}

    async def failed_removal(self, **kwargs):
        return {"removed": False}

    with monkeypatch.context() as patch:
        patch.setattr(AuthnzOrgsTeamsRepo, "remove_team_member_on_connection", failed_removal)
        assert not (await service.apply_mapped_grants(**args))["applied"]
    owners = await managed.list_for_provider_user(identity_provider_id=provider["id"], user_id=uid)
    assert [(row["grant_kind"], row["target_ref"]) for row in owners] == [("team", str(active))]
    delete = FederatedManagedGrantRepo.delete_grant

    async def interrupt_delete(self, **kwargs):
        await delete(self, **kwargs)
        raise RuntimeError("ownership release interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(FederatedManagedGrantRepo, "delete_grant", interrupt_delete)
        assert not (await service.apply_mapped_grants(**args))["applied"]
    assert await orgs.get_team_member(active, uid)
    assert (await service.apply_mapped_grants(**args))["revoked_team_ids"] == [active]
    assert await orgs.get_org_member(org_id, uid)


async def _exercise(pool, monkeypatch):
    provider = await _provider(pool, "first")
    repo = AuthnzOrgsTeamsRepo(pool)
    org = await repo.create_organization(name="Primary")
    team = await repo.create_team(org_id=org["id"], name="Primary team")
    await _shared_and_manual(pool, provider, org["id"], team["id"])
    await _mixed_scope(pool, provider, org["id"], monkeypatch)
    await _interrupt_ownership(pool, provider, org["id"], team["id"], monkeypatch)
    if pool.pool is not None:
        await _batch_reads(pool, provider, team["id"], monkeypatch)


@pytest.mark.parametrize("exercise", ["lifecycle", "batch"])
async def test_sqlite_federated_grants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exercise):
    pool = DatabasePool(
        Settings(
            AUTH_MODE="multi_user",
            DATABASE_URL=f"sqlite:///{tmp_path / 'grants.db'}",
            JWT_SECRET_KEY="x" * 32,
        )
    )
    await pool.initialize()
    try:
        if exercise == "lifecycle":
            await _exercise(pool, monkeypatch)
        else:
            provider = await _provider(pool, "batched")
            orgs = AuthnzOrgsTeamsRepo(pool)
            org = await orgs.create_organization(name="Capacity")
            team = await orgs.create_team(org_id=org["id"], name="Capacity team")
            await _batch_reads(pool, provider, team["id"], monkeypatch)
    finally:
        await pool.close()


@pytest.mark.postgres
async def test_postgres_federated_grants(isolated_test_environment, monkeypatch: pytest.MonkeyPatch):
    pool = await get_db_pool()
    assert pool.pool is not None
    await _exercise(pool, monkeypatch)


@pytest.mark.postgres
async def test_postgres_parent_lock_order_for_opposite_team_swaps(isolated_test_environment, monkeypatch):
    """Both directions must first acquire parent rows in the writer's ascending order."""
    pool = await get_db_pool()
    provider = await _provider(pool, "swaps")
    service = FederationProvisioningService(pool)
    orgs = AuthnzOrgsTeamsRepo(pool)
    parents = [(await orgs.create_organization(name=name))["id"] for name in ("Lower", "Higher")]
    teams = [(await orgs.create_team(org_id=org_id, name="Child"))["id"] for org_id in parents]
    acquired = []

    def observe(method):
        async def measured(self, query, *args, **kwargs):
            rows = await method(self, query, *args, **kwargs)
            sql = " ".join(query.lower().split())
            if "from public.organizations" in sql and "for update" in sql:
                for row in rows if isinstance(rows, list) else [rows]:
                    acquired.append(row["id"])
            return rows

        return measured

    cls = database._GuardedAsyncpgConnection
    for name in ("fetch", "fetchrow"):
        monkeypatch.setattr(cls, name, observe(getattr(cls, name)))

    for index in (0, 1):
        uid = await ensure_test_user(pool, f"switch-{index}")
        for org_id in parents:
            await orgs.add_org_member(org_id=org_id, user_id=uid, context=_FEDERATION_MEMBERSHIP_CONTEXT)
        args = {"provider": provider, "user_id": uid}
        await service.apply_mapped_grants(**args, mapped_claims={"derived_team_ids": [teams[index]]})
        acquired.clear()
        result = await service.apply_mapped_grants(**args, mapped_claims={"derived_team_ids": [teams[1 - index]]})
        assert result["revoked_team_ids"] == [teams[index]]
        assert result["team_ids"] == [teams[1 - index]]
        assert list(dict.fromkeys(acquired)) == parents
