"""Federation links are unique by provider and subject across overlapping writes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import FederationProvisioningService
from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
from tldw_Server_API.app.core.AuthNZ.repos.identity_provider_repo import IdentityProviderRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_isolated_fixtures",)
pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _provider(pool: DatabasePool, slug: str) -> dict:
    return await IdentityProviderRepo(pool).create_provider(
        slug=slug,
        provider_type="oidc",
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        issuer=f"https://{slug}.example.com",
        claim_mapping=None,
        provisioning_policy=None,
    )


async def _race_for_subject(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = FederatedIdentityRepo(pool)
    provider = await _provider(pool, "first")
    users = [await ensure_test_user(pool, name) for name in ("alice", "bob")]
    key = {"identity_provider_id": provider["id"], "external_subject": "shared"}
    start = asyncio.Barrier(2)
    reads = asyncio.Barrier(2)
    original_read = repo.get_by_provider_subject

    async def simultaneous_read(**kwargs):
        # If a writer checks before inserting, neither check can see the other write.
        row = await original_read(**kwargs)
        await reads.wait()
        return row

    async def bind(user_id: int) -> dict:
        await start.wait()
        return await repo.upsert_identity(
            **key, user_id=user_id, external_username=f"user-{user_id}", last_claims_hash=f"claims-{user_id}"
        )

    with monkeypatch.context() as patch:
        patch.setattr(repo, "get_by_provider_subject", simultaneous_read)
        results = await asyncio.wait_for(
            asyncio.gather(*(bind(uid) for uid in users), return_exceptions=True),
            timeout=15,
        )

    winners = [row for row in results if isinstance(row, dict)]
    assert len(winners) == 1, results
    winner = winners[0]
    owner = winner["user_id"]
    loser = next(uid for uid in users if uid != owner)
    conflict = results[users.index(loser)]
    assert isinstance(conflict, ValueError)
    assert "already linked to a different local user" in str(conflict)
    assert await repo.get_by_provider_subject(**key) == winner
    assert winner["external_username"] == f"user-{owner}"
    assert winner["last_claims_hash"] == f"claims-{owner}"
    assert await repo.list_for_user(user_id=loser) == []

    # The identity-write guard owns an outer transaction on the provisioner path.
    with pytest.raises(ValueError, match="already linked to a different local user"):
        await FederationProvisioningService(pool).upsert_identity_link(
            provider=provider,
            user_id=loser,
            mapped_claims={"subject": " shared "},
            raw_claims={},
        )
    assert await repo.get_by_provider_subject(**key) == winner


async def _refresh_and_scope(pool: DatabasePool) -> None:
    repo = FederatedIdentityRepo(pool)
    providers = [await _provider(pool, slug) for slug in ("second", "third")]
    users = [await ensure_test_user(pool, name) for name in ("carol", "drew")]
    links = await asyncio.gather(
        *(
            repo.upsert_identity(identity_provider_id=provider["id"], external_subject="same", user_id=uid)
            for provider, uid in zip(providers, users, strict=True)
        )
    )
    assert [link["user_id"] for link in links] == users
    key = {"identity_provider_id": providers[0]["id"], "external_subject": "same"}
    start = asyncio.Barrier(2)

    async def refresh(day: int) -> dict:
        await start.wait()
        return await repo.upsert_identity(
            **key,
            user_id=users[0],
            last_claims_hash=f"refresh-{day}",
            last_seen_at=datetime(2026, 1, day, tzinfo=timezone.utc),
        )

    refreshed = await asyncio.gather(refresh(1), refresh(2))
    for day, row in enumerate(refreshed, start=1):
        assert row["id"] == links[0]["id"]
        assert row["last_claims_hash"] == f"refresh-{day}"
        assert datetime.fromisoformat(row["last_seen_at"]) == datetime(2026, 1, day, tzinfo=timezone.utc)
    assert await repo.get_by_provider_subject(**key) in refreshed
    assert await repo.list_for_user(user_id=users[1]) == [links[1]]

    # Two writes in the same outer transaction must also see its uncommitted link.
    key["external_subject"] = "pending"
    async with pool.transaction() as conn:
        first = await repo.upsert_identity(**key, user_id=users[0], conn=conn)
        with pytest.raises(ValueError, match="already linked to a different local user"):
            await repo.upsert_identity(**key, user_id=users[1], conn=conn)
    assert await repo.get_by_provider_subject(**key) == first


async def test_sqlite_federated_binding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = DatabasePool(
        Settings(
            AUTH_MODE="multi_user",
            DATABASE_URL=f"sqlite:///{tmp_path / 'links.db'}",
            JWT_SECRET_KEY="x" * 32,
        )
    )
    await pool.initialize()
    try:
        await _race_for_subject(pool, monkeypatch)
        await _refresh_and_scope(pool)
    finally:
        await pool.close()


async def test_postgres_federated_binding(isolated_test_environment, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = await get_db_pool()
    assert pool.pool is not None
    await _race_for_subject(pool, monkeypatch)
    await _refresh_and_scope(pool)
