"""Concurrent legacy Resource Governor policy writes against both native stores."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Resource_Governance.policy_admin import (
    AuthNZPolicyAdmin,
    PolicyVersionConflictError,
)


async def _check_concurrent_writes(
    pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, *, versioned: bool
) -> None:
    """Run policy and tenant writes from independent database clients."""
    peer_pool = DatabasePool(pool.settings)
    first = AuthNZPolicyAdmin(pool)
    second = AuthNZPolicyAdmin(peer_pool)
    policy_id = "tenant" if versioned else "admin.concurrent"
    payloads = [{"requests": {"rpm": 31}}, {"requests": {"rpm": 47}}]

    try:
        await first.initialize()
        await second.initialize()
        if versioned:
            await first.set_tenant_config({"enabled": True}, version=7)
        else:
            await first.upsert_policy(policy_id, {"requests": {"rpm": 5}})
        initial = await first.get_policy_record(policy_id)
        initial_version = 7 if versioned else 1
        assert initial is not None and initial["version"] == initial_version

        # Force both writers to observe the same old version if either uses
        # a separate read to calculate its increment. The writes still go to
        # the real database through independent pools.
        select_version = "SELECT version FROM rg_policies WHERE id = ?"
        versions_read = asyncio.Barrier(2)
        fetchone = DatabasePool.fetchone

        async def synchronize_reads(reader: DatabasePool, query: str, *args: Any) -> dict[str, Any] | None:
            row = await fetchone(reader, query, *args)
            if reader in (pool, peer_pool) and query == select_version and args == (policy_id,):
                await versions_read.wait()
            return row

        start = asyncio.Barrier(2)

        async def write(admin: AuthNZPolicyAdmin, payload: dict[str, Any]) -> None:
            await start.wait()
            if versioned:
                await admin.set_tenant_config(payload, version=initial_version)
            else:
                await admin.upsert_policy(policy_id, payload)

        with monkeypatch.context() as patch:
            if not versioned:
                patch.setattr(DatabasePool, "fetchone", synchronize_reads)
            outcomes = await asyncio.wait_for(
                asyncio.gather(write(first, payloads[0]), write(second, payloads[1]), return_exceptions=True),
                timeout=10,
            )

        final = await first.get_policy_record(policy_id)
        assert final is not None
        if versioned:
            assert outcomes.count(None) == 1
            winner = outcomes.index(None)
            conflict = outcomes[1 - winner]
            assert isinstance(conflict, PolicyVersionConflictError)
            assert (conflict.policy_id, conflict.expected, conflict.actual) == (policy_id, 7, 8)
            assert final["version"] == 8
            assert final["payload"] == payloads[winner]
            with pytest.raises(PolicyVersionConflictError):
                await second.delete_policy(policy_id, version=7)
            assert await first.delete_policy(policy_id, version=8) == 1
            assert await second.get_policy_record(policy_id) is None
        else:
            assert outcomes == [None, None]
            assert final["version"] == 3
            assert final["payload"] in payloads

            await first.upsert_policy("admin.legacy", payloads[0], version=-1)
            await second.upsert_policy("admin.legacy", payloads[1])
            legacy = await second.get_policy_record("admin.legacy")
            assert legacy is not None and legacy["version"] == 1
    finally:
        await peer_pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("versioned", [False, True], ids=["unversioned", "versioned-tenant"])
async def test_concurrent_policy_writes_sqlite(tmp_path, monkeypatch, versioned: bool) -> None:
    settings = get_settings().model_copy(update={"DATABASE_URL": f"sqlite:///{tmp_path / 'policy.db'}"})
    pool = DatabasePool(settings)
    try:
        await _check_concurrent_writes(pool, monkeypatch, versioned=versioned)
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("versioned", [False, True], ids=["unversioned", "versioned-tenant"])
async def test_concurrent_policy_writes_postgres(
    test_db_pool: DatabasePool, monkeypatch: pytest.MonkeyPatch, versioned: bool
) -> None:
    await _check_concurrent_writes(test_db_pool, monkeypatch, versioned=versioned)
