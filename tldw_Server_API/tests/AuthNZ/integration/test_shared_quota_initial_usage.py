"""Verify first shared storage quotas against the normal AuthNZ runtime on both databases."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env


async def exercise_shared_quota() -> dict[str, object]:
    """Configure the first quota while a generated file is waiting to commit."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.repos.storage_quotas_repo import AuthnzStorageQuotasRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

    mib = 1024 * 1024
    try:
        await setup_database()
        await bootstrap_single_user_profile()
        pool = await get_db_pool()
        owner = get_settings().SINGLE_USER_FIXED_ID
        service = StorageQuotaService(pool)
        await service.initialize()
        quotas = AuthnzStorageQuotasRepo(pool)
        await pool.execute("INSERT INTO organizations (id, name) VALUES (?, ?)", 51, "quota-org")
        await pool.execute("INSERT INTO teams (id, org_id, name) VALUES (?, ?, ?)", 52, 51, "quota-team")

        async def save(name: str, size: int) -> dict:
            return await service.register_generated_file(
                user_id=owner,
                org_id=51,
                team_id=52,
                filename=name,
                storage_path=name,
                file_size_bytes=size * mib,
                file_category="image",
                source_feature="quota-test",
                check_quota=False,
            )

        async def set_limits(limit: int) -> None:
            await service.set_org_quota(51, quota_mb=limit)
            await service.set_team_quota(52, quota_mb=limit)

        async def used() -> list[float]:
            return [
                (await quotas.check_quota_status(org_id=51))["used_mb"],
                (await quotas.check_quota_status(team_id=52))["used_mb"],
            ]

        kept = await save("first", 2)
        deleted = await save("deleted", 8)
        await service.unregister_generated_file(deleted["id"])
        admitted = asyncio.Event()
        release = asyncio.Event()
        original = StorageQuotaService._register_and_account_generated_file

        async def hold_before_commit(self, *args, **kwargs):
            result = await original(self, *args, **kwargs)
            admitted.set()
            await release.wait()
            return result

        with patch.object(StorageQuotaService, "_register_and_account_generated_file", hold_before_commit):
            pending = asyncio.create_task(save("concurrent", 1))
            try:
                await asyncio.wait_for(admitted.wait(), 10)
                setting = asyncio.create_task(set_limits(100))
                await asyncio.wait({setting}, timeout=0.15)
            finally:
                release.set()
            last, _ = await asyncio.gather(pending, setting)
        initial = await used()
        allowed = [
            (await quotas.can_allocate(98 * mib, org_id=51))[0],
            (await quotas.can_allocate(98 * mib, team_id=52))[0],
        ]
        await set_limits(200)
        updated = await used()
        await service.unregister_generated_file(kept["id"])
        after_delete = await used()
        await service.unregister_generated_file(last["id"])
        empty = await used()
        legacy = await save("legacy-undercount", 1)
        # Quotas created by older releases can start below their recorded files.
        await quotas.update_org_used_mb(51, 0)
        await quotas.update_team_used_mb(52, 0)
        await service.unregister_generated_file(legacy["id"])
        return {
            "initial": initial,
            "allowed": allowed,
            "updated": updated,
            "after_delete": after_delete,
            "empty": empty,
            "after_legacy_delete": await used(),
        }
    finally:
        await reset_db_pool()


@pytest.fixture(params=["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def run_quota_case(request, tmp_path):
    """Use a private app configuration and a fixture-owned database."""
    backend = request.param
    url = (
        str(request.getfixturevalue("pg_temp_db")["dsn"])
        if backend == "postgresql"
        else f"sqlite:///{tmp_path}/users.db"
    )
    env = _runtime_env(tmp_path, url, backend=backend)
    env["USAGE_QUOTAS_ENABLED"] = "1"
    env["SINGLE_USER_FIXED_ID"] = "1036"

    def run(case):
        return _run_runtime(
            tmp_path,
            env,
            f"""
import asyncio, json
from tldw_Server_API.tests.AuthNZ.integration.test_shared_quota_initial_usage import {case.__name__}
print("RUNTIME_RESULT=" + json.dumps(asyncio.run({case.__name__}())))
""",
        )

    return run


def test_first_shared_quota_seeds_existing_and_in_flight_files(run_quota_case):
    """An organization and its team charge each live byte exactly once."""
    result = run_quota_case(exercise_shared_quota)
    assert result == {  # nosec B101
        "initial": [3, 3],
        "allowed": [False, False],
        "updated": [3, 3],
        "after_delete": [1, 1],
        "empty": [0, 0],
        "after_legacy_delete": [0, 0],
    }


async def exercise_user_quota() -> dict[str, object]:
    """Exercise both admin routes when an unrelated organization shares the user's ID."""
    from types import SimpleNamespace

    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps import shutdown_all_audit_services
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
    from tldw_Server_API.app.api.v1.endpoints import storage_admin_quotas
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_storage_quotas
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
    from tldw_Server_API.app.core.AuthNZ.orgs_teams import add_org_member
    from tldw_Server_API.app.core.AuthNZ.repos.storage_quotas_repo import AuthnzStorageQuotasRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService

    try:
        await setup_database()
        await bootstrap_single_user_profile()
        pool = await get_db_pool()
        user = get_settings().SINGLE_USER_FIXED_ID
        await StorageQuotaService(pool).update_usage(user, 8 * 1024 * 1024, operation="add")
        quotas = AuthnzStorageQuotasRepo(pool)
        for org_id, name, quota in [(user, "coincident", 200), (51, "membership", 500)]:
            await pool.execute(
                "INSERT INTO organizations (id, name) VALUES (?, ?) ON CONFLICT (id) DO NOTHING", org_id, name
            )
            await quotas.upsert_org_quota(org_id, quota_mb=quota)
        await add_org_member(
            org_id=51,
            user_id=user,
            context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
        )
        principal = SimpleNamespace(user_id=get_settings().SINGLE_USER_FIXED_ID, roles=["admin"], permissions=[])
        app = FastAPI()
        app.include_router(admin_storage_quotas.router, prefix="/admin")
        app.include_router(storage_admin_quotas.router, prefix="/storage")
        app.dependency_overrides[get_auth_principal] = lambda: principal
        outcomes = []
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            for prefix in ("/admin/storage-quotas/users", "/storage/admin/quotas/user"):
                target = f"{prefix}/{user}"
                saved = await client.put(target, json={"quota_mb": 10})
                current = (await client.get(f"/admin/storage-quotas/users/{user}")).json()
                negative = await client.put(target, json={"quota_mb": -1})
                missing = await client.put(f"{prefix}/987654321", json={"quota_mb": 5})
                outcomes.append(
                    [
                        saved.status_code,
                        current["quota_mb"],
                        current["at_soft_limit"],
                        negative.status_code,
                        missing.status_code,
                    ]
                )
        memberships = await pool.fetchall("SELECT org_id FROM org_members WHERE user_id = ?", user)
        return {
            "responses": outcomes,
            "orgs": [(await quotas.get_org_quota(i))["quota_mb"] for i in (user, 51)],
            "member_of_other": 51 in {r["org_id"] for r in memberships},
            "member_of_collision": user in {r["org_id"] for r in memberships},
        }
    finally:
        await shutdown_all_audit_services()
        await reset_db_pool()


def test_user_quota_writes_do_not_change_either_organization(run_quota_case):
    """Both admin URL families preserve organization limits and the user's threshold."""
    result = run_quota_case(exercise_user_quota)
    assert result == {  # nosec B101
        "responses": [[200, 10, True, 422, 404]] * 2,
        "orgs": [200, 500],
        "member_of_other": True,
        "member_of_collision": False,
    }
