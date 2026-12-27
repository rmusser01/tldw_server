"""Generated-file accounting at the actual SQLite and PostgreSQL service boundary."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import QuotaExceededError, StorageError
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Storage import generated_file_helpers
from tldw_Server_API.app.core.Storage.quota_enforcement import check_storage_quota
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
from tldw_Server_API.tests.UserProfile._storage_quota_helpers import new_quota_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
MIB = 1024 * 1024


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def accounting_pool(request, tmp_path, monkeypatch):
    """Use the AuthNZ PostgreSQL fixture or an isolated application SQLite database."""
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    if request.param == "postgres":
        return request.getfixturevalue("test_db_pool")
    return DatabasePool(Settings(AUTH_MODE="multi_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}"))


@pytest.fixture
async def ledger(accounting_pool, monkeypatch):
    """Run the real service with an independent profile and fresh shared pools."""
    pool = accounting_pool
    sqlite = pool.pool is None
    if sqlite:
        await pool.initialize()
    try:
        monkeypatch.setattr(database, "get_db_pool", AsyncMock(return_value=pool))
        service = StorageQuotaService(pool)
        user = await new_quota_user(pool)
        await service.set_user_quota(user, 100)
        scopes = await _scopes(service, "first")
        yield service, user, scopes
    finally:
        if sqlite:
            await pool.close()


async def _scopes(service, suffix):
    """Create two independent quota owners."""
    orgs = AuthnzOrgsTeamsRepo(service.db_pool)
    org = await orgs.create_organization(name=f"org-{suffix}")
    team = await orgs.create_team(org_id=org["id"], name=f"team-{suffix}")
    quotas = await service.get_storage_quotas_repo()
    await quotas.upsert_org_quota(org["id"], quota_mb=100)
    await quotas.upsert_team_quota(team["id"], quota_mb=100)
    return {"org_id": org["id"], "team_id": team["id"]}


async def _usage(service, user, scopes):
    """Read all three committed counters as exact byte counts."""
    quotas = await service.get_storage_quotas_repo()
    org = await quotas.get_org_quota(scopes["org_id"])
    team = await quotas.get_team_quota(scopes["team_id"])
    used = await service.db_pool.fetchval("SELECT storage_used_mb FROM users WHERE id=?", user)
    return tuple(value * MIB for value in (used, org["used_mb"], team["used_mb"]))


async def _register(service, user, scopes, name, size, *, check_quota=True):
    return await service.register_generated_file(
        user_id=user,
        filename=name,
        storage_path=name,
        file_category="image",
        source_feature="image_gen",
        file_size_bytes=size,
        check_quota=check_quota,
        **scopes,
    )


@pytest.mark.parametrize("method", ["update_usage", "update_org_usage", "update_team_usage"])
async def test_failed_charge_rolls_back_staged_image_and_retry_charges_once(ledger, method, monkeypatch):
    service, user, scopes = ledger
    monkeypatch.setattr(generated_file_helpers, "get_storage_service", AsyncMock(return_value=service))
    original = getattr(StorageQuotaService, method)
    data = b"staged-image"

    async def fail_after_write(self, *args, **kwargs):
        await original(self, *args, **kwargs)
        raise StorageError("injected accounting failure")

    async def save():
        return await generated_file_helpers.save_and_register_image(
            user_id=user, image_bytes=data, model_name="example", tags=["proof"], **scopes
        )

    with monkeypatch.context() as failure:
        failure.setattr(StorageQuotaService, method, fail_after_write)
        with pytest.raises(StorageError, match="injected accounting failure"):
            await save()
    root = DatabasePaths.get_user_outputs_dir(user)
    assert not list(root.rglob("*.png"))
    assert await _usage(service, user, scopes) == (0, 0, 0)
    count = "SELECT count(*) FROM generated_files WHERE user_id=?"
    assert await service.db_pool.fetchval(count, user) == 0

    record = await save()
    assert (root / record["storage_path"]).read_bytes() == data
    assert record["tags"] == ["proof", "model:example"]
    assert await _usage(service, user, scopes) == (len(data),) * 3
    assert await service.db_pool.fetchval(count, user) == 1


@pytest.mark.parametrize("level", ["user", "org", "team"])
async def test_separate_registrations_cannot_share_the_last_allocation(ledger, level):
    service, user, scopes = ledger
    pool = service.db_pool
    competitor = user if level == "user" else await new_quota_user(pool)
    if level != "user":
        # Keep the user limit from masking the shared-pool decision when this user wins.
        await service.set_user_quota(user, 200)
        await service.set_user_quota(competitor, 200)
    shared = {} if level == "user" else {f"{level}_id": scopes[f"{level}_id"]}
    await _register(service, user, shared, "initial", 99 * MIB)
    ready = asyncio.Barrier(2)

    contenders = [StorageQuotaService(pool), StorageQuotaService(pool)]

    async def compete(contender, owner, name):
        allowed, _ = await contender.check_combined_quota(owner, MIB, **shared)
        assert allowed
        await ready.wait()
        return await _register(contender, owner, shared, name, MIB)

    results = await asyncio.wait_for(
        asyncio.gather(
            compete(contenders[0], user, "a"), compete(contenders[1], competitor, "b"), return_exceptions=True
        ),
        timeout=15,
    )
    assert sum(isinstance(item, QuotaExceededError) for item in results) == 1, results
    assert sum(isinstance(item, dict) for item in results) == 1, results
    for contender, owner in zip(contenders, (user, competitor), strict=True):
        allowed, info = await contender.check_combined_quota(owner, 1, **shared)
        assert not allowed and info["blocking_level"] == level
    count = "SELECT count(*) FROM generated_files WHERE user_id IN (?, ?)"
    assert await pool.fetchval(count, user, competitor) == 2
    usage = await _usage(service, user, scopes)
    assert usage[{"user": 0, "org": 1, "team": 2}[level]] == 100 * MIB


async def test_unchecked_and_unlimited_writes_still_account(ledger, monkeypatch):
    service, user, scopes = ledger
    await _register(service, user, scopes, "unchecked", 101 * MIB, check_quota=False)
    assert await _usage(service, user, scopes) == (101 * MIB,) * 3
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "0")
    await _register(service, user, scopes, "disabled", MIB)
    assert await _usage(service, user, scopes) == (102 * MIB,) * 3
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    await service.set_user_quota(user, None)
    await _register(service, user, {}, "unlimited", MIB)
    assert await _usage(service, user, scopes) == (103 * MIB, 102 * MIB, 102 * MIB)


async def test_stale_bulk_selection_debits_only_changed_owners_in_batches(ledger, monkeypatch):
    service, user, scopes = ledger
    other = await _scopes(service, "other")
    await _register(service, user, scopes, "keep", 11)
    first = await _register(service, user, scopes, "already-deleted", 3)
    second = await _register(service, user, other, "remaining", 7)
    third = await _register(service, user, other, "also-remaining", 5)
    assert await StorageQuotaService(service.db_pool).unregister_generated_file(first["id"])
    single_reads = []
    original = AuthnzGeneratedFilesRepo.get_file_by_id

    async def single_read(self, file_id):
        single_reads.append(file_id)
        return await original(self, file_id)

    monkeypatch.setattr(AuthnzGeneratedFilesRepo, "get_file_by_id", single_read)
    selected = [first, second, second, third]
    assert await service.unregister_generated_files(selected) == 2
    assert await service.unregister_generated_files(selected) == 0
    assert await service.unregister_generated_files([]) == 0
    assert await _usage(service, user, scopes) == (11, 11, 11)
    assert await _usage(service, user, other) == (11, 0, 0)
    assert not single_reads


async def test_combined_admission_reads_each_scope_once(ledger, monkeypatch):
    service, user, scopes = ledger
    quotas = await service.get_storage_quotas_repo()
    await quotas.update_team_used_mb(scopes["team_id"], 90)
    await quotas.update_org_used_mb(scopes["org_id"], 100)
    queries = []
    acquire = service.db_pool.acquire

    @asynccontextmanager
    async def track_reads(*args, **kwargs):
        async with acquire(*args, **kwargs) as conn:

            class TracedConnection:
                def __getattr__(self, name):
                    method = getattr(conn, name)
                    if name not in ("execute", "fetchrow"):
                        return method

                    async def run(sql, *params, **options):
                        if "FROM storage_quotas WHERE" in sql:
                            queries.append(sql)
                        return await method(sql, *params, **options)

                    return run

            yield TracedConnection()

    monkeypatch.setattr(service.db_pool, "acquire", track_reads)
    allowed, info = await service.check_combined_quota(user, 10 * MIB, **scopes)
    assert not allowed and info["blocking_level"] == "org"
    assert info["team"]["remaining_mb"] == 10
    assert info["team"]["reason"] == "Warning: Approaching storage limit (soft limit reached)"
    assert info["org"]["remaining_mb"] == 0
    assert info["org"]["reason"] == "Insufficient storage quota. Need 10.00 MB, only 0.00 MB available"
    assert len(queries) == 2


async def test_repository_and_upload_preserve_allocation_reasons(ledger):
    """Both callers admit exact fits and retain distinct hard-limit precedence."""
    service, user, scopes = ledger
    quotas = await service.get_storage_quotas_repo()
    team = scopes["team_id"]
    await quotas.upsert_team_quota(team, quota_mb=100, hard_limit_pct=95)

    async def check(size, allowed, reason, *, upload_reason=None, team_id=team):
        assert await quotas.can_allocate(size, team_id=team_id) == (allowed, reason)
        upload = await check_storage_quota(user, size, service.db_pool, team_id=team_id)
        assert (upload["allowed"], upload["reason"]) == (allowed, upload_reason or reason)

    unmetered = await AuthnzOrgsTeamsRepo(service.db_pool).create_team(org_id=scopes["org_id"], name="unmetered")
    await check(100 * MIB, True, "No quota limit set", team_id=unmetered["id"])
    await check(100 * MIB, True, "Quota check passed")
    await quotas.update_team_used_mb(team, 90)
    await check(10 * MIB, True, "Warning: Approaching storage limit (soft limit reached)")
    await quotas.update_team_used_mb(team, 95)
    hard = "Storage quota exceeded (at hard limit)"
    await check(5 * MIB, False, hard)
    await check(6 * MIB, False, "Insufficient storage quota. Need 6.00 MB, only 5.00 MB available", upload_reason=hard)
