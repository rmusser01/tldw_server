"""No network: saturate only the native awaitable below actual command reads."""

import asyncio
from contextlib import AsyncExitStack

import asyncpg
import pytest

from tldw_Server_API.app.core.UserProfiles import response_mappers
from tldw_Server_API.app.core.UserProfiles.pipeline.composition import compose_profile_pipeline
from tldw_Server_API.app.core.UserProfiles.pipeline.error_mapping import ProfileFailureCode, ProfileOutcome
from tldw_Server_API.tests.UserProfile import _stage2_executor_helpers as helpers
from tldw_Server_API.tests.UserProfile.test_stage2_command_service import command

stage2_storage = helpers.stage2_storage
pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


class NativeSlots:
    """Model asyncpg's awaitable acquire, including native timeout and cleanup."""

    def __init__(self, *, failure=None):
        self.slots = asyncio.Semaphore(2)
        self.entered = asyncio.Event()
        self.timeouts = []
        self.waiters = set()
        self.held = set()
        self.failure = failure

    async def acquire(self, *, timeout=None):
        self.timeouts.append(timeout)
        task = asyncio.current_task()
        self.waiters.add(task)
        self.entered.set()
        try:
            if self.failure is not None:
                raise self.failure
            if timeout is None:
                await self.slots.acquire()
            else:
                await asyncio.wait_for(self.slots.acquire(), timeout)
            conn = object()
            self.held.add(conn)
            return conn
        finally:
            self.waiters.remove(task)

    async def release(self, conn, *, timeout=None):
        self.held.remove(conn)
        self.slots.release()


def acquisition_command(ids, form):
    if form == "org-role":
        return command(ids, (("memberships.orgs.role", {"org_id": ids[2], "role": "admin"}),))
    if form == "team-role":
        return command(ids, (("memberships.teams.role", {"team_id": ids[3], "role": "admin"}),))
    if form == "team-member":
        return command(ids, (("memberships.teams.member", {"team_id": ids[3], "action": "add"}),))
    return command(
        ids,
        dry_run=form in {"dry-run", "expected-dry-run"},
        expected_version=helpers.TIME if form.startswith("expected") else None,
    )


@pytest.mark.parametrize(
    "form", ["expected-apply", "expected-dry-run", "dry-run", "org-role", "team-role", "team-member"]
)
@pytest.mark.parametrize("failure", ["deadline", "exhausted", "cancel"])
async def test_all_slots_exhausted_pretransaction_reads_are_bounded_and_drained(
    stage2_storage, monkeypatch, form, failure
):
    pool, ids = stage2_storage
    monkeypatch.setenv("AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS", "0.02")
    monkeypatch.setenv("AUTHNZ_SQLITE_LOCK_RETRY_AFTER_SECONDS", "86401")
    root = compose_profile_pipeline(pool)
    await root.verify_ready()
    native = NativeSlots()
    baseline_tasks = asyncio.all_tasks()
    # Only the native driver is substituted, after real schema/readiness setup.
    with monkeypatch.context() as patch:
        patch.setattr(pool, "pool", native)
        async with AsyncExitStack() as held:
            for _ in range(2):
                await held.enter_async_context(pool.acquire())
            native.timeouts.clear()
            native.entered.clear()
            if failure == "exhausted":
                native.failure = asyncpg.TooManyConnectionsError("private native detail")
            task = asyncio.create_task(root.service.apply(acquisition_command(ids, form)))
            try:
                await asyncio.wait_for(native.entered.wait(), 1)
                if failure == "cancel":
                    task.cancel("caller cancellation")
                    with pytest.raises(asyncio.CancelledError, match="caller cancellation"):
                        await task
                else:
                    done, _ = await asyncio.wait((task,), timeout=0.2)
                    assert task in done, "Command read waited beyond its native acquisition budget"
                    result = await task
                    assert result.outcome is ProfileOutcome.DATABASE_BUSY
                    assert result.failure_code is ProfileFailureCode.DATABASE_BUSY
                    assert result.retry_after_seconds == 86401 and result.applied_keys == ()
                    for mapper in (
                        response_mappers.map_v1_self_update,
                        response_mappers.map_v2_self_update,
                        response_mappers.map_admin_single_update,
                        response_mappers.map_deprecated_email_update,
                    ):
                        mapped = mapper(result)
                        assert mapped.status_code == 503
                        assert mapped.detail == "Authentication database is busy. Please retry shortly."
                        assert mapped.retry_after_seconds == 86401
                    assert "private native detail" not in repr(result)
                assert native.timeouts == [0.02]
                assert not native.waiters and len(native.held) == 2
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert not native.held and native.slots._value == 2 and not native.waiters
    assert not (asyncio.all_tasks() - baseline_tasks)


@pytest.mark.parametrize("budget", [None, "1.25"])
@pytest.mark.parametrize("form", ["expected-apply", "dry-run", "org-role", "team-role", "team-member"])
async def test_pretransaction_reads_use_normal_resolved_budget(stage2_storage, monkeypatch, budget, form):
    pool, ids = stage2_storage
    monkeypatch.delenv("AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS", raising=False)
    if budget is not None:
        monkeypatch.setenv("AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS", budget)
    root = compose_profile_pipeline(pool)
    await root.verify_ready()
    native = NativeSlots(failure=TimeoutError("private native detail"))
    # The composed command keeps its resolved policy, not later environment drift.
    monkeypatch.setenv("AUTHNZ_DB_POOL_ACQUIRE_TIMEOUT_SECONDS", "9")
    with monkeypatch.context() as patch:
        patch.setattr(pool, "pool", native)
        result = await root.service.apply(acquisition_command(ids, form))
    assert result.outcome is ProfileOutcome.DATABASE_BUSY
    assert native.timeouts == [5.0 if budget is None else 1.25]
    assert not native.waiters and not native.held


async def test_command_membership_reads_and_supplied_version_reads_never_take_a_second_slot(
    stage2_storage, monkeypatch
):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
    from tldw_Server_API.app.core.AuthNZ.transaction_policy import AuthnzTransactionPolicy
    from tldw_Server_API.app.core.UserProfiles.storage_reads import CommandMembershipReader
    from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway

    pool, ids = stage2_storage
    repo = AuthnzOrgsTeamsRepo(pool)
    policy = AuthnzTransactionPolicy(db_pool_acquire_timeout_seconds=1.25)
    reader = CommandMembershipReader(repo, policy=policy)
    gateway = ProfileVersionGateway(pool, policy=policy)
    original = pool.acquire
    timeouts = []

    @asynccontextmanager
    async def acquire(**kwargs):
        timeouts.append(kwargs)
        async with original(**kwargs) as conn:
            yield conn

    monkeypatch.setattr(pool, "acquire", acquire)
    assert (await reader.list_org_memberships_for_user(ids[1]))[0]["org_id"] == ids[2]
    assert any(row["team_id"] == ids[3] for row in await reader.list_memberships_for_user(ids[1]))
    assert await reader.get_team_parent_organization_id(ids[3]) == ids[2]
    before = await gateway.read(ids[1])
    assert timeouts == [{"timeout": 1.25}] * 4
    async with pool.transaction() as conn:
        monkeypatch.setattr(pool, "acquire", lambda **kwargs: pytest.fail("Second pool slot acquired"))
        assert await gateway.read_in_transaction(conn, ids[1], lock_user=True) == before
        assert (await repo.list_org_memberships_for_user(ids[1], conn=conn))[0]["org_id"] == ids[2]
        assert any(row["team_id"] == ids[3] for row in await repo.list_memberships_for_user(ids[1], conn=conn))
        assert await repo.get_team_parent_organization_id(ids[3], conn=conn) == ids[2]


async def test_read_body_timeout_is_not_acquisition_busy_and_is_never_retried(stage2_storage, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.profile_version import ProfileVersionReadFailed
    from tldw_Server_API.app.core.AuthNZ.transaction_policy import AuthnzTransactionPolicy
    from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway

    pool, _ = stage2_storage
    native = NativeSlots()
    original_acquire = native.acquire
    reads = []

    class Connection:
        async def fetch(self, *args):
            reads.append(args)
            raise TimeoutError("private statement failure")

    async def acquire(**kwargs):
        token = await original_acquire(**kwargs)
        native.held.remove(token)
        conn = Connection()
        native.held.add(conn)
        return conn

    monkeypatch.setattr(native, "acquire", acquire)
    with monkeypatch.context() as patch:
        patch.setattr(pool, "pool", native)
        gateway = ProfileVersionGateway(pool, policy=AuthnzTransactionPolicy())
        with pytest.raises(ProfileVersionReadFailed):
            await gateway.read(42)
    assert len(reads) == 1 and native.timeouts == [5.0]
    assert not native.held and not native.waiters and native.slots._value == 2
