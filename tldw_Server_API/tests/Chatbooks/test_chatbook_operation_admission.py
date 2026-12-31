"""Admission invariants across real independent Chatbook database connections."""

import asyncio
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookJobLimits, ChatbookService
from tldw_Server_API.app.core.Chatbooks.exceptions import DispatchUnconfirmed, QuotaExceededError
from tldw_Server_API.app.core.DB_Management import chatbook_admission
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

PAGES = [{"evaluation_id": "one", "continuation_token": str(2)}]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def workers(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[ChatbookService]]:
    """Hold separate handles on the same owner's store."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    services = []
    backends = []
    try:
        for _ in range(3):
            if request.param == "postgres":
                backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
                backends.append(backend)
                db = CharactersRAGDB(":memory:", client_id="123", backend=backend)
            else:
                db = CharactersRAGDB(str(tmp_path / "owner.db"), client_id="123")
            service = ChatbookService("123", db)
            services.append(service)
            service._core_jobs = Mock()
            service._core_jobs.create_job.return_value = {"id": 1}
            service._core_jobs.get_job_or_archived_by_uuid.return_value = None
            monkeypatch.setattr(service, "_create_chatbook_sync_wrapper", AsyncMock(return_value=(True, "ok", None)))
            monkeypatch.setattr(service, "_import_chatbook_sync", Mock(return_value=(True, "ok", {})))
            (service.import_dir / "input.zip").touch()
        yield services
    finally:
        for service in services:
            service.db.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


def enable(monkeypatch: pytest.MonkeyPatch, **limits: int) -> None:
    """Select explicit profile limits without the test-mode bypass."""
    for key in ("CHATBOOKS_DISABLE_QUOTAS", "TEST_MODE", "TESTING", "PYTEST_CURRENT_TEST"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("USAGE_QUOTAS_ENABLED", "1")
    monkeypatch.setattr(ChatbookService, "_resolve_job_limits", AsyncMock(return_value=ChatbookJobLimits(**limits)))


@pytest.mark.asyncio
async def test_ten_sync_imports_use_the_configured_daily_budget(workers, monkeypatch):
    enable(monkeypatch, imports_per_day=10)
    for _ in range(10):
        assert (await workers[0].import_chatbook("input.zip"))[0]
    with pytest.raises(QuotaExceededError, match="Daily import"):
        await workers[1].import_chatbook("input.zip", async_mode=True)


@pytest.mark.asyncio
async def test_disabled_enforcement_still_counts_and_continuations_share_capacity(workers, monkeypatch):
    enable(monkeypatch, exports_per_day=1)
    monkeypatch.setenv("CHATBOOKS_DISABLE_QUOTAS", "1")
    assert (await workers[0].create_chatbook("first", "test", {}))[0]
    monkeypatch.delenv("CHATBOOKS_DISABLE_QUOTAS")
    with pytest.raises(QuotaExceededError, match="Daily export"):
        await workers[1].continue_chatbook_export("original", PAGES)


@pytest.mark.asyncio
async def test_terminal_history_deletion_cannot_restore_daily_capacity(workers, monkeypatch):
    enable(monkeypatch, exports_per_day=1)
    service = workers[0]
    ok, _, job_id = await service.create_chatbook("queued", "test", {}, async_mode=True)
    assert ok and service.cancel_export_job(job_id)
    assert service.delete_export_job(job_id)
    with pytest.raises(QuotaExceededError, match="Daily export"):
        await workers[1].create_chatbook("another", "test", {})


@pytest.mark.asyncio
async def test_two_live_exports_block_every_entry_point_until_cancellation(workers, monkeypatch):
    enable(monkeypatch, concurrent_jobs=2)
    entered = asyncio.Event()
    release = asyncio.Event()
    active = 0

    async def hold(*args, **kwargs):
        nonlocal active
        active += 1
        if active == 2:
            entered.set()
        await release.wait()
        return True, "ok", None

    for service in workers[:2]:
        monkeypatch.setattr(service, "_create_chatbook_sync_wrapper", hold)
    tasks = [asyncio.create_task(s.create_chatbook("held", "test", {})) for s in workers[:2]]
    third = workers[2]
    try:
        await asyncio.wait_for(entered.wait(), 5)
        for queued in (False, True):
            with pytest.raises(QuotaExceededError, match="concurrent"):
                await third.create_chatbook("blocked", "test", {}, async_mode=queued)
            with pytest.raises(QuotaExceededError, match="concurrent"):
                await third.import_chatbook("input.zip", async_mode=queued)
        with pytest.raises(QuotaExceededError, match="concurrent"):
            await third.continue_chatbook_export("original", PAGES)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        assert (await third.import_chatbook("input.zip", async_mode=True))[0]
        with pytest.raises(QuotaExceededError, match="concurrent"):
            await third.import_chatbook("input.zip")
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize(("limits", "expected"), [({"exports_per_day": 1}, 1), ({"concurrent_jobs": 2}, 2)])
def test_independent_connections_race_for_last_slots(workers, monkeypatch, limits, expected):
    enable(monkeypatch, **limits)
    barrier = Barrier(len(workers))

    def attempt(service):
        barrier.wait(timeout=10)
        try:
            return asyncio.run(service.create_chatbook("race", "test", {}, async_mode=True))[0]
        except QuotaExceededError:
            return False

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        assert sum(pool.map(attempt, workers)) == expected


@pytest.mark.asyncio
async def test_unpublished_job_refunds_daily_and_concurrent_capacity(workers, monkeypatch):
    enable(monkeypatch, imports_per_day=1, concurrent_jobs=1)
    workers[0]._core_jobs.create_job.return_value = None
    assert not (await workers[0].import_chatbook("input.zip", async_mode=True))[0]
    assert (await workers[1].import_chatbook("input.zip"))[0]


@pytest.mark.asyncio
async def test_continuation_uses_export_budget_until_next_utc_day(workers, monkeypatch):
    enable(monkeypatch, exports_per_day=1)
    service = workers[0]
    monkeypatch.setattr(service, "_continue_export", AsyncMock(return_value=(True, "ok", None)))
    assert not (await service.continue_chatbook_export("original", []))[0]
    assert (await service.continue_chatbook_export("original", PAGES))[0]
    with pytest.raises(QuotaExceededError, match="Daily export"):
        await workers[1].create_chatbook("next", "export", {})
    monkeypatch.setattr(chatbook_admission, "utc_day", lambda: "2099-01-01")
    assert (await workers[1].create_chatbook("next", "export", {}))[0]


@pytest.mark.asyncio
async def test_cancelled_import_keeps_slot_until_worker_has_stopped(workers, monkeypatch):
    enable(monkeypatch, concurrent_jobs=1)
    started = asyncio.Event()
    done = Event()
    loop = asyncio.get_running_loop()

    def import_data(*args):
        loop.call_soon_threadsafe(started.set)
        assert done.wait(timeout=10)
        return True, "ok", {}

    monkeypatch.setattr(workers[0], "_import_chatbook_sync", import_data)
    task = asyncio.create_task(workers[0].import_chatbook("input.zip"))
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0.025)
        assert not task.done()
        with pytest.raises(QuotaExceededError, match="concurrent"):
            await workers[1].create_chatbook("blocked", "test", {})
    finally:
        done.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()
    assert (await workers[1].create_chatbook("open", "test", {}))[0]


@pytest.mark.asyncio
async def test_renewal_and_expiry_after_interruption(workers, monkeypatch):
    enable(monkeypatch, concurrent_jobs=1)
    clock = Mock()
    monkeypatch.setattr(chatbook_admission, "time", clock)
    clock.time.return_value = 100
    db = workers[0].db
    with db.transaction():
        chatbook_admission.hold(db, "123", "original")
    clock.time.return_value = 200
    chatbook_admission.renew(db, "123", "original")
    clock.time.return_value = 230
    with pytest.raises(QuotaExceededError, match="concurrent"):
        await workers[1].create_chatbook("held", "test", {})
    clock.time.return_value = 321
    assert (await workers[2].create_chatbook("expired", "test", {}))[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("published", [False, True])
async def test_restart_reconciles_interrupted_dispatch_by_jobs_uuid(workers, monkeypatch, published):
    enable(monkeypatch, concurrent_jobs=1, exports_per_day=1)
    original = workers[0]
    clock = Mock()
    monkeypatch.setattr(chatbook_admission, "time", clock)
    clock.time.return_value = 100

    class Interrupted(BaseException):
        """Exit after local admission and before the queue acknowledgment."""

    original._core_jobs.create_job.side_effect = Interrupted
    with pytest.raises(Interrupted):
        await original.create_chatbook("queued", "test", {}, async_mode=True)
    dispatch = original._core_jobs.create_job.call_args.kwargs
    lookup = Mock(return_value=dispatch if published else None)
    monkeypatch.setattr("tldw_Server_API.app.core.Jobs.manager.JobManager.get_job_or_archived_by_uuid", lookup)
    clock.time.return_value = 221
    restarted = ChatbookService("123", workers[1].db)
    lookup.assert_called_once_with(str(dispatch["job_uuid"]), domain="chatbooks", owner_user_id="123")
    if published:
        with pytest.raises(QuotaExceededError, match="Daily export"):
            await workers[2].create_chatbook("still queued", "test", {})
    else:
        assert restarted.count_export_jobs(status="failed") == 1
        assert (await workers[2].create_chatbook("resubmit", "test", {}))[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["export", "import"])
async def test_jobs_commit_before_ack_error_is_not_refunded(workers, monkeypatch, operation):
    enable(monkeypatch, imports_per_day=1, exports_per_day=1)
    service = workers[0]
    jobs = service._core_jobs
    jobs.create_job.side_effect = TimeoutError("queue response lost")
    jobs.get_job_or_archived_by_uuid.side_effect = lambda *args, **kwargs: jobs.create_job.call_args.kwargs
    if operation == "export":
        ok, _, job_id = await service.create_chatbook("queued", "test", {}, async_mode=True)
        assert ok and service.get_export_job(job_id).status.value == "pending"
        with pytest.raises(QuotaExceededError, match="Daily export"):
            await workers[1].create_chatbook("duplicate", "test", {})
    else:
        ok, _, job_id = await service.import_chatbook("input.zip", async_mode=True)
        assert ok and service.get_import_job(job_id).status.value == "pending"
        with pytest.raises(QuotaExceededError, match="Daily import"):
            await workers[1].import_chatbook("input.zip")


@pytest.mark.asyncio
async def test_upgrade_seeds_once_and_survives_deletion(workers, monkeypatch):
    enable(monkeypatch, exports_per_day=1)
    service = workers[0]
    ok, _, job_id = await service.create_chatbook("old", "test", {}, async_mode=True)
    assert ok and service.cancel_export_job(job_id)
    # Simulate an upgrade from the job-history-only schema.
    service.db.execute_query("DROP TABLE chatbook_daily_usage", commit=True)
    upgraded = ChatbookService("123", workers[1].db)
    assert upgraded.delete_export_job(job_id)
    with pytest.raises(QuotaExceededError, match="Daily export"):
        await workers[2].create_chatbook("new", "test", {})


@pytest.mark.asyncio
async def test_unknown_publication_preserves_reservation_until_recovery(workers, monkeypatch):
    enable(monkeypatch, concurrent_jobs=1)
    jobs = workers[0]._core_jobs
    jobs.create_job.side_effect = TimeoutError("lost acknowledgment")
    jobs.get_job_or_archived_by_uuid.side_effect = TimeoutError("lookup unavailable")
    with pytest.raises(DispatchUnconfirmed) as pending:
        await workers[0].import_chatbook("input.zip", async_mode=True)
    assert pending.value.job_id == jobs.create_job.call_args.kwargs["payload"]["chatbooks_job_id"]
    with pytest.raises(QuotaExceededError, match="concurrent"):
        await workers[1].import_chatbook("input.zip")


@pytest.mark.asyncio
async def test_cleanup_error_does_not_mask_success(workers, monkeypatch):
    enable(monkeypatch, concurrent_jobs=2)
    monkeypatch.setattr(chatbook_admission, "acknowledge", Mock(side_effect=CharactersRAGDBError("busy")))
    monkeypatch.setattr(chatbook_admission, "release", Mock(side_effect=CharactersRAGDBError("busy")))
    assert (await workers[0].import_chatbook("input.zip", async_mode=True))[0]
    assert (await workers[0].create_chatbook("done", "test", {}))[0]
