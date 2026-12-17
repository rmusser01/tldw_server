"""Media polling must leave the loop free and retain ownership of late claims."""

import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("heavy", [False, True], ids=["regular", "heavy"])
@pytest.mark.parametrize("shutdown", ["idle", "stop", "cancel"])
async def test_media_poll_during_shutdown(monkeypatch, heavy: bool, shutdown: str) -> None:
    """Stop or cancel while the database is busy, before the poll can return."""
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    stopped = asyncio.Event()
    resume = threading.Event()
    manager = Mock(spec=worker.JobManager)
    manager.should_enforce_leases.return_value = True
    manager.get_job.return_value = {"status": "processing"}
    handler = AsyncMock(return_value={})
    observations = []
    init_threads = []

    def create_manager():
        init_threads.append(threading.get_ident())
        return manager

    def acquire(**kwargs):
        observations.append(
            (
                threading.get_ident(),
                worker.JobManager._RLS_IS_ADMIN.get(),
                worker.JobManager._RLS_DOMAIN_ALLOWLIST.get(),
                worker.JobManager._RLS_OWNER_USER_ID.get(),
            )
        )
        loop.call_soon_threadsafe(entered.set)
        # Fail directly on the old synchronous path without deadlocking pytest.
        if threading.get_ident() == loop_thread:
            return None
        if not resume.wait(timeout=5):
            raise AssertionError("Event loop did not resume the pending claim")
        if shutdown != "idle":
            return {"id": 27, "lease_id": "original-lease"}
        return None

    class ObservedSDK(worker.WorkerSDK):
        def stop(self) -> None:
            super().stop()
            stopped.set()

    manager.acquire_next_job.side_effect = acquire
    monkeypatch.setattr(worker, "_jobs_manager", create_manager)
    monkeypatch.setattr(worker, "_handle_job", handler)
    monkeypatch.setattr(worker, "WorkerSDK", ObservedSDK)
    monkeypatch.setenv("MEDIA_INGEST_HEAVY_JOBS_CONCURRENCY", "1")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_HEAVY_QUEUE", "low")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "default")
    run = worker.run_media_ingest_heavy_jobs_worker if heavy else worker.run_media_ingest_jobs_worker
    stop = asyncio.Event()
    task = asyncio.create_task(run(stop))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        [(poll_thread, admin, domain, owner)] = observations
        assert poll_thread != loop_thread  # nosec B101 # pytest scheduling check
        assert loop_thread not in init_threads  # nosec B101 # pytest scheduling check
        assert (admin, domain, owner) == (True, "media_ingest", None)  # nosec B101 # pytest scope check
        if shutdown == "cancel":
            task.cancel()
            await asyncio.sleep(0)
        else:
            stop.set()
            await asyncio.wait_for(stopped.wait(), timeout=5)
        assert not task.done()  # nosec B101 # pending claims stay owned
    finally:
        stop.set()
        resume.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    if shutdown == "cancel":
        assert task.cancelled()  # nosec B101 # cancellation propagates
    else:
        task.result()
    manager.acquire_next_job.assert_called_once()
    claim = manager.acquire_next_job.call_args.kwargs
    assert claim["queue"] == ("low" if heavy else "default")  # nosec B101 # queue routing
    if shutdown == "stop":
        # A cooperative stop finishes the current claim and prevents another.
        handler.assert_awaited_once()
        manager.complete_job.assert_called_once()
    else:
        handler.assert_not_awaited()
    if shutdown == "cancel":
        manager.release_job.assert_called_once_with(
            27,
            worker_id=claim["worker_id"],
            lease_id="original-lease",
            reason="worker_shutdown",
            enforce=True,
        )
    else:
        manager.release_job.assert_not_called()
