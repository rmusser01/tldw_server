"""Shutdown must drain local live claims within the configured grace period."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services.lifecycle_worker_engine import LifecycleWorkerEngine
from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext, WorkerSpec
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase
from tldw_Server_API.app.services.shutdown_job_poller_handoff import shutdown_job_poller_handoff
from tldw_Server_API.app.services.shutdown_owned_job_pollers import quiesce_owned_job_pollers_for_shutdown


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    """Use the same queue for local and peer claims."""
    monkeypatch.setattr(JobManager, "_ACQUIRE_GATE_ENABLED", False)
    monkeypatch.setenv("JOBS_SHUTDOWN_WAIT_FOR_LEASES_SEC", "1")
    if request.param == "postgres":
        monkeypatch.setenv("JOBS_DB_URL", request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    return JobManager()


def _claim(manager: JobManager, worker_id: str) -> dict[str, Any]:
    """Claim a live job on a shared queue."""
    manager.create_job(domain="drain", queue="default", job_type="test", payload={}, owner_user_id="u")
    row = manager.acquire_next_job(domain="drain", queue="default", worker_id=worker_id, lease_seconds=90)
    assert row is not None
    return row


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["idle", "expired", "replaced", "live", "completed", "cancelled-task"])
async def test_pollers_drain_only_their_own_live_claims(
    manager: JobManager, state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A peer with the same worker ID must never consume this poller's budget."""
    app = FastAPI()
    engine = LifecycleWorkerEngine()
    context = WorkerLifecycleContext(app, {}, True, lambda *_: True, None, (), ())
    ready = asyncio.Event()
    own: list[dict[str, Any]] = []
    events: list[str] = []
    await asyncio.to_thread(_claim, manager, "shared-name")

    async def poller(_ctx: WorkerLifecycleContext, stop: asyncio.Event) -> None:
        if state != "idle":
            own.append(await asyncio.to_thread(_claim, manager, "shared-name"))
        ready.set()
        await stop.wait()
        events.append("stop")

    spec = WorkerSpec("poller", "poller-task", "jobs", ShutdownPhase.JOB_POLLER_QUIESCE, factory=poller)
    session = await engine.start(context, [spec])
    try:
        await asyncio.wait_for(ready.wait(), 5)
        if state == "cancelled-task":
            task = session.handles_by_name["poller"].task
            assert task is not None
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        if state in ("expired", "replaced"):
            with closing(manager._connect()) as conn:
                if manager.backend == "postgres":
                    conn.execute(
                        "UPDATE jobs SET leased_until = NOW() - interval '1 minute' WHERE id=%s", (own[0]["id"],)
                    )
                else:
                    conn.execute(
                        "UPDATE jobs SET leased_until = DATETIME('now','-1 minute') WHERE id=?", (own[0]["id"],)
                    )
                conn.commit()
            if state == "replaced":
                reclaimed = manager.acquire_next_job(
                    domain="drain", queue="default", worker_id="shared-name", lease_seconds=90
                )
                assert reclaimed and reclaimed["id"] == own[0]["id"]
                assert reclaimed["lease_id"] != own[0]["lease_id"]

        JobManager.set_acquire_gate(True)
        events.append("gate")
        loop_thread = threading.get_ident()
        reads: list[int] = []
        original = JobManager._connect

        def counted_connect(self: JobManager) -> Any:
            reads.append(threading.get_ident())
            return original(self)

        monkeypatch.setattr(JobManager, "_connect", counted_connect)
        elapsed = 0.0

        async def sleep(seconds: float) -> None:
            nonlocal elapsed
            assert JobManager._ACQUIRE_GATE_ENABLED
            assert not session.handles_by_name["poller"].stop_event.is_set()
            events.append("sleep")
            elapsed += seconds
            if state == "completed" and len(events) == 2:
                with monkeypatch.context() as patch:
                    patch.setattr(JobManager, "_connect", original)
                    manager.complete_job(own[0]["id"], result={}, worker_id="shared-name", lease_id=own[0]["lease_id"])

        async def quiesce(*args: Any, **kwargs: Any) -> None:
            await quiesce_owned_job_pollers_for_shutdown(
                *args, **kwargs, monotonic=lambda: elapsed, asyncio_module=SimpleNamespace(sleep=sleep)
            )

        await shutdown_job_poller_handoff(
            app=app,
            worker_lifecycle_session=session,
            lifecycle_worker_engine=engine,
            quiesce_owned_job_pollers_for_shutdown=quiesce,
            startup_guard_exceptions=(ValueError,),
            import_exceptions=(ImportError,),
        )
        expected = {"live": 2, "completed": 1}.get(state, 0)
        if state == "cancelled-task":
            assert events == ["gate"]
        else:
            assert events == ["gate", *(["sleep"] * expected), "stop"]
        assert elapsed == expected * 0.5
        assert app.state._tldw_shutdown_timing_segments[0]["initial_active"] == int(expected > 0)
        assert len(reads) == (0 if state in ("idle", "cancelled-task") else 2 if expected else 1)
        assert loop_thread not in reads
    finally:
        await engine.stop_phase(session, ShutdownPhase.JOB_POLLER_QUIESCE)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_first_slow_lease_read_is_inside_deadline() -> None:
    """The stop signal can release a blocked database read even before its first result."""
    stop = threading.Event()
    reads = []
    done = threading.Event()

    def blocked_read() -> int:
        reads.append(stop.wait(1))
        done.set()
        return 0

    async def finish(_app: FastAPI, _handles: list[Any]) -> None:
        stop.set()

    app = FastAPI()
    await quiesce_owned_job_pollers_for_shutdown(
        app,
        [SimpleNamespace()],
        wait_for_leases_sec=0.1,
        count_active_processing=blocked_read,
        stop_registered_job_pollers=finish,
    )
    assert await asyncio.to_thread(done.wait, 1)
    assert reads == [True]
    segment = app.state._tldw_shutdown_timing_segments[0]
    assert segment["skipped"] is False
    assert segment["initial_active"] is None
    assert segment["duration_ms"] >= 90


@pytest.mark.integration
def test_aggregate_claims_use_the_acquisition_scope_once(manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parallel workers on one store with the same scope share a read."""
    from tldw_Server_API.app.core.Jobs.poller_claims import (
        PollerClaims,
        count_live_poller_claims,
        current_poller_claims,
    )

    poller = PollerClaims()
    token = current_poller_claims.set(poller)
    try:
        with manager.scoped_rls_context(is_admin=True, domain_allowlist="drain", owner_user_id=None):
            _claim(manager, "pool-1")
            _claim(manager, "pool-2")
    finally:
        current_poller_claims.reset(token)
    reads = []
    connect = manager._connect

    def observe_scope() -> Any:
        reads.append(JobManager._RLS_DOMAIN_ALLOWLIST.get())
        return connect()

    monkeypatch.setattr(manager, "_connect", observe_scope)
    with manager.scoped_rls_context(is_admin=False, domain_allowlist=None, owner_user_id=None):
        assert count_live_poller_claims([poller]) == 2
        assert reads == ["drain" if manager.backend == "postgres" else None]
        assert JobManager._RLS_DOMAIN_ALLOWLIST.get() is None


@pytest.mark.integration
def test_acquisition_gate_closing_during_queue_maintenance_prevents_claim(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the initial gate check, a queued job must still survive a drain transition."""
    from tldw_Server_API.app.core.Jobs.poller_claims import (
        PollerClaims,
        count_live_poller_claims,
        current_poller_claims,
    )

    poller = PollerClaims()
    saved = manager._get_queue_flags
    manager.create_job(domain="drain", queue="default", job_type="test", payload={}, owner_user_id="u")

    def close_gate(*args: Any, **kwargs: Any) -> Any:
        JobManager.set_acquire_gate(True)
        return saved(*args, **kwargs)

    monkeypatch.setattr(manager, "_get_queue_flags", close_gate)
    token = current_poller_claims.set(poller)
    try:
        assert manager.acquire_next_job(domain="drain", queue="default", worker_id="pool", lease_seconds=60) is None
    finally:
        current_poller_claims.reset(token)
    assert count_live_poller_claims([poller]) == 0
    assert manager.count_active_processing(domain="drain") == 0


@pytest.mark.unit
def test_outstanding_claim_is_retired_when_the_attempt_finds_no_job() -> None:
    """A claim already inside the transaction counts until its outcome is known."""
    from tldw_Server_API.app.core.Jobs.poller_claims import PollerClaims, count_live_poller_claims

    poller = PollerClaims()
    poller.begin()
    assert count_live_poller_claims([poller]) == 1
    poller.finish(JobManager.__new__(JobManager), "idle", None)
    assert count_live_poller_claims([poller]) == 0


@pytest.mark.integration
def test_release_reacquisition_and_final_cancellation_follow_the_exact_claim(manager: JobManager) -> None:
    """Equal worker IDs in separate pollers cannot transfer ownership across retries."""
    from tldw_Server_API.app.core.Jobs.poller_claims import (
        PollerClaims,
        count_live_poller_claims,
        current_poller_claims,
    )

    first, second = PollerClaims(), PollerClaims()
    token = current_poller_claims.set(first)
    try:
        claim = _claim(manager, "shared")
        assert manager.release_job(claim["id"], worker_id="shared", lease_id=claim["lease_id"], enforce=True)
        assert count_live_poller_claims([first]) == 0
        current_poller_claims.set(second)
        retry = manager.acquire_next_job(domain="drain", queue="default", worker_id="shared", lease_seconds=60)
        assert retry and retry["id"] == claim["id"] and retry["lease_id"] != claim["lease_id"]
        assert count_live_poller_claims([second, first]) == 1
        assert count_live_poller_claims([first]) == 0
        assert count_live_poller_claims([second]) == 1
        assert manager.cancel_job(retry["id"])
        assert count_live_poller_claims([second]) == 0
    finally:
        current_poller_claims.reset(token)


@pytest.mark.unit
@pytest.mark.parametrize("state", ["idle", "finished", "pending"])
def test_shutdown_does_not_queue_behind_busy_executors(monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    """Unrelated executor work can itself be waiting for the poller stop signal."""
    from tldw_Server_API.app.core.Jobs.poller_claims import current_poller_claims

    monkeypatch.setenv("JOBS_SHUTDOWN_WAIT_FOR_LEASES_SEC", "1")
    monkeypatch.setattr(JobManager, "_ACQUIRE_GATE_ENABLED", False)
    app = FastAPI()
    engine = LifecycleWorkerEngine()
    context = WorkerLifecycleContext(app, {}, True, lambda *_: True, None, (), ())

    async def poller(_ctx: WorkerLifecycleContext, stop: asyncio.Event) -> None:
        if state != "idle":
            claims = current_poller_claims.get()
            assert claims is not None
            claims.begin()
            if state == "finished":
                return
        await stop.wait()

    async def run() -> None:
        spec = WorkerSpec("poller", "poller-task", "jobs", ShutdownPhase.JOB_POLLER_QUIESCE, factory=poller)
        session = await engine.start(context, [spec])
        release = threading.Event()
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        busy = loop.run_in_executor(None, release.wait, 5)
        # This private loop also models a fully occupied FastAPI thread pool.
        limiter = anyio.to_thread.current_default_thread_limiter()
        limiter.total_tokens = 1
        await limiter.acquire()
        try:
            JobManager.set_acquire_gate(True)
            await shutdown_job_poller_handoff(
                app=app,
                worker_lifecycle_session=session,
                lifecycle_worker_engine=engine,
                quiesce_owned_job_pollers_for_shutdown=quiesce_owned_job_pollers_for_shutdown,
                startup_guard_exceptions=(ValueError,),
                import_exceptions=(ImportError,),
            )
            task = session.handles_by_name["poller"].task
            assert task is not None and task.done()
        finally:
            limiter.release()
            release.set()
            await busy
            await engine.stop_phase(session, ShutdownPhase.JOB_POLLER_QUIESCE)

    asyncio.run(run())
    segment = app.state._tldw_shutdown_timing_segments[0]
    assert segment["skipped"] is (state != "pending")
    assert segment["initial_active"] == int(state == "pending")
    assert segment["wait_for_leases_sec"] == 1.0
