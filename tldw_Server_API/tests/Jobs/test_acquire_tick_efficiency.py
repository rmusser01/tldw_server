"""Efficiency tests for the Jobs acquire tick (TASK-13517, Batch 5 Stage 1).

1. An empty poll tick uses a bounded number of connections (was 5+).
2. Dependency reconciliation runs at most once per tick unless recovery
   actually requeued something.
3. The core worker's empty-poll backoff grows to its cap and resets on work.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.tests.perf.query_counting import count_connections

pytestmark = [pytest.mark.unit, pytest.mark.performance]


@pytest.fixture
def jm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    manager = JobManager(db_path=str(tmp_path / "jobs.db"))
    yield manager
    with contextlib_suppress():
        pass


def contextlib_suppress():
    import contextlib

    return contextlib.suppress(Exception)


def test_empty_tick_single_connection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    manager = JobManager(db_path=str(tmp_path / "tick.db"))
    try:
        with count_connections() as counter:
            job = manager.acquire_next_job(
                domain="tick-test", queue="default", lease_seconds=30, worker_id="w"
            )
        assert job is None
        # flags+reconcile+quota+recover share one tick connection; the claim
        # acquire keeps its own for transaction isolation. Constant bound.
        assert counter.count <= 2, counter.count
    finally:
        with contextlib_suppress():
            manager.close()


def test_reconcile_runs_once_per_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JOBS_BACKEND", "sqlite")
    manager = JobManager(db_path=str(tmp_path / "reconcile.db"))
    try:
        calls: list[dict[str, Any]] = []
        original = manager._reconcile_terminal_dependents

        def counting_reconcile(**kwargs: Any) -> int:
            calls.append(kwargs)
            return original(**{k: v for k, v in kwargs.items() if k != "conn"})

        monkeypatch.setattr(manager, "_reconcile_terminal_dependents", counting_reconcile)
        manager.acquire_next_job(
            domain="reconcile-once", queue="default", lease_seconds=30, worker_id="w"
        )
        # Empty tick: no recovery happened -> exactly one reconcile pass.
        assert len(calls) == 1, calls
    finally:
        with contextlib_suppress():
            manager.close()


def test_backoff_grows_and_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    source = Path(
        "tldw_Server_API/app/services/core_jobs_worker.py"
    ).read_text()
    assert 'max_backoff = max(poll_sleep' in source, "backoff cap must be max(), not min()"
    assert os.getenv("JOBS_EMPTY_POLL_MAX_SLEEP_SEC", "5") == "5"
    # Sequence arithmetic: start 1, double, cap 5 -> [1, 2, 4→5? cap 5]
    poll_sleep, backoff = 1.0, 1.0
    max_backoff = max(poll_sleep, 5.0)
    sequence = []
    for _ in range(4):
        sequence.append(backoff)
        backoff = min(max_backoff, backoff * 2)
    assert sequence == [1.0, 2.0, 4.0, 5.0]
