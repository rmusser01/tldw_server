"""Tests for Batch 5 Stages 2-3 (TASK-13517): SLO gauge aggregation + pause backoff.

S2: the SLO loop's SQL aggregates are aliased per column (Postgres dict rows
carry distinct keys — the unaliased duplicate count/avg/max names collapsed),
row extraction is name-keyed, NULL/empty owners coalesce cleanly, reconcile_once
filters active statuses, and _estimate_percentiles handles degenerate inputs.
S3: paused-run polling backs off exponentially to a cap, clamps invalid env
values, caps sleep below heartbeat TTL/2 when holding a step lock, and advances
next_heartbeat only after a successful heartbeat write.
"""

from __future__ import annotations

import asyncio
import re
import types
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.services import jobs_metrics_service as svc

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_slo_aggregate_columns_aliased_for_dict_rows() -> None:
    """PG rows are dicts keyed by column name; every SQL aggregate must carry an
    explicit alias, owners must coalesce NULL/empty, and reconcile_once must
    filter to active statuses."""
    source = Path("tldw_Server_API/app/services/jobs_metrics_service.py").read_text()
    assert "AS qlat_avg" in source and "AS qlat_max" in source
    assert "AS dur_avg" in source and "AS dur_max" in source
    assert "COALESCE(owner_user_id, '') AS owner_user_id" in source
    assert "GROUP BY COALESCE(owner_user_id, ''), domain, queue, job_type" in source
    assert source.count("WHERE status IN ('queued', 'processing')") >= 2
    assert "qlat_n" not in source and "dur_n" not in source
    assert "def _percentiles(" not in source

    # Every AVG/MAX aggregate line in SQL literals must end with an AS alias.
    agg_lines = [
        line.strip()
        for line in source.splitlines()
        if re.search(r'"(?:AVG|MAX)\(', line)
    ]
    assert len(agg_lines) == 8, agg_lines  # 4 PG + 4 SQLite
    for line in agg_lines:
        assert re.search(r"\bAS (?:qlat|dur)_(?:avg|max)\b", line), line


def test_estimate_degenerate_cases() -> None:
    """Real _estimate_percentiles: all-equal, single sample, None, bad input, max < avg."""
    assert svc._estimate_percentiles(5.0, 5.0) == (5.0, 5.0, 5.0)  # all-equal
    assert svc._estimate_percentiles(7.0, 7.0) == (7.0, 7.0, 7.0)  # single sample
    assert svc._estimate_percentiles(None, None) == (0.0, 0.0, 0.0)
    assert svc._estimate_percentiles("bad", 10.0) == (0.0, 0.0, 0.0)
    assert svc._estimate_percentiles(1.0, 101.0) == (1.0, 81.0, 97.0)
    # Clamped spread: max < avg must never produce descending percentiles.
    assert svc._estimate_percentiles(10.0, 4.0) == (10.0, 10.0, 10.0)


def _paused_run_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    heartbeat_interval_sec: float,
    unpause_after_sleeps: int,
) -> tuple[Any, Any, list[float]]:
    """A real engine on a real WorkflowsDatabase whose run is paused until N sleeps have happened."""
    from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
    from tldw_Server_API.app.core.Workflows.engine import EngineConfig, WorkflowEngine

    db = WorkflowsDatabase(str(tmp_path / "wf.db"))
    db.create_run(
        run_id="run-1",
        tenant_id="default",
        user_id="u1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "pause-wait", "version": 1, "steps": []},
    )
    db.update_run_status("run-1", "paused")
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == unpause_after_sleeps:
            db.update_run_status("run-1", "running")

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    engine = WorkflowEngine(db, EngineConfig(heartbeat_interval_sec=heartbeat_interval_sec))
    return engine, db, sleeps


def test_pause_wait_backoff_sequence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_wait_if_paused sleeps 1,2,4,5 (cap) and returns on unpause."""
    monkeypatch.delenv("WORKFLOWS_PAUSE_POLL_SEC", raising=False)
    monkeypatch.delenv("WORKFLOWS_PAUSE_POLL_MAX_SEC", raising=False)
    engine, db, sleeps = _paused_run_engine(
        tmp_path, monkeypatch, heartbeat_interval_sec=2, unpause_after_sleeps=4
    )

    asyncio.run(engine._wait_if_paused("run-1", "step-1"))

    assert sleeps == [1.0, 2.0, 4.0, 5.0], sleeps
    assert db.get_run("run-1").status == "running"


def test_pause_wait_clamps_invalid_env_vars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WORKFLOWS_PAUSE_POLL_SEC='0' or 'bad' clamps safely instead of spinning or crashing."""

    def _run_with_env(poll_val: str, max_val: str, subdir: str) -> list[float]:
        monkeypatch.setenv("WORKFLOWS_PAUSE_POLL_SEC", poll_val)
        monkeypatch.setenv("WORKFLOWS_PAUSE_POLL_MAX_SEC", max_val)
        (tmp_path / subdir).mkdir()
        engine, db, sleeps = _paused_run_engine(
            tmp_path / subdir, monkeypatch, heartbeat_interval_sec=2, unpause_after_sleeps=3
        )
        asyncio.run(engine._wait_if_paused("run-1"))
        assert db.get_run("run-1").status == "running"
        return sleeps

    # Zero clamps to 0.05 floor; backoff doubles 0.05 -> 0.1 -> 0.2
    assert _run_with_env("0", "5.0", "zero") == [0.05, 0.1, 0.2]
    # Non-numeric values fall back to defaults (1.0 -> 2.0 -> 4.0)
    assert _run_with_env("bad", "also-bad", "bad") == [1.0, 2.0, 4.0]


def test_pause_wait_caps_sleep_at_half_heartbeat_ttl_and_retries_failed_hb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When step_run_id is set, sleep is capped at max(0.1, heartbeat_ttl / 2.0)
    so the step lock cannot expire before the next heartbeat; failed heartbeats
    do not advance next_heartbeat."""
    monkeypatch.setenv("WORKFLOWS_PAUSE_POLL_SEC", "1.0")
    monkeypatch.setenv("WORKFLOWS_PAUSE_POLL_MAX_SEC", "20.0")
    # heartbeat_ttl = 5s -> cap is 2.5s even though max_pause_poll is 20.0s
    engine, db, sleeps = _paused_run_engine(
        tmp_path, monkeypatch, heartbeat_interval_sec=1, unpause_after_sleeps=5
    )
    hb_attempts: list[tuple[float, bool]] = []
    real_heartbeat = db.update_step_lock_and_heartbeat

    def flaky_heartbeat(**kwargs: Any) -> None:
        waited = sum(sleeps)
        if not hb_attempts:
            hb_attempts.append((waited, False))
            raise RuntimeError("transient db error")
        hb_attempts.append((waited, True))
        real_heartbeat(**kwargs)

    monkeypatch.setattr(db, "update_step_lock_and_heartbeat", flaky_heartbeat)

    asyncio.run(engine._wait_if_paused("run-1", "step-1"))

    # Delay sequence 1, 2, 4, 8, 16 capped at 2.5 -> [1.0, 2.0, 2.5, 2.5, 2.5]
    assert sleeps == [1.0, 2.0, 2.5, 2.5, 2.5], sleeps
    # First attempt at t=0.0 failed -> retried immediately on next poll at t=1.0!
    assert hb_attempts[0] == (0.0, False)
    assert hb_attempts[1] == (1.0, True)


def test_pause_wait_cancel_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    class _DB:
        def __init__(self) -> None:
            self.polls = 0

        def get_run(self, run_id: str) -> Any:
            self.polls += 1
            return types.SimpleNamespace(status="paused", user_id="u1")

        def update_step_lock_and_heartbeat(self, **kwargs: Any) -> None:
            return None

        def is_cancel_requested(self, run_id: str) -> bool:
            return self.polls >= 2

    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    engine = WorkflowEngine.__new__(WorkflowEngine)
    db = _DB()
    engine.db = db
    engine.config = types.SimpleNamespace(heartbeat_interval_sec=2)

    asyncio.run(engine._wait_if_paused("run-1"))
    assert db.polls == 2


def test_pause_wait_heartbeats_on_seconds_cadence(monkeypatch: pytest.MonkeyPatch) -> None:
    """During a long pause, heartbeats fire at ~TTL/5 wall-clock seconds —
    not once (regression: post-sleep re-arm made the top check unreachable)."""
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    monkeypatch.delenv("WORKFLOWS_PAUSE_POLL_SEC", raising=False)
    monkeypatch.delenv("WORKFLOWS_PAUSE_POLL_MAX_SEC", raising=False)

    class _DB:
        def __init__(self) -> None:
            self.polls = 0
            self.heartbeats: list[float] = []

        def get_run(self, run_id: str) -> Any:
            self.polls += 1
            return types.SimpleNamespace(status="paused" if self.polls < 8 else "running", user_id="u1")

        def update_step_lock_and_heartbeat(self, *, step_run_id: str, locked_by: str, lock_ttl_seconds: int) -> None:
            self.heartbeats.append(_clock["waited"])

        def is_cancel_requested(self, run_id: str) -> bool:
            return False

    _clock = {"waited": 0.0}

    async def fake_sleep(seconds: float) -> None:
        _clock["waited"] += seconds

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    engine = WorkflowEngine.__new__(WorkflowEngine)
    db = _DB()
    engine.db = db
    engine.config = types.SimpleNamespace(heartbeat_interval_sec=2)  # TTL=10s, period=2s

    asyncio.run(engine._wait_if_paused("run-1", "step-1"))

    # Backoff sleeps: 1,2,4,5,5... heartbeats must recur roughly every 2s.
    assert len(db.heartbeats) >= 3, db.heartbeats
    assert db.heartbeats[0] == 0.0  # immediate at pause entry
    gaps = [b - a for a, b in zip(db.heartbeats, db.heartbeats[1:])]
    assert all(1.0 <= gap <= 5.0 for gap in gaps), gaps
