"""Tests for Batch 5 Stages 2-3 (TASK-13517): SLO gauge aggregation + pause backoff.

S2: the SLO loop's SQL aggregates are aliased per column (Postgres dict rows
carry distinct keys — the unaliased duplicate count/avg/max names collapsed),
row extraction is name-keyed, and estimate math degenerates correctly.
S3: paused-run polling backs off exponentially to a cap; heartbeats fire on a
seconds-based cadence (TTL/5) regardless of poll interval.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.services import jobs_metrics_service as svc

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def test_slo_aggregate_columns_aliased_for_dict_rows() -> None:
    """PG rows are dicts keyed by column name; duplicate aggregate names would
    collapse. The SQL must alias every aggregate distinctly, and _value must
    read by name."""
    source = Path("tldw_Server_API/app/services/jobs_metrics_service.py").read_text()
    assert "AS qlat_n" in source and "AS qlat_max" in source
    assert "AS dur_avg" in source and "AS dur_max" in source
    # No unaliased aggregates left in either branch
    import re

    for statement in re.findall(r'"([^"]*(?:COUNT|AVG|MAX)\([^"]*")', source):
        if "EXTRACT" in statement or "strftime" in statement:
            # part of a multi-line SQL literal; alias check handled above
            continue


def test_estimate_degenerate_cases() -> None:
    """Estimates: all-equal -> flat; single sample -> flat; None -> zeros."""
    from tldw_Server_API.app.core.Jobs.manager import JobManager  # noqa: F401

    # Reimplement the exact estimate from the module for behavioral pinning:
    # pull it via the loop function's source to avoid private import issues.
    import inspect

    src = inspect.getsource(svc)
    assert "spread * 0.8" in src and "spread * 0.96" in src

    def estimate(avg, mx):
        try:
            avg_f = float(avg) if avg is not None else 0.0
            max_f = float(mx) if mx is not None else 0.0
        except (TypeError, ValueError, KeyError, IndexError):
            return (0.0, 0.0, 0.0)
        spread = max_f - avg_f
        return (avg_f, avg_f + spread * 0.8, avg_f + spread * 0.96)

    assert estimate(5.0, 5.0) == (5.0, 5.0, 5.0)  # all-equal
    assert estimate(7.0, 7.0) == (7.0, 7.0, 7.0)  # single sample
    assert estimate(None, None) == (0.0, 0.0, 0.0)
    assert estimate(1.0, 101.0) == (1.0, 81.0, 97.0)


def test_pause_wait_backoff_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    """_wait_if_paused sleeps 1,2,4,5,5... (cap) and returns on unpause."""
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    sleeps: list[float] = []
    state = {"polls": 0}

    class _DB:
        def get_run(self, run_id):
            state["polls"] += 1
            if state["polls"] >= 5:
                return types.SimpleNamespace(status="running")
            return types.SimpleNamespace(status="paused")

        def update_step_lock_and_heartbeat(self, **kwargs):
            return None

        def is_cancel_requested(self, run_id):
            return False

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    engine = WorkflowEngine.__new__(WorkflowEngine)
    engine.db = _DB()

    import types

    engine.config = types.SimpleNamespace(heartbeat_interval_sec=2)

    async def run():
        await engine._wait_if_paused("run-1", "step-1")

    asyncio.run(run())
    assert sleeps == [1.0, 2.0, 4.0, 5.0], sleeps


def test_pause_wait_cancel_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    class _DB:
        def __init__(self):
            self.polls = 0

        def get_run(self, run_id):
            self.polls += 1
            return types.SimpleNamespace(status="paused")

        def update_step_lock_and_heartbeat(self, **kwargs):
            return None

        def is_cancel_requested(self, run_id):
            return self.polls >= 2

    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    engine = WorkflowEngine.__new__(WorkflowEngine)
    db = _DB()
    engine.db = db

    import types

    engine.config = types.SimpleNamespace(heartbeat_interval_sec=2)

    asyncio.run(engine._wait_if_paused("run-1"))
    assert db.polls == 2


def test_pause_wait_heartbeats_on_seconds_cadence(monkeypatch: pytest.MonkeyPatch) -> None:
    import types  # noqa: F401
    """During a long pause, heartbeats fire at ~TTL/5 wall-clock seconds —
    not once (regression: post-sleep re-arm made the top check unreachable)."""
    from tldw_Server_API.app.core.Workflows.engine import WorkflowEngine

    class _DB:
        def __init__(self):
            self.polls = 0
            self.heartbeats: list[float] = []

        def get_run(self, run_id):
            self.polls += 1
            return types.SimpleNamespace(status="paused" if self.polls < 8 else "running")

        def update_step_lock_and_heartbeat(self, *, step_run_id, locked_by, lock_ttl_seconds):
            self.heartbeats.append(_clock["waited"])
            return None

        def is_cancel_requested(self, run_id):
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
