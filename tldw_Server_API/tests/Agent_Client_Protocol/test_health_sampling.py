"""Shared ACP health sampling across independent worker connections."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol import health_monitor
from tldw_Server_API.app.core.Agent_Client_Protocol.health_monitor import AgentHealthMonitor
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

pytestmark = pytest.mark.integration


def _available() -> dict[str, str]:
    return {"status": "available"}


def _failed() -> dict[str, str]:
    raise RuntimeError("sensitive probe details")


def _monitor(db: ACPSessionsDB, *probes: Callable[[], dict[str, Any]], interval: int = 90) -> AgentHealthMonitor:
    entries = [SimpleNamespace(type=f"agent{i}", check_availability=probe) for i, probe in enumerate(probes)]
    return AgentHealthMonitor(
        registry=SimpleNamespace(entries=entries), db=db, check_interval=interval, failure_threshold=2
    )


@pytest.fixture
def workers(tmp_path: Path) -> tuple[ACPSessionsDB, ACPSessionsDB]:
    path = str(tmp_path / "acp.db")
    pair = (ACPSessionsDB(path), ACPSessionsDB(path))
    for db in pair:
        db.get_health_history("agent0")
    return pair


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)

    def set_time(seconds: int) -> None:
        timestamp = (start + timedelta(seconds=seconds)).isoformat()
        monkeypatch.setattr(health_monitor, "_utcnow_iso", lambda: timestamp)

    set_time(0)
    return set_time


def test_two_workers_sample_ten_agents_once_per_interval(workers, clock):
    """The two periodic passes must not double-count one failed probe."""
    probes = [_available, _failed, *([_available] * 8)]
    barrier = Barrier(2)

    def run(db: ACPSessionsDB) -> tuple[AgentHealthMonitor, list[str]]:
        statements: list[str] = []
        conn = db._get_conn()
        conn.set_trace_callback(statements.append)
        monitor = _monitor(db, *probes)
        barrier.wait(timeout=10)
        monitor.check_all(periodic=True)
        assert not conn.in_transaction
        return monitor, statements

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(run, workers))
    for monitor, statements in runs:
        assert len(monitor.get_all_statuses()) == 10
        status = monitor.get_status("agent1")
        assert status is not None
        assert (status.health, status.consecutive_failures) == ("degraded", 1)
        assert "sensitive" not in str(status.details)
        assert statements.count("COMMIT") <= 1

    db, other = workers
    for i in range(10):
        assert len(db.get_health_history(f"agent{i}")) == 1
    clock(70)
    _monitor(other, *probes).check_all(periodic=True)
    assert len(db.get_health_history("agent1")) == 1
    clock(90)
    status = _monitor(db, *probes).check_all(periodic=True)["agent1"]
    assert (status.health, status.consecutive_failures) == ("unavailable", 2)
    for i in range(10):
        assert len(db.get_health_history(f"agent{i}")) == 2


def test_transitions_survive_inside_interval_and_counts_reset(workers, clock):
    db, other = workers
    for seconds, worker, probe in [
        (0, db, _available),
        (2, other, _failed),
        (4, db, _available),
        (6, other, _failed),
    ]:
        clock(seconds)
        _monitor(worker, probe).check_all(periodic=True)
    rows = db.get_health_history("agent0")
    assert [(r["health"], r["consecutive_failures"]) for r in rows] == [
        ("degraded", 1),
        ("healthy", 0),
        ("degraded", 1),
        ("healthy", 0),
    ]


def test_slow_worker_cannot_block_or_displace_fresher_pass(workers, clock):
    db, other = workers
    entered, finish = Event(), Event()

    def slow() -> dict[str, str]:
        entered.set()
        if not finish.wait(timeout=10):
            raise TimeoutError
        return {"status": "unavailable"}

    slow_monitor = _monitor(db, slow)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(slow_monitor.check_all, periodic=True)
        try:
            assert entered.wait(timeout=3)
            clock(95)
            _monitor(other, _available).check_all(periodic=True)
            assert other.get_health_history("agent0")[0]["health"] == "healthy"
        finally:
            finish.set()
        assert pending.result()["agent0"].health == "healthy"
    assert len(other.get_health_history("agent0")) == 1


@pytest.mark.asyncio
async def test_loop_uses_periodic_sampling(workers, clock, monkeypatch):
    db, other = workers
    for worker in (db, other):
        monitor = _monitor(worker, _available)

        async def stop_after_one_pass(interval, monitor=monitor):
            assert interval == 90
            monitor._running = False

        monkeypatch.setattr(asyncio, "sleep", stop_after_one_pass)
        monitor._running = True
        await monitor._check_loop()
    assert len(db.get_health_history("agent0")) == 1


def test_batch_failure_rolls_back_and_local_status_survives(workers, clock):
    db, _ = workers
    conn = db._get_conn()
    conn.execute("""CREATE TRIGGER reject_second BEFORE INSERT ON agent_health_history
           WHEN NEW.agent_type = 'agent1' BEGIN SELECT RAISE(ABORT, 'test'); END""")
    monitor = _monitor(db, _available, _failed)
    monitor.check_all(periodic=True)
    healthy = monitor.get_status("agent0")
    failed = monitor.get_status("agent1")
    assert healthy and healthy.health == "healthy"
    assert failed and failed.consecutive_failures == 1
    assert db.get_health_history("agent0") == []
    assert not conn.in_transaction


@pytest.mark.asyncio
async def test_maintenance_bounds_each_agent_and_retains_recent_transitions(workers):
    db, other = workers
    now = datetime.now(timezone.utc)
    db.record_health_checks(
        [
            ("retired", "healthy", 0, "{}", (now - timedelta(days=8)).isoformat()),
            ("agent1", "unavailable", 6, "{}", (now - timedelta(days=6)).isoformat()),
            *[("agent0", "healthy", 0, "{}", (now - timedelta(seconds=i)).isoformat()) for i in range(1, 1444)],
        ]
    )
    monitor = _monitor(db, _failed)
    monitor.check_all()
    _monitor(other, _available).check_all()
    before = db.get_health_history("agent0", 50)
    current = monitor.get_status("agent0")
    store = ACPSessionStore(db=db)
    audit_db = SimpleNamespace(flush=lambda: None, purge_old_events=lambda: 0)
    result = await store.run_retention_maintenance(audit_db=audit_db)
    assert result["health_checks_purged"] == 6
    assert db.get_health_history("retired") == []
    assert db.get_health_history("agent1")[0]["consecutive_failures"] == 6
    assert len(other.get_health_history("agent0", 2000)) == 1440
    assert db.get_health_history("agent0") == before
    assert [r["health"] for r in before[:2]] == ["healthy", "degraded"]
    assert json.loads(before[0]["details"])["status"] == "available"
    assert monitor.get_status("agent0") == current
    assert (await store.run_retention_maintenance(audit_db=audit_db))["health_checks_purged"] == 0


def test_suppressed_duplicate_keeps_fresh_probe_details(workers, clock):
    db, other = workers
    _monitor(db, _available).check_all(periodic=True)
    clock(10)
    monitor = _monitor(other, lambda: {"status": "available", "version": "new"})
    result = monitor.check_all(periodic=True)["agent0"]
    assert result.details["version"] == "new"
    assert result.last_check == health_monitor._utcnow_iso()
    assert len(db.get_health_history("agent0")) == 1


def test_explicit_pass_preserves_enclosing_transaction(workers):
    db, other = workers
    conn = db._get_conn()
    conn.execute("BEGIN IMMEDIATE")
    try:
        db.record_health_check("prior", "healthy")
        _monitor(db, _available).check_all()
        assert len(db.get_health_history("prior")) == 1
        assert len(db.get_health_history("agent0")) == 1
        assert other.get_health_history("agent0") == []
    finally:
        conn.rollback()
    assert other.get_health_history("prior") == []
    assert other.get_health_history("agent0") == []


def test_legacy_backlog_is_pruned_in_chunks_with_stable_tie_order(workers):
    db, _ = workers
    now = datetime.now(timezone.utc)
    stale = (now - timedelta(days=8)).isoformat()
    recent = (now - timedelta(days=7)).isoformat()
    db.record_health_checks(
        [("agent0", "healthy", 0, "{}", stale)] * 2500
        + [("agent1", "unavailable", index, "{}", recent) for index in range(3500)]
    )
    assert db.purge_health_history(now=now) == 2500 + 3500 - 1440
    assert db.get_health_history("agent0") == []
    retained = db.get_health_history("agent1", limit=4000)
    assert [r["consecutive_failures"] for r in retained] == list(range(3499, 2059, -1))
