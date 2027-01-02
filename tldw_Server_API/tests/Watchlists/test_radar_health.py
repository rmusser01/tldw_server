"""Daily wall-clock and independent overdue receipt behavior."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from tldw_Server_API.app.core.Watchlists import academic_monitor as radar
from tldw_Server_API.app.services import research_radar_health
from tldw_Server_API.tests.Watchlists.test_radar_runs import scenario as scenario
from tldw_Server_API.tests.Watchlists.test_radar_store import spec

_radar_queue = research_radar_health._radar_queue


@pytest.fixture(autouse=True)
def queue(monkeypatch):
    """Report a free worker on the Radar queue without starting a real Scheduler."""
    core = SimpleNamespace(submit=AsyncMock(return_value="queued"))
    ready = AsyncMock(return_value=core)
    monkeypatch.setattr(research_radar_health, "_radar_queue", ready)
    return SimpleNamespace(core=core, ready=ready)


@pytest.mark.parametrize(
    ("after", "wall", "expected"),
    [
        ("2026-03-08T06:00:00+00:00", "02:30", "2026-03-08T07:00:00+00:00"),
        ("2026-11-01T04:00:00+00:00", "01:30", "2026-11-01T05:30:00+00:00"),
        ("2026-11-01T05:31:00+00:00", "01:30", "2026-11-02T06:30:00+00:00"),
    ],
)
def test_daily_slot(after, wall, expected):
    assert (
        radar.next_due({"timezone": "America/New_York", "local_time": wall}, datetime.fromisoformat(after)).isoformat()
        == expected
    )


async def test_worker_recovery_isolates_queues_and_preserves_capacity(monkeypatch):
    """A full collection queue must not prevent checking the delivery backlog."""
    workers = {"watchlists_radar_v1": 2}
    core = SimpleNamespace(
        worker_pool=SimpleNamespace(get_status=lambda: {"workers_by_queue": workers}),
        get_queue_status=AsyncMock(return_value={"size": 1}),
        scale_workers=AsyncMock(return_value=1),
    )
    monkeypatch.setattr(research_radar_health, "get_existing_global_scheduler", AsyncMock(return_value=core))
    await research_radar_health._restore_queue_workers()
    # Selected audio runs on the workflows queue, and its delivery waits for it.
    restored = [call(1, "watchlists"), call(1, "workflows")]
    assert core.scale_workers.await_args_list == restored
    workers.clear()
    core.scale_workers.reset_mock()
    core.get_queue_status.side_effect = [RuntimeError("temporarily unavailable"), {"size": 1}, {"size": 1}]
    await research_radar_health._restore_queue_workers()
    assert core.scale_workers.await_args_list == restored


async def test_catchup_reaches_the_external_workers_of_a_submit_only_scheduler(monkeypatch):
    core = SimpleNamespace(worker_pool=None, scale_workers=AsyncMock(side_effect=AssertionError("no local pool")))
    monkeypatch.setattr(research_radar_health, "get_global_scheduler", AsyncMock(return_value=core))
    assert await _radar_queue() is core


async def test_missed_once_and_manual_does_not_clear(scenario, monkeypatch):
    db, store, row, _ = scenario
    submit = AsyncMock(return_value="queued")
    monkeypatch.setattr(research_radar_health, "submit_catchup", submit)
    await research_radar_health.check_health(db)
    await research_radar_health.check_health(db)
    submit.assert_awaited_once()
    assert store.get(row["id"])["health"]["overdue"]["slot"] == "2026-10-03"
    await radar.check_now(db, row["job_id"], "manual")
    assert "overdue" in store.get(row["id"])["health"]
    occurrence = {"generation": "g1", "trigger": "catchup", "slot": "2026-10-03"}
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 4, 1, tzinfo=timezone.utc))
    result = await radar.execute(db, row["job_id"], occurrence)
    retried = await radar.execute(db, row["job_id"], dict(occurrence, trigger="scheduled"))
    assert result["run_id"] == retried["run_id"]
    assert "overdue" not in store.get(row["id"])["health"]
    assert store.get(row["id"])["next_run_at"] == "2026-10-04T07:30:00+00:00"


@pytest.mark.parametrize(("day", "hour", "briefed"), [(3, 23, True), (4, 1, False)])
async def test_recovery_on_the_same_day_still_publishes_that_days_briefing(
    scenario, monkeypatch, queue, day, hour, briefed
):
    """An interrupted run or a clash with Check now must not cost the reader the day's briefing."""
    db, store, row, _ = scenario
    await radar.check_now(db, row["job_id"], "baseline")
    core = queue.core
    publish = AsyncMock()
    monkeypatch.setattr(radar, "publish_selection", publish)
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, day, hour, tzinfo=timezone.utc))
    await research_radar_health.check_health(db)
    occurrence = core.submit.await_args.kwargs["payload"]["radar_occurrence"]
    assert occurrence["slot"] == "2026-10-03"
    first = await radar.execute(db, row["job_id"], occurrence)
    again = await radar.execute(db, row["job_id"], occurrence)
    assert ("academic_briefing_id" in first) == briefed
    assert again.get("academic_briefing_id") == first.get("academic_briefing_id")


async def test_delayed_worker_cannot_skip_an_earlier_slot(scenario, monkeypatch):
    db, store, row, _ = scenario
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 5, 12, tzinfo=timezone.utc))
    early = {"generation": "g1", "trigger": "catchup", "slot": "2026-10-03"}
    with pytest.raises(RuntimeError, match="unexpected_slot"):
        await radar.execute(db, row["job_id"], {**early, "slot": "2026-10-05"})
    first = await radar.execute(db, row["job_id"], early)
    assert first["providers"]["openalex"]["end"] == "2026-10-03"
    assert first["occurrence"]["scheduled_for"] == "2026-10-03T07:30:00+00:00"
    assert store.get(row["id"])["next_run_at"] == "2026-10-04T07:30:00+00:00"
    # Only the health check may skip a slot, and it records the skip.
    submit = AsyncMock()
    monkeypatch.setattr(research_radar_health, "submit_catchup", submit)
    await research_radar_health.check_health(db)
    assert submit.await_args.args[-1] == "2026-10-05"
    assert store.get(row["id"])["health"]["missed"]["slot"] == "2026-10-04"


@pytest.mark.parametrize("outcome", ["cancelled", "exhausted"])
async def test_terminal_missed_receipt_does_not_block_future_days(scenario, monkeypatch, outcome):
    from datetime import timedelta

    from tldw_Server_API.app.core.Third_Party import OpenAlex

    db, store, row, _ = scenario
    initial = radar.now()
    submit = AsyncMock()
    monkeypatch.setattr(research_radar_health, "submit_catchup", submit)
    if outcome == "cancelled":

        def cancel(**kwargs):
            run = db.list_runs_for_job(row["job_id"], 10, 0)[0][0]
            db.update_run(run.id, status="cancelled")
            return {"meta": {"count": 0}, "results": []}

        monkeypatch.setattr(OpenAlex, "fetch_json_checked", cancel)
        result = await radar.execute(
            db, row["job_id"], {"generation": "g1", "trigger": "scheduled", "slot": "2026-10-03"}
        )
        assert result["status"] == "cancelled"
    for minute in (0, 16, 32, 48):
        monkeypatch.setattr(radar, "now", lambda minute=minute: initial + timedelta(minutes=minute))
        await research_radar_health.check_health(db)
    assert submit.await_count == (0 if outcome == "cancelled" else 3)
    updated = store.get(row["id"])
    assert updated["next_run_at"] == "2026-10-04T07:30:00+00:00"
    assert updated["health"]["missed"]["slot"] == "2026-10-03"
    assert not store.progress(row, "openalex")[1].get("watermark")


async def test_configurable_grace_and_health_counts(scenario, monkeypatch):
    db, store, row, _ = scenario
    submit = AsyncMock()
    monkeypatch.setattr(research_radar_health, "submit_catchup", submit)
    monkeypatch.setenv("RESEARCH_RADAR_GRACE_MINUTES", "300")
    await radar.check_now(db, row["job_id"], "one")
    counts = await research_radar_health.check_health(db)
    submit.assert_not_awaited()
    assert counts["pending"] == 2 and counts["lag_seconds"] == 16200
    assert "overdue" not in store.get(row["id"])["health"]


async def test_a_full_worker_pool_spends_no_recovery_attempt_and_blocks_nothing_else(scenario, monkeypatch, queue):
    """Waiting for capacity must not count as trying, or a busy hour would drop the day."""
    from datetime import timedelta

    from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
    from tldw_Server_API.app.core.Scheduler.base.exceptions import SchedulerError

    db, store, row, _ = scenario
    publish = AsyncMock()
    monkeypatch.setattr(radar, "publish_selection", publish)
    monkeypatch.setattr(BriefingStore, "pending", lambda *_: ["waiting"])
    start = radar.now()
    queue.ready.side_effect = SchedulerError("No worker capacity")
    for minute in range(0, 80, 16):
        monkeypatch.setattr(radar, "now", lambda minute=minute: start + timedelta(minutes=minute))
        await research_radar_health.check_health(db)
    assert publish.await_count == 5
    assert store.get(row["id"])["next_run_at"] == row["next_run_at"]
    queue.ready.side_effect = None
    await research_radar_health.check_health(db)
    assert queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"]["slot"] == "2026-10-03"


@pytest.mark.parametrize("recovers", [True, False])
async def test_an_outage_at_the_scheduled_minute_is_retried_the_same_day(scenario, monkeypatch, queue, recovers):
    """A laptop can wake before its network. One failed check must not cost the reader the day's briefing."""
    from datetime import timedelta

    from tldw_Server_API.app.core.Third_Party import Arxiv, OpenAlex

    db, store, row, sample = scenario
    await radar.check_now(db, row["job_id"], "baseline")
    monkeypatch.setattr(radar, "publish_selection", AsyncMock())
    start = radar.now()

    def offline(*_, **__):
        raise TimeoutError

    async def run(occurrence):
        return await radar.execute(db, row["job_id"], occurrence)

    with monkeypatch.context() as network:
        network.setattr(OpenAlex, "fetch_json_checked", offline)
        network.setattr(Arxiv, "fetch_monitoring_entries", offline)
        first = await run(radar.freeze_occurrence(db.get_job(row["job_id"]), "2026-10-03", "scheduled"))
        assert first["status"] == "failed" and "academic_briefing_id" not in first
        assert store.get(row["id"])["next_run_at"] == row["next_run_at"]
        for minute in () if recovers else (16, 32, 48):
            monkeypatch.setattr(radar, "now", lambda minute=minute: start + timedelta(minutes=minute))
            await research_radar_health.check_health(db)
            retried = await run(queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"])
            assert retried["status"] == "failed"
    monkeypatch.setattr(radar, "now", lambda: start + timedelta(minutes=64))
    sample[:] = [4]
    await research_radar_health.check_health(db)
    if recovers:
        again = await run(queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"])
        assert again["academic_briefing_id"]
    else:
        assert queue.core.submit.await_count == 3
        assert store.get(row["id"])["health"]["missed"]["reason"] == "retries_exhausted"
    assert store.get(row["id"])["next_run_at"] == "2026-10-04T07:30:00+00:00"


async def test_a_sweep_opens_no_store_without_radar_work(monkeypatch, tmp_path):
    """Radar is on by default, so a sweep must cost idle accounts nothing that outlives it."""
    import asyncio
    import sqlite3
    from contextlib import closing

    opened, stop = [], asyncio.Event()
    paths = [tmp_path / f"{owner}.db" for owner in (1, 2)]
    for path in paths:
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("CREATE TABLE Media (id INTEGER)")

    async def owners():
        for owner, path in enumerate(paths, 1):
            yield owner, path, ()
        stop.set()

    restore = AsyncMock()
    monkeypatch.setattr(radar, "enabled", lambda: True)
    monkeypatch.setattr(research_radar_health, "_owners", owners)
    monkeypatch.setattr(research_radar_health, "_restore_queue_workers", restore)
    monkeypatch.setattr(research_radar_health.blocked_owners, "owner_blocked_async", AsyncMock(return_value=False))
    monkeypatch.setattr(research_radar_health.WatchlistsDatabase, "for_user", opened.append)
    await asyncio.wait_for(research_radar_health.run_health_worker(stop), timeout=5)
    assert opened == []
    restore.assert_not_awaited()


async def test_a_long_downtime_collects_once_and_records_the_skipped_days(scenario, monkeypatch, queue):
    """Replaying every missed day would delay today's briefing and repeat the same searches."""
    db, store, row, sample = scenario
    await radar.check_now(db, row["job_id"], "baseline")
    monkeypatch.setattr(radar, "publish_selection", AsyncMock())
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 9, 12, tzinfo=timezone.utc))
    await research_radar_health.check_health(db)
    queue.core.submit.assert_awaited_once()
    occurrence = queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"]
    assert (occurrence["slot"], occurrence["trigger"]) == ("2026-10-09", "scheduled")
    skipped = db.backend.execute("SELECT slot FROM radar_receipts WHERE status='missed' ORDER BY slot").rows
    assert [r["slot"] for r in skipped] == [f"2026-10-0{n}" for n in range(3, 9)]
    assert store.get(row["id"])["health"]["missed"] == {"slot": "2026-10-08", "reason": "downtime"}
    sample[:] = [4]
    result = await radar.execute(db, row["job_id"], occurrence)
    window = result["providers"]["openalex"]
    assert window["start"] <= "2026-10-03" and window["end"] == "2026-10-09"
    assert result["academic_briefing_id"] and result["new_count"]
    # The successful check covered the skipped days, so nothing is left to recover.
    assert "missed" not in store.get(row["id"])["health"]


async def test_downtime_skips_a_running_check_only_once_it_is_abandoned(scenario, monkeypatch, queue):
    db, store, row, _ = scenario
    at = datetime(2026, 10, 5, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(radar, "now", lambda: at)
    occurrence = radar.freeze_occurrence(db.get_job(row["job_id"]), "2026-10-03", "catchup")
    run_id, _ = store.admit(store.get(row["id"]), occurrence, at)
    await research_radar_health.check_health(db)
    queue.core.submit.assert_not_awaited()
    assert store.get(row["id"])["next_run_at"] == row["next_run_at"]
    monkeypatch.setattr(radar, "now", lambda: at.replace(minute=16))
    await research_radar_health.check_health(db)
    assert db.get_run(run_id).status == "cancelled"
    assert queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"]["slot"] == "2026-10-05"


async def test_an_archived_watchlist_is_left_alone_until_it_is_restored(scenario, monkeypatch, queue):
    """The sweep runs every minute, so a warning per archived monitor would flood the log."""
    db, _, row, _ = scenario
    warning = Mock()
    monkeypatch.setattr(research_radar_health.logger, "warning", warning)
    db.update_watchlist(row["watchlist_id"], {"status": "archived"})
    counts = await research_radar_health.check_health(db)
    warning.assert_not_called()
    queue.ready.assert_not_awaited()
    assert counts["lag_seconds"] == 0
    db.update_watchlist(row["watchlist_id"], {"status": "active"})
    await research_radar_health.check_health(db)
    queue.core.submit.assert_awaited_once()


async def test_the_longest_grace_still_recovers_before_the_next_slot(scenario, monkeypatch, queue):
    """Waiting a whole day would skip each missed slot just as it became recoverable, and stop collection."""
    from datetime import timedelta

    db, _, row, _ = scenario
    monkeypatch.setenv("RESEARCH_RADAR_GRACE_MINUTES", "1440")
    monkeypatch.setattr(radar, "publish_selection", AsyncMock())
    first = datetime.fromisoformat(row["next_run_at"])
    collected = []

    async def run(occurrence):
        await radar.execute(db, row["job_id"], occurrence)
        collected.append(occurrence["slot"])

    for hour in range(1, 73):
        at = first + timedelta(hours=hour)
        monkeypatch.setattr(radar, "now", lambda at=at: at)
        if hour % 24 == 0:
            await run(radar.freeze_occurrence(db.get_job(row["job_id"]), at.date().isoformat(), "scheduled"))
        await research_radar_health.check_health(db)
        if queue.core.submit.await_args:
            await run(queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"])
            queue.core.submit.reset_mock()
            queue.core.submit.await_args = None
    assert collected == ["2026-10-03", "2026-10-04", "2026-10-05", "2026-10-06"]


async def test_a_skip_without_a_free_worker_leaves_the_latest_slot_due(scenario, monkeypatch, queue):
    from tldw_Server_API.app.core.Scheduler.base.exceptions import SchedulerError

    db, store, row, _ = scenario
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 9, 12, tzinfo=timezone.utc))
    queue.ready.side_effect = SchedulerError("No worker capacity")
    await research_radar_health.check_health(db)
    queue.core.submit.assert_not_awaited()
    assert store.get(row["id"])["next_run_at"] == "2026-10-09T07:30:00+00:00"
    queue.ready.side_effect = None
    await research_radar_health.check_health(db)
    assert queue.core.submit.await_args.kwargs["payload"]["radar_occurrence"]["slot"] == "2026-10-09"


async def test_the_limit_per_pass_delays_checks_but_not_the_skipping(scenario, monkeypatch, queue):
    db, store, row, _ = scenario
    for n in range(2, 12):
        extra = store.create(spec(db.create_watchlist(name=f"Topic {n}").id), f"key{n}")
        db.set_job_schedule_id(extra["job_id"], f"g{n}")
        store.activate(extra["id"], 1, f"g{n}", row["next_run_at"])
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 9, 12, tzinfo=timezone.utc))
    await research_radar_health.check_health(db)
    assert queue.core.submit.await_count == 10
    assert [m["next_run_at"] for m in store.list_monitors()] == ["2026-10-09T07:30:00+00:00"] * 11
    await research_radar_health.check_health(db)
    assert queue.core.submit.await_count == 11
