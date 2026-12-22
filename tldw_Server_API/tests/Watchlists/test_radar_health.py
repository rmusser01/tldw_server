"""Daily wall-clock and independent overdue receipt behavior."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from tldw_Server_API.app.core.Watchlists import academic_monitor as radar
from tldw_Server_API.app.services import research_radar_health
from tldw_Server_API.tests.Watchlists.test_radar_runs import scenario as scenario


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


@pytest.mark.parametrize(("day", "briefed"), [(3, True), (4, False)])
async def test_recovery_on_the_same_day_still_publishes_that_days_briefing(scenario, monkeypatch, day, briefed):
    """An interrupted run or a clash with Check now must not cost the reader the day's briefing."""
    db, store, row, _ = scenario
    await radar.check_now(db, row["job_id"], "baseline")
    core = SimpleNamespace(submit=AsyncMock(return_value="queued"))
    monkeypatch.setattr(research_radar_health, "get_global_scheduler", AsyncMock(return_value=core))
    monkeypatch.setattr(research_radar_health, "ensure_schedule_queue_worker", AsyncMock())
    publish = AsyncMock()
    monkeypatch.setattr(radar, "publish_selection", publish)
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, day, 23, tzinfo=timezone.utc))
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
    submit = AsyncMock()
    monkeypatch.setattr(research_radar_health, "submit_catchup", submit)
    await research_radar_health.check_health(db)
    assert submit.await_args.args[-1] == "2026-10-04"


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
