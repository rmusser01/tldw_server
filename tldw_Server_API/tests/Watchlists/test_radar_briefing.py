"""Scheduled selection over durable Watchlists membership and evidence."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.research_radar_briefings import BriefingStore
from tldw_Server_API.app.core.Watchlists import academic_monitor as radar
from tldw_Server_API.app.services import research_radar_health
from tldw_Server_API.tests.Watchlists.test_radar_runs import scenario as scenario

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def scheduled(row, day="03"):
    return {"generation": row["generation"], "slot": f"2026-10-{day}", "trigger": "scheduled"}


@pytest.fixture
def publication(monkeypatch):
    send = AsyncMock(return_value=SimpleNamespace(artifact_status="ready"))
    monkeypatch.setattr(radar, "publish_selection", send)
    return send


async def test_manual_and_catchup_pool_first_match_only(scenario, publication, monkeypatch):
    db, store, row, sample = scenario
    briefs = BriefingStore(db)
    second = store.create(row["spec"], "second")
    db.set_job_schedule_id(second["job_id"], "g2")
    second = store.activate(second["id"], 1, "g2", row["next_run_at"])
    for monitor in (row, second):
        await radar.check_now(db, monitor["job_id"], "baseline")
    sample[:] = [4, 5]
    await radar.check_now(db, row["job_id"], "later")
    await radar.execute(db, second["job_id"], scheduled(second) | {"trigger": "catchup"})
    publication.assert_not_awaited()
    run = await radar.execute(db, row["job_id"], scheduled(row))
    frozen = briefs.for_run(run["run_id"])
    assert {paper["title"] for paper in frozen["selected"]} == {"Record 4", "Record 5"}
    assert frozen["occurrence"]["scheduled_for"] == "2026-10-03T07:30:00+00:00"
    assert await radar.execute(db, row["job_id"], scheduled(row)) == run
    assert briefs.get(frozen["id"]) == frozen
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 4, 12, tzinfo=timezone.utc))
    empty = await radar.execute(db, second["job_id"], scheduled(second, "04"))
    assert briefs.for_run(empty["run_id"])["selected"] == []


async def test_slot_survives_edit_and_omitted_works_are_covered(scenario, publication, monkeypatch):
    db, store, row, sample = scenario
    briefs = BriefingStore(db)
    job = row["job_id"]
    await radar.check_now(db, job, "baseline")
    spec = row["spec"] | {"delivery": {"max_items": 1}}
    store.change(row["id"], 1, spec, "pending")
    db.set_job_schedule_id(job, "g2")
    row = store.activate(row["id"], 2, "g2", row["next_run_at"])
    sample[:] = [5, 4]
    first = await radar.execute(db, job, scheduled(row))
    frozen = briefs.for_run(first["run_id"])
    assert len(frozen["selected"]) == frozen["omitted_count"] == 1
    store.change(row["id"], 2, spec, "pending")
    db.set_job_schedule_id(job, "g3")
    row = store.activate(row["id"], 3, "g3", row["next_run_at"])
    sample[:] = [6]
    other = await radar.execute(db, job, scheduled(row))
    assert other["run_id"] != first["run_id"]
    with pytest.raises(KeyError):
        briefs.for_run(other["run_id"])
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 4, 12, tzinfo=timezone.utc))
    tomorrow = await radar.execute(db, job, scheduled(row, "04"))
    assert [p["title"] for p in briefs.for_run(tomorrow["run_id"])["selected"]] == ["Record 6"]
    assert briefs.get(frozen["id"]) == frozen
    store.change(row["id"], 3, spec, "deleted")
    store.purge(row["id"], 4)
    with pytest.raises(KeyError):
        briefs.get(frozen["id"])


async def test_interruption_recovers_once_without_collection_or_replacing_evidence(scenario, monkeypatch):
    from datetime import timedelta

    from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
    from tldw_Server_API.app.core.Watchlists import academic_delivery

    db, _, row, sample = scenario
    briefs = BriefingStore(db)
    baseline = await radar.execute(db, row["job_id"], scheduled(row))
    assert "academic_briefing_id" not in baseline
    tomorrow = radar.now() + timedelta(days=1)
    monkeypatch.setattr(radar, "now", lambda: tomorrow)
    send = AsyncMock(side_effect=[OSError("offline"), SimpleNamespace(artifact_status="ready")])
    monkeypatch.setattr(academic_delivery, "fulfill_radar_briefing", send)
    sample[:] = [4]
    run = await radar.execute(db, row["job_id"], scheduled(row, "04"))
    key = run["academic_briefing_id"]
    assert briefs.latest(row["id"])["artifact_status"] == "pending"
    frozen = briefs.get(key)
    monkeypatch.setattr(CardStore, "card", lambda *_: {"status": "ready"})
    await radar.publish_selection(db, key)
    assert send.await_count == 1
    monkeypatch.setattr(radar, "now", lambda: tomorrow + timedelta(minutes=11))
    await research_radar_health.check_health(db)
    assert send.await_args.args[1] == frozen
    assert send.await_count == 2
    assert not briefs.pending(radar.now())
    assert briefs.latest(row["id"])["artifact_status"] == "ready"


async def test_failed_day_preserves_manual_matches_for_partial_recovery(scenario, publication, monkeypatch):
    from tldw_Server_API.app.core.Third_Party import Arxiv

    db, _, row, sample = scenario
    job = row["job_id"]
    await radar.check_now(db, job, "baseline")
    sample[:] = [7]
    await radar.check_now(db, job, "manual")
    sample.clear()

    def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", timeout)
    assert (await radar.execute(db, job, scheduled(row)))["status"] == "failed"
    publication.assert_not_awaited()
    sample[:] = [8]
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 4, 12, tzinfo=timezone.utc))
    result = await radar.execute(db, job, scheduled(row, "04"))
    frozen = BriefingStore(db).for_run(result["run_id"])
    assert frozen["status"] == "partial"
    assert {p["title"] for p in frozen["selected"]} == {"Record 7", "Record 8"}


async def test_retained_match_uses_discovery_revision_after_query_change(scenario, publication, monkeypatch):
    db, store, row, sample = scenario
    job = row["job_id"]
    await radar.check_now(db, job, "baseline")
    sample[:] = [4]
    await radar.check_now(db, job, "found")
    spec = row["spec"] | {"query": {"text": "wheat", "providers": ["openalex"]}}
    store.change(row["id"], 1, spec, "pending")
    db.set_job_schedule_id(job, "g2")
    row = store.activate(row["id"], 2, "g2", row["next_run_at"])
    sample[:] = [5]
    await radar.check_now(db, job, "wheat-baseline")
    result = await radar.execute(db, job, scheduled(row))
    frozen = BriefingStore(db).for_run(result["run_id"])
    assert [(p["title"], p["reason"]) for p in frozen["selected"]] == [("Record 4", "maize")]
