"""Scheduled selection over durable Watchlists membership and evidence."""

from datetime import datetime, timedelta, timezone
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


async def test_two_missed_days_and_rate_limit_preserve_late_results(scenario, publication, monkeypatch):
    """A3 covers overdue deduplication, provider backoff and a frozen partial briefing."""
    from unittest.mock import Mock

    from tldw_Server_API.app.core.exceptions import ThirdPartyHTTPStatusError
    from tldw_Server_API.app.core.Third_Party import Arxiv, OpenAlex

    db, store, row, sample = scenario
    job = row["job_id"]
    briefs = BriefingStore(db)
    await radar.check_now(db, job, "baseline")
    submit = AsyncMock(return_value="queued")
    monkeypatch.setattr(research_radar_health, "submit_catchup", submit)
    monkeypatch.setattr(research_radar_health, "_radar_queue", AsyncMock())
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 5, 7, tzinfo=timezone.utc))
    limited = Mock(side_effect=ThirdPartyHTTPStatusError(429, retry_after="3600"))
    with monkeypatch.context() as provider:
        provider.setattr(OpenAlex, "fetch_json_checked", limited)
        await research_radar_health.check_health(db)
        await research_radar_health.check_health(db)
        submit.assert_awaited_once()
        health = store.get(row["id"])["health"]
        # Each missed day is reported once. One catch-up covers both.
        assert (health["missed"]["slot"], health["overdue"]["slot"]) == ("2026-10-03", "2026-10-04")
        assert submit.await_args.args[-1] == "2026-10-04"
        check = await radar.execute(db, job, scheduled(row, "04") | {"trigger": "catchup"})
        assert check["providers"]["openalex"]["status"] == "rate_limited"
        publication.assert_not_awaited()
        monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 5, 7, 30, tzinfo=timezone.utc))
        partial = await radar.execute(db, job, scheduled(row, "05"))
        limited.assert_called_once()
    frozen = briefs.for_run(partial["run_id"])
    assert frozen["status"] == "partial"
    sample[:] = [7]
    monkeypatch.setattr(radar, "now", lambda: datetime(2026, 10, 5, 9, tzinfo=timezone.utc))
    assert (await radar.check_now(db, job, "recovered"))["new_count"] == 1
    publication.assert_awaited_once()
    for day, expected in ((6, ["Record 7"]), (7, [])):
        if day == 7:
            # The October 3 fixture is now outside both providers' overlap windows.
            monkeypatch.setattr(Arxiv, "fetch_monitoring_entries", lambda *_: ([], 0))
            monkeypatch.setattr(OpenAlex, "fetch_json_checked", lambda **_: {"meta": {"count": 0}, "results": []})
        monkeypatch.setattr(radar, "now", lambda day=day: datetime(2026, 10, day, 8, tzinfo=timezone.utc))
        run = await radar.execute(db, job, scheduled(row, f"{day:02}"))
        assert run["status"] == "succeeded"
        assert [p["title"] for p in briefs.for_run(run["run_id"])["selected"]] == expected
    assert briefs.get(frozen["id"]) == frozen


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
    from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
    from tldw_Server_API.app.core.Watchlists import academic_delivery

    db, _, row, sample = scenario
    briefs = BriefingStore(db)
    baseline = await radar.execute(db, row["job_id"], scheduled(row))
    assert "academic_briefing_id" not in baseline
    tomorrow = radar.now() + timedelta(days=1)
    monkeypatch.setattr(radar, "now", lambda: tomorrow)
    send = AsyncMock(side_effect=[OSError("offline"), SimpleNamespace(artifact_status="ready", stages={})])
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


@pytest.mark.parametrize("finished", [True, False])
async def test_briefing_waits_a_bounded_time_for_its_cards(scenario, monkeypatch, finished):
    """Cards start after collection, so an immediate briefing could only say that analysis is pending."""
    from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
    from tldw_Server_API.app.core.Watchlists import academic_delivery

    db, _, row, sample = scenario
    await radar.check_now(db, row["job_id"], "baseline")
    status = "pending"
    monkeypatch.setattr(CardStore, "card", lambda *_: {"status": status})
    send = AsyncMock(return_value=SimpleNamespace(artifact_status="ready", stages={}))
    monkeypatch.setattr(academic_delivery, "fulfill_radar_briefing", send)
    start = radar.now()
    sample[:] = [4]
    key = (await radar.execute(db, row["job_id"], scheduled(row)))["academic_briefing_id"]
    monkeypatch.setattr(radar, "now", lambda: start + timedelta(minutes=29))
    await research_radar_health.check_health(db)
    send.assert_not_awaited()
    if finished:
        status = "ready"
    else:
        monkeypatch.setattr(radar, "now", lambda: start + timedelta(minutes=30))
    await research_radar_health.check_health(db)
    send.assert_awaited_once()
    sent = send.await_args.args[1]
    assert [p["card"]["status"] for p in sent["selected"]] == [status]
    status = "changed later"
    assert BriefingStore(db).get(key) == sent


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
    # The failed day stays due until its three retries are spent. Only then may the next day run.
    retry = AsyncMock()
    monkeypatch.setattr(research_radar_health, "submit_catchup", retry)
    monkeypatch.setattr(research_radar_health, "_radar_queue", AsyncMock())
    for minute in (16, 32, 48, 64):
        at = datetime(2026, 10, 3, 12, tzinfo=timezone.utc) + timedelta(minutes=minute)
        monkeypatch.setattr(radar, "now", lambda at=at: at)
        await research_radar_health.check_health(db)
    assert retry.await_count == 3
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
