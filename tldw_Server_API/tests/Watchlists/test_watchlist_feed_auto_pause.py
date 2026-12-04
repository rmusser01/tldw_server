"""A feed that keeps failing pauses visibly, and resuming it starts clean (ADR-116)."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists import pipeline
from tldw_Server_API.app.core.Watchlists.pipeline import run_watchlist_job

pytestmark = pytest.mark.unit

LIMIT = pipeline._FEED_HEALTH_MAX_CONSEC_ERRORS


def _monitor(monkeypatch, tmp_path, user_id, *, feeds=1):
    monkeypatch.setenv("TEST_MODE", "0")
    monkeypatch.setenv("TLDW_TEST_MODE", "0")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("JOBS_DB_URL", "sqlite:///" + str(tmp_path / "jobs.db"))
    monkeypatch.setenv("MONITORING_NOTIFY_ENABLED", "false")
    db = WatchlistsDatabase.for_user(user_id)
    sources = [
        db.create_source(
            name=f"Feed {index}",
            url=f"https://example.test/feed-{index}",
            source_type="rss",
            active=True,
            settings_json=None,
            tags=[],
            group_ids=[],
        )
        for index in range(feeds)
    ]
    job = db.create_job(
        name="Monitor",
        description=None,
        scope_json=json.dumps({"sources": [source.id for source in sources]}),
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=json.dumps({}),
    )
    return db, job, sources


def _answer(monkeypatch, respond):
    async def fetch(url, **_kwargs):
        result = respond(url)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(pipeline, "fetch_rss_feed_history", fetch)
    monkeypatch.setattr(pipeline, "fetch_rss_feed", fetch)


async def _run(db, job, user_id):
    result = await run_watchlist_job(user_id, job.id)
    run = db.get_run(result["run_id"])
    return run, json.loads(run.stats_json)["source_statuses"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "status"),
    [({"status": 404, "items": []}, "paused:404"), (OSError("connection refused"), "paused")],
)
async def test_the_last_allowed_failure_pauses_the_feed_and_says_so(monkeypatch, tmp_path, response, status):
    db, job, (source,) = _monitor(monkeypatch, tmp_path, 9801)
    db.update_source_scrape_meta(source.id, consec_errors=LIMIT - 1)
    _answer(monkeypatch, lambda _url: response)

    run, entries = await _run(db, job, 9801)

    paused = db.get_source(source.id)
    assert not paused.active  # nosec B101 - pytest assertion
    assert paused.status == status  # nosec B101 - pytest assertion
    assert run.status == "failed"  # nosec B101 - pytest assertion
    assert entries[0]["status"].startswith("error")  # nosec B101 - pytest assertion
    assert f"Paused after {LIMIT} failed checks in a row" in entries[0]["error"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_a_failure_below_the_limit_does_not_pause(monkeypatch, tmp_path):
    db, job, (source,) = _monitor(monkeypatch, tmp_path, 9802)
    _answer(monkeypatch, lambda _url: {"status": 503, "items": []})

    _run_row, entries = await _run(db, job, 9802)

    feed = db.get_source(source.id)
    assert feed.active and feed.status == "error:503" and feed.consec_errors == 1  # nosec B101 - pytest assertion
    assert feed.last_success_at is None  # nosec B101 - pytest assertion
    assert "Paused" not in entries[0]["error"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [{"status": 304, "items": []}, {"status": 200, "items": []}])
async def test_a_working_check_records_success_and_clears_earlier_errors(monkeypatch, tmp_path, response):
    db, job, (source,) = _monitor(monkeypatch, tmp_path, 9803)
    db.update_source_scrape_meta(source.id, consec_errors=LIMIT - 1)
    _answer(monkeypatch, lambda _url: response)

    await _run(db, job, 9803)

    feed = db.get_source(source.id)
    assert feed.consec_errors == 0  # nosec B101 - pytest assertion
    assert feed.last_success_at  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_a_run_whose_feeds_are_all_paused_fails_and_lists_them(monkeypatch, tmp_path):
    db, job, (source,) = _monitor(monkeypatch, tmp_path, 9804)
    db.update_source_scrape_meta(source.id, status="paused:404", active=0)

    run, entries = await _run(db, job, 9804)

    assert run.status == "failed"  # nosec B101 - pytest assertion
    assert [(entry["source_id"], entry["status"]) for entry in entries] == [(source.id, "paused:404")]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_one_paused_feed_is_listed_without_changing_a_good_run(monkeypatch, tmp_path):
    db, job, (first, second) = _monitor(monkeypatch, tmp_path, 9805, feeds=2)
    db.update_source_scrape_meta(first.id, status="paused:404", active=0)
    _answer(monkeypatch, lambda _url: {"status": 200, "items": []})

    run, entries = await _run(db, job, 9805)

    assert run.status == "succeeded"  # nosec B101 - pytest assertion
    assert {entry["source_id"]: entry["status"] for entry in entries} == {  # nosec B101 - pytest assertion
        first.id: "paused:404",
        second.id: "ok",
    }


@pytest.mark.asyncio
async def test_a_feed_the_user_switched_off_is_not_listed_as_paused(monkeypatch, tmp_path):
    db, job, (first, second) = _monitor(monkeypatch, tmp_path, 9806, feeds=2)
    db.update_source(first.id, {"active": False})
    _answer(monkeypatch, lambda _url: {"status": 200, "items": []})

    _run_row, entries = await _run(db, job, 9806)

    assert [entry["source_id"] for entry in entries] == [second.id]  # nosec B101 - pytest assertion


def test_resuming_a_paused_feed_clears_its_errors_and_wait(monkeypatch, tmp_path):
    db, _job, (source,) = _monitor(monkeypatch, tmp_path, 9807)
    db.update_source_scrape_meta(
        source.id, status="paused:404", active=0, consec_errors=LIMIT, defer_until="2999-01-01T00:00:00+00:00"
    )

    resumed = db.update_source(source.id, {"active": True})

    assert resumed.active and resumed.consec_errors == 0  # nosec B101 - pytest assertion
    assert resumed.defer_until is None and resumed.status is None  # nosec B101 - pytest assertion


def test_editing_an_active_feed_keeps_its_error_count(monkeypatch, tmp_path):
    db, _job, (source,) = _monitor(monkeypatch, tmp_path, 9808)
    db.update_source_scrape_meta(source.id, status="error:404", consec_errors=3)

    edited = db.update_source(source.id, {"active": True, "name": "Renamed"})

    assert edited.consec_errors == 3 and edited.status == "error:404"  # nosec B101 - pytest assertion


def test_resetting_the_wait_also_clears_errors(monkeypatch, tmp_path):
    db, _job, (source,) = _monitor(monkeypatch, tmp_path, 9809)
    db.update_source_scrape_meta(source.id, consec_errors=4)

    db.reset_source_backoff_state(source.id)

    assert db.get_source(source.id).consec_errors == 0  # nosec B101 - pytest assertion


def test_last_success_survives_delete_and_undo(monkeypatch, tmp_path):
    db, _job, (source,) = _monitor(monkeypatch, tmp_path, 9810)
    db.update_source_scrape_meta(source.id, last_success_at="2026-11-29T00:00:00+00:00")

    db.delete_source_reversible(source.id, undo_window_seconds=60)
    db.restore_source(source.id)

    assert db.get_source(source.id).last_success_at == "2026-11-29T00:00:00+00:00"  # nosec B101 - pytest assertion


def test_feed_health_is_in_the_source_response(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.watchlists import _source_response_from_row

    db, _job, (source,) = _monitor(monkeypatch, tmp_path, 9811)
    db.update_source_scrape_meta(
        source.id,
        last_success_at="2026-11-29T00:00:00+00:00",
        consec_errors=2,
        defer_until="2026-11-30T00:00:00+00:00",
    )

    response = _source_response_from_row(db, db.get_source(source.id))

    assert response.last_success_at == "2026-11-29T00:00:00+00:00"  # nosec B101 - pytest assertion
    assert response.consec_errors == 2  # nosec B101 - pytest assertion
    assert response.defer_until == "2026-11-30T00:00:00+00:00"  # nosec B101 - pytest assertion


def test_feeds_paused_before_this_status_existed_are_labelled(monkeypatch, tmp_path):
    db, _job, (source, switched_off) = _monitor(monkeypatch, tmp_path, 9812, feeds=2)
    db.update_source_scrape_meta(source.id, status="error:404", consec_errors=LIMIT, active=0)
    db.update_source_scrape_meta(switched_off.id, status="error:404", consec_errors=1, active=0)

    db._label_auto_paused_sources()

    assert db.get_source(source.id).status == "paused:404"  # nosec B101 - pytest assertion
    assert db.get_source(switched_off.id).status == "error:404"  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_check_now_that_pauses_the_feed_is_a_failure(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.watchlists import check_sources_now
    from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import SourcesCheckNowRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    db, _job, (source,) = _monitor(monkeypatch, tmp_path, 9813)
    db.update_source_scrape_meta(source.id, consec_errors=LIMIT - 1)
    _answer(monkeypatch, lambda _url: {"status": 404, "items": []})

    result = await check_sources_now(
        payload=SourcesCheckNowRequest(source_ids=[source.id]),
        current_user=User(id=9813, username="reader", email=None, is_active=True),
        db=db,
    )

    assert (result.success, result.failed) == (0, 1)  # nosec B101 - pytest assertion
    assert result.items[0].detail == "paused:404"  # nosec B101 - pytest assertion


def test_a_report_does_not_count_a_paused_feed_as_checked():
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Watchlists.briefing_fulfillment import _source_counts

    statuses = [{"status": "ok"}, {"status": "paused:404"}, {"status": "error:503"}]
    run = SimpleNamespace(stats_json=json.dumps({"source_statuses": statuses}))

    assert _source_counts(run) == {"succeeded": 1, "failed": 1, "deferred": 1}  # nosec B101 - pytest assertion
