"""Unread and health per Watchlist for the switcher, in one request."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


def _job(db, watchlist_id, name, *, source_ids, active=True):
    return db.create_job(
        name=name,
        description=None,
        scope_json=json.dumps({"sources": source_ids}),
        schedule_expr="0 8 * * *",
        schedule_timezone="UTC",
        active=active,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json=None,
        watchlist_id=watchlist_id,
    )


def seed(db):
    """Two Watchlists sharing one broken feed; returns their ids and an empty one."""
    backfill_reader(db, limit=10)
    busy = db.create_watchlist(name="Busy").id
    quiet = db.create_watchlist(name="Quiet").id
    empty = db.create_watchlist(name="Empty").id
    feeds = []
    for index, (status, active, lists) in enumerate(
        [
            ("ok", 1, [busy]),
            ("error:404", 1, [busy, quiet]),
            ("paused:404", 0, [busy]),
            ("error:404", 0, [busy]),
            ("partial:extraction", 1, [busy]),
            ("not_modified", 1, [quiet]),
        ]
    ):
        feed = db.create_source(
            name=f"Feed {index}",
            url=f"https://example.test/{index}",
            source_type="rss",
            active=True,
            settings_json=None,
            tags=[],
            group_ids=[],
            watchlist_id=lists[0],
        )
        for watchlist_id in lists[1:]:
            db.add_source_to_watchlist(watchlist_id, feed.id)
        db.update_source_scrape_meta(feed.id, status=status, active=active)
        feeds.append(feed)

    failing = _job(db, busy, "Failing", source_ids=[feeds[0].id])
    recovered = _job(db, busy, "Recovered", source_ids=[feeds[0].id])
    off = _job(db, busy, "Off", source_ids=[feeds[0].id], active=False)
    calm = _job(db, quiet, "Calm", source_ids=[feeds[5].id])
    latest_run_ids = {}
    for job, statuses in (
        (failing, ["succeeded", "failed"]),
        (recovered, ["failed", "succeeded"]),
        (off, ["failed"]),
        (calm, ["partial"]),
    ):
        for status in statuses:
            run = db.create_run(job.id)
            db.update_run(run.id, status=status)
            latest_run_ids[job.id] = run.id
    db.set_job_history(job_id=failing.id, next_run_at="2026-12-02T08:00:00+00:00")
    db.set_job_history(job_id=recovered.id, next_run_at="2026-12-01T08:00:00+00:00")
    db.set_job_history(job_id=off.id, next_run_at="2026-11-01T08:00:00+00:00")

    items = [
        db.record_scraped_item(
            run_id=latest_run_ids[job.id],
            job_id=job.id,
            source_id=feed.id,
            media_id=None,
            media_uuid=None,
            url=f"https://example.test/item-{index}",
            title=f"Item {index}",
            summary=None,
            published_at=None,
            tags=[],
            status="ingested",
        )
        for index, (job, feed) in enumerate(
            [(failing, feeds[0]), (failing, feeds[0]), (recovered, feeds[0]), (calm, feeds[5])]
        )
    ]
    # A read decision affects unread counts without approving the item for briefing.
    db.update_item_flags(items[0].id, is_read=True)
    return busy, quiet, empty


def expected(busy, quiet, empty):
    return {
        busy: {
            "unread": 2,
            "feeds": 5,
            "feed_problems": 3,
            "monitors": 3,
            "failing_monitors": 1,
            "next_run_at": "2026-12-01T08:00:00+00:00",
        },
        quiet: {
            "unread": 1,
            "feeds": 2,
            "feed_problems": 1,
            "monitors": 1,
            "failing_monitors": 1,
            "next_run_at": None,
        },
        empty: {
            "unread": 0,
            "feeds": 0,
            "feed_problems": 0,
            "monitors": 0,
            "failing_monitors": 0,
            "next_run_at": None,
        },
    }


def test_summaries_count_each_watchlist_separately(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    db = WatchlistsDatabase.for_user(9901)
    ids = seed(db)

    assert db.get_watchlist_summaries(list(ids)) == expected(*ids)  # nosec B101 - pytest assertion


def test_summaries_for_no_watchlists_ask_the_database_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    db = WatchlistsDatabase.for_user(9902)
    monkeypatch.setattr(db.backend, "execute", lambda *_a, **_k: pytest.fail("queried for nothing"))

    assert db.get_watchlist_summaries([]) == {}  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_the_list_endpoint_adds_summaries_only_when_asked(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.watchlists import list_watchlists
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    db = WatchlistsDatabase.for_user(9903)
    busy, _quiet, _empty = seed(db)
    user = User(id=9903, username="reader", email=None, is_active=True)
    args = {"status_filter": None, "include_deleted": False, "page": 1, "size": 50, "current_user": user, "db": db}

    plain = await list_watchlists(**args, include_summary=False)
    assert all(item.summary is None for item in plain.items)  # nosec B101 - pytest assertion

    full = await list_watchlists(**args, include_summary=True)
    by_id = {item.id: item.summary for item in full.items}
    assert by_id[busy].unread == 2 and by_id[busy].feed_problems == 3  # nosec B101 - pytest assertion
