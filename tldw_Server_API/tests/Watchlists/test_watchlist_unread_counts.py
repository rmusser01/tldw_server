"""Unread counts articles, not the log rows each run writes about them."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.watchlist_reader_schema import backfill_reader
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.delivery import DeliveryService

pytestmark = pytest.mark.unit


class Feed:
    """One feed watched by one monitor in each of two Watchlists."""

    def __init__(self, db):
        self.db = db
        backfill_reader(db, limit=10)
        self.lists = [db.create_watchlist(name=name).id for name in ("First", "Second")]
        self.source = db.create_source(
            name="Feed",
            url="https://example.test/feed",
            source_type="rss",
            active=True,
            settings_json=None,
            tags=[],
            group_ids=[],
            watchlist_id=self.lists[0],
        )
        db.add_source_to_watchlist(self.lists[1], self.source.id)
        self.jobs = [
            db.create_job(
                name=f"Monitor {watchlist_id}",
                description=None,
                scope_json=json.dumps({"sources": [self.source.id]}),
                schedule_expr=None,
                schedule_timezone="UTC",
                active=True,
                max_concurrency=None,
                per_host_delay_ms=None,
                retry_policy_json=None,
                output_prefs_json=None,
                watchlist_id=watchlist_id,
            )
            for watchlist_id in self.lists
        ]

    def deliver(self, article, watchlist=0):
        """Poll the real delivery path so repeated observations share a source occurrence."""
        service = DeliveryService(self.db, CollectionsDatabase.from_backend(self.db.user_id, self.db.backend))
        job = self.jobs[watchlist]
        run = self.db.create_run(job.id)
        (work,) = service.stage_poll(
            self.source,
            [{"title": article, "url": f"https://example.test/{article}"}],
            monitor_uid=job.uid,
            run_id=run.id,
            origin="feed",
            require_include=False,
            response={},
        )
        return service.consume(work)

    def run(self, *entries, watchlist=0):
        """Record legacy rows or explicit diagnostics without deduplicating by URL."""
        job = self.jobs[watchlist]
        run = self.db.create_run(job.id)
        return [
            self.db.record_scraped_item(
                run_id=run.id,
                job_id=job.id,
                source_id=self.source.id,
                media_id=None,
                media_uuid=None,
                url=article and f"https://example.test/{article}",
                title=article,
                summary=None,
                published_at=None,
                tags=[],
                status=status,
            )
            for article, status in entries
        ]


def listed(feed, watchlist=0, **filters):
    rows, total = feed.db.list_items(watchlist_id=feed.lists[watchlist], **filters)
    assert total == len(rows)  # nosec B101 - pytest assertion
    return sorted((row.title, row.status, bool(row.reviewed)) for row in rows)


def unread(feed, watchlist=0):
    """Every place that reports unread must agree."""
    watchlist_id = feed.lists[watchlist]
    counts = feed.db.get_item_smart_counts(watchlist_id=watchlist_id)
    rows = len(feed.db.list_items(watchlist_id=watchlist_id, is_read=False)[0])
    summary = feed.db.get_watchlist_summaries([watchlist_id])[watchlist_id]["unread"]
    assert counts["unread"] == counts["today_unread"] == rows == summary  # nosec B101 - pytest assertion
    assert counts["all"] == len(listed(feed, watchlist))  # nosec B101 - pytest assertion
    return rows


def check_repeats(feed):
    for _ in range(4):
        feed.run(("blocked", "error"))
        feed.deliver("good")

    assert unread(feed) == 1
    assert listed(feed) == [("good", "ingested", False)]
    assert listed(feed, status="error") == [("blocked", "error", False)] * 4
    assert listed(feed, status="duplicate") == [("good", "duplicate", False)] * 3


def check_read_state_survives(feed):
    feed.run(("blocked", "error"))
    good = feed.deliver("good").item
    feed.db.update_item_flags(good.id, reviewed=True)
    assert unread(feed) == 1
    feed.db.update_item_flags(good.id, is_read=True)
    feed.deliver("good")
    assert unread(feed) == 0  # nosec B101 - pytest assertion
    assert listed(feed, is_read=True, reviewed=True) == [("good", "ingested", True)]

    # A successful delivery after an error is a new, unread article.
    feed.deliver("blocked")
    assert listed(feed) == [("blocked", "ingested", False), ("good", "ingested", True)]  # nosec B101 - pytest assertion
    feed.run(("blocked", "error"))
    assert unread(feed) == 1  # nosec B101 - pytest assertion


def check_each_watchlist_lists_the_article(feed):
    first = feed.deliver("story").item
    second = feed.deliver("story", watchlist=1).item
    assert first.uid == second.uid
    assert first.run_id != second.run_id
    for index, report in enumerate((first, second)):
        rows, total = feed.db.list_items(run_id=report.run_id, job_id=feed.jobs[index].id)
        assert total == 1 and rows[0].uid == first.uid
    assert unread(feed, 0) == unread(feed, 1) == 1  # nosec B101 - pytest assertion
    feed.db.update_item_flags(second.id, is_read=True)
    feed.deliver("story", watchlist=1)
    assert unread(feed, 0) == unread(feed, 1) == 0
    assert feed.db.get_item(first.id).is_read
    assert listed(feed, 1, status="duplicate") == [("story", "duplicate", False)]


def check_separate_legacy_entries(feed):
    """The same URL alone does not prove two legacy rows describe one occurrence."""
    (first,) = feed.run(("story", "ingested"))
    (second,) = feed.run(("story", "ingested"), watchlist=1)
    assert first.uid != second.uid
    feed.db.update_item_flags(second.id, is_read=True)
    assert (unread(feed, 0), unread(feed, 1)) == (1, 0)


CHECKS = [
    check_repeats,
    check_read_state_survives,
    check_each_watchlist_lists_the_article,
    check_separate_legacy_entries,
]


@pytest.fixture
def feed(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    return Feed(WatchlistsDatabase.for_user(9950))


@pytest.mark.parametrize("check", CHECKS)
def test_articles_are_counted_once(feed, check):
    check(feed)


def test_filtered_articles_are_listed_but_not_unread(feed):
    feed.run(("kept", "ingested"), ("left out", "filtered"))
    feed.run(("left out", "filtered"))

    assert unread(feed) == 1  # nosec B101 - pytest assertion
    assert listed(feed) == [("kept", "ingested", False)]
    assert listed(feed, status="filtered", reviewed=False) == [("left out", "filtered", False)] * 2


def test_a_run_and_its_monitor_still_list_everything_recorded(feed):
    feed.run(("blocked", "error"), ("good", "ingested"))
    second = feed.run(("blocked", "error"), ("good", "duplicate"))

    rows, total = feed.db.list_items(run_id=second[0].run_id)
    assert total == 2 and {row.id for row in rows} == {item.id for item in second}  # nosec B101 - pytest assertion
    assert feed.db.list_items(job_id=feed.jobs[0].id)[1] == 4  # nosec B101 - pytest assertion


def test_a_queued_article_stays_queued_when_it_is_recorded_again(feed):
    blocked = feed.deliver("blocked").item
    feed.db.update_item_flags(blocked.id, queued_for_briefing=True)
    feed.deliver("blocked")

    assert [row.id for row in feed.db.list_items(queued_for_briefing=True)[0]] == [blocked.id]  # nosec B101 - pytest assertion
    assert feed.db.get_item_smart_counts(watchlist_id=feed.lists[0])["queued"] == 1  # nosec B101 - pytest assertion


def test_items_without_an_address_are_never_merged(feed):
    feed.run((None, "ingested"), (None, "ingested"))
    assert feed.db.list_items(watchlist_id=feed.lists[0])[1] == 2  # nosec B101 - pytest assertion


def test_long_addresses_that_differ_late_stay_apart(feed):
    long = "x" * 3000
    feed.deliver(long + "1")
    feed.deliver(long + "2")
    feed.deliver(long + "1")
    assert unread(feed) == 2  # nosec B101 - pytest assertion
