"""Unread counts articles, not the log rows each run writes about them."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit


class Feed:
    """One feed watched by one monitor in each of two Watchlists."""

    def __init__(self, db):
        self.db = db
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

    def run(self, *entries, watchlist=0):
        """Record one run of (article, status) entries and return its items."""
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
    rows = len(feed.db.list_items(watchlist_id=watchlist_id, reviewed=False)[0])
    summary = feed.db.get_watchlist_summaries([watchlist_id])[watchlist_id]["unread"]
    assert counts["unread"] == counts["today_unread"] == rows == summary  # nosec B101 - pytest assertion
    assert counts["all"] == len(listed(feed, watchlist))  # nosec B101 - pytest assertion
    return rows


def check_repeats(feed):
    feed.run(("blocked", "error"), ("good", "ingested"))
    for _ in range(3):
        feed.run(("blocked", "error"), ("good", "duplicate"))

    assert unread(feed) == 2  # nosec B101 - pytest assertion
    assert listed(feed) == [("blocked", "error", False), ("good", "ingested", False)]  # nosec B101 - pytest assertion


def check_read_state_survives(feed):
    (blocked, good) = feed.run(("blocked", "error"), ("good", "ingested"))
    feed.db.update_item_flags(blocked.id, reviewed=True)
    feed.db.update_item_flags(good.id, reviewed=True)
    feed.run(("blocked", "error"), ("good", "duplicate"))
    assert unread(feed) == 0  # nosec B101 - pytest assertion
    assert listed(feed, reviewed=True) == [("blocked", "error", True), ("good", "ingested", True)]  # nosec B101 - pytest assertion

    # The full text is new even when its summary was read.
    feed.run(("blocked", "ingested"))
    assert listed(feed) == [("blocked", "ingested", False), ("good", "ingested", True)]  # nosec B101 - pytest assertion
    feed.run(("blocked", "error"))
    assert unread(feed) == 1  # nosec B101 - pytest assertion


def check_each_watchlist_lists_the_article(feed):
    feed.run(("story", "ingested"))
    (seen,) = feed.run(("story", "duplicate"), watchlist=1)
    feed.run(("story", "duplicate"), watchlist=1)

    assert unread(feed, 0) == unread(feed, 1) == 1  # nosec B101 - pytest assertion
    feed.db.update_item_flags(feed.db.list_items(watchlist_id=feed.lists[1])[0][0].id, reviewed=True)
    feed.run(("story", "duplicate"), watchlist=1)
    assert (unread(feed, 0), unread(feed, 1)) == (1, 0)  # nosec B101 - pytest assertion
    assert seen.status == "duplicate"  # nosec B101 - pytest assertion


def check_each_feed_has_its_own_count(feed):
    feed.run(("story", "ingested"), ("other", "ingested"))
    feed.run(("story", "duplicate"))
    first = feed.source
    feed.source = feed.db.create_source(
        name="Second feed",
        url="https://example.test/second",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
        watchlist_id=feed.lists[0],
    )
    feed.run(("story", "ingested"))

    counts = feed.db.get_item_smart_counts(watchlist_id=feed.lists[0])
    assert counts["by_source"] == {first.id: 2, feed.source.id: 1}  # nosec B101 - pytest assertion
    assert counts["all"] == 3  # nosec B101 - pytest assertion
    for source_id, count in counts["by_source"].items():
        assert feed.db.list_items(watchlist_id=feed.lists[0], source_id=source_id)[1] == count  # nosec B101 - pytest assertion

    # Searches match text literally, as the list does: "_" and "%" are not wildcards.
    for search, matches in (("st_ry", {}), ("%", {}), ("story", {first.id: 1, feed.source.id: 1})):
        found = feed.db.get_item_smart_counts(watchlist_id=feed.lists[0], search=search)
        assert found["by_source"] == matches  # nosec B101 - pytest assertion
        assert found["all"] == feed.db.list_items(watchlist_id=feed.lists[0], search=search)[1]  # nosec B101 - pytest assertion


CHECKS = [
    check_repeats,
    check_read_state_survives,
    check_each_watchlist_lists_the_article,
    check_each_feed_has_its_own_count,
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
    assert ("left out", "filtered", False) in listed(feed)  # nosec B101 - pytest assertion
    assert listed(feed, status="filtered", reviewed=False) == [("left out", "filtered", False)]  # nosec B101 - pytest assertion


def test_a_run_and_its_monitor_still_list_everything_recorded(feed):
    feed.run(("blocked", "error"), ("good", "ingested"))
    second = feed.run(("blocked", "error"), ("good", "duplicate"))

    rows, total = feed.db.list_items(run_id=second[0].run_id)
    assert total == 2 and {row.id for row in rows} == {item.id for item in second}  # nosec B101 - pytest assertion
    assert feed.db.list_items(job_id=feed.jobs[0].id)[1] == 4  # nosec B101 - pytest assertion


def test_a_queued_article_stays_queued_when_it_is_recorded_again(feed):
    (blocked,) = feed.run(("blocked", "error"))
    feed.db.update_item_flags(blocked.id, queued_for_briefing=True)
    feed.run(("blocked", "error"))

    assert [row.id for row in feed.db.list_items(queued_for_briefing=True)[0]] == [blocked.id]  # nosec B101 - pytest assertion
    assert feed.db.get_item_smart_counts(watchlist_id=feed.lists[0])["queued"] == 1  # nosec B101 - pytest assertion


def test_items_without_an_address_are_never_merged(feed):
    feed.run((None, "error"), (None, "error"))
    assert feed.db.list_items(watchlist_id=feed.lists[0])[1] == 2  # nosec B101 - pytest assertion


def test_long_addresses_that_differ_late_stay_apart(feed):
    long = "x" * 3000
    feed.run((long + "1", "error"), (long + "2", "error"))
    feed.run((long + "1", "error"))
    assert unread(feed) == 2  # nosec B101 - pytest assertion
