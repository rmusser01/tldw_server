"""Updates about the same story, from different feeds, belong together."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Watchlists.stories import group_stories

pytestmark = pytest.mark.unit


def _item(item_id, title, *, feed=None, media=None, published="2026-11-29T10:00:00+00:00"):
    return SimpleNamespace(
        id=item_id,
        title=title,
        source_id=feed or item_id,
        media_id=media,
        published_at=published,
        created_at="2026-11-29T12:00:00+00:00",
    )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("OpenAI releases new reasoning model for developers", "OpenAI releases new reasoning model for developers"),
        ("OpenAI releases new reasoning model for developers", "OpenAI Releases New Reasoning Model for Developers - The Verge"),
        ("OpenAI releases new reasoning model for developers", "OpenAI releases a new reasoning model for all developers"),
        ("Fed raises rates | Reuters", "Fed raises rates – BBC News"),
        ("東京で大規模な停電が発生しました", "東京で大規模な停電が発生しました"),
        ("Jensen Huang Is Back as Nvidia CEO", "Why Trump Put Jensen Huang Back in Charge at Nvidia"),
        (
            "Jensen Huang Apologizes to Nvidia Employees in First All-Hands Since His Return",
            "Jensen Huang Apologizes to Nvidia Employees, Says He Is in Therapy",
        ),
    ],
)
def test_closely_matching_headlines_from_two_feeds_are_one_story(first, second):
    assert group_stories([_item(1, first), _item(2, second)], {}) == [[1, 2]]  # nosec B101 - pytest assertion


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("OpenAI releases new reasoning model for developers", "Anthropic releases new coding model for enterprises"),
        ("Weekly roundup", "Daily roundup"),
        ("What it is like to be at the top of the world", "Why it is hard to be at the top of the charts"),
        ("Jensen Huang Is Back as Nvidia CEO", "Jensen Huang sells Nvidia shares worth millions"),
        ("Breaking news", "Breaking news"),
        ("Apple reports record quarter", "Apple reports weak quarter as iPhone sales fall sharply"),
        (None, None),
        ("", ""),
        ("東京で大規模な停電が発生しました", "大阪で大規模な停電が発生しました"),
    ],
)
def test_different_or_generic_headlines_stay_apart(first, second):
    assert group_stories([_item(1, first), _item(2, second)], {}) == []  # nosec B101 - pytest assertion


def test_repeats_within_one_feed_are_not_a_story():
    title = "OpenAI releases new reasoning model for developers"
    assert group_stories([_item(1, title, feed=7), _item(2, title, feed=7)], {}) == []  # nosec B101 - pytest assertion


def test_headlines_days_apart_are_not_one_story():
    title = "Mayor opens new bridge across the river"
    items = [_item(1, title), _item(2, title, published="2026-11-20T10:00:00+00:00")]
    assert group_stories(items, {}) == []  # nosec B101 - pytest assertion


def test_unreadable_dates_use_the_collection_time():
    title = "Mayor opens new bridge across the river"
    items = [_item(1, title, published="soon"), _item(2, title, published=None)]
    assert group_stories(items, {}) == [[1, 2]]  # nosec B101 - pytest assertion


def test_a_date_without_a_zone_is_read_as_utc():
    title = "Mayor opens new bridge across the river"
    items = [_item(1, title, published="2026-11-29"), _item(2, title)]
    assert group_stories(items, {}) == [[1, 2]]  # nosec B101 - pytest assertion


def test_shared_claim_clusters_join_updates_with_different_headlines():
    items = [
        _item(1, "Rates up again", media=11),
        _item(2, "What the Fed decision means for mortgages", media=12),
        _item(3, "Unrelated gardening tips for winter", media=13),
        _item(4, "Never saved to the library"),
    ]
    clusters = {11: {100, 101}, 12: {101}, 13: {200}}
    assert group_stories(items, clusters) == [[1, 2]]  # nosec B101 - pytest assertion


def test_links_chain_and_keep_the_given_order():
    items = [
        _item(5, "Storm closes airports across the northeast"),
        _item(1, "Mayor opens new bridge across the river", media=1),
        _item(9, "Storm closes airports across northeast"),
        _item(2, "A bridge at last", media=2),
        _item(3, "Mayor opens a new bridge across the river"),
    ]
    assert group_stories(items, {1: {7}, 2: {7}}) == [[5, 9], [1, 2, 3]]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_the_endpoint_groups_the_callers_own_items(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints.watchlists import list_item_stories
    from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.tests.Watchlists.test_watchlist_summaries import seed

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    db = WatchlistsDatabase.for_user(9910)
    seed(db)
    sources, _ = db.list_sources(q=None, tag_names=None, limit=10, offset=0)
    runs, _ = db.list_runs(q=None, limit=1, offset=0)
    ids = [
        db.record_scraped_item(
            run_id=runs[0].id,
            job_id=runs[0].job_id,
            source_id=source.id,
            media_id=media,
            media_uuid=None,
            url=f"https://example.test/{media}",
            title=title,
            summary=None,
            published_at="2026-11-29T10:00:00+00:00",
            tags=[],
            status="ingested",
        ).id
        for source, media, title in zip(
            sources, (21, 22, 23), ("Rates up again", "What the decision means", "Unrelated gardening tips")
        )
    ]
    asked = []

    class MediaDb:
        def list_claim_cluster_ids_for_media(self, media_ids):
            asked.append(sorted(media_ids))
            return {21: {5}, 22: {5}}

    response = await list_item_stories(item_ids=[ids[2], ids[1], ids[0], 999999], db=db, media_db=MediaDb())
    assert response.stories == [[ids[1], ids[0]]]  # nosec B101 - pytest assertion
    assert asked == [[21, 22, 23]]  # nosec B101 - pytest assertion

    class BrokenMediaDb:
        def list_claim_cluster_ids_for_media(self, _media_ids):
            raise DatabaseError("no such table")

    for unavailable in (None, BrokenMediaDb()):
        response = await list_item_stories(item_ids=ids, db=db, media_db=unavailable)
        assert response.stories == []  # nosec B101 - pytest assertion
