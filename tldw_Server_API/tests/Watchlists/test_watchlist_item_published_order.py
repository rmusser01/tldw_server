"""Newest first follows publish date, whatever date format a feed uses."""

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.unit

USER_ID = 9711


@pytest.fixture
def items_db(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    db = WatchlistsDatabase.for_user(USER_ID)
    source = db.create_source(
        name="Feed",
        url="https://example.test/feed",
        source_type="rss",
        active=True,
        settings_json=None,
        tags=[],
        group_ids=[],
    )
    job = db.create_job(
        name="Job",
        description=None,
        scope_json="{}",
        schedule_expr=None,
        schedule_timezone="UTC",
        active=True,
        max_concurrency=None,
        per_host_delay_ms=None,
        retry_policy_json=None,
        output_prefs_json="{}",
    )
    run = db.create_run(job.id, status="succeeded")

    def record(title, published_at):
        return db.record_scraped_item(
            run_id=run.id,
            job_id=job.id,
            source_id=source.id,
            media_id=None,
            media_uuid=None,
            url=f"https://example.test/{title}",
            title=title,
            summary=None,
            published_at=published_at,
            tags=[],
            status="ingested",
        )

    return db, record


def titles(db, sort):
    return [item.title for item in db.list_items(sort=sort)[0]]


@pytest.mark.parametrize(
    ("raw", "stored"),
    [
        ("Fri, 27 Nov 2026 14:02:00 +0000", "2026-11-27T14:02:00+00:00"),
        ("Fri, 27 Nov 2026 06:02:00 PST", "2026-11-27T14:02:00+00:00"),
        ("2026-11-27T14:02:00Z", "2026-11-27T14:02:00+00:00"),
        ("2026-11-27T16:02:00+02:00", "2026-11-27T14:02:00+00:00"),
        ("2026-11-27", "2026-11-27T00:00:00+00:00"),
        ("yesterday-ish", None),
        ("", None),
        (None, None),
    ],
)
def test_publish_dates_are_stored_as_utc_iso(items_db, raw, stored):
    _, record = items_db
    assert record("item", raw).published_at == stored  # nosec B101 - pytest assertion


def test_published_order_is_chronological_across_date_formats(items_db):
    db, record = items_db
    # Feeds list newest first, so collection order is the reverse of publish order.
    record("newest", "Sat, 28 Nov 2026 09:00:00 +0000")
    record("middle", "2026-11-20T12:00:00Z")
    record("oldest", "Tue, 13 Oct 2026 23:24:53 +0000")

    assert titles(db, "published_desc") == ["newest", "middle", "oldest"]  # nosec B101 - pytest assertion
    assert titles(db, "published_asc") == ["oldest", "middle", "newest"]  # nosec B101 - pytest assertion


def test_unread_first_orders_each_group_by_publish_date(items_db):
    db, record = items_db
    read = record("read", "Sat, 28 Nov 2026 10:00:00 +0000")
    record("newer", "Sat, 28 Nov 2026 09:00:00 +0000")
    record("older", "Mon, 16 Nov 2026 09:00:00 +0000")
    db.update_item_flags(read.id, reviewed=True)

    assert titles(db, "unread_first") == ["newer", "older", "read"]  # nosec B101 - pytest assertion


def store_raw_date(db, item, text):
    """Put back what releases before publish-date normalization stored."""
    db.backend.execute("UPDATE scraped_items SET published_at = ? WHERE id = ?", (text, item.id))


def test_dates_stored_before_normalization_are_converted_once_on_open(items_db):
    db, record = items_db
    newest = record("newest", None)
    oldest = record("oldest", None)
    store_raw_date(db, newest, "Sat, 28 Nov 2026 09:00:00 +0000")
    store_raw_date(db, oldest, "Tue, 13 Oct 2026 23:24:53 +0000")
    record("middle", "2026-11-20T12:00:00Z")

    db._ensure_schema_and_tag_identity()

    assert titles(db, "published_desc") == ["newest", "middle", "oldest"]  # nosec B101 - pytest assertion
    assert db.get_item(oldest.id).published_at == "2026-10-13T23:24:53+00:00"  # nosec B101 - pytest assertion


def test_unreadable_dates_fall_back_to_collection_time(items_db):
    db, record = items_db
    legacy = record("legacy", None)
    record("future-dated", "2999-01-01T00:00:00Z")
    record("old", "2001-01-01T00:00:00Z")
    store_raw_date(db, legacy, "yesterday-ish")

    db._ensure_schema_and_tag_identity()

    assert titles(db, "published_desc") == ["future-dated", "legacy", "old"]  # nosec B101 - pytest assertion
