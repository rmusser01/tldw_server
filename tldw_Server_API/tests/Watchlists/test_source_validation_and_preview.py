from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.Watchlists.source_validation import (
    ForumSourcesDisabledError,
    SourceValidationError,
    create_or_attach_source_non_clobbering,
    normalize_and_validate_source_url,
    validate_group_parent,
    validate_http_url,
    validate_source_settings,
)


def _make_shared_dbs(tmp_path, *user_ids: str) -> list[WatchlistsDatabase]:
    backend = DatabaseBackendFactory.create_backend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "shared_watchlists.db"))
    )
    return [WatchlistsDatabase(user_id=uid, backend=backend) for uid in user_ids]


@pytest.mark.unit
def test_validate_http_url_accepts_http_https_and_rejects_unsafe_schemes() -> None:
    assert validate_http_url("http://example.com/feed") == "http://example.com/feed"
    assert validate_http_url("  https://example.com/rss.xml  ") == "https://example.com/rss.xml"
    for bad in (
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://example.com/feed",
        "",
        "   ",
        "not-a-url",
        "https://",
        "https:///missing-host",
        "http://:80",
    ):
        with pytest.raises(SourceValidationError):
            validate_http_url(bad)


@pytest.mark.unit
def test_normalize_and_validate_source_url_youtube_and_forum(monkeypatch: pytest.MonkeyPatch) -> None:
    canonical, normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/channel/UC12345", "rss"
    )
    assert canonical == "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345"
    assert normalized is True

    pl_canonical, pl_normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/playlist?list=PL999", "rss"
    )
    assert pl_canonical == "https://www.youtube.com/feeds/videos.xml?playlist_id=PL999"
    assert pl_normalized is True

    user_canonical, user_normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/user/GoogleDevelopers", "rss"
    )
    assert user_canonical == "https://www.youtube.com/feeds/videos.xml?user=GoogleDevelopers"
    assert user_normalized is True

    already_canonical, already_normalized = normalize_and_validate_source_url(
        "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345", "rss"
    )
    assert already_canonical == "https://www.youtube.com/feeds/videos.xml?channel_id=UC12345"
    assert already_normalized is False

    with pytest.raises(SourceValidationError, match="invalid_youtube_rss_url"):
        normalize_and_validate_source_url("https://www.youtube.com/watch?v=abc", "rss")

    monkeypatch.delenv("WATCHLIST_FORUMS_ENABLED", raising=False)
    with pytest.raises(ForumSourcesDisabledError, match="forum_sources_disabled"):
        normalize_and_validate_source_url("https://forum.example.com", "forum")

    monkeypatch.setenv("WATCHLIST_FORUMS_ENABLED", "true")
    forum_url, forum_normalized = normalize_and_validate_source_url("https://forum.example.com", "forum")
    assert forum_url == "https://forum.example.com"
    assert forum_normalized is False

    with pytest.raises(SourceValidationError, match="invalid_source_type"):
        normalize_and_validate_source_url("https://example.com/feed.xml", "podcast")


@pytest.mark.unit
def test_validate_source_settings_bounds_list_url_and_selectors() -> None:
    assert validate_source_settings(None) == {}
    with pytest.raises(SourceValidationError, match="settings_must_be_object"):
        validate_source_settings(["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(SourceValidationError, match="settings_too_large"):
        validate_source_settings({"blob": "x" * 20000}, max_bytes=16384)
    with pytest.raises(SourceValidationError, match="scrape_rules_must_be_object"):
        validate_source_settings({"scrape_rules": "invalid"})
    with pytest.raises(SourceValidationError):
        validate_source_settings({"scrape_rules": {"list_url": "file:///etc/hosts"}})
    with pytest.raises(SourceValidationError):
        validate_source_settings({"scrape_rules": {"list_url": "javascript:alert(1)"}})
    with pytest.raises(SourceValidationError, match="invalid_scrape_rules"):
        validate_source_settings({"scrape_rules": {"entry_selector": "xpath://div[[["}})

    valid_settings = {"scrape_rules": {"list_url": "https://example.com/list", "entry_selector": "css:article"}}
    assert validate_source_settings(valid_settings) == valid_settings


@pytest.mark.unit
def test_validate_group_parent_ownership_cycle_and_clear(tmp_path) -> None:
    db1, db2 = _make_shared_dbs(tmp_path, "1", "2")
    g1 = db1.create_group("Root", None, None)
    g2 = db1.create_group("Child", None, g1.id)
    g3 = db1.create_group("Grandchild", None, g2.id)
    other = db2.create_group("OtherUser", None, None)

    assert validate_group_parent(db1, group_id=g2.id, parent_group_id=g1.id) == g1.id
    assert validate_group_parent(db1, group_id=g2.id, parent_group_id=None) is None

    with pytest.raises(SourceValidationError, match="group_self_parent"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g1.id)
    with pytest.raises(SourceValidationError, match="group_parent_cycle"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g2.id)
    with pytest.raises(SourceValidationError, match="group_parent_cycle"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=g3.id)
    with pytest.raises(KeyError, match="parent_group_not_found"):
        validate_group_parent(db1, group_id=g1.id, parent_group_id=other.id)

    renamed = db1.update_group(g2.id, {"name": "Child Renamed"})
    assert renamed.name == "Child Renamed"
    assert renamed.parent_group_id == g1.id

    cleared = db1.update_group(g2.id, {"parent_group_id": None})
    assert cleared.parent_group_id is None


@pytest.mark.unit
def test_create_or_attach_source_non_clobbering_merges_metadata(tmp_path) -> None:
    (db,) = _make_shared_dbs(tmp_path, "1")
    wl1 = db.create_watchlist(name="WL 1")
    wl2 = db.create_watchlist(name="WL 2")
    g1 = db.create_group("G1", None, None)
    g2 = db.create_group("G2", None, None)

    row1, created1 = create_or_attach_source_non_clobbering(
        db,
        name="Feed A",
        url="https://example.com/feed.xml",
        source_type="rss",
        tags=["tech"],
        group_ids=[g1.id],
        watchlist_id=wl1.id,
    )
    assert created1 is True
    assert set(row1.tags) == {"tech"}
    assert set(db.get_source_group_ids(row1.id)) == {g1.id}

    row2, created2 = create_or_attach_source_non_clobbering(
        db,
        name="Feed A Duplicate",
        url="https://example.com/feed.xml",
        source_type="rss",
        tags=["ai"],
        group_ids=[g2.id],
        watchlist_id=wl2.id,
    )
    assert created2 is False
    assert row2.id == row1.id
    assert set(row2.tags) == {"tech", "ai"}
    assert set(db.get_source_group_ids(row2.id)) == {g1.id, g2.id}
    assert set(db.list_source_watchlist_ids(row2.id)) == {wl1.id, wl2.id}
