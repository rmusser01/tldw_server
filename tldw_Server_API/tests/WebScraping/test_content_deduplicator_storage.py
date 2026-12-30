"""Tests for content dedupe persistence safety and compatibility behavior."""

import json
import pickle
from datetime import datetime

import pytest

from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import ContentDeduplicator


def _sample_hash_map():
    return {
        "deadbeef": {
            "url": "https://example.com",
            "title": "Example",
            "first_seen": datetime.now().isoformat(),
            "last_seen": datetime.now().isoformat(),
        }
    }


def test_content_deduplicator_persists_incrementally(tmp_path):
    storage_path = tmp_path / "content_hashes.json"
    deduplicator = ContentDeduplicator(storage_path=storage_path)

    deduplicator.add_content("https://example.com/page", "Example Content", "Example Title")
    deduplicator.flush()

    assert not storage_path.exists()
    assert deduplicator.storage_path.exists()
    restored = ContentDeduplicator(storage_path)
    assert restored.is_duplicate("https://example.com/other", "Example Content")
    assert not restored.is_duplicate("https://example.com/page", "Example Content")


def test_legacy_pickle_hashes_not_loaded_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES", raising=False)
    json_path = tmp_path / "content_hashes.json"
    legacy_pickle_path = tmp_path / "content_hashes.pkl"

    with open(legacy_pickle_path, "wb") as f:
        pickle.dump(_sample_hash_map(), f)

    deduplicator = ContentDeduplicator(storage_path=json_path)
    assert deduplicator.lookup("deadbeef") is None


def test_legacy_pickle_hashes_migrate_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES", "true")
    json_path = tmp_path / "content_hashes.json"
    legacy_pickle_path = tmp_path / "content_hashes.pkl"
    expected = _sample_hash_map()

    with open(legacy_pickle_path, "wb") as f:
        pickle.dump(expected, f)

    deduplicator = ContentDeduplicator(storage_path=json_path)

    assert deduplicator.lookup("deadbeef") == expected["deadbeef"]
    monkeypatch.delenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES")
    assert ContentDeduplicator(json_path).lookup("deadbeef") == expected["deadbeef"]
    assert not json_path.exists()


def test_legacy_pickle_hashes_reject_disallowed_globals(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES", "true")
    json_path = tmp_path / "content_hashes.json"
    legacy_pickle_path = tmp_path / "content_hashes.pkl"

    class _Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    with open(legacy_pickle_path, "wb") as f:
        pickle.dump(_Evil(), f)

    deduplicator = ContentDeduplicator(storage_path=json_path)
    assert deduplicator.lookup("deadbeef") is None
    assert not json_path.exists()


def test_independent_scrapers_do_not_overwrite_history_on_flush(tmp_path):
    path = tmp_path / "history.json"
    left, right = ContentDeduplicator(path), ContentDeduplicator(path)
    left.add_content("one", "first")
    right.add_content("two", "second")
    left.flush()
    reopened = ContentDeduplicator(path)
    assert reopened.is_duplicate("other", "first")
    assert reopened.is_duplicate("other", "second")


def test_first_seen_is_preserved_on_refresh_and_other_urls(tmp_path):
    cache = ContentDeduplicator(tmp_path / "history.json")
    cache.add_content("a", "Mixed  CASE", "first")
    digest = cache.compute_hash("mixed case")
    first = cache.lookup(digest)
    assert not cache.check_and_record("a", "MIXED  case", "updated")
    assert cache.check_and_record("b", "mixed case", "different")
    current = cache.lookup(digest)
    assert current is not None and first is not None
    assert current["url"] == "a"
    assert current["title"] == "updated"
    assert current["first_seen"] == first["first_seen"] == first["last_seen"]
    assert current["last_seen"] >= current["first_seen"]
    assert cache.lookup(digest, owner="another") is None


def test_concurrent_claims_of_same_digest_have_one_original_url(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / "history.json"
    barrier = Barrier(4)

    def claim(url):
        cache = ContentDeduplicator(path)
        barrier.wait(timeout=5)
        return cache.check_and_record(url, "same content", owner="11")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(claim, ("a", "b", "c", "d")))
    assert sorted(results) == [False, True, True, True]
    cache = ContentDeduplicator(path)
    claimed = cache.lookup(cache.compute_hash("same content"), owner="11")
    assert claimed is not None and claimed["url"] == "abcd"[results.index(False)]


def test_json_import_is_unowned_bounded_and_not_replayed(tmp_path):
    path = tmp_path / "history.json"
    cache = ContentDeduplicator(path, max_entries=2)
    digest = cache.compute_hash("historical")
    record = _sample_hash_map()["deadbeef"]
    payload = json.dumps({digest: record, "bad": None, "invalid": {"title": "no url"}})
    path.write_text(payload)
    cache = ContentDeduplicator(path, max_entries=2)
    assert cache.lookup(digest) == record
    assert cache.lookup("invalid") is None
    assert cache.lookup(digest, owner="11") is None
    assert not cache.check_and_record("owner-url", "historical", owner="11")
    for value in ("a", "b"):
        cache.add_content(value, value)
    reopened = ContentDeduplicator(path, max_entries=2)
    assert reopened.lookup(digest) is None
    claimed = reopened.lookup(digest, owner="11")
    assert claimed is not None and claimed["url"] == "owner-url"
    assert reopened.is_duplicate("other", "a")
    assert path.read_text() == payload


def test_indexed_page_work_does_not_grow_with_history(tmp_path, monkeypatch):
    """Count SQLite virtual machine operations rather than depending on timing."""
    import sqlite3

    connect = sqlite3.connect
    inserts = steps = 0

    def instrument(path, **kwargs):
        conn = connect(path, **kwargs)

        def trace(statement):
            nonlocal inserts
            if statement.startswith("INSERT INTO fingerprints"):
                inserts += 1

        def progress():
            nonlocal steps
            steps += 1
            return 0

        conn.set_trace_callback(trace)
        conn.set_progress_handler(progress, 1)
        return conn

    monkeypatch.setattr(sqlite3, "connect", instrument)
    cache = ContentDeduplicator(tmp_path / "history.json")
    cache.add_content("seed", "seed")
    inserts = steps = 0
    for page in range(32):
        cache.add_content(str(page), str(page))
    initial = steps
    steps = 0
    for page in range(32, 160):
        cache.add_content(str(page), str(page))
    assert inserts == 160
    assert 0 < steps <= 5 * initial


def test_late_pickle_import_never_replaces_live_observations(tmp_path, monkeypatch):
    monkeypatch.delenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES", raising=False)
    path = tmp_path / "history.json"
    cache = ContentDeduplicator(path, max_entries=2)
    source = _sample_hash_map()
    source[cache.compute_hash("seed")] = source["deadbeef"]
    path.with_suffix(".pkl").write_bytes(pickle.dumps(source))
    cache.add_content("current", "seed")
    monkeypatch.setenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES", "true")
    reopened = ContentDeduplicator(path, max_entries=2)
    assert reopened.lookup("deadbeef") == source["deadbeef"]
    assert not reopened.is_duplicate("current", "seed")
    reopened.add_content("another", "another")
    assert reopened.lookup("deadbeef") is None
    assert reopened.is_duplicate("other", "seed")


def test_owner_qualified_touch_is_isolated(tmp_path):
    cache = ContentDeduplicator(tmp_path / "history.json")
    for owner in ("", "1", "2"):
        cache.add_content("source", "body", owner=owner)
    digest = cache.compute_hash("body")
    initial = cache.lookup(digest, owner="1")
    assert cache.lookup(digest) is None
    cache.update_seen(digest, owner="2")
    assert cache.lookup(digest, owner="1") == initial
    with pytest.raises(ValueError, match="positive"):
        ContentDeduplicator(tmp_path / "history.json", max_entries=0)


def test_smaller_limit_expires_old_claims_before_the_first_lookup(tmp_path):
    """A restart with a lower limit must not keep suppressing evicted content."""
    path = tmp_path / "history.json"
    cache = ContentDeduplicator(path, max_entries=3)
    for owner in ("one", "two", "three"):
        for page in ("a", "b", "c"):
            cache.add_content(page, page, owner=owner)

    smaller = ContentDeduplicator(path, max_entries=2)
    assert not smaller.is_duplicate("new-url", "a", owner="one")
    assert smaller.is_duplicate("new-url", "b", owner="one")
    assert cache.is_duplicate("new-url", "a", owner="two")
    assert not smaller.check_and_record("new-url", "a", owner="two")
    assert smaller.lookup(smaller.compute_hash("b"), owner="two") is None
    assert smaller.is_duplicate("new-url", "c", owner="two")
    smaller.update_seen(smaller.compute_hash("a"), owner="three")
    reopened = ContentDeduplicator(path, max_entries=3)
    assert reopened.lookup(reopened.compute_hash("a"), owner="three") is None
    assert not reopened.is_duplicate("new-url", "a", owner="one")
    assert not reopened.is_duplicate("new-url", "a", owner="two")


def test_deferred_import_after_evictions_retains_the_newest_legacy_entry(tmp_path):
    """Earlier evictions must not leave empty positions between old and live records."""
    path = tmp_path / "history.json"
    path.write_text("[]", encoding="utf-8")
    cache = ContentDeduplicator(path, max_entries=2)
    for page in ("a", "b", "c", "d", "e"):
        cache.add_content(page, page)

    row = _sample_hash_map()["deadbeef"]
    path.write_text(json.dumps({"older": row, "newer": row}), encoding="utf-8")
    reopened = ContentDeduplicator(path, max_entries=4)
    assert reopened.lookup("older") == row
    assert reopened.lookup("newer") == row
    reopened.add_content("f", "f")
    assert reopened.lookup("older") is None
    assert reopened.lookup("newer") == row
    assert all(reopened.is_duplicate("other", page) for page in ("d", "e", "f"))


def test_sqlite_path_migrates_sibling_json_and_handles_truncated_pickle(tmp_path, monkeypatch):
    """Passing a .sqlite3 path still imports sibling .json, and truncated .pkl fails safely."""
    json_path = tmp_path / "content_hashes.json"
    sqlite_path = tmp_path / "content_hashes.sqlite3"
    row = _sample_hash_map()["deadbeef"]
    json_path.write_text(json.dumps({"deadbeef": {**row, "title": None}}), encoding="utf-8")

    cache = ContentDeduplicator(sqlite_path)
    loaded = cache.lookup("deadbeef")
    assert loaded is not None and loaded["title"] == ""

    monkeypatch.setenv("WEBSCRAPER_ALLOW_LEGACY_PICKLE_HASHES", "true")
    truncated = tmp_path / "broken.pkl"
    truncated.write_bytes(b"")
    broken_cache = ContentDeduplicator(tmp_path / "broken.json")
    assert broken_cache.lookup("deadbeef") is None


def test_apply_dedup_fails_open_on_corrupt_sqlite_cache(tmp_path):
    """A corrupt disposable fingerprint cache must not break enhanced article extraction."""
    from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import EnhancedWebScraper

    corrupt_db = tmp_path / "content_hashes.sqlite3"
    corrupt_db.write_bytes(b"not a valid sqlite database header")
    scraper = object.__new__(EnhancedWebScraper)
    scraper.deduplicator = ContentDeduplicator(corrupt_db)
    article = {"url": "https://example.com/a", "content": "hello", "title": "A", "extraction_successful": True}
    assert scraper._apply_dedup("https://example.com/a", article, owner="1") is article
