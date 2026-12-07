"""Real note saves and deterministic work bounds for Web Clipper keyword filing."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError
from tldw_Server_API.app.core.WebClipper import service as clipper
from tldw_Server_API.app.core.WebClipper.schemas import WebClipperSaveRequest

pytestmark = pytest.mark.integration


@pytest.fixture
def db(tmp_path):
    database = CharactersRAGDB(str(tmp_path / "clips.db"), client_id="clipper")
    try:
        yield database
    finally:
        database.close_connection()


def save(db, clip_id, keywords):
    request = WebClipperSaveRequest.model_validate(
        {
            "clip_id": clip_id,
            "clip_type": "article",
            "source_url": "https://example.org/story",
            "source_title": "An article",
            "destination_mode": "note",
            "note": {"keywords": keywords},
            "content": {"visible_body": "A clipped article."},
        }
    )
    return clipper.WebClipperService(db=db, user_id=1).save_clip(request)


@pytest.mark.parametrize("size", [16, 64])
def test_repeat_save_uses_linear_membership_work_and_no_writes(db, monkeypatch, size):
    keywords = [f"Keyword {i}" for i in range(size)]
    assert save(db, "again", keywords).status == "saved"
    work = Counter()

    class CountedID(int):
        def __eq__(self, other):
            work["equal"] += 1
            return super().__eq__(other)

        def __hash__(self):
            work["hash"] += 1
            return super().__hash__()

    reconcile = clipper.WebClipperService._sync_keywords

    def count_reconciliation(service, *args):
        # Only instrument ID conversions within keyword reconciliation itself.
        with patch.object(clipper, "int", CountedID, create=True):
            return reconcile(service, *args)

    monkeypatch.setattr(clipper.WebClipperService, "_sync_keywords", count_reconciliation)
    for method_name in (
        "get_keywords_for_note",
        "get_keyword_by_text",
        "add_keyword",
        "link_note_to_keyword",
        "unlink_note_from_keyword",
    ):
        original = getattr(db, method_name)

        def count_call(*args, name=method_name, call=original):
            work[name] += 1
            return call(*args)

        monkeypatch.setattr(db, method_name, count_call)

    result = save(db, "again", list(reversed(keywords)))
    assert result.status == "saved", result.warnings
    assert work["get_keywords_for_note"] == 1
    assert not any(
        work[key] for key in ("get_keyword_by_text", "add_keyword", "link_note_to_keyword", "unlink_note_from_keyword")
    )
    assert work["equal"] + work["hash"] <= 6 * size


def test_normalized_reconciliation_preserves_first_spelling_link_order_and_stale_unlinks(db, monkeypatch):
    assert save(db, "editing", ["Stale", "Café"]).status == "saved"
    shared = db.add_keyword("Straße")
    linked = []
    link = db.link_note_to_keyword

    def track_link(note_id, keyword_id):
        linked.append(db.get_keyword_by_id(keyword_id)["keyword"])
        return link(note_id, keyword_id)

    monkeypatch.setattr(db, "link_note_to_keyword", track_link)
    result = save(db, "editing", ["CAFE\u0301", " STRASSE ", "Straße", " First ", "FIRST", "  "])
    assert result.status == "saved", result.warnings
    rows = {row["keyword"]: row["id"] for row in db.get_keywords_for_note(result.note_id)}
    assert set(rows) == {"Café", "Straße", "First"}
    assert rows["Straße"] == shared
    assert linked == ["Straße", "First"]
    assert db.get_keyword_by_text("Stale") is not None


def race_two_saves(first, second, clip_ids):
    both_missing = Barrier(2)

    def writer(connection, clip_id):
        lookup = connection.get_keyword_by_text
        initial = True

        def rendezvous(text):
            nonlocal initial
            found = lookup(text)
            if initial:
                initial = False
                assert found is None
                both_missing.wait(timeout=10)
            return found

        try:
            with patch.object(connection, "get_keyword_by_text", rendezvous):
                return save(connection, clip_id, ["Shared"])
        finally:
            connection.close_connection()

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(writer, connection, key) for connection, key in zip((first, second), clip_ids, strict=True)
        ]
        return [future.result(timeout=20) for future in futures]


@pytest.mark.parametrize("clip_ids", [("one", "two"), ("one", "one")])
def test_concurrent_first_saves_share_one_new_keyword_without_warnings(db, clip_ids):
    handles = [CharactersRAGDB(db.db_path_str, client_id=db.client_id) for _ in clip_ids]
    results = race_two_saves(*handles, clip_ids)
    global_id = db.get_keyword_by_text("Shared")["id"]
    assert len({result.note_id for result in results}) == len(set(clip_ids))
    for result in results:
        assert result.status == "saved", result.warnings
        assert result.warnings == []
        assert [row["id"] for row in db.get_keywords_for_note(result.note_id)] == [global_id]


@pytest.mark.parametrize(
    "failure",
    [
        ConflictError("unresolved conflict"),
        UniqueConstraintError("unresolved constraint"),
        CharactersRAGDBError("disk write failed"),
    ],
)
def test_unresolved_create_errors_keep_per_term_warnings_and_other_links(db, monkeypatch, failure):
    create = db.add_keyword

    def fail_one(text):
        if text == "Unavailable":
            raise failure
        return create(text)

    monkeypatch.setattr(db, "add_keyword", fail_one)
    result = save(db, "errors", ["Unavailable", "Available"])
    assert result.status == "saved_with_warnings"
    assert result.warnings == [f"Keyword 'Unavailable' could not be linked: {failure}"]
    assert [row["keyword"] for row in db.get_keywords_for_note(result.note_id)] == ["Available"]


@pytest.mark.postgres
def test_postgres_concurrent_first_saves_use_only_the_current_owners_keyword(pg_restricted_backend):
    other = CharactersRAGDB(":memory:", client_id="90", backend=pg_restricted_backend)
    first = CharactersRAGDB(":memory:", client_id="1", backend=pg_restricted_backend)
    second = CharactersRAGDB(":memory:", client_id="1", backend=pg_restricted_backend)
    try:
        foreign_id = other.add_keyword("Shared")
        results = race_two_saves(first, second, ("one", "two"))
        owned_id = first.get_keyword_by_text("Shared")["id"]
        assert foreign_id != owned_id
        for result in results:
            assert result.status == "saved", result.warnings
            assert [row["id"] for row in first.get_keywords_for_note(result.note_id)] == [owned_id]
            assert other.get_keywords_for_note(result.note_id) == []
    finally:
        for handle in (other, first, second):
            handle.close_connection()


def test_link_and_removal_failures_preserve_individual_warnings(db, monkeypatch):
    saved = save(db, "warnings", ["Old"])
    assert saved.status == "saved"
    db.add_keyword("New")

    def fail_link(*args):
        raise CharactersRAGDBError("link denied")

    def fail_unlink(*args):
        raise CharactersRAGDBError("unlink denied")

    monkeypatch.setattr(db, "link_note_to_keyword", fail_link)
    monkeypatch.setattr(db, "unlink_note_from_keyword", fail_unlink)
    result = save(db, "warnings", ["New", "NEW"])
    assert result.status == "saved_with_warnings"
    assert result.warnings == [
        "Keyword 'New' could not be linked: link denied",
        "Keyword 'Old' could not be removed: unlink denied",
    ]
    assert [row["keyword"] for row in db.get_keywords_for_note(result.note_id)] == ["Old"]
