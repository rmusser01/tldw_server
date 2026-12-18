"""Patch media keywords through the real endpoint and two independent database sessions."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints.media.item import update_media_keywords
from tldw_Server_API.app.api.v1.schemas.media_request_models import MediaKeywordsUpdateRequest
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.api import fetch_keywords_for_media
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def session(request, tmp_path):
    """Open each request's database in its own thread with the same owner."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None

    @contextmanager
    def open_db():
        with scoped_context(user_id=401):
            db = MediaDatabase(str(tmp_path / "keywords.db"), client_id="401", backend=backend)
            try:
                yield db
            finally:
                db.close_connection()

    return open_db


def apply_delta(db, media_id, mode, *keywords):
    result = asyncio.run(
        update_media_keywords(
            payload=MediaKeywordsUpdateRequest(mode=mode, keywords=list(keywords)),
            media_id=media_id,
            db=db,
            _current_user=SimpleNamespace(id=401),
        )
    )
    assert result.media_id == media_id
    return result.keywords


def events(db):
    return [row["operation"] for row in db.get_sync_log_entries() if row["entity"] == "MediaKeywords"]


@pytest.mark.parametrize(
    "initial, first, second, expected, changes",
    [
        ([], ("add", "A"), ("add", "B"), ["A", "B"], ["link", "link"]),
        (["A", "B"], ("remove", "a"), ("add", "C"), ["B", "C"], ["link", "unlink"]),
        (["A", "B"], ("remove", "A"), ("remove", "B"), [], ["unlink", "unlink"]),
        ([], ("add", "A"), ("add", "A"), ["A"], ["link"]),
    ],
)
def test_concurrent_deltas_serialize_even_when_no_links_exist(session, initial, first, second, expected, changes):
    with session() as db:
        media_id, _, _ = db.add_media_with_keywords(
            title="Keyword races",
            media_type="text",
            content="Item",
            keywords=initial,
            owner_user_id=401,
        )
        previous = len(events(db))

    ready = Barrier(2, timeout=10)

    def writer(operation):
        with session() as db:
            transaction = db.transaction

            @contextmanager
            def start_together(*args, **kwargs):
                # Rendezvous after any stale pre-read, before either writer owns the transaction.
                ready.wait()
                with transaction(*args, **kwargs) as connection:
                    yield connection

            db.transaction = start_together
            return apply_delta(db, media_id, *operation)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(writer, (first, second)))
    with session() as db:
        assert fetch_keywords_for_media(db, media_id) == expected
        assert expected in results
        assert sorted(events(db)[previous:]) == changes
        if first[1] != second[1]:
            assert results[0] != results[1]


def test_set_replaces_and_idempotent_deltas_preserve_casing_and_fts(session):
    with session() as db:
        media_id, _, _ = db.add_media_with_keywords(
            title="Keyword patch",
            media_type="text",
            content="Item",
            keywords=["Straße"],
            owner_user_id=401,
        )
        previous = len(events(db))
        assert apply_delta(db, media_id, "add", "STRASSE", " Beta ", "beta") == ["Beta", "Straße"]
        assert apply_delta(db, media_id, "remove", "strasse", "unknown") == ["Beta"]
        assert apply_delta(db, media_id, "set", "Gamma") == ["Gamma"]
        assert apply_delta(db, media_id, "add", "GAMMA") == ["Gamma"]
        assert apply_delta(db, media_id, "remove", "Beta") == ["Gamma"]
        assert apply_delta(db, media_id, "set") == []
        assert events(db)[previous:] == ["link", "unlink", "unlink", "link", "unlink"]
        assert set(db.fetch_all_keywords()) == {"Beta", "Gamma", "Straße"}
        if db.backend_type == BackendType.SQLITE:
            rows = db.execute_query("SELECT keyword FROM keyword_fts WHERE keyword_fts MATCH 'gamma'").fetchall()
        else:
            rows = db.execute_query(
                "SELECT keyword FROM Keywords WHERE keyword_fts_tsv IS NOT NULL AND keyword='Gamma'"
            ).fetchall()
        assert [row["keyword"] for row in rows] == ["Gamma"]


def test_restored_keyword_with_surviving_link_does_not_emit_another_link(session):
    """Legacy tombstones may still have physical MediaKeywords rows."""
    with session() as db:
        media_id, _, _ = db.add_media_with_keywords(
            title="Restore keyword",
            media_type="text",
            content="Item",
            keywords=["Alpha"],
            owner_user_id=401,
        )
        previous = events(db)
        db.execute_query(
            "UPDATE Keywords SET deleted=?, version=version+1 WHERE keyword=?", (True, "Alpha"), commit=True
        )
        assert apply_delta(db, media_id, "add", "ALPHA") == ["Alpha"]
        assert events(db) == previous
