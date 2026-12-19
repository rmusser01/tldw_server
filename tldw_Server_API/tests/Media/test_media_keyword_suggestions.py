"""Exercise suggestion ordering, literal matches and database row transfer over HTTP."""

from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import listing
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db import api as media_api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime.rows import BackendCursorAdapter
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession


@contextmanager
def _suggestion_client(db):
    app = FastAPI()
    app.include_router(listing.router, prefix="/api/v1/media")
    session = MediaDbSession(str(db.db_path_str), "13516", db)
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: session
    with TestClient(app) as client:
        yield client


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.integration, pytest.mark.postgres])])
def suggestion_db(request, tmp_path):
    backend = None
    db = None
    try:
        if request.param == "postgres":
            backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = MediaDatabase(db_path=str(tmp_path / "keywords.db"), client_id="13516", backend=backend)
        yield db
    finally:
        if db is not None:
            db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.integration
def test_keyword_suggestions_transfer_only_the_page(suggestion_db, monkeypatch):
    db = suggestion_db
    with db.transaction() as conn:
        conn.execute(
            """
            WITH RECURSIVE numbers(n) AS (
                SELECT 1 UNION ALL SELECT n+1 FROM numbers WHERE n < 100001
            )
            INSERT INTO Keywords (keyword, uuid, last_modified, client_id, deleted)
            SELECT CASE n WHEN 99998 THEN 'Éclair-sparse' WHEN 99999 THEN 'z-needle' WHEN 100000 THEN 'Needle'
                          WHEN 100001 THEN 'needle-deleted' ELSE 'filler' || substr(CAST(1000000 + n AS TEXT), 2) END,
                   'kw' || CAST(n AS TEXT), CURRENT_TIMESTAMP, '13516', n = 100001
            FROM numbers
            """
        )
    # Preserve the native collation, which may sort accented terms before filler rows.
    ordered = db.fetch_all_keywords()
    assert len(ordered) == 100_000

    # Count the rows already materialized by the native DB driver, before any
    # API filtering or slicing. A statement count alone would miss overfetch.
    transferred = []
    init_cursor = BackendCursorAdapter.__init__

    def count_rows(cursor, result):
        transferred.append(len(result.rows))
        init_cursor(cursor, result)

    monkeypatch.setattr(BackendCursorAdapter, "__init__", count_rows)
    with _suggestion_client(db) as client:
        for params, expected in (
            ({}, ordered[:100]),
            ({"limit": 1}, ordered[:1]),
            ({"query": "  ", "limit": 500}, ordered[:500]),
            ({"query": "Needle", "limit": 1}, ["Needle"]),
            ({"query": "Needle", "limit": 500}, ["Needle", "z-needle"]),
            ({"query": "écl", "limit": 500}, ["Éclair-sparse"]),
            ({"query": "absent", "limit": 500}, []),
        ):
            transferred.clear()
            response = client.get("/api/v1/media/keywords", params=params)
            assert response.status_code == 200, response.text
            assert response.json() == {"keywords": expected}, params
            assert transferred and sum(transferred) == len(expected), (params, transferred)


def test_keyword_suggestions_preserve_literal_substrings_and_native_order(suggestion_db):
    db = suggestion_db
    with _suggestion_client(db) as client:
        response = client.get("/api/v1/media/keywords")
        assert response.json() == {"keywords": []}

        for name in (
            "bÉclair",
            "ÉCLAIR-z",
            "éclair-A",
            "STRASSE",
            "aStraße",
            "Kelvin-tag",
            "e\u0301-acute",
            "%_mark",
            r"under\score",
            "other%tag",
            "_u",
            "A1",
            "a2",
            "İstanbul",
            "xİ-drop",
            "ΟΣ-tail",
            "ΟΣΑ-continue",
            "A'Σ-end",
            "BΣ'X-continue",
            "DΣͅx-combining",
            "ⅻΣ-roman",
            "x𐐀-deseret",
        ):
            db.add_keyword(name)
        db.add_keyword("ÉCLAIR-deleted")
        db.soft_delete_keyword("ÉCLAIR-deleted")
        ordered = db.fetch_all_keywords()
        for query in (
            "",
            "ÉCL",
            "é",
            "e\u0301",
            "\x00",
            "kelvin",
            "%",
            "_",
            "%_",
            "\\",
            "strass",
            "ße",
            "absent",
            "i",
            "i\u0307",
            "\u0307",
            "i\u0307st",
            "σ",
            "ς",
            "ΟΣ",
            "οσ",
            "'ς",
            "σ'",
            "σ\u0345",
            "𐐨",
        ):
            needle = query.lower()
            matches = [name for name in ordered if needle in name.lower()]
            matches.sort(key=lambda name: not name.lower().startswith(needle))
            response = client.get("/api/v1/media/keywords", params={"query": query})
            assert response.status_code == 200, response.text
            assert response.json() == {"keywords": matches}, (db.backend_type, query)


@pytest.mark.asyncio
async def test_keyword_read_yields_event_loop_and_isolates_request_connection(suggestion_db, monkeypatch):
    import asyncio
    from threading import Event, get_ident

    import httpx

    db = suggestion_db
    db.add_keyword("science")
    session = MediaDbSession(str(db.db_path_str), "13516", db)
    app = FastAPI()
    app.include_router(listing.router, prefix="/api/v1/media")
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: session
    original = media_api.search_keywords
    started, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()
    worker_transactions = []
    worker_releases = []
    if db.backend_type.value == "sqlite":
        release_owner, method = db.backend.get_pool(), "clear_thread_local_connection"
    else:
        release_owner, method = db, "release_context_connection"
    original_release = getattr(release_owner, method)

    def record_release():
        worker_releases.append(get_ident())
        return original_release()

    monkeypatch.setattr(release_owner, method, record_release)

    def gated_read(*args, **kwargs):
        worker_transactions.append((get_ident(), db._txn_conn_var.get(), db._persistent_conn_var.get()))
        loop.call_soon_threadsafe(started.set)
        if not release.wait(3):
            raise RuntimeError("The event loop could not advance while the keyword read was active")
        return original(*args, **kwargs)

    monkeypatch.setattr(media_api, "search_keywords", gated_read)
    request_connection = object()
    token = db._persistent_conn_var.set(request_connection)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            request = asyncio.create_task(client.get("/api/v1/media/keywords", params={"query": "SCI"}))
            try:
                await asyncio.wait_for(started.wait(), 5)
                assert not request.done()  # nosec B101
            finally:
                release.set()
                response = await request
        assert response.json() == {"keywords": ["science"]}  # nosec B101
        assert worker_transactions == [(worker_releases[0], None, None)]  # nosec B101
        assert len(worker_releases) == 1 and worker_releases[0] != get_ident()  # nosec B101
        assert db._persistent_conn_var.get() is request_connection  # nosec B101
    finally:
        db._persistent_conn_var.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(("storage", "wrapped"), [("memory", False), ("memory", True), ("file", False)])
async def test_keyword_read_keeps_private_or_caller_owned_transaction(storage, wrapped, tmp_path, monkeypatch):
    from threading import get_ident

    path = ":memory:" if storage == "memory" else str(tmp_path / "transaction.db")
    db = MediaDatabase(db_path=path, client_id="13516")
    handle = MediaDbSession(path, "13516", db) if wrapped else db
    threads = []
    original = media_api.search_keywords

    def trace_thread(*args, **kwargs):
        threads.append(get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(media_api, "search_keywords", trace_thread)
    try:
        db.add_keyword("Visible")
        with pytest.raises(InterruptedError), db.transaction() as conn:
            conn.execute("UPDATE Keywords SET version=version+1, keyword='VisiblePending' WHERE keyword='Visible'")
            result = await listing.list_media_keywords(query="visible", limit=10, db=handle)
            assert result == {"keywords": ["VisiblePending"]}  # nosec B101
            assert threads == [get_ident()]  # nosec B101
            raise InterruptedError("roll back fixture change")
        assert db.fetch_all_keywords() == ["Visible"]  # nosec B101
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_wrapped_legacy_keyword_reader_without_native_backend():
    from types import SimpleNamespace

    reader = SimpleNamespace(fetch_all_keywords=lambda: ["one", "two"])
    session = MediaDbSession("", "13516", reader)
    assert await listing.list_media_keywords(query="tw", limit=1, db=session) == {"keywords": ["two"]}  # nosec B101


@pytest.mark.postgres
@pytest.mark.parametrize(
    ("encoding", "names", "queries"),
    [
        ("LATIN1", ("ÉCLAIR", "title", "kelvin", "needle"), ("i", "k", "écl", "needle", "λ")),
        ("LATIN5", ("İstanbul", "Istanbul", "xİ-tail"), ("İs", "is", "\u0307", "i", "i-")),
        ("WIN1253", ("Α'Σ-tail", "ΒΣ'Χ-next", "ΔΣ-end"), ("σ", "ς", "Σ", "'ς", "σ'")),
    ],
)
def test_keyword_suggestions_through_limited_postgres_encoding(pg_database_config, tmp_path, encoding, names, queries):
    # Exercise the same path as a database with a restricted server encoding. A
    # limited client codec also rejects any Unicode SQL argument it cannot encode.
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(db_path=str(tmp_path / "keywords.db"), client_id="13516", backend=backend)
    try:
        for name in names:
            db.add_keyword(name)
        with db.read_transaction() as conn:
            conn.execute("SELECT set_config('client_encoding', %s, true)", (encoding,))
            ordered = db.fetch_all_keywords()
            for query in queries:
                needle = query.lower()
                expected = [name for name in ordered if needle in name.lower()]
                expected.sort(key=lambda name: not name.lower().startswith(needle))
                assert listing._api.search_keywords(db, query) == expected, query  # nosec B101
    finally:
        db.close_connection()
        backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_wrapped_keyword_read_preserves_uncommitted_changes(suggestion_db, monkeypatch):
    from threading import get_ident

    db = suggestion_db
    session = MediaDbSession(str(db.db_path_str), "13516", db)
    db.add_keyword("Visible")
    reader_threads = []
    original = media_api.search_keywords

    def trace_thread(*args, **kwargs):
        reader_threads.append(get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(media_api, "search_keywords", trace_thread)
    with pytest.raises(InterruptedError), session.transaction() as conn:
        conn.execute("""
            UPDATE Keywords SET version=version+1, keyword='VisiblePending',
                last_modified='2099-01-01T00:00:00+00:00' WHERE keyword='Visible'
        """)
        result = await listing.list_media_keywords(query="visible", limit=5, db=session)
        assert result == {"keywords": ["VisiblePending"]}  # nosec B101
        assert reader_threads == [get_ident()]  # nosec B101
        raise InterruptedError("roll back fixture change")
    assert db.fetch_all_keywords() == ["Visible"]  # nosec B101


@pytest.mark.postgres
def test_limited_client_returns_full_unicode_keyword_display(pg_database_config, tmp_path):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(db_path=str(tmp_path / "keywords.db"), client_id="13516", backend=backend)
    try:
        for name in ("İberia", "xİberia", "λ-science"):
            db.add_keyword(name)
        ordered = db.fetch_all_keywords()
        with db.read_transaction() as conn:
            conn.execute("SELECT set_config('client_encoding', 'LATIN1', true)")
            assert listing._api.search_keywords(db, "", limit=2) == ordered[:2]  # nosec B101
            assert listing._api.search_keywords(db, "i", limit=1) == ["İberia"]  # nosec B101
            expected = sorted(ordered, key=lambda name: not name.lower().startswith("i"))
            assert listing._api.search_keywords(db, "i", limit=3) == expected  # nosec B101
    finally:
        db.close_connection()
        backend.get_pool().close_all()
