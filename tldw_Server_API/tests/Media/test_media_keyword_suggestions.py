"""Exercise suggestion ordering, literal matches and database row transfer over HTTP."""

from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import listing
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime.rows import BackendCursorAdapter


@contextmanager
def _suggestion_client(db):
    app = FastAPI()
    app.include_router(listing.router, prefix="/api/v1/media")
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: db
    with TestClient(app) as client:
        yield client


@pytest.mark.integration
def test_keyword_suggestions_transfer_only_the_page(tmp_path, monkeypatch):
    db = MediaDatabase(db_path=str(tmp_path / "many-keywords.db"), client_id="13516")
    try:
        with db.transaction() as conn:
            conn.execute(
                """
                WITH RECURSIVE numbers(n) AS (
                    SELECT 1 UNION ALL SELECT n+1 FROM numbers WHERE n < 100001
                )
                INSERT INTO Keywords (keyword, uuid, last_modified, client_id, deleted)
                SELECT CASE n WHEN 99999 THEN 'z-needle' WHEN 100000 THEN 'Needle'
                              WHEN 100001 THEN 'needle-deleted' ELSE printf('filler%06d', n) END,
                       printf('kw%06d', n), CURRENT_TIMESTAMP, '13516', n = 100001
                FROM numbers
                """
            )
        assert len(db.fetch_all_keywords()) == 100_000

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
                ({}, [f"filler{n:06d}" for n in range(1, 101)]),
                ({"limit": 1}, ["filler000001"]),
                ({"query": "  ", "limit": 500}, [f"filler{n:06d}" for n in range(1, 501)]),
                ({"query": "Needle", "limit": 1}, ["Needle"]),
                ({"query": "Needle", "limit": 500}, ["Needle", "z-needle"]),
                ({"query": "absent", "limit": 500}, []),
            ):
                transferred.clear()
                response = client.get("/api/v1/media/keywords", params=params)
                assert response.status_code == 200, response.text
                assert response.json() == {"keywords": expected}, params
                assert transferred and sum(transferred) == len(expected), (params, transferred)
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "engine", [pytest.param("sqlite", marks=pytest.mark.unit), pytest.param("postgres", marks=pytest.mark.integration)]
)
def test_keyword_suggestions_preserve_literal_substrings_and_native_order(engine, request, tmp_path):
    backend = None
    db = None
    try:
        if engine == "postgres":
            backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = MediaDatabase(db_path=str(tmp_path / "keywords.db"), client_id="13516", backend=backend)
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
            ):
                db.add_keyword(name)
            db.add_keyword("ÉCLAIR-deleted")
            db.soft_delete_keyword("ÉCLAIR-deleted")
            ordered = db.fetch_all_keywords()
            for query in ("", "ÉCL", "é", "e\u0301", "kelvin", "%", "_", "%_", "\\", "strass", "ße", "absent"):
                needle = query.lower()
                matches = [name for name in ordered if needle in name.lower()]
                matches.sort(key=lambda name: not name.lower().startswith(needle))
                response = client.get("/api/v1/media/keywords", params={"query": query})
                assert response.status_code == 200, response.text
                assert response.json() == {"keywords": matches}, (engine, query)
    finally:
        if db is not None:
            db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()
