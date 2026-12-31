"""Native access and query-work contracts for media page metadata."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import listing
from tldw_Server_API.app.api.v1.utils import media_collections
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def media_store(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=17, is_admin=True):
        db = MediaDatabase(str(tmp_path / "media.sqlite"), client_id="17", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()


def _seed_media(db, title):
    media_id, _, _ = db.add_media_with_keywords(
        title=title, content=f"Original text for {title}", media_type="document", owner_user_id=17,
    )
    assert media_id is not None
    return media_id


def _seed_history(db, media_id, start, size):
    with db.transaction() as conn:
        db._executemany_with_connection(
            conn,
            """INSERT INTO DocumentVersions (
                media_id, version_number, safe_metadata, content, uuid, client_id, created_at, last_modified
            ) VALUES (?, ?, ?, ?, ?, '17', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)""",
            [(media_id, n, '{"historical":true}', "Version contents", uuid4().hex) for n in range(start, start + size)],
        )


def _explain_page(db, query, binds):
    if db.backend_type == BackendType.POSTGRESQL:
        plan = db.backend.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + query, binds).rows[0]["QUERY PLAN"][0]["Plan"]

        def walk(node):
            yield node
            for child in node.get("Plans", []):
                yield from walk(child)

        nodes = list(walk(plan))
        version_reads = [node for node in nodes if node.get("Relation Name") == "documentversions"]
        assert len(version_reads) == 1, version_reads
        [read] = version_reads
        assert read["Actual Loops"] == 1, json.dumps(read)
        # A bitmap scan keeps its index condition on the child node.
        conditions = [node.get("Index Cond", "") for node in [read, *read.get("Plans", [])]]
        assert any("media_id" in condition for condition in conditions), json.dumps(read)
        assert not any(node["Node Type"] == "WindowAgg" for node in nodes)
        return read["Actual Rows"] + read.get("Rows Removed by Filter", 0)

    with closing(sqlite3.connect(db.db_path_str)) as conn:
        plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + query, binds)]
        assert any("SEARCH dv " in step and "(media_id" in step for step in plan), plan
        assert not any("SCAN dv" in step for step in plan), plan
        steps = 0

        def measure():
            nonlocal steps
            steps += 1
            return 0

        conn.set_progress_handler(measure, 50)
        conn.execute(query, binds).fetchall()
        return steps


@pytest.mark.parametrize("operation", ["list", "search"])
def test_media_page_metadata_work_stays_local_as_unrelated_versions_grow(media_store, monkeypatch, operation):
    db = media_store
    page_queries = []
    execute = db.execute_query

    def record(query, params=None, **kwargs):
        if "DocumentVersions" in query and "LIMIT ? OFFSET ?" in query:
            page_queries.append((query, params))
        return execute(query, params, **kwargs)

    with scoped_context(user_id=17):
        unrelated = _seed_media(db, "Earlier media")
        chosen = _seed_media(db, "The requested media")
        db.create_document_version(chosen, "Current source", safe_metadata='{"workspace_id":"current"}')
        newest = db.create_document_version(chosen, "Deleted source", safe_metadata='{"workspace_id":"deleted"}')
        db.soft_delete_document_version(newest["uuid"])
        db.execute_query(
            "UPDATE Media SET last_modified = ?, version = version + 1 WHERE id IN (?, ?)",
            ("2026-01-01", unrelated, chosen),
        )
        _seed_history(db, unrelated, 10, 1_500)

        monkeypatch.setattr(db, "execute_query", record)

        def check_page():
            page_queries.clear()
            if operation == "list":
                rows, pages, page, total = api.get_paginated_files(db, results_per_page=1)
                assert (pages, page, total) == (2, 1, 2)
            else:
                rows, total = api.search_media(db, None, media_ids_filter=[unrelated, chosen], results_per_page=1)
                assert total == 2
            [row] = rows
            assert (row["id"], row["safe_metadata"]) == (chosen, {"workspace_id": "current"})
            [query] = page_queries
            return _explain_page(db, *query)

        initial_work = check_page()
        db.execute_query("ANALYZE")
        initial_analyzed_work = check_page()
        if db.backend_type == BackendType.SQLITE:
            db.execute_query("DELETE FROM sqlite_stat1")
            db.execute_query("ANALYZE sqlite_schema")
        _seed_history(db, unrelated, 2_000, 4_500)
        grown_work = check_page()
        assert grown_work <= initial_work + 1
        db.execute_query("ANALYZE")
        assert check_page() <= initial_analyzed_work + 1

        if operation == "list":
            rows, pages, page, total = api.get_paginated_files(db, page=3, results_per_page=1)
            assert (rows, pages, page, total) == ([], 2, 3, 2)
        else:
            assert api.search_media(db, None, media_ids_filter=[unrelated, chosen], page=3, results_per_page=1) == ([], 2)
        # A media record without a live version still participates in ordinary pages.
        db.execute_query("DELETE FROM DocumentVersions WHERE media_id = ?", (chosen,))
        rows, _ = api.search_media(db, None, media_ids_filter=[chosen], results_per_page=1)
        assert rows[0]["safe_metadata"] is None


def test_native_picker_pages_do_not_project_full_content(media_store, monkeypatch):
    db = media_store
    with scoped_context(user_id=17):
        media_id = _seed_media(db, "Rowan report")
        db.create_document_version(
            media_id, "Current version", safe_metadata=json.dumps({"workspace_id": "current-snapshot", "private": "hidden"}),
        )
        rows, total = api.search_media(db, "Rowan", search_fields=["title"], sort_by="relevance")
        assert total == 1 and rows[0]["content"] == "Original text for Rowan report"
        assert "relevance_score" in rows[0]

    page_results = []
    execute = db.execute_query

    def record(query, params=None, **kwargs):
        cursor = execute(query, params, **kwargs)
        if "DocumentVersions" in query and "LIMIT ? OFFSET ?" in query:
            page_results.append({column[0] for column in cursor.description})
        return cursor

    monkeypatch.setattr(db, "execute_query", record)
    monkeypatch.setattr(media_collections, "resolve_collection_media_ids", lambda *_args: [media_id])
    app = FastAPI()
    app.include_router(listing.router, prefix="/media")
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: db
    app.dependency_overrides[listing.get_request_user] = lambda: SimpleNamespace(id=17)
    with scoped_context(user_id=17), TestClient(app) as client:
        params = {"results_per_page": 1}
        default = client.get("/media/", params=params)
        collection = client.get("/media/", params={**params, "collection_id": 1})
        search = client.post("/media/search", params=params, json={"query": "Rowan", "fields": ["title"]})
        for response in (default, collection, search):
            assert response.status_code == 200
            payload = response.json()
            [item] = payload["items"]
            assert item["id"] == media_id
            assert item["workspace_id"] == "current-snapshot"
            assert "private" not in item and "content" not in item
            assert payload["pagination"]["total_items"] == 1
    assert len(page_results) == 3
    assert all("content" not in columns for columns in page_results)
