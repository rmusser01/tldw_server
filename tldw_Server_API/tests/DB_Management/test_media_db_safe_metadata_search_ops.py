from __future__ import annotations

import importlib
import importlib.util
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

pytestmark = pytest.mark.unit


def _load_safe_metadata_search_ops_module():
    module_name = (
        "tldw_Server_API.app.core.DB_Management.media_db.runtime.safe_metadata_search_ops"
    )
    assert importlib.util.find_spec(module_name) is not None
    return importlib.import_module(module_name)


def test_search_by_safe_metadata_rebinds_on_media_database() -> None:
    from tldw_Server_API.app.core.DB_Management.media_db.media_database import MediaDatabase

    safe_metadata_search_ops_module = _load_safe_metadata_search_ops_module()

    assert (
        MediaDatabase.search_by_safe_metadata
        is safe_metadata_search_ops_module.search_by_safe_metadata
    )


def test_search_by_safe_metadata_uses_identifier_join_and_grouped_count() -> None:
    safe_metadata_search_ops_module = _load_safe_metadata_search_ops_module()

    queries: list[tuple[str, tuple[object, ...]]] = []

    class _Cursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return self._rows

    def _execute_query(query, params):
        normalized = " ".join(query.split())
        queries.append((normalized, params))
        if "COUNT(DISTINCT m.id)" in normalized:
            return _Cursor([{"total_count": 2}])
        return _Cursor(
            [
                {
                    "media_id": 1,
                    "title": "Alpha",
                    "type": "pdf",
                    "version_number": 2,
                    "created_at": "2026-01-10T00:00:00.000Z",
                    "safe_metadata": '{"doi":"10.1000/xyz"}',
                }
            ]
        )

    db = SimpleNamespace(
        backend_type=BackendType.SQLITE,
        execute_query=_execute_query,
    )

    rows, total = safe_metadata_search_ops_module.search_by_safe_metadata(
        db,
        filters=[{"field": "doi", "op": "eq", "value": "10.1000/xyz"}],
        match_all=True,
        page=2,
        per_page=10,
        group_by_media=True,
        sort_by="title_asc",
    )

    assert total == 2
    assert rows == [
        {
            "media_id": 1,
            "title": "Alpha",
            "type": "pdf",
            "version_number": 2,
            "created_at": "2026-01-10T00:00:00.000Z",
            "safe_metadata": '{"doi":"10.1000/xyz"}',
        }
    ]
    count_sql, count_params = queries[0]
    result_sql, result_params = queries[1]
    assert "LEFT JOIN DocumentVersionIdentifiers dvi ON dvi.dv_id = dv.id" in count_sql
    assert "COUNT(DISTINCT m.id) AS total_count" in count_sql
    assert "dvi.doi = ?" in count_sql
    assert count_params == ("10.1000/xyz",)
    assert "PARTITION BY m.id ORDER BY dv.version_number DESC, dv.id DESC" in result_sql
    assert "ORDER BY grouped_media.title COLLATE NOCASE ASC, grouped_media.media_id ASC" in result_sql
    assert result_params == ("10.1000/xyz", 10, 10)


def test_search_by_safe_metadata_uses_json_fallback_and_zero_result_fast_return() -> None:
    safe_metadata_search_ops_module = _load_safe_metadata_search_ops_module()

    queries: list[tuple[str, tuple[object, ...]]] = []

    class _Cursor:
        def fetchone(self):
            return {"total_count": 0}

        def fetchall(self):
            return []

    def _execute_query(query, params):
        queries.append((" ".join(query.split()), params))
        return _Cursor()

    db = SimpleNamespace(
        backend_type=BackendType.SQLITE,
        execute_query=_execute_query,
    )

    rows, total = safe_metadata_search_ops_module.search_by_safe_metadata(
        db,
        filters=[{"field": "journal", "op": "icontains", "value": "nature"}],
        match_all=True,
        page=1,
        per_page=20,
        group_by_media=True,
    )

    assert rows == []
    assert total == 0
    assert len(queries) == 1
    count_sql, count_params = queries[0]
    assert "LEFT JOIN DocumentVersionIdentifiers" not in count_sql
    assert "json_valid(dv.safe_metadata)" in count_sql
    assert count_params == ("journal", "nature")


def test_search_by_safe_metadata_eq_matches_default_json_spacing(metadata_db):
    media_id, _ = _search_media(metadata_db, "Provider paper", json.dumps({"provider_ids": {"openalex_id": "W123"}}))
    rows, total = metadata_db.search_by_safe_metadata(filters=[{"field": "openalex_id", "op": "eq", "value": "W123"}])
    assert total == 1
    assert rows[0]["media_id"] == media_id


def test_search_by_safe_metadata_ungrouped_query_preserves_standard_constraints_and_postgres_title_sort() -> None:
    safe_metadata_search_ops_module = _load_safe_metadata_search_ops_module()

    queries: list[tuple[str, tuple[object, ...]]] = []

    class _Cursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return self._rows

    # Keyword filters resolve to ids first (KeywordsRepository.match_identities).
    keyword_rows = [
        {"id": 11, "uuid": "kw-11", "keyword": "Review", "deleted": False, "version": 1},
        {"id": 12, "uuid": "kw-12", "keyword": "Biology", "deleted": False, "version": 1},
        {"id": 13, "uuid": "kw-13", "keyword": "private", "deleted": False, "version": 1},
    ]

    def _execute_query(query, params=()):
        normalized = " ".join(query.split())
        if "FROM Keywords" in normalized:
            return _Cursor(keyword_rows)
        queries.append((normalized, params))
        if "COUNT(*) AS total_count" in normalized:
            return _Cursor([{"total_count": 1}])
        return _Cursor(
            [
                {
                    "media_id": 3,
                    "title": "Zulu Study",
                    "type": "pdf",
                    "version_number": 5,
                    "created_at": "2026-01-15T00:00:00.000Z",
                    "safe_metadata": '{"journal":"Nature Medicine"}',
                }
            ]
        )

    db = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        execute_query=_execute_query,
    )

    rows, total = safe_metadata_search_ops_module.search_by_safe_metadata(
        db,
        filters=[{"field": "journal", "op": "contains", "value": "Nature"}],
        match_all=False,
        page=3,
        per_page=5,
        group_by_media=False,
        text_query="biology",
        media_types=["pdf"],
        must_have_keywords=["review", "biology"],
        must_not_have_keywords=["private"],
        date_start="2026-01-01T00:00:00.000Z",
        date_end="2026-01-31T23:59:59.999Z",
        sort_by="title_desc",
    )

    assert total == 1
    assert rows[0]["media_id"] == 3
    count_sql, count_params = queries[0]
    result_sql, result_params = queries[1]
    assert "COUNT(*) AS total_count" in count_sql
    assert "GROUP BY m.id" not in result_sql
    assert "ORDER BY LOWER(m.title) DESC, m.title DESC, m.id DESC" in result_sql
    assert "LOWER(COALESCE(m.title, '')) LIKE ?" in count_sql
    assert "LOWER(COALESCE(dv.safe_metadata, '')) LIKE ?" in count_sql
    assert "LOWER(m.type) IN (?)" in count_sql
    assert "EXISTS (SELECT 1 FROM MediaKeywords mk WHERE mk.media_id = m.id AND mk.keyword_id IN (?))" in count_sql
    assert "NOT EXISTS" in count_sql
    assert "dv.created_at >= ?" in count_sql
    assert "dv.created_at <= ?" in count_sql
    assert count_params == (
        "journal",
        "Nature",
        "%biology%",
        "%biology%",
        "pdf",
        11,
        12,
        13,
        "2026-01-01T00:00:00.000Z",
        "2026-01-31T23:59:59.999Z",
    )
    assert result_params == count_params + (5, 10)


@pytest.mark.parametrize(
    ("sort_by", "expected_outer_order"),
    [
        (None, "ORDER BY grouped_media.last_modified DESC, grouped_media.media_id DESC"),
        ("date_desc", "ORDER BY grouped_media.created_at DESC, grouped_media.media_id DESC"),
        ("date_asc", "ORDER BY grouped_media.created_at ASC, grouped_media.media_id ASC"),
        (
            "title_asc",
            "ORDER BY LOWER(grouped_media.title) ASC, grouped_media.title ASC, grouped_media.media_id ASC",
        ),
        (
            "title_desc",
            "ORDER BY LOWER(grouped_media.title) DESC, grouped_media.title DESC, grouped_media.media_id DESC",
        ),
    ],
)
def test_search_by_safe_metadata_grouped_postgres_uses_distinct_on_without_group_by(
    sort_by: str | None,
    expected_outer_order: str,
) -> None:
    safe_metadata_search_ops_module = _load_safe_metadata_search_ops_module()

    queries: list[tuple[str, tuple[object, ...]]] = []

    class _Cursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return self._rows

    def _execute_query(query, params):
        normalized = " ".join(query.split())
        queries.append((normalized, params))
        if "COUNT(DISTINCT m.id)" in normalized:
            return _Cursor([{"total_count": 1}])
        return _Cursor(
            [
                {
                    "media_id": 9,
                    "title": "Latest Version",
                    "type": "article",
                    "version_number": 3,
                    "created_at": "2026-02-01T00:00:00.000Z",
                    "safe_metadata": '{"doi":"10.1000/pg"}',
                }
            ]
        )

    db = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        execute_query=_execute_query,
    )

    rows, total = safe_metadata_search_ops_module.search_by_safe_metadata(
        db,
        filters=[{"field": "doi", "op": "eq", "value": "10.1000/pg"}],
        group_by_media=True,
        page=1,
        per_page=10,
        sort_by=sort_by,
    )

    assert total == 1
    assert rows[0]["version_number"] == 3
    result_sql, result_params = queries[1]
    assert "GROUP BY m.id" not in result_sql
    assert "SELECT media_id, title, type, version_number, created_at, safe_metadata FROM (" in result_sql
    assert "SELECT DISTINCT ON (m.id)" in result_sql
    assert "ORDER BY m.id, dv.version_number DESC, dv.id DESC" in result_sql
    assert expected_outer_order in result_sql
    assert result_params == ("10.1000/pg", 10, 0)


def test_search_by_safe_metadata_wraps_query_errors() -> None:
    safe_metadata_search_ops_module = _load_safe_metadata_search_ops_module()

    db = SimpleNamespace(
        backend_type=BackendType.SQLITE,
        execute_query=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            sqlite3.OperationalError("bad query")
        ),
    )

    with pytest.raises(DatabaseError, match="Failed metadata search"):
        safe_metadata_search_ops_module.search_by_safe_metadata(
            db,
            filters=[{"field": "doi", "op": "eq", "value": "10.1000/xyz"}],
        )


@pytest.fixture(params=["sqlite", "postgres"])
def metadata_db(request, tmp_path):
    """Open the same native MediaDB used by normal media requests."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = MediaDatabase(db_path=str(tmp_path / "metadata.db"), client_id="11491150", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


def _search_media(db, title, *metadata):
    media_id, _, _ = db.add_media_with_keywords(title=title, media_type="document", content=title, keywords=[])
    versions = [
        db.create_document_version(media_id, f"{title} {index}", safe_metadata=raw)
        for index, raw in enumerate(metadata)
    ]
    return media_id, versions


def test_native_grouping_ranks_matching_versions_before_sort_and_page(metadata_db):
    db = metadata_db
    first, versions = _search_media(
        db, "Zulu", '{"journal":"Alpha","n":1}', '{"journal":"Alpha","n":2}', '{"journal":"Other","n":3}'
    )
    second, _ = _search_media(db, "Alpha", '{"journal":"Alpha","n":4}')
    third, _ = _search_media(db, "Excluded", '{"journal":"Alpha"}')
    search = {"filters": [{"field": "journal", "op": "eq", "value": "Alpha"}], "media_ids_filter": [first, second]}
    # Both matching versions share a date with the other document. ID breaks page ties.
    db.execute_query(
        "UPDATE DocumentVersions SET created_at = ?, version = version + 1 WHERE media_id IN (?, ?)",
        ("2026-01-02T00:00:00Z", first, second),
    )
    db.execute_query(
        "UPDATE Media SET last_modified = ?, version = version + 1 WHERE id IN (?, ?)",
        ("2026-01-02T00:00:00Z", first, second),
    )
    for sort, expected in [
        (None, [second, first]),
        ("title_asc", [second, first]),
        ("title_desc", [first, second]),
        ("date_asc", [first, second]),
        ("date_desc", [second, first]),
    ]:
        pages = [db.search_by_safe_metadata(**search, sort_by=sort, per_page=1, page=page) for page in (1, 2, 3)]
        assert [total for _, total in pages] == [2, 2, 2]
        rows = [row for page, _ in pages for row in page]
        assert [row["media_id"] for row in rows] == expected
        selected = next(row for row in rows if row["media_id"] == first)
        assert (selected["version_number"], json.loads(selected["safe_metadata"])["n"]) == (
            versions[1]["version_number"],
            2,
        )
    all_rows, total = db.search_by_safe_metadata(**search, group_by_media=False)
    assert total == 3
    assert sorted(row["version_number"] for row in all_rows if row["media_id"] == first) == [
        v["version_number"] for v in versions[:2]
    ]
    assert third not in {row["media_id"] for row in all_rows}


def test_native_named_filters_and_mounted_get(metadata_db):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tldw_Server_API.app.api.v1.endpoints.media import listing

    db = metadata_db
    key = 'venue."id"'
    value = 'Al%_pha "Q"\\tail'
    first, _ = _search_media(
        db,
        "First",
        json.dumps(
            {"journal": value, "license": "Open", key: "quoted", "pmcid": "5588", "year": 2026, "enabled": True},
            indent=2,
        ),
    )
    second, _ = _search_media(db, "Second", json.dumps({"journal": "Open", "license": value}, separators=(",", ":")))
    third, _ = _search_media(db, "Third", json.dumps({"journal": value, "license": value}))
    _search_media(db, "Irrelevant", '{"nested":{"journal":"Open"},"journal":null,"other":"AlXXpha"}')
    _search_media(db, "Historical", '{"journal":"Open",')
    _search_media(db, "Unrepresentable string", r'{"journal":"\ud800"}')
    emoji, _ = _search_media(db, "Astral", json.dumps({"event": "🌔"}))
    _search_media(db, "Array", '["Open"]')
    provider, _ = _search_media(db, "Provider", '{"provider_ids":{"openalex_id":"W123"}}')
    app = FastAPI()
    app.include_router(listing.router, prefix="/api/v1/media")
    app.dependency_overrides[listing.get_request_user] = lambda: SimpleNamespace(id=11491150)
    app.dependency_overrides[listing.get_media_db_for_user] = lambda: db
    with TestClient(app) as client:

        def matches(**params):
            reply = client.get("/api/v1/media/metadata-search", params=params)
            assert reply.status_code == 200, reply.text
            body = reply.json()
            assert body["pagination"]["total"] == len(body["results"])
            return {row["media_id"] for row in body["results"]}

        for field, op, needle, expected in (
            ("journal", "eq", value, {first, third}),
            ("license", "eq", value, {second, third}),
            ("license", "eq", "Open", {first}),
            ("journal", "eq", "Open", {second}),
            ("journal", "eq", "open", set()),
            ("journal", "contains", '%_pha "Q"', {first, third}),
            ("journal", "icontains", "oPeN", {second}),
            ("license", "contains", "op", set()),
            ("license", "icontains", "oP", {first}),
            ("journal", "startswith", "Al%_", {first, third}),
            ("journal", "startswith", "al%_", set()),
            ("journal", "endswith", '"\\tail', {first, third}),
            ("journal", "endswith", "TAIL", set()),
            ("journal", "endswith", "", {first, second, third}),
            (key, "eq", "quoted", {first}),
            ("event", "eq", "🌔", {emoji}),
            ("year", "eq", "2026", {first}),
            ("enabled", "eq", "true", {first}),
            ("openalex_id", "eq", "W123", {provider}),
            ("pmcid", "eq", "PMC5588", {first}),
        ):
            assert matches(field=field, op=op, value=needle) == expected, (field, op, needle)
        filters = json.dumps([{"field": field, "op": "eq", "value": value} for field in ("journal", "license")])
        assert matches(filters=filters, match_mode="all") == {third}
        assert matches(filters=filters, match_mode="any") == {first, second, third}
        assert matches(q="W123") == {provider}


def test_native_tied_legacy_versions_choose_greatest_row_id(metadata_db):
    db = metadata_db
    media_id, _ = _search_media(db, "Tied", '{"journal":"Blue","edition":1}', '{"journal":"Blue","edition":2}')
    # A session-local copy models an older import without the current uniqueness
    # constraint. Real backend ordering determines the winner of the duplicate.
    with db.transaction():
        if db.backend_type == BackendType.POSTGRESQL:
            db.execute_query("CREATE TEMPORARY TABLE DocumentVersions AS SELECT * FROM public.DocumentVersions")
        else:
            db.execute_query("CREATE TEMPORARY TABLE DocumentVersions AS SELECT * FROM main.DocumentVersions")
        db.execute_query("UPDATE DocumentVersions SET version_number = 81 WHERE media_id = ?", (media_id,))
        rows, total = db.search_by_safe_metadata(filters=[{"field": "journal", "op": "eq", "value": "Blue"}])
        assert total == 1
        assert (rows[0]["version_number"], json.loads(rows[0]["safe_metadata"])["edition"]) == (81, 2)


def test_native_doi_equality_ignores_case_but_keeps_literal_punctuation(metadata_db):
    """Owner handoff must not treat DOI punctuation as wildcard search syntax."""
    target, _ = _search_media(metadata_db, "Study", json.dumps({"doi": "10.1234/Study_A"}))
    _search_media(metadata_db, "Different study", json.dumps({"doi": "10.1234/studyba"}))
    rows, total = metadata_db.search_by_safe_metadata(
        filters=[{"field": "doi", "op": "ieq", "value": "10.1234/study_a"}],
        group_by_media=True,
    )
    assert total == 1 and rows[0]["media_id"] == target
