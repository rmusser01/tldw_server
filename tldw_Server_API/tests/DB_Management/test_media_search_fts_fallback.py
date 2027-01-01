"""Actual SQLite fallback filtering and scope/pagination regressions."""
import sqlite3
from collections.abc import Callable
from datetime import datetime
from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_search_repository import MediaSearchRepository
from tldw_Server_API.app.core.DB_Management.scope_context import reset_scope, set_scope

pytestmark = pytest.mark.unit


@pytest.fixture
def search_db():
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE Media(id INTEGER PRIMARY KEY, uuid TEXT, url TEXT, title TEXT,
          content TEXT, type TEXT, author TEXT, ingestion_date TEXT, transcription_model TEXT,
          is_trash INTEGER DEFAULT 0, trash_date TEXT, chunking_status TEXT, vector_processing TEXT,
          content_hash TEXT, last_modified TEXT, version INTEGER DEFAULT 1, client_id TEXT,
          deleted INTEGER DEFAULT 0, system_operation_id TEXT, visibility TEXT,
          owner_user_id INTEGER, team_id INTEGER, org_id INTEGER);
        CREATE TABLE DocumentVersions(id INTEGER PRIMARY KEY, media_id INTEGER,
          version_number INTEGER, safe_metadata TEXT, analysis_content TEXT, deleted INTEGER);
        CREATE VIRTUAL TABLE media_fts USING fts5(title, content);
        CREATE TABLE Keywords(id INTEGER PRIMARY KEY, keyword TEXT COLLATE NOCASE, uuid TEXT,
          version INTEGER DEFAULT 1, deleted INTEGER DEFAULT 0);
        CREATE TABLE MediaKeywords(media_id INTEGER, keyword_id INTEGER);
    """)

    def add(
        row_id,
        text,
        *,
        owner=1,
        title="Source",
        author=None,
        visibility=None,
        team_id=None,
        org_id=None,
        is_trash=0,
        deleted=0,
    ):
        connection.execute(
            """INSERT INTO Media(id, uuid, title, content, owner_user_id, client_id, type, ingestion_date,
                                 last_modified, author, visibility, team_id, org_id, is_trash, deleted)
               VALUES (?, ?, ?, ?, ?, ?, 'document', '2026-09-16', '2026-09-16', ?, ?, ?, ?, ?, ?)""",
            (
                row_id,
                f"source-{row_id}",
                title,
                text,
                owner,
                str(owner),
                author,
                visibility,
                team_id,
                org_id,
                is_trash,
                deleted,
            ),
        )
        connection.execute("INSERT INTO media_fts(rowid,title,content) VALUES(?,?,?)", (row_id, title, text))

    add(1, "AURORA-CYCLE5-MULTI-23 blue harbor")
    add(2, "unrelated violet orchard")
    add(3, "AURORA-CYCLE5-MULTI-23 second harbor")
    add(4, "AURORA-CYCLE5-MULTI-23 foreign harbor", owner=2)
    add(5, "AURORA-CYCLE5-MULTI-23 trashed", is_trash=1)
    add(6, "AURORA-CYCLE5-MULTI-23 deleted", deleted=1)
    db = SimpleNamespace(backend_type=BackendType.SQLITE, db_path_str="in-memory-test",
                         execute_query=connection.execute)
    scope = set_scope(user_id=1)
    try:
        yield MediaSearchRepository(db), connection, add, db
    finally:
        reset_scope(scope)
        connection.close()


@pytest.mark.parametrize("query,expected", [
    ("AURORA-CYCLE5-MULTI-23", [3, 1]),
    ("FOREIGN-CYCLE5-MARKER", []),
    ('"AURORA-CYCLE5-MULTI-23"', [3, 1]),
    ("harbor NOT second", [1]),
    ("unmatched", []),
    ("", [3, 2, 1]),
])
def test_actual_fts_and_literal_fallback_preserve_query_and_owner(search_db, query, expected):
    rows, total = search_db[0].search(query)
    assert ([row["id"] for row in rows], total) == (expected, len(expected))


@pytest.mark.parametrize("query", ["alpha -beta", "alpha AND -bet*", 'alpha -"gamma beta"', "alpha -beta gamma"])
def test_exclusions_preserve_content_scope_and_paged_totals(search_db, query):
    """Index exclusions apply before owner filters and page totals are calculated."""
    repo, _, add, _ = search_db
    add(10, "alpha gamma", title="beta")
    add(11, "alpha gamma beta")
    add(12, "alpha gamma")
    add(13, "alpha gamma", owner=2)
    add(14, "alpha gamma", deleted=1)
    add(15, "alpha gamma", is_trash=1)
    for page, expected in enumerate(([12], [10], []), start=1):
        rows, total = repo.search(query, search_fields=["content"], page=page, results_per_page=1)
        assert ([row["id"] for row in rows], total) == (expected, 2)


def test_fallback_pagination_counts_only_literal_matches(search_db):
    rows, total = search_db[0].search("AURORA-CYCLE5-MULTI-23", page=2, results_per_page=1)
    assert ([row["id"] for row in rows], total) == ([1], 2)


@pytest.mark.parametrize("fields,expected", [(["title"], [7]), (["content"], [3, 1]), (["author"], [7])])
def test_fallback_respects_selected_fields(search_db, fields, expected):
    repo, _, add, _ = search_db
    add(7, "unrelated", title="AURORA-CYCLE5-MULTI-23", author="AURORA-CYCLE5-MULTI-23")
    rows, total = repo.search("AURORA-CYCLE5-MULTI-23", search_fields=fields)
    assert ([row["id"] for row in rows], total) == (expected, len(expected))


def test_fallback_retains_media_ids_keywords_and_trash_controls(search_db):
    repo, connection, _, _ = search_db
    connection.execute("INSERT INTO Keywords(id, keyword, uuid) VALUES(1, 'Retain', 'kw-1')")
    connection.execute("INSERT INTO MediaKeywords VALUES(1,1)")
    rows, total = repo.search("AURORA-CYCLE5-MULTI-23", media_ids_filter=[1, 2, 3, 4],
                             media_types=["document"], must_have_keywords=["retain"])
    assert ([row["id"] for row in rows], total) == ([1], 1)
    rows, total = repo.search("AURORA-CYCLE5-MULTI-23", include_trash=True, include_deleted=True)
    assert ([row["id"] for row in rows], total) == ([6, 5, 3, 1], 4)


@pytest.mark.parametrize("include_analysis", [False, True])
def test_result_only_fts_failure_recounts_literal_results(search_db, include_analysis):
    repo, connection, _, db = search_db
    page_failures = 0

    def execute(sql, params):
        nonlocal page_failures
        if " MATCH ?" in sql and " LIMIT ? OFFSET ?" in sql:
            page_failures += 1
            raise sqlite3.OperationalError("fts5: syntax error")
        return connection.execute(sql, params)
    db.execute_query = execute
    # FTS matches separate tokens; literal fallback must not reuse that count.
    rows, total = repo.search("blue AND harbor", include_analysis=include_analysis)
    assert page_failures == 1
    assert (rows, total) == ([], 0)


def test_fallback_punctuation_does_not_turn_into_like_wildcards(search_db):
    repo, _, add, _ = search_db
    add(7, "LITERAL-50%_VALUE")
    add(8, "LITERAL-5000XVALUE")
    rows, total = repo.search("LITERAL-50%_VALUE")
    assert ([row["id"] for row in rows], total) == ([7], 1)


@pytest.mark.parametrize("query", ['draft "harbor', '"', '"""'])
def test_unterminated_fts_phrase_falls_back_to_the_literal_text(search_db, query):
    repo, _, add, _ = search_db
    add(7, 'Draft "harbor')
    rows, total = repo.search(query, search_fields=["content"])
    assert ([row["id"] for row in rows], total) == ([7], 1)
    rows, total = repo.search(query)
    assert ([row["id"] for row in rows], total) == ([7], 1)


@pytest.mark.parametrize("query", ["hello!", "x < 10", "<html>", "hello 'world'", "'"])
def test_prose_punctuation_falls_back_to_literal_media_match(search_db, query):
    repo, _, add, _ = search_db
    add(7, f"note with {query} marker")
    rows, total = repo.search(query, search_fields=["content"])
    assert ([row["id"] for row in rows], total) == ([7], 1), query


def test_empty_quoted_phrase_returns_zero_rows_on_sqlite_and_postgresql(search_db):
    repo, _, _, _ = search_db
    assert repo.search('""') == ([], 0)
    assert repo.search('""', search_fields=["author"]) == ([], 0)
    pg_db = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        db_path_str="pg-test",
        execute_query=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not query DB")),
    )
    assert MediaSearchRepository(pg_db).search('""') == ([], 0)


def test_missing_fts_table_uses_same_filtered_fallback(search_db):
    repo, connection, _, _ = search_db
    connection.execute("DROP TABLE media_fts")
    rows, total = repo.search("harbor", sort_by="relevance")
    assert ([row["id"] for row in rows], total) == ([3, 1], 2)


@pytest.mark.parametrize("failure", ["missing_index", "page_parser_error"])
@pytest.mark.parametrize("include_analysis", [False, True])
def test_fallback_field_alternatives_keep_every_filter_and_page_count(search_db, failure, include_analysis):
    repo, connection, add, db = search_db
    add(7, "unrelated", author="Harbor archivist")
    add(8, "unrelated", author="Harbor hidden", owner=2)
    add(9, "unrelated", author="Harbor trashed", is_trash=1)
    add(10, "unrelated", author="Harbor deleted", deleted=1)
    add(11, "unrelated", author="Harbor without keyword")
    add(12, "unrelated", author="Harbor outside IDs")
    connection.execute("INSERT INTO Keywords(id, keyword, uuid) VALUES(1, 'retain', 'kw-1')")
    connection.executemany("INSERT INTO MediaKeywords VALUES(?, 1)", [(i,) for i in (1, 3, 7, 8, 9, 10, 12)])
    page_failures = 0
    if failure == "missing_index":
        connection.execute("DROP TABLE media_fts")
    else:

        def execute(sql, params):
            nonlocal page_failures
            if " MATCH ?" in sql and " LIMIT ? OFFSET ?" in sql:
                page_failures += 1
                raise sqlite3.OperationalError("fts5: syntax error")
            return connection.execute(sql, params)

        db.execute_query = execute
    for query, include_inactive, expected in (
        ("harbor", False, [7, 3, 1]),
        ("harbor", True, [10, 9, 7, 3, 1]),
        ("absent", False, []),
    ):
        pages = [
            repo.search(
                query,
                search_fields=["content", "author"],
                must_have_keywords=["retain"],
                media_ids_filter=list(range(1, 12)),
                include_trash=include_inactive,
                include_deleted=include_inactive,
                include_analysis=include_analysis,
                results_per_page=2,
                page=page,
            )
            for page in range(1, len(expected) // 2 + 3)
        ]
        assert [total for _, total in pages] == [len(expected)] * len(pages)
        assert [row["id"] for rows, _ in pages for row in rows] == expected
    assert (page_failures > 0) == (failure == "page_parser_error")


def test_fallback_retains_team_org_visibility_and_date_exclusion(search_db):
    repo, _, add, _ = search_db
    add(7, "AURORA-CYCLE5-MULTI-23 team", owner=2, visibility="team", team_id=10)
    add(8, "AURORA-CYCLE5-MULTI-23 org", owner=2, visibility="org", org_id=20)
    add(9, "AURORA-CYCLE5-MULTI-23 foreign team", owner=2, visibility="team", team_id=11)
    scope = set_scope(user_id=1, team_ids=[10], org_ids=[20])
    try:
        rows, total = repo.search("AURORA-CYCLE5-MULTI-23", media_ids_filter=[7, 8, 9])
        assert ([row["id"] for row in rows], total) == ([8, 7], 2)
        assert repo.search("AURORA-CYCLE5-MULTI-23", date_range={"start_date": datetime(2026, 9, 17)}) == ([], 0)
    finally:
        reset_scope(scope)


@pytest.mark.parametrize("mode,expected", [
    ("personal", {1, 2, 3}), ("shared", {1, 2, 3, 11, 12}),
    ("anonymous", set()), ("admin", {1, 2, 3, 4, 11, 12}),
])
def test_visibility_helper_filters_real_rows_without_changing_existing_filters(
    search_db: tuple[MediaSearchRepository, sqlite3.Connection, Callable[..., None], SimpleNamespace],
    mode: str, expected: set[int],
) -> None:
    """The shared predicate preserves prior filters and personal/team/org boundaries."""
    from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_search_repository import (
        append_sqlite_media_visibility,
    )

    _, connection, add, _ = search_db
    add(11, "team source", owner=2, visibility="team", team_id=5)
    add(12, "org source", owner=2, visibility="org", org_id=7)
    token = set_scope(user_id=None if mode == "anonymous" else 1,
                      team_ids=[5] if mode == "shared" else [], org_ids=[7] if mode == "shared" else [],
                      is_admin=mode == "admin")
    try:
        conditions = ["m.deleted = 0", "m.is_trash = 0", "m.type = ?"]
        params = ["document"]
        append_sqlite_media_visibility(conditions, params)
        # Predicates are trusted helper output; every owner/filter value stays bound.
        rows = connection.execute("SELECT id FROM Media m WHERE " + " AND ".join(conditions), params).fetchall()  # nosec B608
        assert {row["id"] for row in rows} == expected
        assert params[0] == "document"
    finally:
        reset_scope(token)


def test_fts_boolean_query_and_ranking_do_not_use_literal_like_fallback(search_db):
    repo, connection, _, db = search_db
    statements = []

    def execute(sql, params):
        statements.append(sql)
        return connection.execute(sql, params)

    db.execute_query = execute
    rows, total = repo.search("blue AND harbor", sort_by="relevance")
    assert ([row["id"] for row in rows], total) == ([1], 1)
    assert "relevance_score" in rows[0]
    assert not any(" LIKE " in sql for sql in statements)


@pytest.mark.parametrize("fallback", [False, True], ids=["fts", "literal-fallback"])
def test_private_search_logs_only_bounded_operation_details(search_db, fallback: bool) -> None:
    """Even SQLite's FTS syntax error can contain a private token."""
    repo, connection, add, db = search_db
    db.db_path_str = "/privatecanarypath/media.db"
    term = "privatecanaryterm-privatecanarycolumn" if fallback else "privatecanaryterm"
    add(7, term, title="privatecanarytitle")
    add(8, term, title="privatecanaryforeign", owner=2)
    connection.execute("INSERT INTO Keywords(id, keyword, uuid) VALUES(1, 'privatecanarytag', 'kw-1')")
    connection.executemany("INSERT INTO MediaKeywords VALUES(?,1)", [(7,), (8,)])

    output: list[str] = []
    sink = logger.add(output.append, level="DEBUG", format="{level} {message} {extra}", diagnose=True)
    try:
        rows, total = repo.search(
            term,
            media_types=["document", "privatecanarytype"],
            must_have_keywords=["privatecanarytag"],
            media_ids_filter=[7, 8, "privatecanaryuuid"],
            boost_fields={"title": "privatecanaryboost", "content": "-Infinity"},
            sort_by="relevance",
        )
    finally:
        logger.remove(sink)

    assert (total, [(row["id"], row["title"]) for row in rows]) == (1, [(7, "privatecanarytitle")])
    logs = "".join(output)
    assert "match_count=1" in logs and "result_count=1" in logs
    assert ("Media search FTS fallback" in logs) is fallback
    assert "privatecanary" not in logs.lower() and "-Infinity" not in logs
    assert "SELECT " not in logs
