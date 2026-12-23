"""Tests for Batch 4 Stages 5+6 (TASK-13516): scan-path pushdowns.

Stage 6: media keyword filters compare the bare (NOCASE-indexed) keyword
column instead of LOWER(keyword), which defeated the Keywords index; the
write path's lowercase normalization is pinned as an invariant.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import (
    MediaRepository,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_search_repository import (
    MediaSearchRepository,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


@pytest.fixture
def db(tmp_path: Path):
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="s6")
    db.initialize_db()
    try:
        yield db
    finally:
        db.close_connection()


def _seed(db: MediaDatabase) -> dict[str, int]:
    repo = MediaRepository.from_legacy_db(db)
    ids: dict[str, int] = {}
    specs = {
        "billing": ["invoice", "refund"],
        "travel": ["itinerary", "passport"],
        "mixed": ["Invoice", "PASSPORT"],
    }
    for title, keywords in specs.items():
        media_id, _uuid, _msg = db.add_media_with_keywords(
            title=title,
            media_type="text",
            content=f"content for {title}",
            keywords=keywords,
        )
        ids[title] = int(media_id)
    return ids


def test_keywords_stored_lowercase_invariant(db) -> None:
    """Write path must normalize keywords to lowercase (search relies on it)."""
    _seed(db)
    conn = sqlite3.connect(db.db_path_str)
    try:
        rows = conn.execute("SELECT keyword FROM Keywords").fetchall()
        assert rows, "fixture seeded no keywords"
        assert all(str(row[0]) == str(row[0]).lower() for row in rows), rows
    finally:
        conn.close()


def test_keyword_filters_match_mixed_case_queries(db) -> None:
    """Must-have/must-not-have filters return identical sets for lowered inputs."""
    ids = _seed(db)
    repo = MediaSearchRepository.from_legacy_db(db)

    with_kw, _total = repo.search(search_query=None, must_have_keywords=["invoice"])
    assert {row["title"] for row in with_kw} == {"billing", "mixed"}

    without_kw, _total = repo.search(search_query=None, must_not_have_keywords=["passport"])
    assert {row["title"] for row in without_kw} == {"billing"}

    both, _total = repo.search(search_query=None, must_have_keywords=["invoice", "refund"])
    assert {row["title"] for row in both} == {"billing"}


def test_keyword_subquery_uses_index_not_scan(db) -> None:
    _seed(db)
    conn = sqlite3.connect(db.db_path_str)
    try:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT COUNT(DISTINCT k.id) FROM MediaKeywords mk "
            "JOIN Keywords k ON mk.keyword_id = k.id "
            "WHERE mk.media_id = 1 AND k.deleted = 0 AND k.keyword IN (?, ?)",
            ("invoice", "refund"),
        ).fetchall()
        detail = " ".join(" ".join(str(v) for v in tuple(row)) for row in plan).lower()
        assert "scan keywords" not in detail.replace("search keywords", ""), detail
    finally:
        conn.close()


# ----------------------------------------------------------------------
# Stage 5: moodboard smart-rule text query uses notes_fts
# ----------------------------------------------------------------------


def test_moodboard_rule_uses_fts(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    # Postgres branch: builder must emit tsvector syntax (no notes_fts/rowid).
    class _FakePgDB:
        backend_type = __import__(
            "tldw_Server_API.app.core.DB_Management.backends.base", fromlist=["BackendType"]
        ).BackendType.POSTGRESQL
        _normalize_nullable_text = staticmethod(lambda v: v)
        _map_table_for_backend = staticmethod(lambda name: name)

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB as _C

    fake = _FakePgDB()
    fake._build_moodboard_smart_rule_sql_parts = (
        _C._build_moodboard_smart_rule_sql_parts.__get__(fake)
    )
    pg_joins, pg_where, _params = fake._build_moodboard_smart_rule_sql_parts(
        {"query": "quarterly review"}, owner_user_id="1", note_alias="n"
    )
    assert any("notes_fts_tsv @@ to_tsquery" in clause for clause in pg_where), pg_where
    assert not any("notes_fts.rowid" in join for join in pg_joins), pg_joins

    db = CharactersRAGDB(db_path=str(tmp_path / "mood.db"), client_id="1", owner_user_id="1")
    try:
        target = db.add_note(title="Quarterly review", content="the numbers look strong")
        db.add_note(title="Shopping list", content="milk and eggs")
        smart_rule = {"query": "quarterly review"}

        joins, where, params = db._build_moodboard_smart_rule_sql_parts(
            smart_rule, owner_user_id="1", note_alias="n"
        )
        assert any("notes_fts" in join for join in joins), joins
        assert any("MATCH" in clause for clause in where), where
        assert not any("LIKE" in clause and ("title" in clause or "content" in clause) for clause in where)

        rows = db._list_notes_matching_moodboard_rule(smart_rule)
        assert [row["id"] for row in rows] == [target]
    finally:
        db.close_all_connections()


def test_moodboard_rule_text_matches_as_the_notes_search_box_does(tmp_path: Path) -> None:
    """A smart rule's text uses the search box rules: words in any order, any form, the last as a prefix."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(db_path=str(tmp_path / "mood_rules.db"), client_id="1", owner_user_id="1")
    try:
        target = db.add_note(title="Quarterly review", content="the numbers look strong")
        db.add_note(title="Shopping list", content="milk and eggs")
        for query in ("review quarterly", "reviews", "quarterly rev", '"quarterly review"', "number strong"):
            rows = db._list_notes_matching_moodboard_rule({"query": query})
            assert [row["id"] for row in rows] == [target], query
        assert db._list_notes_matching_moodboard_rule({"query": '"review quarterly"'}) == []
    finally:
        db.close_all_connections()


def test_conversations_client_id_composite_indexes_exist(tmp_path: Path) -> None:
    """Stage 7 verification: the client_id composite indexes the audit asked for
    exist on init (they were added upstream on dev after the audit was written)."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(db_path=str(tmp_path / "idx.db"), client_id="1", owner_user_id="1")
    try:
        conn = db.get_connection()
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name IN "
            "('idx_conversations_client_deleted_last_modified',"
            " 'idx_conversations_client_character_deleted_last_modified',"
            " 'idx_conversations_client_deleted_created_at')"
        ).fetchall()
        assert len(rows) == 3, [tuple(r) for r in rows]
    finally:
        db.close_all_connections()
