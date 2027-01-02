"""Claims reads use the maintained index. Only explicit repair may repopulate it."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture
def claims(request, tmp_path):
    """Seed distinct ranks through the ordinary write path on both backends."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=71, is_admin=False):
        db = MediaDatabase(db_path=str(tmp_path / "claims.db"), client_id="71", backend=backend)
        try:
            media_id, _, _ = db.add_media_with_keywords(
                title="Claims", media_type="text", content="Evidence", keywords=None, owner_user_id=71,
            )
            db.upsert_claims([
                {
                    "media_id": media_id, "chunk_index": i, "claim_text": claim_text,
                    "extractor": "heuristic", "extractor_version": "v1", "chunk_hash": str(i),
                }
                for i, claim_text in enumerate(("quartz quartz quartz", "quartz in a long discussion of geology"))
            ])
            yield db, media_id
        finally:
            db.close_connection()


@pytest.mark.parametrize("claims", ["sqlite", "postgres"], indirect=True)
def test_ranked_pages_and_counts_use_the_index(claims):
    db, _ = claims
    pages = [
        db.search_claims("quartz", limit=1, offset=i, fallback_to_like=False, include_total=True)
        for i in range(3)
    ]
    assert [total for _, total in pages] == [2, 2, 2]
    assert [[r["chunk_index"] for r in rows] for rows, _ in pages] == [[0], [1], []]
    assert pages[0][0][0]["relevance_score"] != pages[1][0][0]["relevance_score"]


@pytest.mark.parametrize("claims", ["sqlite"], indirect=True)
def test_repeated_queries_never_reserve_writer_or_touch_index(claims, monkeypatch):
    db, _ = claims
    statements = []
    apply_pragmas = db._apply_sqlite_connection_pragmas

    def trace(conn):
        apply_pragmas(conn)
        conn.set_trace_callback(statements.append)

    monkeypatch.setattr(db, "_apply_sqlite_connection_pragmas", trace)
    for _ in range(2):
        assert len(db.search_claims("quartz", limit=1, fallback_to_like=False)) == 1
    sql = [s.strip().upper() for s in statements]
    assert sum("CLAIMS_FTS MATCH" in s for s in sql) == 2
    assert not [s for s in sql if s.startswith(("BEGIN IMMEDIATE", "INSERT", "UPDATE", "DELETE", "REPLACE"))]


@pytest.mark.parametrize("claims", ["sqlite"], indirect=True)
def test_explicit_repair_and_trigger_maintenance_after_legacy_gap(claims):
    db, media_id = claims
    db.execute_query("INSERT INTO claims_fts(claims_fts) VALUES ('delete-all')", commit=True)
    assert not db.search_claims("quartz", fallback_to_like=False)
    assert len(db.search_claims("quartz")) == 2
    assert db.rebuild_claims_fts() == 2
    assert len(db.search_claims("quartz", fallback_to_like=False)) == 2
    db.execute_query("UPDATE Claims SET claim_text = ? WHERE chunk_index = 0", ("amethyst",), commit=True)
    assert len(db.search_claims("quartz", fallback_to_like=False)) == 1
    assert len(db.search_claims("amethyst", fallback_to_like=False)) == 1
    db.soft_delete_claims_for_media(media_id)
    assert not db.search_claims("amethyst")


@pytest.mark.parametrize("claims", ["sqlite"], indirect=True)
def test_soft_delete_media_claims_preserves_surviving_media_fts_search(claims):
    db, media_id = claims
    other_media_id, *_ = db.add_media_with_keywords(
        title="Second source",
        media_type="text",
        content="surviving quartz claim",
        keywords=["test"],
        owner_user_id=71,
    )
    db.upsert_claims(
        [
            {
                "media_id": other_media_id,
                "chunk_index": 0,
                "claim_text": "surviving quartz claim on second media",
                "extractor": "unit",
                "extractor_version": "v1",
                "chunk_hash": "hash-media-2",
            }
        ]
    )
    assert db.soft_delete_claims_for_media(media_id) == 2
    # Second call must be an idempotent no-op without corrupting claims_fts.
    assert db.soft_delete_claims_for_media(media_id) == 0
    rows = db.search_claims("quartz", fallback_to_like=False)
    assert len(rows) == 1
    assert rows[0]["media_id"] == other_media_id
    assert isinstance(rows[0]["relevance_score"], float)
