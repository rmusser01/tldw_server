import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import MediaDBRetriever, RetrievalConfig


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chunk_fts_integration_retrieves_matches():
    db = MediaDatabase(db_path=":memory:", client_id="test")

    content = "Alpha beta.\n\nGamma delta."
    s1 = content.index("Alpha")
    e1 = s1 + len("Alpha beta.")
    s2 = content.index("Gamma")
    e2 = s2 + len("Gamma delta.")

    chunks = [
        {
            "text": content[s1:e1],
            "start_char": s1,
            "end_char": e1,
            "chunk_type": "text",
            "metadata": {"section_path": "Intro"},
        },
        {
            "text": content[s2:e2],
            "start_char": s2,
            "end_char": e2,
            "chunk_type": "text",
            "metadata": {"section_path": "Methods"},
        },
    ]

    media_id, _, _ = db.add_media_with_keywords(
        url="local://chunk-fts",
        title="Chunk FTS Doc",
        media_type="web_document",
        content=content,
        keywords=["test"],
        prompt=None,
        analysis_content=None,
        safe_metadata=None,
        transcription_model=None,
        author="unit",
        ingestion_date=None,
        overwrite=False,
        chunk_options=None,
        chunks=chunks,
    )
    assert media_id is not None

    db.ensure_chunk_fts()
    db.maybe_rebuild_chunk_fts_if_empty()

    retriever = MediaDBRetriever(
        db_path=None,
        config=RetrievalConfig(max_results=5, use_fts=True, fts_level="chunk"),
        media_db=db,
        user_id="unit",
    )

    docs = await retriever.retrieve(query="Gamma", media_type="web_document")
    assert docs
    assert "Gamma" in docs[0].content
    assert docs[0].metadata.get("chunk_type") == "text"
    assert docs[0].start_char == s2

def _add_chunked_item(db: MediaDatabase, word: str) -> int:
    """Store one item in the same library as an earlier search."""
    key, _, _ = db.add_media_with_keywords(
        url=f"local://{word}", owner_user_id=1, title="Orchard", media_type="web_document", content=word,
        keywords=[], chunks=[{"text": word, "start_char": 0, "end_char": len(word), "chunk_type": "text"}],
    )
    return key


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chunk_search_survives_later_ingestion_and_replacement(tmp_path):
    """A vector hit must never hide an empty lexical lane for a later source."""
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    db = MediaDatabase(db_path=str(tmp_path / "orchard.db"), client_id="orchard")
    with scoped_context(user_id=1):
        first = _add_chunked_item(db, "pears")
        db.ensure_chunk_fts()
        second = _add_chunked_item(db, "quince")
        retriever = MediaDBRetriever(None, RetrievalConfig(use_vector=False, use_fts=True, fts_level="chunk"), media_db=db)

        async def hits(term: str, source: int) -> list[str]:
            docs = await retriever.retrieve(term, allowed_media_ids=[source], enable_text_late_chunking=False)
            return [d.content for d in docs if d.metadata.get("chunk_type") == "text"]

        assert await hits("quince", second) == ["quince"]
        assert not await hits("quince", first)
        db.replace_unvectorized_chunk_snapshot(
            second, [{"chunk_text": "lemons", "chunk_index": 0, "start_char": 0, "end_char": 6, "chunk_type": "text"}],
        )
        assert not await hits("quince", second)
        assert await hits("lemons", second) == ["lemons"]
        assert await hits("pears", first) == ["pears"]


def _add_chunk(db: MediaDatabase, word: str) -> None:
    db.add_media_with_keywords(
        title="Chunk " + word,
        media_type="web_document",
        content=word,
        chunks=[{"text": word, "start_char": 0, "end_char": len(word), "chunk_type": "text"}],
    )


@pytest.mark.integration
@pytest.mark.parametrize("state", ["unindexed", "empty", "primed", "partial", "deleted", "stale"])
def test_sqlite_chunk_index_repair_before_repeated_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """External-content counts mirror the source even when MATCH has no results."""
    # Trace both pooled bootstrap connections and per-query reader connections.
    statements: list[str] = []
    connect = sqlite3.connect

    def traced_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    path = str(tmp_path / "chunks.db")
    db = MediaDatabase(path, client_id="test")
    try:
        if state != "empty":
            _add_chunk(db, {"stale": "Retired", "partial": "Indexed"}.get(state, "Gamma"))
        conn = db.get_connection()
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS unvectorized_chunks_fts "
            "USING fts5(chunk_text, content='UnvectorizedMediaChunks', content_rowid='id')"
        )
        # A legacy schema has the virtual table but lacks write-through triggers.
        conn.executescript("""
            DROP TRIGGER IF EXISTS unvectorized_chunks_ai;
            DROP TRIGGER IF EXISTS unvectorized_chunks_au;
            DROP TRIGGER IF EXISTS unvectorized_chunks_ad;
        """)
        if state in {"deleted", "stale"}:
            conn.execute("UPDATE UnvectorizedMediaChunks SET deleted=1, version=version+1")
        if state in {"primed", "partial", "stale"}:
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('rebuild')")
        else:
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('delete-all')")
        if state in {"partial", "stale"}:
            _add_chunk(db, "Gamma")
        if state == "unindexed":
            assert conn.execute("SELECT count(*) FROM unvectorized_chunks_fts").fetchone()[0] == 1
            assert (
                conn.execute(
                    "SELECT rowid FROM unvectorized_chunks_fts WHERE unvectorized_chunks_fts MATCH 'Gamma'"
                ).fetchone()
                is None
            )
        conn.commit()
    finally:
        db.close_connection()

    statements.clear()
    db = MediaDatabase(path, client_id="test")
    try:
        retriever = MediaDBRetriever(
            db_path=path,
            config=RetrievalConfig(max_results=5, use_fts=True, fts_level="chunk"),
            media_db=db,
            user_id="unit",
        )
        query_start = len(statements)
        for _ in range(3):
            docs = retriever._retrieve_chunk_fts("Gamma", "web_document")
            assert [doc.content for doc in docs] == (
                ["Gamma"] if state in {"unindexed", "primed", "partial", "stale"} else []
            )

        queries = [sql.lower().strip() for sql in statements[query_start:]]
        assert sum("match" in sql and "bm25(unvectorized_chunks_fts)" in sql for sql in queries) == 3
        assert not any(sql.startswith(("create", "drop", "alter", "insert", "update", "delete")) for sql in queries)
        # A hit also looks up DocumentStructureIndex in a separate read transaction.
        if state in {"empty", "deleted"}:
            assert not any(sql.startswith(("begin", "commit")) for sql in queries)
        assert not any("count(" in sql.lower() and "unvectorized_chunks_fts" in sql.lower() for sql in statements)
        assert sum("'rebuild'" in sql and "unvectorized_chunks_fts" in sql for sql in statements) == int(
            state in {"unindexed", "partial", "stale"}
        )
    finally:
        db.close_connection()


@pytest.mark.integration
def test_sqlite_chunk_index_tracks_writes_after_initialization() -> None:
    """Index later inserts, text changes and removals without a query-time rebuild."""
    db = MediaDatabase(":memory:", client_id="test")
    try:
        _add_chunk(db, "Alpha")
        retriever = MediaDBRetriever(
            db_path=None,
            config=RetrievalConfig(max_results=5, use_fts=True, fts_level="chunk"),
            media_db=db,
            user_id="unit",
        )
        assert retriever._retrieve_chunk_fts("Alpha", None)
        _add_chunk(db, "Beta")
        assert retriever._retrieve_chunk_fts("Beta", None)
        conn = db.get_connection()
        conn.execute("UPDATE UnvectorizedMediaChunks SET chunk_text='Delta', version=version+1 WHERE chunk_text='Beta'")
        assert retriever._retrieve_chunk_fts("Delta", None)
        assert not retriever._retrieve_chunk_fts("Beta", None)
        conn.execute("UPDATE UnvectorizedMediaChunks SET deleted=1, version=version+1 WHERE chunk_text='Delta'")
        assert not retriever._retrieve_chunk_fts("Delta", None)
        conn.execute("UPDATE UnvectorizedMediaChunks SET deleted=0, version=version+1 WHERE chunk_text='Delta'")
        assert retriever._retrieve_chunk_fts("Delta", None)
        conn.execute("DELETE FROM UnvectorizedMediaChunks WHERE chunk_text='Delta'")
        assert (
            conn.execute(
                "SELECT rowid FROM unvectorized_chunks_fts WHERE unvectorized_chunks_fts MATCH 'Delta'"
            ).fetchone()
            is None
        )
    finally:
        db.close_connection()
