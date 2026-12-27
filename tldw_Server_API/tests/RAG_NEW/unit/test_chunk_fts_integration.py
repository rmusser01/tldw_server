import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime import chunk_fts_ops
from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
    reset_schema_verification_cache,
)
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


def _add_chunk(db: MediaDatabase, word: str) -> None:
    db.add_media_with_keywords(
        title="Chunk " + word,
        media_type="web_document",
        content=word,
        chunks=[{"text": word, "start_char": 0, "end_char": len(word), "chunk_type": "text"}],
    )


@pytest.mark.integration
@pytest.mark.parametrize("state", ["unindexed", "empty", "primed", "deleted", "stale"])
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
            _add_chunk(db, "Retired" if state == "stale" else "Gamma")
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
        if state in {"primed", "stale"}:
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('rebuild')")
        else:
            conn.execute("INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts) VALUES('delete-all')")
        if state == "stale":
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
            assert [doc.content for doc in docs] == (["Gamma"] if state in {"unindexed", "primed", "stale"} else [])

        queries = [sql.lower().strip() for sql in statements[query_start:]]
        assert sum("match" in sql and "bm25(unvectorized_chunks_fts)" in sql for sql in queries) == 3
        assert not any(sql.startswith(("create", "drop", "alter", "insert", "update", "delete")) for sql in queries)
        # A hit also looks up DocumentStructureIndex in a separate read transaction.
        if state in {"empty", "deleted"}:
            assert not any(sql.startswith(("begin", "commit")) for sql in queries)
        assert not any("count(" in sql.lower() and "unvectorized_chunks_fts" in sql.lower() for sql in statements)
        assert sum("'rebuild'" in sql and "unvectorized_chunks_fts" in sql for sql in statements) == int(
            state in {"unindexed", "stale"}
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


# The triggers as first released, installed without checking that the index was complete.
_FIRST_RELEASE_TRIGGERS = """
    CREATE TRIGGER unvectorized_chunks_ai AFTER INSERT ON UnvectorizedMediaChunks BEGIN
        INSERT INTO unvectorized_chunks_fts(rowid, chunk_text)
        SELECT NEW.id, NEW.chunk_text WHERE NEW.deleted = 0;
    END;
    CREATE TRIGGER unvectorized_chunks_ad AFTER DELETE ON UnvectorizedMediaChunks BEGIN
        INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts, rowid, chunk_text)
        SELECT 'delete', OLD.id, OLD.chunk_text
        WHERE EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize WHERE id = OLD.id);
    END;
    CREATE TRIGGER unvectorized_chunks_au
    AFTER UPDATE OF id, chunk_text, deleted ON UnvectorizedMediaChunks
    WHEN NEW.id IS NOT OLD.id OR NEW.chunk_text IS NOT OLD.chunk_text OR NEW.deleted IS NOT OLD.deleted
    BEGIN
        INSERT INTO unvectorized_chunks_fts(unvectorized_chunks_fts, rowid, chunk_text)
        SELECT 'delete', OLD.id, OLD.chunk_text
        WHERE EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize WHERE id = OLD.id);
        INSERT INTO unvectorized_chunks_fts(rowid, chunk_text)
        SELECT NEW.id, NEW.chunk_text WHERE NEW.deleted = 0;
    END;
"""


def _matching_ids(db: MediaDatabase, word: str) -> list[int]:
    return [
        row[0]
        for row in db.get_connection().execute(
            "SELECT rowid FROM unvectorized_chunks_fts WHERE unvectorized_chunks_fts MATCH ?", (word,)
        )
    ]


def _leave_index_partly_filled(db: MediaDatabase) -> None:
    """Index Alpha, then add Beta and Gamma while no trigger is installed."""
    _add_chunk(db, "Alpha")
    conn = db.get_connection()
    conn.executescript("""
        DROP TRIGGER unvectorized_chunks_ai;
        DROP TRIGGER unvectorized_chunks_au;
        DROP TRIGGER unvectorized_chunks_ad;
    """)
    _add_chunk(db, "Beta")
    _add_chunk(db, "Gamma")
    assert [len(_matching_ids(db, word)) for word in ("Alpha", "Beta", "Gamma")] == [1, 0, 0]


@pytest.mark.integration
@pytest.mark.parametrize("triggers", ["", _FIRST_RELEASE_TRIGGERS], ids=["no_triggers", "first_release_triggers"])
def test_sqlite_partly_filled_chunk_index_is_repaired_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, triggers: str
) -> None:
    """One indexed live chunk must not hide the others, and later starts must stay cheap."""
    # Trace before the first open, because pooled connections are reused.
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
        _leave_index_partly_filled(db)
        db.get_connection().executescript(triggers)
        db.get_connection().commit()
    finally:
        db.close_connection()

    for expected_rebuilds in (1, 0):
        # Act as a new process; otherwise the second open skips schema setup.
        reset_schema_verification_cache()
        statements.clear()
        db = MediaDatabase(path, client_id="test")
        try:
            assert [len(_matching_ids(db, word)) for word in ("Alpha", "Beta", "Gamma")] == [1, 1, 1]
            _add_chunk(db, "Delta" + str(expected_rebuilds))
            assert len(_matching_ids(db, "Delta" + str(expected_rebuilds))) == 1
        finally:
            db.close_connection()
        assert sum("'rebuild'" in sql and "unvectorized_chunks_fts" in sql for sql in statements) == expected_rebuilds
        compares_all = any("NOT EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize" in sql for sql in statements)
        assert compares_all == bool(expected_rebuilds)
        assert any("d.sz <> X'00'" in sql for sql in statements) != bool(expected_rebuilds)


@pytest.mark.integration
def test_explicit_chunk_index_check_finds_a_gap_behind_current_triggers() -> None:
    """An explicit check compares every live chunk, even if start-up already did."""
    db = MediaDatabase(":memory:", client_id="test")
    try:
        conn = db.get_connection()
        installed = [
            row[0] for row in conn.execute("SELECT sql FROM sqlite_master WHERE name LIKE 'unvectorized_chunks_a_'")
        ]
        _leave_index_partly_filled(db)
        for sql in installed:
            conn.execute(sql)
        db.ensure_chunk_fts()
        assert [len(_matching_ids(db, word)) for word in ("Alpha", "Beta", "Gamma")] == [1, 1, 1]
    finally:
        db.close_connection()


@pytest.mark.integration
@pytest.mark.parametrize(
    "setup_mode",
    ["missing_ai", "missing_au", "first_release_triggers"],
)
def test_failed_chunk_index_repair_is_retried_after_caller_commits(
    monkeypatch: pytest.MonkeyPatch, setup_mode: str
) -> None:
    """A repair that fails inside a caller's transaction rolls back via SAVEPOINT without dropping existing triggers."""
    db = MediaDatabase(":memory:", client_id="test")
    try:
        conn = db.get_connection()
        installed = dict(
            conn.execute("SELECT name, sql FROM sqlite_master WHERE name LIKE 'unvectorized_chunks_a_'").fetchall()
        )
        _leave_index_partly_filled(db)
        if setup_mode == "first_release_triggers":
            conn.executescript(_FIRST_RELEASE_TRIGGERS)
        else:
            lost_trigger = "unvectorized_chunks_ai" if setup_mode == "missing_ai" else "unvectorized_chunks_au"
            for name, sql in installed.items():
                if name != lost_trigger:
                    conn.execute(sql)

        def fail(*_args: Any, **_kwargs: Any) -> bool:
            raise sqlite3.OperationalError("disk I/O error")

        conn.execute("BEGIN")
        with monkeypatch.context() as patched:
            patched.setattr(chunk_fts_ops, "_needs_rebuild", fail)
            db.ensure_chunk_fts()
        conn.commit()
        assert [len(_matching_ids(db, word)) for word in ("Alpha", "Beta", "Gamma")] == [1, 0, 0]
        if setup_mode != "missing_ai":
            # Existing insert trigger must survive the rolled-back nested repair.
            _add_chunk(db, "Epsilon")
            assert len(_matching_ids(db, "Epsilon")) == 1
        chunk_fts_ops.ensure_sqlite_chunk_fts(db, conn)
        assert [len(_matching_ids(db, word)) for word in ("Alpha", "Beta", "Gamma")] == [1, 1, 1]
    finally:
        db.close_connection()


@pytest.mark.integration
def test_concurrent_opener_rechecks_checked_inside_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An opener that raced ahead of a completed repair exits without redundant DDL or full scans."""
    path = str(tmp_path / "concurrent_chunks.db")
    db = MediaDatabase(path, client_id="test")
    try:
        _leave_index_partly_filled(db)
        db.get_connection().executescript(_FIRST_RELEASE_TRIGGERS)
        db.get_connection().commit()
    finally:
        db.close_connection()

    reset_schema_verification_cache()
    opener_a = MediaDatabase(path, client_id="opener_a")
    try:
        conn_a = opener_a.get_connection()
        schema_version_before = conn_a.execute("PRAGMA schema_version").fetchone()[0]
        statements: list[str] = []
        conn_a.set_trace_callback(statements.append)

        # Simulate opener_b observing checked=False before the write lock while opener_a already completed repair.
        real_state = chunk_fts_ops._chunk_fts_state
        calls = 0

        def stale_first_read(c: sqlite3.Connection) -> tuple[bool, bool]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return True, False
            return real_state(c)

        monkeypatch.setattr(chunk_fts_ops, "_chunk_fts_state", stale_first_read)
        chunk_fts_ops.ensure_sqlite_chunk_fts(opener_a, conn_a)

        assert calls == 2
        assert conn_a.execute("PRAGMA schema_version").fetchone()[0] == schema_version_before
        assert not any("DROP TRIGGER" in sql for sql in statements)
        assert not any("'rebuild'" in sql for sql in statements)
        assert not any("NOT EXISTS (SELECT 1 FROM unvectorized_chunks_fts_docsize" in sql for sql in statements)
    finally:
        opener_a.close_connection()
