"""Regression coverage for PostgreSQL FTS bootstrap refresh writes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend


@pytest.mark.unit
def test_fts_refresh_uses_null_safe_difference_predicate() -> None:
    """Repeated setup must not unconditionally rewrite all existing rows."""
    backend = PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL))
    connection = MagicMock()

    with patch(
        "tldw_Server_API.app.core.DB_Management.backends.postgresql_backend.postgres_fts_catalog_is_current",
        side_effect=(False, False, True),
    ):
        backend.create_fts_table("docs_fts", "docs", ["title", "body"], connection=connection)

    refresh_sql = next(
        call.args[0]
        for call in connection.cursor.return_value.__enter__.return_value.execute.call_args_list
        if isinstance(call.args[0], str) and call.args[0].strip().startswith("UPDATE")
    )
    assert 'WHERE "docs_fts_tsv" IS DISTINCT FROM' in refresh_sql


@pytest.mark.integration
def test_fts_bootstrap_repairs_vectors_without_rewriting_unchanged_rows(
    pg_database_config: DatabaseConfig,
) -> None:
    """Backfill null/stale values once, then preserve row versions on rerun."""
    backend = PostgreSQLBackend(pg_database_config)
    try:
        backend.execute(
            "CREATE TABLE fts_refresh_docs (id INTEGER PRIMARY KEY, title TEXT, body TEXT, docs_fts_tsv TSVECTOR)"
        )
        backend.execute(
            "INSERT INTO fts_refresh_docs VALUES "
            "(1, 'hello', 'world', NULL), "
            "(2, 'new', 'content', to_tsvector('english', 'stale'))"
        )
        backend.create_fts_table("docs_fts", "fts_refresh_docs", ["title", "body"])
        repaired = backend.execute(
            "SELECT id, xmin::text AS row_version, "
            "docs_fts_tsv = to_tsvector('english', "
            "coalesce(title, '') || ' ' || coalesce(body, '')) AS correct "
            "FROM fts_refresh_docs ORDER BY id"
        ).rows
        assert all(row["correct"] for row in repaired)

        backend.create_fts_table("docs_fts", "fts_refresh_docs", ["title", "body"])
        repeated = backend.execute("SELECT id, xmin::text AS row_version FROM fts_refresh_docs ORDER BY id").rows
        assert [row["row_version"] for row in repeated] == [row["row_version"] for row in repaired]
    finally:
        backend.get_pool().close_all()


@pytest.fixture
def fts_backend(pg_database_config):
    backend = PostgreSQLBackend(pg_database_config)
    try:
        yield backend
    finally:
        backend.get_pool().close_all()


def _count_updates(backend, table):
    """Count physical updates, including two writes to a row in the same transaction."""
    with backend.transaction() as conn:
        conn.execute("CREATE TABLE writes (n integer)")
        conn.execute(
            "CREATE FUNCTION count_fts_updates() RETURNS trigger LANGUAGE plpgsql AS $$ "
            "BEGIN INSERT INTO writes VALUES (1); RETURN NEW; END $$"
        )
        conn.execute(
            f"CREATE TRIGGER count_fts_updates AFTER UPDATE ON {backend.escape_identifier(table)} "
            "FOR EACH ROW EXECUTE FUNCTION count_fts_updates()"
        )


def _writes(backend):
    count = backend.execute("SELECT count(*) FROM writes").scalar
    backend.execute("TRUNCATE writes")
    return count


def _trigger_oid(backend, table, name):
    return backend.execute(
        "SELECT oid FROM pg_trigger WHERE tgrelid=%s::regclass AND tgname=%s", (table, name)
    ).scalar


@pytest.mark.integration
def test_media_fts_excludes_an_original_until_it_has_text(fts_backend):
    backend = fts_backend
    backend.execute("CREATE TABLE media (id integer, type text, title text, content text)")
    backend.execute("INSERT INTO media VALUES (1, 'image', 'flower', '')")
    backend.create_fts_table("media_fts", "media", ["title", "content"])
    backend.execute("INSERT INTO media VALUES (2, 'image', 'flower', '')")
    assert backend.execute("SELECT count(*) FROM media WHERE media_fts_tsv IS NOT NULL").scalar == 0

    _count_updates(backend, "media")
    backend.create_fts_table("media_fts", "media", ["title", "content"])
    assert _writes(backend) == 0

    backend.execute("UPDATE media SET content='botanical notes' WHERE id=2")
    assert backend.execute("SELECT id FROM media WHERE media_fts_tsv @@ plainto_tsquery('botanical')").scalar == 2


@pytest.mark.integration
def test_media_owner_reopen_accepts_a_null_vector_for_a_retained_image(fts_backend):
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.media_db.schema.postgres_runtime_validation import (
        validate_postgres_owner_reopen,
    )

    db = MediaDatabase(":memory:", client_id="341", backend=fts_backend)
    try:
        db.add_media_with_keywords(
            title="Flower", content="", media_type="image", owner_user_id=341, source_hash="a" * 64,
        )
        with fts_backend.transaction() as conn:
            validate_postgres_owner_reopen(db, conn)
    finally:
        db.close_connection()


@pytest.mark.integration
def test_healthy_setup_preserves_trigger_and_changes_columns_on_the_first_call(fts_backend):
    from tldw_Server_API.app.core.DB_Management.backends.base import FTSQuery

    backend = fts_backend
    backend.execute("CREATE TABLE documents (id integer, title text, body text)")
    backend.execute("INSERT INTO documents VALUES (1,'oldterm','newterm'), (2,'oldterm','newterm')")
    _count_updates(backend, "documents")
    backend.create_fts_table("documents_fts", "documents", ["title"])
    assert _writes(backend) == 2
    oid = _trigger_oid(backend, "documents", "update_documents_fts_tsv_trigger")
    backend.create_fts_table("documents_fts", "documents", ["title"])
    assert _writes(backend) == 0
    assert _trigger_oid(backend, "documents", "update_documents_fts_tsv_trigger") == oid
    backend.create_fts_table("documents_fts", "documents", ["body"])
    assert _writes(backend) == 2
    assert not backend.fts_search(FTSQuery(query="oldterm", table="documents_fts")).rows
    assert len(backend.fts_search(FTSQuery(query="newterm", table="documents_fts")).rows) == 2
    backend.execute("UPDATE documents SET body='revised' WHERE id=1")
    assert len(backend.fts_search(FTSQuery(query="revised", table="documents_fts")).rows) == 1


@pytest.mark.integration
def test_chacha_owner_provisions_and_rebuilds_historical_vectors_once(fts_backend):
    from tldw_Server_API.app.core.DB_Management.chacha import postgres_schema
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = fts_backend
    db = CharactersRAGDB(":memory:", client_id="341", backend=backend)
    try:
        db.add_note(title="Legacy", content="spruce")
        db.add_note(title="Other", content="alder")
        _count_updates(backend, "notes")
        trigger = "update_notes_fts_tsv_trigger"
        oid = _trigger_oid(backend, "notes", trigger)
        with backend.transaction() as conn:
            postgres_schema._ensure_postgres_fts(db.ctx, conn)
        assert _writes(backend) == 0
        assert _trigger_oid(backend, "notes", trigger) == oid
        with backend.transaction() as conn:
            conn.execute("ALTER TABLE notes DISABLE TRIGGER update_notes_fts_tsv_trigger")
            conn.execute("UPDATE notes SET notes_fts_tsv=NULL")
            conn.execute("ALTER TABLE notes ENABLE TRIGGER update_notes_fts_tsv_trigger")
            conn.execute("TRUNCATE writes")
        db.rebuild_full_text_indexes()
        assert _writes(backend) == 2
        assert backend.execute("SELECT count(*) FROM notes WHERE notes_fts_tsv @@ plainto_tsquery('spruce')").scalar == 1
        db.rebuild_full_text_indexes()
        assert _writes(backend) == 2
        assert _trigger_oid(backend, "notes", trigger) == oid
    finally:
        db.close_connection()


@pytest.mark.integration
def test_chacha_owner_reopen_migrates_a_previously_configured_column_set(fts_backend):
    from tldw_Server_API.app.core.DB_Management.backends.base import FTSQuery
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = fts_backend
    db = CharactersRAGDB(":memory:", client_id="341", backend=backend)
    try:
        db.add_note(title="Pine", content="juniper")
        backend.create_fts_table("notes_fts", "notes", ["title"])
        # A normal write uses the legacy title-only trigger regardless of how it was installed.
        backend.execute("UPDATE notes SET title='Pine'")
        _count_updates(backend, "notes")
        reopened = CharactersRAGDB(":memory:", client_id="341", backend=backend)
        try:
            assert _writes(backend) == 1
            assert len(backend.fts_search(FTSQuery(query="juniper", table="notes_fts")).rows) == 1
        finally:
            reopened.close_connection()
    finally:
        db.close_connection()


@pytest.mark.integration
def test_media_owner_bootstrap_and_explicit_claims_rebuild_write_once(fts_backend):
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.DB_Management.media_db.schema.fts_structures import ensure_postgres_fts

    backend = fts_backend
    db = MediaDatabase(":memory:", client_id="341", backend=backend)
    try:
        media_id, _, _ = db.add_media_with_keywords(title="Retained", content="First source", media_type="text")
        db.upsert_claims([{
            "media_id": media_id, "claim_text": "fennel", "extractor": "test",
            "extractor_version": "1", "chunk_hash": "first-source",
        }])
        _count_updates(backend, "claims")
        trigger = "update_claims_fts_tsv_trigger"
        oid = _trigger_oid(backend, "claims", trigger)
        with backend.transaction() as conn:
            ensure_postgres_fts(db, conn)
        assert _writes(backend) == 0
        assert _trigger_oid(backend, "claims", trigger) == oid
        with backend.transaction() as conn:
            conn.execute("ALTER TABLE claims DISABLE TRIGGER update_claims_fts_tsv_trigger")
            conn.execute("UPDATE claims SET claims_fts_tsv=NULL")
            conn.execute("ALTER TABLE claims ENABLE TRIGGER update_claims_fts_tsv_trigger")
            conn.execute("TRUNCATE writes")
        assert db.rebuild_claims_fts() == 1
        assert _writes(backend) == 1
        assert backend.execute("SELECT count(*) FROM claims WHERE claims_fts_tsv @@ plainto_tsquery('fennel')").scalar == 1
        assert _trigger_oid(backend, "claims", trigger) == oid
    finally:
        db.close_connection()


@pytest.mark.integration
def test_flashcard_shadow_setup_keeps_existing_vector_and_trigger(fts_backend):
    from tldw_Server_API.app.core.DB_Management.chacha import postgres_schema
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = fts_backend
    db = CharactersRAGDB(":memory:", client_id="341", backend=backend)
    try:
        deck = db.flashcard_store.add_deck("Colour cards")
        db.flashcard_store.add_flashcard({"deck_id": deck, "front": "indigo", "back": "blue"})
        _count_updates(backend, "flashcards")
        legacy_trigger = _trigger_oid(backend, "flashcards", "flashcards_fts_tsv_update")
        with backend.transaction() as conn:
            postgres_schema._ensure_postgres_flashcards_tsvector(db.ctx, conn)
            postgres_schema._ensure_postgres_fts(db.ctx, conn)
        assert _writes(backend) == 0
        assert _trigger_oid(backend, "flashcards", "flashcards_fts_tsv_update") == legacy_trigger
        assert backend.execute(
            "SELECT count(*) FROM flashcards WHERE flashcards_fts_tsv @@ plainto_tsquery('indigo')"
        ).scalar == 1
    finally:
        db.close_connection()


@pytest.mark.integration
def test_failed_column_migration_preserves_previous_trigger_and_can_retry(fts_backend):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError, FTSQuery

    backend = fts_backend
    backend.execute("CREATE TABLE documents (id integer, title text, body text)")
    backend.execute("INSERT INTO documents VALUES (1,'oldterm','newterm')")
    backend.create_fts_table("documents_fts", "documents", ["title"])
    oid = _trigger_oid(backend, "documents", "update_documents_fts_tsv_trigger")
    with pytest.raises(DatabaseError):
        backend.create_fts_table("documents_fts", "documents", ["missing_column"])
    assert _trigger_oid(backend, "documents", "update_documents_fts_tsv_trigger") == oid
    assert backend.fts_search(FTSQuery(query="oldterm", table="documents_fts")).rows
    backend.create_fts_table("documents_fts", "documents", ["body"])
    assert backend.fts_search(FTSQuery(query="newterm", table="documents_fts")).rows


@pytest.mark.integration
def test_owner_refuses_conflicting_named_index_without_changing_other_objects(fts_backend):
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    backend = fts_backend
    backend.execute("CREATE TABLE documents (id integer, title text)")
    backend.execute("CREATE TABLE other (id integer)")
    backend.execute("CREATE INDEX idx_documents_documents_fts_tsv ON other (id)")
    with pytest.raises(DatabaseError):
        backend.create_fts_table("documents_fts", "documents", ["title"])
    assert backend.execute(
        "SELECT indrelid::regclass::text FROM pg_index WHERE indexrelid='idx_documents_documents_fts_tsv'::regclass"
    ).scalar == "other"
    assert _trigger_oid(backend, "documents", "update_documents_fts_tsv_trigger") is None
