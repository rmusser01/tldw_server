"""
Unit tests for ChatGrammarService.

Tests the llama.cpp grammar-library persistence service against the real
per-user ChaChaNotes database.
"""

from contextlib import contextmanager

import pytest

from tldw_Server_API.app.core.Character_Chat.chat_grammar import ChatGrammarService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, QueryResult
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.chacha import (
    document_generator_schema,
    feedback_schema,
    manuscript_version_schema,
    manuscript_word_counts,
    schema_bootstrap,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError


@pytest.mark.unit
def test_postgres_constructor_initializes_grammars_via_transient_transaction(monkeypatch):
    """PostgreSQL CharactersRAGDB construction must not pin _local.conn or leak a checkout."""
    backend = PostgreSQLBackend(
        DatabaseConfig(
            backend_type=BackendType.POSTGRESQL,
            pg_host="127.0.0.1",
            pg_database="test_db",
            pg_user="test_user",
            pg_password="test_password",  # pragma: allowlist secret
        )
    )
    state = {
        "active_checkouts": 0,
        "peak_checkouts": 0,
        "created_table": False,
        "acquired_lock": False,
    }

    @contextmanager
    def _transient_transaction():
        state["active_checkouts"] += 1
        state["peak_checkouts"] = max(state["peak_checkouts"], state["active_checkouts"])
        try:
            yield object()
        finally:
            state["active_checkouts"] -= 1

    def _execute(query, params=None, connection=None, **_kwargs):
        _ = params
        if connection is None:
            raise AssertionError("ensure_chat_grammars_table must pass the transient connection")
        if "'conversation_settings'" in query:  # the auxiliary chat tables' own readiness probe
            return QueryResult(rows=[{"ready": True}], rowcount=1)
        if "AS ready" in query:
            return QueryResult(rows=[{"ready": False}], rowcount=1)
        if "pg_advisory_xact_lock" in query:
            state["acquired_lock"] = True
        if "CREATE TABLE IF NOT EXISTS chat_grammars" in query:
            state["created_table"] = True
        return QueryResult(rows=[], rowcount=0)

    def _forbid_pool():
        raise AssertionError("CharactersRAGDB PostgreSQL bootstrap must not check out a thread-local pool connection")

    monkeypatch.setattr(schema_bootstrap, "_initialize_schema_postgres", lambda ctx: None)
    # These schemas have their own version markers and each migrates on its own lock-owning checkout.
    monkeypatch.setattr(feedback_schema, "ensure_postgres", lambda _backend: None)
    monkeypatch.setattr(manuscript_word_counts, "ensure_manuscript_word_counts", lambda _db: None)
    monkeypatch.setattr(document_generator_schema, "ensure_document_schema", lambda _db: None)
    monkeypatch.setattr(manuscript_version_schema, "ensure_manuscript_version_schema", lambda _db: None)
    monkeypatch.setattr(backend, "transaction", _transient_transaction)
    monkeypatch.setattr(backend, "execute", _execute)
    monkeypatch.setattr(backend, "get_pool", _forbid_pool)

    db = CharactersRAGDB(":memory:", client_id="owner", backend=backend)

    assert state["peak_checkouts"] == 1  # nosec B101
    assert state["active_checkouts"] == 0  # nosec B101
    assert state["acquired_lock"] is True  # nosec B101
    assert state["created_table"] is True  # nosec B101
    assert getattr(db._local, "conn", None) is None  # nosec B101
    assert getattr(db._local, "checkout_guard", None) is None  # nosec B101


@pytest.mark.unit
def test_sqlite_constructor_initializes_grammars_without_pinned_checkout(tmp_path):
    db = CharactersRAGDB(tmp_path / "init_grammars.db", client_id="owner")
    try:
        assert getattr(db._local, "conn", None) is None  # nosec B101
        assert db.count_chat_grammars() == 0  # nosec B101
    finally:
        db.close_connection()


@pytest.mark.unit
def test_warm_grammar_reads_issue_only_page_count_and_detail_queries(tmp_path):
    db = CharactersRAGDB(tmp_path / "queries.db", client_id="owner")
    try:
        key = db.insert_chat_grammar({"name": "One", "grammar_text": "root"})
        queries = []
        db.get_connection().set_trace_callback(queries.append)
        service = ChatGrammarService(db)
        assert service.list_grammars()[0]["id"] == key  # nosec B101
        assert service.count_grammars() == 1  # nosec B101
        assert service.get_grammar(key)["id"] == key  # nosec B101
        operations = [q.strip().split()[0].upper() for q in queries if "chat_grammars" in q.lower()]
        assert operations == ["SELECT", "SELECT", "SELECT"]  # nosec B101
    finally:
        db.close_connection()


class TestChatGrammarService:
    """Test grammar-library CRUD operations."""

    @pytest.mark.unit
    def test_chat_grammar_service_creates_and_reads_grammar(self, character_db):
        service = ChatGrammarService(character_db)

        grammar_id = service.create_grammar(
            name="JSON Root",
            description="Simple test grammar",
            grammar_text='root ::= "ok"',
        )

        grammar = service.get_grammar(grammar_id)

        assert grammar is not None
        assert grammar["id"] == grammar_id
        assert grammar["name"] == "JSON Root"
        assert grammar["validation_status"] == "unchecked"

    @pytest.mark.unit
    def test_chat_grammar_service_archives_without_deleting_text(self, character_db):
        service = ChatGrammarService(character_db)

        grammar_id = service.create_grammar(
            name="Archive Me",
            description="",
            grammar_text='root ::= "x"',
        )

        service.archive_grammar(grammar_id)

        grammar = service.get_grammar(grammar_id, include_archived=True)

        assert grammar is not None
        assert grammar["is_archived"] is True
        assert grammar["grammar_text"] == 'root ::= "x"'

    @pytest.mark.unit
    def test_chat_grammar_service_lists_active_grammars_by_default(self, character_db):
        service = ChatGrammarService(character_db)

        active_id = service.create_grammar(
            name="Active Grammar",
            description="",
            grammar_text='root ::= "active"',
        )
        archived_id = service.create_grammar(
            name="Archived Grammar",
            description="",
            grammar_text='root ::= "archived"',
        )
        service.archive_grammar(archived_id)

        grammars = service.list_grammars()

        assert [grammar["id"] for grammar in grammars] == [active_id]

    @pytest.mark.unit
    def test_chat_grammar_service_updates_grammar_and_bumps_version(self, character_db):
        service = ChatGrammarService(character_db)

        grammar_id = service.create_grammar(
            name="Versioned Grammar",
            description="v1",
            grammar_text='root ::= "v1"',
        )
        created = service.get_grammar(grammar_id)

        updated = service.update_grammar(
            grammar_id,
            {
                "description": "v2",
                "grammar_text": 'root ::= "v2"',
            },
            expected_version=created["version"],
        )

        assert updated["description"] == "v2"
        assert updated["grammar_text"] == 'root ::= "v2"'
        assert updated["version"] == created["version"] + 1

    @pytest.mark.unit
    def test_chat_grammar_service_rejects_stale_update_version(self, character_db):
        service = ChatGrammarService(character_db)

        grammar_id = service.create_grammar(
            name="Conflicted Grammar",
            description="v1",
            grammar_text='root ::= "v1"',
        )
        created = service.get_grammar(grammar_id)

        service.update_grammar(
            grammar_id,
            {"description": "v2"},
            expected_version=created["version"],
        )

        with pytest.raises(ConflictError, match="Version mismatch"):
            service.update_grammar(
                grammar_id,
                {"description": "v3"},
                expected_version=created["version"],
            )

    @pytest.mark.unit
    def test_chat_grammar_service_rejects_duplicate_names(self, character_db):
        service = ChatGrammarService(character_db)

        service.create_grammar(
            name="Duplicate Grammar",
            description="first",
            grammar_text='root ::= "first"',
        )

        with pytest.raises(ConflictError, match="already exists"):
            service.create_grammar(
                name="Duplicate Grammar",
                description="second",
                grammar_text='root ::= "second"',
            )

    @pytest.mark.unit
    def test_chat_grammar_service_soft_deletes_grammar(self, character_db):
        service = ChatGrammarService(character_db)

        grammar_id = service.create_grammar(
            name="Delete Me",
            description="",
            grammar_text='root ::= "gone"',
        )

        service.delete_grammar(grammar_id)

        assert service.get_grammar(grammar_id) is None
        deleted = service.get_grammar(grammar_id, include_deleted=True, include_archived=True)
        assert deleted is not None
        assert deleted["deleted"] is True

    @pytest.mark.unit
    def test_chat_grammar_service_scopes_same_name_per_client_on_shared_db(self, tmp_path):
        db_path = tmp_path / "shared_chacha.db"
        db_user_a = CharactersRAGDB(db_path=str(db_path), client_id="user-a")
        db_user_b = CharactersRAGDB(db_path=str(db_path), client_id="user-b")

        try:
            service_user_a = ChatGrammarService(db_user_a)
            service_user_b = ChatGrammarService(db_user_b)

            grammar_a = service_user_a.create_grammar(
                name="Shared Grammar",
                description="user a",
                grammar_text='root ::= "a"',
            )
            grammar_b = service_user_b.create_grammar(
                name="Shared Grammar",
                description="user b",
                grammar_text='root ::= "b"',
            )

            assert [item["id"] for item in service_user_a.list_grammars()] == [grammar_a]
            assert [item["id"] for item in service_user_b.list_grammars()] == [grammar_b]
            assert service_user_a.get_grammar(grammar_b, include_archived=True, include_deleted=True) is None
            assert service_user_b.get_grammar(grammar_a, include_archived=True, include_deleted=True) is None
        finally:
            db_user_a.close_connection()
            db_user_b.close_connection()
