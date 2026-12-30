"""Reconcile the relevant released catalog shapes without reconstructing history."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import build_research_study_rls_sql
from tldw_Server_API.app.core.DB_Management.chacha import (
    message_order_schema,
    postgres_schema,
    schema_bootstrap,
)
from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
from tldw_Server_API.app.core.DB_Management.chacha.migrations import postgres_steps, sqlite_steps
from tldw_Server_API.app.core.DB_Management.chacha.research_study_schema import RESEARCH_STUDY_SCHEMA
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.PersonaVisualConversion_DB import PersonaVideoStore
from tldw_Server_API.app.core.DB_Management.sql_utils import split_sql_statements
from tldw_Server_API.tests.DB_Management.test_conversation_assistant_startup import db_factory as db_factory

pytestmark = pytest.mark.integration


def _incoming_fingerprint_migration(ctx, connection):
    """Freeze the released incoming step; the union now owns a different catalog."""
    db = ctx.db
    postgres = db.backend_type.value == "postgresql"
    sql = db._MIGRATION_SQL_V78_TO_V79_POSTGRES if postgres else db._MIGRATION_SQL_V74_TO_V75
    for statement in split_sql_statements(sql):
        if postgres:
            db.backend.execute(statement, connection=connection)
        else:
            connection.execute(statement)
    version = db._get_schema_version_postgres(connection) if postgres else db._get_db_version(connection)
    if version != (79 if postgres else 75):
        raise CharactersRAGDBError("Frozen incoming fingerprint migration failed version verification.")


def _parent_order_migration(ctx, connection):
    """Install the released parent catalog, not incoming provenance at 77/81."""
    db = ctx.db
    postgres = db.backend_type.value == "postgresql"
    if postgres:
        version = db._get_schema_version_postgres(connection)
        message_order_schema.ensure_message_order_postgres(
            db.backend, connection, db._CONVERSATION_CREATE_FINGERPRINT_SCHEMA_POSTGRES
        )
        db._set_schema_version_postgres(connection, version + 1)
    else:
        version = db._get_db_version(connection)
        message_order_schema.ensure_message_order_sqlite(
            db.backend, connection, db._CONVERSATION_CREATE_FINGERPRINT_SCHEMA_SQLITE
        )
        connection.execute(
            "UPDATE db_schema_version SET version = ? WHERE schema_name = ? AND version = ?",
            (version + 1, db._SCHEMA_NAME, version),
        )


def _published_union_migration(ctx, connection):
    """Reproduce the published 79/83 catalog, which had no quota owner column."""
    from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import build_notes_provenance_rls_sql
    from tldw_Server_API.app.core.DB_Management.chacha.note_provenance_store import notes_provenance_schema_sql

    postgres = ctx.backend_type.value == "postgresql"
    _parent_order_migration(ctx, connection)
    connection.execute(notes_provenance_schema_sql(postgres=postgres))
    if postgres:
        for statement in build_notes_provenance_rls_sql():
            connection.execute(statement)


@pytest.mark.parametrize("catalog", ["pr3071", "incoming"])
def test_published_catalog_shapes_reconcile_without_changing_existing_messages(db_factory, monkeypatch, catalog):
    # The fixture supplies the real isolated backend; remove only the features
    # that the other released migration catalog had not installed.
    with monkeypatch.context() as previous:
        previous.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 75 if catalog == "pr3071" else 76)
        previous.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 79 if catalog == "pr3071" else 80)
        if catalog == "pr3071":
            previous.setattr(sqlite_steps, "_migrate_from_v74_to_v75", _parent_order_migration)
            previous.setattr(postgres_steps, "_migrate_from_v78_to_v79_postgres", _parent_order_migration)
        old = db_factory()
    postgres = old.backend_type.value == "postgresql"
    conversation = old.add_conversation({"title": "Preserved catalog"})
    message = old.add_message({"conversation_id": conversation, "sender": "user", "content": "Preserved question"})
    before = old.get_message_by_id(message)
    with old.transaction() as connection:
        if catalog == "pr3071":
            old.backend.execute(
                "ALTER TABLE conversations DROP COLUMN create_request_fingerprint", connection=connection
            )
        else:
            statements = (
                (
                    "DROP TRIGGER IF EXISTS messages_record_insertion_order ON messages",
                    "DROP TRIGGER IF EXISTS messages_lock_insertion_order ON messages",
                )
                if postgres
                else (
                    "DROP TRIGGER IF EXISTS messages_record_insertion_order",
                    "DROP TRIGGER IF EXISTS messages_lock_insertion_order",
                )
            )
            for sql in statements:
                old.backend.execute(sql, connection=connection)
            old.backend.execute("DROP TABLE IF EXISTS message_insertion_order", connection=connection)
            if postgres:
                for sql in (
                    "DROP FUNCTION IF EXISTS messages_record_insertion_order()",
                    "DROP FUNCTION IF EXISTS messages_lock_insertion_order()",
                    "DROP FUNCTION IF EXISTS message_insertion_order_immutable()",
                ):
                    old.backend.execute(sql, connection=connection)
    old.close_all_connections()

    upgraded = db_factory()
    with upgraded.transaction() as connection:
        columns = {row["name"] for row in upgraded.backend.get_table_info("conversations", connection=connection)}
        assert "create_request_fingerprint" in columns
        assert upgraded.backend.table_exists("workspace_chat_startup_receipts", connection=connection)
        assert upgraded.backend.table_exists("message_insertion_order", connection=connection)
        count = upgraded.backend.execute(
            "SELECT COUNT(*) AS total FROM message_insertion_order", connection=connection
        ).rows[0]["total"]
        assert count == (1 if catalog == "pr3071" else 0)
    assert upgraded.get_message_by_id(message) == before
    added = upgraded.add_message({"conversation_id": conversation, "sender": "assistant", "content": "New answer"})
    with upgraded.transaction() as connection:
        rows = upgraded.backend.execute(
            "SELECT message_id FROM message_insertion_order ORDER BY sequence", connection=connection
        ).rows
        assert [row["message_id"] for row in rows] == ([message, added] if catalog == "pr3071" else [added])
    upgraded.close_all_connections()
    reopened = db_factory()
    assert reopened.get_message_by_id(message) == before
    assert reopened.get_message_by_id(added)["content"] == "New answer"


@pytest.fixture(params=["parent", "incoming", "published_union", "dev"])
def released_catalog(db_factory, monkeypatch, request):
    """Use the owning isolated factory for each published lineage and union head."""
    catalog = request.param
    with monkeypatch.context() as historical:
        historical.setattr(
            CharactersRAGDB, "_CURRENT_SCHEMA_VERSION",
            {"parent": 77, "incoming": 78, "published_union": 79, "dev": 85}[catalog],
        )
        historical.setattr(
            CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION",
            {"parent": 81, "incoming": 82, "published_union": 83, "dev": 91}[catalog],
        )
        if catalog == "parent":
            for method in (
                "_migrate_from_v74_to_v75",
                "_migrate_from_v76_to_v77",
                "_migrate_from_v78_to_v79_postgres",
                "_migrate_from_v80_to_v81_postgres",
            ):
                steps = postgres_steps if method.endswith("_postgres") else sqlite_steps
                historical.setattr(steps, method, _parent_order_migration)
        elif catalog in ("incoming", "dev"):
            historical.setattr(sqlite_steps, "_migrate_from_v74_to_v75", _incoming_fingerprint_migration)
            historical.setattr(postgres_steps, "_migrate_from_v78_to_v79_postgres", _incoming_fingerprint_migration)
        else:
            historical.setattr(sqlite_steps, "_migrate_from_v78_to_v79", _published_union_migration)
            historical.setattr(postgres_steps, "_migrate_from_v82_to_v83_postgres", _published_union_migration)
        database = db_factory()
    if catalog in ("incoming", "dev"):
        assert not database.backend.table_exists("message_insertion_order")
        assert database.backend.table_exists("workspace_chat_startup_receipts")
    conversation = database.add_conversation({"title": "Retained union"})
    message = database.add_message({"conversation_id": conversation, "sender": "user", "content": "Retained question"})
    # Pre-Trash catalogs cannot use the current note writer's purge reservation lookup.
    with database.transaction() as connection:
        connection.execute(
            "INSERT INTO notes (id, title, content, last_modified, client_id, version, deleted, created_at) "
            "VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?, 1, FALSE, CURRENT_TIMESTAMP)",
            ("catalog-note", "Retained note", "Original body", database.client_id),
        )
        quota_columns = database.backend.get_table_info("native_chat_quota_intents", connection=connection)
        assert ("quota_owner_json" in {row["name"] for row in quota_columns}) == (catalog == "dev")
        connection.execute(
            "UPDATE conversations SET create_request_fingerprint = ? WHERE id = ?", ("a" * 64, conversation)
        )
        connection.execute(
            "INSERT INTO workspace_chat_startup_receipts "
            "(owner_user_id,key_digest,request_fingerprint,binding_digest,workspace_id,conversation_id) "
            "VALUES (?,?,?,?,?,?)",
            (database.owner_user_id, "b" * 64, "c" * 64, "d" * 64, "retained-workspace", conversation),
        )
    if catalog != "parent":
        store = database.note_provenance_store
        store.put("catalog-note", {"origin": "knowledge_qa", "trust_state": "cited_answer"}, expected_version=0)
        with database.transaction() as connection:
            store.claim_receipt("retained-request", "e" * 64, connection)
            store.complete_receipt("retained-request", "e" * 64, {"accepted_version": 1}, connection)
    return catalog, database, conversation, message


def _catalog_rows(database):
    """Capture durable values, including sequence numbers and immutable receipts."""
    queries = (
        ("conversations", "SELECT * FROM conversations ORDER BY 1"),
        ("messages", "SELECT * FROM messages ORDER BY 1"),
        ("notes", "SELECT * FROM notes ORDER BY 1"),
        ("message_insertion_order", "SELECT * FROM message_insertion_order ORDER BY 1"),
        ("workspace_chat_startup_receipts", "SELECT * FROM workspace_chat_startup_receipts ORDER BY 1"),
        ("notes_knowledge_provenance", "SELECT * FROM notes_knowledge_provenance ORDER BY 1"),
        ("notes_provenance_receipts", "SELECT * FROM notes_provenance_receipts ORDER BY 1"),
        ("document_chat_links", "SELECT * FROM document_chat_links ORDER BY 1"),
        ("research_study_outputs", "SELECT * FROM research_study_outputs ORDER BY 1, 2, 3"),
        ("persona_visual_packs", "SELECT * FROM persona_visual_packs ORDER BY 1"),
        ("persona_visual_assets", "SELECT * FROM persona_visual_assets ORDER BY 1"),
        ("persona_visual_pack_reviews", "SELECT * FROM persona_visual_pack_reviews ORDER BY 1"),
        ("persona_visual_conversion_sources", "SELECT * FROM persona_visual_conversion_sources ORDER BY 1"),
        (
            "persona_visual_conversion_publications",
            "SELECT * FROM persona_visual_conversion_publications ORDER BY 1, intent",
        ),
    )
    with database.transaction() as connection:
        rows = {}
        for table, query in queries:
            if database.backend.table_exists(table, connection=connection):
                rows[table] = [dict(row) for row in connection.execute(query).fetchall()]
            else:
                rows[table] = None
        return rows


def _assert_union_catalog(database):
    """The union owns all three catalogs and keeps PostgreSQL owner RLS forced."""
    with database.transaction() as connection:
        postgres = database.backend_type.value == "postgresql"
        version = (
            database._get_schema_version_postgres(connection) if postgres else database._get_db_version(connection)
        )
        assert version == (111 if postgres else 105)
        for table, column in (
            ("notes", "pinned_at"),
            ("conversations", "pinned_at"),
            ("native_chat_quota_intents", "quota_owner_json"),
            ("native_chat_asset_references", "role"),
            ("conversations", "source_incarnation_id"),
            ("conversations", "scope_epoch"),
            ("workspaces", "tool_policy_binding_revision"),
        ):
            assert column in {row["name"] for row in database.backend.get_table_info(table, connection=connection)}
        protected_tables = {
            "document_chat_links", "message_insertion_order", "notes_knowledge_provenance",
            "notes_provenance_receipts", "research_study_outputs", "persona_visual_conversion_sources",
            "persona_visual_conversion_publications",
        }
        for table in protected_tables:
            assert database.backend.table_exists(table, connection=connection)
        if postgres:
            rows = connection.execute(
                "SELECT relname,relrowsecurity,relforcerowsecurity FROM pg_class "
                "WHERE relnamespace = to_regnamespace(current_schema()) AND relname = ANY(?)",
                (sorted(protected_tables),),
            ).fetchall()
            assert {row["relname"] for row in rows} == protected_tables
            assert all(row["relrowsecurity"] and row["relforcerowsecurity"] for row in rows)
            policies = connection.execute(
                "SELECT tablename,qual,with_check FROM pg_policies "
                "WHERE schemaname = current_schema() AND tablename = ANY(?)",
                (sorted(protected_tables),),
            ).fetchall()
            assert len(policies) == len(protected_tables)
            assert {row["tablename"] for row in policies} == protected_tables
            assert all(
                "app.current_user_id" in row["qual"] and "app.current_user_id" in row["with_check"] for row in policies
            )


def _assert_preserved_rows(database, before):
    after = _catalog_rows(database)
    for table, rows in before.items():
        assert len(after[table]) == len(rows or [])
        for original, upgraded in zip(rows or [], after[table], strict=True):
            assert {column: upgraded[column] for column in original} == original


def _released_document_link_sql(*, postgres):
    """Freeze the Document Workspace catalog shared by the two released branches."""
    statements = (
        """CREATE TABLE document_chat_links (
            conversation_id TEXT PRIMARY KEY NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            source_incarnation_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            media_uuid TEXT NOT NULL
        )""",
        "CREATE INDEX idx_document_chat_links_owner_media ON document_chat_links(owner_id, media_uuid)",
    )
    if postgres:
        statements += (
            "ALTER TABLE document_chat_links ENABLE ROW LEVEL SECURITY",
            "ALTER TABLE document_chat_links FORCE ROW LEVEL SECURITY",
            """CREATE POLICY document_chat_links_owner ON document_chat_links
            USING (owner_id = current_setting('app.current_user_id', true))
            WITH CHECK (owner_id = current_setting('app.current_user_id', true))""",
        )
    return statements


def _install_released_document_links(ctx, connection):
    postgres = ctx.backend_type.value == "postgresql"
    for statement in _released_document_link_sql(postgres=postgres):
        ctx.backend.execute(statement, connection=connection)


def _released_dev_document_step(ctx, connection):
    _install_released_document_links(ctx, connection)
    source = 91 if ctx.backend_type.value == "postgresql" else 85
    query, params = ctx.prepare_statement(
        "UPDATE db_schema_version SET version = ? WHERE schema_name = ? AND version = ?",
        (source + 1, ctx.schema_name, source),
    )
    ctx.backend.execute(query, params, connection=connection)


def _install_released_study_catalog(ctx, connection):
    """At the dev head, Document Workspace and Study exist without the order ledger."""
    statements = RESEARCH_STUDY_SCHEMA
    if ctx.backend_type.value == "postgresql":
        statements += tuple(build_research_study_rls_sql())
    for statement in statements:
        ctx.backend.execute(statement, connection=connection)


@pytest.fixture(params=["published_chat", "dev_document"])
def collided_catalog(db_factory, monkeypatch, request):
    """Build the two collision inputs or the exact parents' post-collision catalogs."""
    catalog = request.param
    dev = catalog in ("dev_document", "dev_head", "latest_dev")
    versions = {
        "published_chat": (86, 92), "dev_document": (85, 91), "chat_union": (92, 98),
        "published_head": (87, 93), "dev_head": (89, 95), "latest_dev": (91, 97),
    }
    sqlite_version, postgres_version = versions[catalog]
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", sqlite_version)
        historical.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", postgres_version)
        if dev:
            historical.setattr(sqlite_steps, "_migrate_from_v74_to_v75", _incoming_fingerprint_migration)
            historical.setattr(postgres_steps, "_migrate_from_v78_to_v79_postgres", _incoming_fingerprint_migration)
        if catalog == "chat_union":
            # PR 3071 installed both workspace catalogs, not dev's pin columns.
            historical.setattr(sqlite_steps, "install_note_and_conversation_pins", lambda conn: None)
            historical.setattr(postgres_steps, "install_note_and_conversation_pins", lambda ctx, conn: None)
        if catalog == "published_head":
            historical.setattr(sqlite_steps, "_ensure_sqlite_workspace_catalogs", _install_released_document_links)
            historical.setattr(postgres_steps, "_ensure_postgres_workspace_catalogs", _install_released_document_links)
        elif catalog in ("dev_head", "latest_dev"):
            historical.setattr(sqlite_steps, "_migrate_from_v85_to_v86", _released_dev_document_step)
            historical.setattr(postgres_steps, "_migrate_from_v91_to_v92_postgres", _released_dev_document_step)
            historical.setattr(sqlite_steps, "_ensure_sqlite_workspace_catalogs", _install_released_study_catalog)
            historical.setattr(postgres_steps, "_ensure_postgres_workspace_catalogs", _install_released_study_catalog)
        database = db_factory()
    postgres = database.backend_type.value == "postgresql"
    conversation = database.add_conversation({"title": "Retained conversation"})
    message = database.add_message({"conversation_id": conversation, "sender": "user", "content": "Retained question"})
    incarnation = database.get_conversation_by_id(conversation)["source_incarnation_id"]
    with database.transaction() as connection:
        if catalog == "dev_document":
            # Exact Document Workspace v86/v92 shape from 13f78742, independent of production DDL.
            for statement in _released_document_link_sql(postgres=postgres):
                connection.execute(statement)
            connection.execute(
                "UPDATE db_schema_version SET version = ? WHERE schema_name = ? AND version = ?",
                (92 if postgres else 86, database._SCHEMA_NAME, 91 if postgres else 85),
            )
        document = catalog != "published_chat"
        if document:
            connection.execute(
                "INSERT INTO document_chat_links(conversation_id,source_incarnation_id,owner_id,media_uuid) "
                "VALUES (?,?,?,?)",
                (conversation, incarnation, database.owner_user_id, "retained-media"),
            )
        assert database.backend.table_exists("document_chat_links", connection=connection) is document
        assert database.backend.table_exists("message_insertion_order", connection=connection) is (not dev)
        assert database.backend.table_exists("research_study_outputs", connection=connection) is (
            catalog in ("dev_head", "latest_dev", "chat_union")
        )
        version = (
            database._get_schema_version_postgres(connection) if postgres else database._get_db_version(connection)
        )
        expected_version = postgres_version if postgres else sqlite_version
        if catalog == "dev_document":
            expected_version += 1
        assert version == expected_version
    if catalog in ("published_head", "dev_head", "latest_dev", "chat_union"):
        _seed_parent_head_data(database, include_dev_receipts=dev)
    return database, conversation, message


def _seed_parent_head_data(database, *, include_dev_receipts):
    owner_id = database.owner_user_id
    persona = database.create_persona_profile({"user_id": owner_id, "name": "Retained Persona"})
    database.create_persona_visual_pack(persona_id=persona, user_id=owner_id, title="Retained raster")
    if include_dev_receipts:
        database.workspace_store.upsert_workspace("retained-study", "Retained Study workspace")
        with database.transaction() as connection:
            connection.execute(
                "INSERT INTO research_study_outputs (owner_user_id, workspace_id, operation_id, "
                "request_fingerprint, output_kind, owner_id, generation_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (owner_id, "retained-study", "retained-publication", "a" * 64, "quiz", 101, "{}", "2026-12-01"),
            )
        store = PersonaVideoStore(database)
        source = store.register_source(
            source_id="a" * 32, persona_id=persona, user_id=owner_id, checksum="b" * 64, byte_size=12, kind="video",
        )
        store.publish_once(
            source=source, intent="c" * 64, authority_uuid=source["id"],
            generation=1, retain_source=True, publish=lambda: {"pack_id": "retained-pack"},
        )


def _assert_catalog_converges_and_reopens(db_factory, collided_catalog):
    old, conversation, message = collided_catalog
    before = _catalog_rows(old)
    old.close_all_connections()
    upgraded = db_factory()
    assert upgraded.backend.table_exists("document_chat_links")
    assert upgraded.backend.table_exists("message_insertion_order")
    _assert_union_catalog(upgraded)
    _assert_preserved_rows(upgraded, before)
    if before["document_chat_links"]:
        link = upgraded.conversation_store.get_document_chat_link(
            conversation, owner_id=upgraded.owner_user_id, media_uuid="retained-media",
        )
        assert link == before["document_chat_links"][0]
    added = upgraded.add_message({"conversation_id": conversation, "sender": "assistant", "content": "Union answer"})
    with upgraded.transaction() as connection:
        rows = connection.execute("SELECT sequence, message_id FROM message_insertion_order ORDER BY sequence").fetchall()
        assert [row["message_id"] for row in rows] == ([message, added] if before["message_insertion_order"] else [added])
        if before["message_insertion_order"]:
            assert rows[-1]["sequence"] > before["message_insertion_order"][-1]["sequence"]
    after = _catalog_rows(upgraded)
    upgraded.close_all_connections()
    reopened = db_factory()
    _assert_union_catalog(reopened)
    assert _catalog_rows(reopened) == after
    return reopened


@pytest.mark.parametrize("collided_catalog", ["chat_union"], indirect=True)
def test_unpinned_chat_union_joins_sync_and_pin_histories(db_factory, collided_catalog):
    old, conversation, _ = collided_catalog
    with old.transaction() as conn:
        assert not old.backend.table_exists("message_files", connection=conn)
        for table in ("notes", "conversations"):
            assert "pinned_at" not in {c["name"] for c in old.backend.get_table_info(table, connection=conn)}
    upgraded = _assert_catalog_converges_and_reopens(db_factory, collided_catalog)
    with upgraded.transaction() as conn:
        for table in ("notes_sync_first_create_receipts", "notes_purged_identities", "message_files", "sync_outbox"):
            assert upgraded.backend.table_exists(table, connection=conn)
        assert conn.execute("SELECT pinned_at FROM conversations WHERE id=?", (conversation,)).fetchone()["pinned_at"] is None


def test_same_version_catalogs_converge_and_reopen(db_factory, collided_catalog):
    _assert_catalog_converges_and_reopens(db_factory, collided_catalog)


@pytest.mark.parametrize("collided_catalog", ["published_head", "dev_head"], indirect=True)
def test_parent_heads_converge_and_reopen(db_factory, collided_catalog, request, tmp_path):
    upgraded = _assert_catalog_converges_and_reopens(db_factory, collided_catalog)
    config = (
        request.getfixturevalue("pg_secondary_database_config")
        if upgraded.backend_type.value == "postgresql" else None
    )
    backend = DatabaseBackendFactory.create_backend(config) if config else None
    fresh = CharactersRAGDB(tmp_path / "fresh.db", client_id=upgraded.client_id, backend=backend)
    try:
        _assert_union_catalog(fresh)
        assert _workspace_constraint_and_index_catalog(upgraded) == _workspace_constraint_and_index_catalog(fresh)
    finally:
        fresh.close_all_connections()


@pytest.mark.parametrize("collided_catalog", ["latest_dev"], indirect=True)
def test_latest_dev_catalog_preserves_revision_authority_across_upgrade(db_factory, collided_catalog):
    old, conversation, _ = collided_catalog
    with old.transaction() as connection:
        for deleted in (True, False):
            connection.execute("UPDATE conversations SET deleted = ? WHERE id = ?", (deleted, conversation))
        revision = connection.execute(
            "SELECT tool_policy_binding_revision FROM workspaces WHERE id = ?", ("retained-study",),
        ).fetchone()["tool_policy_binding_revision"]
        assert connection.execute(
            "SELECT scope_epoch FROM conversations WHERE id = ?", (conversation,),
        ).fetchone()["scope_epoch"] == 2
    assert len(revision) == 32

    reopened = _assert_catalog_converges_and_reopens(db_factory, collided_catalog)

    with reopened.transaction() as connection:
        assert connection.execute(
            "SELECT scope_epoch FROM conversations WHERE id = ?", (conversation,),
        ).fetchone()["scope_epoch"] == 2
        row = connection.execute(
            "SELECT tool_policy_binding_revision, tool_policy_profile_id, tool_policy_profile_eligibility_epoch "
            "FROM workspaces WHERE id = ?", ("retained-study",),
        ).fetchone()
    assert tuple(row[key] for key in (
        "tool_policy_binding_revision", "tool_policy_profile_id", "tool_policy_profile_eligibility_epoch",
    )) == (revision, None, None)


@pytest.mark.parametrize("db_factory", ["sqlite"], indirect=True)
@pytest.mark.parametrize("collided_catalog", ["latest_dev"], indirect=True)
def test_latest_dev_sqlite_review_index_failure_rolls_back_reconciliation(db_factory, collided_catalog):
    old, _, _ = collided_catalog
    with old.transaction() as connection:
        connection.execute("DROP INDEX uq_flashcard_active_review_scope")
        connection.execute(
            "CREATE INDEX uq_flashcard_active_review_scope ON flashcard_review_sessions (scope_key)"
        )
    before = _catalog_rows(old)
    old.close_connection()

    with pytest.raises(CharactersRAGDBError, match="Unexpected uq_flashcard_active_review_scope definition"):
        db_factory()

    with old.transaction() as connection:
        assert old._get_db_version(connection) == 91
        assert not old.backend.table_exists("message_insertion_order", connection=connection)
    assert _catalog_rows(old) == before


@pytest.mark.parametrize("db_factory", ["sqlite"], indirect=True)
def test_dev_outbox_upgrade_rejects_bad_review_index_before_chat_commit(db_factory, monkeypatch):
    with monkeypatch.context() as previous:
        previous.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 102)
        old = db_factory()
    with old.transaction() as conn:
        # The dev outbox predates this PR's insertion ledger.
        conn.execute("DROP TRIGGER messages_record_insertion_order")
        conn.execute("DROP TABLE message_insertion_order")
        conn.execute("DROP INDEX uq_flashcard_active_review_scope")
        conn.execute("CREATE INDEX uq_flashcard_active_review_scope ON flashcard_review_sessions (scope_key)")
    old.close_connection()

    with pytest.raises(CharactersRAGDBError, match="Unexpected uq_flashcard_active_review_scope definition"):
        db_factory()
    with old.transaction() as conn:
        assert old._get_db_version(conn) == 102
        assert not old.backend.table_exists("message_insertion_order", connection=conn)
        assert old.backend.table_exists("sync_outbox", connection=conn)


def _workspace_constraint_and_index_catalog(database):
    tables = {
        "document_chat_links", "message_insertion_order", "workspace_chat_startup_receipts",
        "notes_knowledge_provenance", "notes_provenance_receipts", "research_study_outputs",
        "persona_visual_packs", "persona_visual_assets",
        "persona_visual_conversion_sources", "persona_visual_conversion_publications",
    }
    with database.transaction() as connection:
        if database.backend_type.value == "postgresql":
            rows = connection.execute(
                "SELECT 'index' AS kind, tablename, indexname AS name, indexdef AS definition "
                "FROM pg_indexes WHERE schemaname = current_schema() "
                "UNION ALL "
                "SELECT 'constraint', c.relname, p.conname, pg_get_constraintdef(p.oid) "
                "FROM pg_constraint p JOIN pg_class c ON c.oid = p.conrelid "
                "WHERE c.relnamespace = to_regnamespace(current_schema())"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT type AS kind, tbl_name AS tablename, name, sql AS definition "
                "FROM sqlite_master WHERE type IN ('table', 'index')"
            ).fetchall()
    return {
        (row["kind"], row["tablename"], row["name"]): " ".join(row["definition"].split()) if row["definition"] else None
        for row in rows if row["tablename"] in tables
    }


@pytest.mark.parametrize("db_factory", ["postgres"], indirect=True)
@pytest.mark.parametrize("collided_catalog", ["published_head"], indirect=True)
def test_published_v93_postgres_reviews_upgrade_and_write(db_factory, collided_catalog):
    old, _, _ = collided_catalog
    deck = old.flashcard_store.add_deck("Retained review deck")
    card = old.flashcard_store.add_flashcard({"deck_id": deck, "front": "Question", "back": "Answer"})
    with old.transaction() as connection:
        assert old._get_schema_version_postgres(connection) == 93
        # The dev bootstrap used to construct the fixture adds columns that
        # the published V93 fast-upgrade input did not have.
        connection.execute("ALTER TABLE flashcard_reviews DROP COLUMN pre_review_state_json, DROP COLUMN deleted")
        legacy_id = connection.execute(
            "INSERT INTO flashcard_reviews(card_id, reviewed_at, rating, client_id, was_lapse) "
            "SELECT id, ?, ?, ?, ? FROM flashcards WHERE uuid = ? RETURNING id",
            ("2026-12-01T00:00:00Z", 2, old.client_id, False, card),
        ).fetchone()["id"]
    old.close_all_connections()

    upgraded = db_factory()
    with upgraded.transaction() as connection:
        assert upgraded._get_schema_version_postgres(connection) == 111
        columns = connection.execute(
            "SELECT column_name, data_type, is_nullable, column_default FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = 'flashcard_reviews' "
            "AND column_name IN ('pre_review_state_json', 'deleted')"
        ).fetchall()
        assert {row["column_name"]: (row["data_type"], row["is_nullable"], row["column_default"]) for row in columns} == {
            "pre_review_state_json": ("text", "YES", None),
            "deleted": ("boolean", "NO", "false"),
        }
        legacy = connection.execute(
            "SELECT rating, pre_review_state_json, deleted FROM flashcard_reviews WHERE id = ?", (legacy_id,)
        ).fetchone()
        assert dict(legacy) == {"rating": 2, "pre_review_state_json": None, "deleted": False}
    upgraded.flashcard_store.review_flashcard(card, 3)
    with upgraded.transaction() as connection:
        latest = connection.execute(
            "SELECT r.id, r.rating, r.pre_review_state_json, r.deleted FROM flashcard_reviews r "
            "JOIN flashcards f ON f.id = r.card_id WHERE f.uuid = ? ORDER BY r.id DESC LIMIT 1",
            (card,),
        ).fetchone()
        assert latest["id"] > legacy_id
        assert latest["rating"] == 3
        assert latest["pre_review_state_json"]
        assert latest["deleted"] is False


def test_chat_macro_branch_linked_columns_upgrade_parity(db_factory, monkeypatch):
    linked_columns = (
        "execution_strategy",
        "fallback_reason",
        "retention_intent",
        "retention_source",
        "acp_root_session_id",
        "acp_latest_session_id",
        "acp_generation",
        "acp_history_revision",
        "acp_history_status",
        "acp_runtime_status",
        "acp_active_receipt_id",
        "acp_cleanup_receipt_id",
        "acp_history_expires_at",
    )
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 104)
        historical.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 110)
        old = db_factory()
    postgres = old.backend_type.value == "postgresql"
    with old.transaction() as connection:
        if postgres:
            for column in linked_columns:
                old.backend.execute(
                    f"ALTER TABLE chat_macro_run_branches DROP COLUMN IF EXISTS {column}",  # nosec B608
                    connection=connection,
                )
        else:
            old.backend.execute("DROP TABLE chat_macro_run_branches", connection=connection)
            old.backend.execute(
                """
                CREATE TABLE chat_macro_run_branches (
                  branch_id            TEXT PRIMARY KEY,
                  run_id               TEXT NOT NULL REFERENCES chat_macro_runs(run_id) ON DELETE CASCADE,
                  step_id              TEXT NOT NULL,
                  label                TEXT,
                  status               TEXT NOT NULL DEFAULT 'pending',
                  attempt_count        INTEGER NOT NULL DEFAULT 0,
                  prompt_digest        TEXT,
                  output_text          TEXT,
                  citations            TEXT NOT NULL DEFAULT '[]',
                  usage                TEXT NOT NULL DEFAULT '{}',
                  acp_child_session_id TEXT,
                  retained             BOOLEAN NOT NULL DEFAULT 0,
                  error_code           TEXT,
                  error_message        TEXT,
                  created_at           DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                  completed_at         DATETIME
                )
                """,
                connection=connection,
            )
            old.backend.execute(
                "CREATE UNIQUE INDEX idx_chat_macro_run_branches_run_step ON chat_macro_run_branches(run_id, step_id)",
                connection=connection,
            )
        pre_columns = {
            row["name"] for row in old.backend.get_table_info("chat_macro_run_branches", connection=connection)
        }
        assert pre_columns.isdisjoint(linked_columns)
        old.backend.execute(
            "INSERT INTO chat_macro_runs (run_id, user_id, macro_name, macro_command) VALUES (?, ?, ?, ?)",
            ("r-linked", "7", "wrapup", "wrapup"),
            connection=connection,
        )
        old.backend.execute(
            "INSERT INTO chat_macro_run_branches (branch_id, run_id, step_id, status, retained) "
            "VALUES (?, ?, ?, ?, ?)",
            ("b-linked", "r-linked", "s-1", "completed", True),
            connection=connection,
        )
    old.close_all_connections()

    upgraded = db_factory()
    with upgraded.transaction() as connection:
        version = (
            upgraded._get_schema_version_postgres(connection) if postgres else upgraded._get_db_version(connection)
        )
        assert version == (111 if postgres else 105)
        columns = {
            row["name"]
            for row in upgraded.backend.get_table_info("chat_macro_run_branches", connection=connection)
        }
        assert set(linked_columns).issubset(columns)
        row = upgraded.backend.execute(
            "SELECT retained, acp_history_status, acp_runtime_status, acp_generation, acp_history_revision "
            "FROM chat_macro_run_branches WHERE branch_id = ?",
            ("b-linked",),
            connection=connection,
        ).rows[0]
        assert bool(row["retained"]) is True
        assert row["acp_history_status"] == "none"
        assert row["acp_runtime_status"] == "not_created"
        assert row["acp_generation"] == 0
        assert row["acp_history_revision"] == 0

    from tldw_Server_API.app.core.Chat_Macros.repository import ChatMacroRepository

    repo = ChatMacroRepository(upgraded)
    created_run = repo.create_run(
        user_id="7",
        macro_name="wrapup",
        macro_command="wrapup",
        normalized_args={},
    )
    repo.upsert_branch(
        created_run.run_id,
        branch_id="b-rt",
        step_id="s-rt",
        status="running",
    )
    assert repo.advance_acp_head(created_run.run_id, "b-rt", 0, 0, "sess-rt-1", "rcpt-rt-1", user_id="7") is True
    assert (
        repo.advance_acp_head(
            created_run.run_id, "b-rt", 1, 1, "sess-rt-2", "rcpt-rt-2", new_generation=1, user_id="7"
        )
        is True
    )
    assert (
        repo.advance_acp_head(
            created_run.run_id, "b-rt", 1, 2, "sess-wrong-owner", "rcpt-wrong-owner", new_generation=1, user_id="999"
        )
        is False
    )
    branch_rt = repo.list_branches(created_run.run_id)[0]
    assert branch_rt.acp_root_session_id == "sess-rt-1"
    assert branch_rt.acp_latest_session_id == "sess-rt-2"
    assert branch_rt.acp_active_receipt_id == "rcpt-rt-2"
    assert branch_rt.acp_generation == 1
    assert branch_rt.acp_history_revision == 2


def test_pg_v111_installs_chat_macro_linked_columns_before_version_bump(monkeypatch):
    backend, connection = Mock(), object()
    backend.table_exists.return_value = True
    ctx = SimpleNamespace(backend=backend, schema_name="rag_char_chat_schema")
    recorded_versions: list[int] = []
    monkeypatch.setattr(
        postgres_schema,
        "_set_schema_version_postgres",
        lambda _ctx, _conn, version: recorded_versions.append(version),
    )

    postgres_steps._migrate_from_v110_to_v111_postgres(ctx, connection)

    calls = backend.execute.call_args_list
    ddl = "\n".join(call.args[0] for call in calls)
    assert "ADD COLUMN IF NOT EXISTS execution_strategy TEXT" in ddl
    assert "ADD COLUMN IF NOT EXISTS acp_history_expires_at TIMESTAMPTZ" in ddl
    assert "ADD COLUMN IF NOT EXISTS acp_history_status TEXT NOT NULL DEFAULT 'none'" in ddl
    assert "ADD COLUMN IF NOT EXISTS acp_runtime_status TEXT NOT NULL DEFAULT 'not_created'" in ddl
    assert len(calls) == 13
    assert all(call.kwargs["connection"] is connection for call in calls)
    assert recorded_versions == [111]


def test_pg_v98_installs_review_columns_before_version_bump(monkeypatch):
    backend, connection = Mock(), object()
    ctx = SimpleNamespace(backend=backend, schema_name="rag_char_chat_schema")
    monkeypatch.setattr(postgres_steps, "_ensure_postgres_workspace_catalogs", lambda *_: None)
    monkeypatch.setattr(postgres_schema, "_get_schema_version_postgres", lambda *_: 98)

    postgres_steps._migrate_from_v97_to_v98_postgres(ctx, connection)

    calls = backend.execute.call_args_list
    ddl = " ".join(call.args[0] for call in calls[:-1])
    assert "ADD COLUMN IF NOT EXISTS pre_review_state_json TEXT" in ddl
    assert "ADD COLUMN IF NOT EXISTS deleted BOOLEAN NOT NULL DEFAULT FALSE" in ddl
    assert "SET version = 98 WHERE schema_name = %s AND version = 97" in calls[-1].args[0]
    assert all(call.kwargs["connection"] is connection for call in calls)


@pytest.mark.parametrize("db_factory", ["sqlite"], indirect=True)
@pytest.mark.parametrize("collided_catalog", ["published_head"], indirect=True)
def test_published_v87_sqlite_late_failure_rolls_back_table_copy(db_factory, collided_catalog, monkeypatch):
    old, _, _ = collided_catalog
    pack, = _catalog_rows(old)["persona_visual_packs"]
    old.create_persona_visual_asset(
        pack_id=pack["id"], persona_id=pack["persona_id"], user_id=pack["user_id"], asset_role="frame",
        storage_key="retained.png", original_filename=None, mime_type="image/png", byte_size=12,
        checksum_sha256="d" * 64, asset_id="retained-frame",
    )
    with old.transaction() as connection:
        connection.execute(
            "INSERT INTO persona_visual_pack_reviews "
            "(id, pack_id, user_id, reviewer_user_id, fingerprint, pack_version, reviewed_at, created_at) "
            "VALUES ('retained-review', ?, ?, ?, ?, 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)",
            (pack["id"], pack["user_id"], pack["user_id"], "e" * 64),
        )
    before = _catalog_rows(old)
    catalog_before = _workspace_constraint_and_index_catalog(old)
    old.close_connection()
    migrate = sqlite_steps._migrate_from_v102_to_v103_sqlite

    def fail_after_v103(ctx, connection):
        migrate(ctx, connection)
        assert ctx.db._get_db_version(connection) == 103
        raise CharactersRAGDBError("injected late SQLite migration failure")

    with monkeypatch.context() as failure:
        failure.setattr(sqlite_steps, "_migrate_from_v102_to_v103_sqlite", fail_after_v103)
        with pytest.raises(CharactersRAGDBError, match="injected late SQLite migration failure"):
            db_factory()

    with old.transaction() as connection:
        assert old._get_db_version(connection) == 87
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert _workspace_constraint_and_index_catalog(old) == catalog_before
    assert _catalog_rows(old) == before
    old.close_all_connections()

    upgraded = db_factory()
    _assert_union_catalog(upgraded)
    _assert_preserved_rows(upgraded, before)
    with upgraded.transaction() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("collided_catalog", ["dev_document"], indirect=True)
def test_same_version_upgrade_rolls_back_an_incomplete_document_catalog(db_factory, collided_catalog):
    old, _, _ = collided_catalog
    before = _catalog_rows(old)
    postgres = old.backend_type.value == "postgresql"
    with old.transaction() as connection:
        connection.execute("DROP INDEX idx_document_chat_links_owner_media")
    old.close_connection()
    reason = (
        "Unsupported PostgreSQL columns, ownership, constraints or indexes for document_chat_links"
        if postgres
        else "Document chat links"
    )
    with pytest.raises(CharactersRAGDBError, match=reason):
        db_factory()
    with old.transaction() as connection:
        version = old._get_schema_version_postgres(connection) if postgres else old._get_db_version(connection)
        assert version == (92 if postgres else 86)
    assert _catalog_rows(old) == before


@pytest.mark.parametrize("missing", ["document_index", "order_trigger"])
def test_merged_catalog_reopen_rejects_drift(db_factory, missing):
    """A final version marker isn't authority to trust a weakened catalog."""
    database = db_factory()
    postgres = database.backend_type.value == "postgresql"
    with database.transaction() as connection:
        if missing == "document_index":
            connection.execute("DROP INDEX idx_document_chat_links_owner_media")
            reason = (
                "Unsupported PostgreSQL columns, ownership, constraints or indexes for document_chat_links"
                if postgres
                else "Document chat links"
            )
        else:
            connection.execute(
                "DROP TRIGGER messages_record_insertion_order ON messages" if postgres
                else "DROP TRIGGER messages_record_insertion_order"
            )
            reason = "Message insertion order"
    database.close_all_connections()
    with pytest.raises(CharactersRAGDBError, match=reason):
        db_factory()


@pytest.mark.parametrize("db_factory", ["postgres"], indirect=True)
def test_merged_postgres_catalog_requires_forced_document_owner_policy(db_factory):
    database = db_factory()
    with database.transaction() as connection:
        connection.execute("ALTER TABLE document_chat_links NO FORCE ROW LEVEL SECURITY")
    database.close_all_connections()
    with pytest.raises(CharactersRAGDBError, match="Unsupported PostgreSQL tenant policy for document_chat_links"):
        db_factory()


@pytest.mark.parametrize("db_factory", ["postgres"], indirect=True)
@pytest.mark.parametrize("drift", ["missing", "extra-permissive"])
def test_merged_postgres_catalog_rejects_order_policy_inventory_drift(db_factory, drift):
    database = db_factory()
    with database.transaction() as connection:
        connection.execute(
            "DROP POLICY message_insertion_order_tenant_isolation ON message_insertion_order"
            if drift == "missing" else
            "CREATE POLICY unexpected_order_policy ON message_insertion_order FOR SELECT USING (false)"
        )
    database.close_all_connections()
    with pytest.raises(CharactersRAGDBError, match="Message insertion order.*policy"):
        db_factory()


@pytest.mark.parametrize("db_factory", ["postgres"], indirect=True)
@pytest.mark.parametrize("clause", ["using", "with-check"])
def test_merged_postgres_catalog_rejects_owner_policy_literal_drift(db_factory, clause):
    database = db_factory()
    with database.transaction() as connection:
        connection.execute(
            "ALTER POLICY document_chat_links_owner ON document_chat_links "
            "USING (owner_id = current_setting('app.current_user_id ', true))"
            if clause == "using" else
            "ALTER POLICY document_chat_links_owner ON document_chat_links "
            "WITH CHECK (owner_id = current_setting('app.current_user_id ', true))"
        )
    database.close_all_connections()
    with pytest.raises(CharactersRAGDBError, match="Document chat links.*policy"):
        db_factory()


@pytest.mark.parametrize("field", ["qual", "with_check"])
@pytest.mark.parametrize(
    "setting",
    [
        pytest.param("app.current_user_id ", id="whitespace"),
        pytest.param("APP.current_user_id", id="case"),
        pytest.param("app.current_user_id::text", id="cast-text"),
    ],
)
def test_postgres_owner_policy_preserves_quoted_setting(field, setting):
    predicate = "owner_id = current_setting('app.current_user_id', true)"
    formatted = "(owner_id = current_setting('app.current_user_id'::text, true))"
    policy = {
        "policyname": "document_chat_links_owner", "permissive": "PERMISSIVE", "roles": "{public}",
        "cmd": "ALL", "qual": formatted, "with_check": formatted,
    }
    backend = Mock()
    backend.execute.return_value.rows = [policy]
    ctx = SimpleNamespace(
        backend=backend,
        normalize_postgres_catalog_expression=ChaChaContext.normalize_postgres_catalog_expression,
    )
    args = {"table": "document_chat_links", "policy_name": "document_chat_links_owner", "predicate": predicate}
    connection = object()
    assert postgres_steps._postgres_owner_policy_matches(ctx, connection, **args)
    policy[field] = formatted.replace("'app.current_user_id'", f"'{setting}'")
    assert not postgres_steps._postgres_owner_policy_matches(ctx, connection, **args)


@pytest.mark.parametrize("drift", [None, "qual", "with_check"], ids=["exact", "using-drift", "check-drift"])
def test_postgres_order_policy_requires_exact_predicates(drift):
    owner = "owner_id = current_setting('app.current_user_id'::text, true)"
    order_owner = """EXISTS (SELECT 1 FROM messages message
        WHERE ((message.id = message_insertion_order.message_id)
            AND (message.client_id = current_setting('app.current_user_id'::text, true))))"""
    document_policy = {
        "policyname": "document_chat_links_owner", "permissive": "PERMISSIVE", "roles": "{public}",
        "cmd": "ALL", "qual": owner, "with_check": owner,
    }
    order_policy = {
        **document_policy, "policyname": "message_insertion_order_tenant_isolation",
        "qual": order_owner, "with_check": order_owner,
    }
    if drift:
        order_policy[drift] = "true"
    conn = object()

    def execute(query, params=(), *, connection):
        assert connection is conn
        if "FROM pg_policies" in query:
            return SimpleNamespace(rows=[order_policy if params == ("message_insertion_order",) else document_policy])
        assert "FROM pg_class c" in query
        return SimpleNamespace(scalar=True)

    ctx = SimpleNamespace(
        backend=SimpleNamespace(execute=execute),
        normalize_postgres_catalog_expression=ChaChaContext.normalize_postgres_catalog_expression,
    )
    if drift:
        with pytest.raises(CharactersRAGDBError, match="Message insertion order.*policy"):
            postgres_steps.verify_postgres_v93_catalog(ctx, conn)
    else:
        postgres_steps.verify_postgres_v93_catalog(ctx, conn)


def test_released_lineage_upgrade_and_reopen_preserve_durable_catalogs(db_factory, released_catalog):
    """Missing order/provenance must be installed without reconstructing old data."""
    catalog, old, conversation, message = released_catalog
    before = _catalog_rows(old)
    old.close_all_connections()
    upgraded = db_factory()
    _assert_union_catalog(upgraded)
    _assert_preserved_rows(upgraded, before)
    added = upgraded.add_message({"conversation_id": conversation, "sender": "assistant", "content": "Union answer"})
    with upgraded.transaction() as connection:
        rows = connection.execute("SELECT message_id FROM message_insertion_order ORDER BY sequence").fetchall()
        assert [row["message_id"] for row in rows] == ([added] if catalog in ("incoming", "dev") else [message, added])
    accepted = _catalog_rows(upgraded)
    with pytest.raises(RuntimeError, match="abort union write"):
        with upgraded.transaction() as connection:
            connection.execute(
                "UPDATE conversations SET create_request_fingerprint = ? WHERE id = ?", ("f" * 64, conversation)
            )
            upgraded.add_message(
                {"conversation_id": conversation, "sender": "assistant", "content": "Rolled back"}, conn=connection
            )
            store = upgraded.note_provenance_store
            store.put(
                "catalog-note",
                {"origin": "knowledge_qa", "trust_state": "cited_answer"},
                expected_version=0 if catalog == "parent" else 1,
                conn=connection,
            )
            store.claim_receipt("aborted-request", "f" * 64, connection)
            store.complete_receipt("aborted-request", "f" * 64, {"accepted_version": 2}, connection)
            connection.execute(
                "UPDATE workspace_chat_startup_receipts SET request_fingerprint = ? WHERE owner_user_id = ?",
                ("f" * 64, upgraded.owner_user_id),
            )
            raise RuntimeError("abort union write")
    assert _catalog_rows(upgraded) == accepted
    upgraded.close_all_connections()
    reopened = db_factory()
    _assert_union_catalog(reopened)
    assert _catalog_rows(reopened) == accepted


@pytest.mark.parametrize("released_catalog", ["incoming", "dev"], indirect=True)
def test_union_migration_failure_rolls_back_catalog_and_reopens_old_lineage(db_factory, released_catalog, monkeypatch):
    """Failure after union DDL/version update must retain the released source catalog."""
    catalog, old, _, _ = released_catalog
    before = _catalog_rows(old)
    postgres = old.backend_type.value == "postgresql"
    method = "migrate_postgres_chat_catalog" if postgres else "migrate_sqlite_chat_catalog"
    migrate = getattr(message_order_schema, method)
    old.close_all_connections()

    def fail_after_union(*args, **kwargs):
        migrate(*args, **kwargs)
        raise CharactersRAGDBError("injected union migration failure")

    with monkeypatch.context() as failure:
        failure.setattr(message_order_schema, method, fail_after_union)
        with pytest.raises(CharactersRAGDBError, match="injected union migration failure"):
            db_factory()
    with monkeypatch.context() as historical:
        historical.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 85 if catalog == "dev" else 78)
        historical.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 91 if catalog == "dev" else 82)
        rolled_back = db_factory()
    assert _catalog_rows(rolled_back) == before
    rolled_back.close_all_connections()
    repaired = db_factory()
    _assert_union_catalog(repaired)
    _assert_preserved_rows(repaired, before)


@pytest.mark.parametrize("db_factory", ["sqlite"], indirect=True)
@pytest.mark.parametrize("initial_catalog", ["fresh", "incoming78"])
def test_sqlite_bootstrap_and_upgrade_dispatch_final_union(db_factory, monkeypatch, initial_catalog):
    """Fresh and existing databases must reach the final union migration."""
    if initial_catalog == "incoming78":
        with monkeypatch.context() as incoming:
            incoming.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 78)
            incoming.setattr(sqlite_steps, "_migrate_from_v74_to_v75", _incoming_fingerprint_migration)
            old = db_factory()
        assert not old.backend.table_exists("message_insertion_order")
        old.close_all_connections()

    _assert_union_catalog(db_factory())


@pytest.mark.parametrize("dev_catalog", [False, True], ids=["old-union", "dev-catalog"])
def test_pg_forward_migration_installs_only_the_missing_authority(dev_catalog, monkeypatch):
    backend = Mock()
    backend.table_exists.side_effect = lambda table, **_: table != "message_insertion_order" or not dev_catalog
    backend.get_table_info.side_effect = lambda table, **_: (
        [{"name": "create_request_fingerprint"}] if table == "conversations"
        else [{"name": "quota_owner_json"}] if dev_catalog
        else []
    )
    db = CharactersRAGDB.__new__(CharactersRAGDB)
    db._local = SimpleNamespace()
    db._backend = backend
    db._uses_shared_content_backend = False
    monkeypatch.setattr(postgres_schema, "_get_schema_version_postgres", lambda _ctx, _connection: 92)
    connection = object()

    getattr(postgres_steps, postgres_steps.POSTGRES_STEPS[91])(db.ctx, connection)

    calls = backend.execute.call_args_list
    assert all(call.kwargs["connection"] is connection for call in calls)
    ddl = "\n".join(call.args[0].strip() for call in calls[:-1])
    assert ("ADD COLUMN quota_owner_json" in ddl) is not dev_catalog
    assert ("CREATE TABLE message_insertion_order" in ddl) is dev_catalog
    if dev_catalog:
        assert "FORCE ROW LEVEL SECURITY" in ddl
        assert "CREATE POLICY message_insertion_order_tenant_isolation" in ddl
        assert "WITH CHECK" in ddl
        assert "CREATE TRIGGER messages_lock_insertion_order" in ddl
        assert "CREATE TRIGGER messages_record_insertion_order" in ddl
    assert "GRANT " not in ddl
    assert calls[-1].args == (
        "UPDATE db_schema_version SET version = %s WHERE schema_name = %s AND version = 91",
        (92, db._SCHEMA_NAME),
    )


@pytest.mark.parametrize("allowed", [False, True])
def test_pg_runtime_requires_order_ledger_privileges(allowed):
    backend = Mock()
    backend.execute.return_value.scalar = allowed
    connection = object()

    if allowed:
        message_order_schema.verify_postgres_message_order_privileges(backend, connection)
    else:
        with pytest.raises(CharactersRAGDBError, match="schema owner.*message insertion order"):
            message_order_schema.verify_postgres_message_order_privileges(backend, connection)

    backend.execute.assert_called_once()
    sql, = backend.execute.call_args.args
    assert "has_any_column_privilege(current_user, 'messages', 'INSERT')" in sql
    assert "has_column_privilege(current_user, 'messages', 'id', 'SELECT')" in sql
    assert "has_column_privilege(current_user, 'messages', 'client_id', 'SELECT')" in sql
    assert "has_column_privilege(current_user, 'message_insertion_order', 'message_id', 'INSERT')" in sql
    assert "pg_get_serial_sequence('message_insertion_order', 'sequence')" in sql
    assert backend.execute.call_args.kwargs["connection"] is connection


@pytest.fixture
def pg_bootstrap_harness(monkeypatch):
    """Install recording doubles for PostgreSQL schema bootstrap dispatch."""
    def _build(old_version: int, target_version: int = 93):
        version = old_version
        checks = []
        repairs = []
        applied = []
        live_connection, migration_connection = object(), object()
        schema_name = "rag_char_chat_schema"

        class _VersionBackend:
            def transaction(self):
                return nullcontext(live_connection)

            def table_exists(self, table, *, connection):
                if table != "db_schema_version" or connection is not migration_connection:
                    raise AssertionError(f"Unexpected catalog probe: {table}")
                return True

            def execute(self, query, params, *, connection):
                if query in (
                    "SELECT set_config('lock_timeout',%s,true)",
                    "SELECT set_config('statement_timeout',%s,true)",
                ):
                    return None
                if (
                    connection is migration_connection
                    and params == (schema_name,)
                    and query in (
                        "SELECT version FROM db_schema_version WHERE schema_name = %s LIMIT 1 FOR UPDATE",
                        "SELECT version FROM db_schema_version WHERE schema_name = %s LIMIT 1",
                    )
                ):
                    return SimpleNamespace(scalar=version)
                raise AssertionError(f"Unexpected SQL on the forward-only upgrade: {query}")

        def record_repair(connection):
            repairs.append(connection._connection)

        ctx = SimpleNamespace(
            backend=_VersionBackend(),
            db=SimpleNamespace(repair_conversation_assistant_identity=record_repair),
            postgres_schema_version=target_version,
            schema_name=schema_name,
        )

        def status(
            _ctx, connection, *, repair_fts=False, repair_flashcard_sessions=False, repair_receipts=False,
            repair_chat_metadata=False, repair_owner_schema=False,
        ):
            repairing = connection is migration_connection
            assert (
                repair_fts, repair_flashcard_sessions, repair_receipts, repair_chat_metadata, repair_owner_schema,
            ) == (repairing,) * 5
            checks.append((connection, version))
            return version == target_version

        def migrate(connection, *, backend, fingerprint_sql, schema_name, get_version):
            nonlocal version
            assert connection is migration_connection
            assert backend is ctx.backend
            assert fingerprint_sql == CharactersRAGDB._CONVERSATION_CREATE_FINGERPRINT_SCHEMA_POSTGRES
            assert schema_name == ctx.schema_name
            assert get_version(connection) == 91
            applied.append(91)
            version = 92

        def fake_step(source):
            def apply(context, connection):
                nonlocal version
                assert context is ctx
                assert connection is migration_connection
                assert version == source
                applied.append(source)
                version = source + 1
            return apply

        monkeypatch.setattr(schema_bootstrap, "postgres_schema_migration", lambda *_: nullcontext(migration_connection))
        monkeypatch.setattr(schema_bootstrap, "_postgres_schema_is_current", status)
        monkeypatch.setattr(message_order_schema, "migrate_postgres_chat_catalog", migrate)
        for source in range(92, target_version):
            monkeypatch.setattr(postgres_steps, postgres_steps.POSTGRES_STEPS[source], fake_step(source))
        return ctx, checks, repairs, live_connection, migration_connection, applied

    return _build


@pytest.mark.parametrize("old_version", [91, 92])
def test_pg_bootstrap_advances_in_place_and_rechecks_v93(pg_bootstrap_harness, old_version):
    """Exercise real dispatch while replacing PostgreSQL I/O with recording doubles."""
    ctx, checks, repairs, live_connection, migration_connection, applied = pg_bootstrap_harness(old_version)

    schema_bootstrap._initialize_schema_postgres(ctx)
    assert checks == [
        (live_connection, old_version), (migration_connection, old_version), (migration_connection, 93),
    ]
    assert repairs == [migration_connection]

    schema_bootstrap._initialize_schema_postgres(ctx)
    assert checks == [
        (live_connection, old_version), (migration_connection, old_version),
        (migration_connection, 93), (live_connection, 93),
    ]
    assert repairs == [migration_connection, live_connection]
    assert applied == list(range(old_version, 93))


@pytest.mark.parametrize("old_version", [91, 92, 93, 94, 95, 96, 97])
def test_pg_bootstrap_advances_only_pending_steps_to_v98(pg_bootstrap_harness, old_version):
    ctx, checks, repairs, live_connection, migration_connection, applied = pg_bootstrap_harness(old_version, 98)
    schema_bootstrap._initialize_schema_postgres(ctx)
    assert applied == list(range(old_version, 98))
    assert checks == [
        (live_connection, old_version), (migration_connection, old_version), (migration_connection, 98),
    ]
    assert repairs == [migration_connection]
