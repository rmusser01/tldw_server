"""PostgreSQL product history is selected on an independently installed PostgreSQL catalog."""

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime  # noqa: F401 - shared fixture
from tldw_Server_API.tests.helpers.chacha_sync_history import load_postgres_history

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.mark.parametrize(
    "history,version",
    [("checkpoint", v) for v in range(93, 96)] + [("dev", v) for v in range(93, 98)],
)
def test_supported_postgres_histories_converge_and_reopen(pg_restricted_backend, history, version):
    backend = pg_restricted_backend
    load_postgres_history(backend, history, version)
    existing_revision = None
    if version == 97:
        with backend.transaction() as conn:
            conn.execute("SELECT set_config('app.current_user_id','300001',true)")
            existing_revision = conn.execute(
                "SELECT tool_policy_binding_revision FROM workspaces WHERE id='binding-ws'"
            ).fetchone()["tool_policy_binding_revision"]
    for _ in range(2):
        db = CharactersRAGDB(":memory:", "300001", backend=backend)
        try:
            assert db.runtime_schema_version == db._POSTGRES_SCHEMA_VERSION
            assert db.get_note_by_id("old-note")["content"] == "Iridium bookmark"
            if version >= 96:
                # Binding evidence is request-scoped even on the migration owner's connection.
                with scoped_context(user_id=300002, org_ids=[], team_ids=[], is_admin=False):
                    assert db.workspace_store.get_tool_binding_revision("binding-ws", owner_id="300001") is None
                with scoped_context(user_id=300001, org_ids=[], team_ids=[], is_admin=False):
                    revision = db.workspace_store.get_tool_binding_revision("binding-ws", owner_id="300001")
                assert revision and (existing_revision is None or revision.revision == existing_revision)
                existing_revision = revision.revision
            with db.transaction() as conn:
                assert conn.execute("SELECT scope_epoch FROM conversations WHERE id='old-chat'").fetchone()[
                    "scope_epoch"
                ] == (2 if version >= 96 else 0)
                conn.execute("SELECT pre_review_state_json, deleted FROM flashcard_reviews LIMIT 0")
                assert conn.execute("SELECT media_uuid FROM document_chat_links").fetchone()["media_uuid"] == "media-id"
                assert (
                    conn.execute(
                        "SELECT id FROM notes WHERE notes_fts_tsv @@ plainto_tsquery('english','Iridium')"
                    ).fetchone()["id"]
                    == "old-note"
                )
                study = conn.execute(
                    "SELECT operation_id FROM research_study_outputs WHERE workspace_id='study-ws'"
                ).fetchall()
                assert [r["operation_id"] for r in study] == (["old-study"] if history == "dev" else [])
                assert (
                    conn.execute(
                        "SELECT count(*) AS n FROM persona_visual_packs WHERE title='Surviving raster'"
                    ).fetchone()["n"]
                    == 1
                )
                files = conn.execute("SELECT file_data FROM message_files WHERE message_id='old-message'").fetchall()
                assert [bytes(r["file_data"]) for r in files] == (
                    [b"abc"] if history == "checkpoint" and version == 95 else []
                )
                receipts = conn.execute(
                    "SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id='old-note'"
                ).fetchall()
                assert [r["receipt"] for r in receipts] == (["old-receipt"] if history == "checkpoint" else [])
                assert conn.execute("SELECT count(*) AS n FROM notes_purged_identities").fetchone()["n"] == int(
                    history == "checkpoint" and version >= 94
                )
                assert conn.execute("SELECT count(*) AS n FROM persona_visual_conversion_publications").fetchone()[
                    "n"
                ] == int(history == "dev" and version >= 95)
        finally:
            db.close_connection()


@pytest.mark.parametrize("history", ["dev", "joined"])
def test_conflicting_released_v98_databases_preserve_pins_and_receipts(pg_restricted_backend, history):
    backend = pg_restricted_backend
    load_postgres_history(backend, history, 98)
    for _ in range(2):
        db = CharactersRAGDB(":memory:", "300001", backend=backend)
        try:
            with db.transaction() as conn:
                assert db.runtime_schema_version == db._POSTGRES_SCHEMA_VERSION
                for query in ("SELECT pinned_at FROM notes WHERE id='old-note'",
                              "SELECT pinned_at FROM conversations WHERE id='old-chat'"):
                    value = conn.execute(query).fetchone()["pinned_at"]
                    assert (value.isoformat() if value else None) == ("2026-12-11T08:00:00+00:00" if history == "dev" else None)
                receipt = conn.execute("SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id='old-note'").fetchone()
                assert (receipt["receipt"] if receipt else None) == ("old-receipt" if history == "joined" else None)
        finally:
            db.close_connection()


@pytest.mark.parametrize(
    "history,damage",
    [
        ("checkpoint", "INSERT INTO db_schema_version(schema_name,version) VALUES('chat_document_generator',1)"),
        ("dev", "CREATE TABLE notes_purged_identities (partial text)"),
        ("checkpoint", "CREATE TABLE conversation_feedback (id TEXT, issues TEXT)"),
        ("checkpoint", "DROP TRIGGER notes_purged_write ON notes"),
        ("dev", "ALTER TABLE research_study_outputs NO FORCE ROW LEVEL SECURITY"),
        ("checkpoint", "ALTER TABLE message_files DROP CONSTRAINT message_files_message_id_fkey"),
        ("dev", "UPDATE db_schema_version SET version=96 WHERE schema_name='rag_char_chat_schema'"),
        ("checkpoint", "UPDATE db_schema_version SET version=92 WHERE schema_name='rag_char_chat_schema'"),
    ],
)
def test_postgres_rejects_damaged_history_before_migrating(pg_restricted_backend, history, damage):
    backend = pg_restricted_backend
    load_postgres_history(backend, history, 95)
    with backend.transaction() as conn:
        conn.execute(damage)
    stamp = "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
    before = backend.execute(stamp).scalar
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(":memory:", "300001", backend=backend)
    assert backend.execute(stamp).scalar == before
    assert backend.table_exists("message_files") == (history == "checkpoint")
    assert backend.table_exists("research_study_outputs") == (history == "dev")


@pytest.mark.parametrize("history", ["checkpoint", "dev"])
def test_postgres_rollback_after_catalog_copy_allows_retry(pg_restricted_backend, history):
    backend = pg_restricted_backend
    load_postgres_history(backend, history, 95)
    with backend.transaction() as conn:
        conn.execute("""CREATE FUNCTION stop_test_publish() RETURNS trigger LANGUAGE plpgsql AS $$
                     BEGIN IF NEW.version=99 THEN RAISE EXCEPTION 'simulated interruption'; END IF; RETURN NEW; END $$""")
        conn.execute(
            "CREATE TRIGGER fail_publish BEFORE UPDATE ON db_schema_version FOR EACH ROW EXECUTE FUNCTION stop_test_publish()"
        )
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(":memory:", "300001", backend=backend)
    assert backend.table_exists("research_study_outputs") == (history == "dev")
    assert backend.table_exists("message_files") == (history == "checkpoint")
    assert (
        backend.execute("SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'").scalar == 95
    )
    backend.execute("DROP TRIGGER fail_publish ON db_schema_version")
    db = CharactersRAGDB(":memory:", "300001", backend=backend)
    try:
        assert db.runtime_schema_version == db._POSTGRES_SCHEMA_VERSION
    finally:
        db.close_connection()


@pytest.mark.parametrize("history,version", [("dev", 95), ("checkpoint", 95), ("dev", 97)])
def test_historical_owner_upgrade_supports_a_separate_dml_only_role(pg_restricted_backend, request, history, version):
    """Exercise data reads, isolated attachment bytes and normal writes with the deployed role split."""
    load_postgres_history(pg_restricted_backend, history, version)
    runtime = request.getfixturevalue("migrated_runtime")
    db = CharactersRAGDB(":memory:", "300001", backend=runtime.backend)
    other = CharactersRAGDB(":memory:", "300002", backend=runtime.backend)
    try:
        assert db.get_note_by_id("old-note")["content"] == "Iridium bookmark"
        assert db.add_note("Runtime", "Written after historical upgrade")
        if version == 97:
            # The fixture's outer request belongs to 101. Establish each serving
            # user's real request scope before reading private binding evidence.
            with scoped_context(user_id=300001, org_ids=[], team_ids=[], is_admin=False):
                assert db.workspace_store.get_tool_binding_revision("binding-ws", owner_id="300001") is not None
            with scoped_context(user_id=300002, org_ids=[], team_ids=[], is_admin=False):
                assert other.workspace_store.get_tool_binding_revision("binding-ws", owner_id="300002") is None
                assert db.workspace_store.get_tool_binding_revision("binding-ws", owner_id="300001") is None
        with db.transaction() as conn:
            rows = conn.execute("SELECT file_data FROM message_files").fetchall()
            assert [bytes(row["file_data"]) for row in rows] == ([b"abc"] if history == "checkpoint" else [])
        with other.transaction() as conn:
            assert conn.execute("SELECT COUNT(*) AS n FROM message_files").fetchone()["n"] == 0
    finally:
        db.close_all_connections()
        other.close_all_connections()


@pytest.mark.parametrize(
    "version,damage",
    [
        (96, "ALTER TABLE conversations DISABLE TRIGGER conversation_scope_epoch_advance"),
        (97, "ALTER TABLE workspaces DROP CONSTRAINT workspaces_tool_policy_profile_id_check"),
        (97, "ALTER TABLE workspaces NO FORCE ROW LEVEL SECURITY"),
        (97, "ALTER FUNCTION advance_workspace_tool_binding_revision() SECURITY DEFINER"),
        (96, "ALTER TABLE workspaces ADD COLUMN tool_policy_binding_revision TEXT"),
        (97, "UPDATE db_schema_version SET version=99 WHERE schema_name='rag_char_chat_schema'"),
    ],
)
def test_postgres_rejects_changed_dev_revisions_without_installing_sync_tables(pg_restricted_backend, version, damage):
    backend = pg_restricted_backend
    load_postgres_history(backend, "dev", version)
    with backend.transaction() as conn:
        conn.execute(damage)
    stamp = "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
    original = backend.execute(stamp).scalar
    with pytest.raises(CharactersRAGDBError):
        CharactersRAGDB(":memory:", "300001", backend=backend)
    assert backend.execute(stamp).scalar == original
    assert not backend.table_exists("notes_sync_first_create_receipts")
    assert not backend.table_exists("message_files")
