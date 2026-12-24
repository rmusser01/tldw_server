"""The private first-create witness follows exactly one physical Notes row."""

from __future__ import annotations

from uuid import uuid4

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, SchemaError


class _LegacySQLite(CharactersRAGDB):
    _CURRENT_SCHEMA_VERSION = 86


class _LegacyPostgres(CharactersRAGDB):
    _POSTGRES_SCHEMA_VERSION = 92


def _initial_note(db: CharactersRAGDB, *, legacy: bool) -> str:
    if not legacy:
        return db.add_note("My Note", "original")
    # The historical writer predates the live Notes purge guard.
    note_id = str(uuid4())
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO notes(id,client_id,title,content,created_at,last_modified) "
            "VALUES(?, ?, 'My Note', 'original', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)", (note_id, db.client_id),
        )
    return note_id


def _exercise_receipt(db: CharactersRAGDB, note_id: str) -> None:
    """Legacy rows are unclaimed; a new row with the same portable ID inherits nothing."""
    with db.transaction() as conn:
        assert conn.execute("SELECT count(*) AS total FROM notes_sync_first_create_receipts").fetchone()["total"] == 0
        conn.execute(
            "INSERT INTO notes_sync_first_create_receipts(note_id,owner_user_id,receipt) VALUES (?,?,?)",
            (note_id, db.client_id, "sample-private-receipt"),
        )
    note = db.get_note_by_id(note_id)
    assert note is not None and note["content"] == "original"
    assert "receipt" not in note and "sample-private-receipt" not in note.values()
    with db.transaction() as conn:
        conn.execute("DELETE FROM notes WHERE id=?", (note_id,))
    db.add_note("Other row", "replacement", note_id=note_id)
    with db.transaction() as conn:
        assert (
            conn.execute("SELECT receipt FROM notes_sync_first_create_receipts WHERE note_id=?", (note_id,)).fetchone()
            is None
        )


@pytest.mark.parametrize("upgrade", [False, True], ids=["fresh", "existing"])
def test_sqlite_first_create_receipt_is_private_and_cascades(tmp_path, upgrade):
    path = tmp_path / "notes.sqlite"
    initial = _LegacySQLite if upgrade else CharactersRAGDB
    db = initial(path, client_id="owner-a")
    note_id = _initial_note(db, legacy=upgrade)
    db.close_connection()
    db = CharactersRAGDB(path, client_id="owner-a")
    try:
        assert db._get_db_version(db.get_connection()) == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        _exercise_receipt(db, note_id)
        with db.transaction() as conn:
            conn.execute("DROP TABLE notes_sync_first_create_receipts")
        with pytest.raises(SchemaError, match="receipt"):
            db._initialize_schema()
    finally:
        db.close_connection()


@pytest.mark.integration
@pytest.mark.parametrize("upgrade", [False, True], ids=["fresh", "existing"])
def test_postgres_first_create_receipt_is_private_and_cascades(pg_database_config, upgrade):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    initial = _LegacyPostgres if upgrade else CharactersRAGDB
    db = initial(":memory:", client_id="owner-a", backend=backend)
    try:
        note_id = _initial_note(db, legacy=upgrade)
        db.close_connection()
        db = CharactersRAGDB(":memory:", client_id="owner-a", backend=backend)
        with backend.transaction() as conn:
            assert db._get_schema_version_postgres(conn) == CharactersRAGDB._POSTGRES_SCHEMA_VERSION
        _exercise_receipt(db, note_id)
        with backend.transaction() as conn:
            backend.execute("ALTER TABLE notes_sync_first_create_receipts DISABLE ROW LEVEL SECURITY", connection=conn)
        with pytest.raises(SchemaError, match="receipt"):
            db._initialize_schema_postgres()
    finally:
        db.close_connection()
        backend.get_pool().close_all()


@pytest.mark.integration
def test_postgres_receipts_require_both_current_actor_and_parent_note(pg_database_config):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id="owner-a", backend=backend)
    role = backend.escape_identifier(f"first_create_{uuid4().hex}")
    try:
        note = db.add_note("My Note", "original")
        # Roll back the test role and grants with the transaction.
        with pytest.raises(RuntimeError, match="roll back test role"), backend.transaction() as conn:

            def execute(sql, params=None):
                return backend.execute(sql, params, connection=conn)

            execute(f"CREATE ROLE {role} NOSUPERUSER NOBYPASSRLS")
            execute(f"GRANT USAGE ON SCHEMA public TO {role}")
            execute(f"GRANT SELECT ON notes TO {role}")
            execute(f"GRANT SELECT,INSERT ON notes_sync_first_create_receipts TO {role}")
            execute(f"GRANT {role} TO CURRENT_USER")
            execute(f"SET LOCAL ROLE {role}")
            execute("SELECT set_config('app.current_user_id','owner-b',true)")
            execute("SAVEPOINT invalid_receipt")
            with pytest.raises(Exception, match="row-level security"):
                execute(
                    "INSERT INTO notes_sync_first_create_receipts VALUES(%s,%s,%s)",
                    (note, "owner-b", "protected"),
                )
            execute("ROLLBACK TO SAVEPOINT invalid_receipt")
            execute("SELECT set_config('app.current_user_id','owner-a',true)")
            execute("INSERT INTO notes_sync_first_create_receipts VALUES(%s,%s,%s)", (note, "owner-a", "protected"))
            assert execute("SELECT count(*) FROM notes_sync_first_create_receipts").scalar == 1
            execute("SELECT set_config('app.current_user_id','owner-b',true)")
            assert execute("SELECT count(*) FROM notes_sync_first_create_receipts").scalar == 0
            raise RuntimeError("roll back test role")
    finally:
        db.close_connection()
        backend.get_pool().close_all()
