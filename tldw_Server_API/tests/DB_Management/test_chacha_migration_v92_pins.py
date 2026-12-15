"""Server-side pins schema: SQLite v91->v92 and PostgreSQL v97->v98 (NL-10, decision 29).

One migration adds a nullable ``pinned_at`` to ``notes`` and ``conversations``.
Existing rows keep every field and start unpinned.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

_UNCHANGED_NOTE_FIELDS = ("title", "content", "version", "last_modified", "created_at", "deleted", "client_id")
_UNCHANGED_CONVERSATION_FIELDS = ("title", "version", "last_modified", "created_at", "deleted", "client_id")


@pytest.fixture(params=["sqlite", "postgres"])
def db_factory(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[[], CharactersRAGDB]]:
    """Open isolated databases through the real initializer and close every handle."""
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    opened: list[CharactersRAGDB] = []

    def create() -> CharactersRAGDB:
        backend = DatabaseBackendFactory.create_backend(config) if config else None
        database = CharactersRAGDB(tmp_path / "pins.db", client_id="user-1", backend=backend)
        opened.append(database)
        return database

    try:
        yield create
    finally:
        for database in opened:
            database.close_all_connections()


def _schema_version(db: CharactersRAGDB) -> int:
    row = db.execute_query(
        "SELECT version FROM db_schema_version WHERE schema_name = ?", (CharactersRAGDB._SCHEMA_NAME,)
    ).fetchone()
    return int(row["version"])


def test_current_versions_include_the_pin_migration() -> None:
    assert CharactersRAGDB._CURRENT_SCHEMA_VERSION >= 92  # nosec B101
    assert CharactersRAGDB._POSTGRES_SCHEMA_VERSION >= 98  # nosec B101


def test_pin_migration_keeps_existing_rows_and_starts_them_unpinned(
    db_factory: Callable[[], CharactersRAGDB], monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as previous:
        previous.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 91)
        previous.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 97)
        old = db_factory()
        # Seed the actual v91/v97 product columns. The current note writer also
        # consults purge receipts that did not exist in this released catalog.
        note_id, trashed_id = "legacy-note", "legacy-trashed-note"
        with old.transaction() as conn:
            for uid, title, content, deleted in (
                (note_id, "Legacy note", "Body before pins", False),
                (trashed_id, "Trashed note", "In the trash", True),
            ):
                conn.execute(
                    """INSERT INTO notes(id,title,content,client_id,version,deleted,created_at,last_modified)
                       VALUES(?,?,?,?,1,?,CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)""",
                    (uid, title, content, old.client_id, deleted),
                )
        conversation_id = old.add_conversation({"title": "Legacy chat"})
        assert note_id is not None and conversation_id is not None
        note_before = old.get_note_by_id(note_id)
        trashed_before = old.get_note_by_id(trashed_id, include_deleted=True)
        conversation_before = old.get_conversation_by_id(conversation_id)
        assert "pinned_at" not in note_before
        assert "pinned_at" not in conversation_before
        old.close_all_connections()

    db = db_factory()
    expected = db._POSTGRES_SCHEMA_VERSION if db.backend_type.value == "postgresql" else db._CURRENT_SCHEMA_VERSION
    assert _schema_version(db) == expected

    note = db.get_note_by_id(note_id)
    trashed = db.get_note_by_id(trashed_id, include_deleted=True)
    conversation = db.get_conversation_by_id(conversation_id)
    assert note["pinned_at"] is None
    assert trashed["pinned_at"] is None
    assert conversation["pinned_at"] is None
    for field in _UNCHANGED_NOTE_FIELDS:
        assert note[field] == note_before[field], field
        assert trashed[field] == trashed_before[field], field
    for field in _UNCHANGED_CONVERSATION_FIELDS:
        assert conversation[field] == conversation_before[field], field


def test_fresh_database_has_nullable_pin_columns(db_factory: Callable[[], CharactersRAGDB]) -> None:
    db = db_factory()
    for table in ("notes", "conversations"):
        columns = {column["name"]: column for column in db.backend.get_table_info(table)}
        assert "pinned_at" in columns, table
    note_id = db.add_note(title="Fresh", content="")
    assert db.get_note_by_id(note_id)["pinned_at"] is None
