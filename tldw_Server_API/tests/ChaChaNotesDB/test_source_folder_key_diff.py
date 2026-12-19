"""Verify source folder mapping writes on both Notes storage backends."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    backend = DatabaseBackendFactory.create_backend(config) if config else None
    notes = CharactersRAGDB(tmp_path / "folders.db", client_id="1", backend=backend)
    try:
        yield notes
    finally:
        notes.close_all_connections()


@pytest.fixture
def writes(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record even no-op DML while executing each statement on the real connection."""
    statements: list[str] = []
    original = db.transaction

    class Recorder:
        def __init__(self, connection: Any) -> None:
            self.connection = connection

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            words = sql.lower().split()
            if words and words[0] in {"insert", "update", "delete"} and "note_folder_source_keys" in sql.lower():
                statements.append(words[0])
            return self.connection.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.connection, name)

    @contextmanager
    def traced(*args: Any, **kwargs: Any) -> Iterator[Recorder]:
        with original(*args, **kwargs) as connection:
            yield Recorder(connection)

    monkeypatch.setattr(db, "transaction", traced)
    return statements


def _keys(db: CharactersRAGDB, source_id: int = 11) -> dict[str, tuple[int, Any]]:
    with db.transaction() as conn:
        rows = conn.execute(
            "SELECT folder_key, folder_id, created_at FROM note_folder_source_keys WHERE source_id = ?",
            (source_id,),
        ).fetchall()
    return {row["folder_key"]: (row["folder_id"], row["created_at"]) for row in rows}


def test_repeat_keeps_ancestor_keys_without_writes(db: CharactersRAGDB, writes: list[str]) -> None:
    note = db.add_note("Example", "body")
    assert note is not None
    sync = db.workspace_store.sync_note_source_folders
    sync(note, 11, ["Docs/API/Routes"])
    before = _keys(db)
    assert set(before) == {"docs", "docs/api", "docs/api/routes"}
    writes.clear()
    sync(note, 11, ["Docs/API/Routes"])
    folders = sync(note, 11, ["docs", "DOCS/api", "docs/api/routes"])
    assert writes == []
    assert _keys(db) == before
    assert {row["path"] for row in folders} == {"Docs", "Docs/API", "Docs/API/Routes"}


def test_incremental_changes_preserve_unrelated_folders(db: CharactersRAGDB, writes: list[str]) -> None:
    note = db.add_note("Example", "body")
    assert note is not None
    other = db.add_note("Neighbor", "body")
    assert other is not None
    db.sync_note_folders(note, ["Manual"])
    sync = db.workspace_store.sync_note_source_folders
    sync(note, 22, ["Other"])
    other_source = _keys(db, 22)
    sync(other, 11, ["Docs/Shared"])
    shared = _keys(db)
    writes.clear()
    sync(note, 11, ["Docs/API"])
    assert writes == ["insert"]
    added = _keys(db)
    folder = db.get_note_folder_by_path("Docs/API")
    assert folder is not None and added.pop("docs/api")[0] == folder["id"]
    assert added == shared

    writes.clear()
    sync(note, 11, ["Docs/New"])
    assert sorted(writes) == ["delete", "insert"]
    renamed = _keys(db)
    folder = db.get_note_folder_by_path("Docs/New")
    assert folder is not None and renamed.pop("docs/new")[0] == folder["id"]
    assert renamed == shared

    writes.clear()
    folders = sync(note, 11, [])
    assert writes == ["delete"]
    assert _keys(db) == shared
    assert _keys(db, 22) == other_source
    assert {row["path"] for row in folders} == {"Manual", "Other"}
    assert {row["path"] for row in db.get_note_folders_for_note(other)} == {"Docs", "Docs/Shared"}

    writes.clear()
    sync(other, 11, [])
    assert writes == ["delete", "delete"]
    assert _keys(db) == {}


def test_repair_changed_target_without_rewriting_ancestors(db: CharactersRAGDB, writes: list[str]) -> None:
    note = db.add_note("Example", "body")
    assert note is not None
    sync = db.workspace_store.sync_note_source_folders
    sync(note, 11, ["Docs/API"])
    before = _keys(db)
    with db.transaction() as conn:
        conn.execute(
            "UPDATE note_folder_source_keys SET folder_id = ? WHERE source_id = ? AND folder_key = ?",
            (before["docs"][0], 11, "docs/api"),
        )
    writes.clear()
    sync(note, 11, ["Docs/API"])
    assert writes == ["update"]
    assert _keys(db) == before
