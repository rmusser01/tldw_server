"""Historical migration seeds retain real note and derived-index behavior."""

from __future__ import annotations

from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.ChaChaNotesDB.historical_note_seed import seed_pre_language_note


@pytest.mark.parametrize(
    ("backend_name", "version"),
    [("sqlite", 58), ("sqlite", 59), ("sqlite", 60), ("postgres", 64)],
    ids=["sqlite58", "sqlite59", "sqlite60", "postgres64"],
)
def test_pre_language_seed_preserves_catalog_source_fts_graph_and_foreign_keys(
    backend_name: str,
    version: int,
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = None
    if backend_name == "postgres":
        monkeypatch.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", version)
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    else:
        monkeypatch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", version)
    db = CharactersRAGDB(str(tmp_path / "historical-note.db"), client_id="seed-owner", backend=backend)
    target_id = "11111111-1111-4111-8111-111111111111"
    source_id = "22222222-2222-4222-8222-222222222222"
    source = f"\ufeffHistoricNeedle [[id:{target_id}]]\r\n"
    try:
        columns = db.backend.get_table_info("notes")
        assert "content_language" not in {column["name"] for column in columns}
        seed_pre_language_note(db, "Target", "Target body", note_id=target_id)
        seed_pre_language_note(db, "Source", source, note_id=source_id)
        row = db.get_note_by_id(source_id)
        assert (row["title"], row["content"], row["client_id"], row["version"], bool(row["deleted"])) == (
            "Source",
            source,
            "seed-owner",
            1,
            False,
        )
        assert db.backend.get_table_info("notes") == columns
        with db.transaction() as conn:
            assert (
                conn.execute(
                    "SELECT version FROM db_schema_version WHERE schema_name = ?", (db._SCHEMA_NAME,)
                ).fetchone()["version"]
                == version
            )
            edge = conn.execute(
                "SELECT target_note_id, source_version FROM note_wikilink_edges WHERE source_note_id = ?",
                (source_id,),
            ).fetchone()
            assert (edge["target_note_id"], edge["source_version"]) == (target_id, 1)
            assert (
                conn.execute(
                    "SELECT source_version FROM note_graph_note_state WHERE note_id = ?", (source_id,)
                ).fetchone()["source_version"]
                == 1
            )
            if backend_name == "postgres":
                match = conn.execute(
                    "SELECT notes_fts_tsv @@ plainto_tsquery('english', ?) AS matched FROM notes WHERE id = ?",
                    ("HistoricNeedle", source_id),
                ).fetchone()
                assert match["matched"] is True
            else:
                match = conn.execute(
                    "SELECT notes.id FROM notes_fts JOIN notes ON notes.rowid = notes_fts.rowid "
                    "WHERE notes_fts MATCH ?",
                    ("HistoricNeedle",),
                ).fetchall()
                assert [item["id"] for item in match] == [source_id]
            conn.execute("DELETE FROM notes WHERE id = ?", (source_id,))
            assert (
                conn.execute(
                    "SELECT source_note_id FROM note_wikilink_edges WHERE source_note_id = ?", (source_id,)
                ).fetchall()
                == []
            )
            assert (
                conn.execute("SELECT note_id FROM note_graph_note_state WHERE note_id = ?", (source_id,)).fetchall()
                == []
            )
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def test_published_structured79_catalog_refuses_before_logical_repair(tmp_path: Path) -> None:
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, SchemaError

    # Verbatim relevant DDL from the actual published build; no current bootstrap
    # or lowered current marker can manufacture the negative lineage.
    path = tmp_path / "published-structured79.db"
    fixture = Path(__file__).parent / "fixtures" / "structured_notes_393c_sqlite79_catalog.sql"
    source = "\ufeff  source: <>&\r\n# exact original source  \r\n"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(fixture.read_text(encoding="utf-8"))
        connection.execute(
            "INSERT INTO notes (id,title,content,last_modified,client_id,version,deleted,created_at,content_language) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            ("legacy-source", "Original", source, "2026-12-10T00:00:00+00:00", "owner", 1, 0,
             "2026-12-10T00:00:00+00:00", "future/mode"),
        )
        connection.commit()
        assert connection.execute("SELECT version FROM db_schema_version").fetchone()[0] == 79
        assert "content_language" in {row[1] for row in connection.execute("PRAGMA table_info(notes)")}
        assert "quota_owner_json" not in {row[1] for row in connection.execute("PRAGMA table_info(native_chat_quota_intents)")}
        before = "\n".join(connection.iterdump())
    with pytest.raises(CharactersRAGDBError, match="Unsupported structured-Notes schema lineage") as caught:
        CharactersRAGDB(path, client_id="owner")
    assert isinstance(caught.value.__cause__, SchemaError)
    assert "export Notes" in str(caught.value)
    with closing(sqlite3.connect(path)) as connection:
        assert "\n".join(connection.iterdump()) == before
        assert connection.execute("SELECT content,content_language FROM notes WHERE id=?", ("legacy-source",)).fetchone() == (source, "future/mode")


@pytest.mark.parametrize("native_version", [79, 92])
def test_native_pre_language_seed_has_real_shape_and_upgrades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_version: int) -> None:
    path = tmp_path / f"native{native_version}.db"
    source = "\ufeffHistoricNeedle source: <>&\r\n"
    with monkeypatch.context() as patch:
        patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", native_version)
        legacy = CharactersRAGDB(path, client_id="owner")
        try:
            connection = legacy.get_connection()
            assert legacy._get_db_version(connection) == native_version
            assert "content_language" not in {row[1] for row in connection.execute("PRAGMA table_info(notes)")}
            assert "quota_owner_json" in {row[1] for row in connection.execute("PRAGMA table_info(native_chat_quota_intents)")}
            if native_version == 92:
                assert "pinned_at" in {row[1] for row in connection.execute("PRAGMA table_info(notes)")}
                assert "scope_epoch" in {row[1] for row in connection.execute("PRAGMA table_info(conversations)")}
                assert "tool_policy_binding_revision" in {row[1] for row in connection.execute("PRAGMA table_info(workspaces)")}
            seed_pre_language_note(legacy, "Native", source, note_id="native-source")
        finally:
            legacy.close_all_connections()
    upgraded = CharactersRAGDB(path, client_id="owner")
    try:
        row = upgraded.get_note_by_id("native-source")
        assert (row["content"], row["content_language"]) == (source, None)
        connection = upgraded.get_connection()
        assert upgraded._get_db_version(connection) == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        assert "quota_owner_json" in {item[1] for item in connection.execute("PRAGMA table_info(native_chat_quota_intents)")}
        assert connection.execute("SELECT source_version FROM note_graph_note_state WHERE note_id=?", ("native-source",)).fetchone()[0] == 1
        matches = connection.execute(
            "SELECT notes.id FROM notes_fts JOIN notes ON notes.rowid=notes_fts.rowid WHERE notes_fts MATCH ?",
            ("HistoricNeedle",),
        ).fetchall()
        assert [item[0] for item in matches] == ["native-source"]
    finally:
        upgraded.close_all_connections()


def test_latest_structured_store_reopens_without_legacy_refusal(tmp_path: Path) -> None:
    path = tmp_path / "latest-language.db"
    source = "\ufeff  source: <>&\r\n"
    database = CharactersRAGDB(path, client_id="owner")
    try:
        assert database._get_db_version(database.get_connection()) == CharactersRAGDB._CURRENT_SCHEMA_VERSION
        database.add_note("Latest", source, note_id="latest-source", content_language="future/mode")
    finally:
        database.close_all_connections()
    reopened = CharactersRAGDB(path, client_id="owner")
    try:
        row = reopened.get_note_by_id("latest-source")
        assert (row["content"], row["content_language"]) == (source, "future/mode")
    finally:
        reopened.close_all_connections()
