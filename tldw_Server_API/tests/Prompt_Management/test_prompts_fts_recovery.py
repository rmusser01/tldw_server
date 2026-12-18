"""Regression coverage for historical external-content FTS indexes and migration retries."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError, PromptsDatabase


def _matches(conn: sqlite3.Connection, term: str) -> list[int]:
    return [
        row[0]
        for row in conn.execute("SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH ? ORDER BY rowid", (term,))
    ]


def _definition(word: str) -> dict:
    return {
        "schema_version": 1,
        "blocks": [{"id": "note", "name": "Note", "order": 0, "role": "user", "content": word, "enabled": True}],
    }


def test_mutations_remove_prior_field_and_structured_terms(tmp_path: Path) -> None:
    db = PromptsDatabase(tmp_path / "prompts.db", client_id="test")
    try:
        conn = db.get_connection()
        key, _, _ = db.add_prompt(
            "title", "firstauthor", "olddetails", "oldsystem", "olduser", prompt_definition=_definition("oldstructured")
        )
        db.update_prompt_by_id(
            key,
            {
                "author": "secondauthor",
                "details": "newdetails",
                "system_prompt": "newsystem",
                "user_prompt": "newuser",
                "prompt_definition": _definition("newstructured"),
            },
        )
        for term in ("firstauthor", "olddetails", "oldsystem", "olduser", "oldstructured"):
            assert _matches(conn, term) == [], term  # nosec B101
        for term in ("secondauthor", "newdetails", "newsystem", "newuser", "newstructured"):
            assert _matches(conn, term) == [key], term  # nosec B101

        db.add_prompt(
            "title", "third", "overwriteword", prompt_definition=_definition("overwriteblock"), overwrite=True
        )
        assert _matches(conn, "newstructured OR newdetails") == []  # nosec B101
        assert _matches(conn, "overwriteblock") == [key]  # nosec B101
        assert db.soft_delete_prompt(key)  # nosec B101
        assert _matches(conn, "title OR overwriteblock OR overwriteword") == []  # nosec B101
        db.update_prompt_by_id(
            key, {"name": "restored", "details": "restoredword", "prompt_definition": _definition("again")}
        )
        assert _matches(conn, "overwriteblock OR overwriteword") == []  # nosec B101
        assert _matches(conn, "again AND restoredword") == [key]  # nosec B101
    finally:
        db.close_connection()


@pytest.mark.parametrize(("version", "damage"), [(5, "missing"), (5, "empty"), (6, "stale"), (7, "missing")])
def test_reopen_repairs_historical_postings_and_preserves_prompt_history(tmp_path: Path, monkeypatch, version, damage):
    path = tmp_path / "prompts.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", version)
        old = PromptsDatabase(path, client_id="historical")
        try:
            key, _, _ = old.add_prompt(
                "active", "author", "currentword", prompt_definition=_definition("blockword"), keywords=["kept"]
            )
            inactive, _, _ = old.add_prompt("inactive", None, "inactiveword")
            old.soft_delete_prompt(inactive)
            dormant = old.add_keyword("Dormant")
            old.soft_delete_keyword("Dormant")
            conn = old.get_connection()
            preserved = _source_history(conn)
            if damage == "missing":
                conn.execute("DROP TABLE prompts_fts")
                conn.execute("DROP TABLE prompt_keywords_fts")
            elif damage == "empty":
                conn.execute("INSERT INTO prompts_fts(prompts_fts) VALUES ('delete-all')")
            else:
                conn.execute("INSERT INTO prompts_fts(rowid,details) VALUES (?, 'staleword')", (key,))
            conn.commit()
        finally:
            old.close_connection()

    db = PromptsDatabase(path, client_id="new")
    try:
        conn = db.get_connection()
        assert _source_history(conn) == preserved  # nosec B101
        assert _matches(conn, "currentword AND blockword") == [key]  # nosec B101
        assert _matches(conn, "staleword OR inactiveword") == []  # nosec B101
        assert db.search_prompts(search_query="kept", search_fields=["keywords"])[1] == 1  # nosec B101
        lookup = "SELECT rowid FROM prompt_keywords_fts WHERE prompt_keywords_fts MATCH ?"
        assert conn.execute(lookup, ("kept",)).fetchone()  # nosec B101
        assert conn.execute(lookup, ("dormant",)).fetchone() is None  # nosec B101
        assert db.add_keyword("DORMANT") == dormant  # nosec B101
        assert [row[0] for row in conn.execute(lookup, ("dormant",))] == [dormant[0]]  # nosec B101
        assert db.soft_delete_keyword("dormant")  # nosec B101
        assert conn.execute(lookup, ("dormant",)).fetchone() is None  # nosec B101
    finally:
        db.close_connection()


def _source_history(conn):
    return [
        conn.execute(query).fetchall()
        for query in (
            "SELECT id,name,author,details,system_prompt,user_prompt,uuid,last_modified,version,"
            "usage_count,last_used_at,client_id,deleted,prev_version,merge_parent_uuid,"
            "prompt_format,prompt_schema_version,prompt_definition_json FROM Prompts ORDER BY id",
            "SELECT * FROM sync_log ORDER BY change_id",
            "SELECT * FROM PromptKeywordsTable ORDER BY id",
            "SELECT * FROM PromptKeywordLinks ORDER BY id",
        )
    ]


def test_interrupted_v4_rebuild_keeps_usable_old_index_and_retries(tmp_path: Path, monkeypatch):
    path = tmp_path / "v4.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", 4)
        db = PromptsDatabase(path, client_id="v4")
        try:
            first, _, _ = db.add_prompt("one", None, "firsttoken")
            second, _, _ = db.add_prompt("two", None, "secondtoken")
        finally:
            db.close_connection()
    update = PromptsDatabase._update_fts_prompt

    def interrupt(self, conn, prompt_id, *args, **kwargs):
        if prompt_id == second:
            raise sqlite3.OperationalError("injected index write failure")
        return update(self, conn, prompt_id, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_update_fts_prompt", interrupt)
        with pytest.raises(DatabaseError, match="injected index write failure"):
            PromptsDatabase(path, client_id="retry")
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (4,)  # nosec B101
        assert _matches(conn, "firsttoken OR secondtoken") == [first, second]  # nosec B101
    repaired = PromptsDatabase(path, client_id="retry")
    try:
        conn = repaired.get_connection()
        assert (
            conn.execute("SELECT version FROM schema_version").fetchone()[0] == PromptsDatabase._CURRENT_SCHEMA_VERSION
        )  # nosec B101
        assert _matches(conn, "firsttoken OR secondtoken") == [first, second]  # nosec B101
    finally:
        repaired.close_connection()


def test_failed_fts_edit_rolls_back_document_postings_keywords_and_sync(tmp_path: Path, monkeypatch):
    db = PromptsDatabase(tmp_path / "edit.db", client_id="writer")
    try:
        key, _, _ = db.add_prompt("sentinel", None, "oldtoken", keywords=["oldkeyword"])
        conn = db.get_connection()
        before = _source_history(conn)

        def fail_insert(*args, **kwargs):
            raise sqlite3.OperationalError("injected write failure")

        monkeypatch.setattr(db, "_update_fts_prompt", fail_insert)
        with pytest.raises(DatabaseError):
            db.update_prompt_by_id(key, {"details": "newtoken", "keywords": ["newkeyword"]})
        assert _source_history(conn) == before  # nosec B101
        assert _matches(conn, "oldtoken") == [key]  # nosec B101
        assert _matches(conn, "newtoken") == []  # nosec B101
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    ("prior_version", "script", "absent_table"),
    [
        (0, "_TRIGGERS_SQL_V1", "Prompts"),
        (1, "_COLLECTIONS_SQL_V2", "PromptCollections"),
    ],
)
def test_failed_schema_script_reverts_earlier_statements(
    tmp_path: Path, monkeypatch, prior_version, script, absent_table
):
    path = tmp_path / "scripts.db"
    if prior_version:
        with monkeypatch.context() as patch:
            patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", prior_version)
            PromptsDatabase(path, client_id="old").close_connection()
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, script, getattr(PromptsDatabase, script) + "\nCREATE INDEX fault_index ON absent_fault_table(id);")
        with pytest.raises(DatabaseError, match="absent_fault_table"):
            PromptsDatabase(path, client_id="new")
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_schema WHERE name=?", (absent_table,)).fetchone() is None  # nosec B101
        if prior_version:
            assert conn.execute("SELECT version FROM schema_version").fetchone() == (prior_version,)  # nosec B101
    PromptsDatabase(path, client_id="retry").close_connection()


def test_rebuild_streams_large_legacy_prompt_contents(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "large.db"
    with monkeypatch.context() as patch:
        patch.setattr(PromptsDatabase, "_CURRENT_SCHEMA_VERSION", 4)
        old = PromptsDatabase(path, client_id="old")
        try:
            with old.transaction() as conn:
                conn.executemany(
                    "INSERT INTO Prompts(name,uuid,client_id,last_modified,details) VALUES (?,?,'old','2020',?)",
                    [(f"prompt-{n}", f"uuid-{n}", ("legacy " * 2048) + f"term{n}") for n in range(48)],
                )
                conn.execute(
                    "INSERT INTO prompts_fts(rowid,name,author,details,system_prompt,user_prompt) "
                    "SELECT id,name,'',details,'','' FROM Prompts"
                )
        finally:
            old.close_connection()
    connect = sqlite3.connect

    class StreamingCursor(sqlite3.Cursor):
        def fetchall(self):
            names = {item[0] for item in self.description or ()}
            if {"id", "name", "details", "prompt_definition_json"} <= names:
                pytest.fail("Prompt migration fetched the entire document corpus at once")
            return super().fetchall()

    class StreamingConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            return self.cursor(factory=StreamingCursor).execute(sql, parameters)

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kw: connect(*args, factory=StreamingConnection, **kw))
    current = PromptsDatabase(path, client_id="new")
    try:
        assert len(_matches(current.get_connection(), "legacy")) == 48  # nosec B101
        assert len(_matches(current.get_connection(), "term47")) == 1  # nosec B101
    finally:
        current.close_connection()


def test_current_schema_opens_read_only_without_rebuilding(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "current.db"
    db = PromptsDatabase(path, client_id="writer")
    try:
        key, _, _ = db.add_prompt("existing", None, "searchable")
    finally:
        db.close_connection()

    connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3, "connect", lambda database, **kwargs: connect(path.as_uri() + "?mode=ro", uri=True, **kwargs)
    )
    db = PromptsDatabase(path, client_id="reader")
    try:
        assert _matches(db.get_connection(), "searchable") == [key]  # nosec B101
    finally:
        db.close_connection()
