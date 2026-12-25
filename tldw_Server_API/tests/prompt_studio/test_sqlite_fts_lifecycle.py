"""Prompt Studio searches must reflect the current active SQLite records."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib import import_module
from pathlib import Path
from shutil import copytree
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase, SchemaError

studio = import_module("tldw_Server_API.app.core.DB_Management.PromptStudioDatabase")
INDEXES = {
    "projects": ("name", "description"),
    "prompts": ("name", "system_prompt", "user_prompt"),
    "test_cases": ("name", "description", "tags"),
}


def seed(db: PromptStudioDatabase) -> dict[str, int]:
    project = db.create_project("oldname", "olddescription", user_id="owner")
    prompt = db.create_prompt(project["id"], "oldname", system_prompt="oldsystem", user_prompt="olduser")
    case = db.create_test_case(
        project["id"], "oldname", inputs={"key": "value"}, description="olddescription", tags=["oldtags"]
    )
    return {"projects": project["id"], "prompts": prompt["id"], "test_cases": case["id"]}


def matches(conn: sqlite3.Connection, kind: str, query: str) -> list[int]:
    index = "prompt_studio_" + kind + "_fts"
    return [row[0] for row in conn.execute(f"SELECT rowid FROM {index} WHERE {index} MATCH ?", (query,))]  # nosec B608 - test index names


def integrity(conn: sqlite3.Connection, kind: str) -> None:
    index = "prompt_studio_" + kind + "_fts"
    conn.execute(f"INSERT INTO {index}({index}, rank) VALUES ('integrity-check', 1)")  # nosec B608 - test index names


@pytest.mark.parametrize("kind", INDEXES)
def test_changed_and_inactive_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.delenv("SKIP_PROMPT_STUDIO_FTS", raising=False)
    db = PromptStudioDatabase(tmp_path / "studio.db", "writer")
    try:
        row_id = seed(db)[kind]
        table = "prompt_studio_" + kind
        fields = INDEXES[kind]
        with db.transaction() as conn:
            changes = ", ".join(field + " = ?" for field in fields)
            tokens = ["current" + str(i) for i in range(len(fields))]
            conn.execute(f"UPDATE {table} SET {changes} WHERE id = ?", (*tokens, row_id))  # nosec B608 - test fixture columns
            assert matches(conn, kind, "old*") == []
            for token in tokens:
                assert matches(conn, kind, token) == [row_id]
            conn.execute(f"UPDATE {table} SET client_id = 'another' WHERE id = ?", (row_id,))  # nosec B608
            integrity(conn, kind)
            conn.execute(f"UPDATE {table} SET deleted = 1 WHERE id = ?", (row_id,))  # nosec B608
            conn.execute(f"UPDATE {table} SET name = 'restored' WHERE id = ?", (row_id,))  # nosec B608
            assert matches(conn, kind, "current* OR restored") == []
            integrity(conn, kind)
            conn.execute(f"UPDATE {table} SET deleted = 0 WHERE id = ?", (row_id,))  # nosec B608
            assert matches(conn, kind, "restored") == [row_id]
            integrity(conn, kind)
            conn.execute(f"DELETE FROM {table} WHERE id = ?", (row_id,))  # nosec B608
            assert matches(conn, kind, "restored OR current*") == []
            integrity(conn, kind)
    finally:
        db.close_connection()


def test_enabling_fts_for_an_existing_store_and_purging_archived_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "studio.db"
    monkeypatch.setenv("SKIP_PROMPT_STUDIO_FTS", "true")
    db = PromptStudioDatabase(path, "writer")
    try:
        ids = seed(db)
        with db.transaction() as conn:
            conn.execute("UPDATE prompt_studio_prompts SET deleted=1")
            conn.execute("UPDATE prompt_studio_test_cases SET deleted=1")
    finally:
        db.close_connection()
    monkeypatch.delenv("SKIP_PROMPT_STUDIO_FTS")
    db = PromptStudioDatabase(path, "reader")
    try:
        with db.transaction() as conn:
            assert matches(conn, "projects", "oldname") == [ids["projects"]]
            assert matches(conn, "prompts", "oldname") == []
            assert matches(conn, "test_cases", "oldname") == []
            conn.execute("DELETE FROM prompt_studio_projects WHERE id = ?", (ids["projects"],))
            for kind in INDEXES:
                integrity(conn, kind)
                assert matches(conn, kind, "old*") == []
    finally:
        db.close_connection()


def test_search_after_rename_keeps_project_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKIP_PROMPT_STUDIO_FTS", raising=False)
    db = PromptStudioDatabase(tmp_path / "studio.db", "writer")
    try:
        ids = seed(db)
        other = db.create_project("other", user_id="second")
        db.create_test_case(other["id"], "newname", inputs={})
        db.update_test_case(ids["test_cases"], {"name": "newname"})
        assert db.search_test_cases(ids["projects"], "oldname") == []
        assert [r["id"] for r in db.search_test_cases(ids["projects"], "newn*", limit=1)] == [ids["test_cases"]]
    finally:
        db.close_connection()


def test_upgrade_repairs_legacy_postings_and_can_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "studio.db"
    monkeypatch.setenv("SKIP_PROMPT_STUDIO_FTS", "true")
    db = PromptStudioDatabase(path, "writer")
    try:
        ids = seed(db)
        db.create_project("archived", user_id="owner")
        with db.transaction() as conn:
            conn.execute("UPDATE prompt_studio_projects SET deleted=1 WHERE name='archived'")
            for kind, fields in INDEXES.items():
                table = "prompt_studio_" + kind
                index = table + "_fts"
                columns = ", ".join(fields)
                conn.execute(f"CREATE VIRTUAL TABLE {index} USING fts5({columns}, content={table}, content_rowid=id)")
                conn.execute(f"INSERT INTO {index}(rowid, name) VALUES (?, 'ghost')", (ids[kind],))  # nosec B608
    finally:
        db.close_connection()

    monkeypatch.delenv("SKIP_PROMPT_STUDIO_FTS")
    damaged = tmp_path / "migrations"
    copytree(studio._MIGRATIONS_DIR, damaged)
    script = damaged / "004_prompt_studio_fts.sql"
    with script.open("a") as sql:
        sql.write("\nSELECT * FROM missing_fixture_table;\n")
    with monkeypatch.context() as patch:
        patch.setattr(studio, "_MIGRATIONS_DIR", damaged)
        with pytest.raises(SchemaError, match="004_prompt_studio_fts"):
            PromptStudioDatabase(path, "repair")
    with closing(sqlite3.connect(path)) as conn:
        for kind in INDEXES:
            assert matches(conn, kind, "ghost") == [ids[kind]]

    # Two openers may discover the same old schema before either obtains the write lock.
    ready = Barrier(2)

    def reopen() -> None:
        ready.wait(timeout=10)
        store = PromptStudioDatabase(path, "repair")
        try:
            assert store.get_project(ids["projects"])["user_id"] == "owner"
            assert store.get_test_case(ids["test_cases"])["inputs"] == {"key": "value"}
            with store.transaction() as conn:
                for kind in INDEXES:
                    assert matches(conn, kind, "ghost") == []
                    assert matches(conn, kind, "oldname") == [ids[kind]]
                    integrity(conn, kind)
                assert matches(conn, "projects", "archived") == []
        finally:
            store.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(lambda _: reopen(), range(2)))

    # A healthy reopen must skip the FTS script, even if executing it would fail.
    with monkeypatch.context() as patch:
        patch.setattr(studio, "_MIGRATIONS_DIR", damaged)
        PromptStudioDatabase(path, "reader").close_connection()
