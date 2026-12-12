"""Versioned installation and repair of Kanban's SQLite search index."""

import sqlite3
from collections.abc import Callable

from tldw_Server_API.app.core.DB_Management.sqlite_policy import execute_sqlite_schema

_SCHEMA_VERSION = 1

# An FTS5 rebuild reads every row in its external content source. Use the
# same active-card subset as the triggers, including for explicit admin rebuilds.
_FTS_OBJECTS = {
    "kanban_searchable_cards": """CREATE VIEW kanban_searchable_cards AS
        SELECT id, title, description FROM kanban_cards WHERE deleted = 0 AND archived = 0""",
    "kanban_cards_fts": """CREATE VIRTUAL TABLE kanban_cards_fts USING fts5(
        title, description, content='kanban_searchable_cards', content_rowid='id')""",
    "kanban_cards_ai": """CREATE TRIGGER kanban_cards_ai AFTER INSERT ON kanban_cards
        WHEN NEW.deleted = 0 AND NEW.archived = 0 BEGIN
            INSERT INTO kanban_cards_fts(rowid, title, description)
            VALUES (NEW.id, NEW.title, NEW.description);
        END""",
    "kanban_cards_ad": """CREATE TRIGGER kanban_cards_ad AFTER DELETE ON kanban_cards
        WHEN OLD.deleted = 0 AND OLD.archived = 0 BEGIN
            INSERT INTO kanban_cards_fts(kanban_cards_fts, rowid, title, description)
            VALUES ('delete', OLD.id, OLD.title, OLD.description);
        END""",
    "kanban_cards_au": """CREATE TRIGGER kanban_cards_au AFTER UPDATE ON kanban_cards BEGIN
        INSERT INTO kanban_cards_fts(kanban_cards_fts, rowid, title, description)
        SELECT 'delete', OLD.id, OLD.title, OLD.description WHERE OLD.deleted = 0 AND OLD.archived = 0;
        INSERT INTO kanban_cards_fts(rowid, title, description)
        SELECT NEW.id, NEW.title, NEW.description WHERE NEW.deleted = 0 AND NEW.archived = 0;
    END""",
}


def _schema_ready(conn: sqlite3.Connection) -> bool:
    """Check the on-disk version and the five FTS objects an earlier opener could have changed."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > _SCHEMA_VERSION:
        raise sqlite3.DatabaseError(
            f"Kanban schema version {version} is newer than supported version {_SCHEMA_VERSION}"
        )
    if version < _SCHEMA_VERSION:
        return False
    objects = conn.execute("SELECT name, sql FROM sqlite_schema WHERE name IN (?, ?, ?, ?, ?)", tuple(_FTS_OBJECTS))
    return dict(objects) == _FTS_OBJECTS


def ensure_kanban_schema(conn: sqlite3.Connection, base_schema: Callable[[], str]) -> None:
    """Publish tables, triggers, recovered postings and the version in one writer transaction."""
    if _schema_ready(conn):
        return
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        # A concurrent opener can finish the upgrade while this connection waits.
        if _schema_ready(conn):
            return
        execute_sqlite_schema(conn, base_schema())
        execute_sqlite_schema(
            conn,
            """
            DROP TRIGGER IF EXISTS kanban_cards_ai;
            DROP TRIGGER IF EXISTS kanban_cards_ad;
            DROP TRIGGER IF EXISTS kanban_cards_au;
            DROP TABLE IF EXISTS kanban_cards_fts;
            DROP VIEW IF EXISTS kanban_searchable_cards;
        """,
        )
        for definition in _FTS_OBJECTS.values():
            conn.execute(definition)
        conn.execute("INSERT INTO kanban_cards_fts(kanban_cards_fts) VALUES ('rebuild')")
        conn.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
