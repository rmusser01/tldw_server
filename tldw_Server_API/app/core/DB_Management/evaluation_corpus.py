"""Attempt-private SQLite corpus and FTS indexes for retrieval tuning."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from itertools import batched
from pathlib import Path
from typing import Any


@contextmanager
def corpus_snapshot() -> Iterator[sqlite3.Connection]:
    """Freeze the selected source rows in an anonymous temporary database."""
    with closing(sqlite3.connect("")) as conn:
        conn.execute(
            "CREATE TABLE corpus (source TEXT, record_id TEXT, title TEXT, body TEXT, PRIMARY KEY(source, record_id))"
        )
        yield conn


def corpus_records(conn: sqlite3.Connection) -> Iterator[tuple[str, str, str, str]]:
    yield from conn.execute("SELECT source, record_id, title, body FROM corpus ORDER BY source, record_id")


class PassageIndex:
    """A private SQLite FTS index. SQLite reclaims the anonymous backing file on close or process exit."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect("")
        try:
            self.conn.execute(
                "CREATE VIRTUAL TABLE passages USING fts5(title, body, source UNINDEXED, "
                "record_id UNINDEXED, start_char UNINDEXED, end_char UNINDEXED)"
            )
        except sqlite3.Error:
            self.conn.close()
            raise

    def close(self) -> None:
        self.conn.close()

    def add(self, title: str, body: str, source: str, record_id: str, start: int | None, end: int | None) -> int:
        row = self.conn.execute(
            "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", (title, body, source, record_id, start, end)
        )
        if row.lastrowid is None:
            raise sqlite3.DatabaseError("Insert did not return a row ID")
        return row.lastrowid

    def lexical(self, query: str, limit: int) -> list[int]:
        # Treat user terms as literal FTS phrases, including punctuation and operator-like text.
        terms = ['"' + word.replace('"', '""') + '"' for word in query.split() if word]
        if not terms:
            return []
        return [
            row[0]
            for row in self.conn.execute(
                "SELECT rowid FROM passages WHERE passages MATCH ? ORDER BY rank, rowid LIMIT ?",
                (" OR ".join(terms), limit),
            )
        ]

    def read(self, row_id: int) -> tuple[str, str, str, str, int | None, int | None]:
        row: tuple[str, str, str, str, int | None, int | None] | None = self.conn.execute(
            "SELECT title, body, source, record_id, start_char, end_char FROM passages WHERE rowid = ?",
            (row_id,),
        ).fetchone()
        if row is None:
            raise KeyError(row_id)
        return row


def _copy_source(
    snapshot: sqlite3.Connection, conn: Any, owner: str, source: str, selected: Sequence, *, postgres: bool
) -> None:
    placeholder = "%s" if postgres else "?"
    if source == "media_db":
        sql = "SELECT id, title, content FROM Media WHERE NOT deleted AND NOT is_trash AND system_operation_id IS NULL"
        owner_clause = " AND COALESCE(CAST(owner_user_id AS TEXT), client_id) = %s"
    else:
        sql = "SELECT id, title, content FROM notes WHERE NOT deleted"
        owner_clause = " AND client_id = %s"
    args = (owner,) if postgres else ()
    if postgres:
        sql += owner_clause
    with closing(conn.cursor()) as cursor:

        def copy_page(statement, params):
            cursor.execute(statement, params)
            page = [
                (row["id"], row["title"], row["content"]) if isinstance(row, Mapping) else row
                for row in cursor.fetchall()
            ]
            snapshot.executemany(
                "INSERT INTO corpus VALUES (?, ?, ?, ?)",
                ((source, str(row[0]), row[1] or "", row[2] or "") for row in page),
            )
            return page

        if selected:
            for batch in batched(dict.fromkeys(selected), 64):
                tokens = ", ".join([placeholder] * len(batch))
                copy_page(sql + " AND id IN (" + tokens + ") ORDER BY id", (*args, *batch))
        else:
            last_id = 0 if source == "media_db" else ""
            while True:
                page = copy_page(sql + " AND id > " + placeholder + " ORDER BY id LIMIT 64", (*args, last_id))
                if len(page) < 64:
                    break
                last_id = page[-1][0]


def _scalar_text(row: Any) -> str:
    if isinstance(row, Mapping):
        value = next(iter(row.values()), "")
    elif isinstance(row, (list, tuple)) and row:
        value = row[0]
    else:
        value = ""
    return str(value).strip().lower()


def _begin_postgres_read_snapshot(conn: Any) -> None:
    statement = (
        "BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY"
        if getattr(conn, "autocommit", False)
        else "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
    )
    with closing(conn.cursor()) as cur:
        cur.execute(statement)
        cur.execute("SHOW transaction_isolation")
        isolation = _scalar_text(cur.fetchone())
        cur.execute("SHOW transaction_read_only")
        read_only = _scalar_text(cur.fetchone())
    if isolation != "repeatable read" or read_only not in {"on", "true"}:
        raise RuntimeError(
            "PostgreSQL evaluation snapshot requires a REPEATABLE READ READ ONLY transaction "
            f"(got isolation={isolation!r}, read_only={read_only!r})"
        )


def freeze_owned_sources(snapshot: sqlite3.Connection, owner: str, scope: dict[str, Any]) -> None:
    """Read active caller-owned rows in stable order without migrating or writing a live source."""
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.DB_Manager import get_content_backend_instance
    from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_chacha_db_path, get_user_media_db_path

    backend = get_content_backend_instance()
    selections = {"media_db": [int(x) for x in (scope.get("media_ids") or ())], "notes": scope.get("note_ids") or ()}
    if backend is not None and backend.backend_type == BackendType.POSTGRESQL:
        if not hasattr(backend, "apply_and_verify_scope"):
            raise RuntimeError("PostgreSQL backend cannot verify the evaluation owner")
        from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

        # The Jobs row supplies the owner. Clear any ambient request privileges and verify both owner GUCs.
        with scoped_context(user_id=None), backend.transaction() as conn:
            conn.rollback()  # A fresh pool checkout applied its default GUCs in a transaction.
            backend.apply_and_verify_scope(conn, fallback_user_id=owner)
            _begin_postgres_read_snapshot(conn)
            for source in scope["sources"]:
                _copy_source(snapshot, conn, owner, source, selections[source], postgres=True)
        return
    for source in scope["sources"]:
        path = Path(get_user_media_db_path(owner) if source == "media_db" else get_user_chacha_db_path(owner))
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            _copy_source(snapshot, conn, owner, source, selections[source], postgres=False)
