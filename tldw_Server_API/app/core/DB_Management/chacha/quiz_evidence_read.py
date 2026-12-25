"""Stream quiz evidence from a single statement snapshot on either content backend."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


# Matches str.strip(), including Unicode separator characters, for both SQL dialects.
STRIP_CHARS = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680" + "".join(
    chr(code) for code in range(0x2000, 0x200B)
) + "\u2028\u2029\u202f\u205f\u3000"


@contextmanager
def deck_evidence_cursor(db: CharactersRAGDB, deck_id: int, text_chars: int) -> Iterator[Any]:
    """Project clipped text fields and page one ordered SELECT, even during reviews."""
    postgres = db.backend_type == BackendType.POSTGRESQL
    trim = "btrim" if postgres else "trim"
    owner = " AND f.client_id = ?" if postgres else ""
    # One lookahead character per field preserves ellipses at exact boundaries.
    fields = ", ".join(
        f"substr({trim}(f.{field}, ?), 1, ?) AS {field}" for field in ("front", "back", "notes", "extra")
    )
    barrier = "OFFSET 0" if postgres else "LIMIT -1"
    # Sort keys first. In particular, SQLite can otherwise materialize every
    # card's projected text in its temporary sort before the first fetchmany.
    query = f"""
        SELECT f.uuid, {fields} FROM (
            SELECT f.id, f.due_at, f.created_at FROM flashcards f
            WHERE f.deck_id = ? AND f.deleted = FALSE{owner}
            ORDER BY f.due_at, f.created_at DESC, f.id {barrier}
        ) ordered JOIN flashcards f ON f.id = ordered.id
        ORDER BY ordered.due_at, ordered.created_at DESC, ordered.id
    """  # nosec B608 -- Only fixed project-owned columns and dialect syntax are interpolated.
    params: tuple[str | int, ...] = (STRIP_CHARS, text_chars + 1) * 4 + (deck_id,)
    if postgres:
        params = (*params, db.client_id)
    with evidence_cursor(db, query, params) as cursor:
        yield cursor


@contextmanager
def evidence_cursor(db: CharactersRAGDB, query: str, params: tuple[Any, ...]) -> Iterator[Any]:
    """Page one query snapshot without collecting the result or settling caller writes."""
    if db.backend_type == BackendType.POSTGRESQL:
        # A named psycopg cursor fetches batches from one query snapshot. The
        # normal ChaCha PG cursor materializes the entire QueryResult at execute.
        sql, bindings = db.ctx.prepare_statement(query, params)
        with db.transaction(preserve_existing=True) as conn:
            if not hasattr(conn, "_connection"):
                raise RuntimeError("PostgreSQL evidence requires a backend connection")
            with conn._connection.cursor(name=f"quiz_evidence_{uuid4().hex}") as cursor:
                cursor.execute(sql, bindings)
                yield cursor
    else:
        with closing(db.execute_query(query, params, read_only=True)) as cursor:
            yield cursor
