"""Prepare the two existing user-feedback tables during ChaCha initialization."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


_FEEDBACK_OBJECTS = (
    "conversation_feedback",
    "feedback_idempotency",
    "idx_feedback_conv",
    "idx_feedback_created",
    "idx_feedback_idempotency_created",
)


def _install(execute: Callable[[str], Any], *, postgres: bool, add_issues: bool) -> None:
    """Install the existing dialect-specific representations inside the caller's transaction."""
    boolean = "BOOLEAN" if postgres else "INTEGER"
    timestamp = "TIMESTAMPTZ" if postgres else "TEXT"
    foreign_key = (
        "CONSTRAINT fk_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE"
        if postgres
        else "FOREIGN KEY (conversation_id) REFERENCES conversations(id)"
    )
    pending = "TRUE" if postgres else "1"
    execute(f"""CREATE TABLE IF NOT EXISTS conversation_feedback (
        id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, message_id TEXT, query TEXT,
        document_ids TEXT, chunk_ids TEXT, relevance_score INTEGER CHECK(relevance_score BETWEEN 1 AND 5),
        helpful {boolean}, issues TEXT, user_notes TEXT, created_at {timestamp} DEFAULT CURRENT_TIMESTAMP,
        {foreign_key}
    )""")
    if add_issues:
        execute("ALTER TABLE conversation_feedback ADD COLUMN issues TEXT")
    execute("CREATE INDEX IF NOT EXISTS idx_feedback_conv ON conversation_feedback(conversation_id)")
    execute("CREATE INDEX IF NOT EXISTS idx_feedback_created ON conversation_feedback(created_at)")
    execute(f"""CREATE TABLE IF NOT EXISTS feedback_idempotency (
        dedupe_key TEXT PRIMARY KEY, feedback_id TEXT, issues TEXT NOT NULL DEFAULT '[]', user_notes TEXT,
        pending {boolean} NOT NULL DEFAULT {pending}, created_at {timestamp} DEFAULT CURRENT_TIMESTAMP,
        updated_at {timestamp} DEFAULT CURRENT_TIMESTAMP
    )""")
    execute("CREATE INDEX IF NOT EXISTS idx_feedback_idempotency_created ON feedback_idempotency(created_at)")


def ensure_sqlite(db: CharactersRAGDB) -> None:
    """Inspect and repair the actual file under SQLite's interprocess write lock."""
    with db.transaction() as conn:
        objects = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_schema WHERE name IN (?, ?, ?, ?, ?)", _FEEDBACK_OBJECTS)
        }
        columns = {row[1] for row in conn.execute("PRAGMA table_info(conversation_feedback)")}
        add_issues = "conversation_feedback" in objects and "issues" not in columns
        if len(objects) != len(_FEEDBACK_OBJECTS) or add_issues:
            _install(conn.execute, postgres=False, add_issues=add_issues)


def _pending_postgres_repair(backend: DatabaseBackend, conn: Any) -> dict[str, Any] | None:
    """Return incomplete catalog state to the migration owner, including on the locked recheck."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    status = backend.execute(
        """SELECT (SELECT count(*) FROM pg_class c WHERE c.relnamespace = n.oid AND c.relname = ANY(%s))
                      AS object_count,
                  feedback.oid IS NOT NULL AS has_feedback,
                  EXISTS (SELECT 1 FROM pg_attribute a WHERE a.attrelid = feedback.oid
                          AND a.attname = 'issues' AND NOT a.attisdropped) AS has_issues,
                  pg_has_role(current_user, marker.relowner, 'USAGE') AS can_migrate
             FROM pg_namespace n
             JOIN pg_class marker ON marker.relnamespace = n.oid AND marker.relname = 'db_schema_version'
             LEFT JOIN pg_class feedback ON feedback.relnamespace = n.oid AND feedback.relname = 'conversation_feedback'
            WHERE n.nspname = current_schema()""",
        (list(_FEEDBACK_OBJECTS),),
        connection=conn,
    ).rows[0]
    if status["object_count"] == len(_FEEDBACK_OBJECTS) and status["has_issues"]:
        return None
    if not status["can_migrate"]:
        raise SchemaError("Feedback schema is incomplete; initialize ChaCha as its schema owner.")
    return status


def ensure_postgres(backend: DatabaseBackend) -> None:
    """Validate without DDL on a current runtime and publish repairs under the ChaCha schema lock."""
    from tldw_Server_API.app.core.DB_Management.chacha.schema_bootstrap import (
        _POSTGRES_SCHEMA_BOOTSTRAP_LOCK_TIMEOUT,
        postgres_schema_migration,
    )

    with backend.transaction() as conn:
        if _pending_postgres_repair(backend, conn) is None:
            return

    with postgres_schema_migration(backend, _POSTGRES_SCHEMA_BOOTSTRAP_LOCK_TIMEOUT) as conn:
        ensure_postgres_in_transaction(backend, conn)


def ensure_postgres_in_transaction(backend: DatabaseBackend, conn: Any) -> None:
    """Use the migration owner's locked connection so a later failure rolls back this schema."""
    status = _pending_postgres_repair(backend, conn)
    if status is not None:
        _install(
            lambda stmt: backend.execute(stmt, connection=conn),
            postgres=True,
            add_issues=status["has_feedback"] and not status["has_issues"],
        )
