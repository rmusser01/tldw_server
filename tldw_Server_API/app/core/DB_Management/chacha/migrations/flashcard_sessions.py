"""Install the single-active-session invariant without losing historical reviews."""

import sqlite3
from collections.abc import Callable
from typing import Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

_INDEX = "uq_flashcard_active_review_scope"
_SQLITE_INDEX = (
    "CREATE UNIQUE INDEX uq_flashcard_active_review_scope ON flashcard_review_sessions (scope_key) "
    "WHERE status = 'active'"
)
_POSTGRES_INDEX = (
    "CREATE UNIQUE INDEX uq_flashcard_active_review_scope ON flashcard_review_sessions (client_id, scope_key) "
    "WHERE status = 'active'"
)


def ensure_sqlite_review_session_scope(conn: sqlite3.Connection) -> None:
    """Install additive completion metadata and verify the single-active-session index."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(flashcard_review_sessions)")}
    if "suggestions_refresh_queue" not in columns:
        conn.execute("ALTER TABLE flashcard_review_sessions ADD COLUMN suggestions_refresh_queue TEXT")
    if "legacy_refresh_observed" not in columns:
        conn.execute("ALTER TABLE flashcard_review_sessions ADD COLUMN legacy_refresh_observed BOOLEAN")
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (_INDEX,)).fetchone()
    if row is None:
        migrate_active_review_sessions(conn.execute, postgres=False)
    elif " ".join(str(row[0]).split()) != _SQLITE_INDEX:
        raise SchemaError(
            "Unexpected uq_flashcard_active_review_scope definition. Restore the expected unique active-session index."
        )


def postgres_review_session_scope_ready(ctx, conn: Any, *, repair: bool) -> bool:
    """Verify the index for runtime roles. Only the migration owner can install it."""
    row = ctx.backend.execute(
        """
        SELECT pg_has_role(current_user, s.relowner, 'USAGE') AS owns_table,
               (SELECT COUNT(*) = 2 FROM pg_attribute a WHERE a.attrelid = s.oid AND NOT a.attisdropped
                AND a.attname IN ('suggestions_refresh_queue', 'legacy_refresh_observed')) AS refresh_columns,
               n.oid IS NOT NULL AS present, i.indisvalid AND i.indisready AND i.indisunique
                   AND i.indimmediate AND i.indrelid = s.oid AND i.indnkeyatts = 2 AS unique_scope,
               pg_get_indexdef(i.indexrelid, 1, true) AS owner_key,
               pg_get_indexdef(i.indexrelid, 2, true) AS scope_key,
               pg_get_expr(i.indpred, i.indrelid) AS predicate
        FROM pg_class s
        LEFT JOIN pg_class n ON n.relnamespace = s.relnamespace AND n.relname = %s
        LEFT JOIN pg_index i ON i.indexrelid = n.oid
        WHERE s.oid = to_regclass('flashcard_review_sessions')
        """,
        (_INDEX,),
        connection=conn,
    ).rows
    if not row:
        raise SchemaError(
            "The current ChaCha schema is missing flashcard_review_sessions. Run ChaCha schema initialization as its owner."
        )
    state = row[0]
    if not state["refresh_columns"]:
        if not state["owns_table"]:
            raise SchemaError("Run ChaCha schema initialization as the flashcard_review_sessions owner to install refresh metadata.")
        if not repair:
            return False
        ctx.backend.execute(
            "ALTER TABLE flashcard_review_sessions ADD COLUMN IF NOT EXISTS suggestions_refresh_queue TEXT, "
            "ADD COLUMN IF NOT EXISTS legacy_refresh_observed BOOLEAN", connection=conn,
        )
    if state["present"]:
        if (
            not state["unique_scope"]
            or state["owner_key"] != "client_id"
            or state["scope_key"] != "scope_key"
            or state["predicate"] != "(status = 'active'::text)"
        ):
            raise SchemaError(
                "Unexpected uq_flashcard_active_review_scope definition. Restore the expected unique active-session index."
            )
        return True
    if not state["owns_table"]:
        raise SchemaError(
            "Missing flashcard active-session index. Run ChaCha schema initialization as the flashcard_review_sessions owner before starting the runtime."
        )
    if repair:
        _repair_postgres_sessions(ctx, conn)
    return repair


def _repair_postgres_sessions(ctx, conn: Any) -> None:
    """Use the existing schema-owner transaction for a complete, policy-preserving repair."""

    def execute(statement: str) -> Any:
        return ctx.backend.execute(statement, connection=conn)

    # The table owner can also be NOBYPASSRLS. Block access while using its
    # migration authority, restoring the original FORCE flags before commit.
    execute("LOCK TABLE flashcards, flashcard_review_sessions, flashcard_reviews IN ACCESS EXCLUSIVE MODE")
    states = execute(
        """
        SELECT c.relname, pg_has_role(current_user, c.relowner, 'USAGE') AS owned,
               c.relforcerowsecurity AND row_security_active(c.oid) AS lift_force
        FROM pg_class c
        WHERE c.relnamespace = (SELECT relnamespace FROM pg_class WHERE oid = 'flashcard_review_sessions'::regclass)
          AND c.relname IN ('flashcards', 'flashcard_review_sessions', 'flashcard_reviews')
        """
    ).rows
    tables = {"flashcards", "flashcard_review_sessions", "flashcard_reviews"}
    if {s["relname"] for s in states if s["owned"]} != tables:
        raise SchemaError("Run the flashcard session migration as the owner of the cards, reviews and sessions tables.")
    forced = [s["relname"] for s in states if s["lift_force"]]
    for table in forced:
        execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")  # nosec B608 -- fixed verified table names
    migrate_active_review_sessions(execute, postgres=True)
    for table in forced:
        execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")  # nosec B608 -- same verified names


def migrate_active_review_sessions(execute: Callable[[str], Any], *, postgres: bool) -> None:
    """Repair duplicate active receipts and install the index in the migration transaction."""
    # SQLite files belong to one user. Their client_id values distinguish devices.
    partition = "client_id, scope_key" if postgres else "scope_key"
    execute(
        "CREATE TEMP TABLE chacha_duplicate_review_sessions "
        "(duplicate_id BIGINT PRIMARY KEY, winner_id BIGINT NOT NULL, client_id TEXT NOT NULL)"
    )
    duplicates = execute(
        f"""
        INSERT INTO chacha_duplicate_review_sessions (duplicate_id, winner_id, client_id)
        SELECT id, winner_id, client_id FROM (
            SELECT id, client_id, FIRST_VALUE(id) OVER (
                PARTITION BY {partition} ORDER BY last_activity_at DESC, started_at DESC, id DESC
            ) AS winner_id
            FROM flashcard_review_sessions WHERE status = 'active'
        ) ranked WHERE id <> winner_id
        """,  # nosec B608 -- The grouping is selected from two fixed schema layouts.
    )
    if duplicates.rowcount:
        owner = (
            " AND r.client_id = d.client_id AND EXISTS "
            "(SELECT 1 FROM flashcards f WHERE f.id = r.card_id AND f.client_id = d.client_id)"
            if postgres
            else ""
        )
        execute(
            "UPDATE flashcard_reviews AS r SET review_session_id = d.winner_id "
            "FROM chacha_duplicate_review_sessions AS d WHERE r.review_session_id = d.duplicate_id" + owner,  # nosec B608
        )
        execute(
            "UPDATE flashcard_review_sessions SET status = 'abandoned' "
            "WHERE id IN (SELECT duplicate_id FROM chacha_duplicate_review_sessions)"
        )
        execute(
            """
            UPDATE flashcard_review_sessions AS s SET started_at = earliest.started_at
            FROM (
                SELECT d.winner_id, MIN(prior.started_at) AS started_at
                FROM chacha_duplicate_review_sessions d
                JOIN flashcard_review_sessions prior ON prior.id = d.duplicate_id GROUP BY d.winner_id
            ) earliest
            WHERE s.id = earliest.winner_id AND s.started_at > earliest.started_at
            """
        )
        # Rebuild both sides from the actual review rows, using the public rollup's
        # lapse/rating and ownership rules. Historical cached counters can be wrong.
        review_owner = " AND r.client_id = s.client_id" if postgres else ""
        execute(
            f"""
            WITH affected(id) AS (
                SELECT duplicate_id FROM chacha_duplicate_review_sessions
                UNION SELECT winner_id FROM chacha_duplicate_review_sessions
            ), totals AS (
                SELECT s.id, COUNT(r.id) AS reviewed,
                       SUM(CASE WHEN NOT r.was_lapse AND r.rating <> 0 THEN 1 ELSE 0 END) AS correct
                FROM affected a JOIN flashcard_review_sessions s ON s.id = a.id
                LEFT JOIN flashcard_reviews r ON r.review_session_id = s.id{review_owner}
                GROUP BY s.id
            )
            UPDATE flashcard_review_sessions AS s SET cards_reviewed = t.reviewed, correct_count = t.correct
            FROM totals t WHERE s.id = t.id
            """,  # nosec B608 -- Only the fixed PostgreSQL ownership clause varies.
        )
    execute("DROP TABLE chacha_duplicate_review_sessions")
    execute(_POSTGRES_INDEX if postgres else _SQLITE_INDEX)
