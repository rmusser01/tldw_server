"""Authoritative Data Subject Request (DSR) count, export, and erasure for ChaCha study tables.

Covers every ChaCha study table (study assistant threads/messages, quizzes,
questions, attempts, remediation conversions, research study outputs, decks,
flashcards, templates, review history/sessions, assets, deck shares, study
packs/cards/job receipts, citations, flashcard keywords, source-review
plans/occurrences, and study suggestion snapshots/generation links) on both
per-user SQLite and shared PostgreSQL backends.
"""

from __future__ import annotations

import base64
import datetime as dt
import decimal
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection

# Ordered child-before-parent so hard deletion satisfies foreign keys on both
# SQLite (PRAGMA foreign_keys = ON) and PostgreSQL without relying on implicit
# cascades that would undercount erased rows.
STUDY_DSR_TABLES_DELETE_ORDER: tuple[str, ...] = (
    "study_assistant_messages",
    "study_assistant_threads",
    "quiz_remediation_conversions",
    "quiz_attempts",
    "quiz_questions",
    "quizzes",
    "research_study_outputs",
    "flashcard_keywords",
    "flashcard_citations",
    "study_pack_cards",
    "study_pack_job_receipts",
    "flashcard_reviews",
    "flashcard_review_sessions",
    "flashcard_assets",
    "deck_shares",
    "suggestion_generation_links",
    "suggestion_snapshots",
    "source_review_occurrences",
    "source_review_plans",
    "study_packs",
    "flashcards",
    "flashcard_templates",
    "decks",
)

# Tables that carry a direct client_id owner column (every study table except
# parent-scoped flashcard_keywords and owner_user_id-scoped research_study_outputs).
_CLIENT_ID_STUDY_TABLES: frozenset[str] = frozenset(
    table
    for table in STUDY_DSR_TABLES_DELETE_ORDER
    if table not in {"flashcard_keywords", "research_study_outputs"}
)

# Sync log entity names emitted by study-table triggers.
_STUDY_SYNC_LOG_ENTITIES: tuple[str, ...] = tuple(
    table
    for table in STUDY_DSR_TABLES_DELETE_ORDER
    if table
    not in {
        "flashcard_keywords",
        "study_pack_job_receipts",
        "research_study_outputs",
        "study_assistant_messages",
        "quiz_attempts",
        "quiz_remediation_conversions",
    }
)


def json_safe_value(value: Any) -> Any:
    """Convert SQLite/PostgreSQL cell values into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {
            "encoding": "base64",
            "data": base64.b64encode(bytes(value)).decode("ascii"),
        }
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return float(value)
    return str(value)


_json_safe_value = json_safe_value


def _existing_tables_on_conn(conn: Any, *, is_postgres: bool) -> set[str]:
    """Return the set of table names present in the current schema/database."""
    if is_postgres:
        rows = conn.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        ).fetchall()
        return {str(row["tablename"]) for row in rows}
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _owner_filter_sql(
    table: str,
    *,
    is_postgres: bool,
    owner: str,
) -> tuple[str, tuple[Any, ...]]:
    """Return ``(where_clause, params)`` scoping ``table`` to ``owner`` on PostgreSQL."""
    if not is_postgres:
        return "", ()
    if table == "research_study_outputs":
        return " WHERE owner_user_id = ?", (owner,)
    if table == "flashcard_keywords":
        return (
            " WHERE EXISTS ("
            "SELECT 1 FROM flashcards AS f "
            "WHERE f.id = flashcard_keywords.card_id AND f.client_id = ?"
            ")",
            (owner,),
        )
    if table in _CLIENT_ID_STUDY_TABLES:
        return " WHERE client_id = ?", (owner,)
    raise ValueError(f"Unsupported study DSR table: {table}")


def _count_study_data_on_conn(conn: Any, *, is_postgres: bool, owner: str) -> int:
    total = 0
    present = _existing_tables_on_conn(conn, is_postgres=is_postgres)
    for table in STUDY_DSR_TABLES_DELETE_ORDER:
        if table not in present:
            continue
        where_sql, params = _owner_filter_sql(table, is_postgres=is_postgres, owner=owner)
        row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM {table}{where_sql}",  # nosec B608 - fixed table allowlist
            params,
        ).fetchone()
        if row is not None:
            total += int(row["cnt"] if isinstance(row, dict) else row[0])
    return total


def _export_study_data_on_conn(
    conn: Any,
    *,
    is_postgres: bool,
    owner: str,
) -> dict[str, list[dict[str, Any]]]:
    exported: dict[str, list[dict[str, Any]]] = {}
    present = _existing_tables_on_conn(conn, is_postgres=is_postgres)
    for table in STUDY_DSR_TABLES_DELETE_ORDER:
        if table not in present:
            exported[table] = []
            continue
        where_sql, params = _owner_filter_sql(table, is_postgres=is_postgres, owner=owner)
        cursor = conn.execute(
            f"SELECT * FROM {table}{where_sql}",  # nosec B608 - fixed table allowlist
            params,
        )
        raw_rows = cursor.fetchall()
        col_names = [desc[0] for desc in (cursor.description or ())]
        table_rows: list[dict[str, Any]] = []
        for raw in raw_rows:
            if isinstance(raw, dict):
                row_dict = {key: _json_safe_value(val) for key, val in raw.items()}
            elif hasattr(raw, "keys"):
                row_dict = {key: _json_safe_value(val) for key, val in dict(raw).items()}
            else:
                row_dict = {
                    col_names[idx]: _json_safe_value(val)
                    for idx, val in enumerate(raw)
                }
            table_rows.append(row_dict)
        exported[table] = table_rows
    return exported


def _erase_study_data_on_conn(
    conn: Any,
    *,
    is_postgres: bool,
    owner: str,
) -> dict[str, int]:
    deleted_counts: dict[str, int] = {}
    present = _existing_tables_on_conn(conn, is_postgres=is_postgres)
    for table in STUDY_DSR_TABLES_DELETE_ORDER:
        if table not in present:
            deleted_counts[table] = 0
            continue
        where_sql, params = _owner_filter_sql(table, is_postgres=is_postgres, owner=owner)
        cursor = conn.execute(
            f"DELETE FROM {table}{where_sql}",  # nosec B608 - fixed table allowlist
            params,
        )
        deleted_counts[table] = max(int(cursor.rowcount or 0), 0)

    if "sync_log" in present and _STUDY_SYNC_LOG_ENTITIES:
        placeholders = ", ".join("?" for _ in _STUDY_SYNC_LOG_ENTITIES)
        if is_postgres:
            conn.execute(
                f"DELETE FROM sync_log WHERE entity IN ({placeholders}) AND client_id = ?",  # nosec B608 - fixed placeholders
                (*_STUDY_SYNC_LOG_ENTITIES, owner),
            )
        else:
            conn.execute(
                f"DELETE FROM sync_log WHERE entity IN ({placeholders})",  # nosec B608 - fixed placeholders
                _STUDY_SYNC_LOG_ENTITIES,
            )
    return deleted_counts


def count_study_data(db: Any) -> int:
    """Count all rows owned by ``db.client_id`` across every ChaCha study table."""
    is_postgres = db.backend_type == BackendType.POSTGRESQL
    owner = str(db.client_id)
    with db.transaction() as conn:
        return _count_study_data_on_conn(conn, is_postgres=is_postgres, owner=owner)


def export_study_data(db: Any) -> dict[str, list[dict[str, Any]]]:
    """Export every study table row owned by ``db.client_id`` as JSON-safe dicts."""
    is_postgres = db.backend_type == BackendType.POSTGRESQL
    owner = str(db.client_id)
    with db.transaction() as conn:
        return _export_study_data_on_conn(conn, is_postgres=is_postgres, owner=owner)


def erase_study_data(db: Any) -> dict[str, int]:
    """Atomically hard-delete every study table row owned by ``db.client_id``.

    Returns ``{table_name: deleted_row_count}`` for each study table processed.
    Also purges study-table entries in ``sync_log`` so erased study payloads are
    not left behind in the sync journal.
    """
    is_postgres = db.backend_type == BackendType.POSTGRESQL
    owner = str(db.client_id)
    with db.transaction() as conn:
        return _erase_study_data_on_conn(conn, is_postgres=is_postgres, owner=owner)


def count_study_data_sqlite(path: Path) -> int:
    """Count study rows in an existing per-user SQLite ChaCha DB without running migrations."""
    if not path.exists():
        return 0
    with closing(sqlite3.connect(path)) as conn:
        return _count_study_data_on_conn(conn, is_postgres=False, owner="")


def export_study_data_sqlite(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Export study rows from an existing per-user SQLite ChaCha DB without running migrations."""
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return _export_study_data_on_conn(conn, is_postgres=False, owner="")


def erase_study_data_sqlite(path: Path) -> dict[str, int]:
    """Hard-delete study rows from an existing per-user SQLite ChaCha DB without running migrations."""
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None)
        with conn:
            return _erase_study_data_on_conn(conn, is_postgres=False, owner="")
