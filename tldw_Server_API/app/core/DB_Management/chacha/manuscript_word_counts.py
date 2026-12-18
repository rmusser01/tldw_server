"""Reconcile materialized manuscript hierarchy counts once per ChaCha database."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


_SQLITE_MARKER = "manuscript_hierarchy_counts"
_POSTGRES_MARKER = "manuscript_hierarchy_counts_postgres"
HIERARCHY_TABLES = frozenset({"manuscript_projects", "manuscript_parts", "manuscript_chapters", "manuscript_scenes"})

_LOCK_TABLES = (
    "LOCK TABLE manuscript_projects, manuscript_parts, manuscript_chapters, manuscript_scenes "
    "IN SHARE ROW EXCLUSIVE MODE"
)
_READ_VERSION = "SELECT version FROM db_schema_version WHERE schema_name = "


def _installed(row: Any) -> bool:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    if row is None:
        return False
    if row["version"] != 1:
        raise SchemaError(f"Unsupported manuscript hierarchy count storage version {row['version']}.")
    return True


def _repair_duplicate_deletes(execute: Callable[..., Any], placeholder: str, now: str, entity_column: str) -> None:
    """Publish a new revision for legacy cascades that reused a child's visible revision."""
    for table in ("manuscript_chapters", "manuscript_scenes"):
        reset_count = "word_count = 0, " if table == "manuscript_chapters" else ""
        execute(
            f"UPDATE {table} SET {reset_count}version = version + 1, last_modified = {placeholder} "  # nosec B608
            f"WHERE deleted AND EXISTS (SELECT 1 FROM sync_log tomb WHERE tomb.entity = {placeholder} "
            f"AND tomb.{entity_column} = {table}.id AND tomb.operation = 'delete' AND tomb.version = {table}.version "
            "AND EXISTS (SELECT 1 FROM sync_log prior WHERE prior.entity = tomb.entity "
            f"AND prior.{entity_column} = tomb.{entity_column} "
            "AND prior.version = tomb.version AND prior.change_id < tomb.change_id))",
            (now, table),
        )


def _repair(
    execute: Callable[..., Any], placeholder: str, now: str, marker: str, entity_column: str = "entity_id"
) -> None:
    result = execute("SELECT COALESCE(MAX(change_id), 0) AS ceiling FROM sync_log")
    ceiling = (result.fetchone() if placeholder == "?" else result.first)["ceiling"]
    _repair_duplicate_deletes(execute, placeholder, now, entity_column)
    # Rebuild from leaves first. A project tombstone retains its children and
    # count so restoring the project makes the same children visible again.
    totals = (
        (
            "manuscript_chapters",
            """
            SELECT c.id, COALESCE(SUM(s.word_count), 0) AS wc FROM manuscript_chapters c
            LEFT JOIN manuscript_scenes s ON s.chapter_id = c.id AND NOT c.deleted AND NOT s.deleted
            GROUP BY c.id
        """,
        ),
        (
            "manuscript_parts",
            """
            SELECT p.id, COALESCE(SUM(c.word_count), 0) AS wc FROM manuscript_parts p
            LEFT JOIN manuscript_chapters c ON c.part_id = p.id AND NOT p.deleted AND NOT c.deleted
            GROUP BY p.id
        """,
        ),
        (
            "manuscript_projects",
            """
            SELECT p.id, COALESCE(SUM(CASE WHEN c.part_id IS NULL OR NOT part.deleted
                                           THEN c.word_count ELSE 0 END), 0) AS wc
            FROM manuscript_projects p
            LEFT JOIN manuscript_chapters c ON c.project_id = p.id AND NOT c.deleted
            LEFT JOIN manuscript_parts part ON part.id = c.part_id
            GROUP BY p.id
        """,
        ),
    )
    for table, aggregate in totals:
        # Keep the original client attribution. Only an actual correction publishes a new revision.
        execute(
            f"WITH totals AS ({aggregate}) UPDATE {table} SET word_count = totals.wc, "  # nosec B608
            f"version = {table}.version + 1, last_modified = {placeholder} FROM totals "
            f"WHERE {table}.id = totals.id AND {table}.word_count <> totals.wc",
            (now,),
        )
    # While the transaction is private, encode corrections to deleted rows as
    # compact tombstones. Previously published change_ids are never rewritten.
    for table in HIERARCHY_TABLES:
        json_fn = "json_object" if placeholder == "?" else "json_build_object"
        cast = "" if placeholder == "?" else "::text"
        execute(
            f"UPDATE sync_log SET operation = 'delete', payload = "  # nosec B608
            f"{json_fn}('id', r.id, 'deleted', r.deleted, 'last_modified', r.last_modified, "
            f"'client_id', r.client_id, 'version', r.version){cast} FROM {table} r "
            f"WHERE sync_log.change_id > {placeholder} AND sync_log.entity = {placeholder} "
            f"AND sync_log.{entity_column} = r.id AND r.deleted AND sync_log.version = r.version",
            (ceiling, table),
        )
    execute(
        f"INSERT INTO db_schema_version(schema_name, version) VALUES ({placeholder}, 1) "  # nosec B608
        "ON CONFLICT(schema_name) DO NOTHING",
        (marker,),
    )


def _install_postgres_sync(execute: Callable[..., Any], entity_column: str) -> None:
    """Publish the same fields and tombstones as the SQLite manuscript sync triggers."""
    common = ("id", "title", "synopsis", "word_count", "created_at", "last_modified", "deleted", "client_id", "version")
    columns = {
        "manuscript_projects": ("subtitle", "author", "genre", "status", "target_word_count", "settings_json"),
        "manuscript_parts": ("project_id", "sort_order"),
        "manuscript_chapters": ("project_id", "part_id", "sort_order", "pov_character_id", "status"),
        "manuscript_scenes": (
            "project_id",
            "chapter_id",
            "sort_order",
            "content_json",
            "content_plain",
            "pov_character_id",
            "status",
        ),
    }
    for table, extra in columns.items():
        fields = common + extra
        payload = ", ".join(f"'{field}', NEW.{field}" for field in fields)
        tracked = tuple(field for field in fields if field not in {"id", "created_at", "client_id"})
        before = ", ".join(f"OLD.{field}" for field in tracked)
        after = ", ".join(f"NEW.{field}" for field in tracked)
        function = f"{table}_hierarchy_sync"
        execute(f"""
            CREATE OR REPLACE FUNCTION {function}() RETURNS trigger LANGUAGE plpgsql AS $$
            DECLARE
                change_type TEXT := 'update';
                document TEXT;
            BEGIN
                IF current_setting('tldw.manuscript_copy_history', true) = 'on' THEN
                    RETURN NEW;
                END IF;
                IF TG_OP = 'INSERT' THEN
                    change_type := 'create';
                ELSIF NOT OLD.deleted AND NEW.deleted THEN
                    change_type := 'delete';
                    document := json_build_object('id', NEW.id, 'deleted', NEW.deleted,
                        'last_modified', NEW.last_modified, 'version', NEW.version, 'client_id', NEW.client_id)::text;
                ELSIF ROW({before}) IS NOT DISTINCT FROM ROW({after}) THEN
                    RETURN NEW;
                END IF;
                IF document IS NULL THEN
                    document := json_build_object({payload})::text;
                END IF;
                INSERT INTO sync_log(entity, {entity_column}, operation, timestamp, client_id, version, payload)
                VALUES (TG_TABLE_NAME, NEW.id, change_type, NEW.last_modified, NEW.client_id, NEW.version, document);
                RETURN NEW;
            END;
            $$
        """)  # nosec B608
        execute(f"DROP TRIGGER IF EXISTS {function} ON {table}")
        execute(
            f"CREATE TRIGGER {function} AFTER INSERT OR UPDATE ON {table} FOR EACH ROW EXECUTE FUNCTION {function}()"
        )


def begin_postgres_import(backend: DatabaseBackend, conn: Any, *, copy_history: bool) -> None:
    """Serialize hierarchy imports with installation and preserve incoming sync history."""
    backend.execute(
        "SELECT pg_advisory_xact_lock(hashtext('chacha_schema_bootstrap'), hashtext(current_schema()))", connection=conn
    )
    backend.execute(_LOCK_TABLES, connection=conn)
    if copy_history:
        backend.execute("SELECT set_config('tldw.manuscript_copy_history', 'on', true)", connection=conn)


def _repair_postgres(backend: DatabaseBackend, conn: Any, *, force: bool = False) -> None:
    def execute(statement: str, parameters: tuple[Any, ...] = ()) -> Any:
        return backend.execute(statement, parameters, connection=conn)

    installed = _installed(execute(_READ_VERSION + "%s", (_POSTGRES_MARKER,)).first)
    if installed and not force:
        return
    execute(_LOCK_TABLES)
    # Media and ChaCha share the log. The first schema installed names its ID column.
    columns = {column["name"] for column in backend.get_table_info("sync_log", connection=conn)}
    identifiers = columns & {"entity_id", "entity_uuid"}
    if len(identifiers) != 1:
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

        raise SchemaError("Manuscript sync log requires exactly one supported entity identifier column.")
    entity_column = identifiers.pop()
    if not installed:
        _install_postgres_sync(execute, entity_column)
    _repair(execute, "%s", datetime.now(timezone.utc).isoformat(), _POSTGRES_MARKER, entity_column)


def finish_postgres_import(backend: DatabaseBackend, conn: Any) -> None:
    """Reconcile newly copied data before the import transaction commits."""
    backend.execute("SELECT set_config('tldw.manuscript_copy_history', 'off', true)", connection=conn)
    _repair_postgres(backend, conn, force=True)


def ensure_manuscript_word_counts(db: CharactersRAGDB) -> None:
    """Atomically repair older counts under the backend's schema writer lock."""
    if db.backend_type == BackendType.SQLITE:
        query = _READ_VERSION + "?"
        if _installed(db.get_connection().execute(query, (_SQLITE_MARKER,)).fetchone()):
            return
        with db.transaction() as conn:
            if not _installed(conn.execute(query, (_SQLITE_MARKER,)).fetchone()):
                _repair(conn.execute, "?", db._get_current_utc_timestamp_iso(), _SQLITE_MARKER)
        return

    from tldw_Server_API.app.core.DB_Management.chacha.schema_bootstrap import (
        _POSTGRES_SCHEMA_BOOTSTRAP_LOCK_TIMEOUT,
        postgres_schema_migration,
    )

    backend = db.backend
    query = _READ_VERSION + "%s"
    with backend.transaction() as conn:
        if _installed(backend.execute(query, (_POSTGRES_MARKER,), connection=conn).first):
            return
    with postgres_schema_migration(backend, _POSTGRES_SCHEMA_BOOTSTRAP_LOCK_TIMEOUT) as conn:
        _repair_postgres(backend, conn)
