"""Upgrade the global active-template name index to owner-specific names."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.errors import SchemaError
from tldw_Server_API.app.core.DB_Management.media_db.schema.features.core_media import canonical_postgres_index

_PRIVATE = "idx_template_private_live"
_CATALOG = "idx_template_catalog_live"
_LEGACY = "idx_unique_template_name"
_MIGRATION_005 = "idx_template_name_not_deleted"
_INDEXES = {
    _PRIVATE: "CREATE UNIQUE INDEX idx_template_private_live ON public.chunkingtemplates USING btree (name, user_id) "
    "WHERE deleted = FALSE AND is_builtin = FALSE AND user_id IS NOT NULL",
    _CATALOG: "CREATE UNIQUE INDEX idx_template_catalog_live ON public.chunkingtemplates USING btree (name) "
    "WHERE deleted = FALSE AND (is_builtin = TRUE OR user_id IS NULL)",
}


def _create_if_missing(statement: str) -> str:
    return statement.replace("CREATE UNIQUE INDEX ", "CREATE UNIQUE INDEX IF NOT EXISTS ", 1)


def ensure_sqlite_template_names(db: Any, conn: Any) -> None:
    """Recover only legacy rows corroborated by both private path and writer."""
    indexes = {row[1] for row in conn.execute("PRAGMA index_list(ChunkingTemplates)")}
    # Older partial Media catalogs (for example transcript-only v22) have no templates.
    if (
        not indexes
        and not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ChunkingTemplates' COLLATE NOCASE"
        ).fetchone()
    ):
        return
    obsolete = indexes & {_LEGACY, _MIGRATION_005}
    if not obsolete and {_PRIVATE, _CATALOG} <= indexes:
        return
    conn.execute("SAVEPOINT template_names")
    try:
        if obsolete:
            path = Path(db.db_path_str)
            owner = path.parent.name
            main_row = next(
                (row for row in conn.execute("PRAGMA database_list").fetchall() if row[1] == "main"),
                None,
            )
            expected_user_db: Path | None = None
            if (
                path.name == DatabasePaths.MEDIA_DB_NAME
                and owner.isascii()
                and owner.isdecimal()
                and not owner.startswith("0")
            ):
                with suppress(OSError, ValueError):
                    expected_user_db = DatabasePaths.resolve_user_base_directory(owner) / DatabasePaths.MEDIA_DB_NAME
            if (
                main_row is not None
                and expected_user_db is not None
                and path == Path(main_row[2])
                and path == expected_user_db
            ):
                conn.execute(
                    "UPDATE ChunkingTemplates SET user_id = ? "
                    "WHERE user_id IS NULL AND client_id = ? AND is_builtin = FALSE",
                    (owner, owner),
                )
        for statement in _INDEXES.values():
            conn.execute(
                _create_if_missing(statement).replace("public.chunkingtemplates USING btree", "ChunkingTemplates")
            )
        if _LEGACY in obsolete:
            conn.execute("DROP INDEX IF EXISTS idx_unique_template_name")
        if _MIGRATION_005 in obsolete:
            conn.execute("DROP INDEX IF EXISTS idx_template_name_not_deleted")
        conn.execute("RELEASE template_names")
    except Exception:
        with suppress(Exception):
            conn.execute("ROLLBACK TO template_names")
            conn.execute("RELEASE template_names")
        raise


def ensure_postgres_template_names(db: Any, conn: Any, *, validate_only: bool = False) -> None:
    """Migrate as schema owner. Runtime roles can only verify the new catalog."""
    from sqlglot.errors import ParseError

    backend = db.backend
    if not validate_only:
        backend.execute("LOCK TABLE public.chunkingtemplates IN ACCESS EXCLUSIVE MODE", connection=conn)
        for statement in _INDEXES.values():
            backend.execute(_create_if_missing(statement), connection=conn)

    rows = backend.execute(
        """SELECT c.relname, i.indisvalid AND i.indisunique AND i.indisready AND i.indimmediate AS ready,
                  pg_get_indexdef(i.indexrelid) AS definition
           FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
           WHERE i.indrelid = 'public.chunkingtemplates'::regclass AND c.relname = ANY(%s)""",
        ([_LEGACY, _MIGRATION_005, _PRIVATE, _CATALOG],),
        connection=conn,
    ).rows
    obsolete = {row["relname"] for row in rows} & {_LEGACY, _MIGRATION_005}
    if validate_only and obsolete:
        raise SchemaError("Global template names require schema-owner migration")
    actual = {row["relname"]: row["definition"] for row in rows if row["ready"]}
    for name, definition in _INDEXES.items():
        try:
            valid = name in actual and canonical_postgres_index(actual[name]) == canonical_postgres_index(definition)
        except (ParseError, TypeError, ValueError) as exc:
            raise SchemaError("Cannot validate the PostgreSQL template name indexes") from exc
        if not valid:
            raise SchemaError("Chunking template name indexes require schema-owner migration")
    if _LEGACY in obsolete:
        backend.execute("DROP INDEX IF EXISTS public.idx_unique_template_name", connection=conn)
    if _MIGRATION_005 in obsolete:
        backend.execute("DROP INDEX IF EXISTS public.idx_template_name_not_deleted", connection=conn)
