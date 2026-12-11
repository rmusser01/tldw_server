"""PostgreSQL FTS catalog contract shared by provisioning and read-only schema validation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def postgres_fts_vector_expression(
    backend: Any, field: str, columns: Sequence[str], *, row_prefix: str = "",
) -> str:
    """Use the same vector expression for row writes and catalog reconciliation."""
    joined = " || ' ' || ".join(
        f"coalesce({row_prefix}{backend.escape_identifier(column)}, '')" for column in columns
    )
    expression = f"to_tsvector('english', {joined})"
    if field == "media_fts_tsv":
        return (
            f"CASE WHEN {row_prefix}\"type\" = 'image' AND {row_prefix}\"content\" = '' "
            f"THEN NULL ELSE {expression} END"
        )
    return expression


def postgres_fts_trigger_body(backend: Any, field: str, columns: list[str]) -> str:
    """Build the PL/pgSQL body whose stored source identifies the indexed columns."""
    expression = postgres_fts_vector_expression(backend, field, columns, row_prefix="NEW.")
    return f"""
                BEGIN
                    NEW.{backend.escape_identifier(field)} :=
                        {expression};
                    RETURN NEW;
                END;
                """


def postgres_fts_catalog_is_current(backend: Any, conn: Any, alias: str, table: str, columns: list[str]) -> bool:
    """Check the vector column, full GIN index, enabled trigger and expected maintenance function."""
    field = alias + "_tsv"
    row = backend.execute(
        "SELECT a.atttypid='tsvector'::regtype AS vector_type, "
        "i.indisvalid AND i.indisready AND i.indpred IS NULL AND i.indnkeyatts=1 "
        "AND i.indkey[0]=a.attnum AND am.amname='gin' AS valid_index, "
        "t.tgtype=23 AND t.tgenabled IN ('O','A') AND NOT t.tgisinternal "
        "AND t.tgqual IS NULL AND t.tgattr::text='' AND t.tgnargs=0 AND octet_length(t.tgargs)=0 "
        "AND p.pronargs=0 AND p.prorettype='trigger'::regtype AND NOT p.prosecdef "
        "AND NOT p.proretset AND p.proconfig IS NULL AND p.provolatile='v' "
        "AND (SELECT lanname FROM pg_language WHERE oid=p.prolang)='plpgsql' "
        "AS valid_trigger, p.prosrc "
        "FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
        "JOIN pg_attribute a ON a.attrelid=c.oid AND a.attname=%s AND NOT a.attisdropped "
        "JOIN pg_index i ON i.indrelid=c.oid "
        "JOIN pg_class ix ON ix.oid=i.indexrelid AND ix.relname=%s "
        "JOIN pg_am am ON am.oid=ix.relam "
        "JOIN pg_trigger t ON t.tgrelid=c.oid AND t.tgname=%s "
        "JOIN pg_proc p ON p.oid=t.tgfoid AND p.proname=%s AND p.pronamespace=n.oid "
        "WHERE n.nspname=current_schema() AND c.relname=%s",
        (field, f"idx_{table}_{field}", f"update_{field}_trigger", f"update_{field}_function", table),
        connection=conn,
    ).first
    return bool(
        row
        and all(row[key] for key in ("vector_type", "valid_index", "valid_trigger"))
        and row["prosrc"].strip() == postgres_fts_trigger_body(backend, field, columns).strip()
    )
