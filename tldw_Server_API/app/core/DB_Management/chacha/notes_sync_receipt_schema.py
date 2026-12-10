"""Private product witnesses for replay of a peer's first successful Notes creation."""

from __future__ import annotations

import sqlite3
from typing import Any

TABLE_SQL = """CREATE TABLE notes_sync_first_create_receipts (
    note_id TEXT PRIMARY KEY NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    owner_user_id TEXT NOT NULL,
    receipt TEXT NOT NULL
)"""

_OWNER = "owner_user_id = NULLIF(current_setting('app.current_user_id', true), '')"
_PARENT = """EXISTS (SELECT 1 FROM notes n WHERE n.id = notes_sync_first_create_receipts.note_id
    AND n.client_id = notes_sync_first_create_receipts.owner_user_id)"""
POSTGRES_DDL = (
    TABLE_SQL,
    "ALTER TABLE notes_sync_first_create_receipts ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE notes_sync_first_create_receipts FORCE ROW LEVEL SECURITY",
    f"CREATE POLICY notes_first_create_owner ON notes_sync_first_create_receipts "
    f"USING ({_OWNER} AND {_PARENT}) WITH CHECK ({_OWNER} AND {_PARENT})",
)


def verify_sqlite(conn: sqlite3.Connection) -> None:
    """Require the exact private table and its delete-cascade contract on reopen."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    row = conn.execute(
        "SELECT sql FROM sqlite_schema WHERE type='table' AND name='notes_sync_first_create_receipts'"
    ).fetchone()
    if row is None or row[0] != TABLE_SQL:
        raise SchemaError("Notes first-create receipt schema is missing or unsafe.")


def verify_postgres(ctx: Any, conn: Any) -> None:
    """Verify column shape, incarnation FK and effective tenant policy without request-path DDL."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    target = "notes_sync_first_create_receipts"
    relation = ctx.backend.execute(
        "SELECT c.relrowsecurity, c.relforcerowsecurity FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace "
        "WHERE n.nspname=current_schema() AND c.relname=%s AND c.relkind='r'",
        (target,),
        connection=conn,
    ).rows
    if len(relation) != 1 or not (relation[0]["relrowsecurity"] and relation[0]["relforcerowsecurity"]):
        raise SchemaError("Notes first-create receipt tenant schema is missing or unsafe.")
    columns = ctx.backend.execute(
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
        "WHERE table_schema=current_schema() AND table_name=%s ORDER BY ordinal_position",
        (target,),
        connection=conn,
    ).rows
    if [(c["column_name"], c["data_type"], c["is_nullable"]) for c in columns] != [
        (name, "text", "NO") for name in ("note_id", "owner_user_id", "receipt")
    ]:
        raise SchemaError("Notes first-create receipt columns changed.")
    keys = ctx.backend.execute(
        "SELECT pg_get_constraintdef(oid) AS definition FROM pg_constraint "
        "WHERE conrelid=to_regclass(%s) AND contype IN ('p','f') AND convalidated",
        (target,),
        connection=conn,
    ).rows
    if {row["definition"] for row in keys} != {
        "PRIMARY KEY (note_id)",
        "FOREIGN KEY (note_id) REFERENCES notes(id) ON DELETE CASCADE",
    }:
        raise SchemaError("Notes first-create receipt ownership constraints changed.")
    policies = ctx.backend.execute(
        "SELECT policyname,permissive,roles::text,cmd,qual,with_check FROM pg_policies "
        "WHERE schemaname=current_schema() AND tablename=%s",
        (target,),
        connection=conn,
    ).rows
    normalize = ctx.normalize_postgres_catalog_expression
    if len(policies) != 1:
        raise SchemaError("Notes first-create receipt tenant policy inventory changed.")
    policy = policies[0]
    if (
        (policy["policyname"], policy["permissive"], policy["roles"], policy["cmd"])
        != ("notes_first_create_owner", "PERMISSIVE", "{public}", "ALL")
        or normalize(policy["qual"]) != normalize(f"{_OWNER} AND {_PARENT}")
        or normalize(policy["with_check"]) != normalize(f"{_OWNER} AND {_PARENT}")
    ):
        raise SchemaError("Notes first-create receipt tenant policy authority changed.")
