"""Briefly see rows that PostgreSQL row-level security hides from the current user."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError, SchemaError
from tldw_Server_API.app.core.DB_Management.media_db.schema.features.postgres_rls import postgres_policy_sets
from tldw_Server_API.app.core.DB_Management.media_db.schema.postgres_runtime_validation import (
    canonical_policy_expression,
)


@contextmanager
def hidden_rows_visible(db: Any, conn: Any) -> Iterator[None]:
    """Widen row visibility for statements the caller has already authorized.

    Media children follow their Media's row-level security, so another owner's row,
    or a child of media deleted earlier in this transaction, looks absent rather
    than forbidden. Use this only around fixed statements bound to ids or an owner
    the caller has proved. The setting is transaction-local, so commit or rollback
    also ends it. SQLite has no row-level security and is left alone.
    """
    if db.backend_type != BackendType.POSTGRESQL:
        yield
        return
    row = db._fetchone_with_connection(conn, "SELECT current_setting('app.is_admin', true) AS is_admin")
    previous = (row["is_admin"] if row else None) or "0"
    set_scope = "SELECT set_config('app.is_admin', ?, true)"
    db._execute_with_connection(conn, set_scope, ("1",))
    try:
        yield
    except BaseException:
        # After a failed statement only a rollback can follow, and it restores the scope.
        with suppress(DatabaseError):
            db._execute_with_connection(conn, set_scope, (previous,))
        raise
    db._execute_with_connection(conn, set_scope, (previous,))


def policies_are_canonical(db: Any, conn: Any, tables: tuple[str, ...]) -> bool:
    """Whether the tables carry exactly this package's policies, so an admin scope sees every row.

    Pass fixed lower-case names from ``postgres_policy_sets``. The empty reads take
    relation locks that keep the policies unchanged until the transaction ends.
    """
    expected = postgres_policy_sets(db.backend)
    for table in tables:
        db._execute_with_connection(conn, f"SELECT 1 FROM {table} LIMIT 0")  # nosec B608
        rows = db._fetchall_with_connection(
            conn,
            "SELECT policyname, permissive, roles::text AS roles, cmd, qual FROM pg_policies "
            "WHERE schemaname = current_schema() AND tablename = ?",
            (table,),
        )
        try:
            actual = {
                (row["policyname"], row["permissive"], row["roles"], row["cmd"])
                + (canonical_policy_expression(row["qual"], table),)
                for row in rows
                if row["qual"]
            }
        except SchemaError:
            return False
        if len(rows) != len(expected[table]) or actual != {
            (policy.name, "PERMISSIVE", "{public}", policy.command, canonical_policy_expression(policy.using, table))
            for policy in expected[table]
        }:
            return False
    return True
