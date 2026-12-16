"""Reconcile account lookup indexes without replacing custom operator definitions."""

from __future__ import annotations

import sqlite3
from typing import Any

from tldw_Server_API.app.core.exceptions import SchemaReadinessError

# Only these historical secondary names are candidates for removal. Older
# password reset tables used token rather than the current token_hash.
_SQLITE_CANDIDATES = (
    ("users", "username", "idx_users_username"),
    ("users", "email", "idx_users_email"),
    ("users", "uuid", "idx_users_uuid"),
    ("api_keys", "key_hash", "idx_api_keys_key_hash"),
    ("password_reset_tokens", "token_hash", "idx_reset_tokens_hash"),
    ("password_reset_tokens", "token", "idx_password_reset_tokens_token"),
    ("email_verification_tokens", "token", "idx_email_verification_tokens_token"),
)
_LOOKUPS = ("username", "email")

# Every fresh schema declares UNIQUE(uuid). Only a legacy ALTER TABLE path
# without that constraint needs its own unique secondary index.
SQLITE_UUID_CONSTRAINT = """
    SELECT 1 FROM pragma_index_list('users') AS i
    JOIN pragma_index_info(i.name) AS k
    WHERE i.origin = 'u' AND i.partial = 0
    GROUP BY i.name HAVING count(*) = 1 AND min(k.name) = 'uuid'
"""


def migrate_sqlite_account_indexes(conn: sqlite3.Connection) -> None:
    """Remove single-column duplicates only when a matching UNIQUE constraint survives."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
    for column in _LOOKUPS:
        if column not in columns:
            continue
        name = f"idx_users_{column}_lower"
        expected = f"CREATE INDEX {name} ON users(LOWER({column}))"
        index = conn.execute("SELECT sql FROM sqlite_master WHERE name=? COLLATE NOCASE", (name,)).fetchone()
        if index is None:
            conn.execute(expected)
        elif "".join(index[0].lower().split()) != "".join(expected.lower().split()):
            raise SchemaReadinessError(f"Incompatible account index definition: {name}")
    for table, column, name in _SQLITE_CANDIDATES:
        duplicate = conn.execute(
            """
            SELECT 1 FROM pragma_index_list(?) AS i
            JOIN pragma_index_xinfo(i.name) AS k ON k.key = 1
            WHERE i.partial = 0 AND (SELECT count(*) FROM pragma_index_info(i.name)) = 1
                AND (i.origin = 'u' OR
                (i.origin = 'c' AND i.name = ? AND (i."unique" = 0 OR i.name = 'idx_users_uuid')))
            GROUP BY k.name, k.coll, k.desc
            HAVING k.name = ? AND count(DISTINCT i.origin) = 2
            """,
            (table, name, column),
        ).fetchone()
        if duplicate:
            conn.execute(f'DROP INDEX main."{name}"')


def rollback_sqlite_account_indexes(conn: sqlite3.Connection) -> None:
    """Remove only the new expression indexes. Existing constraints still serve exact lookups."""
    for column in _LOOKUPS:
        name = f"idx_users_{column}_lower"
        expected = f"CREATE INDEX {name} ON users(LOWER({column}))"
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND sql=?", (expected,)).fetchone():
            conn.execute(f'DROP INDEX main."{name}"')


# Check all key properties, including collation, sort direction and operator
# class. A partial, covering, invalid or differently configured index stays.
_POSTGRES_DUPLICATE = """
    SELECT EXISTS (
        SELECT 1 FROM pg_index i
        JOIN pg_class idx ON idx.oid = i.indexrelid
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0]
        JOIN pg_constraint c ON c.conrelid = i.indrelid AND c.contype = 'u' AND c.convalidated
        JOIN pg_index u ON u.indexrelid = c.conindid
        JOIN pg_class backing ON backing.oid = u.indexrelid
        WHERE i.indrelid = 'public.users'::regclass AND i.indexrelid = to_regclass($1)
          AND a.attname = $2 AND i.indnatts = 1 AND i.indnkeyatts = 1
          AND NOT i.indisunique AND NOT i.indisclustered AND NOT i.indisreplident
          AND i.indisvalid AND i.indisready AND i.indislive
          AND u.indisunique AND u.indisvalid AND u.indisready AND u.indislive
          AND i.indpred IS NULL AND u.indpred IS NULL AND i.indexprs IS NULL
          AND i.indkey = u.indkey AND i.indoption = u.indoption
          AND i.indclass = u.indclass AND i.indcollation = u.indcollation
          AND idx.relam = backing.relam AND idx.reltablespace = backing.reltablespace
          AND idx.reloptions IS NULL AND idx.relkind = 'i'
    )
"""

_POSTGRES_LOOKUP = """
    SELECT CASE WHEN to_regclass($1) IS NULL THEN NULL ELSE EXISTS (
        SELECT 1 FROM pg_index i
        JOIN pg_class idx ON idx.oid = i.indexrelid
        JOIN pg_am am ON am.oid = idx.relam
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attname = $2
        JOIN pg_opclass op ON op.oid = i.indclass[0]
        WHERE i.indexrelid = to_regclass($1) AND i.indrelid = 'public.users'::regclass
          AND am.amname = 'btree' AND i.indisvalid AND i.indisready AND i.indislive
          AND i.indpred IS NULL AND i.indnkeyatts = 1 AND i.indcollation[0] = a.attcollation
          AND op.opcdefault AND pg_get_expr(i.indexprs, i.indrelid) IN ($3, $4)
    ) END
"""


async def ensure_postgres_account_indexes(conn: Any) -> None:
    """Reconcile under the existing owner migration lock, avoiding DDL on steady-state starts."""
    for column in _LOOKUPS:
        name = f"idx_users_{column}_lower"
        matches = await conn.fetchval(
            _POSTGRES_LOOKUP, f"public.{name}", column, f"lower({column})", f"lower(({column})::text)"
        )
        if matches is False:
            raise SchemaReadinessError(f"Incompatible account index definition: {name}")
        if matches is None:
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON public.users(LOWER({column}))")
    for column in (*_LOOKUPS, "uuid"):
        index = f"public.idx_users_{column}"
        if await conn.fetchval(_POSTGRES_DUPLICATE, index, column) is True:
            from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _execute_account_index_drop

            await _execute_account_index_drop(conn, f"DROP INDEX {index}")
