"""Read-only provider-secret inspection before Docker generates a BYOK key."""

from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from tldw_Server_API.app.core.DB_Management.authnz_sqlite_paths import resolve_sqlite_paths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection

_COUNTS = {
    "user_provider_secrets": "SELECT COUNT(*) FROM user_provider_secrets",
    "org_provider_secrets": "SELECT COUNT(*) FROM org_provider_secrets",
}

_USER_POLICY_EXPRESSION = "(current_setting('app.provider_scope'::text, true) = ('user:'::text || (user_id)::text))"
_ORG_INVENTORY_CLAUSE = "(current_setting('app.provider_scope'::text, true) = 'inventory'::text)"


def _count_sqlite(database_url: str, initialized: bool) -> int:
    """Allow fresh storage, but never mask a failed read or a missing initialized volume."""
    target, uri, filename = resolve_sqlite_paths(database_url)
    if filename == ":memory:":
        return 0
    if not filename:
        raise ValueError("Invalid SQLite target")

    if uri:
        # A decoded delimiter (e.g. %23 with SQLite URI options) can make
        # SQLite open a different file than the wrapper's filesystem path.
        parsed = urlparse(target)
        if parsed.netloc not in ("", "localhost") or unquote(parsed.path) != filename:
            raise ValueError("Ambiguous SQLite URI")

    path = Path(filename)
    try:
        path.stat()
    except FileNotFoundError:
        if initialized or path.is_symlink():
            raise
        return 0

    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as conn:
        configure_sqlite_connection(conn, use_wal=False, synchronous=None, foreign_keys=False)
        conn.execute("BEGIN")
        names = {row[0] for row in conn.execute("SELECT lower(name) FROM sqlite_master")}
        return sum(conn.execute(query).fetchone()[0] for name, query in _COUNTS.items() if name in names)


def _pg_table_rls_state(cur: Any, table_name: str) -> tuple[str | None, str | None, bool]:
    """Return (schema, table, rls_enforced_for_current_role) for a resolved table."""
    cur.execute("SELECT to_regclass(%s)", (table_name,))
    table = cur.fetchone()
    if table is None:
        raise RuntimeError("PostgreSQL inspection returned no row for table lookup")
    if table[0] is None:
        return None, None, False

    cur.execute(
        """
        SELECT n.nspname, c.relname, c.relrowsecurity, c.relforcerowsecurity,
               r.rolsuper, r.rolbypassrls, (c.relowner = r.oid)
        FROM pg_catalog.pg_class AS c
        JOIN pg_catalog.pg_namespace AS n ON n.oid = c.relnamespace
        CROSS JOIN pg_catalog.pg_roles AS r
        WHERE c.oid = to_regclass(%s) AND r.rolname = current_user
        """,
        (table_name,),
    )
    meta = cur.fetchone()
    if meta is None:
        raise RuntimeError("PostgreSQL inspection returned no row for table metadata")
    schema_name, rel_name, rel_rls, rel_force_rls, rol_super, rol_bypass, is_owner = meta
    rls_enforced = (
        bool(rel_rls)
        and not bool(rol_super)
        and not bool(rol_bypass)
        and (bool(rel_force_rls) or not bool(is_owner))
    )
    return str(schema_name), str(rel_name), rls_enforced


def _pg_policy_applies_to_current_user(cur: Any, roles: Any) -> bool:
    if not roles:
        return False
    role_list = list(roles) if not isinstance(roles, str) else [roles]
    if "public" in role_list:
        return True
    for role in role_list:
        cur.execute("SELECT pg_has_role(current_user, %s, 'USAGE')", (role,))
        row = cur.fetchone()
        if row and row[0]:
            return True
    return False


def _pg_fetch_select_policies(cur: Any, schema_name: str, table_name: str) -> list[tuple[Any, ...]]:
    cur.execute(
        """
        SELECT policyname, cmd, permissive, roles, qual
        FROM pg_catalog.pg_policies
        WHERE schemaname = %s AND tablename = %s
        """,
        (schema_name, table_name),
    )
    policies = list(cur.fetchall())
    select_policies = [p for p in policies if p[1] in ("ALL", "SELECT")]
    if any(p[2] != "PERMISSIVE" for p in select_policies):
        raise RuntimeError(f"PostgreSQL {table_name} has restrictive row-level security policies")
    return select_policies


def _is_org_inventory_qual(qual: Any) -> bool:
    if not isinstance(qual, str):
        return False
    normalized = qual.strip()
    return (
        normalized == _ORG_INVENTORY_CLAUSE
        or normalized.startswith(f"({_ORG_INVENTORY_CLAUSE} OR ")
        or normalized.endswith(f" OR {_ORG_INVENTORY_CLAUSE})")
    )


def _pg_fetch_count(cur: Any, query: str) -> int:
    cur.execute(query)
    count = cur.fetchone()
    if count is None:
        raise RuntimeError("PostgreSQL inspection returned no row for payload count")
    return int(count[0])


def _pg_count_org_secrets(cur: Any, schema_name: str, rel_name: str, rls_enforced: bool) -> int:
    if not rls_enforced:
        return _pg_fetch_count(cur, _COUNTS["org_provider_secrets"])

    policies = _pg_fetch_select_policies(cur, schema_name, rel_name)
    has_inventory_policy = any(
        p[0] == "credential_inventory"
        and _is_org_inventory_qual(p[4])
        and _pg_policy_applies_to_current_user(cur, p[3])
        for p in policies
    )
    if not has_inventory_policy:
        raise RuntimeError("PostgreSQL org_provider_secrets lacks canonical credential_inventory policy")

    cur.execute("SELECT set_config('app.provider_scope', %s, true)", ("inventory",))
    try:
        return _pg_fetch_count(cur, _COUNTS["org_provider_secrets"])
    finally:
        cur.execute("SELECT set_config('app.provider_scope', '', true)")


def _pg_verify_user_fk_and_users_visible(cur: Any) -> None:
    _, users_rel, users_rls = _pg_table_rls_state(cur, "users")
    if users_rel is None or users_rls:
        raise RuntimeError("PostgreSQL users table is unavailable or RLS-filtered for BYOK inspection")

    cur.execute(
        """
        SELECT 1
        FROM pg_catalog.pg_constraint AS con
        JOIN pg_catalog.pg_attribute AS src
          ON src.attrelid = con.conrelid AND src.attnum = con.conkey[1]
        JOIN pg_catalog.pg_attribute AS dst
          ON dst.attrelid = con.confrelid AND dst.attnum = con.confkey[1]
        WHERE con.conrelid = to_regclass('user_provider_secrets')
          AND con.confrelid = to_regclass('users')
          AND con.contype = 'f'
          AND con.convalidated
          AND array_length(con.conkey, 1) = 1
          AND array_length(con.confkey, 1) = 1
          AND src.attname = 'user_id'
          AND dst.attname = 'id'
        LIMIT 1
        """
    )
    if cur.fetchone() is None:
        raise RuntimeError("PostgreSQL user_provider_secrets lacks a validated user_id foreign key to users(id)")


def _pg_count_user_secrets(cur: Any, schema_name: str, rel_name: str, rls_enforced: bool) -> int:
    if not rls_enforced:
        return _pg_fetch_count(cur, _COUNTS["user_provider_secrets"])

    policies = _pg_fetch_select_policies(cur, schema_name, rel_name)
    has_user_policy = any(
        p[0] == "credential_scope"
        and p[4] == _USER_POLICY_EXPRESSION
        and _pg_policy_applies_to_current_user(cur, p[3])
        for p in policies
    )
    if not has_user_policy:
        raise RuntimeError("PostgreSQL user_provider_secrets lacks canonical credential_scope policy")

    _pg_verify_user_fk_and_users_visible(cur)

    cur.execute("SELECT id FROM users")
    user_ids = [row[0] for row in cur.fetchall()]
    subtotal = 0
    try:
        for uid in user_ids:
            cur.execute("SELECT set_config('app.provider_scope', %s, true)", (f"user:{uid}",))
            subtotal += _pg_fetch_count(cur, _COUNTS["user_provider_secrets"])
    finally:
        cur.execute("SELECT set_config('app.provider_scope', '', true)")
    return subtotal


def _count_postgres(database_url: str, initialized: bool) -> int:
    """Skip only genuinely absent tables on a newly provisioned PostgreSQL database."""
    import psycopg

    total = 0
    found_tables = 0
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            org_schema, org_rel, org_rls = _pg_table_rls_state(cur, "org_provider_secrets")
            if org_schema is not None and org_rel is not None:
                found_tables += 1
                total += _pg_count_org_secrets(cur, org_schema, org_rel, org_rls)

            user_schema, user_rel, user_rls = _pg_table_rls_state(cur, "user_provider_secrets")
            if user_schema is not None and user_rel is not None:
                found_tables += 1
                total += _pg_count_user_secrets(cur, user_schema, user_rel, user_rls)

            if initialized and total == 0:
                if found_tables == 0:
                    raise RuntimeError("PostgreSQL storage is marked initialized but provider secret tables are absent")
                cur.execute("SELECT to_regclass('users')")
                users_row = cur.fetchone()
                if users_row is None or users_row[0] is None:
                    raise RuntimeError("PostgreSQL storage is marked initialized but users table is absent")
    return total


def count_existing_payloads(database_url: str, auth_mode: str, backend: str, initialized: bool) -> int:
    """Mirror production AuthNZ backend selection, including single-user SQLite fallback."""
    database_url = database_url.strip()
    scheme = urlparse(database_url).scheme.lower()
    if scheme.startswith("postgres") and (
        auth_mode == "multi_user" or backend.strip().lower() in {"postgres", "postgresql"}
    ):
        return _count_postgres(database_url, initialized)
    if auth_mode == "single_user" and scheme and not scheme.startswith(("sqlite", "file")):
        database_url = "sqlite:///./Databases/users.db"
    return _count_sqlite(database_url, initialized)


if __name__ == "__main__":
    print(count_existing_payloads(sys.stdin.read(), sys.argv[1], sys.argv[2], sys.argv[3] == "1"))
