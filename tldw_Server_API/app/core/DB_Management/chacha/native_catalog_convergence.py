"""Migration-only qualification of the two deployed chat catalog lineages."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from typing import Any

from .native_fork_schema import NATIVE_CHAT_TABLES, native_fork_schema_statements
from .native_ownership_schema import NATIVE_OWNERSHIP_TABLES, native_ownership_schema_statements
from .native_storage_schema import (
    _compact_sql,
    _require_native_owner_policy,
    native_storage_schema_statements,
    require_native_storage_catalog,
)
from .workspace_chat_startup_schema import workspace_chat_startup_schema_statements

_ERROR = "chat_catalog_convergence_unqualified"
_STARTUP = "workspace_chat_startup_receipts"


# Fingerprints of pg_get_constraintdef for the fixed historical DDL factories.
# PostgreSQL canonicalizes IN checks and nested expressions; counts alone cannot
# distinguish a weakened guard. Names are omitted because deployments may rename
# constraints without changing their meaning.
_PG_CONSTRAINTS = {
    "native_chat_asset_candidates": "835ed9fd2c3a296df16b4e5d62d95a58519a5a8a144c72d101636522157e9bdd",
    "native_chat_asset_claims": "576ac90185a7472b0804b57b14ae19aec0b25dbb346763f2d4c4ded4f722c746",
    "native_chat_asset_references": "54bec0d714c7e811ebceeb0f798ea36def7e9a17fcef2f5fb5096d9477ed238d",
    "native_chat_erased_keys": "75ec855eb9ed0780e24a80056fe4cc756dfc2148ce79e85110b634d3a0210854",
    "native_chat_operations": "7be9a66310de001ae6e0b6b2312bc628ac0b15aa8faf1d687fcc6fb5285d1750",
    "native_chat_owner_lifecycle": "9a572d698e0c47e0d6cd8827de25923b28cada3bd9750a5f374631ccec955d43",
    "native_chat_quota_intents": "bb967b5f471baece8f0f11bad769ae54a1973ecb8d78633b2d6e41e576178d74",
    "workspace_chat_startup_receipts": "98150f79aa5d2aedc9ad27fe0c9addc2c3b60292a14242b7112275d712e78d88",
}
_PG_HISTORICAL_OPERATIONS = "fa9aa23f2551029198e0b0e17aab3b08e17e436bd9416c4ea8fd4c4fa10841a2"


def qualify_chat_catalogs(
    conn: Any,
    *,
    postgres: bool,
    require_storage: bool = False,
    schema: str | None = None,
    require_erasure: bool = False,
    require_settlement: bool = False,
) -> tuple[bool, bool]:
    """Reject partial lineages before any additive DDL; never infer authority from versions."""
    if postgres:
        conn = getattr(conn, "_connection", conn)
        # AuthNZ independently qualifies its quota ledger when both stores use this schema.
        names = {
            row["name"]
            for row in conn.execute(
                "SELECT relname AS name FROM pg_class WHERE relnamespace = COALESCE(%s, current_schema())::regnamespace "
                "AND (relname LIKE 'native_chat_%%' OR relname LIKE 'workspace_chat_startup_%%') "
                "AND relkind IN ('r','v','m','f','p') "
                "AND NOT (relnamespace IN (SELECT oid FROM pg_namespace WHERE nspname = 'public') "
                "AND relname IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations'))",
                (schema,),
            ).fetchall()
        }
        if conn.execute(
            "SELECT 1 FROM pg_class WHERE relnamespace = pg_my_temp_schema() "
            "AND (relname LIKE 'native_chat_%' OR relname LIKE 'workspace_chat_startup_%') LIMIT 1"
        ).fetchone():
            raise ValueError(_ERROR)
    else:
        if (
            conn.execute(
                "SELECT 1 FROM temp.sqlite_master WHERE name LIKE 'native_chat_%' OR name LIKE 'workspace_chat_startup_%' OR tbl_name LIKE 'native_chat_%' OR tbl_name LIKE 'workspace_chat_startup_%' LIMIT 1"
            ).fetchone()
            or conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1
            or conn.execute("PRAGMA ignore_check_constraints").fetchone()[0] != 0
        ):
            raise ValueError(_ERROR)
        names = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM main.sqlite_master WHERE type IN ('table','view') "
                "AND (name LIKE 'native_chat_%' OR name LIKE 'workspace_chat_startup_%')"
            ).fetchall()
        }
    startup = _STARTUP in names
    if not startup:
        raise ValueError(_ERROR)
    native = names - {_STARTUP}
    historical = set(NATIVE_CHAT_TABLES)
    ownership = historical | set(NATIVE_OWNERSHIP_TABLES)
    current = ownership | {"native_chat_transfers"}
    from .native_erasure_schema import NATIVE_ERASURE_TABLES, native_erasure_schema_statements

    erasure = current | set(NATIVE_ERASURE_TABLES)
    if native not in (historical, erasure) or (require_storage and native not in (current, erasure)):
        raise ValueError(_ERROR)
    if require_erasure and native != erasure:
        raise ValueError(_ERROR)
    from .native_settlement_schema import has_native_settlement_catalog, native_settlement_schema_statements

    settled = native == erasure and has_native_settlement_catalog(conn, postgres=postgres, schema=schema)
    if require_settlement and not settled:
        raise ValueError(_ERROR)
    owned = native != historical
    statements = native_fork_schema_statements(postgres=postgres) + (
        "ALTER TABLE native_chat_quota_intents ADD COLUMN quota_owner_json TEXT",
        "ALTER TABLE native_chat_asset_references ADD COLUMN role TEXT "
        "CHECK (role IN ('message_image','document_context','generated_image','reference_image'))",
    )
    if owned:
        statements += native_ownership_schema_statements(postgres=postgres)
    if native in (current, erasure):
        statements += native_storage_schema_statements(postgres=postgres)
    if native == erasure:
        statements += native_erasure_schema_statements(postgres=postgres)
    if settled:
        if postgres and schema is None:
            schema = conn.execute("SELECT current_schema() AS name").fetchone()["name"]
        statements += native_settlement_schema_statements(postgres=postgres, schema=schema)
    if startup:
        statements += workspace_chat_startup_schema_statements(postgres=postgres)
    if postgres:
        _qualify_postgres(conn, statements, owned=owned, startup=startup, erasure=native == erasure, schema=schema, settled=settled)
    else:
        _qualify_sqlite(conn, statements)
    if native in (current, erasure):
        require_native_storage_catalog(conn, postgres=postgres, settled=settled, schema=schema)
    return owned, startup


_SQLITE_CATALOG = (
    "SELECT name, type, sql FROM sqlite_master WHERE name LIKE 'native_chat_%' "
    "OR name LIKE 'workspace_chat_startup_%' OR tbl_name LIKE 'native_chat_%' "
    "OR tbl_name LIKE 'workspace_chat_startup_%' ORDER BY name"
)


@lru_cache(maxsize=8)
def _sqlite_reference(statements: tuple[str, ...]) -> tuple[tuple[str, str, str], ...]:
    """Compare exact fixed DDL, including constraints, indexes and immutable guards."""
    with closing(sqlite3.connect(":memory:")) as reference:
        reference.execute("CREATE TABLE workspaces (id TEXT PRIMARY KEY)")
        reference.execute("CREATE TABLE conversations (id TEXT PRIMARY KEY)")
        reference.execute("CREATE TABLE messages (id TEXT, client_id TEXT, conversation_id TEXT)")
        reference.execute("CREATE TABLE message_images (message_id TEXT, position INTEGER)")
        for statement in statements:
            reference.execute(statement)
        return tuple((name, kind, _compact_sql(ddl or "")) for name, kind, ddl in reference.execute(_SQLITE_CATALOG))


def _qualify_sqlite(conn: Any, statements: tuple[str, ...]) -> None:
    expected = _sqlite_reference(statements)
    actual = tuple(
        (row[0], row[1], _compact_sql(row[2] or ""))
        for row in conn.execute(_SQLITE_CATALOG.replace("sqlite_master", "main.sqlite_master"))
    )
    if actual != expected:
        raise ValueError(_ERROR)


def _qualify_postgres(
    conn: Any,
    statements: tuple[str, ...],
    *,
    owned: bool,
    startup: bool,
    erasure: bool = False,
    schema: str | None = None,
    settled: bool = False,
) -> None:
    """Check fixed relation shapes, validated constraints, index and guard definitions, and forced owner RLS."""
    from .native_erasure_schema import NATIVE_ERASURE_TABLES, _namespace, require_erasure_postgres_catalog

    if conn.execute("SELECT current_setting('session_replication_role') AS role").fetchone()["role"] != "origin":
        raise ValueError(_ERROR)
    tables = {match[1]: statement for statement in statements if (match := re.search(r"CREATE TABLE (\w+)", statement))}
    # Hold the deployed tables against concurrent catalog replacement for the caller's transaction.
    conn.execute("LOCK TABLE " + ", ".join(sorted(tables)) + " IN ACCESS SHARE MODE")
    for table, ddl in tables.items():
        relation = conn.execute(
            "SELECT oid, relkind, relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = to_regclass(%s) AND relnamespace = COALESCE(%s, current_schema())::regnamespace",
            (table, schema),
        ).fetchone()
        if (
            relation is None
            or relation["relkind"] != "r"
            or not relation["relrowsecurity"]
            or not relation["relforcerowsecurity"]
        ):
            raise ValueError(_ERROR)
        columns = [
            (name, kind.lower(), bool(required))
            for name, kind, required in re.findall(r"(?:\(|,)\s*(\w+)\s+(TEXT|INTEGER|BIGINT|BOOLEAN)( NOT NULL)?", ddl)
        ]
        if table == "native_chat_asset_references":
            columns.append(("role", "text", False))
        if table == "native_chat_quota_intents":
            columns.append(("quota_owner_json", "text", False))
        if table == "native_chat_operations" and owned:
            columns.append(("admission_epoch", "integer", False))
            if erasure:
                columns.append(("admission_namespace_id", "text", False))
        if table == "native_chat_owner_lifecycle" and erasure:
            columns.extend((("owner_namespace_id", "text", False), ("writer_protocol_version", "integer", True)))
        # PostgreSQL marks inline PRIMARY KEY columns NOT NULL as well.
        primary = re.search(r"PRIMARY KEY\s*\(([^)]+)\)", ddl)
        keys = {key.strip() for key in primary[1].split(",")} if primary else set()
        keys.update(re.findall(r"(\w+)\s+(?:TEXT|INTEGER|BIGINT|BOOLEAN) PRIMARY KEY", ddl))
        columns = [(name, kind, required or name in keys) for name, kind, required in columns]
        actual = conn.execute(
            "SELECT attname, format_type(atttypid, atttypmod) AS kind, attnotnull FROM pg_attribute "
            "WHERE attrelid = %s AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
            (relation["oid"],),
        ).fetchall()
        if [(row["attname"], row["kind"], row["attnotnull"]) for row in actual] != columns:
            raise ValueError(_ERROR)
        defaults = conn.execute(
            "SELECT a.attname, pg_get_expr(d.adbin, d.adrelid) AS expression FROM pg_attribute a "
            "JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum WHERE a.attrelid = %s",
            (relation["oid"],),
        ).fetchall()
        expected_defaults = {
            name: value.lower()
            for name, value in re.findall(
                r"(\w+)\s+(?:TEXT|INTEGER|BIGINT|BOOLEAN)(?: NOT NULL)? DEFAULT (0|FALSE|CURRENT_TIMESTAMP)", ddl
            )
        }
        if erasure and table == "native_chat_owner_lifecycle":
            expected_defaults["writer_protocol_version"] = "0"
        actual_defaults = {
            row["attname"]: _compact_sql(row["expression"]).lower().replace("::text", "").strip("()")
            for row in defaults
        }
        if actual_defaults != expected_defaults:
            raise ValueError(_ERROR)
        constraints = conn.execute(
            "SELECT c.contype, pg_get_constraintdef(c.oid) AS definition, c.convalidated, c.condeferrable, COALESCE((to_jsonb(c)->>'conenforced')::boolean,true) AS enforced, COALESCE(i.indisvalid AND i.indisready, true) AS index_valid FROM pg_constraint c LEFT JOIN pg_index i ON i.indexrelid = c.conindid WHERE c.conrelid = %s "
            "AND c.contype IN ('p','u','f','c','n')",
            (relation["oid"],),
        ).fetchall()
        if any(
            not row["convalidated"] or not row["enforced"] or row["condeferrable"] or not row["index_valid"]
            for row in constraints
        ):
            raise ValueError(_ERROR)
        if table != "native_chat_transfers" and table not in NATIVE_ERASURE_TABLES:
            expected = (
                _PG_HISTORICAL_OPERATIONS if table == "native_chat_operations" and not owned else _PG_CONSTRAINTS[table]
            )
            # PostgreSQL 18 catalogs NOT NULL as a constraint; its validation
            # and enforcement are checked above. Earlier fingerprints omit it.
            definitions = {_compact_sql(row["definition"]) for row in constraints if row["contype"] != "n"}
            additions = set()
            if erasure and table == "native_chat_owner_lifecycle":
                additions = {
                    _compact_sql("CHECK (" + _namespace("owner_namespace_id", True) + ")"),
                    _compact_sql("CHECK ((writer_protocol_version = ANY (ARRAY[0, 1])))"),
                }
            elif erasure and table == "native_chat_operations":
                additions = {_compact_sql("CHECK (" + _namespace("admission_namespace_id", True) + ")")}
            if table == "native_chat_asset_references":
                additions.add(
                    _compact_sql(
                        "CHECK ((role = ANY (ARRAY['message_image'::text, 'document_context'::text, 'generated_image'::text, 'reference_image'::text])))"
                    )
                )
            if not additions <= definitions:
                raise ValueError(_ERROR)
            canonical = sorted(definitions - additions)
            fingerprint = hashlib.sha256(json.dumps(canonical, separators=(",", ":")).encode()).hexdigest()
            if fingerprint != expected:
                raise ValueError(_ERROR)
        if conn.execute(
            "SELECT 1 FROM pg_trigger WHERE tgrelid = %s AND tgenabled <> 'O' LIMIT 1", (relation["oid"],)
        ).fetchone():
            raise ValueError(_ERROR)
        expected_indexes = {
            match[1]
            for statement in statements
            if (match := re.match(r"CREATE (?:UNIQUE )?INDEX (\w+) ON " + table + r"\(", statement))
        }
        indexes = conn.execute(
            "SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid WHERE i.indrelid=%s "
            "AND NOT EXISTS (SELECT 1 FROM pg_constraint k WHERE k.conindid=i.indexrelid AND k.contype IN ('p','u','x'))",
            (relation["oid"],),
        ).fetchall()
        if {row["relname"] for row in indexes} != expected_indexes:
            raise ValueError(_ERROR)
        expected_triggers = {
            match[1]
            for statement in statements
            if (match := re.match(r"CREATE TRIGGER (\w+).* ON " + table + r"\b", statement))
        }
        triggers = conn.execute(
            "SELECT tgname FROM pg_trigger WHERE tgrelid = %s AND NOT tgisinternal", (relation["oid"],)
        ).fetchall()
        if {row["tgname"] for row in triggers} != expected_triggers:
            raise ValueError(_ERROR)
        if table != _STARTUP:
            _require_native_owner_policy(conn, relation["oid"], table)
        else:
            policy = conn.execute(
                "SELECT polname, polcmd, polpermissive, polroles::text AS roles, pg_get_expr(polqual, polrelid) AS qual, "
                "pg_get_expr(polwithcheck, polrelid) AS check FROM pg_policy WHERE polrelid = %s",
                (relation["oid"],),
            ).fetchall()
            expression = "(owner_user_id = current_setting('app.current_user_id'::text, true))"
            if [dict(row) for row in policy] != [
                {
                    "polname": "workspace_chat_startup_owner",
                    "polcmd": "*",
                    "polpermissive": True,
                    "roles": "{0}",
                    "qual": expression,
                    "check": expression,
                }
            ]:
                raise ValueError(_ERROR)
    schema = schema or conn.execute("SELECT current_schema() AS name").fetchone()["name"]
    for statement in statements:
        match = re.match(r"CREATE (UNIQUE )?INDEX (\w+) ON (\w+)\((.+)\)", statement)
        if match:
            unique, name, table, columns = match.groups()
            row = conn.execute(
                "SELECT i.indisvalid, i.indisready, pg_get_indexdef(i.indexrelid) AS definition FROM pg_index i "
                "WHERE i.indexrelid = to_regclass(%s)",
                (name,),
            ).fetchone()
            if not row or not row["indisvalid"] or not row["indisready"]:
                raise ValueError(_ERROR)
            expected = f"CREATE {unique or ''}INDEX {name} ON {table} USING btree ({columns})"
            if erasure and name in ("native_chat_cleanup_epoch_identity", "native_chat_cleanup_candidate_identity"):
                kind = "epoch_phase" if name == "native_chat_cleanup_epoch_identity" else "candidate_generation"
                expected += f" WHERE (kind = '{kind}'::text)"
            actual = row["definition"].replace(f"{schema}.", "").replace('"position"', "position")
            if _compact_sql(actual) != _compact_sql(expected):
                raise ValueError(_ERROR)
    if erasure:
        require_erasure_postgres_catalog(conn, schema=schema)
    if settled:
        from .native_settlement_schema import require_native_settlement_postgres_triggers

        require_native_settlement_postgres_triggers(conn, schema=schema)


def install_owner_catalog(conn: Any, *, postgres: bool) -> None:
    """Install only on a complete predecessor, verify before the caller publishes its marker."""
    from .native_erasure_schema import NATIVE_ERASURE_TABLES, native_erasure_schema_statements

    if qualify_chat_catalogs(conn, postgres=postgres) != (False, True):
        raise ValueError(_ERROR)
    for statement in (
        *native_ownership_schema_statements(postgres=postgres),
        *native_storage_schema_statements(postgres=postgres),
        *native_erasure_schema_statements(postgres=postgres),
    ):
        conn.execute(statement)
    if postgres:
        predicates = {
            table: "client_id = current_setting('app.current_user_id', true)"
            for table in (*NATIVE_OWNERSHIP_TABLES, "native_chat_transfers", *NATIVE_ERASURE_TABLES)
        }
        predicates["chat_macro_runs"] = "user_id = current_setting('app.current_user_id', true)"
        predicates["chat_macro_run_branches"] = (
            "EXISTS (SELECT 1 FROM chat_macro_runs r WHERE r.run_id = chat_macro_run_branches.run_id "
            "AND r.user_id = current_setting('app.current_user_id', true))"
        )
        for table, predicate in predicates.items():
            conn.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
            conn.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
            conn.execute(f"CREATE POLICY {table}_owner ON {table} USING ({predicate}) WITH CHECK ({predicate})")
    qualify_chat_catalogs(conn, postgres=postgres, require_erasure=True)


def refuse_parallel_ownership_lineage(conn: Any, *, postgres: bool) -> None:
    """Do not apply colliding December migrations to a branch-only ownership graph."""
    if postgres:
        found = conn.execute(
            "SELECT 1 FROM pg_class WHERE relnamespace = current_schema()::regnamespace "
            "AND relname IN ('native_chat_candidate_bindings','native_chat_owned_claims','native_chat_owned_references',"
            "'native_chat_inline_bindings','native_chat_ownership_blockers') LIMIT 1"
        ).fetchone()
    else:
        found = conn.execute(
            "SELECT 1 FROM main.sqlite_master WHERE name IN ('native_chat_candidate_bindings','native_chat_owned_claims',"
            "'native_chat_owned_references','native_chat_inline_bindings','native_chat_ownership_blockers') LIMIT 1"
        ).fetchone()
    if found:
        raise ValueError("native_ownership_lineage_unqualified")
