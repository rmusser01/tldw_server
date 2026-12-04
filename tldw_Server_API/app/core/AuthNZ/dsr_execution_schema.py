"""Additive DSR receipt catalog with fresh same-transaction readiness checks."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from typing import Any

from .dsr_execution_types import DsrExecutionError
from .native_storage_schema import (
    chat_pool_namespace_statements,
    ensure_chat_pool_namespace_sqlite,
    native_storage_schema_statements,
)
from .repos._dual_backend import fetch_all

_TABLE = "dsr_execution_receipts"
_ERROR = "dsr_execution_catalog_unavailable"


def dsr_execution_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Permanent v1 authority survives user SET NULL and forbids replacement/deletion."""
    table = "public.dsr_execution_receipts" if postgres else _TABLE
    parent = "public.data_subject_requests" if postgres else "data_subject_requests"
    integer = "BIGINT" if postgres else "INTEGER"
    exact = "" if postgres else "typeof(revision)='integer' AND "
    version = "" if postgres else "typeof(version)='integer' AND "
    statements: tuple[str, ...] = (
        f"""CREATE TABLE IF NOT EXISTS {table} (
            request_id {integer} NOT NULL CONSTRAINT dsr_execution_receipts_pkey PRIMARY KEY,
            execution_id TEXT NOT NULL CONSTRAINT dsr_execution_receipts_execution_id_key UNIQUE,
            version INTEGER NOT NULL CONSTRAINT dsr_execution_receipts_version_check CHECK ({version}version=1),
            subject_json TEXT NOT NULL CONSTRAINT dsr_execution_receipts_subject_check CHECK (length(subject_json)>0 AND length(subject_json)<=8192),
            categories_json TEXT NOT NULL CONSTRAINT dsr_execution_receipts_categories_check CHECK (length(categories_json)>0 AND length(categories_json)<=8192),
            revision {integer} NOT NULL CONSTRAINT dsr_execution_receipts_revision_check CHECK ({exact}revision>=0),
            state TEXT NOT NULL CONSTRAINT dsr_execution_receipts_state_check CHECK (state IN ('recorded','executing','failed','completed')),
            outcomes_json TEXT NOT NULL CONSTRAINT dsr_execution_receipts_outcomes_check CHECK (length(outcomes_json)>0 AND length(outcomes_json)<=8192),
            CONSTRAINT dsr_execution_receipts_request_fkey FOREIGN KEY (request_id) REFERENCES {parent}(id)
        )""",
        f"CREATE INDEX IF NOT EXISTS dsr_execution_receipts_recovery ON {table}(state,request_id)",
    )
    comparator = "IS DISTINCT FROM" if postgres else "IS NOT"
    condition = " OR ".join(
        f"NEW.{key} {comparator} OLD.{key}"
        for key in (
            "request_id",
            "execution_id",
            "version",
            "subject_json",
            "categories_json",
        )
    )
    condition += " OR NEW.revision!=OLD.revision+1 OR OLD.state='completed'"
    guards: tuple[tuple[str, str, str], ...] = (
        ("update", "UPDATE", condition),
        ("delete", "DELETE", "TRUE" if postgres else "1"),
    )
    if not postgres:
        guards += (
            (
                "insert_conflict",
                "INSERT",
                "EXISTS (SELECT 1 FROM dsr_execution_receipts WHERE request_id=NEW.request_id OR execution_id=NEW.execution_id)",
            ),
        )
    for suffix, event, check in guards:
        name = f"dsr_execution_receipts_{suffix}_guard"
        if postgres:
            statements += (
                f"""CREATE OR REPLACE FUNCTION public.{name}() RETURNS TRIGGER AS $$
                BEGIN IF {check} THEN RAISE EXCEPTION 'dsr_execution_immutable'; END IF;
                RETURN NEW; END; $$ LANGUAGE plpgsql""",
                f"DROP TRIGGER IF EXISTS {name} ON {table}",
                f"CREATE TRIGGER {name} BEFORE {event} ON {table} FOR EACH ROW EXECUTE FUNCTION public.{name}()",
            )
        else:
            statements += (
                f"""CREATE TRIGGER IF NOT EXISTS {name} BEFORE {event} ON {table}
                WHEN {check} BEGIN SELECT RAISE(ABORT,'dsr_execution_immutable'); END""",
            )
    if postgres:
        statements += (f"REVOKE ALL ON TABLE {table} FROM PUBLIC",)
    return statements


def ensure_dsr_execution_schema_sqlite(conn: sqlite3.Connection) -> None:
    """Install the receipt and namespace without committing the migration transaction."""
    ensure_chat_pool_namespace_sqlite(conn)
    for statement in dsr_execution_schema_statements(postgres=False):
        conn.execute(statement)


# ARRAY[...] in PostgreSQL canonical constraints is an expression, not a
# bracket-quoted identifier. Ambiguous separated brackets retain their bytes.
_SQL_QUOTED = re.compile(
    r"[eE]'(?:\\.|''|[^'\\])*'|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`"
    r"|(?<![A-Za-z_0-9$])\[(?:]]|[^]])*]"
    r"|(\$[A-Za-z_][A-Za-z_0-9]*\$|\$\$)[\s\S]*?\1"
)


def _compact_sql(sql: str) -> str:
    """Ignore fixed-catalog layout while retaining literal/identifier bytes and case.

    This compares known DDL, not arbitrary SQL equivalence. Preserve doubled
    quotes, PostgreSQL escape/dollar strings and SQLite quoted identifiers;
    an unmatched quote fails closed by retaining the original definition.
    """
    pieces: list[str] = []
    start = 0
    for quoted in _SQL_QUOTED.finditer(sql):
        layout = sql[start : quoted.start()]
        if any(quote in layout for quote in "'\"`"):
            return sql
        pieces.extend(("".join(layout.split()), quoted[0]))
        start = quoted.end()
    layout = sql[start:]
    if any(quote in layout for quote in "'\"`"):
        return sql
    pieces.append("".join(layout.split()))
    return "".join(pieces)


def _compact(sql: str) -> str:
    return _compact_sql(sql).rstrip(";")


@lru_cache(maxsize=1)
def _sqlite_reference() -> dict[str, tuple[str, str]]:
    """Fixed factory catalog, never a cached decision about the deployed database."""
    with closing(sqlite3.connect(":memory:")) as ref:
        for name in ("users", "teams", "organizations", "data_subject_requests"):
            ref.execute(f"CREATE TABLE {name}(id INTEGER PRIMARY KEY)")  # nosec B608 # fixed identifiers
        for statement in native_storage_schema_statements(postgres=False):
            ref.execute(statement)
        ensure_dsr_execution_schema_sqlite(ref)
        rows = ref.execute(
            "SELECT name,type,sql FROM sqlite_master WHERE tbl_name IN ('native_storage_pools','dsr_execution_receipts') AND sql IS NOT NULL"
        ).fetchall()
        return {name: (kind, _compact(sql)) for name, kind, sql in rows}


_SQLITE_QUERIES = {
    "foreign_keys": ("PRAGMA foreign_keys", ("foreign_keys",)),
    "ignore_check_constraints": ("PRAGMA ignore_check_constraints", ("ignore_check_constraints",)),
    "shadows": (
        """SELECT name FROM temp.sqlite_master WHERE name IN
        ('native_storage_pools','dsr_execution_receipts','data_subject_requests','users','teams','organizations')
        OR tbl_name IN ('native_storage_pools','dsr_execution_receipts','data_subject_requests','users','teams','organizations')
        LIMIT 1""",
        ("name",),
    ),
    "objects": (
        """SELECT name,type,sql,tbl_name FROM main.sqlite_master
        WHERE tbl_name IN ('native_storage_pools','dsr_execution_receipts') AND sql IS NOT NULL""",
        ("name", "type", "sql", "tbl_name"),
    ),
}


def _validate_sqlite_catalog(data: dict[str, list[dict[str, Any]]], *, receipt: bool, migration: bool = False) -> None:
    """Compare the actual DDL and connection protections with the frozen schema."""
    if (
        (not migration and data["foreign_keys"] != [{"foreign_keys": 1}])
        or data["ignore_check_constraints"] != [{"ignore_check_constraints": 0}]
        or data["shadows"]
    ):
        raise DsrExecutionError(_ERROR)
    rows = data["objects"]
    actual = {
        row["name"]: (row["type"], _compact(row["sql"]))
        for row in rows
        if receipt or row["tbl_name"] == "native_storage_pools"
    }
    expected = {
        name: value
        for name, value in _sqlite_reference().items()
        if receipt or not name.startswith("dsr_execution_receipts")
    }
    if actual != expected:
        raise DsrExecutionError(_ERROR)


def verify_sqlite_migration_catalog(conn: sqlite3.Connection) -> None:
    """Validate in migration 112's transaction, where the runner owns foreign-key mode."""
    data = {
        key: [dict(zip(columns, row)) for row in conn.execute(sql)] for key, (sql, columns) in _SQLITE_QUERIES.items()
    }
    _validate_sqlite_catalog(data, receipt=True, migration=True)


async def _require_sqlite_catalog(conn: Any, *, receipt: bool) -> None:
    data = {key: await fetch_all(conn, False, sql, (), columns) for key, (sql, columns) in _SQLITE_QUERIES.items()}
    _validate_sqlite_catalog(data, receipt=receipt)


_PG_RECEIPT_CONSTRAINTS = {
    "dsr_execution_receipts_pkey": "PRIMARY KEY (request_id)",
    "dsr_execution_receipts_execution_id_key": "UNIQUE (execution_id)",
    "dsr_execution_receipts_request_fkey": "FOREIGN KEY (request_id) REFERENCES data_subject_requests(id)",
    "dsr_execution_receipts_version_check": "CHECK ((version = 1))",
    "dsr_execution_receipts_revision_check": "CHECK ((revision >= 0))",
    "dsr_execution_receipts_subject_check": "CHECK (((length(subject_json) > 0) AND (length(subject_json) <= 8192)))",
    "dsr_execution_receipts_categories_check": "CHECK (((length(categories_json) > 0) AND (length(categories_json) <= 8192)))",
    "dsr_execution_receipts_outcomes_check": "CHECK (((length(outcomes_json) > 0) AND (length(outcomes_json) <= 8192)))",
    "dsr_execution_receipts_state_check": "CHECK ((state = ANY (ARRAY['recorded'::text, 'executing'::text, 'failed'::text, 'completed'::text])))",
}


_PG_POOL_CONSTRAINTS = {
    "native_storage_chat_namespace_check": "CHECK (((chat_owner_namespace_id IS NULL) OR ((kind = 'user'::text) AND (chat_owner_namespace_id ~ '^[0-9a-f]{32}$'::text))))",
    "native_storage_pools_check": "CHECK ((((kind = 'user'::text) AND (team_id IS NULL) AND (org_id IS NULL)) OR ((kind = 'team'::text) AND (user_id IS NULL) AND (org_id IS NULL)) OR ((kind = 'org'::text) AND (user_id IS NULL) AND (team_id IS NULL))))",
    "native_storage_pools_check1": "CHECK ((((user_id IS NULL) OR (user_id = original_entity_id)) AND ((team_id IS NULL) OR (team_id = original_entity_id)) AND ((org_id IS NULL) OR (org_id = original_entity_id))))",
    "native_storage_pools_check2": "CHECK (((retired_at IS NULL) OR ((user_id IS NULL) AND (team_id IS NULL) AND (org_id IS NULL))))",
    "native_storage_pools_kind_check": "CHECK ((kind = ANY (ARRAY['user'::text, 'team'::text, 'org'::text])))",
    "native_storage_pools_org_id_fkey": "FOREIGN KEY (org_id) REFERENCES organizations(id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED",
    "native_storage_pools_original_entity_id_check": "CHECK ((original_entity_id >= 1))",
    "native_storage_pools_pkey": "PRIMARY KEY (pool_id)",
    "native_storage_pools_pool_id_check": "CHECK ((length(pool_id) > 0))",
    "native_storage_pools_team_id_fkey": "FOREIGN KEY (team_id) REFERENCES teams(id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED",
    "native_storage_pools_user_id_fkey": "FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED",
}


_PG_SHADOW_SQL = "SELECT 1 FROM unnest(ARRAY['native_storage_pools','dsr_execution_receipts','data_subject_requests','users','teams','organizations']) AS objects(name) WHERE to_regclass(name) IS DISTINCT FROM to_regclass('public.' || name) OR EXISTS (SELECT 1 FROM pg_class WHERE relnamespace=pg_my_temp_schema() AND relname=name) LIMIT 1"
_PG_TABLE_QUERIES = {
    "relation": "SELECT oid,relkind::text AS relkind FROM pg_class WHERE oid=to_regclass($1)",
    "columns": "SELECT attname,format_type(atttypid,atttypmod) AS kind,attnotnull FROM pg_attribute WHERE attrelid=to_regclass($1) AND attnum>0 AND NOT attisdropped ORDER BY attnum",
    "constraints": "SELECT c.conname,c.contype::text AS contype,pg_get_constraintdef(c.oid) AS definition,c.convalidated,COALESCE((to_jsonb(c)->>'conenforced')::boolean,true) AS enforced,c.condeferrable,c.condeferred,COALESCE(i.indisvalid AND i.indisready,true) AS index_valid FROM pg_constraint c LEFT JOIN pg_index i ON i.indexrelid=c.conindid WHERE c.conrelid=to_regclass($1) AND c.contype IN ('p','u','f','c','n')",
    "triggers": "SELECT t.tgname,t.tgenabled::text AS tgenabled,t.tgtype,t.tgqual IS NULL AS unconditional,t.tgattr::text AS update_columns,p.proname,n.nspname,p.prosrc,p.prosecdef,p.proconfig FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid JOIN pg_namespace n ON n.oid=p.pronamespace WHERE t.tgrelid=to_regclass($1) AND NOT t.tgisinternal",
    "indexes": "SELECT c.relname AS name,i.indisvalid,i.indisready,pg_get_indexdef(i.indexrelid) AS definition FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid WHERE i.indrelid=to_regclass($1)",
}


def _validate_pg_table(table: str, data: dict[str, Any]) -> None:
    """Apply the same catalog contract to rows from asyncpg and the sync backend."""
    if len(data["relation"]) != 1 or data["relation"][0]["relkind"] != "r":
        raise DsrExecutionError(_ERROR)
    columns, constraints, actual_triggers = data["columns"], data["constraints"], data["triggers"]
    indexes = {row["name"]: row for row in data["indexes"]}
    statements = native_storage_schema_statements(postgres=True) + chat_pool_namespace_statements(postgres=True)
    if table == _TABLE:
        statements += dsr_execution_schema_statements(postgres=True)
    if table == _TABLE:
        expected_columns = [
            (key, kind, True)
            for key, kind in (
                ("request_id", "bigint"),
                ("execution_id", "text"),
                ("version", "integer"),
                ("subject_json", "text"),
                ("categories_json", "text"),
                ("revision", "bigint"),
                ("state", "text"),
                ("outcomes_json", "text"),
            )
        ]
        if [(row["attname"], row["kind"], row["attnotnull"]) for row in columns] != expected_columns:
            raise DsrExecutionError(_ERROR)
        if {row["conname"]: _compact(row["definition"]) for row in constraints if row["contype"] != "n"} != {
            key: _compact(value) for key, value in _PG_RECEIPT_CONSTRAINTS.items()
        } or any(
            not row["convalidated"] or not row["enforced"] or row["condeferrable"] or not row["index_valid"]
            for row in constraints
        ):
            raise DsrExecutionError(_ERROR)
    else:
        expected_columns = [
            ("pool_id", "text", True),
            ("kind", "text", True),
            ("original_entity_id", "bigint", True),
            ("user_id", "bigint", False),
            ("team_id", "bigint", False),
            ("org_id", "bigint", False),
            ("retired_at", "text", False),
            ("chat_owner_namespace_id", "text", False),
        ]
        if [(row["attname"], row["kind"], row["attnotnull"]) for row in columns] != expected_columns:
            raise DsrExecutionError(_ERROR)
        if {row["conname"]: _compact(row["definition"]) for row in constraints if row["contype"] != "n"} != {
            key: _compact(value) for key, value in _PG_POOL_CONSTRAINTS.items()
        } or any(
            not row["convalidated"]
            or not row["enforced"]
            or not row["index_valid"]
            or row["condeferrable"] != (row["contype"] == "f")
            or row["condeferred"] != (row["contype"] == "f")
            for row in constraints
        ):
            raise DsrExecutionError(_ERROR)
    trigger_statements = [s for s in statements if s.startswith("CREATE TRIGGER ") and f" ON public.{table} " in s]
    expected_triggers = {
        s.split()[2]: (s.split()[4], s.split("EXECUTE FUNCTION ")[1].rstrip("()")) for s in trigger_statements
    }
    if {row["tgname"] for row in actual_triggers} != set(expected_triggers):
        raise DsrExecutionError(_ERROR)
    for row in actual_triggers:
        event, function = expected_triggers[row["tgname"]]
        factory = next(s for s in statements if s.startswith(f"CREATE OR REPLACE FUNCTION {function}()"))
        source = factory.split("$$")[1]
        if (
            row["tgenabled"] != "O"
            or not row["unconditional"]
            or row["update_columns"] != ""
            or row["tgtype"] != {"INSERT": 7, "UPDATE": 19, "DELETE": 11}[event]
            or row["nspname"] != "public"
            or row["proname"] != function.split(".")[1]
            or row["prosecdef"]
            or row["proconfig"] is not None
            or _compact(row["prosrc"]) != _compact(source)
        ):
            raise DsrExecutionError(_ERROR)
    index_names = (
        (
            "native_storage_chat_namespace",
            "native_storage_live_user",
            "native_storage_live_team",
            "native_storage_live_org",
        )
        if table == "native_storage_pools"
        else ("dsr_execution_receipts_recovery",)
    )
    for name in index_names:
        index = indexes.get(name)
        if table == "native_storage_pools":
            column = {
                "native_storage_chat_namespace": "chat_owner_namespace_id",
                "native_storage_live_user": "user_id",
                "native_storage_live_team": "team_id",
                "native_storage_live_org": "org_id",
            }[name]
            expected = f"CREATE UNIQUE INDEX {name} ON public.native_storage_pools USING btree ({column}) WHERE ({column} IS NOT NULL)"
        else:
            expected = "CREATE INDEX dsr_execution_receipts_recovery ON public.dsr_execution_receipts USING btree (state, request_id)"
        if (
            not index
            or not index["indisvalid"]
            or not index["indisready"]
            or _compact(index["definition"]) != _compact(expected)
        ):
            raise DsrExecutionError(_ERROR)


async def _require_pg_catalog(conn: Any, *, receipt: bool) -> None:
    if await conn.fetchval(_PG_SHADOW_SQL):
        raise DsrExecutionError(_ERROR)
    for table in ("native_storage_pools", _TABLE) if receipt else ("native_storage_pools",):
        data = {key: await conn.fetch(sql, "public." + table) for key, sql in _PG_TABLE_QUERIES.items()}
        _validate_pg_table(table, data)


def require_chat_pool_catalog_sync(executor: Any, conn: Any, *, postgres: bool) -> None:
    """Require permanent pool authority on the caller's synchronous account transaction."""
    if postgres:
        if executor.execute(_PG_SHADOW_SQL, (), connection=conn).rows:
            raise DsrExecutionError(_ERROR)
        data = {
            key: executor.execute(sql.replace("$1", "%s"), ("public.native_storage_pools",), connection=conn).rows
            for key, sql in _PG_TABLE_QUERIES.items()
        }
        _validate_pg_table("native_storage_pools", data)
        return
    sqlite_data = {key: executor.execute(sql, (), connection=conn).rows for key, (sql, _) in _SQLITE_QUERIES.items()}
    _validate_sqlite_catalog(sqlite_data, receipt=False)


async def require_chat_pool_catalog(conn: Any, *, postgres: bool) -> None:
    """Qualify actual permanent namespace metadata and guards before trusting a pool."""
    if postgres:
        await _require_pg_catalog(conn, receipt=False)
    else:
        await _require_sqlite_catalog(conn, receipt=False)


async def require_execution_catalog(conn: Any, *, postgres: bool) -> None:
    """No migration marker or best-effort bootstrap boolean grants execution authority."""
    if postgres:
        await _require_pg_catalog(conn, receipt=True)
    else:
        await _require_sqlite_catalog(conn, receipt=True)
