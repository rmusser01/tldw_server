"""Additive terminal identities for the existing AuthNZ native quota ledger."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import lru_cache
from typing import Any

from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import _check_matches
from tldw_Server_API.app.core.exceptions import PGNativeQuotaGrantsError, SchemaReadinessError

from .dsr_execution_schema import _compact

_RESERVATIONS = "native_chat_quota_reservations"
_ERASED = "native_chat_quota_erased_reservations"
_ERROR = "native_quota_erasure_catalog_unqualified"
_POST_INSERT = "native_quota_original_after_insert"
_PG_JSON_OBJECT = "jsonb_typeof({}::jsonb)='object'"
_RECEIPT_VERSION = "receipt_version='native-erased-v1'"
QUOTA_ERASURE_INSTALL_LOCK = "LOCK TABLE public.native_chat_quota_reservations IN ACCESS EXCLUSIVE MODE"
_SQLITE_CATALOG = """SELECT name,type,sql FROM main.sqlite_master WHERE
    (name IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations')
     OR tbl_name IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations')) AND sql IS NOT NULL"""
_SQLITE_SHADOW = """SELECT 1 FROM sqlite_temp_master WHERE
    name COLLATE NOCASE IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations')
    OR tbl_name COLLATE NOCASE IN ('native_chat_quota_reservations','native_chat_quota_erased_reservations')"""
_PG_SHADOW = """SELECT 1 FROM unnest(ARRAY['native_chat_quota_reservations','native_chat_quota_erased_reservations']) AS q(name)
    WHERE to_regclass(name) IS DISTINCT FROM to_regclass('public.' || name)
       OR EXISTS (SELECT 1 FROM pg_class WHERE relnamespace=pg_my_temp_schema() AND relname=name)"""
_PG_PRESENT = """SELECT to_regclass('public.native_chat_quota_erased_reservations') IS NOT NULL
    OR EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid=to_regclass('public.native_chat_quota_reservations')
               AND attname='original_quota_json' AND NOT attisdropped)"""
_PG_RELATIONS = """SELECT count(*)=2 FROM pg_class c
    WHERE c.oid IN (to_regclass('public.native_chat_quota_reservations'),
                    to_regclass('public.native_chat_quota_erased_reservations'))
      AND c.relkind='r' AND c.relpersistence='p' AND NOT c.relrowsecurity AND NOT c.relforcerowsecurity
      AND NOT EXISTS (SELECT 1 FROM pg_inherits WHERE inhrelid=c.oid OR inhparent=c.oid)"""
_PG_COLUMNS = """SELECT c.relname,a.attname,format_type(a.atttypid,a.atttypmod) AS data_type,a.attnotnull,
                         NOT a.atthasdef AND a.attidentity='' AND a.attgenerated=''
                         AND a.attcollation=t.typcollation AS plain
    FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid JOIN pg_type t ON t.oid=a.atttypid
    WHERE a.attnum>0 AND NOT a.attisdropped AND (
      c.oid=to_regclass('public.native_chat_quota_erased_reservations')
      OR (c.oid=to_regclass('public.native_chat_quota_reservations') AND a.attname='original_quota_json')
    )"""
_PG_CONSTRAINTS = """SELECT relation.relname AS relation,c.contype::text AS kind,
        c.convalidated AND NOT c.condeferrable AND NOT c.condeferred AS ready,
        pg_get_expr(c.conbin,c.conrelid) AS expression,pg_get_constraintdef(c.oid) AS definition,
        i.indisunique AND i.indisvalid AND i.indisready AND i.indislive AND i.indimmediate AS index_ready
    FROM pg_constraint c JOIN pg_class relation ON relation.oid=c.conrelid
    LEFT JOIN pg_index i ON i.indexrelid=c.conindid
    WHERE (c.conrelid=to_regclass('public.native_chat_quota_erased_reservations') AND c.contype IN ('c','p'))
       OR (c.conrelid=to_regclass('public.native_chat_quota_reservations') AND c.contype='c'
           AND (SELECT attnum FROM pg_attribute WHERE attrelid=c.conrelid
                AND attname='original_quota_json' AND NOT attisdropped)=ANY(c.conkey))"""
_PG_GRANTS = """SELECT has_table_privilege(current_user, 'public.native_chat_quota_erased_reservations', 'SELECT')
    AND has_table_privilege(current_user, 'public.native_chat_quota_erased_reservations', 'INSERT')"""


def _guards(postgres: bool) -> dict[str, tuple[str, str, tuple[tuple[str, str], ...]]]:
    ledger = f"public.{_RESERVATIONS}" if postgres else _RESERVATIONS
    erased = f"public.{_ERASED}" if postgres else _ERASED
    different = "IS DISTINCT FROM" if postgres else "IS NOT"
    identity_fields = (
        "user_id", "user_uuid", "owner_key", "candidate_key", "scope_type", "workspace_id", "org_id", "team_id",
        "size_bytes", "original_quota_json",
    )
    if not postgres:
        identity_fields += ("rowid",)
    changed = " OR ".join(f"NEW.{field} {different} OLD.{field}" for field in identity_fields)
    erased_key = f"EXISTS (SELECT 1 FROM {erased} e WHERE e.user_id=NEW.user_id AND e.candidate_key=NEW.candidate_key)"  # nosec B608 # fixed table
    immutable = "native_quota_identity_immutable"
    insertion = ((erased_key, "native_reservation_erased"),)
    if not postgres:
        insertion += ((
            f"EXISTS (SELECT 1 FROM {ledger} r WHERE (r.user_id=NEW.user_id AND r.candidate_key=NEW.candidate_key) OR r.rowid=NEW.rowid)",  # nosec B608 # fixed table
            immutable,
        ),)
    guards = {
        "native_quota_original_insert": (ledger, "INSERT", insertion),
        "native_quota_original_update": (
            ledger, "UPDATE", ((f"({changed}) OR (OLD.state='released' AND NEW.state!='released')", immutable),),
        ),
        "native_quota_original_delete": (ledger, "DELETE", ((
            f"OLD.state!='released' OR NOT EXISTS (SELECT 1 FROM {erased} e WHERE e.user_id=OLD.user_id "  # nosec B608 # fixed table
            "AND e.candidate_key=OLD.candidate_key AND e.original_quota_json=OLD.original_quota_json)", immutable,
        ),)),
        "native_quota_erased_insert": (erased, "INSERT", ((erased_key, immutable), (
            f"NOT EXISTS (SELECT 1 FROM {ledger} r WHERE r.user_id=NEW.user_id AND r.candidate_key=NEW.candidate_key "  # nosec B608 # fixed table
            "AND r.state='released' AND r.original_quota_json=NEW.original_quota_json)", immutable,
        ))),
        "native_quota_erased_update": (erased, "UPDATE", (("TRUE" if postgres else "1", immutable),)),
        "native_quota_erased_delete": (erased, "DELETE", (("TRUE" if postgres else "1", immutable),)),
    }
    if postgres:
        # This volatile trigger reads after uniqueness arbitration, which can wait for
        # a concurrent terminal transaction to remove the previous live row.
        guards[_POST_INSERT] = (ledger, "INSERT", (
            ("current_setting('transaction_isolation') NOT IN ('read committed','read uncommitted')",
             "native_quota_requires_read_committed"),
            (erased_key, "native_reservation_erased"),
        ))
    return guards


def _postgres_body(event: str, rules: tuple[tuple[str, str], ...]) -> str:
    checks = " ".join(f"IF {condition} THEN RAISE EXCEPTION '{error}'; END IF;" for condition, error in rules)
    return f"BEGIN {checks} RETURN {'OLD' if event == 'DELETE' else 'NEW'}; END;"


def native_quota_erasure_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """The old quota catalog stays intact and legacy rows receive no inferred stamp."""
    ledger = f"public.{_RESERVATIONS}" if postgres else _RESERVATIONS
    erased = f"public.{_ERASED}" if postgres else _ERASED
    integer = "BIGINT" if postgres else "INTEGER"
    json_check = _PG_JSON_OBJECT if postgres else "json_valid({0}) AND json_type({0})='object'"
    original_json = json_check.format("original_quota_json")
    identity_json = json_check.format("identity_json")
    body = [
        f"ALTER TABLE {ledger} ADD COLUMN original_quota_json TEXT CHECK (original_quota_json IS NULL OR ({original_json}))",
        f"""CREATE TABLE {erased} (
            user_id {integer} NOT NULL, candidate_key TEXT NOT NULL,
            original_quota_json TEXT NOT NULL CHECK ({original_json}),
            identity_json TEXT NOT NULL CHECK ({identity_json}),
            receipt_version TEXT NOT NULL CHECK ({_RECEIPT_VERSION}),
            erased_at TEXT NOT NULL,
            PRIMARY KEY(user_id,candidate_key)
        )""" + ("" if postgres else " WITHOUT ROWID"),
    ]
    for name, (table, event, rules) in _guards(postgres).items():
        if postgres:
            timing = "AFTER" if name == _POST_INSERT else "BEFORE"
            body.extend((
                f"CREATE FUNCTION public.{name}() RETURNS TRIGGER LANGUAGE plpgsql AS $$ {_postgres_body(event, rules)} $$",
                f"CREATE TRIGGER {name} {timing} {event} ON {table} FOR EACH ROW EXECUTE FUNCTION public.{name}()",
            ))
        else:
            checks = " ".join(f"SELECT RAISE(ABORT,'{error}') WHERE {condition};" for condition, error in rules)
            body.append(f"CREATE TRIGGER {name} BEFORE {event} ON {table} BEGIN {checks} END")
    if postgres:
        body.append(f"REVOKE ALL ON TABLE {erased} FROM PUBLIC")
    return tuple(body)


@lru_cache(maxsize=2)
def _sqlite_reference(terminal: bool) -> dict[str, tuple[str, str]]:
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import native_quota_schema_statements

    with closing(sqlite3.connect(":memory:")) as reference:
        statements = native_quota_schema_statements(postgres=False)
        if terminal:
            statements += native_quota_erasure_schema_statements(postgres=False)
        for statement in statements:
            reference.execute(statement)
        return {name: (kind, _compact(sql)) for name, kind, sql in reference.execute(_SQLITE_CATALOG)}


def install_native_quota_erasure_sqlite(conn: sqlite3.Connection) -> None:
    """Upgrade only the known base catalog inside migration's transaction."""
    if list(conn.execute(_SQLITE_SHADOW)) or {
        name: (kind, _compact(sql)) for name, kind, sql in conn.execute(_SQLITE_CATALOG)
    } != _sqlite_reference(False):
        raise RuntimeError(_ERROR)
    for statement in native_quota_erasure_schema_statements(postgres=False):
        conn.execute(statement)


async def require_native_quota_erasure_catalog(conn: Any, *, postgres: bool) -> None:
    """Check the actual guards before accepting or removing original receipts."""
    if not postgres:
        async with await conn.execute(_SQLITE_SHADOW) as cursor:
            if await cursor.fetchone() is not None:
                raise RuntimeError(_ERROR)
        async with await conn.execute(_SQLITE_CATALOG) as cursor:
            if {name: (kind, _compact(sql)) for name, kind, sql in await cursor.fetchall()} != _sqlite_reference(True):
                raise RuntimeError(_ERROR)
        return

    if (
        await conn.fetchval(_PG_SHADOW)
        or await conn.fetchval("SELECT current_setting('session_replication_role')") != "origin"
        or not await conn.fetchval(_PG_RELATIONS)
    ):
        raise SchemaReadinessError(_ERROR)
    await _require_pg_structure(conn)
    if not await conn.fetchval(_PG_GRANTS):
        raise PGNativeQuotaGrantsError()
    expected = _guards(True)
    triggers = await conn.fetch(
        """SELECT t.tgname,t.tgenabled::text AS tgenabled,t.tgtype,t.tgqual IS NULL AS unconditional,t.tgattr::text AS attributes,
                  'public.'||c.relname AS relation,p.proname,p.prosrc,p.prosecdef,p.proconfig,n.nspname,
                  p.provolatile::text AS volatility,t.tgnargs,t.tgconstraint=0 AS ordinary,lang.lanname
           FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_proc p ON p.oid=t.tgfoid
           JOIN pg_language lang ON lang.oid=p.prolang JOIN pg_namespace n ON n.oid=p.pronamespace
           WHERE NOT t.tgisinternal AND t.tgrelid IN
           (to_regclass('public.native_chat_quota_reservations'),to_regclass('public.native_chat_quota_erased_reservations'))"""
    )
    events = {"INSERT": 7, "DELETE": 11, "UPDATE": 19}
    if {row["tgname"] for row in triggers} != set(expected):
        raise SchemaReadinessError(_ERROR)
    for row in triggers:
        name = row["tgname"]
        table, event, rules = expected[name]
        if (
            row["relation"] != table or row["nspname"] != "public" or row["proname"] != name
            or row["tgenabled"] != "O" or row["tgtype"] != (5 if name == _POST_INSERT else events[event])
            or not row["unconditional"] or not row["ordinary"] or row["tgnargs"] != 0
            or row["volatility"] != "v" or row["lanname"] != "plpgsql"
            or row["attributes"] != "" or row["prosecdef"] or row["proconfig"] is not None
            or _compact(row["prosrc"]) != _compact(_postgres_body(event, rules))
        ):
            raise SchemaReadinessError(_ERROR)


async def _require_pg_structure(conn: Any) -> None:
    """Require the exact immutable terminal columns and enforced constraints."""
    columns = await conn.fetch(_PG_COLUMNS)
    terminal_fields = ("candidate_key", "original_quota_json", "identity_json", "receipt_version", "erased_at")
    expected_columns = {(_ERASED, field): ("text", True, True) for field in terminal_fields}
    expected_columns[(_ERASED, "user_id")] = ("bigint", True, True)
    expected_columns[(_RESERVATIONS, "original_quota_json")] = ("text", False, True)
    if {
        (row["relname"], row["attname"]): (row["data_type"], row["attnotnull"], row["plain"])
        for row in columns
    } != expected_columns:
        raise SchemaReadinessError(_ERROR)

    rows = await conn.fetch(_PG_CONSTRAINTS)
    original = _PG_JSON_OBJECT.format("original_quota_json")
    expected_checks = (
        (_RESERVATIONS, f"original_quota_json IS NULL OR ({original})"),
        (_ERASED, original),
        (_ERASED, _PG_JSON_OBJECT.format("identity_json")),
        (_ERASED, _RECEIPT_VERSION),
    )
    if len(rows) != len(expected_checks) + 1 or any(not row["ready"] for row in rows):
        raise SchemaReadinessError(_ERROR)
    if not any(
        row["kind"] == "p" and row["index_ready"] and row["definition"] == "PRIMARY KEY (user_id, candidate_key)"
        for row in rows
    ) or not all(
        any(
            row["kind"] == "c" and row["relation"] == table and _check_matches(row["expression"], (expression,))
            for row in rows
        )
        for table, expression in expected_checks
    ):
        raise SchemaReadinessError(_ERROR)


async def install_native_quota_erasure_memory(conn: Any) -> None:
    """Qualify or install the quota catalog in SQLite stores that skip file migrations."""
    async with await conn.execute(_SQLITE_SHADOW) as cursor:
        if await cursor.fetchone() is not None:
            raise RuntimeError(_ERROR)
    async with await conn.execute(_SQLITE_CATALOG) as cursor:
        catalog = {name: (kind, _compact(sql)) for name, kind, sql in await cursor.fetchall()}
    if catalog == _sqlite_reference(False):
        for statement in native_quota_erasure_schema_statements(postgres=False):
            await conn.execute(statement)
    await require_native_quota_erasure_catalog(conn, postgres=False)


async def install_native_quota_erasure_pg(conn: Any) -> None:
    """Serialize first installation while refusing a partial current catalog."""
    if await conn.fetchval(_PG_SHADOW):
        raise RuntimeError(_ERROR)
    if not await conn.fetchval(_PG_PRESENT):
        await conn.execute(QUOTA_ERASURE_INSTALL_LOCK)
        if not await conn.fetchval(_PG_PRESENT):
            for statement in native_quota_erasure_schema_statements(postgres=True):
                await conn.execute(statement)
    await require_native_quota_erasure_catalog(conn, postgres=True)
