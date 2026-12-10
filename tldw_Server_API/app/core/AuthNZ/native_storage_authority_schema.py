"""Additive registry for one original storage authority per permanent user pool."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import lru_cache
from typing import Any

from tldw_Server_API.app.core.DB_Management.postgres_auth_catalog import _check_matches
from tldw_Server_API.app.core.exceptions import SchemaReadinessError

from .dsr_execution_schema import _compact

_TABLE = "native_storage_authorities"
_ERROR = "native_storage_authority_catalog_unqualified"
NATIVE_AUTHORITY_INVENTORY_LIMIT = 16 * 1024 * 1024
AUTHORITY_INSTALL_LOCK = "SELECT pg_advisory_xact_lock(hashtext('native_storage_authority_catalog_116'))"

_IDENTITY = ("authority_id", "root_generation", "host_id", "canonical_root", "user_pool_id", "inventory_json", "inventory_digest")
_PHYSICAL = ("filesystem_type", "root_device", "root_inode", "permanent_identities_json")
_SQLITE_CATALOG = (
    "SELECT name,type,sql FROM main.sqlite_master WHERE "
    "(name COLLATE NOCASE='native_storage_authorities' OR tbl_name COLLATE NOCASE='native_storage_authorities') AND sql IS NOT NULL"
)
_SQLITE_SHADOW = (
    "SELECT 1 FROM temp.sqlite_master WHERE name COLLATE NOCASE='native_storage_authorities' "
    "OR tbl_name COLLATE NOCASE='native_storage_authorities'"
)
_PG_PRESENT = "SELECT to_regclass('public.native_storage_authorities') IS NOT NULL"
_PG_SHADOW = """SELECT to_regclass('native_storage_authorities') IS DISTINCT FROM
    to_regclass('public.native_storage_authorities') OR EXISTS (
        SELECT 1 FROM pg_class WHERE relnamespace=pg_my_temp_schema() AND lower(relname)='native_storage_authorities'
    )"""
_PG_RELATION = """SELECT EXISTS (SELECT 1 FROM pg_class c
    WHERE c.oid=to_regclass('public.native_storage_authorities')
      AND c.relkind='r' AND c.relpersistence='p' AND NOT c.relrowsecurity AND NOT c.relhasrules
      AND NOT EXISTS (SELECT 1 FROM pg_inherits WHERE inhrelid=c.oid OR inhparent=c.oid)
      AND NOT EXISTS (SELECT 1 FROM aclexplode(COALESCE(c.relacl,acldefault('r',c.relowner))) WHERE grantee=0))"""
_PG_COLUMNS = """SELECT a.attname,format_type(a.atttypid,a.atttypmod) AS kind,a.attnotnull,
          NOT a.atthasdef AND a.attidentity='' AND a.attgenerated=''
          AND a.attcollation=t.typcollation AS plain
    FROM pg_attribute a JOIN pg_type t ON t.oid=a.atttypid
    WHERE a.attrelid=to_regclass('public.native_storage_authorities') AND a.attnum>0 AND NOT a.attisdropped
    ORDER BY a.attnum"""
_PG_CONSTRAINTS = """SELECT c.conname,c.contype::text AS kind,pg_get_constraintdef(c.oid) AS definition,
          pg_get_expr(c.conbin,c.conrelid) AS expression,
          c.convalidated AND NOT c.condeferrable AND NOT c.condeferred
          AND COALESCE((to_jsonb(c)->>'conenforced')::boolean,true) AS enforced,
          COALESCE(i.indisunique AND i.indisvalid AND i.indisready AND i.indislive AND i.indimmediate,true) AS index_ready
    FROM pg_constraint c LEFT JOIN pg_index i ON i.indexrelid=c.conindid
    WHERE c.conrelid=to_regclass('public.native_storage_authorities') AND c.contype IN ('p','u','f','c')"""
_PG_TRIGGERS = """SELECT t.tgname,t.tgtype,t.tgenabled::text AS enabled,t.tgnargs,
          t.tgqual IS NULL AND t.tgattr::text='' AND t.tgconstraint=0 AS ordinary,
          p.proname,p.prosrc,p.prosecdef,p.proconfig,p.provolatile::text AS volatility,n.nspname,l.lanname
    FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid
    JOIN pg_namespace n ON n.oid=p.pronamespace JOIN pg_language l ON l.oid=p.prolang
    WHERE t.tgrelid=to_regclass('public.native_storage_authorities') AND NOT t.tgisinternal"""


def _checks(postgres: bool) -> dict[str, str]:
    def hex_value(field: str, length: int) -> str:
        if postgres:
            return f"{field} ~ '^[0-9a-f]{{{length}}}$'"
        return f"length({field})={length} AND {field} NOT GLOB '*[^0-9a-f]*'"

    def integer(field: str, minimum: int) -> str:
        exact = "" if postgres else f"typeof({field})='integer' AND "
        return f"{field} IS NULL OR ({exact}{field}>={minimum})"

    def nonempty(field: str, limit: int) -> str:
        return f"length({field})>0 AND length({field})<={limit}"

    empty = " AND ".join(f"{field} IS NULL" for field in _PHYSICAL)
    sealed = " AND ".join(f"{field} IS NOT NULL" for field in _PHYSICAL)
    inventory_bytes = "octet_length(inventory_json)" if postgres else "length(CAST(inventory_json AS BLOB))"
    return {
        "authority": hex_value("authority_id", 32),
        "generation": hex_value("root_generation", 32),
        "inventory_digest": hex_value("inventory_digest", 64),
        "host": nonempty("host_id", 256),
        "path": nonempty("canonical_root", 4096),
        "inventory": f"{inventory_bytes}>0 AND {inventory_bytes}<={NATIVE_AUTHORITY_INVENTORY_LIMIT}",
        "device": integer("root_device", 0),
        "inode": integer("root_inode", 1),
        "state": (
            f"(state='provisioning' AND blocker_code IS NULL AND {empty}) OR "
            f"(state='ready' AND blocker_code IS NULL AND {sealed}) OR "
            f"(state='blocked' AND blocker_code IS NOT NULL AND length(blocker_code)>0 "
            f"AND length(blocker_code)<=64 AND (({empty}) OR ({sealed})))"
        ),
    }


def _guards(postgres: bool) -> dict[str, str]:
    table_prefix = "public." if postgres else ""
    comparator = "IS DISTINCT FROM" if postgres else "IS NOT"

    def changed(fields: tuple[str, ...]) -> str:
        return " OR ".join(f"NEW.{field} {comparator} OLD.{field}" for field in fields)

    # The table qualifier comes from the backend, with both spellings fixed.
    insertion = (
        f"NEW.state!='provisioning' OR NOT EXISTS (SELECT 1 FROM {table_prefix}native_storage_pools p "  # nosec B608
        f"JOIN {table_prefix}users u ON u.id=p.user_id WHERE p.pool_id=NEW.user_pool_id AND p.kind='user' "
        "AND p.user_id=p.original_entity_id AND p.retired_at IS NULL AND p.chat_owner_namespace_id IS NOT NULL)"
    )
    if not postgres:
        insertion += (
            " OR EXISTS (SELECT 1 FROM native_storage_authorities r "
            "WHERE r.authority_id=NEW.authority_id OR r.root_generation=NEW.root_generation "
            "OR r.user_pool_id=NEW.user_pool_id OR (r.host_id=NEW.host_id AND r.canonical_root=NEW.canonical_root))"
        )
    return {
        "INSERT": insertion,
        "UPDATE": (
            f"({changed(_IDENTITY)}) OR ((OLD.state!='provisioning' OR NEW.state='blocked') AND ({changed(_PHYSICAL)})) "
            "OR (OLD.state='ready' AND NEW.state='provisioning') "
            f"OR (OLD.state='blocked' AND ({changed(('state', 'blocker_code'))}))"
        ),
        "DELETE": "TRUE" if postgres else "1",
    }


def _guard_name(event: str) -> str:
    return f"native_storage_authority_{event.lower()}_guard"


def _guard_body(event: str, condition: str) -> str:
    return (
        f"BEGIN IF {condition} THEN RAISE EXCEPTION 'native_storage_authority_immutable'; "
        f"END IF; RETURN {'OLD' if event == 'DELETE' else 'NEW'}; END;"
    )


def native_storage_authority_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Return additive registry DDL with permanent identity and transition guards."""
    table = f"public.{_TABLE}" if postgres else _TABLE
    pools = "public.native_storage_pools" if postgres else "native_storage_pools"
    integer = "BIGINT" if postgres else "INTEGER"
    constraints = ", ".join(f"CONSTRAINT native_authority_{name}_check CHECK ({expression})"
                            for name, expression in _checks(postgres).items())
    ddl = (
        f"""CREATE TABLE {table} (
            authority_id TEXT NOT NULL CONSTRAINT native_authority_pk PRIMARY KEY,
            root_generation TEXT NOT NULL CONSTRAINT native_authority_generation_key UNIQUE,
            host_id TEXT NOT NULL, canonical_root TEXT NOT NULL,
            user_pool_id TEXT NOT NULL CONSTRAINT native_authority_pool_key UNIQUE,
            inventory_json TEXT NOT NULL, inventory_digest TEXT NOT NULL,
            state TEXT NOT NULL, filesystem_type TEXT, root_device {integer}, root_inode {integer},
            permanent_identities_json TEXT, blocker_code TEXT,
            CONSTRAINT native_authority_location_key UNIQUE(host_id,canonical_root),
            CONSTRAINT native_authority_pool_fk FOREIGN KEY(user_pool_id) REFERENCES {pools}(pool_id),
            {constraints}
        )""" + ("" if postgres else " WITHOUT ROWID")
    )
    statements = [ddl]
    for event, condition in _guards(postgres).items():
        name = _guard_name(event)
        if postgres:
            statements.extend((
                f"CREATE FUNCTION public.{name}() RETURNS TRIGGER LANGUAGE plpgsql AS $$ {_guard_body(event, condition)} $$",
                f"CREATE TRIGGER {name} BEFORE {event} ON {table} FOR EACH ROW EXECUTE FUNCTION public.{name}()",
            ))
        else:
            statements.append(
                f"CREATE TRIGGER {name} BEFORE {event} ON {table} WHEN {condition} "
                "BEGIN SELECT RAISE(ABORT,'native_storage_authority_immutable'); END"
            )
    if postgres:
        statements.append(f"REVOKE ALL ON TABLE {table} FROM PUBLIC")
    return tuple(statements)


@lru_cache(maxsize=1)
def _sqlite_reference() -> dict[str, tuple[str, str]]:
    with closing(sqlite3.connect(":memory:")) as conn:
        for statement in native_storage_authority_schema_statements(postgres=False):
            conn.execute(statement)
        return {name: (kind, _compact(sql)) for name, kind, sql in conn.execute(_SQLITE_CATALOG)}


def install_native_storage_authority_sqlite(conn: sqlite3.Connection) -> None:
    """Install on the migration runner's transaction without adopting partial DDL."""
    if conn.execute(_SQLITE_SHADOW).fetchone() or conn.execute(_SQLITE_CATALOG).fetchone():
        raise SchemaReadinessError(_ERROR)
    for statement in native_storage_authority_schema_statements(postgres=False):
        conn.execute(statement)


async def install_native_storage_authority_pg(conn: Any) -> None:
    """Serialize initial owner setup. Ordinary startup does not repair registry drift."""
    if await conn.fetchval(_PG_PRESENT):
        return
    await conn.execute(AUTHORITY_INSTALL_LOCK)
    if not await conn.fetchval(_PG_PRESENT):
        for statement in native_storage_authority_schema_statements(postgres=True):
            await conn.execute(statement)
        await require_native_storage_authority_catalog(conn, postgres=True)


async def _require_pg_structure(conn: Any) -> None:
    columns = await conn.fetch(_PG_COLUMNS)
    required_columns = (*_IDENTITY, "state")
    nullable_columns = (*_PHYSICAL, "blocker_code")
    expected_columns = tuple(
        (name, "bigint" if name in ("root_device", "root_inode") else "text", name in required_columns, True)
        for name in (*required_columns, *nullable_columns)
    )
    if tuple(tuple(row.values()) for row in columns) != expected_columns:
        raise SchemaReadinessError(_ERROR)

    keys = {
        "native_authority_pk": ("p", "PRIMARY KEY (authority_id)"),
        "native_authority_generation_key": ("u", "UNIQUE (root_generation)"),
        "native_authority_pool_key": ("u", "UNIQUE (user_pool_id)"),
        "native_authority_location_key": ("u", "UNIQUE (host_id, canonical_root)"),
        "native_authority_pool_fk": ("f", "FOREIGN KEY (user_pool_id) REFERENCES native_storage_pools(pool_id)"),
    }
    checks = {f"native_authority_{name}_check": expression for name, expression in _checks(True).items()}
    rows = await conn.fetch(_PG_CONSTRAINTS)
    if {row["conname"] for row in rows} != set(keys) | set(checks):
        raise SchemaReadinessError(_ERROR)
    for row in rows:
        name = row["conname"]
        if not row["enforced"] or not row["index_ready"]:
            raise SchemaReadinessError(_ERROR)
        if name in checks:
            if row["kind"] != "c" or not _check_matches(row["expression"], (checks[name],)):
                raise SchemaReadinessError(_ERROR)
        elif (row["kind"], row["definition"].replace("REFERENCES public.", "REFERENCES ")) != keys[name]:
            raise SchemaReadinessError(_ERROR)


async def require_native_storage_authority_catalog(conn: Any, *, postgres: bool) -> None:
    """Verify the actual deployed registry before accepting retained authority."""
    if not postgres:
        async with await conn.execute(_SQLITE_SHADOW) as cursor:
            if await cursor.fetchone() is not None:
                raise SchemaReadinessError(_ERROR)
        async with await conn.execute("PRAGMA foreign_keys") as cursor:
            if (await cursor.fetchone())[0] != 1:
                raise SchemaReadinessError(_ERROR)
        async with await conn.execute("PRAGMA ignore_check_constraints") as cursor:
            if (await cursor.fetchone())[0] != 0:
                raise SchemaReadinessError(_ERROR)
        async with await conn.execute(_SQLITE_CATALOG) as cursor:
            if {name: (kind, _compact(sql)) for name, kind, sql in await cursor.fetchall()} != _sqlite_reference():
                raise SchemaReadinessError(_ERROR)
        return

    if (
        await conn.fetchval(_PG_SHADOW)
        or await conn.fetchval("SELECT current_setting('session_replication_role')") != "origin"
        or not await conn.fetchval(_PG_RELATION)
    ):
        raise SchemaReadinessError(_ERROR)
    await _require_pg_structure(conn)
    expected = {_guard_name(event): (event, body) for event, body in _guards(True).items()}
    rows = await conn.fetch(_PG_TRIGGERS)
    if {row["tgname"] for row in rows} != set(expected):
        raise SchemaReadinessError(_ERROR)
    for row in rows:
        event, condition = expected[row["tgname"]]
        if (
            row["tgtype"] != {"INSERT": 7, "DELETE": 11, "UPDATE": 19}[event]
            or row["enabled"] != "O" or not row["ordinary"] or row["tgnargs"] != 0
            or row["proname"] != row["tgname"] or row["nspname"] != "public" or row["lanname"] != "plpgsql"
            or row["prosecdef"] or row["proconfig"] is not None or row["volatility"] != "v"
            or _compact(row["prosrc"]) != _compact(_guard_body(event, condition))
        ):
            raise SchemaReadinessError(_ERROR)
