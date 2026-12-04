"""Additive current erasure catalog; historical fork factories stay immutable."""

from __future__ import annotations

import re
from typing import Any

from .native_erasure_types import BLOCK_CODES, PHASES
from .native_storage_schema import _compact_sql

NATIVE_ERASURE_TABLES = (
    "native_chat_erasure_epochs",
    "native_chat_erasure_requests",
    "native_chat_cleanup_work",
    "native_chat_cleanup_retry_receipts",
    "native_chat_erasure_settlements",
)


def _namespace(field: str, postgres: bool) -> str:
    return (
        f"({field} ~ '^[0-9a-f]{{32}}$'::text)"
        if postgres
        else f"length({field}) = 32 AND length(CAST({field} AS BLOB)) = 32 AND {field} NOT GLOB '*[^0-9a-f]*'"
    )


def _enum(field: str, values: tuple[str, ...], postgres: bool) -> str:
    if postgres:
        return f"({field} = ANY (ARRAY[" + ", ".join(f"'{value}'::text" for value in values) + "]))"
    return "(" + field + " IN (" + ", ".join(f"'{value}'" for value in values) + "))"


def _counter(field: str, minimum: int, postgres: bool) -> str:
    return f"({field} >= {minimum})" if postgres else f"typeof({field}) = 'integer' AND {field} >= {minimum}"


def _table_definitions(postgres: bool) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Fixed declaration and canonical PG constraint expressions, shared by verifier."""
    ns = _namespace("owner_namespace_id", postgres)
    integer, boolean = ("BIGINT", "BOOLEAN") if postgres else ("INTEGER", "INTEGER")
    prefix = "client_id TEXT NOT NULL, owner_namespace_id TEXT NOT NULL, "

    def count(name: str, minimum: int = 0) -> str:
        return "CHECK (" + _counter(name, minimum, postgres) + ")"

    return {
        NATIVE_ERASURE_TABLES[0]: (
            prefix
            + f"closed_epoch {integer} NOT NULL, phase TEXT NOT NULL, revision {integer} NOT NULL, completion_id TEXT, deleted_messages {integer} NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL",
            (
                "PRIMARY KEY (client_id, closed_epoch)",
                f"CHECK ({ns})",
                count("closed_epoch", 1),
                count("revision"),
                count("deleted_messages"),
                "CHECK (" + _enum("phase", PHASES, postgres) + ")",
                "CHECK (((completion_id IS NOT NULL) = " + (_enum("phase", ("verified", "reopened"), postgres)) + "))",
                "CHECK (((completion_id IS NULL) OR " + _namespace("completion_id", postgres) + "))",
            ),
        ),
        NATIVE_ERASURE_TABLES[1]: (
            prefix
            + f"execution_id TEXT NOT NULL, request_id {integer} NOT NULL, closed_epoch {integer} NOT NULL, acknowledgment_state TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL",
            (
                "PRIMARY KEY (client_id, execution_id)",
                f"CHECK ({ns})",
                "CHECK (" + _namespace("execution_id", postgres) + ")",
                count("request_id", 1),
                count("closed_epoch", 1),
                "CHECK (" + _enum("acknowledgment_state", ("pending", "acknowledged"), postgres) + ")",
            ),
        ),
        NATIVE_ERASURE_TABLES[2]: (
            "work_id TEXT NOT NULL, "
            + prefix
            + f"kind TEXT NOT NULL, phase TEXT NOT NULL, delivery_generation {integer} NOT NULL, candidate_id TEXT, attempt_generation {integer}, closed_epoch {integer}, state TEXT NOT NULL, attempts {integer} NOT NULL, last_attempt_at TEXT, next_attempt_at TEXT, blocker_code TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL",
            (
                "PRIMARY KEY (client_id, work_id)",
                f"CHECK ({ns})",
                count("delivery_generation", 1),
                count("attempts"),
                "CHECK (" + _enum("state", ("pending", "verified", "blocked"), postgres) + ")",
                "CHECK (" + _enum("phase", PHASES, postgres) + ")",
                "CHECK (((blocker_code IS NULL) OR " + _enum("blocker_code", BLOCK_CODES, postgres) + "))",
                "CHECK (((state = 'blocked'" + ("::text" if postgres else "") + ") = (blocker_code IS NOT NULL)))",
                "CHECK ((((kind = 'epoch_phase'"
                + ("::text" if postgres else "")
                + ") AND (candidate_id IS NULL) AND (attempt_generation IS NULL) AND (closed_epoch IS NOT NULL) AND "
                + _counter("closed_epoch", 1, postgres)
                + ") OR ((kind = 'candidate_generation'"
                + ("::text" if postgres else "")
                + ") AND (candidate_id IS NOT NULL) AND (length(candidate_id) > 0) AND (attempt_generation IS NOT NULL) AND "
                + _counter("attempt_generation", 1, postgres)
                + " AND (closed_epoch IS NULL) AND (phase = 'settle_assets'"
                + ("::text" if postgres else "")
                + "))))",
            ),
        ),
        NATIVE_ERASURE_TABLES[3]: (
            prefix
            + f"work_id TEXT NOT NULL, retry_request_id TEXT NOT NULL, expected_delivery_generation {integer} NOT NULL, result_delivery_generation {integer} NOT NULL, created_at TEXT NOT NULL",
            (
                "PRIMARY KEY (client_id, work_id, retry_request_id)",
                f"CHECK ({ns})",
                count("expected_delivery_generation", 1),
                count("result_delivery_generation", 2),
                "CHECK ((result_delivery_generation = (expected_delivery_generation + 1)))",
            ),
        ),
        NATIVE_ERASURE_TABLES[4]: (
            prefix
            + f"closed_epoch {integer} NOT NULL, candidate_id TEXT NOT NULL, attempt_generation {integer} NOT NULL, quota_reservation_key TEXT NOT NULL, user_pool_id TEXT NOT NULL, pool_ids_json TEXT NOT NULL, authority_id TEXT NOT NULL, root_generation TEXT NOT NULL, host_id TEXT NOT NULL, namespace_id TEXT NOT NULL, upload_id TEXT NOT NULL, physical_erased {boolean} NOT NULL, quota_erased {boolean} NOT NULL, receipt_version TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL",
            (
                "PRIMARY KEY (client_id, closed_epoch, candidate_id, attempt_generation)",
                f"CHECK ({ns})",
                count("closed_epoch", 1),
                count("attempt_generation", 1),
                "CHECK ((receipt_version = 'native-erased-v1'" + ("::text" if postgres else "") + "))",
                "CHECK ((jsonb_typeof((pool_ids_json)::jsonb) = 'array'::text))"
                if postgres
                else "CHECK (json_valid(pool_ids_json) AND json_type(pool_ids_json) = 'array')",
                *(
                    (
                        "CHECK (typeof(physical_erased) = 'integer' AND physical_erased IN (0, 1))",
                        "CHECK (typeof(quota_erased) = 'integer' AND quota_erased IN (0, 1))",
                    )
                    if not postgres
                    else ()
                ),
            ),
        ),
    }


def native_erasure_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Install five independent authorities and fixed replacement/immutability guards."""
    statements = [
        "ALTER TABLE native_chat_owner_lifecycle ADD COLUMN owner_namespace_id TEXT CHECK ("
        + _namespace("owner_namespace_id", postgres)
        + ")",
        "ALTER TABLE native_chat_owner_lifecycle ADD COLUMN writer_protocol_version INTEGER NOT NULL DEFAULT 0 CHECK ("
        + _enum("writer_protocol_version", ("0", "1"), False).replace("'", "")
        + ("" if postgres else " AND typeof(writer_protocol_version) = 'integer'")
        + ")",
        "ALTER TABLE native_chat_operations ADD COLUMN admission_namespace_id TEXT CHECK ("
        + _namespace("admission_namespace_id", postgres)
        + ")",
    ]
    for table, (columns, constraints) in _table_definitions(postgres).items():
        statements.append(f"CREATE TABLE {table} ({columns}, " + ", ".join(constraints) + ")")
    statements.extend(
        (
            "CREATE UNIQUE INDEX native_chat_cleanup_epoch_identity ON native_chat_cleanup_work(owner_namespace_id, closed_epoch, phase) WHERE kind = 'epoch_phase'",
            "CREATE UNIQUE INDEX native_chat_cleanup_candidate_identity ON native_chat_cleanup_work(owner_namespace_id, candidate_id, attempt_generation, phase) WHERE kind = 'candidate_generation'",
            "CREATE UNIQUE INDEX native_chat_owner_namespace_identity ON native_chat_owner_lifecycle(owner_namespace_id)",
        )
    )
    immutable = {
        "native_chat_owner_lifecycle": ("client_id", "owner_namespace_id", "created_at"),
        "native_chat_operations": (
            "client_id",
            "operation_kind",
            "operation_id",
            "request_digest",
            "admission_namespace_id",
            "admission_epoch",
        ),
        "native_chat_erased_keys": ("client_id", "operation_kind", "operation_id", "created_at"),
        NATIVE_ERASURE_TABLES[0]: ("client_id", "owner_namespace_id", "closed_epoch", "created_at"),
        NATIVE_ERASURE_TABLES[1]: (
            "client_id",
            "owner_namespace_id",
            "execution_id",
            "request_id",
            "closed_epoch",
            "created_at",
        ),
        NATIVE_ERASURE_TABLES[2]: (
            "work_id",
            "client_id",
            "owner_namespace_id",
            "kind",
            "phase",
            "candidate_id",
            "attempt_generation",
            "closed_epoch",
            "created_at",
        ),
        NATIVE_ERASURE_TABLES[3]: (
            "client_id",
            "owner_namespace_id",
            "work_id",
            "retry_request_id",
            "expected_delivery_generation",
            "result_delivery_generation",
            "created_at",
        ),
        NATIVE_ERASURE_TABLES[4]: (
            "client_id",
            "owner_namespace_id",
            "closed_epoch",
            "candidate_id",
            "attempt_generation",
            "quota_reservation_key",
            "user_pool_id",
            "pool_ids_json",
            "authority_id",
            "root_generation",
            "host_id",
            "namespace_id",
            "upload_id",
            "receipt_version",
            "created_at",
        ),
    }
    different = "IS DISTINCT FROM" if postgres else "IS NOT"
    for table, fields in immutable.items():
        condition = " OR ".join(f"NEW.{field} {different} OLD.{field}" for field in fields)
        code = (
            "native_owner_namespace_immutable"
            if table == "native_chat_owner_lifecycle"
            else "native_erasure_identity_immutable"
        )
        if table == "native_chat_owner_lifecycle":
            condition += " OR NEW.writer_protocol_version < OLD.writer_protocol_version"
        if table in (NATIVE_ERASURE_TABLES[0], NATIVE_ERASURE_TABLES[4]):
            for field in (
                ("completion_id",) if table == NATIVE_ERASURE_TABLES[0] else ("physical_erased", "quota_erased")
            ):
                condition += (
                    f" OR (OLD.{field} IS NOT NULL AND "
                    + (
                        f"NEW.{field} {different} OLD.{field}"
                        if field == "completion_id"
                        else f"OLD.{field} AND NOT NEW.{field}"
                    )
                    + ")"
                )
        for event, check in (
            ("UPDATE", condition),
            (
                "DELETE",
                (
                    "NOT EXISTS (SELECT 1 FROM native_chat_erased_keys WHERE client_id = OLD.client_id "
                    "AND operation_kind = OLD.operation_kind AND operation_id = OLD.operation_id)"
                    if table == "native_chat_operations"
                    else ("TRUE" if postgres else "1")
                ),
            ),
        ):
            name = table + "_" + event.lower() + "_authority_guard"
            if postgres:
                result = "OLD" if event == "DELETE" else "NEW"
                statements.extend(
                    (
                        f"CREATE FUNCTION {name}() RETURNS TRIGGER AS $$ BEGIN IF {check} THEN RAISE EXCEPTION '{code}'; END IF; RETURN {result}; END; $$ LANGUAGE plpgsql",
                        f"CREATE TRIGGER {name} BEFORE {event} ON {table} FOR EACH ROW EXECUTE FUNCTION {name}()",
                    )
                )
            else:
                statements.append(
                    f"CREATE TRIGGER {name} BEFORE {event} ON {table} WHEN {check} BEGIN SELECT RAISE(ABORT, '{code}'); END"
                )
        if not postgres:
            keys = {
                "native_chat_operations": ("client_id", "operation_kind", "operation_id"),
                "native_chat_erased_keys": ("client_id", "operation_kind", "operation_id"),
                "native_chat_owner_lifecycle": ("client_id",),
                NATIVE_ERASURE_TABLES[0]: ("client_id", "closed_epoch"),
                NATIVE_ERASURE_TABLES[1]: ("client_id", "execution_id"),
                NATIVE_ERASURE_TABLES[2]: ("client_id", "work_id"),
                NATIVE_ERASURE_TABLES[3]: ("client_id", "work_id", "retry_request_id"),
                NATIVE_ERASURE_TABLES[4]: ("client_id", "closed_epoch", "candidate_id", "attempt_generation"),
            }[table]
            conflicts = " AND ".join(f"{field} = NEW.{field}" for field in keys)
            if table == "native_chat_owner_lifecycle":
                conflicts = f"({conflicts}) OR owner_namespace_id = NEW.owner_namespace_id"
            elif table == NATIVE_ERASURE_TABLES[2]:
                conflicts = f"({conflicts}) OR (owner_namespace_id = NEW.owner_namespace_id AND kind = NEW.kind AND phase = NEW.phase AND ((kind = 'epoch_phase' AND closed_epoch = NEW.closed_epoch) OR (kind = 'candidate_generation' AND candidate_id = NEW.candidate_id AND attempt_generation = NEW.attempt_generation)))"
            statements.append(
                # Every identifier/predicate/code comes from this fixed factory.
                f"CREATE TRIGGER {table}_insert_authority_guard BEFORE INSERT ON {table} WHEN EXISTS (SELECT 1 FROM {table} WHERE {conflicts}) BEGIN SELECT RAISE(ABORT, '{code}'); END"  # nosec B608
            )
    # Nullable additive column preserves migration compatibility, while every new owner
    # must have real authority and existing authority can never be cleared/replaced.
    check = "NEW.owner_namespace_id IS NULL"
    name = "native_chat_owner_namespace_required"
    if postgres:
        statements.extend(
            (
                f"CREATE FUNCTION {name}() RETURNS TRIGGER AS $$ BEGIN IF {check} THEN RAISE EXCEPTION 'native_owner_namespace_required'; END IF; RETURN NEW; END; $$ LANGUAGE plpgsql",
                f"CREATE TRIGGER {name} BEFORE INSERT ON native_chat_owner_lifecycle FOR EACH ROW EXECUTE FUNCTION {name}()",
            )
        )
    else:
        statements.append(
            f"CREATE TRIGGER {name} BEFORE INSERT ON native_chat_owner_lifecycle WHEN {check} BEGIN SELECT RAISE(ABORT, 'native_owner_namespace_required'); END"
        )
    return tuple(statements)


def require_erasure_postgres_catalog(conn: Any, *, schema: str | None = None) -> None:
    """Verify the exact fixed constraints and unconditional guard bodies."""
    require_erasure_macro_policies(conn)
    for table, (_, expected) in _table_definitions(True).items():
        rows = conn.execute(
            "SELECT pg_get_constraintdef(c.oid) AS definition, c.convalidated, c.condeferrable, COALESCE((to_jsonb(c)->>'conenforced')::boolean, true) AS enforced FROM pg_constraint c WHERE c.conrelid = %s::regclass AND c.contype IN ('p','u','f','c')",
            (table,),
        ).fetchall()
        if any(not row["convalidated"] or row["condeferrable"] or not row["enforced"] for row in rows) or {
            _compact_sql(row["definition"]) for row in rows
        } != {_compact_sql(value) for value in expected}:
            raise ValueError("native_erasure_catalog_unqualified")
    statements = native_erasure_schema_statements(postgres=True)
    guards = {
        match[1]: (match[2], match[3])
        for statement in statements
        if (match := re.match(r"CREATE TRIGGER (\w+) BEFORE (UPDATE|DELETE|INSERT) ON (\w+)", statement))
    }
    for statement in statements:
        match = re.match(r"CREATE FUNCTION (\w+)\(\)", statement)
        if not match:
            continue
        name = match[1]
        action, table = guards[name]
        body = statement.split("$$")[1]
        row = conn.execute(
            "SELECT t.tgenabled,t.tgtype,t.tgqual IS NULL AS unconditional,t.tgnargs,t.tgattr::text AS columns,p.prosrc,p.prosecdef,p.proconfig IS NULL AS default_config,p.pronamespace = c.relnamespace AS same_schema,l.lanname FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_language l ON l.oid=p.prolang WHERE t.tgname=%s AND p.proname=t.tgname AND NOT t.tgisinternal AND c.relname=%s AND c.relnamespace=COALESCE(%s,current_schema())::regnamespace",
            (name, table, schema),
        ).fetchone()
        event = {"DELETE": 11, "INSERT": 7, "UPDATE": 19}[action]
        if (
            not row
            or row["tgenabled"] != "O"
            or row["tgtype"] != event
            or not row["unconditional"]
            or row["tgnargs"] != 0
            or row["columns"]
            or row["prosecdef"]
            or not row["default_config"]
            or not row["same_schema"]
            or row["lanname"] != "plpgsql"
            or _compact_sql(row["prosrc"]) != _compact_sql(body)
        ):
            raise ValueError("native_erasure_catalog_unqualified")


def require_erasure_macro_policies(conn: Any) -> None:
    """Require fixed run-owner and branch-through-run RLS on the actual route."""
    expressions = {
        "chat_macro_runs": "(user_id = current_setting('app.current_user_id'::text, true))",
        "chat_macro_run_branches": "(EXISTS ( SELECT 1 FROM chat_macro_runs r WHERE ((r.run_id = chat_macro_run_branches.run_id) AND (r.user_id = current_setting('app.current_user_id'::text, true)))))",
    }
    for table, expression in expressions.items():
        row = conn.execute(
            "SELECT oid, relkind, relrowsecurity, relforcerowsecurity, relnamespace = pg_my_temp_schema() AS temporary FROM pg_class WHERE oid = to_regclass(%s)",
            (table,),
        ).fetchone()
        if (
            not row
            or row["relkind"] != "r"
            or not row["relrowsecurity"]
            or not row["relforcerowsecurity"]
            or row["temporary"]
        ):
            raise ValueError("native_erasure_catalog_unqualified")
        policies = conn.execute(
            "SELECT polname,polcmd,polpermissive,polroles::text AS roles,pg_get_expr(polqual,polrelid) AS qual,pg_get_expr(polwithcheck,polrelid) AS checked FROM pg_policy WHERE polrelid=%s",
            (row["oid"],),
        ).fetchall()
        if (
            len(policies) != 1
            or policies[0]["polname"] != table + "_owner"
            or policies[0]["polcmd"] != "*"
            or not policies[0]["polpermissive"]
            or policies[0]["roles"] != "{0}"
            or any(_compact_sql(policies[0][field] or "") != _compact_sql(expression) for field in ("qual", "checked"))
        ):
            raise ValueError("native_erasure_catalog_unqualified")
