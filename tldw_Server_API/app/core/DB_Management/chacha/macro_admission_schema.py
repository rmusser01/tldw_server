"""Additive macro original-admission catalog and read-only qualification."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from typing import Any

SQLITE_MACRO_ADMISSION_VERSION = 96
POSTGRES_MACRO_ADMISSION_VERSION = 102
ERROR = "native_owner_macro_catalog_invalid"
RUNS = "chat_macro_runs"
BRANCHES = "chat_macro_run_branches"
NULL_CONTENT_FIELDS = (
    "macro_source",
    "macro_version",
    "macro_digest",
    "surface",
    "conversation_id",
    "workspace_id",
    "acp_session_id",
    "output_profile",
    "context_snapshot",
    "model_selection",
    "status_message_id",
    "final_message_id",
    "final_output",
    "final_output_format",
    "final_post_status",
    "post_idempotency_key",
    "cancel_requested_at",
    "error_code",
    "error_message",
)


def _compact(value: str) -> str:
    """Normalize catalog whitespace without changing SQL tokens."""
    return re.sub(r"\s+", " ", value.strip().rstrip(";")).strip()


def _scrubbed(prefix: str) -> str:
    """Describe the fixed content-free row shape for both engines."""
    return " AND ".join(
        [
            f"{prefix}.status = 'cancelled'",
            f"{prefix}.macro_name = ''",
            f"{prefix}.macro_command = ''",
            f"{prefix}.normalized_args = '{{}}'",
            *(f"{prefix}.{name} IS NULL" for name in NULL_CONTENT_FIELDS),
            # Both the table and NEW trigger-row prefix are internal constants.
            f"NOT EXISTS (SELECT 1 FROM {BRANCHES} WHERE run_id = {prefix}.run_id)",  # nosec B608 - fixed row and table names.
        ]
    )


def macro_admission_statements(*, postgres: bool) -> tuple[str, ...]:
    """Return only new additive DDL; historical macro definitions remain immutable."""
    check = "erased_epoch > 0" if postgres else "typeof(erased_epoch) = 'integer' AND erased_epoch > 0"
    columns = (
        f"ALTER TABLE {RUNS} ADD COLUMN chat_admission_json TEXT",
        f"ALTER TABLE {RUNS} ADD COLUMN erased_epoch {'BIGINT' if postgres else 'INTEGER'} "
        f"CONSTRAINT chat_macro_erased_epoch_positive CHECK (erased_epoch IS NULL OR ({check}))",
    )
    if postgres:
        return columns + (
            f"""CREATE FUNCTION chat_macro_admission_guard_fn() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
 IF TG_OP = 'DELETE' THEN
  IF OLD.erased_epoch IS NOT NULL THEN RAISE EXCEPTION 'macro_run_burned'; END IF;
  RETURN OLD;
 END IF;
 IF TG_OP = 'INSERT' AND NEW.erased_epoch IS NOT NULL THEN RAISE EXCEPTION 'macro_run_burned'; END IF;
 IF TG_OP = 'UPDATE' THEN
  IF OLD.erased_epoch IS NOT NULL THEN RAISE EXCEPTION 'macro_run_burned'; END IF;
  IF NEW.run_id IS DISTINCT FROM OLD.run_id OR NEW.user_id IS DISTINCT FROM OLD.user_id
   OR NEW.chat_admission_json IS DISTINCT FROM OLD.chat_admission_json THEN RAISE EXCEPTION 'macro_run_identity_immutable'; END IF;
 END IF;
 IF NEW.erased_epoch IS NOT NULL AND NOT ({_scrubbed("NEW")}) THEN RAISE EXCEPTION 'macro_run_erased_content'; END IF;
 RETURN NEW;
END $$""",
            f"CREATE TRIGGER chat_macro_admission_guard BEFORE INSERT OR UPDATE OR DELETE ON {RUNS} FOR EACH ROW EXECUTE FUNCTION chat_macro_admission_guard_fn()",
            # UPDATE can hold the branch row already. Refuse a conflicting parent lock before inspecting its state.
            """CREATE FUNCTION chat_macro_branch_admission_guard_fn() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE parent_erased_epoch BIGINT;
BEGIN
 SELECT erased_epoch INTO parent_erased_epoch FROM chat_macro_runs WHERE run_id = NEW.run_id FOR SHARE NOWAIT;
 IF parent_erased_epoch IS NOT NULL THEN RAISE EXCEPTION 'macro_run_burned'; END IF;
 RETURN NEW;
END $$""",
            f"CREATE TRIGGER chat_macro_branch_admission_guard BEFORE INSERT OR UPDATE ON {BRANCHES} FOR EACH ROW EXECUTE FUNCTION chat_macro_branch_admission_guard_fn()",
        )
    return columns + (
        f"CREATE TRIGGER chat_macro_identity_guard BEFORE UPDATE ON {RUNS} WHEN NEW.run_id IS NOT OLD.run_id OR NEW.user_id IS NOT OLD.user_id OR NEW.chat_admission_json IS NOT OLD.chat_admission_json BEGIN SELECT RAISE(ABORT, 'macro_run_identity_immutable'); END",
        f"CREATE TRIGGER chat_macro_burned_update_guard BEFORE UPDATE ON {RUNS} WHEN OLD.erased_epoch IS NOT NULL BEGIN SELECT RAISE(ABORT, 'macro_run_burned'); END",
        f"CREATE TRIGGER chat_macro_burned_delete_guard BEFORE DELETE ON {RUNS} WHEN OLD.erased_epoch IS NOT NULL BEGIN SELECT RAISE(ABORT, 'macro_run_burned'); END",
        # The table identifiers in this fixed DDL are internal constants.
        "CREATE TRIGGER chat_macro_burned_insert_guard BEFORE INSERT ON chat_macro_runs WHEN NEW.erased_epoch IS NOT NULL OR EXISTS (SELECT 1 FROM chat_macro_runs WHERE run_id = NEW.run_id) BEGIN SELECT RAISE(ABORT, 'macro_run_burned'); END",
        f"CREATE TRIGGER chat_macro_scrub_guard BEFORE UPDATE ON {RUNS} WHEN NEW.erased_epoch IS NOT NULL AND NOT ({_scrubbed('NEW')}) BEGIN SELECT RAISE(ABORT, 'macro_run_erased_content'); END",
        *(
            # Action and table identifiers come only from the fixed tuples above/below.
            f"CREATE TRIGGER chat_macro_branch_{action.lower()}_guard BEFORE {action} ON {BRANCHES} WHEN EXISTS (SELECT 1 FROM {RUNS} WHERE run_id = NEW.run_id AND erased_epoch IS NOT NULL) BEGIN SELECT RAISE(ABORT, 'macro_run_burned'); END"  # nosec B608 - fixed events and tables.
            for action in ("INSERT", "UPDATE")
        ),
    )


def require_macro_admission_catalog(conn: Any, *, postgres: bool, base_ddl: str, predecessor: bool = False) -> None:
    """Refuse lost, partial or weakened authority before any compatibility repair."""
    if postgres:
        _require_postgres(conn, base_ddl=base_ddl, predecessor=predecessor)
        return
    if (
        conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1
        or conn.execute("PRAGMA ignore_check_constraints").fetchone()[0] != 0
    ):
        raise ValueError(ERROR)
    if conn.execute("SELECT 1 FROM temp.sqlite_master WHERE lower(name) IN (?, ?)", (RUNS, BRANCHES)).fetchone():
        raise ValueError(ERROR)
    with closing(sqlite3.connect(":memory:")) as reference:
        reference.executescript(base_ddl)
        if not predecessor:
            for statement in macro_admission_statements(postgres=False):
                reference.execute(statement)
        query = "SELECT name,type,sql FROM main.sqlite_master WHERE tbl_name IN (?, ?) ORDER BY name"
        expected = [(row[0], row[1], _compact(row[2] or "")) for row in reference.execute(query, (RUNS, BRANCHES))]
        actual = [(row[0], row[1], _compact(row[2] or "")) for row in conn.execute(query, (RUNS, BRANCHES))]
        if actual != expected:
            raise ValueError(ERROR)


def install_macro_admission_catalog(conn: Any, *, postgres: bool, base_ddl: str) -> None:
    """Install only on the exact deployed predecessor, then validate the catalog."""
    require_macro_admission_catalog(conn, postgres=postgres, base_ddl=base_ddl, predecessor=True)
    for statement in macro_admission_statements(postgres=postgres):
        conn.execute(statement)
    require_macro_admission_catalog(conn, postgres=postgres, base_ddl=base_ddl)


def _require_postgres(conn: Any, *, base_ddl: str, predecessor: bool) -> None:
    """Qualify columns, ownership policies, keys and exact immutable guard bodies."""
    if conn.execute(
        "SELECT 1 FROM pg_class WHERE relnamespace = pg_my_temp_schema() AND relname IN (%s, %s)", (RUNS, BRANCHES)
    ).fetchone():
        raise ValueError(ERROR)
    with closing(sqlite3.connect(":memory:")) as reference:
        reference.executescript(base_ddl)
        if not predecessor:
            for statement in macro_admission_statements(postgres=False)[:2]:
                reference.execute(statement)
        for table in (RUNS, BRANCHES):
            relation = conn.execute(
                "SELECT oid,relkind,relrowsecurity,relforcerowsecurity FROM pg_class WHERE relnamespace=current_schema()::regnamespace AND oid=to_regclass(%s)",
                (table,),
            ).fetchone()
            if (
                not relation
                or relation["relkind"] != "r"
                or not relation["relrowsecurity"]
                or not relation["relforcerowsecurity"]
            ):
                raise ValueError(ERROR)
            columns = conn.execute(
                "SELECT attname,format_type(atttypid,atttypmod) AS type,attnotnull,pg_get_expr(d.adbin,d.adrelid) AS default_value FROM pg_attribute a LEFT JOIN pg_attrdef d ON d.adrelid=a.attrelid AND d.adnum=a.attnum WHERE a.attrelid=%s AND a.attnum>0 AND NOT a.attisdropped ORDER BY a.attnum",
                (relation["oid"],),
            ).fetchall()
            expected = reference.execute(f"PRAGMA table_info({table})").fetchall()
            if len(columns) != len(expected):
                raise ValueError(ERROR)
            types = {"TEXT": "text", "INTEGER": "integer", "BOOLEAN": "boolean", "DATETIME": "timestamp with time zone"}
            for actual, column in zip(columns, expected, strict=True):
                name, kind, notnull, default, pk = column[1:]
                wanted_type = "bigint" if name == "erased_epoch" else types[kind]
                wanted_default = "false" if kind == "BOOLEAN" and default == "0" else default
                actual_default = actual["default_value"]
                if actual_default is not None:
                    actual_default = actual_default.removesuffix("::text")
                if (actual["attname"], actual["type"], actual["attnotnull"], actual_default) != (
                    name,
                    wanted_type,
                    bool(notnull or pk),
                    wanted_default,
                ):
                    raise ValueError(ERROR)
            constraints = conn.execute(
                "SELECT oid,conrelid,confrelid,contype,convalidated,condeferrable,COALESCE((to_jsonb(c)->>'conenforced')::boolean,true) AS enforced,pg_get_constraintdef(oid) AS definition FROM pg_constraint c WHERE conrelid=%s AND contype IN ('p','u','f','c') ORDER BY contype",
                (relation["oid"],),
            ).fetchall()
            definitions = {row["definition"] for row in constraints}
            pk = "run_id" if table == RUNS else "branch_id"
            wanted = {f"PRIMARY KEY ({pk})"}
            if table == BRANCHES:
                wanted.add("FOREIGN KEY (run_id) REFERENCES chat_macro_runs(run_id) ON DELETE CASCADE")
            elif not predecessor:
                wanted.add("CHECK (((erased_epoch IS NULL) OR (erased_epoch > 0)))")
            if definitions != wanted or any(
                not row["convalidated"] or row["condeferrable"] or not row["enforced"] for row in constraints
            ):
                raise ValueError(ERROR)
            if table == BRANCHES:
                foreign_key = next(row for row in constraints if row["contype"] == "f")
                _require_fk_enforcement(conn, foreign_key)
            _require_policies(conn, relation["oid"], table)
            _require_indexes(conn, reference, relation["oid"], table)
            _require_guards(conn, relation["oid"], table, predecessor=predecessor)


def _require_fk_enforcement(conn: Any, foreign_key: Any) -> None:
    """Require all four internal enforcing members of the exact run/branch FK."""
    triggers = conn.execute(
        "SELECT t.tgrelid,t.tgconstrrelid,t.tgisinternal,t.tgenabled,t.tgtype,"
        "t.tgqual IS NULL AS unconditional,t.tgnargs,octet_length(t.tgargs) AS argument_bytes,"
        "t.tgattr::text AS columns,t.tgdeferrable,t.tginitdeferred,"
        "p.proname,p.pronargs,n.nspname FROM pg_trigger t "
        "JOIN pg_proc p ON p.oid=t.tgfoid JOIN pg_namespace n ON n.oid=p.pronamespace "
        "WHERE t.tgconstraint=%s",
        (foreign_key["oid"],),
    ).fetchall()
    child, parent = foreign_key["conrelid"], foreign_key["confrelid"]
    expected = {
        (child, parent, 5, "RI_FKey_check_ins"),
        (child, parent, 17, "RI_FKey_check_upd"),
        (parent, child, 9, "RI_FKey_cascade_del"),
        (parent, child, 17, "RI_FKey_noaction_upd"),
    }
    actual = {(row["tgrelid"], row["tgconstrrelid"], row["tgtype"], row["proname"]) for row in triggers}
    if len(triggers) != 4 or actual != expected:
        raise ValueError(ERROR)
    for row in triggers:
        if (
            not row["tgisinternal"]
            or row["tgenabled"] != "O"
            or not row["unconditional"]
            or row["tgnargs"] != 0
            or row["argument_bytes"] != 0
            or row["columns"] != ""
            or row["tgdeferrable"]
            or row["tginitdeferred"]
            or row["pronargs"] != 0
            or row["nspname"] != "pg_catalog"
        ):
            raise ValueError(ERROR)


def _require_policies(conn: Any, oid: int, table: str) -> None:
    """Require the exact existing owner predicates and policy roles."""
    policies = conn.execute(
        "SELECT polname,polcmd,polpermissive,polroles::text AS roles,pg_get_expr(polqual,polrelid) AS qual,pg_get_expr(polwithcheck,polrelid) AS checked FROM pg_policy WHERE polrelid=%s",
        (oid,),
    ).fetchall()
    predicate = (
        "(user_id = current_setting('app.current_user_id'::text, true))"
        if table == RUNS
        else "(EXISTS ( SELECT 1 FROM chat_macro_runs r WHERE ((r.run_id = chat_macro_run_branches.run_id) AND (r.user_id = current_setting('app.current_user_id'::text, true)))))"
    )
    if len(policies) != 1:
        raise ValueError(ERROR)
    row = policies[0]
    if (
        row["polname"],
        row["polcmd"],
        row["polpermissive"],
        row["roles"],
        _compact(row["qual"] or ""),
        _compact(row["checked"] or ""),
    ) != (table + "_owner", "*", True, "{0}", _compact(predicate), _compact(predicate)):
        raise ValueError(ERROR)


def _require_indexes(conn: Any, reference: Any, oid: int, table: str) -> None:
    """Compare valid keys and indexes with the historical macro catalog."""
    actual = conn.execute(
        "SELECT c.relname,i.indisunique,i.indisvalid,i.indisready,i.indisprimary,pg_get_indexdef(i.indexrelid) AS definition,pg_get_expr(i.indpred,i.indrelid) AS predicate FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid WHERE i.indrelid=%s",
        (oid,),
    ).fetchall()
    expected = {row[1]: row for row in reference.execute(f"PRAGMA index_list({table})") if row[3] != "pk"}
    others = [row for row in actual if not row["indisprimary"]]
    if {row["relname"] for row in others} != set(expected) or any(
        not row["indisvalid"] or not row["indisready"] for row in actual
    ):
        raise ValueError(ERROR)
    for row in others:
        name = row["relname"]
        columns = [column[2] for column in reference.execute(f"PRAGMA index_info({name})")]
        predicate = "(post_idempotency_key IS NOT NULL)" if "post_idempotency" in name else None
        if (
            row["indisunique"] != bool(expected[name][2])
            or row["predicate"] != predicate
            or f" USING btree ({', '.join(columns)})" not in row["definition"]
        ):
            raise ValueError(ERROR)


def _require_guards(conn: Any, oid: int, table: str, *, predecessor: bool) -> None:
    """Check enabled guard events and invoker function bodies exactly."""
    guards = conn.execute(
        "SELECT t.tgname,t.tgenabled,t.tgtype,t.tgqual IS NULL AS unconditional,t.tgnargs,t.tgattr::text AS columns,p.prosrc,p.prosecdef,p.proconfig IS NULL AS default_config,p.pronamespace=c.relnamespace AS same_schema,l.lanname FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_language l ON l.oid=p.prolang WHERE t.tgrelid=%s AND NOT t.tgisinternal",
        (oid,),
    ).fetchall()
    if predecessor:
        if guards:
            raise ValueError(ERROR)
        return
    branch = table == BRANCHES
    statement = macro_admission_statements(postgres=True)[4 if branch else 2]
    body = statement.split("$$")[1]
    wanted = "chat_macro_branch_admission_guard" if branch else "chat_macro_admission_guard"
    if len(guards) != 1:
        raise ValueError(ERROR)
    row = guards[0]
    if (
        row["tgname"],
        row["tgenabled"],
        row["tgtype"],
        row["unconditional"],
        row["tgnargs"],
        row["columns"],
        _compact(row["prosrc"]),
        row["prosecdef"],
        row["default_config"],
        row["same_schema"],
        row["lanname"],
    ) != (wanted, "O", 23 if branch else 31, True, 0, "", _compact(body), False, True, True, "plpgsql"):
        raise ValueError(ERROR)
