"""Transfer evidence for original native candidates, without a second claim or quota ledger."""

from __future__ import annotations

import os
from typing import Any

from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import _compact_sql

NATIVE_STORAGE_TABLES = ("native_chat_transfers",)


def native_storage_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Enforce immutable identity and monotonic evidence on both backends."""
    integer = "BIGINT" if postgres else "INTEGER"
    generation_check = (
        "attempt_generation >= 1" if postgres else "typeof(attempt_generation) = 'integer' AND attempt_generation >= 1"
    )
    user_check = "quota_user_id >= 1" if postgres else "typeof(quota_user_id) = 'integer' AND quota_user_id >= 1"
    checkpoint_count_check = (
        "journal_frame_count >= 7"
        if postgres
        else "typeof(journal_frame_count) = 'integer' AND journal_frame_count >= 7"
    )
    checkpoint_digest_check = (
        "journal_head_digest ~ '^[0-9a-f]{64}$'"
        if postgres
        else "length(journal_head_digest) = 64 AND journal_head_digest NOT GLOB '*[^0-9a-f]*'"
    )
    ddl = f"""CREATE TABLE native_chat_transfers (
        client_id TEXT NOT NULL, candidate_id TEXT NOT NULL,
        attempt_generation {integer} NOT NULL CHECK ({generation_check}),
        quota_user_id {integer} NOT NULL CHECK ({user_check}), quota_user_pool_id TEXT NOT NULL,
        physical_authority_id TEXT NOT NULL, root_generation TEXT NOT NULL, host_id TEXT NOT NULL,
        storage_namespace_id TEXT NOT NULL, upload_id TEXT NOT NULL, storage_key TEXT NOT NULL,
        transfer_json TEXT NOT NULL, transfer_digest TEXT NOT NULL, quota_reservation_key TEXT NOT NULL,
        authority_snapshot_json TEXT NOT NULL, authority_snapshot_digest TEXT NOT NULL,
        physical_registration_json TEXT, physical_registration_digest TEXT,
        journal_frame_count {integer}, journal_head_digest TEXT,
        reserve_ack_json TEXT, prepared_proof_json TEXT, removal_proof_json TEXT, release_ack_json TEXT,
        blocker_code TEXT CHECK (blocker_code IS NULL OR blocker_code IN (
            'native_authority_unavailable', 'native_physical_registration_unsealed',
            'native_file_lifecycle_unqualified', 'native_storage_identity_mismatch')),
        updated_at TEXT NOT NULL,
        PRIMARY KEY(client_id, candidate_id, attempt_generation),
        UNIQUE(physical_authority_id, root_generation, storage_namespace_id),
        UNIQUE(physical_authority_id, root_generation, upload_id),
        FOREIGN KEY(client_id, candidate_id, attempt_generation)
            REFERENCES native_chat_asset_candidates(client_id, candidate_id, attempt_generation),
        CHECK ((physical_registration_json IS NULL) = (physical_registration_digest IS NULL)),
        CHECK ((journal_frame_count IS NULL) = (journal_head_digest IS NULL)),
        CHECK (journal_frame_count IS NULL OR ({checkpoint_count_check})),
        CHECK (journal_head_digest IS NULL OR ({checkpoint_digest_check})),
        CHECK (journal_frame_count IS NULL OR physical_registration_json IS NOT NULL),
        CHECK (physical_registration_json IS NULL OR reserve_ack_json IS NOT NULL),
        CHECK (prepared_proof_json IS NULL OR physical_registration_json IS NOT NULL),
        CHECK (removal_proof_json IS NULL OR physical_registration_json IS NOT NULL),
        CHECK (release_ack_json IS NULL OR removal_proof_json IS NOT NULL)
    )"""
    immutable = (
        "client_id",
        "candidate_id",
        "attempt_generation",
        "quota_user_id",
        "quota_user_pool_id",
        "physical_authority_id",
        "root_generation",
        "host_id",
        "storage_namespace_id",
        "upload_id",
        "storage_key",
        "transfer_json",
        "transfer_digest",
        "quota_reservation_key",
        "authority_snapshot_json",
        "authority_snapshot_digest",
    )
    evidence = (
        "physical_registration_json",
        "physical_registration_digest",
        "reserve_ack_json",
        "prepared_proof_json",
        "removal_proof_json",
        "release_ack_json",
    )
    different = "IS DISTINCT FROM" if postgres else "IS NOT"
    condition = " OR ".join(
        [f"NEW.{field} {different} OLD.{field}" for field in immutable]
        + [f"(OLD.{field} IS NOT NULL AND NEW.{field} {different} OLD.{field})" for field in evidence]
        + [
            "(OLD.removal_proof_json IS NOT NULL AND OLD.prepared_proof_json IS NULL AND NEW.prepared_proof_json IS NOT NULL)",
            "(OLD.journal_frame_count IS NULL AND NEW.journal_frame_count IS NOT NULL AND OLD.physical_registration_json IS NOT NULL)",
            "(OLD.journal_frame_count IS NOT NULL AND (NEW.journal_frame_count IS NULL OR "
            "(NEW.journal_frame_count <> OLD.journal_frame_count AND NEW.journal_frame_count <> OLD.journal_frame_count + 1) OR "
            f"(NEW.journal_frame_count = OLD.journal_frame_count AND NEW.journal_head_digest {different} OLD.journal_head_digest)))",
            f"(OLD.removal_proof_json IS NOT NULL AND NEW.journal_frame_count {different} OLD.journal_frame_count)",
        ]
    )
    if postgres:
        guards = (
            f"""CREATE FUNCTION native_chat_transfer_immutable() RETURNS TRIGGER AS $$
            BEGIN IF {condition} THEN RAISE EXCEPTION 'native_transfer_immutable'; END IF;
            RETURN NEW; END; $$ LANGUAGE plpgsql""",
            "CREATE TRIGGER native_chat_transfer_immutable BEFORE UPDATE ON native_chat_transfers "
            "FOR EACH ROW EXECUTE FUNCTION native_chat_transfer_immutable()",
            """CREATE FUNCTION native_chat_transfer_permanent() RETURNS TRIGGER AS $$
            BEGIN RAISE EXCEPTION 'native_transfer_immutable'; END; $$ LANGUAGE plpgsql""",
            "CREATE TRIGGER native_chat_transfer_permanent BEFORE DELETE ON native_chat_transfers "
            "FOR EACH ROW EXECUTE FUNCTION native_chat_transfer_permanent()",
        )
    else:
        guards = (
            f"""CREATE TRIGGER native_chat_transfer_immutable BEFORE UPDATE ON native_chat_transfers
            WHEN {condition} BEGIN SELECT RAISE(ABORT, 'native_transfer_immutable'); END""",
            """CREATE TRIGGER native_chat_transfer_permanent BEFORE DELETE ON native_chat_transfers
            BEGIN SELECT RAISE(ABORT, 'native_transfer_immutable'); END""",
            # REPLACE can delete conflicts without DELETE triggers when recursion is off.
            """CREATE TRIGGER native_chat_transfer_insert_conflict BEFORE INSERT ON native_chat_transfers
            WHEN EXISTS (SELECT 1 FROM native_chat_transfers WHERE
                (client_id = NEW.client_id AND candidate_id = NEW.candidate_id
                    AND attempt_generation = NEW.attempt_generation)
                OR (physical_authority_id = NEW.physical_authority_id AND root_generation = NEW.root_generation
                    AND (storage_namespace_id = NEW.storage_namespace_id OR upload_id = NEW.upload_id)))
            BEGIN SELECT RAISE(ABORT, 'native_transfer_immutable'); END""",
        )
    return (ddl, *guards)


def require_native_storage_catalog(
    conn: Any, *, postgres: bool, settled: bool = False, schema: str | None = None,
) -> None:
    """Inspect installed protections on this caller connection, without repair/cache.

    A version marker alone never qualifies native storage. Missing or changed
    objects deny native operations while ordinary legacy DB reads remain usable.
    """
    statements = native_storage_schema_statements(postgres=postgres)
    if not postgres:
        # Unqualified lifecycle SQL resolves TEMP before the persistent catalog.
        if (
            conn.execute(
                "SELECT 1 FROM temp.sqlite_master WHERE name = ? COLLATE NOCASE AND type IN ('table', 'view')",
                ("native_chat_transfers",),
            ).fetchone()
            is not None
        ):
            raise ValueError("native_file_lifecycle_unqualified")
        installed = {
            row["name"]: _compact_sql(row["sql"] or "")
            for row in conn.execute(
                "SELECT name, sql FROM main.sqlite_master WHERE tbl_name = ? AND type IN ('table', 'trigger')",
                ("native_chat_transfers",),
            ).fetchall()
        }
        expected = dict(
            zip(
                (
                    "native_chat_transfers",
                    "native_chat_transfer_immutable",
                    "native_chat_transfer_permanent",
                    "native_chat_transfer_insert_conflict",
                ),
                map(_compact_sql, statements),
                strict=True,
            )
        )
        if settled:
            from .native_settlement_schema import native_settlement_schema_statements

            for statement in native_settlement_schema_statements(postgres=False):
                parts = statement.split()
                if parts[:2] == ["CREATE", "TRIGGER"] and " ON native_chat_transfers " in statement:
                    expected[parts[2]] = _compact_sql(statement)
        if (
            installed != expected
            or conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1
            or conn.execute("PRAGMA ignore_check_constraints").fetchone()[0] != 0
        ):
            raise ValueError("native_file_lifecycle_unqualified")
        return

    relation = conn.execute(
        "SELECT oid, relkind, relrowsecurity, relforcerowsecurity FROM pg_class "
        "WHERE oid = to_regclass('native_chat_transfers')"
    ).fetchone()
    if (
        relation is None
        or relation["relkind"] != "r"
        or not relation["relrowsecurity"]
        or not relation["relforcerowsecurity"]
    ):
        raise ValueError("native_file_lifecycle_unqualified")
    oid = relation["oid"]
    # Read the exact declared columns; regex applies only to our fixed DDL above.
    import re

    expected_columns = [
        (name, kind.lower(), bool(required))
        for name, kind, required in re.findall(r"(\w+)\s+(TEXT|BIGINT)( NOT NULL)?", statements[0])
    ]
    columns = conn.execute(
        "SELECT attname, format_type(atttypid, atttypmod) AS kind, attnotnull FROM pg_attribute "
        "WHERE attrelid = %s AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
        (oid,),
    ).fetchall()
    if [(row["attname"], row["kind"], row["attnotnull"]) for row in columns] != expected_columns:
        raise ValueError("native_file_lifecycle_unqualified")
    constraints = conn.execute(
        "SELECT pg_get_constraintdef(c.oid) AS definition, c.convalidated, c.condeferrable, "
        "COALESCE(i.indisvalid AND i.indisready, true) AS index_valid FROM pg_constraint c "
        "LEFT JOIN pg_index i ON i.indexrelid = c.conindid "
        "WHERE c.conrelid = %s AND c.contype IN ('p', 'u', 'f', 'c')",
        (oid,),
    ).fetchall()
    expected_constraints = {
        "PRIMARY KEY (client_id, candidate_id, attempt_generation)",
        "UNIQUE (physical_authority_id, root_generation, storage_namespace_id)",
        "UNIQUE (physical_authority_id, root_generation, upload_id)",
        "FOREIGN KEY (client_id, candidate_id, attempt_generation) REFERENCES native_chat_asset_candidates(client_id, candidate_id, attempt_generation)",
        "CHECK ((attempt_generation >= 1))",
        "CHECK ((quota_user_id >= 1))",
        "CHECK (((physical_registration_json IS NULL) = (physical_registration_digest IS NULL)))",
        "CHECK (((journal_frame_count IS NULL) = (journal_head_digest IS NULL)))",
        "CHECK (((journal_frame_count IS NULL) OR (journal_frame_count >= 7)))",
        "CHECK (((journal_head_digest IS NULL) OR (journal_head_digest ~ '^[0-9a-f]{64}$'::text)))",
        "CHECK (((journal_frame_count IS NULL) OR (physical_registration_json IS NOT NULL)))",
        "CHECK (((physical_registration_json IS NULL) OR (reserve_ack_json IS NOT NULL)))",
        "CHECK (((prepared_proof_json IS NULL) OR (physical_registration_json IS NOT NULL)))",
        "CHECK (((removal_proof_json IS NULL) OR (physical_registration_json IS NOT NULL)))",
        "CHECK (((release_ack_json IS NULL) OR (removal_proof_json IS NOT NULL)))",
        "CHECK (((blocker_code IS NULL) OR (blocker_code = ANY (ARRAY['native_authority_unavailable'::text, 'native_physical_registration_unsealed'::text, 'native_file_lifecycle_unqualified'::text, 'native_storage_identity_mismatch'::text]))))",
    }
    if {_compact_sql(row["definition"]) for row in constraints} != set(map(_compact_sql, expected_constraints)) or any(
        not row["convalidated"] or row["condeferrable"] or not row["index_valid"] for row in constraints
    ):
        raise ValueError("native_file_lifecycle_unqualified")
    triggers = conn.execute(
        "SELECT t.tgname, t.tgtype, t.tgenabled, t.tgqual IS NULL AS unconditional, t.tgnargs, t.tgattr::text AS columns, "
        "p.proname, p.prosrc, p.prosecdef, p.proconfig IS NULL AS default_config, "
        "p.pronamespace = c.relnamespace AS same_schema, l.lanname "
        "FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid "
        "JOIN pg_language l ON l.oid = p.prolang JOIN pg_class c ON c.oid = t.tgrelid "
        "WHERE t.tgrelid = %s AND NOT t.tgisinternal",
        (oid,),
    ).fetchall()
    expected_guards = {
        "native_chat_transfer_immutable": (19, _compact_sql(statements[1].split("$$")[1])),
        "native_chat_transfer_permanent": (11, _compact_sql(statements[3].split("$$")[1])),
    }
    if settled:
        from .native_settlement_schema import native_settlement_schema_statements

        replacement = native_settlement_schema_statements(postgres=True, schema=schema)[0]
        expected_guards["native_chat_transfer_permanent"] = (11, _compact_sql(replacement.split("$$")[1]))
    if len(triggers) != 2:
        raise ValueError("native_file_lifecycle_unqualified")
    for row in triggers:
        if (
            expected_guards.get(row["tgname"]) != (row["tgtype"], _compact_sql(row["prosrc"]))
            or row["proname"] != row["tgname"]
            or row["tgenabled"] != "O"
            or not row["unconditional"]
            or row["tgnargs"] != 0
            or row["columns"] != ""
            or row["prosecdef"]
            or not row["default_config"]
            or not row["same_schema"]
            or row["lanname"] != "plpgsql"
        ):
            raise ValueError("native_file_lifecycle_unqualified")
    if conn.execute(
        "SELECT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid = %s AND tgenabled <> 'O') "
        "OR current_setting('session_replication_role') <> 'origin' AS bypass",
        (oid,),
    ).fetchone()["bypass"]:
        raise ValueError("native_file_lifecycle_unqualified")
    _require_native_owner_policy(conn, oid, "native_chat_transfers")


def _configured_inventory_roles() -> set[str]:
    """Use only explicitly enabled and allowlisted inventory roles."""
    if os.getenv("TLDW_CONTENT_PG_ROLE_SWITCH", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return set()
    return {role.strip() for role in os.getenv("TLDW_CONTENT_PG_ROLE_WHITELIST", "").split(",") if role.strip()}


def _require_native_owner_policy(conn: Any, oid: int, table: str, *, inventory_role: str | None = None) -> None:
    """Recognize only direct owner RLS plus one configured exact-role SELECT."""
    policies = conn.execute(
        "SELECT polname, polcmd, polpermissive, polroles::text AS roles, current_user::text AS effective, "
        "r.oid AS role_oid, r.rolname::text AS role_name, r.rolcanlogin, r.rolsuper, r.rolbypassrls, "
        "pg_get_expr(polqual, polrelid) AS qual, pg_get_expr(polwithcheck, polrelid) AS checked "
        "FROM pg_policy p LEFT JOIN pg_roles r ON r.oid=p.polroles[1] WHERE polrelid = %s",
        (oid,),
    ).fetchall()
    owner = [row for row in policies if row["polname"] == table + "_owner"]
    predicate = _compact_sql("(client_id = current_setting('app.current_user_id'::text, true))")
    if (
        len(owner) != 1
        or owner[0]["polcmd"] != "*"
        or not owner[0]["polpermissive"]
        or owner[0]["roles"] != "{0}"
        or _compact_sql(owner[0]["qual"] or "") != predicate
        or _compact_sql(owner[0]["checked"] or "") != predicate
    ):
        raise ValueError("native_file_lifecycle_unqualified")
    extras = [row for row in policies if row["polname"] != table + "_owner"]
    if not extras and inventory_role is None:
        return
    if len(extras) != 1:
        raise ValueError("native_file_lifecycle_unqualified")
    policy = extras[0]
    role = policy["role_name"]
    if (
        role not in _configured_inventory_roles()
        or policy["rolcanlogin"] is not False or policy["rolsuper"] is not False or policy["rolbypassrls"] is not False
        or policy["polname"] != table + "_inventory" or policy["polcmd"] != "r"
        or not policy["polpermissive"] or policy["checked"] is not None
        or policy["roles"] != "{" + str(policy["role_oid"]) + "}"
        or (inventory_role is None and policy["effective"] == role)
        or (inventory_role is not None and (role != inventory_role or policy["effective"] != role))
    ):
        raise ValueError("native_file_lifecycle_unqualified")
    literal = "'" + role.replace("'", "''") + "'"
    if policy["qual"] != "((CURRENT_USER)::text = " + literal + "::text)":
        raise ValueError("native_file_lifecycle_unqualified")
