"""Additive ChaCha guards for a verified original candidate settlement."""

from __future__ import annotations

from typing import Any

SQLITE_SETTLEMENT_VERSION = 94
POSTGRES_SETTLEMENT_VERSION = 100
SETTLEMENT_MARKER = "native_chat_candidate_terminal_insert"


def settled_transfer_delete_check(*, postgres: bool, schema: str | None = None) -> str:
    prefix = '"' + (schema or "public").replace('"', '""') + '".' if postgres else ""
    return f"""OLD.removal_proof_json IS NULL OR OLD.release_ack_json IS NULL OR NOT EXISTS (
        SELECT 1 FROM {prefix}native_chat_asset_candidates c JOIN {prefix}native_chat_operations o
          ON o.client_id=c.client_id AND o.operation_kind=c.operation_kind AND o.operation_id=c.operation_id
        JOIN {prefix}native_chat_erased_keys k ON k.client_id=o.client_id
          AND k.operation_kind=o.operation_kind AND k.operation_id=o.operation_id
        JOIN {prefix}native_chat_erasure_settlements s ON s.client_id=c.client_id AND s.candidate_id=c.candidate_id
          AND s.attempt_generation=c.attempt_generation AND s.owner_namespace_id=o.admission_namespace_id
        JOIN {prefix}native_chat_owner_lifecycle l ON l.client_id=s.client_id AND l.owner_namespace_id=s.owner_namespace_id
          AND l.admission_epoch=s.closed_epoch AND l.state='erasing'
        JOIN {prefix}native_chat_erasure_epochs e ON e.client_id=s.client_id AND e.closed_epoch=s.closed_epoch
          AND e.owner_namespace_id=s.owner_namespace_id AND e.phase='redact_settled'
        WHERE c.client_id=OLD.client_id AND c.candidate_id=OLD.candidate_id AND c.attempt_generation=OLD.attempt_generation
          AND c.state='discarded' AND c.storage_namespace_id=OLD.storage_namespace_id AND c.upload_id=OLD.upload_id
          AND o.admission_epoch < s.closed_epoch AND s.physical_erased AND s.quota_erased
          AND s.quota_reservation_key=OLD.quota_reservation_key AND s.user_pool_id=OLD.quota_user_pool_id
          AND s.authority_id=OLD.physical_authority_id AND s.root_generation=OLD.root_generation AND s.host_id=OLD.host_id
          AND s.namespace_id=OLD.storage_namespace_id AND s.upload_id=OLD.upload_id
          AND EXISTS (SELECT 1 FROM {prefix}native_chat_erasure_requests r WHERE r.client_id=e.client_id
                      AND r.owner_namespace_id=e.owner_namespace_id AND r.closed_epoch=e.closed_epoch)
          AND NOT EXISTS (SELECT 1 FROM {prefix}conversations h WHERE h.client_id=o.client_id
                          AND h.native_creation_operation_kind=o.operation_kind AND h.native_creation_operation_id=o.operation_id)
          AND NOT EXISTS (SELECT 1 FROM {prefix}native_chat_asset_claims a WHERE a.client_id=c.client_id
                          AND a.candidate_id=c.candidate_id AND a.state='live'))"""  # nosec B608 # fixed relation names, quoted schema


def native_settlement_schema_statements(*, postgres: bool, schema: str | None = None) -> tuple[str, ...]:
    """Install the narrower DELETE authority and permanently burn physical aliases."""
    prefix = '"' + (schema or "public").replace('"', '""') + '".' if postgres else ""
    check = settled_transfer_delete_check(postgres=postgres, schema=schema)
    statements: tuple[str, ...] = (
        f"CREATE OR REPLACE FUNCTION native_chat_transfer_permanent() RETURNS TRIGGER AS $$ "
        f"BEGIN IF {check} THEN RAISE EXCEPTION 'native_transfer_immutable'; END IF; RETURN OLD; END; $$ LANGUAGE plpgsql",
    ) if postgres else (
        "DROP TRIGGER native_chat_transfer_permanent",
        f"CREATE TRIGGER native_chat_transfer_permanent BEFORE DELETE ON native_chat_transfers "
        f"WHEN {check} BEGIN SELECT RAISE(ABORT, 'native_transfer_immutable'); END",
    )
    for event in ("INSERT", "UPDATE"):
        name = f"native_chat_candidate_terminal_{event.lower()}"

        def already_erased(row: str) -> str:
            return (
                f"EXISTS (SELECT 1 FROM {prefix}native_chat_erasure_settlements s WHERE s.client_id={row}.client_id "  # nosec B608 # quoted schema, fixed row alias
                f"AND (s.candidate_id={row}.candidate_id OR s.namespace_id={row}.storage_namespace_id OR s.upload_id={row}.upload_id))"
            )

        condition = already_erased("NEW")
        if event == "UPDATE":
            condition += " OR " + already_erased("OLD")
        if postgres:
            statements += (
                f"CREATE FUNCTION {name}() RETURNS TRIGGER AS $$ BEGIN IF {condition} THEN "
                "RAISE EXCEPTION 'native_asset_erased'; END IF; RETURN NEW; END; $$ LANGUAGE plpgsql",
                f"CREATE TRIGGER {name} BEFORE {event} ON native_chat_asset_candidates FOR EACH ROW EXECUTE FUNCTION {name}()",
            )
        else:
            statements += (
                f"CREATE TRIGGER {name} BEFORE {event} ON native_chat_asset_candidates WHEN {condition} "
                "BEGIN SELECT RAISE(ABORT, 'native_asset_erased'); END",
            )
    if not postgres:
        for table, error in (
            ("native_chat_transfers", "native_transfer_immutable"),
            ("native_chat_erasure_settlements", "native_erasure_identity_immutable"),
            ("native_chat_erased_keys", "native_erasure_identity_immutable"),
        ):
            statements += (
                f"CREATE TRIGGER {table}_rowid_insert BEFORE INSERT ON {table} "
                f"WHEN EXISTS (SELECT 1 FROM {table} r WHERE r.rowid=NEW.rowid) "  # nosec B608 # fixed table
                f"BEGIN SELECT RAISE(ABORT, '{error}'); END",
                f"CREATE TRIGGER {table}_rowid_update BEFORE UPDATE ON {table} WHEN NEW.rowid IS NOT OLD.rowid "
                f"BEGIN SELECT RAISE(ABORT, '{error}'); END",
            )
    return statements


def has_native_settlement_catalog(conn: Any, *, postgres: bool, schema: str | None = None) -> bool:
    """Recognize the additive generation before qualifying its complete DDL."""
    if postgres:
        return conn.execute(
            "SELECT 1 FROM pg_trigger WHERE tgrelid=to_regclass(%s) AND tgname=%s AND NOT tgisinternal",
            (f"{schema}.native_chat_asset_candidates" if schema else "native_chat_asset_candidates", SETTLEMENT_MARKER),
        ).fetchone() is not None
    return conn.execute(
        "SELECT 1 FROM main.sqlite_master WHERE type='trigger' AND name=?", (SETTLEMENT_MARKER,),
    ).fetchone() is not None


def install_native_settlement_catalog(conn: Any, *, postgres: bool) -> None:
    """Migrate an exact deployed predecessor and verify the new generation in-place."""
    from .native_catalog_convergence import qualify_chat_catalogs

    if postgres:
        conn = getattr(conn, "_connection", conn)
    if has_native_settlement_catalog(conn, postgres=postgres):
        raise ValueError("native_settlement_catalog_already_installed")
    qualify_chat_catalogs(conn, postgres=postgres, require_erasure=True)
    schema = conn.execute("SELECT current_schema() AS name").fetchone()["name"] if postgres else None
    for statement in native_settlement_schema_statements(postgres=postgres, schema=schema):
        conn.execute(statement)
    qualify_chat_catalogs(conn, postgres=postgres, require_erasure=True, require_settlement=True)


def require_native_settlement_postgres_triggers(conn: Any, *, schema: str) -> None:
    """Require the actual same-schema trigger functions, not equal-looking sibling names."""
    from .native_storage_schema import _compact_sql

    declarations = native_settlement_schema_statements(postgres=True, schema=schema)
    guards = {
        statement.split()[2].split("(")[0]: _compact_sql(statement.split("$$")[1])
        for statement in declarations if statement.startswith("CREATE FUNCTION ")
    }
    rows = conn.execute(
        """SELECT t.tgname,t.tgtype,t.tgenabled,t.tgqual IS NULL AS unconditional,t.tgnargs,t.tgattr::text AS columns,
                  p.proname,p.prosrc,p.prosecdef,p.proconfig IS NULL AS default_config,
                  p.pronamespace=c.relnamespace AS same_schema,l.lanname
           FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid JOIN pg_class c ON c.oid=t.tgrelid
           JOIN pg_language l ON l.oid=p.prolang WHERE c.oid=to_regclass('native_chat_asset_candidates')
             AND c.relnamespace=%s::regnamespace AND NOT t.tgisinternal""", (schema,),
    ).fetchall()
    if {row["tgname"] for row in rows} != set(guards) or any(
        row["tgtype"] != (7 if row["tgname"] == SETTLEMENT_MARKER else 19)
        or guards[row["tgname"]] != _compact_sql(row["prosrc"])
        or row["proname"] != row["tgname"] or row["tgenabled"] != "O" or not row["unconditional"]
        or row["tgnargs"] != 0 or row["columns"] or row["prosecdef"] or not row["default_config"]
        or not row["same_schema"] or row["lanname"] != "plpgsql"
        for row in rows
    ):
        raise ValueError("native_file_lifecycle_unqualified")
