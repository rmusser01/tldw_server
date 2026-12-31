"""Schema owned by the native ChaCha database for conditional named workspace exchange."""

from __future__ import annotations


def statements(postgres: bool) -> tuple[str, ...]:
    """Create private account-scoped selections, native mappings, revision history and receipts."""
    key = "BIGSERIAL" if postgres else "INTEGER"
    random_head = "gen_random_uuid()::text" if postgres else "lower(hex(randomblob(16)))"
    tables = (
        "owned_workspace_stores",
        "owned_workspace_devices",
        "owned_workspace_items",
        "owned_workspace_changes",
        "owned_workspace_receipts",
    )
    ddl = (
        """CREATE TABLE owned_workspace_stores (
            owner_id TEXT PRIMARY KEY NOT NULL, generation TEXT NOT NULL
        )""",
        """CREATE TABLE owned_workspace_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id)
        )""",
        f"""CREATE TABLE owned_workspace_items (
            scan_id {key} PRIMARY KEY, owner_id TEXT NOT NULL, portable_id TEXT NOT NULL,
            native_id TEXT REFERENCES workspaces(id) ON DELETE SET NULL,
            initial_head TEXT NOT NULL DEFAULT ({random_head}),
            UNIQUE(owner_id,native_id), UNIQUE(owner_id,portable_id)
        )""",
        "CREATE INDEX owned_workspace_page ON owned_workspace_items(owner_id,scan_id)",
        f"""CREATE TABLE owned_workspace_changes (
            revision {key} PRIMARY KEY, owner_id TEXT NOT NULL, portable_id TEXT NOT NULL,
            head TEXT NOT NULL DEFAULT ({random_head}),
            UNIQUE(owner_id,portable_id,head),
            FOREIGN KEY(owner_id,portable_id) REFERENCES owned_workspace_items(owner_id,portable_id)
        )""",
        "CREATE INDEX owned_workspace_latest ON owned_workspace_changes(owner_id,portable_id,revision DESC)",
        """CREATE TABLE owned_workspace_receipts (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
            request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id)
        )""",
    )
    # A change back to earlier text still creates a new revision. Other native fields
    # and a NULL/empty description are deliberately invisible to the wire contract.
    # A SQLite library belongs to one owner, with legacy device labels in client_id.
    tenant = "owner_id=NEW.client_id AND " if postgres else ""
    capture = f"""INSERT INTO owned_workspace_changes(owner_id,portable_id)
                 SELECT owner_id, portable_id FROM owned_workspace_items
                 WHERE {tenant}native_id=NEW.id"""  # nosec B608 - fixed backend tenant clause
    when = """OLD.name IS DISTINCT FROM NEW.name
           OR COALESCE(OLD.description,'') IS DISTINCT FROM COALESCE(NEW.description,'')
           OR OLD.archived IS DISTINCT FROM NEW.archived OR OLD.deleted IS DISTINCT FROM NEW.deleted"""
    if not postgres:
        return (
            *ddl,
            f"""CREATE TRIGGER owned_workspace_revision AFTER UPDATE OF name,description,archived,deleted ON workspaces
                WHEN {when.replace("IS DISTINCT FROM", "IS NOT")} BEGIN {capture}; END""",
        )
    owner = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
    policies: list[str] = []
    for table in tables:
        policies.extend(
            (
                f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
                f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
                f"CREATE POLICY owned_workspace_tenant ON {table} USING ({owner}) WITH CHECK ({owner})",
            )
        )
    return (
        *ddl,
        *policies,
        f"""CREATE FUNCTION capture_owned_workspace_revision() RETURNS TRIGGER LANGUAGE plpgsql AS $$
                BEGIN {capture}; RETURN NEW; END $$""",
        f"""CREATE TRIGGER owned_workspace_revision AFTER UPDATE OF name,description,archived,deleted ON workspaces
                FOR EACH ROW WHEN ({when}) EXECUTE FUNCTION capture_owned_workspace_revision()""",
    )


def verify_sqlite(conn) -> None:
    """Current-version files must retain each mapping table, index and native trigger."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    for statement in statements(False):
        name = statement.split()[2]
        row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (name,)).fetchone()
        if row is None or row[0].split() != statement.split():
            raise SchemaError("Owned workspace SQLite schema is incomplete or changed.")


def verify_postgres(ctx, conn) -> None:
    """Require forced account policies and the active native change trigger before serving."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import SchemaError

    tables = (
        "owned_workspace_stores",
        "owned_workspace_devices",
        "owned_workspace_items",
        "owned_workspace_changes",
        "owned_workspace_receipts",
    )
    verify_tenant_policies(ctx, conn, tables, "owned_workspace_tenant")
    trigger = ctx.backend.execute(
        """SELECT EXISTS(SELECT 1 FROM pg_trigger t JOIN pg_proc f ON f.oid=t.tgfoid
           WHERE t.tgrelid=to_regclass('workspaces') AND t.tgname='owned_workspace_revision'
             AND t.tgenabled IN ('O','A') AND f.proname='capture_owned_workspace_revision'
             AND f.pronamespace=current_schema()::regnamespace AND NOT f.prosecdef)""",
        connection=conn,
    ).scalar
    if not trigger:
        raise SchemaError("Owned workspace PostgreSQL revision trigger is missing or changed.")


def verify_tenant_policies(ctx, conn, tables, policy_name: str) -> None:
    """Verify compulsory per-owner DML policies on each named exchange table."""
    from ..ChaChaNotes_DB import SchemaError

    rows = ctx.backend.execute(
        """SELECT c.relname,c.relrowsecurity,c.relforcerowsecurity,p.policyname,p.permissive,p.roles::text,p.cmd,p.qual,p.with_check
           FROM pg_class c LEFT JOIN pg_policies p ON p.tablename=c.relname AND p.schemaname=current_schema()
           WHERE c.relnamespace=current_schema()::regnamespace AND c.relname=ANY(%s)""",
        (list(tables),),
        connection=conn,
    ).rows
    normalize = ctx.normalize_postgres_catalog_expression
    policy = normalize("owner_id = NULLIF(current_setting('app.current_user_id', true), '')")
    if len(rows) != len(tables) or any(
        not row["relrowsecurity"]
        or not row["relforcerowsecurity"]
        or row["policyname"] != policy_name
        or row["permissive"] != "PERMISSIVE"
        or row["roles"] != "{public}"
        or row["cmd"] != "ALL"
        or normalize(row["qual"]) != policy
        or normalize(row["with_check"]) != policy
        for row in rows
    ):
        raise SchemaError("PostgreSQL tenant policies are missing or changed.")
