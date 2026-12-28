"""Native revision tracking, selection mode, and owner-private Research exchange records."""

from __future__ import annotations

TABLES = ("research_source_devices", "research_source_links", "research_source_heads", "research_source_receipts")


def statements(postgres: bool) -> tuple[str, ...]:
    random = "gen_random_uuid()::text" if postgres else "lower(hex(randomblob(16)))"
    setup = (
        "ALTER TABLE workspaces ADD COLUMN source_revision TEXT",
        "ALTER TABLE workspaces ADD COLUMN source_selection_explicit BOOLEAN NOT NULL DEFAULT FALSE",
        # Both expressions below are fixed by the migration backend.
        f"""UPDATE workspaces SET source_revision={random},source_selection_explicit=EXISTS(
                SELECT 1 FROM workspace_sources s WHERE s.workspace_id=workspaces.id AND NOT s.selected)
            WHERE EXISTS(SELECT 1 FROM workspace_sources s WHERE s.workspace_id=workspaces.id)""",  # nosec B608
        """CREATE TABLE research_source_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES owned_workspace_devices(owner_id,dataset_id,device_id)
        )""",
        """CREATE TABLE research_source_links (
            owner_id TEXT NOT NULL, portable_id TEXT NOT NULL, workspace_id TEXT NOT NULL,
            native_source TEXT, media_uuid TEXT NOT NULL, PRIMARY KEY(owner_id,portable_id),
            UNIQUE(owner_id,workspace_id,native_source)
        )""",
        """CREATE TABLE research_source_heads (
            owner_id TEXT NOT NULL, portable_workspace TEXT NOT NULL, head TEXT NOT NULL,
            PRIMARY KEY(owner_id,portable_workspace,head)
        )""",
        """CREATE TABLE research_source_receipts (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
            request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id)
        )""",
    )
    triggers: list[str] = []
    for event in ("insert", "update", "delete"):
        ref = "OLD" if event == "delete" else "NEW"
        mode = "" if event == "delete" else ",source_selection_explicit=(source_selection_explicit OR NOT NEW.selected)"
        body = f"UPDATE workspaces SET source_revision={random}{mode} WHERE id={ref}.workspace_id;"  # nosec B608
        if event == "delete":
            body += """ UPDATE research_source_links SET native_source=NULL
                        WHERE workspace_id=OLD.workspace_id AND native_source=OLD.id;"""
        when = ""
        clause = event.upper()
        if event == "update":
            clause += " OF position,selected,media_id"
            op = "IS DISTINCT FROM" if postgres else "IS NOT"
            when = (
                " WHEN ("
                + " OR ".join(f"OLD.{col} {op} NEW.{col}" for col in ("position", "selected", "media_id"))
                + ")"
            )
        name = "research_source_" + event
        trigger = f"CREATE TRIGGER {name} AFTER {clause} ON workspace_sources"
        if postgres:
            triggers.extend(
                (
                    f"CREATE FUNCTION {name}() RETURNS TRIGGER LANGUAGE plpgsql AS $$ BEGIN {body} RETURN {ref}; END $$",
                    f"{trigger} FOR EACH ROW{when} EXECUTE FUNCTION {name}()",
                )
            )
        else:
            triggers.append(f"{trigger}{when} BEGIN {body} END")
    if not postgres:
        return (*setup, *triggers)
    tenant = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
    return (
        *setup,
        *(
            stmt
            for table in TABLES
            for stmt in (
                f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
                f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
                f"CREATE POLICY research_source_tenant ON {table} USING ({tenant}) WITH CHECK ({tenant})",
            )
        ),
        *triggers,
    )


def verify_sqlite(conn) -> None:
    from ..ChaChaNotes_DB import SchemaError

    columns = {row[1] for row in conn.execute("PRAGMA table_info(workspaces)")}
    if not {"source_revision", "source_selection_explicit"} <= columns:
        raise SchemaError("Missing native Research source revision fields.")
    for stmt in statements(False):
        if stmt.startswith("CREATE "):
            row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (stmt.split()[2],)).fetchone()
            if row is None or stmt.split() != row[0].split():
                raise SchemaError("Incomplete native Research source schema.")


def verify_postgres(ctx, conn) -> None:
    from ..ChaChaNotes_DB import SchemaError
    from .owned_workspace_schema import verify_tenant_policies

    verify_tenant_policies(ctx, conn, TABLES, "research_source_tenant")
    found = ctx.backend.execute(
        """SELECT t.tgname FROM pg_trigger t JOIN pg_proc f ON f.oid=t.tgfoid
           WHERE t.tgrelid=to_regclass('workspace_sources') AND t.tgenabled IN ('O','A') AND f.proname=t.tgname
             AND f.pronamespace=current_schema()::regnamespace AND NOT f.prosecdef AND t.tgname=ANY(%s)""",
        (["research_source_insert", "research_source_update", "research_source_delete"],),
        connection=conn,
    ).rows
    if len(found) != 3:
        raise SchemaError("Missing native Research source revision triggers.")
