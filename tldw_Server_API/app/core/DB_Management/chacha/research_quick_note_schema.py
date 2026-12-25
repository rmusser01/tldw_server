"""Owner-scoped Quick Notes enrollment, native links, revision history, and acknowledgements."""

TABLES = (
    "research_quick_note_devices",
    "research_quick_note_links",
    "research_quick_note_heads",
    "research_quick_note_receipts",
    "research_quick_note_browser_receipts",
)


def statements(postgres: bool) -> tuple[str, ...]:
    setup = (
        """CREATE TABLE research_quick_note_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES owned_workspace_devices(owner_id,dataset_id,device_id)
        )""",
        """CREATE TABLE research_quick_note_links (
            owner_id TEXT NOT NULL, workspace_id TEXT NOT NULL, native_note INTEGER NOT NULL,
            note_id TEXT NOT NULL, tags_json TEXT NOT NULL DEFAULT '[]', sources_json TEXT NOT NULL DEFAULT '[]',
            messages_json TEXT NOT NULL DEFAULT '[]', PRIMARY KEY(owner_id,workspace_id,note_id),
            UNIQUE(owner_id,workspace_id,native_note)
        )""",
        """CREATE INDEX research_quick_note_target ON research_quick_note_links(owner_id,note_id)""",
        """CREATE TABLE research_quick_note_heads (
            owner_id TEXT NOT NULL, portable_workspace TEXT NOT NULL, head TEXT NOT NULL,
            PRIMARY KEY(owner_id,portable_workspace,head)
        )""",
        """CREATE TABLE research_quick_note_receipts (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
            request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id)
        )""",
        """CREATE TABLE research_quick_note_browser_receipts (
            owner_id TEXT NOT NULL, operation_id TEXT NOT NULL, workspace_id TEXT NOT NULL,
            note_id TEXT NOT NULL, fingerprint TEXT NOT NULL, PRIMARY KEY(owner_id,operation_id)
        )""",
        "ALTER TABLE workspaces ADD COLUMN quick_note_revision TEXT",
    )
    random = "gen_random_uuid()::text" if postgres else "lower(hex(randomblob(16)))"
    extra: list[str] = []
    for table in ("workspace_notes", "research_quick_note_links"):
        for event in ("insert", "update", "delete"):
            ref = "OLD" if event == "delete" else "NEW"
            name = f"quick_note_{table}_{event}"
            body = f"UPDATE workspaces SET quick_note_revision={random} WHERE id={ref}.workspace_id;"  # nosec B608
            trigger = f"CREATE TRIGGER {name} AFTER {event.upper()} ON {table}"
            if postgres:
                extra.extend(
                    (
                        f"CREATE FUNCTION {name}() RETURNS TRIGGER LANGUAGE plpgsql AS $$ BEGIN {body} RETURN {ref}; END $$",
                        f"{trigger} FOR EACH ROW EXECUTE FUNCTION {name}()",
                    )
                )
            else:
                extra.append(f"{trigger} BEGIN {body} END")
    if postgres:
        tenant = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
        for table in TABLES:
            extra.extend(
                (
                    f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
                    f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
                    f"CREATE POLICY research_quick_note_tenant ON {table} USING ({tenant}) WITH CHECK ({tenant})",
                )
            )
    return (*setup, *extra)


def verify_sqlite(conn):
    from ..ChaChaNotes_DB import SchemaError

    if "quick_note_revision" not in {row[1] for row in conn.execute("PRAGMA table_info(workspaces)")}:
        raise SchemaError("Missing workspace Quick Notes revision")
    for sql in statements(False):
        if sql.startswith("CREATE "):
            row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (sql.split()[2],)).fetchone()
            if not row or row[0].split() != sql.split():
                raise SchemaError("Incomplete workspace Quick Notes schema")


def verify_postgres(ctx, conn):
    from ..ChaChaNotes_DB import SchemaError
    from .owned_workspace_schema import verify_tenant_policies

    verify_tenant_policies(ctx, conn, TABLES, "research_quick_note_tenant")
    names = [s.split()[2] for s in statements(True) if s.startswith("CREATE TRIGGER")]
    rows = ctx.backend.execute(
        """SELECT tgname FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid WHERE t.tgenabled IN ('O','A')
           AND t.tgname=p.proname AND NOT p.prosecdef AND p.pronamespace=current_schema()::regnamespace
           AND t.tgrelid IN ('workspace_notes'::regclass,'research_quick_note_links'::regclass) AND t.tgname=ANY(%s)""",
        (names,),
        connection=conn,
    ).rows
    if len(rows) != len(names):
        raise SchemaError("Missing workspace Quick Notes triggers")
