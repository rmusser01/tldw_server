"""Per-owner Research Chat enrollment, thread identities, observed revisions and receipts."""

TABLES = (
    "research_chat_devices",
    "research_chat_items",
    "research_chat_heads",
    "research_chat_receipts",
)


def statements(postgres: bool) -> tuple[str, ...]:
    """Keep message bodies and native startup data out of the sync ledger."""
    key = "BIGSERIAL" if postgres else "INTEGER"
    ddl = [
        """CREATE TABLE research_chat_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES owned_workspace_devices(owner_id,dataset_id,device_id)
        )""",
        f"""CREATE TABLE research_chat_items (
            scan_id {key} PRIMARY KEY, owner_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
            portable_workspace TEXT NOT NULL, incarnation TEXT NOT NULL, portable_id TEXT,
            UNIQUE(owner_id,conversation_id), UNIQUE(owner_id,portable_id),
            FOREIGN KEY(owner_id,portable_workspace) REFERENCES owned_workspace_items(owner_id,portable_id)
        )""",
        "CREATE INDEX research_chat_page ON research_chat_items(owner_id,scan_id)",
        """CREATE TABLE research_chat_heads (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            portable_id TEXT NOT NULL, head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,portable_id,head),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES research_chat_devices(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,portable_id) REFERENCES research_chat_items(owner_id,portable_id)
        )""",
        """CREATE TABLE research_chat_receipts (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
            request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id)
        )""",
    ]
    if postgres:
        tenant = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
        for table in TABLES:
            ddl.extend(
                (
                    f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
                    f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
                    f"CREATE POLICY research_chat_tenant ON {table} USING ({tenant}) WITH CHECK ({tenant})",
                )
            )
    return tuple(ddl)


def verify_sqlite(conn) -> None:
    from ..ChaChaNotes_DB import SchemaError

    for sql in statements(False):
        row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (sql.split()[2],)).fetchone()
        if not row or row[0].split() != sql.split():
            raise SchemaError("Incomplete Research Chat schema")


def verify_postgres(ctx, conn) -> None:
    from .owned_workspace_schema import verify_tenant_policies

    verify_tenant_policies(ctx, conn, TABLES, "research_chat_tenant")
