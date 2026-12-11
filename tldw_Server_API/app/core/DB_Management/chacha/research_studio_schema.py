"""Owner-scoped Studio enrollment, immutable portable identities, observed heads and receipts."""

TABLES = tuple("research_studio_" + name for name in ("devices", "items", "heads", "receipts"))


def statements(postgres: bool) -> tuple[str, ...]:
    """Retire a hard-deleted artifact's mapping even if its local ID is later reused."""
    key = "BIGSERIAL" if postgres else "INTEGER"
    ddl = [
        """CREATE TABLE research_studio_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES owned_workspace_devices(owner_id,dataset_id,device_id)
        )""",
        f"""CREATE TABLE research_studio_items (
            scan_id {key} PRIMARY KEY, owner_id TEXT NOT NULL, portable_id TEXT NOT NULL,
            portable_workspace TEXT NOT NULL, native_workspace TEXT, native_id TEXT,
            state_hash TEXT, current_head TEXT,
            UNIQUE(owner_id,portable_id), UNIQUE(owner_id,native_workspace,native_id),
            FOREIGN KEY(owner_id,portable_workspace) REFERENCES owned_workspace_items(owner_id,portable_id),
            FOREIGN KEY(native_workspace,native_id) REFERENCES workspace_artifacts(workspace_id,id) ON DELETE SET NULL
        )""",
        "CREATE INDEX research_studio_page ON research_studio_items(owner_id,scan_id)",
        """CREATE TABLE research_studio_heads (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            portable_id TEXT NOT NULL, head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,portable_id,head),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES research_studio_devices(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,portable_id) REFERENCES research_studio_items(owner_id,portable_id)
        )""",
        """CREATE TABLE research_studio_receipts (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
            request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES research_studio_devices(owner_id,dataset_id,device_id)
        )""",
    ]
    if postgres:
        tenant = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
        for table in TABLES:
            ddl.extend(
                (
                    f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
                    f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
                    f"CREATE POLICY research_studio_tenant ON {table} USING ({tenant}) WITH CHECK ({tenant})",
                )
            )
    return tuple(ddl)


def verify_sqlite(conn) -> None:
    """Refuse a missing or altered sync ledger on reopen."""
    from ..ChaChaNotes_DB import SchemaError

    for sql in statements(False):
        row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (sql.split()[2],)).fetchone()
        if not row or row[0].split() != sql.split():
            raise SchemaError("Incomplete Research Studio schema")


def verify_postgres(ctx, conn) -> None:
    """Require forced per-account row policies on every Studio table."""
    from .owned_workspace_schema import verify_tenant_policies

    verify_tenant_policies(ctx, conn, TABLES, "research_studio_tenant")
