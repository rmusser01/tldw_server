"""Separate Research Chat detail consent and bounded temporary file staging."""

TABLES = ("research_chat_detail_devices", "research_chat_chunks")


def statements(postgres: bool) -> tuple[str, ...]:
    """Keep staged chunks under the same native transaction as their receipt."""
    blob_type = "BYTEA" if postgres else "BLOB"
    ddl = [
        """CREATE TABLE research_chat_detail_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES research_chat_devices(owner_id,dataset_id,device_id)
        )""",
        f"""CREATE TABLE research_chat_chunks (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            mutation_id TEXT NOT NULL, binding TEXT NOT NULL, chunk_index INTEGER NOT NULL,
            expires_at BIGINT NOT NULL, data {blob_type} NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id,binding,chunk_index),
            FOREIGN KEY(owner_id,dataset_id,device_id)
                REFERENCES research_chat_detail_devices(owner_id,dataset_id,device_id) ON DELETE CASCADE
        )""",
    ]
    if postgres:
        tenant = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
        for table in TABLES:
            ddl.extend(
                (
                    f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
                    f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
                    f"CREATE POLICY research_chat_details_tenant ON {table} USING ({tenant}) WITH CHECK ({tenant})",
                )
            )
    return tuple(ddl)


def verify_sqlite(conn) -> None:
    """Reject a partially upgraded or altered SQLite store."""
    from ..ChaChaNotes_DB import SchemaError

    for sql in statements(False):
        row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (sql.split()[2],)).fetchone()
        if not row or row[0].split() != sql.split():
            raise SchemaError("Incomplete Research Chat details schema")


def verify_postgres(ctx, conn) -> None:
    """Require forced policies for enrollment and private staged bytes."""
    from .owned_workspace_schema import verify_tenant_policies

    verify_tenant_policies(ctx, conn, TABLES, "research_chat_details_tenant")
