"""Owner-scoped Studio enrollment, immutable portable identities, observed heads and receipts."""

TABLES = (
    "research_studio_devices",
    "research_studio_items",
    "research_studio_heads",
    "research_studio_receipts",
)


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
        for table in TABLES:
            _protect(ddl, table)
    return tuple(ddl)


_FILE_TABLES = (
    "research_studio_file_devices",
    "research_studio_file_items",
    "research_studio_chunks",
    "research_studio_files",
    "research_studio_transfers",
)


def file_statements(postgres: bool) -> tuple[str, ...]:
    """Store original bytes at the native owner, with a separate durable class for tombstones."""
    blob = "BYTEA" if postgres else "BLOB"
    ddl = [
        """CREATE TABLE research_studio_file_devices (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id),
            FOREIGN KEY(owner_id,dataset_id,device_id) REFERENCES research_studio_devices(owner_id,dataset_id,device_id)
        )""",
        """CREATE TABLE research_studio_file_items (
            owner_id TEXT NOT NULL, portable_id TEXT NOT NULL,
            native_version INTEGER, generated_descriptor TEXT,
            PRIMARY KEY(owner_id,portable_id),
            FOREIGN KEY(owner_id,portable_id) REFERENCES research_studio_items(owner_id,portable_id)
        )""",
        f"""CREATE TABLE research_studio_chunks (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            mutation_id TEXT NOT NULL, binding TEXT NOT NULL, chunk_index INTEGER NOT NULL,
            expires_at BIGINT NOT NULL, data {blob} NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id,chunk_index),
            FOREIGN KEY(owner_id,dataset_id,device_id)
                REFERENCES research_studio_file_devices(owner_id,dataset_id,device_id) ON DELETE CASCADE
        )""",
        f"""CREATE TABLE research_studio_files (
            owner_id TEXT NOT NULL, workspace_id TEXT NOT NULL, artifact_id TEXT NOT NULL,
            sha256 TEXT NOT NULL, chunk_hashes TEXT NOT NULL, data {blob} NOT NULL,
            PRIMARY KEY(owner_id,workspace_id,artifact_id,sha256),
            FOREIGN KEY(workspace_id,artifact_id) REFERENCES workspace_artifacts(workspace_id,id) ON DELETE CASCADE
        )""",
        """CREATE TABLE research_studio_transfers (
            owner_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
            mutation_id TEXT NOT NULL, binding TEXT NOT NULL, chunk_hashes TEXT NOT NULL,
            PRIMARY KEY(owner_id,dataset_id,device_id,mutation_id),
            FOREIGN KEY(owner_id,dataset_id,device_id,mutation_id)
                REFERENCES research_studio_receipts(owner_id,dataset_id,device_id,mutation_id) ON DELETE CASCADE
        )""",
    ]
    if postgres:
        for table in _FILE_TABLES:
            _protect(ddl, table)
    return tuple(ddl)


_HISTORY_TABLES = ("research_studio_history",)


def history_statements(postgres: bool) -> tuple[str, ...]:
    """Start each timeline with the live card. Never import legacy audit rows."""
    ddl = [
        """CREATE TABLE research_studio_history (
            owner_id TEXT NOT NULL, workspace_id TEXT NOT NULL, artifact_id TEXT NOT NULL,
            snapshots TEXT NOT NULL, source_media TEXT NOT NULL,
            PRIMARY KEY(owner_id,workspace_id,artifact_id),
            FOREIGN KEY(workspace_id,artifact_id) REFERENCES workspace_artifacts(workspace_id,id) ON DELETE CASCADE
        )""",
    ]
    if postgres:
        for table in _HISTORY_TABLES:
            _protect(ddl, table)
    return tuple(ddl)


def _protect(ddl: list[str], table: str) -> None:
    tenant = "owner_id = NULLIF(current_setting('app.current_user_id', true), '')"
    ddl.extend(
        (
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
            f"CREATE POLICY research_studio_tenant ON {table} USING ({tenant}) WITH CHECK ({tenant})",
        )
    )


def verify_sqlite(conn, *, files: bool = False, history: bool = False) -> None:
    """Refuse a missing or altered sync ledger on reopen."""
    from ..ChaChaNotes_DB import SchemaError

    schema = (
        statements(False) + (file_statements(False) if files else ()) + (history_statements(False) if history else ())
    )
    for sql in schema:
        row = conn.execute("SELECT sql FROM sqlite_schema WHERE name=?", (sql.split()[2],)).fetchone()
        if not row or row[0].split() != sql.split():
            raise SchemaError("Incomplete Research Studio schema")


def verify_postgres(ctx, conn, *, files: bool = False, history: bool = False) -> None:
    """Require forced per-account row policies on every Studio table."""
    from .owned_workspace_schema import verify_tenant_policies

    tables = TABLES + (_FILE_TABLES if files else ()) + (_HISTORY_TABLES if history else ())
    verify_tenant_policies(ctx, conn, tables, "research_studio_tenant")
