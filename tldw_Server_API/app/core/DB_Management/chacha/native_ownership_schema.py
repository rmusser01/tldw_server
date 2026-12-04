"""Owner lifecycle and permanent burned keys for the December native graph."""

NATIVE_OWNERSHIP_TABLES = ("native_chat_owner_lifecycle", "native_chat_erased_keys")


def native_ownership_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Extend the deployed v1 operation schema without adopting old rows."""
    counter = "admission_epoch >= 0" if postgres else "typeof(admission_epoch) = 'integer' AND admission_epoch >= 0"
    return (
        (
            "ALTER TABLE native_chat_operations ADD COLUMN admission_epoch INTEGER CHECK (admission_epoch >= 0)"
            if postgres
            else f"ALTER TABLE native_chat_operations ADD COLUMN admission_epoch INTEGER CHECK (admission_epoch IS NULL OR ({counter}))"
        ),
        "CREATE UNIQUE INDEX native_chat_candidate_generation ON native_chat_asset_candidates(client_id, candidate_id, attempt_generation)",
        f"""CREATE TABLE native_chat_owner_lifecycle (
            client_id TEXT PRIMARY KEY, state TEXT NOT NULL CHECK (state IN ('open', 'erasing')),
            admission_epoch INTEGER NOT NULL CHECK ({counter}),
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        )""",
        """CREATE TABLE native_chat_erased_keys (
            client_id TEXT NOT NULL, operation_kind TEXT NOT NULL, operation_id TEXT NOT NULL,
            created_at TEXT NOT NULL, PRIMARY KEY (client_id, operation_kind, operation_id)
        )""",
    )
