"""Collections-owned content identities and revision hooks for SQLite and PostgreSQL."""


def ledger_schema(postgres: bool) -> str:
    """Create the device selection and durable child records alongside the bookmark owner."""
    key = "BIGSERIAL" if postgres else "INTEGER"
    schema = f"""
    CREATE TABLE IF NOT EXISTS reading_content_devices (
        user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
        PRIMARY KEY(user_id,dataset_id,device_id)
    );
    CREATE TABLE IF NOT EXISTS reading_content_items (
        scan_id {key} PRIMARY KEY, user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, portable_id TEXT NOT NULL,
        kind TEXT NOT NULL, native_key TEXT, parent_id BIGINT, record_json TEXT, native_hash TEXT,
        pending INTEGER NOT NULL DEFAULT 0, revision BIGINT NOT NULL DEFAULT 1,
        UNIQUE(user_id,dataset_id,portable_id), UNIQUE(user_id,dataset_id,kind,native_key)
    );
    CREATE INDEX IF NOT EXISTS idx_reading_content_scan ON reading_content_items(user_id,dataset_id,scan_id);
    CREATE TABLE IF NOT EXISTS reading_content_receipts (
        user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
        request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
        PRIMARY KEY(user_id,dataset_id,device_id,mutation_id)
    );
    """
    # Observe native writers, including stale/reanchor jobs that update highlights directly.
    for table, kind, identity, columns in (
        (
            "reading_highlights",
            "highlight",
            "CAST(OLD.id AS TEXT)",
            "quote note color start_offset end_offset anchor_strategy content_hash_ref context_before context_after state",
        ),
        ("saved_searches", "saved_search", "CAST(OLD.id AS TEXT)", "name query_json sort"),
        ("content_item_note_links", "note_link", "CAST(OLD.item_id AS TEXT)||':'||OLD.note_id", "created_at"),
        ("content_items", "media_source", "CAST(OLD.id AS TEXT)", "media_id"),
    ):
        native_match = f"user_id=OLD.user_id AND kind='{kind}' AND native_key={identity}"
        retire = "native_key=NULL, record_json=NULL, native_hash=NULL, pending=0, revision=revision+1"
        changed = "revision=revision+1"
        if kind == "media_source":
            changed += ",native_key=CASE WHEN NEW.media_id IS NULL THEN NULL ELSE native_key END"
        different = " OR ".join(
            f"OLD.{c} IS DISTINCT FROM NEW.{c}" if postgres else f"OLD.{c} IS NOT NEW.{c}" for c in columns.split()
        )
        updates = ", ".join(columns.split())
        for event, assignment, condition in (
            (f"UPDATE OF {updates}", changed, different),
            ("DELETE", retire, None),
        ):
            name = "reading_content_" + kind + "_" + event.split()[0].lower()
            # Both SQL fragments come from the fixed native table definitions above.
            action = f"UPDATE reading_content_items SET {assignment} WHERE {native_match};"  # nosec B608
            if postgres:
                schema += f"""
                CREATE OR REPLACE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN {action} RETURN NULL; END $$;
                DROP TRIGGER IF EXISTS {name} ON {table};
                CREATE TRIGGER {name} AFTER {event} ON {table} FOR EACH ROW
                {f"WHEN ({condition})" if condition else ""} EXECUTE FUNCTION {name}();
                """
            else:
                schema += f"""
                CREATE TRIGGER IF NOT EXISTS {name} AFTER {event} ON {table}
                {f"WHEN {condition}" if condition else ""} BEGIN {action} END;
                """
    return schema
