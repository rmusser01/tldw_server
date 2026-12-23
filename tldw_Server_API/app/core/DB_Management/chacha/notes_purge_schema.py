"""Durable, content-free reservations inside the same database as the native Notes row."""

TABLE = """CREATE TABLE notes_purged_identities (
    owner_user_id TEXT NOT NULL, note_id TEXT NOT NULL, dataset_id TEXT NOT NULL,
    incarnation TEXT NOT NULL, purge_id TEXT NOT NULL,
    PRIMARY KEY (owner_user_id, note_id)
)"""

EXPORTS = """CREATE TABLE notes_purge_export_receipts (
    owner_user_id TEXT NOT NULL, archive_digest TEXT NOT NULL, epoch TEXT NOT NULL,
    PRIMARY KEY (owner_user_id,archive_digest)
)"""

_INSERT_GUARD = """CREATE TRIGGER notes_purged_insert BEFORE INSERT ON notes
    WHEN EXISTS (SELECT 1 FROM notes_purged_identities WHERE owner_user_id=NEW.client_id AND note_id=NEW.id)
    BEGIN SELECT RAISE(ABORT, 'note_purged'); END"""
_UPDATE_GUARD = _INSERT_GUARD.replace("notes_purged_insert BEFORE INSERT", "notes_purged_update BEFORE UPDATE")
_ROOT_RECEIPT = """CREATE TABLE notes_purge_first_link_roots (
    note_id TEXT PRIMARY KEY NOT NULL REFERENCES notes_sync_first_create_receipts(note_id) ON DELETE CASCADE,
    owner_user_id TEXT NOT NULL, root_receipt TEXT NOT NULL
)"""
SQLITE = (TABLE, EXPORTS, _ROOT_RECEIPT, _INSERT_GUARD, _UPDATE_GUARD)

POSTGRES = (
    TABLE,
    EXPORTS,
    _ROOT_RECEIPT,
    "ALTER TABLE notes_purge_first_link_roots ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE notes_purge_first_link_roots FORCE ROW LEVEL SECURITY",
    """CREATE POLICY notes_purge_first_link_owner ON notes_purge_first_link_roots
    USING (owner_user_id=NULLIF(current_setting('app.current_user_id', true), ''))
    WITH CHECK (owner_user_id=NULLIF(current_setting('app.current_user_id', true), ''))""",
    "ALTER TABLE notes_purge_export_receipts ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE notes_purge_export_receipts FORCE ROW LEVEL SECURITY",
    """CREATE POLICY notes_purge_export_owner ON notes_purge_export_receipts
    USING (owner_user_id=NULLIF(current_setting('app.current_user_id', true), ''))
    WITH CHECK (owner_user_id=NULLIF(current_setting('app.current_user_id', true), ''))""",
    "ALTER TABLE notes_purged_identities ENABLE ROW LEVEL SECURITY",
    "ALTER TABLE notes_purged_identities FORCE ROW LEVEL SECURITY",
    """CREATE POLICY notes_purged_identity_owner ON notes_purged_identities
    USING (owner_user_id=NULLIF(current_setting('app.current_user_id', true), ''))
    WITH CHECK (owner_user_id=NULLIF(current_setting('app.current_user_id', true), ''))""",
    """CREATE FUNCTION reject_purged_note_identity() RETURNS TRIGGER LANGUAGE plpgsql AS $$
    BEGIN
      IF EXISTS (SELECT 1 FROM notes_purged_identities WHERE owner_user_id=NEW.client_id AND note_id=NEW.id)
      THEN RAISE EXCEPTION 'note_purged' USING ERRCODE='23514'; END IF;
      RETURN NEW;
    END $$""",
    """CREATE TRIGGER notes_purged_write BEFORE INSERT OR UPDATE ON notes
    FOR EACH ROW EXECUTE FUNCTION reject_purged_note_identity()""",
)


def guard_intact(connection, *, postgres: bool) -> bool:
    """Verify the reservation triggers and their owner isolation on the opened product."""
    if postgres:
        return bool(
            connection.execute(
                """SELECT 1 FROM pg_trigger WHERE tgrelid='notes'::regclass AND tgname='notes_purged_write'
               AND tgenabled IN ('A','O') AND tgtype=23 AND NOT tgisinternal
               AND tgfoid='reject_purged_note_identity()'::regprocedure
               AND 2=(SELECT COUNT(*) FROM pg_class
                   WHERE oid IN ('notes_purged_identities'::regclass,'notes_purge_export_receipts'::regclass)
                   AND relrowsecurity AND relforcerowsecurity)"""
            ).fetchone()
        )
    rows = connection.execute(
        "SELECT sql FROM sqlite_schema WHERE type='trigger' AND tbl_name='notes' "
        "AND name IN ('notes_purged_insert','notes_purged_update')"
    ).fetchall()
    return {r["sql"] for r in rows} == {_INSERT_GUARD, _UPDATE_GUARD}
