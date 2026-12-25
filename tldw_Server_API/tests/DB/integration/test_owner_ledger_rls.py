"""Exercise the production installers as a table owner without BYPASSRLS."""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import ensure_prompt_studio_rls
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
    LedgerUnavailable,
    NotesDeletionHome,
    _existing_owner_rows,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

pytestmark = pytest.mark.integration

_NOTES = {
    "sync_notes_deletion_home", "sync_notes_deletion_barriers", "sync_notes_purge_replicas",
    "sync_notes_purge_ack", "sync_notes_purge_attachment_ids", "sync_notes_purge_blob_receipts",
    "sync_notes_purge_plans", "sync_notes_purge_product_proofs", "sync_notes_purge_progress",
}


def _assert_forced(backend, tables):
    rows = backend.execute(
        "SELECT c.relname FROM pg_class c JOIN pg_policy p ON p.polrelid=c.oid "
        "WHERE c.relnamespace='public'::regnamespace AND c.relrowsecurity AND c.relforcerowsecurity "
        "AND p.polcmd='*' AND p.polqual IS NOT NULL AND p.polwithcheck IS NOT NULL"
    ).rows
    assert tables <= {row["relname"] for row in rows}


def test_notes_recovery_enrollment_is_visible_only_to_owner(pg_restricted_backend):
    """Migrated state remains visible to recovery, including a background checkout."""
    backend = pg_restricted_backend
    db = SyncDatabase(backend=backend, user_id="41")
    with scoped_context(user_id=41):
        backend.execute(
            "INSERT INTO sync_notes_deletion_home VALUES ('41','ds','g','a','l',0,'stamp',0,0,'genesis')"
        )
    db.ensure_schema()
    _assert_forced(backend, _NOTES)
    assert NotesDeletionHome(db).is_protected("41", "ds")
    assert [r["dataset_id"] for r in _existing_owner_rows("41", backend.config)] == ["ds"]
    assert not backend.execute("SELECT * FROM sync_notes_deletion_home").rows
    with scoped_context(user_id=42, is_admin=True):
        assert not backend.execute("SELECT * FROM sync_notes_deletion_home").rows
        with pytest.raises(DatabaseError):
            backend.execute("INSERT INTO sync_notes_purge_replicas VALUES ('41','dev','pin')")
        with pytest.raises(LedgerUnavailable):
            NotesDeletionHome(db).require_ready("41", "ds")
        with pytest.raises(DatabaseError):
            _existing_owner_rows("41", backend.config)
    with pytest.raises(LedgerUnavailable):
        NotesDeletionHome(db).require_ready("42", "ds")
    with backend.transaction() as conn:
        backend.execute("SELECT set_config('app.current_user_id','42',true)", connection=conn)
        with pytest.raises(LedgerUnavailable):
            NotesDeletionHome(db).require_ready("41", "ds", connection=conn)
        assert backend.execute("SELECT current_setting('app.current_user_id')", connection=conn).scalar == "42"


def test_watchlist_import_preserves_renamed_default_and_isolates_owners(pg_restricted_backend):
    backend = pg_restricted_backend
    first = WatchlistsDatabase("41", backend=backend)
    default = first.ensure_default_watchlist()
    first.update_watchlist(default.id, {"name": "Renamed"})
    other = WatchlistsDatabase("42", backend=backend)
    assert other.ensure_default_watchlist().id != default.id
    assert first.ensure_default_watchlist().id == default.id
    _assert_forced(backend, {"watchlist_defaults"})
    assert not backend.execute("SELECT * FROM watchlist_defaults").rows
    with scoped_context(user_id=42):
        assert backend.execute("SELECT user_id FROM watchlist_defaults").rows == [{"user_id": "42"}]
        with pytest.raises(DatabaseError):
            first.ensure_default_watchlist()
        with pytest.raises(DatabaseError):
            backend.execute("UPDATE watchlist_defaults SET user_id='43'")


def test_prompt_artifact_install_is_optional_and_protects_existing_rows(pg_restricted_backend):
    backend = pg_restricted_backend
    assert ensure_prompt_studio_rls(backend)
    assert not backend.table_exists("prompt_artifact_devices")
    assert not backend.table_exists("prompt_artifact_receipts")
    backend.execute("CREATE TABLE prompt_artifact_devices(user_id TEXT NOT NULL)")
    backend.execute("CREATE TABLE prompt_artifact_receipts(user_id TEXT NOT NULL)")
    backend.execute("INSERT INTO prompt_artifact_devices VALUES ('41'), ('42')")
    assert ensure_prompt_studio_rls(backend)
    assert ensure_prompt_studio_rls(backend)
    _assert_forced(backend, {"prompt_artifact_devices", "prompt_artifact_receipts"})
    assert not backend.execute("SELECT * FROM prompt_artifact_devices").rows
    with scoped_context(user_id=41):
        assert backend.execute("SELECT * FROM prompt_artifact_devices").rows == [{"user_id": "41"}]
        backend.execute("INSERT INTO prompt_artifact_receipts VALUES ('41')")
        with pytest.raises(DatabaseError):
            backend.execute("INSERT INTO prompt_artifact_receipts VALUES ('42')")


@pytest.mark.parametrize("mode", ["RESTRICTIVE", "PERMISSIVE"])
def test_conflicting_ledger_policy_rolls_back_install(pg_restricted_backend, mode):
    """A competing policy can either hide a deletion or reveal a foreign record."""
    backend = pg_restricted_backend
    db = SyncDatabase(backend=backend, user_id="41")
    if mode == "RESTRICTIVE":
        backend.execute(
            "CREATE POLICY extra ON sync_notes_deletion_home AS RESTRICTIVE FOR SELECT USING (false)"
        )
    else:
        backend.execute("CREATE POLICY extra ON sync_notes_deletion_home USING (true)")
    with pytest.raises(DatabaseError):
        db.ensure_schema()
    _assert_forced(backend, _NOTES)


def test_unbound_notes_handle_refuses_anonymous_access_and_preserves_scope(pg_restricted_backend):
    backend = pg_restricted_backend
    db = SyncDatabase(backend=backend)
    with pytest.raises(LedgerUnavailable):
        NotesDeletionHome(db).require_ready("41", "ds")
    with scoped_context(user_id=41):
        db.execute_notes("41", "INSERT INTO sync_notes_purge_replicas VALUES ('41','dev','pin')")
        with pytest.raises(DatabaseError):
            db.execute_notes("42", "SELECT * FROM sync_notes_purge_replicas")
    with backend.transaction() as conn:
        assert not backend.execute("SELECT * FROM sync_notes_purge_replicas", connection=conn).rows
        first = SyncDatabase(backend=backend, user_id="41", initialize=False)
        second = SyncDatabase(backend=backend, user_id="42", initialize=False)
        assert first.execute_notes("41", "SELECT owner_id FROM sync_notes_purge_replicas", connection=conn).scalar == "41"
        with pytest.raises(DatabaseError):
            second.execute_notes("42", "SELECT owner_id FROM sync_notes_purge_replicas", connection=conn)
    assert not backend.execute("SELECT * FROM sync_notes_purge_replicas").rows


def test_foreign_dataset_cannot_hide_attachment_reservations(pg_restricted_backend):
    """Dataset-only lookups must check ownership before relying on absence."""
    from tldw_Server_API.app.core.DB_Management.notes_purge_blob_custody import receipt
    from tldw_Server_API.app.core.DB_Management.sync_restore_attachments import restore_attachment_statuses

    backend = pg_restricted_backend
    db = SyncDatabase(backend=backend, user_id="41")
    db.execute(
        "INSERT INTO sync_datasets "
        "(dataset_id,owner_user_id,scope_type,encryption_policy,created_at,updated_at) "
        "VALUES ('scope','42','personal','server_trusted_v1','2026-12-01','2026-12-01')"
    )
    with scoped_context(user_id=42):
        backend.execute(
            "INSERT INTO sync_notes_purge_attachment_ids VALUES ('scope','att','42','note','i','purge','none')"
        )
    with pytest.raises(DatabaseError):
        db.get_blob_object("scope", attachment_id="att")
    with backend.transaction() as conn, pytest.raises(DatabaseError):
        receipt(db, conn, "scope", "blob")
    with pytest.raises(DatabaseError):
        restore_attachment_statuses(
            db, "scope", dataset_owner="41", blob_owner=None, requests=[("att", "hash", None)]
        )
