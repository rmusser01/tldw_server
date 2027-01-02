"""PostgreSQL forced owner RLS contract tests for Sync Notes deletion/purge tables (ADR-351)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import (
    SYNC_NOTES_PURGE_RLS_TABLES,
    build_sync_notes_purge_rls_sql,
)
from tldw_Server_API.app.core.DB_Management.notes_deletion_home import (
    _existing_owner_rows,
    sync_owner_rls_scope,
)
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.DB_Management.Sync_DB import SyncDatabase

pytestmark = pytest.mark.unit


def test_build_sync_notes_purge_rls_sql_covers_all_nine_tables_without_admin_bypass() -> None:
    sql_statements = build_sync_notes_purge_rls_sql()
    joined = "\n".join(sql_statements)
    assert len(SYNC_NOTES_PURGE_RLS_TABLES) == 9
    assert "app.is_admin" not in joined
    for table in SYNC_NOTES_PURGE_RLS_TABLES:
        assert f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;" in joined
        assert f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY;" in joined
        assert f"CREATE POLICY sync_notes_purge_owner ON {table}" in joined


def test_sync_owner_rls_scope_sets_when_unset_and_never_overrides_active_user() -> None:
    with scoped_context(user_id=None):
        with sync_owner_rls_scope("9401"):
            scope = get_scope()
            assert scope is not None
            assert str(scope.user_id) == "9401"
        after = get_scope()
        assert after is not None
        assert after.user_id is None

    with scoped_context(user_id=9402):
        with sync_owner_rls_scope("9401"):
            scope = get_scope()
            assert scope is not None
            assert scope.user_id == 9402


def _seed_owner_rows(db: SyncDatabase, owner_id: str) -> None:
    dataset = f"ds-{owner_id}"
    with db.backend.transaction() as conn:
        db.execute(
            "INSERT INTO sync_notes_deletion_home "
            "(owner_id, dataset_id, generation, authority_id, ledger_id, sequence, stamp_mac, default_personal, genesis_mac) "
            "VALUES (?, ?, 'gen-1', 'auth-1', 'led-1', 1, 'mac-1', 1, 'gen-mac')",
            (owner_id, dataset),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_deletion_barriers "
            "(owner_id, dataset_id, generation, note_id, incarnation, purge_id, sequence) "
            "VALUES (?, ?, 'gen-1', 'note-1', 'inc-1', 'purge-1', 1)",
            (owner_id, dataset),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_product_proofs "
            "(owner_id, dataset_id, note_id, incarnation, proof) "
            "VALUES (?, ?, 'note-1', 'inc-1', 'proof-1')",
            (owner_id, dataset),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_replicas (owner_id, device_id, incarnation) "
            "VALUES (?, 'dev-1', ?)",
            (owner_id, f"inc-{owner_id}"),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_plans "
            "(plan_id, owner_id, dataset_id, device_id, consent_id, expires, plan) "
            "VALUES (?, ?, ?, 'dev-1', 'consent-1', 9999999999, '{}')",
            (f"plan-{owner_id}", owner_id, dataset),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_progress "
            "(owner_id, dataset_id, generation, purge_id, roster, backups) "
            "VALUES (?, ?, 'gen-1', 'purge-1', '[]', '[]')",
            (owner_id, dataset),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_ack "
            "(owner_id, dataset_id, generation, purge_id, device_id, incarnation, sequence) "
            "VALUES (?, ?, 'gen-1', 'purge-1', 'dev-1', 'inc-1', 1)",
            (owner_id, dataset),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_attachment_ids "
            "(dataset_id, attachment_id, owner_id, note_id, incarnation, purge_id, managed_bytes) "
            "VALUES (?, 'att-1', ?, 'note-1', 'inc-1', 'purge-1', '[]')",
            (dataset, owner_id),
            connection=conn,
        )
        db.execute(
            "INSERT INTO sync_notes_purge_blob_receipts "
            "(dataset_id, blob_id, owner_id, note_id, attachment_id, purge_id, digest, size_bytes, storage_key, disposition, retired_at, seal) "
            "VALUES (?, 'blob-1', ?, 'note-1', 'att-1', 'purge-1', 'sha256:abc', 12, 'k/1', 'pending', '2026-01-01T00:00:00Z', 'seal-1')",
            (dataset, owner_id),
            connection=conn,
        )


@pytest.mark.postgres
def test_postgres_sync_notes_purge_tables_enforce_forced_owner_rls(pg_restricted_backend) -> None:
    """All 9 sync_notes_* tables enforce ENABLE+FORCE owner RLS under a non-superuser role."""
    backend = pg_restricted_backend
    db = SyncDatabase(backend=backend)

    for table in SYNC_NOTES_PURGE_RLS_TABLES:
        flags = backend.execute(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class "
            "WHERE oid = to_regclass(?)",
            (table,),
        ).first
        assert flags == {"relrowsecurity": True, "relforcerowsecurity": True}, table
        policies = backend.execute(
            "SELECT policyname, cmd FROM pg_policies "
            "WHERE schemaname = 'public' AND tablename = ?",
            (table,),
        ).rows
        assert policies == [{"policyname": "sync_notes_purge_owner", "cmd": "ALL"}], table

    with scoped_context(user_id=9401):
        _seed_owner_rows(db, "9401")
        for table in SYNC_NOTES_PURGE_RLS_TABLES:
            count = backend.execute(f"SELECT COUNT(*) FROM {table}").scalar  # nosec B608 - constant table list
            assert count == 1, table

    with scoped_context(user_id=9402):
        for table in SYNC_NOTES_PURGE_RLS_TABLES:
            count = backend.execute(f"SELECT COUNT(*) FROM {table}").scalar  # nosec B608 - constant table list
            assert count == 0, f"cross-tenant read leaked on {table}"
        with pytest.raises(DatabaseError):
            backend.execute(
                "INSERT INTO sync_notes_purge_replicas (owner_id, device_id, incarnation) "
                "VALUES ('9401', 'dev-evil', 'inc-evil')"
            )
        # Active scope must never be escalated by _existing_owner_rows.
        assert _existing_owner_rows("9401", backend.config) == []

    # Neither unscoped nor admin-without-user may bypass owner isolation.
    for is_admin in (False, True):
        with scoped_context(user_id=None, is_admin=is_admin):
            for table in SYNC_NOTES_PURGE_RLS_TABLES:
                count = backend.execute(f"SELECT COUNT(*) FROM {table}").scalar  # nosec B608 - constant table list
                assert count == 0, f"unscoped/admin read leaked on {table} (is_admin={is_admin})"

    # Explicit single-owner internal read succeeds when no active request scope is set.
    with scoped_context(user_id=None):
        rows = _existing_owner_rows("9401", backend.config)
        assert len(rows) == 1
        assert rows[0]["owner_id"] == "9401"
        assert rows[0]["dataset_id"] == "ds-9401"

        # Checkout inside sync_owner_rls_scope exposes blob receipts under FORCE RLS
        # (matches _apply_retention_blob_gc entering sync_owner_rls_scope before retention_guard).
        from tldw_Server_API.app.core.DB_Management.notes_deletion_home import sync_owner_rls_scope

        with sync_owner_rls_scope("9401"), backend.transaction() as conn:
            receipt_count = backend.execute(
                "SELECT COUNT(*) FROM sync_notes_purge_blob_receipts WHERE dataset_id = 'ds-9401'",
                connection=conn,
            ).scalar
            assert receipt_count == 1

    # Re-running ensure_sync_notes_purge_rls as the non-owner restricted role is a safe no-op
    # when all 9 forced policies are already installed.
    from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import ensure_sync_notes_purge_rls

    assert ensure_sync_notes_purge_rls(backend) is True
