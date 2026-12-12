"""Exercise the deployed shared receipt catalog using the real database engines."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import build_shared_workspace_chat_rls_sql
from tldw_Server_API.app.core.DB_Management.chacha import schema_sql
from tldw_Server_API.app.core.DB_Management.chacha.shared_chat_catalog import (
    migrate_shared_chat_admission_sqlite,
    require_shared_chat_catalog,
)
from tldw_Server_API.app.core.DB_Management.chacha.shared_chat_catalog_postgres import (
    migrate_shared_chat_admission_postgres,
    require_shared_chat_catalog_postgres,
)

pytestmark = pytest.mark.integration

_PARENTS = """
CREATE TABLE conversations (id TEXT PRIMARY KEY, client_id TEXT NOT NULL, deleted BOOLEAN NOT NULL);
CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL REFERENCES conversations(id)
);
"""
_RECEIPT_INSERT_SQL = """
INSERT INTO shared_workspace_chat_requests
    (recipient_user_id, share_id, request_id, request_fingerprint, conversation_id, status)
VALUES ('3', 1, 'original', 'fingerprint', 'conversation', 'in_progress')
"""
_THREAD_INSERT_SQL = """
INSERT INTO shared_workspace_chat_threads
    (recipient_user_id, share_id, conversation_id, owner_user_id, workspace_id)
VALUES ('3', 1, 'conversation', '2', 'workspace')
"""


@pytest.fixture
def sqlite_legacy(tmp_path):
    with closing(sqlite3.connect(tmp_path / "recipient.db")) as conn:
        conn.executescript(
            _PARENTS
            + "CREATE TABLE db_schema_version(schema_name TEXT PRIMARY KEY, version INTEGER NOT NULL);"
            + schema_sql._MIGRATION_SQL_V60_TO_V61
        )
        with conn:
            conn.execute("INSERT INTO conversations VALUES ('conversation', '3', FALSE)")
            conn.execute(_THREAD_INSERT_SQL)
            conn.execute(_RECEIPT_INSERT_SQL)
        yield conn


@pytest.fixture
def pg_legacy(pg_restricted_backend):
    backend = pg_restricted_backend
    with backend.transaction() as conn:
        backend.execute(_PARENTS, connection=conn)
        backend.execute(schema_sql._MIGRATION_SQL_V60_TO_V61_POSTGRES, connection=conn)
        for policy in build_shared_workspace_chat_rls_sql():
            backend.execute(policy, connection=conn)
        backend.execute("SET LOCAL app.current_user_id = '3'", connection=conn)
        backend.execute("INSERT INTO conversations VALUES ('conversation', '3', FALSE)", connection=conn)
        backend.execute(_THREAD_INSERT_SQL, connection=conn)
        backend.execute(_RECEIPT_INSERT_SQL, connection=conn)
    return backend


def _sqlite_upgrade(conn):
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        migrate_shared_chat_admission_sqlite(conn)


def test_sqlite_upgrade_retains_legacy_null_and_fences_replacement(sqlite_legacy):
    conn = sqlite_legacy
    _sqlite_upgrade(conn)
    require_shared_chat_catalog(conn, version=61, require_admission=True)

    with pytest.raises(sqlite3.IntegrityError, match="shared_chat_request_admission_immutable"):
        conn.execute("UPDATE shared_workspace_chat_requests SET chat_admission_json = 'replacement'")
    with pytest.raises(sqlite3.IntegrityError, match="shared_chat_request_admission_immutable"):
        conn.execute(_RECEIPT_INSERT_SQL.replace("INSERT INTO", "INSERT OR REPLACE INTO"))

    assert conn.execute(
        "SELECT request_fingerprint, chat_admission_json FROM shared_workspace_chat_requests"
    ).fetchall() == [("fingerprint", None)]


def test_sqlite_stamped_receipt_keeps_original_when_lease_changes(sqlite_legacy):
    conn = sqlite_legacy
    _sqlite_upgrade(conn)
    with conn:
        conn.execute(
            """
            INSERT INTO shared_workspace_chat_requests
                (recipient_user_id, share_id, request_id, request_fingerprint,
                 conversation_id, status, chat_admission_json)
            VALUES ('3', 1, 'stamped', 'fingerprint', 'conversation', 'in_progress', 'stamp')
            """
        )
        conn.execute(
            "UPDATE shared_workspace_chat_requests SET lease_epoch = 2, lease_token = 'other-lease' "
            "WHERE request_id = 'stamped'"
        )

    for update in (
        "SET chat_admission_json = NULL",
        "SET request_id = 'changed'",
        "SET request_fingerprint = 'changed'",
        "SET rowid = 9876",
    ):
        with pytest.raises(sqlite3.IntegrityError, match="shared_chat_request_admission_immutable"):
            conn.execute(f"UPDATE shared_workspace_chat_requests {update} WHERE request_id = 'stamped'")
    with pytest.raises(sqlite3.IntegrityError, match="shared_chat_request_admission_immutable"):
        conn.execute(
            """
            INSERT OR REPLACE INTO shared_workspace_chat_requests
                (rowid, recipient_user_id, share_id, request_id, request_fingerprint, conversation_id, status)
            SELECT rowid, recipient_user_id, share_id, 'replacement', request_fingerprint,
                   conversation_id, status
              FROM shared_workspace_chat_requests WHERE request_id = 'stamped'
            """
        )
    assert conn.execute(
        "SELECT chat_admission_json, lease_epoch, lease_token FROM shared_workspace_chat_requests "
        "WHERE request_id = 'stamped'"
    ).fetchone() == ("stamp", 2, "other-lease")


def test_sqlite_rejects_missing_guard_and_restored_legacy_marker(sqlite_legacy):
    conn = sqlite_legacy
    _sqlite_upgrade(conn)
    with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
        require_shared_chat_catalog(conn, version=60)
    conn.execute("DROP TRIGGER shared_chat_request_admission_no_replace")
    with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
        require_shared_chat_catalog(conn, version=61, require_admission=True)
    assert conn.execute(
        "SELECT request_id, chat_admission_json FROM shared_workspace_chat_requests"
    ).fetchall() == [("original", None)]


def test_sqlite_migration_keeps_transaction_with_the_caller(sqlite_legacy):
    conn = sqlite_legacy
    conn.execute("BEGIN IMMEDIATE")
    migrate_shared_chat_admission_sqlite(conn)
    assert conn.in_transaction
    conn.rollback()
    require_shared_chat_catalog(conn, version=61)


def test_postgres_legacy_policy_drift_is_refused(pg_legacy):
    with pg_legacy.transaction() as conn:
        require_shared_chat_catalog_postgres(pg_legacy, conn, version=61)
        pg_legacy.execute(
            "ALTER POLICY shared_workspace_chat_requests_tenant_isolation "
            "ON shared_workspace_chat_requests USING (false) WITH CHECK (false)",
            connection=conn,
        )

    with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
        with pg_legacy.transaction() as conn:
            migrate_shared_chat_admission_postgres(pg_legacy, conn)
    assert pg_legacy.execute(
        "SELECT pg_get_expr(polqual, polrelid) FROM pg_policy "
        "WHERE polname = 'shared_workspace_chat_requests_tenant_isolation'"
    ).scalar == "false"


def test_postgres_migration_fences_original_but_keeps_lease_updates_and_rls(pg_legacy):
    backend = pg_legacy
    lease = "other-lease"
    with backend.transaction() as conn:
        migrate_shared_chat_admission_postgres(backend, conn)
        require_shared_chat_catalog_postgres(backend, conn, version=61, require_admission=True)
        backend.execute("SET LOCAL app.current_user_id = '3'", connection=conn)
        assert backend.execute(
            "SELECT request_id, chat_admission_json FROM shared_workspace_chat_requests",
            connection=conn,
        ).rows == [{"request_id": "original", "chat_admission_json": None}]
        backend.execute(
            """
            INSERT INTO shared_workspace_chat_requests
                (recipient_user_id, share_id, request_id, request_fingerprint,
                 conversation_id, status, chat_admission_json)
            VALUES ('3', 1, 'stamped', 'fingerprint', 'conversation', 'in_progress', 'stamp')
            """,
            connection=conn,
        )
        backend.execute(
            "UPDATE shared_workspace_chat_requests SET lease_epoch = 2, lease_token = %s "
            "WHERE request_id = 'stamped'",
            (lease,),
            connection=conn,
        )
    for statement in (
        "UPDATE shared_workspace_chat_requests SET chat_admission_json = 'replacement' WHERE request_id = 'original'",
        "UPDATE shared_workspace_chat_requests SET request_id = 'changed' WHERE request_id = 'stamped'",
        """
        INSERT INTO shared_workspace_chat_requests
            (recipient_user_id, share_id, request_id, request_fingerprint, conversation_id, status)
        VALUES ('3', 1, 'original', 'fingerprint', 'conversation', 'in_progress')
        ON CONFLICT (recipient_user_id, share_id, request_id)
        DO UPDATE SET chat_admission_json = 'replacement'
        """,
    ):
        with pytest.raises(DatabaseError):
            with backend.transaction() as conn:
                backend.execute("SET LOCAL app.current_user_id = '3'", connection=conn)
                backend.execute(statement, connection=conn)

    with backend.transaction() as conn:
        backend.execute("SET LOCAL app.current_user_id = '3'", connection=conn)
        assert backend.execute(
            "SELECT chat_admission_json, lease_epoch, lease_token FROM shared_workspace_chat_requests "
            "WHERE request_id = 'stamped'",
            connection=conn,
        ).first == {"chat_admission_json": "stamp", "lease_epoch": 2, "lease_token": lease}
        backend.execute("SET LOCAL app.current_user_id = '2'", connection=conn)
        assert backend.execute("SELECT request_id FROM shared_workspace_chat_requests", connection=conn).rows == []


@pytest.mark.parametrize(
    "damage",
    [
        "DROP INDEX idx_shared_workspace_chat_requests_status_lease",
        "ALTER TABLE shared_workspace_chat_threads NO FORCE ROW LEVEL SECURITY",
        "ALTER TABLE shared_workspace_chat_requests DROP CONSTRAINT shared_workspace_chat_requests_status_check",
    ],
    ids=["missing-index", "missing-force-rls", "missing-status-constraint"],
)
def test_postgres_refuses_damaged_surviving_legacy_catalog(pg_legacy, damage):
    with pg_legacy.transaction() as conn:
        pg_legacy.execute(damage, connection=conn)
    with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
        with pg_legacy.transaction() as conn:
            require_shared_chat_catalog_postgres(pg_legacy, conn, version=60)


def test_postgres_refuses_visible_tables_in_later_schema_even_without_version_marker(pg_legacy):
    backend = pg_legacy
    with backend.transaction() as conn:
        backend.execute("CREATE SCHEMA displaced_shared_chat", connection=conn)
        backend.execute(
            "ALTER TABLE shared_workspace_chat_requests SET SCHEMA displaced_shared_chat", connection=conn,
        )
        backend.execute(
            "ALTER TABLE shared_workspace_chat_threads SET SCHEMA displaced_shared_chat", connection=conn,
        )
        backend.execute("SET LOCAL search_path TO public, displaced_shared_chat", connection=conn)
        assert backend.execute("SELECT current_schema()", connection=conn).scalar == "public"
        assert backend.execute("SELECT to_regclass('shared_workspace_chat_requests')", connection=conn).scalar
        with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
            require_shared_chat_catalog_postgres(backend, conn, version=0)


def test_postgres_refuses_unvalidated_not_null(pg_legacy):
    backend = pg_legacy
    if backend.execute("SELECT current_setting('server_version_num')::int").scalar < 180000:
        pytest.skip("Validated NOT NULL catalog metadata starts with PostgreSQL 18")
    with backend.transaction() as conn:
        backend.execute(
            "ALTER TABLE shared_workspace_chat_requests ALTER COLUMN lease_epoch DROP NOT NULL",
            connection=conn,
        )
        backend.execute(
            "ALTER TABLE shared_workspace_chat_requests ADD CONSTRAINT receipt_lease_nn NOT NULL lease_epoch NOT VALID",
            connection=conn,
        )
    with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
        with backend.transaction() as conn:
            require_shared_chat_catalog_postgres(backend, conn, version=61)


def test_postgres_qualifier_refuses_replaced_guard_body(pg_legacy):
    backend = pg_legacy
    with backend.transaction() as conn:
        migrate_shared_chat_admission_postgres(backend, conn)
        backend.execute(
            "CREATE OR REPLACE FUNCTION shared_chat_request_admission_identity() "
            "RETURNS trigger LANGUAGE plpgsql AS $$BEGIN RETURN NEW; END;$$",
            connection=conn,
        )
    with pytest.raises(ValueError, match="shared_workspace_chat_catalog_invalid"):
        with backend.transaction() as conn:
            require_shared_chat_catalog_postgres(backend, conn, version=61, require_admission=True)
