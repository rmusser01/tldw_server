"""Exercise PostgreSQL scope installation on real reused connections."""

from __future__ import annotations

from contextlib import closing

import pytest
from psycopg.errors import DivisionByZero

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = [pytest.mark.postgres, pytest.mark.integration]


def test_replace_role_and_scope_without_losing_pending_work(
    pg_database_config: DatabaseConfig, pg_restricted_backend: PostgreSQLBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The configured role and each GUC follow the new borrower on the same socket."""
    role = pg_restricted_backend.config.pg_user
    assert role
    monkeypatch.setenv("TLDW_CONTENT_PG_ROLE_SWITCH", "1")
    monkeypatch.setenv("TLDW_CONTENT_PG_ROLE_WHITELIST", role)
    backend = PostgreSQLBackend(pg_database_config)
    inspect = """
        SELECT current_user AS effective_role, session_user AS login,
               current_setting('app.current_user_id') AS current_id,
               current_setting('app.user_id') AS user_id,
               current_setting('app.org_ids') AS org_ids,
               current_setting('app.team_ids') AS team_ids,
               current_setting('app.is_admin') AS admin,
               current_setting('row_security') AS rls
    """
    with closing(backend.connect()) as conn:
        conn.execute("CREATE TEMP TABLE pending (value integer)")
        conn.execute("INSERT INTO pending VALUES (7)")
        with scoped_context(user_id=9, org_ids=[41, 42], team_ids=[34], is_admin=True, session_role=role):
            backend.apply_scope(conn)
            state = conn.execute(inspect).fetchone()
            assert state["effective_role"] == role
            assert state["current_id"] == state["user_id"] == "9"
            assert (state["org_ids"], state["team_ids"], state["admin"], state["rls"]) == ("41,42", "34", "1", "on")
        with scoped_context(user_id=None, org_ids=[], team_ids=[]):
            backend.apply_scope(conn)
            empty = conn.execute(inspect).fetchone()
            assert empty["effective_role"] == empty["login"] == pg_database_config.pg_user
            assert empty["current_id"] == empty["user_id"] == empty["org_ids"] == empty["team_ids"] == ""
            assert (empty["admin"], empty["rls"]) == ("0", "on")
            assert conn.execute("SELECT value FROM pending").fetchone()["value"] == 7
        conn.rollback()
        assert conn.execute("SELECT to_regclass('pg_temp.pending') IS NULL AS gone").fetchone()["gone"]


def test_missing_required_role_denies_checkout_and_restores_pool_capacity(
    pg_database_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    role = "missing_content_test_role"
    monkeypatch.setenv("TLDW_CONTENT_PG_ROLE_SWITCH", "1")
    monkeypatch.setenv("TLDW_CONTENT_PG_ROLE_WHITELIST", role)
    pg_database_config.pool_size = 1
    pool = PostgreSQLBackend(pg_database_config).get_pool()
    try:
        with scoped_context(user_id=15, org_ids=[], team_ids=[], session_role=role):
            with pytest.raises(DatabaseError):
                pool.get_connection(timeout=5)
        with scoped_context(user_id=16, org_ids=[], team_ids=[]), pool.connection(timeout=5) as conn:
            state = conn.execute("SELECT current_setting('app.user_id') AS user_id").fetchone()
            assert state["user_id"] == "16"
    finally:
        pool.close_all()


def test_aborted_transaction_cannot_be_reissued_as_a_successful_scope_change(
    pg_database_config: DatabaseConfig,
) -> None:
    """A caller that lost pending writes must receive a failure before any more work."""
    backend = PostgreSQLBackend(pg_database_config)
    with closing(backend.connect()) as conn:
        conn.execute("CREATE TEMP TABLE pending (value integer)")
        conn.execute("INSERT INTO pending VALUES (7)")
        with pytest.raises(DivisionByZero):
            conn.execute("SELECT 1/0")
        with pytest.raises(DatabaseError, match="scope"):
            backend.apply_scope(conn)
        assert conn.closed
