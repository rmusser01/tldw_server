"""Verify actual provider policies as a restricted PostgreSQL owner."""

import pytest
from psycopg.errors import InsufficientPrivilege

from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra as migrations
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import ProfileUserWriteRejected, _classify_sql
from tldw_Server_API.app.core.DB_Management.provider_credential_policies import PROVIDER_DDL, PROVIDER_STATEMENTS
from tldw_Server_API.app.core.DB_Management.provider_credential_scope import callback_scope


def test_guard_authorizes_only_fixed_credential_schema():
    """The exception must not authorize additional SQL or another table."""
    for sql in PROVIDER_STATEMENTS:
        assert not _classify_sql(sql, "postgres").protected
    with pytest.raises(ProfileUserWriteRejected):
        _classify_sql("CREATE POLICY credential_scope ON users USING (true)", "postgres")


@pytest.mark.postgres
@pytest.mark.integration
def test_credential_role_scope(pg_restricted_backend):
    """Test migrations without bypass, including read-only inventory, callbacks and transaction cleanup."""
    backend = pg_restricted_backend
    with backend.transaction() as conn:
        conn.execute("CREATE TABLE users(id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO users VALUES (1),(2)")
        for steps in (
            migrations._CREATE_USER_PROVIDER_SECRETS,
            migrations._CREATE_ORG_PROVIDER_SECRETS,
            migrations._CREATE_BYOK_OAUTH_STATE,
            migrations._CREATE_LLM_PROVIDER_OVERRIDES,
            migrations._CREATE_BYOK_VALIDATION_RUNS_TABLES,
        ):
            conn.execute(steps[0][0])
        for statements in PROVIDER_DDL.values():
            for sql in statements:
                conn.execute(sql)
        bind = "SELECT set_config('app.provider_scope',%s,true)"
        for uid in (1, 2):
            conn.execute(bind, (f"user:{uid}",))
            conn.execute(
                "INSERT INTO user_provider_secrets(user_id,provider,encrypted_blob) VALUES (%s,'p','fixture')", (uid,)
            )
            for kind in ("team", "org"):
                conn.execute(bind, (f"shared:{kind}:{uid}",))
                conn.execute(
                    "INSERT INTO org_provider_secrets(scope_type,scope_id,provider,encrypted_blob) "
                    "VALUES (%s,%s,'p','fixture')",
                    (kind, uid),
                )
            conn.execute(bind, (f"oauth:{uid}",))
            conn.execute(
                "INSERT INTO byok_oauth_state(state,user_id,provider,auth_session_id,redirect_uri,"
                "pkce_verifier_encrypted,expires_at) VALUES (%s,%s,'p','session','test','fixture',now())",
                (str(uid), uid),
            )
        conn.execute(bind, ("user:1",))
        assert conn.execute("SELECT user_id FROM user_provider_secrets").fetchall() == [{"user_id": 1}]
        with pytest.raises(InsufficientPrivilege), conn.transaction():
            conn.execute("UPDATE user_provider_secrets SET user_id=2")
        conn.execute(bind, ("shared:team:1",))
        assert conn.execute("SELECT scope_type,scope_id FROM org_provider_secrets").fetchall() == [
            {"scope_type": "team", "scope_id": 1}
        ]
        conn.execute(bind, ("inventory:org",))
        assert len(conn.execute("SELECT scope_id FROM org_provider_secrets").fetchall()) == 2
        assert not conn.execute("DELETE FROM org_provider_secrets RETURNING scope_id").fetchall()
        conn.execute(bind, (callback_scope("1", "p"),))
        assert conn.execute("SELECT user_id FROM byok_oauth_state").fetchall() == [{"user_id": 1}]
        conn.execute(bind, ("overrides",))
        conn.execute("INSERT INTO llm_provider_overrides(provider) VALUES ('test')")
        conn.execute(bind, ("validation",))
        conn.execute(
            "INSERT INTO byok_validation_runs(id,status,scope_summary,created_at) VALUES ('r','queued','{}',now())"
        )
        assert not conn.execute("SELECT provider FROM llm_provider_overrides").fetchall()
    with backend.transaction() as conn:
        assert not conn.execute("SELECT id FROM byok_validation_runs").fetchall()
        assert not conn.execute("SELECT user_id FROM user_provider_secrets").fetchall()


@pytest.mark.asyncio
async def test_refresh_uses_scoped_lock_connection():
    """OAuth refresh must use the same checkout for its grant and read."""
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.DB_Management.provider_credential_scope import scoped
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import _PostgresConnectionBoundPool

    connection = Mock(
        transaction=nullcontext, execute=AsyncMock(), fetchrow=AsyncMock(return_value=None)
    )
    pool = scoped(_PostgresConnectionBoundPool(connection), "user:12")
    await pool.fetchone("SELECT 1")
    connection.execute.assert_awaited_once_with("SELECT set_config('app.provider_scope', $1, true)", "user:12")
    connection.fetchrow.assert_awaited_once_with("SELECT 1")


@pytest.mark.asyncio
async def test_provider_migration_checks_every_result(monkeypatch):
    """Owner bootstrap must fail if a single provider policy cannot be installed."""
    from unittest.mock import AsyncMock

    for name in (
        "ensure_user_provider_secrets_pg",
        "ensure_org_provider_secrets_pg",
        "ensure_byok_oauth_state_pg",
        "ensure_llm_provider_overrides_pg",
        "ensure_byok_validation_runs_table_pg",
    ):
        monkeypatch.setattr(migrations, name, AsyncMock(return_value=True))
    pool = object()
    await migrations.ensure_provider_credentials_pg(pool)
    migrations.ensure_byok_validation_runs_table_pg.assert_awaited_once_with(pool)
    migrations.ensure_org_provider_secrets_pg.return_value = False
    with pytest.raises(RuntimeError, match="provider credential"):
        await migrations.ensure_provider_credentials_pg(pool)


@pytest.mark.postgres
@pytest.mark.integration
@pytest.mark.asyncio
async def test_readiness_rejects_weakened_policy(pg_restricted_backend):
    """Use the same catalog as the restricted server to check both policy clauses."""
    from tldw_Server_API.app.core.DB_Management.provider_credential_scope import validate_user_policy
    from tldw_Server_API.app.core.exceptions import SchemaReadinessError

    class Catalog:
        async def fetch(self, sql):
            return conn.execute(sql).fetchall()

    with pg_restricted_backend.transaction() as conn:
        conn.execute("CREATE TABLE user_provider_secrets(user_id INTEGER)")
        for sql in PROVIDER_DDL["user_provider_secrets"]:
            conn.execute(sql)
        await validate_user_policy(Catalog())
        conn.execute("ALTER POLICY credential_scope ON user_provider_secrets WITH CHECK (true)")
        with pytest.raises(SchemaReadinessError):
            await validate_user_policy(Catalog())


@pytest.mark.asyncio
async def test_queued_validation_recovery_reads_inside_its_scope():
    """Without the scope, row security hides the queued run and it blocks every later one."""
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import _PostgresConnectionBoundPool
    from tldw_Server_API.app.core.Provider_Credentials.repos.byok_validation_runs_repo import (
        AuthnzByokValidationRunsRepo,
    )

    connection = Mock(transaction=nullcontext, execute=AsyncMock(), fetchrow=AsyncMock(return_value=None))
    assert await AuthnzByokValidationRunsRepo(_PostgresConnectionBoundPool(connection)).get_queued_run() is None
    connection.execute.assert_awaited_once_with("SELECT set_config('app.provider_scope', $1, true)", "validation")
