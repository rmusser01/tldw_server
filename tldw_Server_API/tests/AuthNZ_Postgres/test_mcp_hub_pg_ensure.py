from __future__ import annotations

import asyncio
import builtins
import re
import runpy
import secrets
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import asyncpg
import pytest


@pytest.mark.parametrize(
    ("dsn", "extra", "message"),
    [
        (None, [], "TLDW_AUTHNZ_MIGRATION_DSN"),
        ("postgresql://owner@127.0.0.1", [], "explicit PostgreSQL host, user, and database"),
        ("postgresql://owner@127.0.0.1:invalid/example", [], "explicit PostgreSQL host, user, and database"),
        ("sqlite:///unused.db", [], "explicit PostgreSQL host, user, and database"),
        ("postgresql://owner@127.0.0.1/example?port=65432", [], "target options in query parameters"),
        (None, ["--status"], "cannot be combined"),
    ],
)
def test_hub_revision_cli_requires_an_explicit_postgres_target(monkeypatch, capsys, dsn, extra, message) -> None:
    from tldw_Server_API.app.core.AuthNZ import run_migrations

    async def unexpected_install(*_args: Any) -> None:
        pytest.fail("invalid arguments must not connect")

    monkeypatch.setattr(sys, "argv", ["run_migrations", "--mcp-hub-revisions", *extra])
    monkeypatch.setattr(run_migrations, "_resolve_sqlite_db_path", lambda _: pytest.fail("must not use the SQLite path"))
    monkeypatch.setattr(run_migrations, "_install_hub_revisions", unexpected_install)
    if dsn is None:
        monkeypatch.delenv("TLDW_AUTHNZ_MIGRATION_DSN", raising=False)
    else:
        monkeypatch.setenv("TLDW_AUTHNZ_MIGRATION_DSN", dsn)
    with pytest.raises(SystemExit) as exc:
        run_migrations.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_hub_revision_cli_validates_process_env_before_app_imports(monkeypatch, capsys) -> None:
    from tldw_Server_API.app.core.AuthNZ import run_migrations

    original_import = builtins.__import__

    def checked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {
            "tldw_Server_API.app.core.AuthNZ.database",
            "tldw_Server_API.app.core.AuthNZ.migrations",
            "tldw_Server_API.app.core.AuthNZ.settings",
        }:
            pytest.fail("missing deployment DSN must be rejected before loading app configuration")
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as launch:
        launch.setattr(builtins, "__import__", checked_import)
        launch.setattr(sys, "argv", ["run_migrations", "--mcp-hub-revisions"])
        launch.setattr(sys, "path", sys.path.copy())
        launch.delenv("TLDW_AUTHNZ_MIGRATION_DSN", raising=False)
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(run_migrations.__file__, run_name="__main__")
    assert exc.value.code == 2
    assert "requires TLDW_AUTHNZ_MIGRATION_DSN" in capsys.readouterr().err


def test_hub_revision_cli_redacts_connection_errors(monkeypatch) -> None:
    from tldw_Server_API.app.core.AuthNZ import run_migrations

    target = "postgresql://owner:synthetic@127.0.0.1/example"
    errors: list[str] = []

    async def fail(dsn: str, port: int) -> None:
        assert dsn == target
        assert port == 5432
        raise ConnectionError(dsn)

    monkeypatch.setattr(sys, "argv", ["run_migrations", "--mcp-hub-revisions"])
    monkeypatch.setenv("TLDW_AUTHNZ_MIGRATION_DSN", target)
    monkeypatch.setenv("PGPORT", "65432")
    monkeypatch.setattr(run_migrations, "_install_hub_revisions", fail)
    monkeypatch.setattr(run_migrations, "logger", SimpleNamespace(error=lambda s, *args: errors.append(s.format(*args))))
    with pytest.raises(SystemExit) as exc:
        run_migrations.main()
    assert exc.value.code == 1
    assert errors == ["MCP Hub revision migration failed (ConnectionError)"]


@pytest.mark.asyncio
async def test_hub_revision_repair_checks_function_authority_before_locking() -> None:
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg
    from tldw_Server_API.app.core.exceptions import SchemaReadinessError

    @asynccontextmanager
    async def transaction():
        yield

    connection = SimpleNamespace(
        transaction=transaction,
        fetchrow=AsyncMock(
            return_value={
                "selected_schema": "public",
                "public_profile_oid": 1,
                "visible_profile_oid": 1,
                "can_migrate": True,
                "can_repair_function": False,
            }
        ),
        fetchval=AsyncMock(return_value=False),
        execute=AsyncMock(),
    )
    with pytest.raises(SchemaReadinessError, match="revision function"):
        await ensure_mcp_permission_profile_revisions_pg(connection, hub_schema="public")
    connection.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_mcp_hub_tables_pg_backfills_workspace_profile_revisions(
    pg_temp_db, monkeypatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ import run_migrations
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _convert_question_mark_to_dollar
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_mcp_hub_tables_pg,
        ensure_mcp_permission_profile_revisions_pg,
    )
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.exceptions import SchemaReadinessError

    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres")
    pool = DatabasePool(
        Settings(
            _env_file=None,
            AUTH_MODE="single_user",
            DATABASE_URL=pg_temp_db["dsn"],
            JWT_SECRET_KEY=secrets.token_urlsafe(32),
        )
    )
    try:
        await pool.initialize()
        await pool.execute("""
            CREATE TABLE public.mcp_permission_profiles (
                id SERIAL PRIMARY KEY,
                name TEXT NOT NULL,
                owner_scope_type TEXT NOT NULL,
                owner_scope_id INTEGER,
                is_active BOOLEAN NOT NULL DEFAULT TRUE,
                mode TEXT NOT NULL DEFAULT 'custom',
                policy_document_json TEXT NOT NULL DEFAULT '{}'
            )
            """)
        await pool.execute("""
            INSERT INTO public.mcp_permission_profiles (id, name, owner_scope_type, owner_scope_id)
            VALUES (1, 'Legacy personal profile', 'user', 7)
            """)
        # The earlier Hub ensure added this column even before revision evidence existed.
        await pool.execute("ALTER TABLE public.mcp_permission_profiles ADD COLUMN path_scope_object_id INTEGER")
        repo = McpHubRepo(pool)
        assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None
        assert await ensure_mcp_hub_tables_pg(pool)
        assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None

        schema_owner = await asyncpg.connect(pg_temp_db["dsn"])
        try:
            await schema_owner.execute("CREATE SCHEMA shadow_hub; SET search_path = shadow_hub, public")
            # The table still resolves to public, but the current schema is wrong.
            with pytest.raises(SchemaReadinessError, match="public"):
                await ensure_mcp_permission_profile_revisions_pg(schema_owner, hub_schema="public")

            await schema_owner.execute(
                "SET search_path = public; CREATE TEMP TABLE mcp_permission_profiles (LIKE public.mcp_permission_profiles)"
            )
            # The current schema is correct, but the unqualified table resolves to pg_temp.
            assert await schema_owner.fetchval("SELECT pg_catalog.current_schema()") == "public"
            with pytest.raises(SchemaReadinessError, match="public"):
                await ensure_mcp_permission_profile_revisions_pg(schema_owner, hub_schema="public")
            assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None
            await schema_owner.execute("DROP TABLE pg_temp.mcp_permission_profiles")

            monkeypatch.setattr(sys, "argv", ["run_migrations", "--mcp-hub-revisions"])
            monkeypatch.setenv("TLDW_AUTHNZ_MIGRATION_DSN", pg_temp_db["dsn"])
            with monkeypatch.context() as restricted:
                restricted.setenv("TLDW_AUTHNZ_MIGRATION_DSN", pg_temp_db["dsn"] + "?role=pg_read_all_data")
                with pytest.raises(SystemExit) as refused:
                    await asyncio.to_thread(run_migrations.main)
                assert refused.value.code == 1
            assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None

            await asyncio.to_thread(run_migrations.main)
            snapshot = await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7)
            assert snapshot is not None
            assert re.fullmatch(r"[0-9a-f]{32}", snapshot.revision.eligibility_epoch)
            assert snapshot.revision.review_revision == 1
            await asyncio.to_thread(run_migrations.main)
            assert await repo.is_workspace_tool_profile_revision_current(snapshot.revision, owner_user_id=7)

            async with schema_owner.transaction():
                await schema_owner.execute("SET LOCAL ROLE pg_read_all_data")
                with pytest.raises(SchemaReadinessError, match="migration authority"):
                    await ensure_mcp_permission_profile_revisions_pg(schema_owner, hub_schema="public")
            assert await repo.is_workspace_tool_profile_revision_current(snapshot.revision, owner_user_id=7)

            await schema_owner.execute("ALTER TABLE public.mcp_permission_profiles DROP COLUMN review_revision")
            await asyncio.to_thread(run_migrations.main)
            repaired = await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7)
            assert repaired is not None
            assert repaired.revision.review_revision == 1
            assert repaired.revision.eligibility_epoch != snapshot.revision.eligibility_epoch

            await schema_owner.execute("""
                CREATE TEMP TABLE mcp_permission_profiles (LIKE public.mcp_permission_profiles INCLUDING ALL);
                INSERT INTO pg_temp.mcp_permission_profiles SELECT * FROM public.mcp_permission_profiles;
                UPDATE pg_temp.mcp_permission_profiles SET policy_document_json = '{"denied_tools":["notes.write"]}';
                CREATE TRIGGER mcp_permission_profiles_revision_guard BEFORE INSERT
                    ON pg_temp.mcp_permission_profiles
                    FOR EACH ROW EXECUTE FUNCTION public.mcp_permission_profiles_advance_revisions();
                """)

            async def fetch_shadow_row(query, params):
                return await schema_owner.fetchrow(_convert_question_mark_to_dollar(query, params), *params)

            shadow_repo = McpHubRepo(SimpleNamespace(pool=object(), _initialized=True, fetchone=fetch_shadow_row))
            assert await shadow_repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None
            assert await shadow_repo.get_workspace_tool_profile_document(1, owner_user_id=7) == {
                "denied_tools": ["notes.write"]
            }
        finally:
            await schema_owner.close()
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_ensure_mcp_hub_tables_pg_creates_required_tables(test_db_pool) -> None:
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
        ensure_mcp_hub_tables_pg,
    )

    assert await ensure_mcp_hub_tables_pg(test_db_pool)

    rows = await test_db_pool.fetch(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name IN (
            'mcp_acp_profiles',
            'mcp_approval_decisions',
            'mcp_approval_policies',
            'mcp_capability_adapter_mappings',
            'mcp_credential_bindings',
            'mcp_external_servers',
            'mcp_external_server_credential_slots',
            'mcp_external_server_secrets',
            'mcp_external_server_slot_secrets',
            'mcp_governance_pack_objects',
            'mcp_governance_packs',
            'mcp_permission_profiles',
            'mcp_policy_assignments',
            'mcp_policy_audit_history',
            'mcp_policy_overrides',
            'mcp_shared_workspaces',
            'mcp_workspace_set_objects',
            'mcp_workspace_set_object_members'
          )
        """
    )
    names = {str(row["table_name"]) for row in rows}

    assert "mcp_acp_profiles" in names
    assert "mcp_approval_decisions" in names
    assert "mcp_approval_policies" in names
    assert "mcp_capability_adapter_mappings" in names
    assert "mcp_credential_bindings" in names
    assert "mcp_external_servers" in names
    assert "mcp_external_server_credential_slots" in names
    assert "mcp_external_server_secrets" in names
    assert "mcp_external_server_slot_secrets" in names
    assert "mcp_governance_pack_objects" in names
    assert "mcp_governance_packs" in names
    assert "mcp_permission_profiles" in names
    assert "mcp_policy_assignments" in names
    assert "mcp_policy_audit_history" in names
    assert "mcp_policy_overrides" in names
    assert "mcp_shared_workspaces" in names
    assert "mcp_workspace_set_objects" in names
    assert "mcp_workspace_set_object_members" in names

    column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_approval_decisions'
          AND column_name IN ('consume_on_match', 'consumed_at')
        """
    )
    column_names = {str(row["column_name"]) for row in column_rows}
    assert "consume_on_match" in column_names
    assert "consumed_at" in column_names

    override_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_policy_overrides'
          AND column_name IN ('is_active')
        """
    )
    override_column_names = {str(row["column_name"]) for row in override_column_rows}
    assert "is_active" in override_column_names

    governance_pack_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_governance_packs'
          AND column_name IN (
            'pack_id',
            'pack_version',
            'bundle_digest',
            'manifest_json',
            'normalized_ir_json',
            'owner_scope_type',
            'owner_scope_id'
          )
        """
    )
    governance_pack_column_names = {str(row["column_name"]) for row in governance_pack_column_rows}
    assert "pack_id" in governance_pack_column_names
    assert "pack_version" in governance_pack_column_names
    assert "bundle_digest" in governance_pack_column_names
    assert "manifest_json" in governance_pack_column_names
    assert "normalized_ir_json" in governance_pack_column_names
    assert "owner_scope_type" in governance_pack_column_names
    assert "owner_scope_id" in governance_pack_column_names

    capability_mapping_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_capability_adapter_mappings'
          AND column_name IN (
            'mapping_id',
            'owner_scope_type',
            'owner_scope_id',
            'capability_name',
            'adapter_contract_version',
            'resolved_policy_document_json',
            'supported_environment_requirements_json',
            'is_active'
          )
        """
    )
    capability_mapping_column_names = {
        str(row["column_name"]) for row in capability_mapping_column_rows
    }
    assert "mapping_id" in capability_mapping_column_names
    assert "owner_scope_type" in capability_mapping_column_names
    assert "owner_scope_id" in capability_mapping_column_names
    assert "capability_name" in capability_mapping_column_names
    assert "adapter_contract_version" in capability_mapping_column_names
    assert "resolved_policy_document_json" in capability_mapping_column_names
    assert "supported_environment_requirements_json" in capability_mapping_column_names
    assert "is_active" in capability_mapping_column_names

    governance_object_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_governance_pack_objects'
          AND column_name IN ('governance_pack_id', 'object_type', 'object_id', 'source_object_id')
        """
    )
    governance_object_column_names = {str(row["column_name"]) for row in governance_object_column_rows}
    assert "governance_pack_id" in governance_object_column_names
    assert "object_type" in governance_object_column_names
    assert "object_id" in governance_object_column_names
    assert "source_object_id" in governance_object_column_names

    assignment_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_policy_assignments'
          AND column_name IN ('workspace_source_mode', 'workspace_set_object_id', 'is_immutable')
        """
    )
    assignment_column_names = {str(row["column_name"]) for row in assignment_column_rows}
    assert "is_immutable" in assignment_column_names
    assert "workspace_source_mode" in assignment_column_names
    assert "workspace_set_object_id" in assignment_column_names

    profile_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_permission_profiles'
          AND column_name IN ('is_immutable')
        """
    )
    profile_column_names = {str(row["column_name"]) for row in profile_column_rows}
    assert "is_immutable" in profile_column_names

    approval_policy_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_approval_policies'
          AND column_name IN ('is_immutable')
        """
    )
    approval_policy_column_names = {str(row["column_name"]) for row in approval_policy_column_rows}
    assert "is_immutable" in approval_policy_column_names

    workspace_set_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_workspace_set_objects'
          AND column_name IN ('name', 'owner_scope_type', 'owner_scope_id')
        """
    )
    workspace_set_column_names = {str(row["column_name"]) for row in workspace_set_column_rows}
    assert "name" in workspace_set_column_names
    assert "owner_scope_type" in workspace_set_column_names
    assert "owner_scope_id" in workspace_set_column_names

    workspace_member_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_workspace_set_object_members'
          AND column_name IN ('workspace_set_object_id', 'workspace_id')
        """
    )
    workspace_member_column_names = {str(row["column_name"]) for row in workspace_member_column_rows}
    assert "workspace_set_object_id" in workspace_member_column_names
    assert "workspace_id" in workspace_member_column_names

    shared_workspace_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_shared_workspaces'
          AND column_name IN ('workspace_id', 'display_name', 'absolute_root', 'owner_scope_type', 'owner_scope_id')
        """
    )
    shared_workspace_column_names = {str(row["column_name"]) for row in shared_workspace_column_rows}
    assert "workspace_id" in shared_workspace_column_names
    assert "display_name" in shared_workspace_column_names
    assert "absolute_root" in shared_workspace_column_names
    assert "owner_scope_type" in shared_workspace_column_names
    assert "owner_scope_id" in shared_workspace_column_names

    external_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_external_servers'
          AND column_name IN ('server_source', 'legacy_source_ref', 'superseded_by_server_id')
        """
    )
    external_column_names = {str(row["column_name"]) for row in external_column_rows}
    assert "server_source" in external_column_names
    assert "legacy_source_ref" in external_column_names
    assert "superseded_by_server_id" in external_column_names

    binding_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_credential_bindings'
          AND column_name IN ('binding_mode', 'slot_name')
        """
    )
    binding_column_names = {str(row["column_name"]) for row in binding_column_rows}
    assert "binding_mode" in binding_column_names
    assert "slot_name" in binding_column_names

    slot_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_external_server_credential_slots'
          AND column_name IN ('slot_name', 'display_name', 'secret_kind', 'privilege_class', 'is_required')
        """
    )
    slot_column_names = {str(row["column_name"]) for row in slot_column_rows}
    assert "slot_name" in slot_column_names
    assert "display_name" in slot_column_names
    assert "secret_kind" in slot_column_names
    assert "privilege_class" in slot_column_names
    assert "is_required" in slot_column_names

    slot_secret_column_rows = await test_db_pool.fetch(
        """
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'mcp_external_server_slot_secrets'
          AND column_name IN ('slot_id', 'encrypted_blob', 'key_hint')
        """
    )
    slot_secret_column_names = {str(row["column_name"]) for row in slot_secret_column_rows}
    assert "slot_id" in slot_secret_column_names
    assert "encrypted_blob" in slot_secret_column_names
    assert "key_hint" in slot_secret_column_names

    binding_index_rows = await test_db_pool.fetch(
        """
        SELECT indexname
        FROM pg_indexes
        WHERE schemaname = 'public'
          AND tablename = 'mcp_credential_bindings'
          AND indexname = 'uq_mcp_credential_bindings_target_server_slot'
        """
    )
    binding_index_names = {str(row["indexname"]) for row in binding_index_rows}
    assert "uq_mcp_credential_bindings_target_server_slot" in binding_index_names

    slot_index_rows = await test_db_pool.fetch(
        """
        SELECT indexname
        FROM pg_indexes
        WHERE schemaname = 'public'
          AND tablename = 'mcp_external_server_credential_slots'
          AND indexname = 'uq_mcp_external_server_slots_server_slot'
        """
    )
    slot_index_names = {str(row["indexname"]) for row in slot_index_rows}
    assert "uq_mcp_external_server_slots_server_slot" in slot_index_names

    workspace_member_index_rows = await test_db_pool.fetch(
        """
        SELECT indexname
        FROM pg_indexes
        WHERE schemaname = 'public'
          AND tablename = 'mcp_workspace_set_object_members'
          AND indexname = 'uq_mcp_workspace_set_object_members'
        """
    )
    workspace_member_index_names = {str(row["indexname"]) for row in workspace_member_index_rows}
    assert "uq_mcp_workspace_set_object_members" in workspace_member_index_names

    shared_workspace_index_rows = await test_db_pool.fetch(
        """
        SELECT indexname
        FROM pg_indexes
        WHERE schemaname = 'public'
          AND tablename = 'mcp_shared_workspaces'
          AND indexname = 'uq_mcp_shared_workspaces_scope_workspace'
        """
    )
    shared_workspace_index_names = {str(row["indexname"]) for row in shared_workspace_index_rows}
    assert "uq_mcp_shared_workspaces_scope_workspace" in shared_workspace_index_names
