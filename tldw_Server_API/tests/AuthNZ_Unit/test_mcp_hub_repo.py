from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import pytest_asyncio

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)


@pytest.mark.asyncio
async def test_repo_can_crud_acp_profile(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    created = await repo.create_acp_profile(
        name="default-dev",
        owner_scope_type="org",
        owner_scope_id=42,
        profile_json='{"sandbox":"strict"}',
        actor_id=1,
    )
    assert created["name"] == "default-dev"

    fetched = await repo.get_acp_profile(int(created["id"]))
    assert fetched is not None
    assert fetched["name"] == "default-dev"
    assert fetched["owner_scope_type"] == "org"
    assert int(fetched["owner_scope_id"]) == 42

    listed = await repo.list_acp_profiles(owner_scope_type="org", owner_scope_id=42)
    assert len(listed) == 1
    assert listed[0]["name"] == "default-dev"

    updated = await repo.update_acp_profile(
        int(created["id"]),
        name="default-prod",
        profile_json='{"sandbox":"relaxed"}',
        is_active=False,
        actor_id=2,
    )
    assert updated is not None
    assert updated["name"] == "default-prod"
    assert updated["is_active"] is False

    deleted = await repo.delete_acp_profile(int(created["id"]))
    assert deleted is True
    missing = await repo.get_acp_profile(int(created["id"]))
    assert missing is None


@pytest.mark.asyncio
async def test_repo_external_server_secret_is_stored_separately(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="stdio",
        config_json='{"cmd":"npx"}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )
    await repo.upsert_external_secret(
        server_id="docs",
        encrypted_blob='{"ciphertext":"abc"}',
        key_hint="cdef",
        actor_id=1,
    )

    row = await repo.get_external_server("docs")
    assert row is not None
    assert row["id"] == "docs"
    assert row["secret_configured"] is True
    assert "encrypted_blob" not in row

    secret = await repo.get_external_secret("docs")
    assert secret is not None
    assert secret["server_id"] == "docs"
    assert secret["encrypted_blob"] == '{"ciphertext":"abc"}'


@pytest.mark.asyncio
async def test_repo_ensure_tables_requires_governance_pack_distribution_tables(tmp_path, monkeypatch, fresh_services) -> None:
    import sqlite3
    from contextlib import closing

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    # Corrupt only the disposable fixture schema; managed runtime DDL stays guarded.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP TABLE mcp_governance_pack_source_candidates")
        conn.execute("DROP TABLE mcp_governance_pack_trust_policy")
        conn.commit()

    with pytest.raises(RuntimeError, match="mcp_governance_pack_source_candidates"):
        await repo.ensure_tables()


@pytest.mark.asyncio
async def test_repo_can_crud_permission_profile_and_policy_assignment(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    profile = await repo.create_permission_profile(
        name="Read Current Folder",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        policy_document={
            "capabilities": ["filesystem.read"],
            "path_scope": "cwd_descendants",
        },
        actor_id=7,
        description="Read-only profile for the current workspace",
        is_active=True,
    )
    assert profile["name"] == "Read Current Folder"
    assert profile["owner_scope_type"] == "user"
    assert int(profile["owner_scope_id"]) == 7
    assert profile["policy_document"]["capabilities"] == ["filesystem.read"]

    assignment = await repo.create_policy_assignment(
        target_type="persona",
        target_id="researcher",
        owner_scope_type="user",
        owner_scope_id=7,
        profile_id=int(profile["id"]),
        inline_policy_document={"approval_mode": "ask_outside_profile"},
        approval_policy_id=None,
        actor_id=7,
        is_active=True,
    )
    assert assignment["target_type"] == "persona"
    assert assignment["target_id"] == "researcher"
    assert int(assignment["profile_id"]) == int(profile["id"])
    assert assignment["inline_policy_document"]["approval_mode"] == "ask_outside_profile"

    fetched = await repo.get_policy_assignment(int(assignment["id"]))
    assert fetched is not None
    assert fetched["target_type"] == "persona"
    assert fetched["target_id"] == "researcher"

    listed = await repo.list_policy_assignments(owner_scope_type="user", owner_scope_id=7)
    assert len(listed) == 1
    assert listed[0]["target_type"] == "persona"
    assert listed[0]["inline_policy_document"]["approval_mode"] == "ask_outside_profile"

    updated = await repo.update_policy_assignment(
        int(assignment["id"]),
        inline_policy_document={"approval_mode": "ask_every_time"},
        actor_id=8,
    )
    assert updated is not None
    assert updated["inline_policy_document"]["approval_mode"] == "ask_every_time"

    deleted = await repo.delete_policy_assignment(int(assignment["id"]))
    assert deleted is True
    missing = await repo.get_policy_assignment(int(assignment["id"]))
    assert missing is None


@pytest_asyncio.fixture
async def workspace_profile_repo(tmp_path, monkeypatch, fresh_services):
    """Use a disposable SQLite AuthNZ store for strict policy read tests."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "workspace_profiles.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(db_path)
    repo = McpHubRepo(pool)
    await repo.ensure_tables()
    return repo


@pytest.mark.asyncio
async def test_workspace_profile_read_tracks_current_same_owner_document(workspace_profile_repo) -> None:
    repo = workspace_profile_repo
    profile = await repo.create_permission_profile(
        name="Workspace tool profile",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        policy_document={"denied_tools": ["media.search"]},
        actor_id=7,
    )
    profile_id = profile["id"]
    fetch = repo.get_workspace_tool_profile_document

    assert await fetch(profile_id, owner_user_id=7) == {"denied_tools": ["media.search"]}
    assert await fetch(profile_id, owner_user_id=8) is None
    assert await fetch(profile_id + 1, owner_user_id=7) is None

    await repo.update_permission_profile(profile_id, policy_document={}, actor_id=7)
    assert await fetch(profile_id, owner_user_id=7) == {}

    await repo.update_permission_profile(profile_id, is_active=False, actor_id=7)
    assert await fetch(profile_id, owner_user_id=7) is None

    await repo.update_permission_profile(profile_id, is_active=True, owner_scope_type="org", actor_id=7)
    assert await fetch(profile_id, owner_user_id=7) is None


@pytest.mark.asyncio
async def test_workspace_profile_read_rejects_linked_path_scope(workspace_profile_repo) -> None:
    repo = workspace_profile_repo
    path_scope = await repo.create_path_scope_object(
        name="Current Workspace root",
        owner_scope_type="user",
        owner_scope_id=7,
        path_scope_document={"path_scope_mode": "workspace_root"},
        actor_id=7,
    )
    profile = await repo.create_permission_profile(
        name="Path-bound profile",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        path_scope_object_id=path_scope["id"],
        policy_document={},
        actor_id=7,
    )

    assert await repo.get_workspace_tool_profile_document(profile["id"], owner_user_id=7) is None
    assert await repo.get_workspace_tool_profile_snapshot(profile["id"], owner_user_id=7) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_document",
    [
        "{",
        "null",
        "[]",
        '"not an object"',
        '{"denied_tools":["media.search"],"denied_tools":[]}',
        '{"allowed_tools":[NaN]}',
        '{"allowed_tools":[1e400]}',
        b"{}",
    ],
)
async def test_workspace_profile_read_never_defaults_invalid_stored_document(
    workspace_profile_repo,
    raw_document: str | bytes,
) -> None:
    repo = workspace_profile_repo
    profile = await repo.create_permission_profile(
        name="Malformed profile fixture",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        policy_document={},
        actor_id=7,
    )
    await repo.db_pool.execute(
        "UPDATE mcp_permission_profiles SET policy_document_json = ? WHERE id = ?",
        (raw_document, profile["id"]),
    )

    assert await repo.get_workspace_tool_profile_document(profile["id"], owner_user_id=7) is None
    assert await repo.get_workspace_tool_profile_snapshot(profile["id"], owner_user_id=7) is None


@pytest.mark.asyncio
async def test_workspace_profile_read_rejects_invalid_ids_and_active_flag(workspace_profile_repo) -> None:
    repo = workspace_profile_repo
    profile = await repo.create_permission_profile(
        name="Strict read fixture",
        owner_scope_type="user",
        owner_scope_id=1,
        mode="custom",
        policy_document={},
        actor_id=1,
    )
    profile_id = profile["id"]
    fetch = repo.get_workspace_tool_profile_document
    for invalid_id in (True, str(profile_id), 0, 2**31):
        assert await fetch(invalid_id, owner_user_id=1) is None
    for invalid_owner in (True, "1", 0, 2**31):
        assert await fetch(profile_id, owner_user_id=invalid_owner) is None

    await repo.db_pool.execute("UPDATE mcp_permission_profiles SET is_active = 2 WHERE id = ?", (profile_id,))
    assert await fetch(profile_id, owner_user_id=1) is None
    assert await repo.get_workspace_tool_profile_snapshot(profile_id, owner_user_id=1) is None


@pytest.mark.asyncio
async def test_workspace_profile_missing_pg_revision_schema_does_not_break_legacy_hub(monkeypatch) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    import asyncpg

    from tldw_Server_API.app.core.AuthNZ import pg_migrations_extra
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import MCP_HUB_REQUIRED_TABLES, McpHubRepo

    # A serving role may inspect its Hub tables, but must never run revision DDL.
    installer = AsyncMock()
    monkeypatch.setattr(pg_migrations_extra, "ensure_mcp_permission_profile_revisions_pg", installer)
    conn = SimpleNamespace(
        fetchval=AsyncMock(return_value=False),
        fetch=AsyncMock(return_value=[{"table_name": name} for name in MCP_HUB_REQUIRED_TABLES]),
        execute=AsyncMock(),
    )
    pool = DatabasePool()
    pool.pool = Mock(spec=asyncpg.Pool)
    pool._initialized = True
    pool.transaction = Mock(side_effect=lambda: nullcontext(conn))
    pool.fetchone = AsyncMock(side_effect=[asyncpg.UndefinedColumnError(), {"policy_document_json": "{}"}])
    repo = McpHubRepo(pool)
    await repo.ensure_tables()
    conn.execute.assert_not_awaited()
    installer.assert_not_awaited()
    assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None
    pool.fetchone.assert_awaited_once()
    snapshot_sql = " ".join(pool.fetchone.await_args.args[0].split())
    assert "FROM public.mcp_permission_profiles" in snapshot_sql
    assert (
        "pg_catalog.to_regclass('mcp_permission_profiles')::pg_catalog.oid "
        "OPERATOR(pg_catalog.=) pg_catalog.to_regclass('public.mcp_permission_profiles')::pg_catalog.oid"
    ) in snapshot_sql
    assert await repo.get_workspace_tool_profile_document(1, owner_user_id=7) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hub_schema", "current_schema", "visible_oid", "public_oid"),
    [
        ("shadow_hub", "public", 1, 1),
        ("public", "shadow_hub", 1, 1),
        ("public", "public", 2, 1),
        ("public", "public", None, None),
    ],
    ids=["unsupported-target", "wrong-current-schema", "shadow-table", "missing-table"],
)
async def test_workspace_profile_pg_installer_refuses_unproven_schema(
    hub_schema, current_schema, visible_oid, public_oid
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg
    from tldw_Server_API.app.core.exceptions import SchemaReadinessError

    conn = SimpleNamespace(
        transaction=nullcontext,
        fetchrow=AsyncMock(
            return_value={
                "selected_schema": current_schema,
                "visible_profile_oid": visible_oid,
                "public_profile_oid": public_oid,
            }
        ),
        fetchval=AsyncMock(),
        execute=AsyncMock(),
    )
    with pytest.raises(SchemaReadinessError, match="public"):
        await ensure_mcp_permission_profile_revisions_pg(conn, hub_schema=hub_schema)
    assert conn.fetchrow.await_count == (1 if hub_schema == "public" else 0)
    conn.fetchval.assert_not_awaited()
    conn.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_workspace_profile_snapshot_does_not_initialize_pool(workspace_profile_repo, monkeypatch) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo, WorkspaceToolProfileRevision

    async def unexpected_initialize() -> None:
        pytest.fail("An internal Workspace read must not initialize or migrate the Hub pool")

    pool = DatabasePool(workspace_profile_repo.db_pool.settings)
    monkeypatch.setattr(pool, "initialize", unexpected_initialize)
    repo = McpHubRepo(pool)
    assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None
    evidence = WorkspaceToolProfileRevision(1, 7, "f" * 32, 1)
    assert not await repo.is_workspace_tool_profile_revision_current(evidence, owner_user_id=7)


@pytest.mark.asyncio
async def test_workspace_profile_snapshot_does_not_recreate_missing_sqlite_file(
    workspace_profile_repo, monkeypatch, tmp_path
) -> None:
    repo = workspace_profile_repo
    missing_path = tmp_path / "absent.db"
    monkeypatch.setattr(repo.db_pool, "db_path", str(missing_path))
    monkeypatch.setattr(repo.db_pool, "_sqlite_fs_path", str(missing_path))

    assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None
    assert not missing_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///:memory:",
        "file:workspace?mode=memory&cache=shared",
        "file:/workspace?vfs=memdb",
        "file:?cache=private",
    ],
    ids=["memory", "named-memory", "memory-vfs", "temporary"],
)
async def test_workspace_profile_snapshot_refuses_non_file_sqlite(workspace_profile_repo, monkeypatch, url) -> None:
    repo = workspace_profile_repo
    db_path, uri, fs_path = repo.db_pool._resolve_sqlite_paths(url)
    monkeypatch.setattr(repo.db_pool, "db_path", db_path)
    monkeypatch.setattr(repo.db_pool, "_sqlite_uri", uri)
    monkeypatch.setattr(repo.db_pool, "_sqlite_fs_path", fs_path)

    def unexpected_connect(*args, **kwargs):
        pytest.fail("A Workspace snapshot must not open a new database for a non-file SQLite pool")

    with monkeypatch.context() as read:
        read.setattr("aiosqlite.connect", unexpected_connect)
        assert await repo.get_workspace_tool_profile_snapshot(1, owner_user_id=7) is None


@pytest.mark.asyncio
async def test_workspace_profile_snapshot_sqlite_preserves_journal_mode(
    workspace_profile_repo, monkeypatch, tmp_path
) -> None:
    import sqlite3
    from contextlib import closing

    repo = workspace_profile_repo
    profile = await repo.create_permission_profile(
        name="File-backed profile",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        policy_document={},
        actor_id=7,
    )
    target = tmp_path / "delete-mode.db"
    with closing(sqlite3.connect(repo.db_pool.db_path)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
        assert copy.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    monkeypatch.setattr(repo.db_pool, "db_path", str(target))
    monkeypatch.setattr(repo.db_pool, "_sqlite_fs_path", str(target))

    assert await repo.get_workspace_tool_profile_snapshot(profile["id"], owner_user_id=7) is not None
    with closing(sqlite3.connect(target)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("delete",)


@pytest.mark.asyncio
async def test_workspace_profile_snapshot_sqlite_reads_committed_wal_policy(workspace_profile_repo) -> None:
    repo = workspace_profile_repo
    profile = await repo.create_permission_profile(
        name="WAL profile",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        policy_document={},
        actor_id=7,
    )
    pool = repo.db_pool
    profile_id = profile["id"]
    # Keep the writer open so the committed edit can still be in the WAL.
    async with pool.acquire_statement_autocommit() as writer:
        await writer.execute(
            "UPDATE mcp_permission_profiles SET policy_document_json = ? WHERE id = ?",
            ('{"denied_tools":["notes.write"]}', profile_id),
        )
        snapshot = await repo.get_workspace_tool_profile_snapshot(profile_id, owner_user_id=7)
        assert snapshot is not None
        assert snapshot.policy_document == {"denied_tools": ["notes.write"]}
        assert snapshot.revision.review_revision == 2


@pytest.mark.asyncio
async def test_workspace_profile_compare_refuses_foreign_and_invalid_evidence(workspace_profile_repo) -> None:
    repo = workspace_profile_repo
    profile = await repo.create_permission_profile(
        name="Revision fixture",
        owner_scope_type="user",
        owner_scope_id=1,
        mode="custom",
        policy_document={},
        actor_id=1,
    )
    profile_id = profile["id"]
    snapshot = await repo.get_workspace_tool_profile_snapshot(profile_id, owner_user_id=1)
    assert snapshot is not None
    assert snapshot.policy_document == {}
    assert snapshot.revision.owner_user_id == 1
    assert await repo.get_workspace_tool_profile_snapshot(profile_id, owner_user_id=2) is None
    is_current = repo.is_workspace_tool_profile_revision_current
    assert not await is_current(snapshot.revision, owner_user_id=2)
    assert not await is_current(snapshot.revision, owner_user_id=True)
    assert not await is_current(None, owner_user_id=1)
    for changes in (
        {"profile_id": True},
        {"owner_user_id": True},
        {"eligibility_epoch": "not an epoch"},
        {"review_revision": True},
        {"review_revision": 1.0},
        {"review_revision": 0},
        {"review_revision": 2**63},
    ):
        assert not await is_current(replace(snapshot.revision, **changes), owner_user_id=1)

    await repo.db_pool.execute(
        "UPDATE mcp_permission_profiles SET policy_document_json = '[' WHERE id = ?", (profile_id,)
    )
    matching_tokens = replace(snapshot.revision, review_revision=snapshot.revision.review_revision + 1)
    assert not await is_current(matching_tokens, owner_user_id=1)


@pytest.mark.asyncio
async def test_repo_update_policy_assignment_can_clear_nullable_fields(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    profile = await repo.create_permission_profile(
        name="Runtime Profile",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="custom",
        policy_document={"capabilities": ["filesystem.read"]},
        actor_id=7,
    )
    assignment = await repo.create_policy_assignment(
        target_type="persona",
        target_id="researcher",
        owner_scope_type="user",
        owner_scope_id=7,
        profile_id=int(profile["id"]),
        inline_policy_document={"approval_mode": "ask_outside_profile"},
        approval_policy_id=9,
        actor_id=7,
        is_active=True,
    )

    updated = await repo.update_policy_assignment(
        int(assignment["id"]),
        profile_id=None,
        approval_policy_id=None,
        actor_id=8,
    )

    assert updated is not None
    assert updated["profile_id"] is None
    assert updated["approval_policy_id"] is None


@pytest.mark.asyncio
async def test_repo_can_crud_workspace_set_objects_and_named_assignment_source(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    workspace_set = await repo.create_workspace_set_object(
        name="Primary Research Roots",
        owner_scope_type="user",
        owner_scope_id=7,
        actor_id=7,
        description="Reusable workspace set",
        is_active=True,
    )
    assert workspace_set["name"] == "Primary Research Roots"
    assert workspace_set["owner_scope_type"] == "user"
    assert int(workspace_set["owner_scope_id"]) == 7

    member = await repo.add_workspace_set_member(
        int(workspace_set["id"]),
        workspace_id="workspace-alpha",
        actor_id=7,
    )
    assert member["workspace_id"] == "workspace-alpha"

    listed_members = await repo.list_workspace_set_members(int(workspace_set["id"]))
    assert [row["workspace_id"] for row in listed_members] == ["workspace-alpha"]

    assignment = await repo.create_policy_assignment(
        target_type="persona",
        target_id="researcher",
        owner_scope_type="user",
        owner_scope_id=7,
        profile_id=None,
        path_scope_object_id=None,
        workspace_source_mode="named",
        workspace_set_object_id=int(workspace_set["id"]),
        inline_policy_document={"approval_mode": "ask_outside_profile"},
        approval_policy_id=None,
        actor_id=7,
        is_active=True,
    )
    assert assignment["workspace_source_mode"] == "named"
    assert int(assignment["workspace_set_object_id"]) == int(workspace_set["id"])

    updated_assignment = await repo.update_policy_assignment(
        int(assignment["id"]),
        workspace_source_mode="inline",
        workspace_set_object_id=None,
        actor_id=8,
    )
    assert updated_assignment is not None
    assert updated_assignment["workspace_source_mode"] == "inline"
    assert updated_assignment["workspace_set_object_id"] is None

    deleted_member = await repo.delete_workspace_set_member(
        int(workspace_set["id"]),
        "workspace-alpha",
    )
    assert deleted_member is True

    deleted_workspace_set = await repo.delete_workspace_set_object(int(workspace_set["id"]))
    assert deleted_workspace_set is True


@pytest.mark.asyncio
async def test_repo_can_crud_shared_workspaces(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    created = await repo.create_shared_workspace_entry(
        workspace_id="shared-docs",
        display_name="Shared Docs",
        absolute_root="/srv/shared/docs",
        owner_scope_type="team",
        owner_scope_id=21,
        actor_id=9,
        is_active=True,
    )
    assert created["workspace_id"] == "shared-docs"
    assert created["display_name"] == "Shared Docs"
    assert created["absolute_root"] == "/srv/shared/docs"
    assert created["owner_scope_type"] == "team"
    assert int(created["owner_scope_id"]) == 21

    listed = await repo.list_shared_workspace_entries(owner_scope_type="team", owner_scope_id=21)
    assert len(listed) == 1
    assert listed[0]["workspace_id"] == "shared-docs"

    updated = await repo.update_shared_workspace_entry(
        int(created["id"]),
        display_name="Shared Docs Root",
        is_active=False,
        actor_id=10,
    )
    assert updated is not None
    assert updated["display_name"] == "Shared Docs Root"
    assert updated["is_active"] is False

    deleted = await repo.delete_shared_workspace_entry(int(created["id"]))
    assert deleted is True


@pytest.mark.asyncio
async def test_repo_can_crud_approval_policy_and_match_active_decision(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    policy = await repo.create_approval_policy(
        name="Outside Profile",
        description="Require approval for tools outside the active profile",
        owner_scope_type="user",
        owner_scope_id=7,
        mode="ask_outside_profile",
        rules={"duration_options": ["once", "session"]},
        actor_id=7,
        is_active=True,
    )
    assert policy["name"] == "Outside Profile"
    assert policy["mode"] == "ask_outside_profile"
    assert policy["rules"]["duration_options"] == ["once", "session"]

    listed = await repo.list_approval_policies(owner_scope_type="user", owner_scope_id=7)
    assert len(listed) == 1
    assert listed[0]["name"] == "Outside Profile"

    updated = await repo.update_approval_policy(
        int(policy["id"]),
        mode="temporary_elevation_allowed",
        rules={"duration_options": ["session"]},
        actor_id=8,
    )
    assert updated is not None
    assert updated["mode"] == "temporary_elevation_allowed"
    assert updated["rules"]["duration_options"] == ["session"]

    expires_at = datetime.now(timezone.utc) + timedelta(minutes=15)
    decision = await repo.create_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-1",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        decision="approved",
        expires_at=expires_at,
        consume_on_match=False,
        actor_id=7,
    )
    assert decision["decision"] == "approved"
    assert decision["consume_on_match"] is False

    # The absence of a policy is a distinct approval context.
    policyless = {
        "approval_policy_id": None,
        "context_key": "user:7|persona:researcher",
        "conversation_id": "sess-1",
        "tool_name": "Bash",
        "scope_key": "tool:Bash|command:git-status",
        "decision": "approved",
        "now": datetime.now(timezone.utc),
    }
    assert await repo.find_active_approval_decision(**policyless) is None

    matched = await repo.find_active_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-1",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        decision="approved",
        now=datetime.now(timezone.utc),
    )
    assert matched is not None
    assert matched["decision"] == "approved"
    assert matched["tool_name"] == "Bash"

    expired = await repo.expire_approval_decision(
        int(decision["id"]),
        expires_at=datetime.now(timezone.utc),
    )
    assert expired is not None

    after_consume = await repo.find_active_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-1",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        decision="approved",
        now=datetime.now(timezone.utc),
    )
    assert after_consume is None

    single_use = await repo.create_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-1",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        decision="approved",
        expires_at=None,
        consume_on_match=True,
        actor_id=7,
    )
    assert single_use["consume_on_match"] is True
    policyless.pop("decision")
    assert await repo.consume_active_approval_decision(**policyless) is None

    consumed = await repo.consume_active_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-1",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        now=datetime.now(timezone.utc),
    )
    assert consumed is not None
    assert consumed["id"] == single_use["id"]
    assert consumed["consumed_at"] is not None

    consumed_again = await repo.consume_active_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-1",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        now=datetime.now(timezone.utc),
    )
    assert consumed_again is None

    wildcard_candidate = await repo.create_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id=None,
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        decision="approved",
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        consume_on_match=False,
        actor_id=7,
    )
    assert wildcard_candidate["conversation_id"] is None

    should_not_match_foreign_conversation = await repo.find_active_approval_decision(
        approval_policy_id=int(policy["id"]),
        context_key="user:7|persona:researcher",
        conversation_id="sess-2",
        tool_name="Bash",
        scope_key="tool:Bash|command:git-status",
        decision="approved",
        now=datetime.now(timezone.utc),
    )
    assert should_not_match_foreign_conversation is None

    deleted = await repo.delete_approval_policy(int(policy["id"]))
    assert deleted is True
    policyless.update(conversation_id=None, now=datetime.now(timezone.utc))
    assert await repo.find_active_approval_decision(**policyless) is None
    unbound = await repo.create_approval_decision(
        approval_policy_id=None, context_key=policyless["context_key"], conversation_id=None,
        tool_name="Bash", scope_key=policyless["scope_key"], decision="approved",
        consume_on_match=True, actor_id=7,
    )
    consumed = await repo.consume_active_approval_decision(**policyless)
    assert consumed["id"] == unbound["id"]
    assert await repo.consume_active_approval_decision(**policyless) is None


@pytest.mark.asyncio
async def test_repo_credential_binding_is_unique_per_target_and_server(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"url":"wss://docs.example/ws"}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )

    first = await repo.create_credential_binding(
        binding_target_type="profile",
        binding_target_id="11",
        external_server_id="docs",
        credential_ref="server",
        binding_mode="grant",
        usage_rules={},
        actor_id=1,
    )
    assert first["binding_mode"] == "grant"

    with pytest.raises(Exception):
        await repo.create_credential_binding(
            binding_target_type="profile",
            binding_target_id="11",
            external_server_id="docs",
            credential_ref="server",
            binding_mode="grant",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_rejects_disable_binding_for_profile_target(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"url":"wss://docs.example/ws"}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )

    with pytest.raises(ValueError):
        await repo.create_credential_binding(
            binding_target_type="profile",
            binding_target_id="11",
            external_server_id="docs",
            credential_ref="server",
            binding_mode="disable",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_rejects_explicit_server_credential_ref_for_disable_binding(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"url":"wss://docs.example/ws"}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )

    with pytest.raises(ValueError, match="disable bindings may not store explicit credential refs"):
        await repo.create_credential_binding(
            binding_target_type="assignment",
            binding_target_id="11",
            external_server_id="docs",
            credential_ref="managed_secret_ref:17",
            binding_mode="disable",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_rejects_explicit_server_credential_ref_for_disable_binding(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"url":"wss://docs.example/ws"}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )

    with pytest.raises(ValueError, match="disable bindings may not store explicit credential refs"):
        await repo.create_credential_binding(
            binding_target_type="assignment",
            binding_target_id="11",
            external_server_id="docs",
            credential_ref="managed:shared-docs-token",
            binding_mode="disable",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_credential_slot_name_is_unique_per_server(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"websocket":{"url":"wss://docs.example/ws"}}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )

    first = await repo.create_external_server_credential_slot(
        server_id="docs",
        slot_name="token_readonly",
        display_name="Read-only token",
        secret_kind="bearer_token",
        privilege_class="read",
        is_required=True,
        actor_id=1,
    )
    assert first["slot_name"] == "token_readonly"

    with pytest.raises(ValueError):
        await repo.create_external_server_credential_slot(
            server_id="docs",
            slot_name="token_readonly",
            display_name="Duplicate read-only token",
            secret_kind="bearer_token",
            privilege_class="read",
            is_required=True,
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_credential_binding_is_unique_per_target_server_and_slot(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"websocket":{"url":"wss://docs.example/ws"}}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )
    await repo.create_external_server_credential_slot(
        server_id="docs",
        slot_name="token_readonly",
        display_name="Read-only token",
        secret_kind="bearer_token",
        privilege_class="read",
        is_required=True,
        actor_id=1,
    )

    binding = await repo.create_credential_binding(
        binding_target_type="profile",
        binding_target_id="11",
        external_server_id="docs",
        slot_name="token_readonly",
        credential_ref="slot",
        binding_mode="grant",
        usage_rules={},
        actor_id=1,
    )
    assert binding["slot_name"] == "token_readonly"

    with pytest.raises(ValueError):
        await repo.create_credential_binding(
            binding_target_type="profile",
            binding_target_id="11",
            external_server_id="docs",
            slot_name="token_readonly",
            credential_ref="slot",
            binding_mode="grant",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_rejects_slot_binding_for_unknown_slot(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"websocket":{"url":"wss://docs.example/ws"}}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )

    with pytest.raises(ValueError):
        await repo.create_credential_binding(
            binding_target_type="assignment",
            binding_target_id="11",
            external_server_id="docs",
            slot_name="token_write",
            credential_ref="slot",
            binding_mode="grant",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_rejects_explicit_slot_credential_ref_for_disable_binding(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"websocket":{"url":"wss://docs.example/ws"}}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )
    await repo.create_external_server_credential_slot(
        server_id="docs",
        slot_name="token_readonly",
        display_name="Read-only token",
        secret_kind="bearer_token",
        privilege_class="read",
        is_required=True,
        actor_id=1,
    )

    with pytest.raises(ValueError, match="disable bindings may not store explicit credential refs"):
        await repo.create_credential_binding(
            binding_target_type="assignment",
            binding_target_id="11",
            external_server_id="docs",
            slot_name="token_readonly",
            credential_ref="managed_secret_ref:23",
            binding_mode="disable",
            usage_rules={},
            actor_id=1,
        )


@pytest.mark.asyncio
async def test_repo_rejects_explicit_slot_credential_ref_for_disable_binding(tmp_path, monkeypatch, fresh_services) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    reset_settings()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))

    repo = McpHubRepo(pool)
    await repo.ensure_tables()

    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="websocket",
        config_json='{"websocket":{"url":"wss://docs.example/ws"}}',
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=True,
        actor_id=1,
    )
    await repo.create_external_server_credential_slot(
        server_id="docs",
        slot_name="token_readonly",
        display_name="Read-only token",
        secret_kind="bearer_token",
        privilege_class="read",
        is_required=True,
        actor_id=1,
    )

    with pytest.raises(ValueError, match="disable bindings may not store explicit credential refs"):
        await repo.create_credential_binding(
            binding_target_type="assignment",
            binding_target_id="11",
            external_server_id="docs",
            slot_name="token_readonly",
            credential_ref="managed:readonly-token",
            binding_mode="disable",
            usage_rules={},
            actor_id=1,
        )
