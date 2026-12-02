"""Real MCP Hub repository and setup contracts on SQLite and PostgreSQL."""

import json
import secrets
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncpg
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.Setup.first_run_state import FirstRunState, FirstRunStatus
from tldw_Server_API.app.services.mcp_hub_service import McpHubService
from tldw_Server_API.app.services.setup_mcp_tools_service import (
    McpToolsApplyRequest,
    SetupMcpToolsService,
)

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def repo(request, tmp_path, monkeypatch):
    """Official fixture owns the PG database; each pool is explicitly closed."""
    if request.param == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
        monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres")
    else:
        url = f"sqlite:///{tmp_path / 'users.db'}"
        monkeypatch.setenv("TLDW_USER_DB_BACKEND", "sqlite")
    settings = Settings(
        _env_file=None,
        AUTH_MODE="single_user",
        DATABASE_URL=url,
        JWT_SECRET_KEY=secrets.token_urlsafe(32),
        DATABASE_POOL_MIN_SIZE=1,
        DATABASE_POOL_MAX_SIZE=5,
    )
    pool = DatabasePool(settings)
    try:
        await pool.initialize()
        if request.param == "sqlite":
            ensure_authnz_tables(tmp_path / "users.db")
        result = McpHubRepo(pool)
        await result.ensure_tables()
        if request.param == "postgres":
            schema_owner = await asyncpg.connect(url, server_settings={"search_path": "public"})
            try:
                await ensure_mcp_permission_profile_revisions_pg(schema_owner, hub_schema="public")
            finally:
                await schema_owner.close()
        yield result
    finally:
        await pool.close()


async def _profile(repo, *, scope="global", owner=None, name="First-run default", conn=None):
    return await repo.create_permission_profile(
        name=name,
        owner_scope_type=scope,
        owner_scope_id=owner,
        mode="custom",
        policy_document={"allow_capabilities": ["knowledge.search"]},
        actor_id=None,
        conn=conn,
    )


async def _assignment(
    repo, *, profile_id=None, scope="global", owner=None, target="default", target_id=None, conn=None
):
    return await repo.create_policy_assignment(
        target_type=target,
        target_id=target_id,
        owner_scope_type=scope,
        owner_scope_id=owner,
        profile_id=profile_id,
        inline_policy_document={},
        approval_policy_id=None,
        actor_id=None,
        conn=conn,
    )


@pytest.mark.parametrize(
    "filters",
    [
        {},
        {"owner_scope_type": "global", "owner_scope_id": None},
        {"owner_scope_type": "user", "owner_scope_id": 7},
        {"owner_scope_id": 7},
    ],
)
async def test_empty_permission_profile_nullable_filters(repo, filters):
    assert await repo.list_permission_profiles(**filters) == []


@pytest.mark.parametrize(
    "filters",
    [
        {},
        {"owner_scope_type": "global", "owner_scope_id": None, "target_type": "default", "target_id": None},
        {"owner_scope_type": "user", "owner_scope_id": 7, "target_type": "group", "target_id": "knowledge.search"},
        {"target_id": "knowledge.search"},
    ],
)
async def test_empty_policy_assignment_nullable_filters(repo, filters):
    assert await repo.list_policy_assignments(**filters) == []


async def test_missing_policy_assignment_get_has_typed_override_default(repo):
    assert await repo.get_policy_assignment(999) is None


@pytest.mark.parametrize("scope,owner", [("global", None), ("user", 7)])
@pytest.mark.parametrize("caller_transaction", [False, True])
async def test_create_profile_readback_matches_nullable_owner(repo, scope, owner, caller_transaction):
    if caller_transaction:
        async with repo.db_pool.transaction() as conn:
            created = await _profile(repo, scope=scope, owner=owner, conn=conn)
    else:
        created = await _profile(repo, scope=scope, owner=owner)
    assert (created["owner_scope_type"], created["owner_scope_id"]) == (scope, owner)
    assert await repo.get_permission_profile(created["id"]) == created


@pytest.mark.parametrize(
    "away",
    [
        (False, "user", 7, None),
        (True, "org", 7, None),
        (True, "user", 8, None),
        (True, "user", None, None),
        (True, "user", 7, 11),
    ],
    ids=["disable", "owner-type", "owner-id", "null-owner", "path-scope"],
)
async def test_workspace_profile_eligibility_transitions_do_not_revive_old_evidence(repo, away):
    profile = await _profile(repo, scope="user", owner=7)
    profile_id = profile["id"]
    read = repo.get_workspace_tool_profile_snapshot
    is_current = repo.is_workspace_tool_profile_revision_current
    original = await read(profile_id, owner_user_id=7)
    assert original is not None
    assert await is_current(original.revision, owner_user_id=7)

    # Same fields an older app can update, without supplying either token.
    update = """
        UPDATE mcp_permission_profiles
        SET is_active = ?, owner_scope_type = ?, owner_scope_id = ?, path_scope_object_id = ?
        WHERE id = ?
        """
    await repo.db_pool.execute(update, (*away, profile_id))
    assert await read(profile_id, owner_user_id=7) is None
    assert not await is_current(original.revision, owner_user_id=7)
    changed = await repo.db_pool.fetchone(
        "SELECT eligibility_epoch FROM mcp_permission_profiles WHERE id = ?", (profile_id,)
    )
    assert changed is not None
    assert changed["eligibility_epoch"] != original.revision.eligibility_epoch

    await repo.db_pool.execute(update, (True, "user", 7, None, profile_id))
    restored = await read(profile_id, owner_user_id=7)
    assert restored is not None
    assert restored.revision.eligibility_epoch not in {
        original.revision.eligibility_epoch,
        changed["eligibility_epoch"],
    }
    assert restored.revision.review_revision == original.revision.review_revision == 1
    assert not await is_current(original.revision, owner_user_id=7)
    assert await is_current(restored.revision, owner_user_id=7)


@pytest.mark.parametrize(
    ("mode", "new_document"),
    [("custom", {"denied_tools": ["notes.write"]}), ("preset", None), ("preset", {})],
    ids=["policy", "mode", "mode-and-policy"],
)
async def test_workspace_profile_live_review_changes_but_metadata_and_noops_do_not(repo, mode, new_document):
    profile = await _profile(repo, scope="user", owner=7)
    profile_id = profile["id"]
    read = repo.get_workspace_tool_profile_snapshot
    is_current = repo.is_workspace_tool_profile_revision_current
    original = await read(profile_id, owner_user_id=7)
    assert original is not None
    assert original.policy_document == profile["policy_document"]

    # This legacy CRUD call includes unchanged policy and eligibility fields in its UPDATE.
    await repo.update_permission_profile(profile_id, description="Metadata only", actor_id=7)
    update = "UPDATE mcp_permission_profiles SET mode = ?, policy_document_json = ? WHERE id = ?"
    old_document = json.dumps(original.policy_document)
    await repo.db_pool.execute(update, ("custom", old_document, profile_id))
    assert await read(profile_id, owner_user_id=7) == original
    assert await is_current(original.revision, owner_user_id=7)

    edited_document = original.policy_document if new_document is None else new_document
    await repo.db_pool.execute(update, (mode, json.dumps(edited_document), profile_id))
    edited = await read(profile_id, owner_user_id=7)
    assert edited is not None
    assert edited.policy_document == edited_document
    assert edited.revision.eligibility_epoch == original.revision.eligibility_epoch
    assert edited.revision.review_revision == 2
    assert not await is_current(original.revision, owner_user_id=7)

    await repo.db_pool.execute(update, ("custom", old_document, profile_id))
    restored = await read(profile_id, owner_user_id=7)
    assert restored is not None
    assert restored.policy_document == original.policy_document
    assert restored.revision.eligibility_epoch == original.revision.eligibility_epoch
    assert restored.revision.review_revision == 3
    assert not await is_current(original.revision, owner_user_id=7)
    assert not await is_current(edited.revision, owner_user_id=7)


async def test_workspace_profile_recreation_cannot_reuse_evidence_for_same_id(repo):
    profile = await _profile(repo, scope="user", owner=7)
    profile_id = profile["id"]
    read = repo.get_workspace_tool_profile_snapshot
    is_current = repo.is_workspace_tool_profile_revision_current
    original = await read(profile_id, owner_user_id=7)
    assert original is not None

    await repo.db_pool.execute("DELETE FROM mcp_permission_profiles WHERE id = ?", (profile_id,))
    assert not await is_current(original.revision, owner_user_id=7)
    await repo.db_pool.execute(
        """
        INSERT INTO mcp_permission_profiles (id, name, owner_scope_type, owner_scope_id, mode, policy_document_json)
        VALUES (?, ?, 'user', 7, 'custom', ?)
        """,
        (profile_id, profile["name"], json.dumps(original.policy_document)),
    )
    replacement = await read(profile_id, owner_user_id=7)
    assert replacement is not None
    assert replacement.policy_document == original.policy_document
    assert replacement.revision.profile_id == original.revision.profile_id == profile_id
    assert replacement.revision.review_revision == original.revision.review_revision == 1
    assert replacement.revision.eligibility_epoch != original.revision.eligibility_epoch
    assert not await is_current(original.revision, owner_user_id=7)
    assert await is_current(replacement.revision, owner_user_id=7)


@pytest.mark.parametrize(
    "scope,owner,target,target_id",
    [
        ("global", None, "default", None),
        ("user", 7, "group", "knowledge.search"),
    ],
)
@pytest.mark.parametrize("caller_transaction", [False, True])
async def test_create_assignment_readback_matches_nullable_owner_and_target(
    repo,
    scope,
    owner,
    target,
    target_id,
    caller_transaction,
):
    kwargs = {"scope": scope, "owner": owner, "target": target, "target_id": target_id}
    if caller_transaction:
        async with repo.db_pool.transaction() as conn:
            created = await _assignment(repo, conn=conn, **kwargs)
    else:
        created = await _assignment(repo, **kwargs)
    assert (created["owner_scope_type"], created["owner_scope_id"], created["target_type"], created["target_id"]) == (
        scope,
        owner,
        target,
        target_id,
    )
    assert created["has_override"] is False
    assert created["override_active"] is False


async def test_lists_preserve_owner_target_filters_order_and_none_semantics(repo):
    profiles = [
        await _profile(repo, scope=scope, owner=owner, name=name)
        for scope, owner, name in [
            ("global", None, "A"),
            ("user", 7, "B"),
            ("user", 8, "C"),
            ("org", 7, "D"),
        ]
    ]
    assignments = [
        await _assignment(repo, profile_id=profile["id"], scope=scope, owner=owner, target=target, target_id=target_id)
        for profile, (scope, owner, target, target_id) in zip(
            profiles,
            [
                ("global", None, "default", None),
                ("user", 7, "group", "knowledge.search"),
                ("user", 8, "group", "knowledge.search"),
                ("org", 7, "group", "knowledge.get"),
            ],
        )
    ]
    assert await repo.list_permission_profiles() == profiles
    assert await repo.list_permission_profiles(owner_scope_type="user") == profiles[1:3]
    assert await repo.list_permission_profiles(owner_scope_type="user", owner_scope_id=7) == profiles[1:2]
    assert await repo.list_permission_profiles(owner_scope_id=7) == [profiles[1], profiles[3]]
    assert await repo.list_permission_profiles(owner_scope_type="user", owner_scope_id=99) == []
    assert await repo.list_policy_assignments() == [assignments[i] for i in (0, 3, 1, 2)]
    assert await repo.list_policy_assignments(owner_scope_type="user", owner_scope_id=7) == assignments[1:2]
    assert await repo.list_policy_assignments(target_id="knowledge.search") == assignments[1:3]
    assert await repo.list_policy_assignments(owner_scope_type="user", target_type="group") == assignments[1:3]
    assert await repo.list_policy_assignments(owner_scope_type="global", target_type="group") == []


async def test_setup_apply_repeats_reuse_global_profile_and_assignment_preserving_foreign_rows(repo, monkeypatch):
    # External audit emission and inventory are independent of policy persistence.
    monkeypatch.setattr("tldw_Server_API.app.services.mcp_hub_service.emit_mcp_hub_audit", AsyncMock())
    registry = SimpleNamespace(
        list_entries=AsyncMock(
            return_value=[
                {
                    "tool_name": "knowledge.search",
                    "module": "knowledge",
                    "risk_class": "low",
                    "mutates_state": False,
                }
            ]
        )
    )
    service = SetupMcpToolsService(hub=McpHubService(repo), tool_registry=registry)
    now = datetime(2026, 9, 17, tzinfo=timezone.utc)
    state = FirstRunState(status=FirstRunStatus.IN_PROGRESS, current_step="mcp_tools", created_at=now, updated_at=now)
    request = McpToolsApplyRequest(selected_pack_ids=["research"], selected_addon_ids=[])
    first = await service.apply_selection(state=state, request=request)
    # A same-name private profile and default must never replace the global pair.
    foreign = await _profile(repo, scope="user", owner=8)
    foreign_assignment = await _assignment(repo, scope="user", owner=8, profile_id=foreign["id"])
    second = await service.apply_selection(state=state, request=request)
    assert (second.profile_id, second.assignment_id) == (first.profile_id, first.assignment_id)
    profiles = await repo.list_permission_profiles(owner_scope_type="global")
    assignments = await repo.list_policy_assignments(owner_scope_type="global", target_type="default")
    assert len(profiles) == len(assignments) == 1
    assert profiles[0]["owner_scope_id"] is None
    assert profiles[0]["policy_document"]["first_run_mcp_tools"]["selected_pack_ids"] == ["research"]
    assert assignments[0]["owner_scope_id"] is None
    assert assignments[0]["target_id"] is None
    assert assignments[0]["profile_id"] == first.profile_id
    assert await repo.get_permission_profile(foreign["id"]) == foreign
    assert await repo.get_policy_assignment(foreign_assignment["id"]) == foreign_assignment


async def test_caller_rollback_preserves_prior_setup_records(repo):
    prior = await _profile(repo, name="committed")
    with pytest.raises(TransactionError):
        async with repo.db_pool.transaction() as conn:
            pending = await _profile(repo, name="rolled back", conn=conn)
            await _assignment(repo, profile_id=pending["id"], conn=conn)
            raise RuntimeError("rollback sentinel")
    assert await repo.list_permission_profiles() == [prior]
    assert await repo.list_policy_assignments() == []


@pytest.mark.parametrize("active", [True, False])
async def test_assignment_readback_preserves_existing_override_activity(repo, active):
    assignment = await _assignment(repo)
    override = await repo.upsert_policy_override(
        assignment["id"],
        override_policy_document={},
        broadens_access=False,
        grant_authority_snapshot={},
        actor_id=None,
        is_active=active,
    )
    fetched = await repo.get_policy_assignment(assignment["id"])
    assert fetched["override_id"] == override["id"]
    assert fetched["has_override"] is True
    assert fetched["override_active"] is active
    assert await repo.list_policy_assignments(target_type="default") == [fetched]
