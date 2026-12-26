"""Real MCP Hub repository and setup contracts on SQLite and PostgreSQL."""

import json
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncpg
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg
from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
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
    repo, *, profile_id=None, scope="global", owner=None, target="default", target_id=None,
    document=None, approval_policy_id=None, path_scope_object_id=None, conn=None,
):
    return await repo.create_policy_assignment(
        target_type=target,
        target_id=target_id,
        owner_scope_type=scope,
        owner_scope_id=owner,
        profile_id=profile_id,
        path_scope_object_id=path_scope_object_id,
        inline_policy_document=document or {},
        approval_policy_id=approval_policy_id,
        actor_id=None,
        conn=conn,
    )


_PREVIEW_MEMBERSHIP_CONTEXT = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)


async def _preview_memberships(repo):
    pool = repo.db_pool
    async with pool.transaction() as conn:
        result = await VersionedUserWriteGateway(pool.backend_type).insert_user(
            conn,
            values={
                "uuid": str(uuid.uuid4()),
                "username": "preview-owner",
                "email": "preview-owner@example.com",
                "password_hash": secrets.token_urlsafe(32),
                "role": "user",
                "is_active": True,
                "is_verified": True,
            },
        )
    owner = result.affected_user_ids[0]
    scopes = AuthnzOrgsTeamsRepo(pool)
    org = await scopes.create_organization_with_owner_membership(
        name="Preview Org", owner_user_id=owner, context=_PREVIEW_MEMBERSHIP_CONTEXT,
    )
    team = await scopes.create_team(org_id=org["id"], name="Preview Team")
    await scopes.add_team_member(team_id=team["id"], user_id=owner, context=_PREVIEW_MEMBERSHIP_CONTEXT)
    return owner, org["id"], team["id"]


async def test_workspace_hub_preview_uses_live_scope_and_keeps_candidate_separate(repo, monkeypatch):
    from tldw_Server_API.app.services import mcp_hub_policy_resolver as hub

    owner, org, team = await _preview_memberships(repo)
    scopes = AuthnzOrgsTeamsRepo(repo.db_pool)
    unclaimed = await scopes.create_team(org_id=org, name="Unclaimed Team")
    await scopes.add_team_member(team_id=unclaimed["id"], user_id=owner, context=_PREVIEW_MEMBERSHIP_CONTEXT)
    candidate = await repo.create_permission_profile(
        name="Preview candidate",
        owner_scope_type="user",
        owner_scope_id=owner,
        mode="custom",
        policy_document={"allowed_tools": ["candidate-only"], "denied_tools": ["personal"]},
        actor_id=None,
    )
    for scope, scope_owner, target, target_id, tool in (
        ("global", None, "default", None, "global"),
        ("org", org, "default", None, "org"),
        ("team", team, "default", None, "team"),
        ("user", owner, "default", None, "personal"),
        ("user", owner, "group", "saved-group", "group"),
        ("user", owner, "persona", "saved-persona", "persona"),
        ("user", owner + 1, "default", None, "other-user"),
        ("team", unclaimed["id"], "default", None, "unclaimed-team"),
        ("user", owner, "persona", "other-persona", "other-persona"),
    ):
        await repo.create_policy_assignment(
            target_type=target,
            target_id=target_id,
            owner_scope_type=scope,
            owner_scope_id=scope_owner,
            profile_id=None,
            inline_policy_document={"allowed_tools": [tool], "denied_capabilities": ["sensitive"]},
            approval_policy_id=None,
            actor_id=None,
        )
    await repo.create_capability_adapter_mapping(
        mapping_id="team.sensitive",
        owner_scope_type="team",
        owner_scope_id=team,
        capability_name="sensitive",
        adapter_contract_version=1,
        resolved_policy_document={"allowed_tools": ["sensitive-tool"]},
        supported_environment_requirements=[],
        actor_id=None,
    )
    metadata = {
        "org_ids": [org],
        "team_id": team,
        "group_id": "saved-group",
        "persona_id": "saved-persona",
        "mcp_policy_context_enabled": False,
        "_mcp_effective_tool_policy": {"allowed_tools": ["stale-cache"]},
    }
    expected = await hub.McpHubPolicyResolver(repo).resolve_for_context(
        user_id=owner, metadata={**metadata, "mcp_policy_context_enabled": True}
    )
    assignments_before = await repo.list_policy_assignments()
    candidate_before = await repo.get_workspace_tool_profile_snapshot(candidate["id"], owner_user_id=owner)

    async def unexpected(*args, **kwargs):
        pytest.fail("preview must not initialize or ensure Hub storage")

    with monkeypatch.context() as guarded:
        guarded.setattr(repo.db_pool, "initialize", unexpected)
        guarded.setattr(hub, "get_db_pool", unexpected)
        guarded.setattr(hub, "get_mcp_hub_policy_resolver", unexpected)
        guarded.setattr(type(repo), "ensure_tables", unexpected)
        preview = await hub.read_workspace_hub_preview_policy(
            repo, owner_user_id=owner, metadata=metadata, candidate_profile_id=candidate["id"]
        )
        assert await hub.read_workspace_hub_preview_policy(
            repo, owner_user_id=owner, metadata=metadata, candidate_profile_id=candidate["id"]
        ) == preview
        without_candidate = await hub.read_workspace_hub_preview_policy(repo, owner_user_id=owner, metadata=metadata)

    assert preview is not None and without_candidate is not None
    assert preview.effective_policy == without_candidate.effective_policy == expected
    assert preview.effective_policy["allowed_tools"] == ["global", "org", "team", "personal", "group", "persona"]
    assert preview.effective_policy["denied_tools"] == ["sensitive-tool"]
    assert preview.candidate == candidate_before and preview.candidate is not None
    assert preview.candidate.policy_document["allowed_tools"] == ["candidate-only"]
    assert without_candidate.candidate is None
    assert metadata["mcp_policy_context_enabled"] is False
    assert await repo.list_policy_assignments() == assignments_before
    assert await repo.get_workspace_tool_profile_snapshot(candidate["id"], owner_user_id=owner) == candidate_before


@pytest.mark.parametrize("lost", ["org-claim", "org-membership", "team-membership", "team", "parent"])
async def test_workspace_hub_preview_refuses_stale_claims(repo, lost):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    owner, org, team = await _preview_memberships(repo)
    metadata = {"team_ids": [team]}
    if lost == "org-claim":
        metadata["org_id"] = org + 1000
    elif lost == "org-membership":
        # Another user has neither membership; an active org alone does not authorize the claim.
        owner += 1
        metadata = {"org_ids": [org]}
    elif lost == "team-membership":
        await AuthnzOrgsTeamsRepo(repo.db_pool).remove_team_member(
            team_id=team, user_id=owner, context=_PREVIEW_MEMBERSHIP_CONTEXT,
        )
    elif lost == "team":
        await repo.db_pool.execute("UPDATE teams SET is_active = FALSE WHERE id = ?", (team,))
    else:
        await repo.db_pool.execute("UPDATE organizations SET is_active = FALSE WHERE id = ?", (org,))
    assert await read_workspace_hub_preview_policy(repo, owner_user_id=owner, metadata=metadata) is None


async def test_workspace_hub_preview_uses_only_verified_scope_ids(repo, monkeypatch):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    owner, org, team = await _preview_memberships(repo)
    scopes = AuthnzOrgsTeamsRepo(repo.db_pool)
    unclaimed = await scopes.create_team(org_id=org, name="Unclaimed Team")
    await scopes.add_team_member(team_id=unclaimed["id"], user_id=owner, context=_PREVIEW_MEMBERSHIP_CONTEXT)
    await _assignment(repo, scope="org", owner=org, document={"allowed_tools": ["unclaimed-org"]})
    await _assignment(repo, scope="team", owner=team, document={"allowed_tools": ["claimed-team"]})
    await _assignment(repo, scope="team", owner=unclaimed["id"], document={"allowed_tools": ["unclaimed-team"]})
    team_ids = [team]
    verify = McpHubRepo.workspace_preview_claims_are_active

    async def verify_then_edit(reader, **claims):
        verified = await verify(reader, **claims)
        team_ids.append(unclaimed["id"])
        return verified

    monkeypatch.setattr(McpHubRepo, "workspace_preview_claims_are_active", verify_then_edit)
    preview = await read_workspace_hub_preview_policy(repo, owner_user_id=owner, metadata={"team_ids": team_ids})
    assert preview is not None and preview.effective_policy["allowed_tools"] == ["claimed-team"]


@pytest.mark.parametrize("has_active_team", [True, False], ids=["active-first", "plural-order"])
async def test_workspace_hub_preview_preserves_capability_scope_precedence(repo, has_active_team):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import (
        McpHubPolicyResolver,
        read_workspace_hub_preview_policy,
    )

    owner, org, first_team = await _preview_memberships(repo)
    scopes = AuthnzOrgsTeamsRepo(repo.db_pool)
    second_team = (await scopes.create_team(org_id=org, name="Second Team"))["id"]
    assert second_team > first_team
    await scopes.add_team_member(team_id=second_team, user_id=owner, context=_PREVIEW_MEMBERSHIP_CONTEXT)
    await _assignment(repo, document={"denied_capabilities": ["sensitive"]})
    for team, tool in ((first_team, "notes.search"), (second_team, "media.search")):
        await repo.create_capability_adapter_mapping(
            mapping_id=f"team.{team}.sensitive",
            owner_scope_type="team",
            owner_scope_id=team,
            capability_name="sensitive",
            adapter_contract_version=1,
            resolved_policy_document={"allowed_tools": [tool]},
            supported_environment_requirements=[],
            actor_id=None,
        )
    metadata = {"team_id": second_team, "team_ids": [first_team, second_team]} if has_active_team else {
        "team_ids": [second_team, first_team],
    }
    ordinary = await McpHubPolicyResolver(repo).resolve_for_context(
        user_id=owner, metadata={**metadata, "mcp_policy_context_enabled": True},
    )
    assert ordinary["denied_tools"] == ["media.search"]
    preview = await read_workspace_hub_preview_policy(repo, owner_user_id=owner, metadata=metadata)
    assert preview is not None and preview.effective_policy == ordinary


async def _linked_approval(repo, *, mode):
    await repo.db_pool.execute(
        "INSERT INTO mcp_approval_policies (name, mode, rules_json) VALUES (?, ?, ?)",
        ("Preview Approval", mode, '{"label":"private approval evidence"}'),
    )
    row = await repo.db_pool.fetchone("SELECT id FROM mcp_approval_policies WHERE name = ?", ("Preview Approval",))
    return row["id"]


async def test_workspace_hub_preview_linked_approval_precedes_inline_and_tracks_private_changes(repo, monkeypatch):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy as read

    approval_id = await _linked_approval(repo, mode="ask_every_time")
    await _assignment(repo, approval_policy_id=approval_id, document={"approval_mode": "allow_silently"})

    async def unexpected(*args, **kwargs):
        pytest.fail("preview must not evaluate or consume approvals")

    monkeypatch.setattr(McpHubRepo, "find_active_approval_decision", unexpected)
    monkeypatch.setattr(McpHubRepo, "consume_active_approval_decision", unexpected)
    first = await read(repo, owner_user_id=7, metadata={})
    assert first is not None and first.requires_confirmation is True
    assert "private approval evidence" not in repr(first)
    assert "private approval evidence" not in repr(first.effective_policy)

    await repo.db_pool.execute(
        "UPDATE mcp_approval_policies SET rules_json = ? WHERE id = ?", ('{"label":"changed"}', approval_id),
    )
    edited = await read(repo, owner_user_id=7, metadata={})
    assert edited is not None and edited.requires_confirmation is True
    assert edited.effective_policy == first.effective_policy and edited != first

    await repo.db_pool.execute(
        "UPDATE mcp_approval_policies SET updated_at = created_at + INTERVAL '1 second' WHERE id = ?"
        if repo.db_pool.pool is not None
        else "UPDATE mcp_approval_policies SET updated_at = datetime(created_at, '+1 second') WHERE id = ?",
        (approval_id,),
    )
    revised = await read(repo, owner_user_id=7, metadata={})
    assert revised is not None and revised.effective_policy == edited.effective_policy and revised != edited

    await repo.db_pool.execute("UPDATE mcp_approval_policies SET is_active = FALSE WHERE id = ?", (approval_id,))
    fallback = await read(repo, owner_user_id=7, metadata={})
    assert fallback is not None and fallback.requires_confirmation is False


async def test_workspace_hub_preview_refuses_only_effective_dangling_approval_link(repo):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import (
        McpHubPolicyResolver,
        read_workspace_hub_preview_policy,
    )

    deleted_id = await _linked_approval(repo, mode="ask_every_time")
    await _assignment(repo, approval_policy_id=deleted_id, document={"approval_mode": "allow_silently"})
    await repo.delete_approval_policy(deleted_id)
    assert await repo.get_approval_policy(deleted_id) is None
    ordinary = await McpHubPolicyResolver(repo).resolve_for_context(
        user_id=7, metadata={"mcp_policy_context_enabled": True},
    )
    assert ordinary["approval_policy_id"] == deleted_id
    assert await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={}) is None

    active_id = await _linked_approval(repo, mode="ask_every_time")
    await _assignment(repo, scope="user", owner=7, approval_policy_id=active_id)
    preview = await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={})
    assert preview is not None and preview.requires_confirmation
    assert preview.effective_policy["approval_policy_id"] == active_id


@pytest.mark.parametrize("layer", ["assignment", "approval"])
@pytest.mark.parametrize(
    "pack", [
        {"pack_id": 9, "pack_version": "1.0"},
        {"pack_id": "preview-pack"},
        {"pack_id": "preview-pack", "pack_version": " 1.0 "},
        None,
    ],
    ids=["number", "missing-version", "padded-version", "null"],
)
async def test_workspace_hub_preview_checks_pack_identity_before_activity(repo, monkeypatch, layer, pack):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import (
        McpHubPolicyResolver,
        read_workspace_hub_preview_policy,
    )

    document = {"governance_pack": pack}
    approval_id = None
    if layer == "approval":
        approval_id = await _linked_approval(repo, mode="ask_every_time")
        await repo.db_pool.execute(
            "UPDATE mcp_approval_policies SET rules_json = ? WHERE id = ?", (json.dumps(document), approval_id),
        )
        await _assignment(repo, approval_policy_id=approval_id)
    else:
        await _assignment(repo, document=document)

    ordinary = await McpHubPolicyResolver(repo).resolve_for_context(
        user_id=7, metadata={"mcp_policy_context_enabled": True},
    )
    # Ordinary resolution still skips missing installs and treats incomplete identities as absent.
    legacy_checks_activity = pack is not None and "pack_version" in pack
    assert ordinary["enabled"] is (layer == "approval" or not legacy_checks_activity)
    assert ordinary["approval_policy_id"] == (None if legacy_checks_activity else approval_id)

    async def unexpected(*args, **kwargs):
        pytest.fail("malformed or absent pack identity must not reach the activity lookup")

    monkeypatch.setattr(McpHubRepo, "get_governance_pack_by_identity", unexpected)
    preview = await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={})
    if pack is None:
        assert preview is not None and preview.effective_policy == ordinary
        assert preview.requires_confirmation is (layer == "approval")
    else:
        assert preview is None


@pytest.mark.parametrize(
    ("inline", "linked_mode", "expected"),
    [("ask_every_time", None, True), ("ask_every_time", "ask_on_sensitive_actions", False),
     ("ask_outside_profile", None, False), ("temporary_elevation_allowed", None, False)],
)
async def test_workspace_hub_preview_only_marks_unconditional_confirmation(repo, inline, linked_mode, expected):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    approval_id = None if linked_mode is None else await _linked_approval(repo, mode=linked_mode)
    await _assignment(repo, approval_policy_id=approval_id, document={"approval_mode": inline})
    preview = await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={})
    assert preview is not None and preview.requires_confirmation is expected


@pytest.mark.parametrize("layer", ["assignment", "profile", "path", "override", "mapping", "approval"])
async def test_workspace_hub_preview_refuses_bad_active_documents_without_changing_runtime(repo, layer):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import (
        McpHubPolicyResolver,
        read_workspace_hub_preview_policy,
    )

    profile = await _profile(repo)
    if layer == "path":
        await repo.db_pool.execute(
            "INSERT INTO mcp_path_scope_objects (name, owner_scope_type, path_scope_document_json) VALUES (?, ?, ?)",
            ("Invalid path", "global", '{"denied_tools": {}}'),
        )
        path = await repo.db_pool.fetchone("SELECT id FROM mcp_path_scope_objects WHERE name = ?", ("Invalid path",))
    else:
        path = None
    approval_id = await _linked_approval(repo, mode="ask_every_time") if layer == "approval" else None
    assignment = await _assignment(
        repo, profile_id=profile["id"], path_scope_object_id=path["id"] if path else None,
        approval_policy_id=approval_id, document={"capabilities": ["preview-cap"]} if layer == "mapping" else {},
    )
    if layer == "assignment":
        await repo.db_pool.execute(
            "UPDATE mcp_policy_assignments SET inline_policy_document_json = ? WHERE id = ?", ("{", assignment["id"]),
        )
    elif layer == "profile":
        await repo.db_pool.execute(
            "UPDATE mcp_permission_profiles SET policy_document_json = ? WHERE id = ?", ("[]", profile["id"]),
        )
    elif layer == "override":
        await repo.upsert_policy_override(
            assignment["id"], override_policy_document={"denied_capabilities": [False]}, broadens_access=False,
            grant_authority_snapshot={}, actor_id=None,
        )
    elif layer == "mapping":
        await repo.create_capability_adapter_mapping(
            mapping_id="preview.cap", owner_scope_type="global", owner_scope_id=None, capability_name="preview-cap",
            adapter_contract_version=1, resolved_policy_document={"allowed_tools": "unexpected-tool"},
            supported_environment_requirements=[], actor_id=None,
        )
    elif layer == "approval":
        await repo.db_pool.execute(
            "UPDATE mcp_approval_policies SET rules_json = ? WHERE id = ?", ("null", approval_id),
        )
    ordinary = await McpHubPolicyResolver(repo).resolve_for_context(
        user_id=7, metadata={"mcp_policy_context_enabled": True},
    )
    assert ordinary["enabled"] is True
    assert await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={}) is None


async def test_workspace_hub_preview_preserves_explicit_null_and_ignores_inactive_policy(repo):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    profile = await _profile(repo)
    await repo.db_pool.execute(
        "UPDATE mcp_permission_profiles SET policy_document_json = ?, is_active = FALSE WHERE id = ?",
        ("[]", profile["id"]),
    )
    assignment = await _assignment(
        repo, profile_id=profile["id"], document={"approval_mode": "ask_every_time", "denied_tools": ["existing-deny"]},
    )
    await repo.upsert_policy_override(
        assignment["id"], override_policy_document={"approval_mode": None, "denied_tools": None},
        broadens_access=False, grant_authority_snapshot={}, actor_id=None,
    )
    preview = await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={})
    assert preview is not None and preview.requires_confirmation is False
    assert preview.effective_policy["resolved_policy_document"]["approval_mode"] is None
    assert preview.effective_policy["denied_tools"] == ["existing-deny"]


async def test_workspace_hub_preview_refuses_unavailable_candidate_and_uninitialized_store(repo, monkeypatch):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    candidate = await _profile(repo, scope="user", owner=8)
    assert await read_workspace_hub_preview_policy(
        repo, owner_user_id=7, metadata={}, candidate_profile_id=candidate["id"]
    ) is None
    empty = await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={})
    assert empty is not None and empty.effective_policy["enabled"] is False

    async def unexpected(*args, **kwargs):
        pytest.fail("preview must not bootstrap an uninitialized store")

    monkeypatch.setattr(repo.db_pool, "_initialized", False)
    monkeypatch.setattr(repo.db_pool, "initialize", unexpected)
    assert await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={}) is None


@pytest.mark.parametrize("repo", ["sqlite"], indirect=True)
async def test_workspace_hub_preview_does_not_recreate_missing_sqlite(repo, monkeypatch, tmp_path):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    missing = tmp_path / "missing" / "hub.db"
    monkeypatch.setattr(repo.db_pool, "_sqlite_fs_path", str(missing))
    monkeypatch.setattr(repo.db_pool, "db_path", str(missing))
    assert await read_workspace_hub_preview_policy(repo, owner_user_id=7, metadata={}) is None
    assert not missing.parent.exists()


async def test_workspace_hub_preview_uses_one_snapshot_for_ceiling_and_candidate(repo, monkeypatch):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import read_workspace_hub_preview_policy

    approval_id = await _linked_approval(repo, mode="ask_every_time")
    assignment = await _assignment(repo, approval_policy_id=approval_id)
    personal = await _assignment(repo, scope="user", owner=7)
    candidate = await _profile(repo, scope="user", owner=7)
    original = McpHubRepo.list_applicable_policy_assignments
    committed = False

    async def read_then_commit(snapshot_repo, **filters):
        nonlocal committed
        rows = await original(snapshot_repo, **filters)
        if not committed:
            committed = True
            if repo.db_pool.pool is not None:
                connection = snapshot_repo.db_pool.conn
                assert await connection.fetchval("SELECT pg_catalog.current_setting('transaction_read_only')") == "on"
                assert (
                    await connection.fetchval("SELECT pg_catalog.current_setting('transaction_isolation')")
                    == "repeatable read"
                )
            async with repo.db_pool.transaction() as writer:
                await repo._conn_execute(
                    writer,
                    "UPDATE mcp_policy_assignments SET inline_policy_document_json = ? WHERE id IN (?, ?)",
                    ('{"denied_tools":["new-ceiling"]}', assignment["id"], personal["id"]),
                )
                await repo._conn_execute(
                    writer,
                    "UPDATE mcp_permission_profiles SET policy_document_json = ? WHERE id = ?",
                    ('{"denied_tools":["new-candidate"]}', candidate["id"]),
                )
                await repo._conn_execute(
                    writer,
                    "UPDATE mcp_approval_policies SET mode = ? WHERE id = ?",
                    ("allow_silently", approval_id),
                )
        return rows

    monkeypatch.setattr(McpHubRepo, "list_applicable_policy_assignments", read_then_commit)
    first = await read_workspace_hub_preview_policy(
        repo, owner_user_id=7, metadata={}, candidate_profile_id=candidate["id"]
    )
    fresh = await read_workspace_hub_preview_policy(
        repo, owner_user_id=7, metadata={}, candidate_profile_id=candidate["id"]
    )
    assert first is not None and first.candidate is not None
    assert first.effective_policy["denied_tools"] == []
    assert first.requires_confirmation is True
    assert first.candidate.policy_document == {"allow_capabilities": ["knowledge.search"]}
    assert fresh is not None and fresh.candidate is not None
    assert fresh.effective_policy["denied_tools"] == ["new-ceiling"]
    assert fresh.requires_confirmation is False
    assert fresh.candidate.policy_document == {"denied_tools": ["new-candidate"]}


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


def _track_assignment_reads(repo: McpHubRepo, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, list[int]]]:
    """Record bind counts and returned IDs before any filtering in the resolver."""
    fetchall = repo.db_pool.fetchall
    reads = []

    async def track(query, params):
        rows = await fetchall(query, params)
        if "from mcp_policy_assignments" in query.lower():
            reads.append((len(params), [row["id"] for row in rows]))
        return rows

    monkeypatch.setattr(repo.db_pool, "fetchall", track)
    return reads


@pytest.mark.parametrize("matches", [True, False])
async def test_policy_resolution_batches_all_36_scope_target_pairs(repo, monkeypatch, matches):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import McpHubPolicyResolver

    scopes = [("global", None), ("org", 1), ("org", 2), *(("team", i) for i in range(3, 11)), ("user", 11)]
    targets = [("default", None), ("group", "ops"), ("persona", "reader")]
    context = {
        "user_id": 11,
        "metadata": {
            "mcp_policy_context_enabled": True,
            "org_id": 1,
            "org_ids": [2, 1],
            "team_id": 3,
            "team_ids": list(range(3, 11)),
            "group_id": " ops ",
            "persona_id": "reader",
        },
    }
    # Crossed IDs should never match, even though each ID occurs in a different pair.
    for scope, owner, target, target_id in (
        ("org", 3, "default", None),
        ("team", 2, "default", None),
        ("user", 1, "default", None),
        ("global", None, "group", "reader"),
        ("global", None, "persona", "ops"),
    ):
        await _assignment(repo, scope=scope, owner=owner, target=target, target_id=target_id)
    inactive = await _assignment(repo)
    await repo.update_policy_assignment(inactive["id"], is_active=False, actor_id=None)

    if matches:
        # Insert in reverse precedence to exercise the resolver's final sort, including same-type ID ties.
        for target, target_id in reversed(targets):
            for scope, owner in reversed(scopes):
                row = await _assignment(
                    repo,
                    scope=scope,
                    owner=owner,
                    target=target,
                    target_id=target_id,
                    document={"approval_mode": "allow_silently", "allowed_tools": [f"{scope}-{owner}-{target}"]},
                )
                if (scope, target) == ("user", "persona"):
                    await repo.upsert_policy_override(
                        row["id"],
                        override_policy_document={"approval_mode": "ask_every_time"},
                        broadens_access=False,
                        grant_authority_snapshot={},
                        actor_id=None,
                    )

    # Compute a reference result using the management list and the original target/scope/ID ordering.
    scalar = []
    for target, target_id in targets:
        for scope, owner in scopes:
            rows = await repo.list_policy_assignments(
                owner_scope_type=scope, owner_scope_id=owner, target_type=target, target_id=target_id
            )
            scalar.extend(row for row in rows if row["is_active"])
    scalar.sort(
        key=lambda row: (
            ["default", "group", "persona"].index(row["target_type"]),
            ["global", "org", "team", "user"].index(row["owner_scope_type"]),
            row["id"],
        )
    )
    reference = McpHubPolicyResolver(repo)
    monkeypatch.setattr(reference, "_load_applicable_assignments", AsyncMock(return_value=scalar))
    expected = await reference.resolve_for_context(**context)
    reads = _track_assignment_reads(repo, monkeypatch)
    actual = await McpHubPolicyResolver(repo).resolve_for_context(**context)
    assert actual == expected
    assert len(actual["sources"]) == (36 if matches else 0)
    assert actual["approval_mode"] == ("ask_every_time" if matches else None)
    assert len(reads) == 1
    assert sorted(reads[0][1]) == sorted(row["id"] for row in scalar)


async def test_policy_resolution_bounds_large_membership_reads(repo, monkeypatch):
    from tldw_Server_API.app.services.mcp_hub_policy_resolver import McpHubPolicyResolver

    last = await _assignment(repo, scope="team", owner=2100)
    first = await _assignment(repo, scope="team", owner=1)
    global_row = await _assignment(repo)
    await _assignment(repo, scope="org", owner=2100)
    reads = _track_assignment_reads(repo, monkeypatch)
    result = await McpHubPolicyResolver(repo).resolve_for_context(
        user_id=None,
        metadata={"mcp_policy_context_enabled": True, "team_ids": list(range(1, 2101))},
    )
    assert [row["assignment_id"] for row in result["sources"]] == [global_row["id"], last["id"], first["id"]]
    assert 1 <= len(reads) <= 6
    assert max(count for count, _ in reads) <= 999
    assert sum(len(ids) for _, ids in reads) == 3


async def test_applicable_assignments_preserve_global_and_default_id_wildcards(repo):
    # Legacy rows can carry IDs even when the corresponding type does not require them.
    legacy = await _assignment(repo, owner=12, target_id="legacy")
    await _assignment(repo, scope="org", owner=12)
    await _assignment(repo, target="group", target_id="legacy")
    scopes = [("global", None)]
    targets = [("default", None)]
    scalar = await repo.list_policy_assignments(owner_scope_type="global", target_type="default")
    assert scalar == [legacy]
    assert await repo.list_applicable_policy_assignments(owner_scopes=scopes, targets=targets) == scalar
    assert await repo.list_applicable_policy_assignments(owner_scopes=[], targets=targets) == []
    assert await repo.list_applicable_policy_assignments(owner_scopes=scopes, targets=[]) == []


@pytest.mark.parametrize("repo", ["sqlite"], indirect=True)
async def test_assignment_activity_keeps_sqlite_text_boolean_semantics(repo):
    active = await _assignment(repo)
    inactive = await _assignment(repo)
    for row, flag in [(active, "yes"), (inactive, "no")]:
        await repo.db_pool.execute("UPDATE mcp_policy_assignments SET is_active = ? WHERE id = ?", (flag, row["id"]))
    scalar = await repo.list_policy_assignments(owner_scope_type="global", target_type="default")
    assert await repo.list_applicable_policy_assignments(
        owner_scopes=[("global", None)], targets=[("default", None)]
    ) == [row for row in scalar if row["is_active"]]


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


async def test_approval_lookup_bounds_history_and_preserves_one_shot_claims(repo, monkeypatch):
    """Only the latest usable decision may cross the database boundary."""
    now = datetime(2031, 1, 1, tzinfo=timezone.utc)
    keys = {
        "approval_policy_id": None,
        "context_key": "account",
        "conversation_id": None,
        "tool_name": "search",
        "scope_key": "docs",
    }
    reusable = await repo.create_approval_decision(**keys, decision="approved")
    denied = await repo.create_approval_decision(**keys, decision="denied")
    for n in range(32):
        await repo.create_approval_decision(
            **keys, decision="approved", expires_at=now - timedelta(seconds=n),
        )
        consumed = await repo.create_approval_decision(**keys, decision="approved", consume_on_match=True)
        claimed = await repo.consume_active_approval_decision(**keys, now=now)
        assert claimed["id"] == consumed["id"]
    await repo.create_approval_decision(**{**keys, "conversation_id": "other"}, decision="approved")
    await repo.create_approval_decision(**{**keys, "context_key": "other"}, decision="approved")

    if repo.db_pool.pool is None:
        for value in ("not-a-timeZ", "2032-01-01T00:00:00"):
            await repo.create_approval_decision(**keys, decision="approved", expires_at=value)

    transferred = []
    fetchall = repo.db_pool.fetchall
    fetchone = repo._conn_fetchone

    async def record_many(*args, **kwargs):
        rows = await fetchall(*args, **kwargs)
        transferred.extend(rows)
        return rows

    async def record_one(conn, query, params):
        # Materialize the actual SQL result to catch a missing LIMIT even if
        # the driver's fetch-one API would hide the extra rows.
        rows = await repo._conn_fetchall(conn, query, params)
        assert len(rows) <= 1
        row = await fetchone(conn, query, params)
        if row:
            transferred.append(row)
        return row

    monkeypatch.setattr(repo.db_pool, "fetchall", record_many)
    monkeypatch.setattr(repo, "_conn_fetchone", record_one)
    match = await repo.find_active_approval_decision(**keys, decision=" Approved ", now=now)
    assert match["id"] == reusable["id"]
    assert len(transferred) == 1
    latest = await repo.find_active_approval_decision(**keys, now=now)
    assert latest["id"] == denied["id"]
    await repo.expire_approval_decision(reusable["id"], expires_at=now)
    transferred.clear()
    assert await repo.find_active_approval_decision(**keys, decision="approved", now=now) is None
    assert not transferred
    offset = timezone(timedelta(hours=-7))
    one_shot = await repo.create_approval_decision(
        **keys, decision="approved", consume_on_match=True,
        expires_at=(now + timedelta(microseconds=1)).astimezone(offset),
    )
    pending = await repo.find_active_approval_decision(**keys, now=now)
    assert pending["id"] == one_shot["id"]
    assert pending["consume_on_match"] and pending["consumed_at"] is None
    claimed = await repo.consume_active_approval_decision(**keys, now=now)
    assert claimed["id"] == one_shot["id"]
    assert await repo.consume_active_approval_decision(**keys, now=now) is None
    assert await repo.find_active_approval_decision(**keys, decision="approved", now=now) is None
