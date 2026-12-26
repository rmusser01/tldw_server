"""MCP Hub create, filter and mutation contracts on native AuthNZ databases."""

import asyncio
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import mcp_hub_management as routes
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.services.mcp_hub_governance_pack_trust_service import (
    GovernancePackTrustPolicyStaleError,
    McpHubGovernancePackTrustService,
)
from tldw_Server_API.app.services.mcp_hub_service import McpHubService

pytestmark = pytest.mark.asyncio
_SLOT_KIND = "bearer_token"


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def repo(request, tmp_path, monkeypatch):
    """Use the official per-test PostgreSQL fixture or an isolated SQLite file."""
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", request.param)
    url = (
        request.getfixturevalue("pg_temp_db")["dsn"]
        if request.param == "postgres"
        else f"sqlite:///{tmp_path / 'users.db'}"
    )
    pool = DatabasePool(
        Settings(
            _env_file=None,
            AUTH_MODE="single_user",
            DATABASE_URL=url,
            JWT_SECRET_KEY=secrets.token_urlsafe(32),
            DATABASE_POOL_MIN_SIZE=1,
            DATABASE_POOL_MAX_SIZE=5,
        )
    )
    try:
        await pool.initialize()
        hub = McpHubRepo(pool)
        await hub.ensure_tables()
        yield hub
    finally:
        await pool.close()


@pytest_asyncio.fixture
async def client(repo, monkeypatch):
    """Exercise the routes with their real Hub service and an isolated audit sink."""
    monkeypatch.setattr("tldw_Server_API.app.services.mcp_hub_service.emit_mcp_hub_audit", AsyncMock())
    principal = AuthPrincipal(kind="user", user_id=1, roles=["admin"], is_admin=True, permissions=["*"])
    service = McpHubService(repo)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_auth_principal] = lambda: principal
    app.dependency_overrides[routes.get_mcp_hub_service] = lambda: service
    async with AsyncClient(transport=ASGITransport(app), base_url="http://test/mcp/hub/") as api:
        yield api


@pytest.mark.parametrize(
    "resource,fields",
    [
        ("acp-profiles", {}),
        ("permission-profiles", {}),
        ("external-servers", {"server_id": "docs", "transport": "stdio", "enabled": False}),
    ],
)
async def test_management_update_and_delete_report_persisted_changes(client, resource, fields):
    response = await client.post(resource, json={"name": "Before", **fields})
    assert response.status_code == 201, response.text
    path = f"{resource}/{response.json()['id']}"
    changed = await client.put(path, json={"name": "After"})
    assert changed.status_code == 200, changed.text
    assert changed.json()["name"] == "After"
    assert [row["name"] for row in (await client.get(resource)).json()] == ["After"]
    assert (await client.delete(path)).status_code == 200
    assert (await client.put(path, json={"name": "Gone"})).status_code == 404
    assert (await client.delete(path)).status_code == 404
    assert (await client.get(resource)).json() == []


async def test_slot_update_and_delete_report_persisted_changes(client):
    created = await client.post(
        "external-servers", json={"server_id": "docs", "name": "Docs", "transport": "stdio", "enabled": False}
    )
    assert created.status_code == 201, created.text
    slots = "external-servers/docs/credential-slots"
    created = await client.post(
        slots,
        json={"slot_name": "docs", "display_name": "Before", "secret_kind": _SLOT_KIND, "privilege_class": "read"},
    )
    assert created.status_code == 201, created.text
    path = f"{slots}/docs"
    updated = await client.put(path, json={"display_name": "After"})
    assert updated.status_code == 200, updated.text
    assert updated.json()["display_name"] == "After"
    assert (await client.delete(path)).status_code == 200
    assert (await client.put(path, json={"display_name": "Gone"})).status_code == 404
    assert (await client.delete(path)).status_code == 404


async def test_trust_policy_writes_compete_after_reading_same_revision(repo, monkeypatch):
    service = McpHubGovernancePackTrustService(repo=repo)
    initial = await service.get_policy()
    upsert = repo.upsert_governance_pack_trust_policy
    ready = asyncio.Barrier(2)

    async def simultaneous_writes(**kwargs):
        await asyncio.wait_for(ready.wait(), timeout=10)
        return await upsert(**kwargs)

    monkeypatch.setattr(repo, "upsert_governance_pack_trust_policy", simultaneous_writes)
    results = await asyncio.gather(
        service.update_policy({**initial, "allow_git_sources": True}, actor_id=1),
        service.update_policy({**initial, "allow_local_path_sources": True}, actor_id=2),
        return_exceptions=True,
    )
    assert [r for r in results if isinstance(r, dict)] == [await service.get_policy()]
    assert sum(isinstance(r, GovernancePackTrustPolicyStaleError) for r in results) == 1


@pytest.fixture
def interleaved_checkouts(repo, monkeypatch):
    """Pause each writer after its first checkout commits so both inserts precede any separate read."""
    ready = asyncio.Barrier(2)
    writers = set()
    observed = []

    def observe(checkout):
        @asynccontextmanager
        async def wrapped(*args, **kwargs):
            async with checkout(*args, **kwargs) as conn:
                spy = Mock(wraps=conn)
                observed.append(spy)
                yield spy
            task = asyncio.current_task()
            if task not in writers and len(writers) < 2:
                writers.add(task)
                await asyncio.wait_for(ready.wait(), timeout=10)

        return wrapped

    for name in ("acquire", "transaction"):
        monkeypatch.setattr(repo.db_pool, name, observe(getattr(repo.db_pool, name)))
    return observed


async def test_concurrent_same_name_policies_read_back_by_inserted_id(repo, interleaved_checkouts):
    fields = {"name": "Ask", "owner_scope_type": "global", "owner_scope_id": None, "mode": "ask_every_time"}
    first, second = await asyncio.gather(
        repo.create_approval_policy(**fields, rules={"duration_options": ["once"]}, actor_id=1),
        repo.create_approval_policy(**fields, rules={"duration_options": ["session"]}, actor_id=2),
    )
    assert first["id"] != second["id"]
    assert (first["created_by"], first["rules"]["duration_options"]) == (1, ["once"])
    assert (second["created_by"], second["rules"]["duration_options"]) == (2, ["session"])


async def test_interleaved_approval_submissions_return_only_their_own_decision(repo, interleaved_checkouts):
    expires = datetime.now(timezone.utc) + timedelta(hours=1)
    context = {
        "approval_policy_id": None,
        "context_key": "user:1",
        "conversation_id": None,
        "tool_name": "search",
        "scope_key": "docs",
    }
    approved, denied = await asyncio.gather(
        repo.create_approval_decision(**context, actor_id=1, decision="approved", consume_on_match=True),
        repo.create_approval_decision(**context, actor_id=2, decision="denied", expires_at=expires),
    )
    assert approved["id"] != denied["id"]
    assert (approved["created_by"], approved["decision"], approved["consume_on_match"], approved["expires_at"]) == (
        1,
        "approved",
        True,
        None,
    )
    assert (denied["created_by"], denied["decision"], denied["consume_on_match"]) == (2, "denied", False)
    assert datetime.fromisoformat(str(denied["expires_at"])) == expires
    assert approved["conversation_id"] is denied["conversation_id"] is None
    assert len(interleaved_checkouts) == 2
    for conn in interleaved_checkouts:
        statements = [call.args[0] for call in conn.method_calls if call[0] in {"execute", "fetchrow"}]
        assert sum("INSERT INTO mcp_approval_decisions" in sql for sql in statements) == 1
        assert len(statements) == (1 if repo.db_pool.pool is not None else 2)
    for row in (approved, denied):
        assert await repo.find_active_approval_decision(**context, decision=row["decision"]) == row


async def test_approval_filters_keep_null_conversation_distinct(repo):
    policy = await repo.create_approval_policy(
        name="Ask", owner_scope_type="global", owner_scope_id=None, mode="ask_every_time", rules={}, actor_id=None
    )
    context = {"context_key": "user:1", "tool_name": "search", "scope_key": "docs"}
    unscoped = await repo.create_approval_decision(
        **context, conversation_id=None, approval_policy_id=policy["id"], decision="approved", consume_on_match=True
    )
    chat = await repo.create_approval_decision(
        **context, conversation_id="chat", approval_policy_id=None, decision="denied"
    )
    assert (
        await repo.find_active_approval_decision(**context, conversation_id=None, approval_policy_id=policy["id"])
        == unscoped
    )
    # A missing policy matches only decisions recorded without one, never any policy's grant.
    assert await repo.find_active_approval_decision(**context, conversation_id=None, approval_policy_id=None) is None
    assert await repo.consume_active_approval_decision(**context, conversation_id=None, approval_policy_id=None) is None
    assert await repo.find_active_approval_decision(**context, conversation_id="chat", approval_policy_id=None) == chat
    assert (
        await repo.find_active_approval_decision(**context, conversation_id="chat", approval_policy_id=policy["id"])
        is None
    )
    assert (
        await repo.find_active_approval_decision(
            **context, conversation_id=None, approval_policy_id=policy["id"], decision="denied"
        )
        is None
    )
    assert (
        await repo.consume_active_approval_decision(**context, conversation_id="chat", approval_policy_id=None) is None
    )
    consumed = await repo.consume_active_approval_decision(
        **context, conversation_id=None, approval_policy_id=policy["id"]
    )
    assert consumed["id"] == unscoped["id"]
    assert (
        await repo.find_active_approval_decision(**context, conversation_id=None, approval_policy_id=policy["id"])
        is None
    )


_SCOPES = [("global", None), ("org", 7), ("team", 7), ("team", 8)]


@pytest.mark.parametrize(
    "create,inventory,delete,fields",
    [
        (
            McpHubRepo.create_acp_profile,
            McpHubRepo.list_acp_profiles,
            McpHubRepo.delete_acp_profile,
            {"name": "Common", "profile_json": "{}"},
        ),
        (
            McpHubRepo.create_path_scope_object,
            McpHubRepo.list_path_scope_objects,
            McpHubRepo.delete_path_scope_object,
            {"name": "Common", "path_scope_document": {}},
        ),
        (
            McpHubRepo.create_shared_workspace_entry,
            McpHubRepo.list_shared_workspace_entries,
            McpHubRepo.delete_shared_workspace_entry,
            {"workspace_id": "shared", "display_name": "Common", "absolute_root": "/docs"},
        ),
        (
            McpHubRepo.create_permission_profile,
            McpHubRepo.list_permission_profiles,
            McpHubRepo.delete_permission_profile,
            {"name": "Common", "mode": "custom", "policy_document": {}},
        ),
        (
            McpHubRepo.create_approval_policy,
            McpHubRepo.list_approval_policies,
            McpHubRepo.delete_approval_policy,
            {"name": "Common", "mode": "ask_every_time", "rules": {}},
        ),
    ],
    ids=["acp", "paths", "workspace", "permission", "approval"],
)
async def test_scoped_create_list_delete(repo, create, inventory, delete, fields):
    rows = []
    for scope, owner in _SCOPES:
        row = await create(repo, **fields, owner_scope_type=scope, owner_scope_id=owner, actor_id=None)
        assert (row["owner_scope_type"], row["owner_scope_id"]) == (scope, owner)
        rows.append(row)
    assert await inventory(repo) == rows
    assert await inventory(repo, owner_scope_type="team") == rows[2:]
    assert await inventory(repo, owner_scope_type="global", owner_scope_id=None) == rows[:1]
    assert await inventory(repo, owner_scope_id=7) == rows[1:3]
    assert await inventory(repo, owner_scope_type="team", owner_scope_id=7) == rows[2:3]
    assert await inventory(repo, owner_scope_id=9) == []
    assert await delete(repo, rows[0]["id"])
    assert not await delete(repo, rows[0]["id"])


async def test_capability_resolution_batches_scoped_reads(repo, monkeypatch):
    """Measure mapping statements after seeding, including global-only fallback."""
    from tldw_Server_API.app.services.mcp_hub_capability_resolution_service import McpHubCapabilityResolutionService

    async def add(name, kind, owner, label, *, active=True):
        await repo.create_capability_adapter_mapping(
            mapping_id=label,
            owner_scope_type=kind,
            owner_scope_id=owner,
            capability_name=name,
            adapter_contract_version=1,
            resolved_policy_document={"allowed_tools": [label, "shared"], "limits": {"label": label}},
            supported_environment_requirements=[],
            actor_id=None,
            is_active=active,
        )

    names = [f"tool.invoke.{i}" for i in range(20)]
    for name in reversed(names):
        await add(name, "global", None, name)
    await add("priority", "team", 8, "first")
    await add("priority", "team", 2, "later")
    await add("priority", "org", 7, "lower")
    await add("priority", "global", None, "lowest")
    await add("organization", "org", 7, "first-org")
    await add("organization", "org", 2, "later-org")
    await add("organization", "team", 8, "inactive", active=False)
    await add("hidden", "team", 7, "wrong-kind")
    await add("hidden", "org", 8, "wrong-org")
    await add("hidden", "team", 99, "unrelated")
    metadata = {"team_id": 8, "team_ids": [2, "8", 3, 4], "org_id": 7, "org_ids": [2, 7, 6]}
    service = McpHubCapabilityResolutionService(repo=repo)
    queries = []

    def observe(fetch):
        async def measured(sql, *params):
            rows = await fetch(sql, *params)
            if "mcp_capability_adapter_mappings" in sql:
                queries.append(len(rows) if isinstance(rows, list) else int(rows is not None))
            return rows

        return measured

    for method in ("fetchone", "fetchall"):
        monkeypatch.setattr(repo.db_pool, method, observe(getattr(repo.db_pool, method)))

    result = await service.resolve_capabilities(capability_names=names, metadata=metadata)
    assert result.resolved_capabilities == names
    assert len(queries) == 1
    assert queries == [20]
    queries.clear()

    result = await service.resolve_capabilities(
        capability_names=["organization", " priority ", "organization", "hidden", names[3]], metadata=metadata
    )
    assert [entry["mapping_id"] for entry in result.mapping_summaries] == ["first-org", "first", names[3]]
    assert result.resolved_policy_document == {
        "allowed_tools": ["first-org", "shared", "first", names[3]],
        "limits": {"label": names[3]},
    }
    assert result.unresolved_capabilities == ["hidden"]
    assert queries == [3]
    queries.clear()

    await service.resolve_capabilities(capability_names=["", "   "], metadata=metadata)
    assert queries == []

    # A large request still binds a fixed number of arrays and returns only winners.
    missing = [f"missing-{i}" for i in range(1100)]
    result = await service.resolve_capabilities(capability_names=[*missing, "priority"], metadata=None)
    assert result.unresolved_capabilities == missing
    assert result.resolved_policy_document["limits"]["label"] == "lowest"
    assert queries == [1]


async def test_mapping_filters_and_active_lookup(repo):
    rows = []
    for scope, owner in _SCOPES:
        identity = {"owner_scope_type": scope, "owner_scope_id": owner, "capability_name": "search"}
        row = await repo.create_capability_adapter_mapping(
            **identity,
            mapping_id=f"{scope}-{owner}",
            adapter_contract_version=1,
            resolved_policy_document={},
            supported_environment_requirements=[],
            actor_id=None,
        )
        assert await repo.find_active_capability_mapping(**identity) == row
        rows.append(row)
    assert await repo.list_capability_adapter_mappings() == rows
    assert await repo.list_capability_adapter_mappings(capability_name="other") == []
    assert (
        await repo.list_capability_adapter_mappings(owner_scope_type="org", owner_scope_id=7, capability_name="search")
        == rows[1:2]
    )
    assert await repo.delete_capability_adapter_mapping(rows[0]["id"])
    assert not await repo.delete_capability_adapter_mapping(rows[0]["id"])


async def test_pack_creation_and_upgrade_identity(repo):
    packs = []
    for scope, owner in _SCOPES:
        identity = {"pack_id": "docs", "owner_scope_type": scope, "owner_scope_id": owner}
        fields = dict(
            **identity,
            title="Common",
            pack_schema_version=1,
            capability_taxonomy_version=1,
            adapter_contract_version=1,
            description=None,
            bundle_digest="digest",
            manifest={},
            normalized_ir={},
            actor_id=None,
        )
        before = await repo.create_governance_pack(**fields, pack_version="1", is_active_install=False)
        async with repo.db_pool.transaction() as conn:
            after = await repo.create_governance_pack(**fields, pack_version="2", conn=conn)
            assert await repo.get_governance_pack_by_identity(**identity, pack_version="2", conn=conn) == after
        assert await repo.get_governance_pack_by_identity(**identity, pack_version="1") == before
        upgrade = await repo.create_governance_pack_upgrade(
            **identity,
            from_governance_pack_id=before["id"],
            to_governance_pack_id=after["id"],
            from_pack_version="1",
            to_pack_version="2",
            status="complete",
        )
        assert await repo.list_governance_pack_upgrades(**identity) == [upgrade]
        assert await repo.list_governance_packs(owner_scope_type=scope, owner_scope_id=owner) == [before, after]
        packs.extend([before, after])
    assert len(await repo.list_governance_packs()) == len(packs)
    assert await repo.list_governance_pack_upgrades(pack_id="docs", owner_scope_type="team", owner_scope_id=None) == []
    assert await repo.delete_governance_pack(packs[0]["id"])
    assert not await repo.delete_governance_pack(packs[0]["id"])


async def test_assignment_scope_and_dependent_deletes(repo):
    for scope, owner in _SCOPES:
        identity = {"owner_scope_type": scope, "owner_scope_id": owner}
        async with repo.db_pool.transaction() as conn:
            policy = await repo.create_approval_policy(
                **identity, name="Ask", mode="ask_every_time", rules={}, actor_id=None, conn=conn
            )
            assignment = await repo.create_policy_assignment(
                **identity,
                target_type="default",
                target_id=None,
                profile_id=None,
                inline_policy_document={},
                approval_policy_id=policy["id"],
                actor_id=None,
                conn=conn,
            )
        assert await repo.list_policy_assignments(**identity, target_type="default") == [assignment]
    assert len(await repo.list_policy_assignments()) == len(_SCOPES)
    assignment_id = assignment["id"]
    await repo.add_policy_assignment_workspace(assignment_id, workspace_id="docs", actor_id=None)
    await repo.upsert_policy_override(
        assignment_id, override_policy_document={}, broadens_access=False, grant_authority_snapshot={}, actor_id=None
    )
    for delete, args in [
        (repo.delete_policy_assignment_workspace, (assignment_id, "docs")),
        (repo.delete_policy_override_by_assignment, (assignment_id,)),
        (repo.delete_policy_assignment, (assignment_id,)),
    ]:
        assert await delete(*args)
        assert not await delete(*args)


async def test_external_secret_and_binding_deletes(repo):
    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="stdio",
        config_json="{}",
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=False,
        actor_id=None,
    )
    slot = {"server_id": "docs", "slot_name": "reader"}
    await repo.create_external_server_credential_slot(
        **slot, display_name="Reader", secret_kind=_SLOT_KIND, privilege_class="read", is_required=False, actor_id=None
    )
    await repo.upsert_external_secret(server_id="docs", encrypted_blob="{}", key_hint=None, actor_id=None)
    await repo.upsert_external_server_slot_secret(**slot, encrypted_blob="{}", key_hint=None, actor_id=None)
    binding = {
        "binding_target_type": "profile",
        "binding_target_id": "1",
        "external_server_id": "docs",
        "slot_name": "reader",
    }
    await repo.create_credential_binding(
        **binding, credential_ref="slot", binding_mode="grant", usage_rules={}, actor_id=None
    )
    for delete, fields in [
        (repo.delete_credential_binding, binding),
        (repo.clear_external_server_slot_secret, slot),
        (repo.clear_external_secret, {"server_id": "docs"}),
    ]:
        assert await delete(**fields)
        assert not await delete(**fields)
