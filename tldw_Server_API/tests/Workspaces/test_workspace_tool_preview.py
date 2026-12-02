"""Read-only Workspace preview composition on owned SQLite and PostgreSQL state."""

from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import (
    WorkspaceToolProfileRevision,
    WorkspaceToolProfileSnapshot,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.registry import WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol

pytestmark = pytest.mark.integration

OWNER = "42"
MEDIA = ("media", "media.search")
RULES = [{"rule_kind": "mcp_tool", "rule_name": "media.search", "allowed": True, "max_calls_per_turn": 2}]


@pytest.fixture(params=["sqlite", "postgres"])
def chat_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    backend = DatabaseBackendFactory.create_backend(config) if config else None
    db = CharactersRAGDB(tmp_path / "preview.db", client_id=OWNER, backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.fixture
def preview(chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    async def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("The preview must not initialize, execute, rate-limit, approve, or reserve quota")

    chat_db.workspace_store.upsert_workspace("actual", "Owned")
    chat_db.workspace_store.upsert_workspace("elsewhere", "Other")
    persona_id = chat_db.create_persona_profile({"id": "actual-persona", "user_id": OWNER, "name": "Actual"})
    chat_db.replace_persona_policy_rules(persona_id=persona_id, user_id=OWNER, rules=RULES)
    chat_db.add_conversation({
        "id": "saved-chat", "scope_type": "workspace", "workspace_id": "actual",
        "assistant_kind": "persona", "assistant_id": persona_id,
    })
    scope = chat_db.conversation_store.get_scope_revision("saved-chat", owner_id=OWNER)
    assert scope is not None
    chat_db.close_connection()

    state = SimpleNamespace(
        live_hub_reader=tool_policy_preview.read_workspace_hub_preview_policy,
        hub_reads=[],
        candidate=WorkspaceToolProfileSnapshot(
            WorkspaceToolProfileRevision(7, 42, "0123456789abcdef0123456789abcdef", 1),
            {"allowed_tools": ["media.search", "notes.search"], "approval_mode": "ask_every_time"},
        ),
        policy={"enabled": True, "allowed_tools": ["media.search(q:*)"], "denied_tools": ["media.get"]},
        hub_confirmation=False,
        catalog={pair: WorkspaceToolDefinitionRevision(f"registry:{i}", "a" * 64) for i, pair in enumerate((
            MEDIA, ("media", "media.get"), ("notes", "notes.search"), ("external", "external.hidden"),
        ))},
    )

    async def hub_reader(_repo, *, owner_user_id, metadata, candidate_profile_id=None):
        assert owner_user_id == 42
        state.hub_reads.append((metadata, candidate_profile_id))
        if state.policy is None:
            return None
        candidate = state.candidate if candidate_profile_id == 7 else None
        return SimpleNamespace(
            effective_policy=dict(state.policy), candidate=candidate, requires_confirmation=state.hub_confirmation,
        )

    async def catalog_reader():
        return dict(state.catalog)

    async def allow(user_id, resource, action, name):
        assert user_id == OWNER
        assert (resource.value, action.value) in {("module", "read"), ("tool", "execute")}
        return name != "external.hidden"

    protocol = MCPProtocol(dependencies=SimpleNamespace(
        module_registry=SimpleNamespace(
            snapshot_workspace_tool_definition_revisions=catalog_reader,
            get_all_modules=forbidden,
            find_module_for_tool=forbidden,
        ),
        rbac_policy=SimpleNamespace(check_permission=forbidden),
        rate_limiter=SimpleNamespace(check_rate_limit=forbidden),
        metrics_collector=object(), telemetry_provider=object(), redis_client_factory=forbidden,
        tool_catalog_provider=object(), effective_policy_resolver=SimpleNamespace(resolve_for_context=forbidden),
        approval_evaluator=SimpleNamespace(evaluate_tool_call=forbidden),
        path_scope_enforcer=SimpleNamespace(evaluate_tool_call=forbidden), external_access_evaluator=object(),
    ))
    monkeypatch.setattr(tool_policy_preview, "read_workspace_hub_preview_policy", hub_reader)
    monkeypatch.setattr(protocol, "execute_prepared_tool_call", forbidden)
    principal = AuthPrincipal(kind="user", user_id=42, org_ids=[3], team_ids=[5])

    async def run(**overrides):
        return await tool_policy_preview.resolve_workspace_tool_preview(**{
            "db": chat_db, "hub_repo": object(), "protocol": protocol, "principal": principal,
            "conversation_scope": scope, "rbac_check": allow, "candidate_profile_id": 7,
        } | overrides)

    state.run, state.allow, state.principal = run, allow, principal
    return state


@pytest.mark.asyncio
async def test_preview_intersects_current_layers_and_redacts_evidence(preview: SimpleNamespace) -> None:
    result = await preview.run()

    assert result is not None
    assert [asdict(row) for row in result] == [{
        "name": "media.search", "disposition": "conditional", "max_calls_per_turn": 2,
        "requires_confirmation": True,
    }]
    assert len(preview.hub_reads) == 2
    for metadata, candidate_id in preview.hub_reads:
        assert candidate_id == 7
        assert (metadata["workspace_id"], metadata["persona_id"]) == ("actual", "actual-persona")
        assert metadata["org_ids"] == [3] and metadata["team_ids"] == [5]


@pytest.mark.asyncio
async def test_unbound_preview_uses_current_ceiling_without_a_candidate(preview: SimpleNamespace) -> None:
    result = await preview.run(candidate_profile_id=None)
    assert result is not None and len(result) == 1
    assert result[0].disposition == "conditional" and result[0].max_calls_per_turn == 2
    assert not result[0].requires_confirmation
    assert all(candidate_id is None for _, candidate_id in preview.hub_reads)


@pytest.mark.asyncio
async def test_unbound_preview_preserves_linked_hub_confirmation(preview: SimpleNamespace) -> None:
    preview.hub_confirmation = True
    result = await preview.run(candidate_profile_id=None)
    assert result is not None and len(result) == 1
    assert result[0].disposition == "conditional"
    assert result[0].requires_confirmation


@pytest.mark.asyncio
async def test_legacy_workspace_chat_does_not_inherit_persona_policy(
    preview: SimpleNamespace, chat_db: CharactersRAGDB,
) -> None:
    chat_db.add_conversation({"id": "plain-chat", "scope_type": "workspace", "workspace_id": "actual"})
    scope = chat_db.conversation_store.get_scope_revision("plain-chat", owner_id=OWNER)
    result = await preview.run(conversation_scope=scope, candidate_profile_id=None)

    assert result is not None
    assert [(row.name, row.disposition, row.max_calls_per_turn) for row in result] == [
        ("media.search", "conditional", None),
    ]
    assert preview.hub_reads and all("persona_id" not in metadata for metadata, _ in preview.hub_reads)


@pytest.mark.asyncio
async def test_stably_hidden_tools_return_an_empty_preview(preview: SimpleNamespace) -> None:
    async def deny(*_args: Any) -> bool:
        return False

    assert await preview.run(rbac_check=deny) == ()


@pytest.mark.asyncio
async def test_preview_composes_the_actual_hub_reader(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, request: pytest.FixtureRequest,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import secrets

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    is_postgres = chat_db.backend_type == BackendType.POSTGRESQL
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres" if is_postgres else "sqlite")
    path = tmp_path / "authnz-preview.db"
    dsn = request.getfixturevalue("pg_temp_db")["dsn"] if is_postgres else f"sqlite:///{path}"
    pool = DatabasePool(Settings(
        _env_file=None, AUTH_MODE="single_user", DATABASE_URL=dsn, JWT_SECRET_KEY=secrets.token_urlsafe(32),
        DATABASE_POOL_MIN_SIZE=1, DATABASE_POOL_MAX_SIZE=5,
    ))
    try:
        await pool.initialize()
        if not is_postgres:
            ensure_authnz_tables(path)
        repo = McpHubRepo(pool)
        await repo.ensure_tables()
        if is_postgres:
            owner = await asyncpg.connect(dsn, server_settings={"search_path": "public"})
            try:
                await ensure_mcp_permission_profile_revisions_pg(owner, hub_schema="public")
            finally:
                await owner.close()
        candidate = await repo.create_permission_profile(
            name="Candidate", owner_scope_type="user", owner_scope_id=42, mode="custom",
            policy_document={"allowed_tools": ["media.search", "notes.search"]},
            actor_id=None,
        )
        await repo.create_policy_assignment(
            target_type="default", target_id=None, owner_scope_type="global", owner_scope_id=None,
            profile_id=None, approval_policy_id=None, actor_id=None,
            inline_policy_document={
                "allowed_tools": ["media.search"], "denied_tools": ["notes.search"], "approval_mode": "ask_every_time",
            },
        )

        async def unexpected():
            pytest.fail("A preview cannot initialize the Hub")

        monkeypatch.setattr(pool, "initialize", unexpected)
        monkeypatch.setattr(repo, "ensure_tables", unexpected)
        monkeypatch.setattr(tool_policy_preview, "read_workspace_hub_preview_policy", preview.live_hub_reader)
        result = await preview.run(
            hub_repo=repo, candidate_profile_id=candidate["id"], principal=AuthPrincipal(kind="user", user_id=42),
        )
        assert result is not None
        assert [(row.name, row.requires_confirmation, row.max_calls_per_turn) for row in result] == [
            ("media.search", True, 2),
        ]
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,owner", [("anonymous", None), ("service", 42), ("api_key", 42), ("user", 49)])
async def test_unverified_principal_never_reads_hub(preview: SimpleNamespace, kind: str, owner: int | None) -> None:
    assert await preview.run(principal=AuthPrincipal(kind=kind, user_id=owner)) is None
    assert preview.hub_reads == []


@pytest.mark.asyncio
async def test_missing_candidate_or_ceiling_has_no_fallback(preview: SimpleNamespace) -> None:
    assert await preview.run(candidate_profile_id=8) is None
    preview.policy = None
    assert await preview.run(candidate_profile_id=None) is None


@pytest.mark.asyncio
async def test_missing_saved_persona_is_not_plain_assistant(preview: SimpleNamespace, chat_db: CharactersRAGDB) -> None:
    with chat_db.transaction() as conn:
        conn.execute("UPDATE persona_profiles SET is_active = FALSE WHERE id = ?", ("actual-persona",))
    assert await preview.run() is None
    assert preview.hub_reads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [
    "scope", "workspace", "persona", "candidate", "hub", "hub_confirmation", "definition", "definition_removed",
    "rbac", "principal",
])
async def test_preview_rejects_authority_drift_during_permission_io(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, changed: str,
) -> None:
    changed_once = False

    async def check(user_id, resource, action, name):
        nonlocal changed_once
        if not changed_once and name == "media.search":
            changed_once = True
            if changed in {"scope", "workspace"}:
                with chat_db.transaction() as conn:
                    if changed == "scope":
                        for workspace in ("elsewhere", "actual"):
                            conn.execute("UPDATE conversations SET workspace_id = ? WHERE id = ?", (workspace, "saved-chat"))
                    else:
                        for archived in (True, False):
                            conn.execute("UPDATE workspaces SET archived = ? WHERE id = ?", (archived, "actual"))
            elif changed == "persona":
                chat_db.replace_persona_policy_rules(persona_id="actual-persona", user_id=OWNER, rules=RULES)
            elif changed == "candidate":
                preview.candidate = WorkspaceToolProfileSnapshot(
                    WorkspaceToolProfileRevision(7, 42, "0123456789abcdef0123456789abcdef", 2),
                    preview.candidate.policy_document,
                )
            elif changed == "hub":
                preview.policy["denied_tools"] = ["media.search"]
            elif changed == "hub_confirmation":
                preview.hub_confirmation = True
            elif changed == "definition":
                preview.catalog[MEDIA] = WorkspaceToolDefinitionRevision("registry:new", "a" * 64)
            elif changed == "definition_removed":
                del preview.catalog[MEDIA]
            elif changed == "principal":
                preview.principal.team_ids = [9]
            return True
        if changed == "rbac" and name == "media.search":
            return False
        return await preview.allow(user_id, resource, action, name)

    assert await preview.run(rbac_check=check) is None
    assert changed_once
