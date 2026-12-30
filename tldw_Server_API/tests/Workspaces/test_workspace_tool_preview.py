"""Read-only Workspace preview composition on owned SQLite and PostgreSQL state."""

import json
import os
import sqlite3
import sys
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, closing, contextmanager, nullcontext, suppress
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from typing import Any

import anyio
import asyncpg
import pytest
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request

from tldw_Server_API.app.api.v1.API_Deps import workspace_tool_preview
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import (
    WorkspaceToolProfileRevision,
    WorkspaceToolProfileSnapshot,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.MCP_unified.modules.registry import ModuleRegistry, WorkspaceToolDefinitionRevision
from tldw_Server_API.app.core.MCP_unified.protocol import MCPProtocol
from tldw_Server_API.app.core.Utils.app_services import AppServices
from tldw_Server_API.tests.AuthNZ.unit.test_user_db_handling_jwt_membership import (
    ingress_fallback_lookups as ingress_fallback_lookups,
)
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime as migrated_runtime

pytestmark = pytest.mark.integration

OWNER = "42"
MEDIA = ("media", "media.search")
RULES = [{"rule_kind": "mcp_tool", "rule_name": "media.search", "allowed": True, "max_calls_per_turn": 2}]
_JWT_ACCESS_CLASS = "access"
_NON_ACCESS_CLASSES = {"key": "api_key", "local-session": "single_user_session"}
_TEST_BEARER = "YQ.Yg.Yw"


def _http_request(body=None, *, headers=None, verified=True, services=None, disconnect=None) -> Request:
    app = Starlette()
    app.state.services = services
    delivered = False

    async def receive():
        nonlocal delivered
        if delivered:
            if disconnect is None:
                await anyio.sleep_forever()
            await disconnect.wait()
            return {"type": "http.disconnect"}
        if body is None:
            pytest.fail("The preview read the body before admitting the caller")
        delivered = True
        return {"type": "http.request", "body": body}

    request = Request({
        "type": "http", "app": app, "method": "POST",
        "headers": [(b"content-type", b"application/json"), *(headers if headers is not None else [
            (b"authorization", f"Bearer {_TEST_BEARER}".encode()),
        ])],
    }, receive)
    if verified:
        principal = AuthPrincipal(kind="user", user_id=42, token_type=_JWT_ACCESS_CLASS)
        request.state.auth = AuthContext(principal=principal)
        request.state._verified_unscoped_access_principal = principal.model_copy(deep=True)
        request.state._verified_unscoped_access_bearer_digest = sha256(_TEST_BEARER.encode()).digest()
    return request


async def _serve_http(request):
    serve = getattr(workspace_tool_preview, "serve_workspace_tool_preview", None)
    assert callable(serve), "the unmounted preview HTTP adapter is missing"
    with scoped_context(user_id=42):
        return await serve(request)


@pytest.fixture
def preview_maintenance(monkeypatch: pytest.MonkeyPatch):
    from tldw_Server_API.app.services import admin_system_ops_service

    state = {"enabled": False}
    monkeypatch.setattr(admin_system_ops_service, "get_maintenance_state", lambda **_kwargs: state)
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize(("headers", "verified"), [
    ([(b"cookie", b"single_user_session=local")], True),
    ([(b"x-api-key", b"key")], True),
    ([(b"authorization", b"Bearer ZA.ZQ.Zg")], True),
    ([(b"authorization", f"Bearer {_TEST_BEARER}".encode())], False),
    ([(b"authorization", f"Bearer {_TEST_BEARER}".encode()), (b"x-api-key", b"key")], True),
    ([(b"authorization", f"Bearer {_TEST_BEARER}".encode())] * 2, True),
])
async def test_unmounted_preview_refuses_unproven_bearer_before_body(headers, verified) -> None:
    response = await _serve_http(_http_request(headers=headers, verified=verified))
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_unmounted_preview_preserves_maintenance_without_reading_body(preview_maintenance) -> None:
    preview_maintenance.update(enabled=True, message="internal maintenance details")
    response = await _serve_http(_http_request())
    assert response.status_code == 503
    assert b"internal maintenance details" not in response.body
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_store", [
    "", '{"maintenance":{"enabled":true', '{"maintenance":{"enabled":true,"allowlist_user_ids":["42"]}}',
], ids=["blank", "invalid-json", "coerced-allowlist"])
async def test_unmounted_preview_does_not_treat_unreadable_maintenance_as_disabled(
    tmp_path, monkeypatch, invalid_store,
) -> None:
    from tldw_Server_API.app.services import admin_system_ops_service

    path = tmp_path / "system_ops.json"
    path.write_text(invalid_store, encoding="utf-8")
    monkeypatch.setattr(admin_system_ops_service, "_STORE_PATH", path)

    response = await _serve_http(_http_request())
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
@pytest.mark.parametrize(("body", "expected"), [
    (b'{"conversation_id":"saved-chat","candidate_profile_id":true}', 422),
    (b'{"conversation_id":"saved-chat","candidate_profile_id":"7"}', 422),
    (b'{"conversation_id":"saved-chat","candidate_profile_id":2147483648}', 422),
    (b'{"conversation_id":"saved-chat","workspace_id":"private-selector"}', 422),
    (b'{"conversation_id":" "}', 422),
    (b'{"conversation_id":"first","conversation_id":"second"}', 422),
    (b'{"conversation_id":"not-json', 422),
    (b"x" * 4097, 413),
])
async def test_unmounted_preview_bounded_json_contract_does_not_echo_input(body, expected, preview_maintenance) -> None:
    response = await _serve_http(_http_request(body))
    assert response.status_code == expected
    assert response.headers["cache-control"] == "no-store"
    assert b"private-selector" not in response.body
    assert set(json.loads(response.body)) == {"error"}


@pytest.mark.asyncio
async def test_unmounted_preview_does_not_initialize_missing_services(preview_maintenance) -> None:
    services = AppServices()
    response = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))
    assert response.status_code == 503
    assert response.headers["cache-control"] == "no-store"
    assert services == AppServices(session_manager_lock=services.session_manager_lock)


@pytest.fixture(params=["sqlite", "postgres"])
def chat_db(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[CharactersRAGDB]:
    if request.param.startswith("shared-postgres-"):
        with _configured_shared_postgres(request, tmp_path, monkeypatch) as db:
            yield db
        return
    path = tmp_path / "preview.db"
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = CharactersRAGDB(path, client_id=OWNER, backend=backend)
    else:
        db = _preview_sqlite_db(path)
    try:
        yield db
    finally:
        db.close_all_connections()


def _preview_sqlite_db(path: Path, *, owner_id: str = OWNER) -> CharactersRAGDB:
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path)))
    return CharactersRAGDB(path, client_id=owner_id, backend=backend)


@contextmanager
def _configured_shared_postgres(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[CharactersRAGDB]:
    from configparser import ConfigParser

    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha_module
    from tldw_Server_API.app.core.DB_Management import content_backend

    if request.param == "shared-postgres-nonowner-2":
        runtime = request.getfixturevalue("migrated_runtime")
        dsn = runtime.backend.config.postgres_connection_string()
    else:
        dsn = request.getfixturevalue("pg_temp_db")["dsn"]
    size = request.param.rsplit("-", 1)[1]
    config = ConfigParser()
    config.read_dict({"Database": {"pg_pool_size": size, "pg_pool_timeout": "5"}})
    with monkeypatch.context() as patch:
        patch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
        patch.setenv("TLDW_CONTENT_PG_DSN", dsn)
        patch.setattr(content_backend, "_cached_backend", None)
        patch.setattr(content_backend, "_cached_backend_signature", None)
        patch.setattr(chacha_module, "load_comprehensive_config", lambda: config)
        backend = content_backend.get_content_backend(config)
        assert backend is not None
        try:
            db = CharactersRAGDB(tmp_path / "shared-preview.db", client_id=OWNER, config=config)
            try:
                assert db.backend is backend and db.ctx.idle_revision_backend(for_worker=True) is None
                pool = backend.initialized_pool
                assert pool is not None and pool.config.pool_size == int(size)
                yield db
            finally:
                db.close_all_connections()
        finally:
            if (pool := backend.initialized_pool) is not None:
                pool.close_all()


async def _forbid_preview_effect(*_args: Any, **_kwargs: Any) -> Any:
    pytest.fail("The preview must not initialize, execute, rate-limit, approve, or reserve quota")


def _preview_protocol(registry: ModuleRegistry) -> MCPProtocol:
    forbidden = _forbid_preview_effect
    return MCPProtocol(dependencies=SimpleNamespace(
        module_registry=registry,
        rbac_policy=SimpleNamespace(check_permission=forbidden),
        rate_limiter=SimpleNamespace(check_rate_limit=forbidden),
        metrics_collector=object(), telemetry_provider=object(), redis_client_factory=forbidden,
        tool_catalog_provider=object(), effective_policy_resolver=SimpleNamespace(resolve_for_context=forbidden),
        approval_evaluator=SimpleNamespace(evaluate_tool_call=forbidden),
        path_scope_enforcer=SimpleNamespace(evaluate_tool_call=forbidden), external_access_evaluator=object(),
    ))


@pytest.fixture
def seeded_preview(chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    with scoped_context(user_id=int(OWNER)):
        chat_db.workspace_store.upsert_workspace("actual", "Owned")
        chat_db.workspace_store.upsert_workspace("elsewhere", "Other")
        persona_id = chat_db.create_persona_profile({"id": "actual-persona", "user_id": OWNER, "name": "Actual"})
        chat_db.replace_persona_policy_rules(persona_id=persona_id, user_id=OWNER, rules=RULES)
        chat_db.add_conversation({
            "id": "saved-chat", "scope_type": "workspace", "workspace_id": "actual",
            "assistant_kind": "persona", "assistant_id": persona_id,
        })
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

    registry = ModuleRegistry()
    monkeypatch.setattr(registry, "snapshot_workspace_tool_definition_revisions", catalog_reader)
    monkeypatch.setattr(registry, "get_all_modules", _forbid_preview_effect)
    monkeypatch.setattr(registry, "find_module_for_tool", _forbid_preview_effect)
    protocol = _preview_protocol(registry)
    monkeypatch.setattr(tool_policy_preview, "read_workspace_hub_preview_policy", hub_reader)
    monkeypatch.setattr(protocol, "execute_prepared_tool_call", _forbid_preview_effect)
    state.allow, state.protocol = allow, protocol
    state.principal = AuthPrincipal(kind="user", user_id=42, org_ids=[3], team_ids=[5])
    return state


@pytest.fixture
def preview(seeded_preview: SimpleNamespace, chat_db: CharactersRAGDB) -> SimpleNamespace:
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    scope = chat_db.conversation_store.get_scope_revision("saved-chat", owner_id=OWNER)
    assert scope is not None
    state = seeded_preview

    async def run(**overrides):
        check = overrides.pop("rbac_check", state.allow)

        @asynccontextmanager
        async def permissions():
            yield check

        return await tool_policy_preview.resolve_workspace_tool_preview(**{
            "db": chat_db, "hub_repo": object(), "protocol": state.protocol, "principal": state.principal,
            "conversation_scope": scope, "permission_snapshot": permissions, "candidate_profile_id": 7,
        } | overrides)

    state.run = run
    return state


def _preview_request(principal: AuthPrincipal) -> Request:
    # Lookalike request metadata must never set the account or Workspace scope.
    request = Request({
        "type": "http",
        "headers": [(b"x-user-id", b"999"), (b"x-workspace-id", b"elsewhere")],
    })
    request.state.auth = AuthContext(principal=principal)
    request.state._verified_unscoped_access_principal = principal.model_copy(deep=True)
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize("untrusted", [
    "missing-context", "raw-context", "key", "local-session", "impersonated", "foreign", "wrong-content-scope",
    "narrowed-team", "no-verification", "changed-permissions",
])
async def test_request_preview_refuses_unverified_authority(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, untrusted: str,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import preview_workspace_tools

    fields: dict[str, Any] = {"user_id": 42, "token_type": _NON_ACCESS_CLASSES.get(untrusted, _JWT_ACCESS_CLASS)}
    if untrusted == "impersonated":
        fields.update(impersonation=True, impersonated_by=1)
    elif untrusted == "foreign":
        fields["user_id"] = 99
    elif untrusted == "narrowed-team":
        fields["team_ids"] = [4]
    request = _preview_request(AuthPrincipal(kind="user", **fields))
    if untrusted == "missing-context":
        del request.state.auth
    elif untrusted == "raw-context":
        request.state.auth = {"principal": {"kind": "user", **fields}}
    elif untrusted == "no-verification":
        del request.state._verified_unscoped_access_principal
    elif untrusted == "changed-permissions":
        request.state.auth.principal.permissions.append("mcp:*")

    def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("Unverified authority must not read the conversation")

    monkeypatch.setattr(chat_db.conversation_store, "get_scope_revision", unexpected)
    scope_owner = 99 if untrusted == "wrong-content-scope" else fields["user_id"]
    with scoped_context(user_id=scope_owner):
        assert await preview_workspace_tools(
            request, db=chat_db, hub_repo=object(), protocol=preview.protocol, conversation_id="saved-chat",
        ) is None
    assert preview.hub_reads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["postgres"], indirect=True)
async def test_request_preview_refuses_a_borrowed_postgres_scope(
    preview: SimpleNamespace, chat_db: CharactersRAGDB,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import preview_workspace_tools
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ExternalConnection, chacha_operation

    request = _preview_request(AuthPrincipal(kind="user", user_id=42, token_type=_JWT_ACCESS_CLASS))
    backend = chat_db.backend
    with backend.get_pool().connection(timeout=1.0) as borrowed:
        with scoped_context(user_id=42), chacha_operation(
            independent=True, bindings=(ExternalConnection(chat_db, borrowed, backend),),
        ):
            assert await preview_workspace_tools(
                request, db=chat_db, hub_repo=object(), protocol=preview.protocol, conversation_id="saved-chat",
            ) is None
            assert not borrowed.closed
    assert preview.hub_reads == []


@pytest.mark.asyncio
async def test_preview_rechecks_catalog_after_final_committed_read(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_conversation = chat_db.conversation_store.get_workspace_preview_conversation
    observed = 0

    def read_with_republication(*args: Any, **kwargs: Any):
        nonlocal observed
        result = read_conversation(*args, **kwargs)
        observed += 1
        if observed == 2:
            preview.catalog[MEDIA] = WorkspaceToolDefinitionRevision("registry:new", "b" * 64)
        return result

    monkeypatch.setattr(chat_db.conversation_store, "get_workspace_preview_conversation", read_with_republication)
    assert await preview.run() is None
    assert observed == 2


@pytest.mark.asyncio
async def test_preview_refuses_hub_drift_during_second_permission_pass(preview: SimpleNamespace) -> None:
    passes = 0

    @asynccontextmanager
    async def permissions():
        nonlocal passes
        passes += 1
        if passes == 2:
            preview.policy["denied_tools"] = ["media.search"]
        yield preview.allow

    assert await preview.run(permission_snapshot=permissions) is None
    assert passes == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["postgres"], indirect=True)
@pytest.mark.parametrize("operation_pin", [False, True], ids=["thread-local", "operation"])
async def test_shared_postgres_preview_requires_an_operation_backend_pin(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, operation_pin: bool,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    async def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("A thread-local backend pin cannot be handed to a worker")

    if not operation_pin:
        monkeypatch.setattr(tool_policy_preview, "run_revision_in_worker", unexpected)
    with chacha_operation(independent=True) if operation_pin else nullcontext():
        chat_db.get_connection()
        try:
            # The actual checked-out pool is the already configured shared target for this read.
            monkeypatch.setattr(chat_db, "_uses_shared_content_backend", True)
            result = await preview.run()
            if operation_pin:
                assert result is not None and [entry.name for entry in result] == ["media.search"]
            else:
                assert result is None
                assert preview.hub_reads == []
        finally:
            monkeypatch.setattr(chat_db, "_uses_shared_content_backend", False)
            if not operation_pin:
                chat_db.close_connection()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_error", [False, True], ids=["completed-read", "failed-read"])
async def test_cancelled_preview_never_returns_entries_after_final_worker_read(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, worker_error: bool,
) -> None:
    read = chat_db.conversation_store.get_workspace_preview_conversation
    started = anyio.Event()
    release = Event()
    reads = 0
    returned = False

    def read_then_wait(*args: Any, **kwargs: Any):
        nonlocal reads
        result = read(*args, **kwargs)
        reads += 1
        if reads == 2:
            anyio.from_thread.run_sync(started.set)
            assert release.wait(timeout=5)
            if worker_error:
                raise CharactersRAGDBError("Committed read unavailable")
        return result

    monkeypatch.setattr(chat_db.conversation_store, "get_workspace_preview_conversation", read_then_wait)
    with anyio.CancelScope() as cancellation:
        async def cancel() -> None:
            await started.wait()
            cancellation.cancel()
            release.set()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(cancel)
            await preview.run()
            returned = True

    assert reads == 2
    assert not returned


@pytest.mark.asyncio
async def test_request_preview_does_not_move_work_out_of_callers_transaction(
    preview: SimpleNamespace, chat_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.API_Deps.workspace_tool_preview import preview_workspace_tools

    request = _preview_request(AuthPrincipal(kind="user", user_id=42, token_type=_JWT_ACCESS_CLASS))

    def unexpected(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("A caller with uncommitted work must not send scope reads to a worker")

    monkeypatch.setattr(chat_db.conversation_store, "get_scope_revision", unexpected)
    with scoped_context(user_id=42), chat_db.transaction():
        assert await preview_workspace_tools(
            request, db=chat_db, hub_repo=object(), protocol=preview.protocol, conversation_id="saved-chat",
        ) is None
    assert preview.hub_reads == []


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


@pytest.fixture
async def initialized_workspace_preview(
    seeded_preview: SimpleNamespace, chat_db: CharactersRAGDB, request: pytest.FixtureRequest,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[SimpleNamespace]:
    import secrets
    from urllib.parse import urlsplit
    from uuid import uuid4

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_permission_profile_revisions_pg
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
    from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    is_postgres = chat_db.backend_type == BackendType.POSTGRESQL
    monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres" if is_postgres else "sqlite")
    path = tmp_path / "authnz-preview.db"
    if getattr(request, "param", None) == "separate-postgres":
        auth_db = request.getfixturevalue("pg_secondary_database_config").pg_database
        primary = urlsplit(request.getfixturevalue("pg_temp_db")["dsn"])
        assert auth_db and primary.path != f"/{auth_db}"
        dsn = primary._replace(path=f"/{auth_db}").geturl()
    else:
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
        permission_ids = {}
        async with pool.transaction() as conn:
            await VersionedUserWriteGateway(pool.backend_type).insert_user(conn, values={
                "id": 42, "uuid": str(uuid4()), "username": "preview-owner", "email": "preview-owner@example.com",
                "password_hash": secrets.token_urlsafe(32), "role": "user", "is_active": True, "is_verified": True,
            })
            for name in ("modules.read", "tools.execute:media.search"):
                permission = await rbac_admin_repo.ensure_permission(
                    conn, is_postgres=is_postgres, name=name, description="Preview fixture", category="tools",
                )
                assert permission is not None
                permission_ids[name] = permission["id"]
                await rbac_admin_repo.upsert_user_override(
                    conn, is_postgres=is_postgres, user_id=42, permission_id=permission["id"], granted=True, expires_at=None,
                )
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

        async def alter_owned_hub_schema(statement: str) -> None:
            # Deliberate damage to the isolated fixture, through its schema owner only.
            if is_postgres:
                schema_owner = await asyncpg.connect(dsn, server_settings={"search_path": "public"})
                try:
                    await schema_owner.execute(statement)
                finally:
                    await schema_owner.close()
            else:
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(statement)

        async def unexpected(*_args, **_kwargs):
            pytest.fail("A preview cannot initialize the Hub")

        monkeypatch.setattr(pool, "initialize", unexpected)
        monkeypatch.setattr(pool, "fetchone", unexpected)
        monkeypatch.setattr(McpHubRepo, "ensure_tables", unexpected)
        monkeypatch.setattr(tool_policy_preview, "read_workspace_hub_preview_policy", seeded_preview.live_hub_reader)
        yield SimpleNamespace(pool=pool, repo=repo, profile=candidate["id"], permission_ids=permission_ids,
                              is_postgres=is_postgres, alter_owned_hub_schema=alter_owned_hub_schema)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_request_preview_composes_real_hub_and_rbac(
    initialized_workspace_preview, preview, chat_db, monkeypatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.repos import rbac_admin_repo

    live = initialized_workspace_preview
    operation_thread = get_ident()
    read = chat_db.conversation_store.get_workspace_preview_conversation

    def read_in_worker(*args: Any, **kwargs: Any):
        assert get_ident() != operation_thread
        return read(*args, **kwargs)

    monkeypatch.setattr(chat_db.conversation_store, "get_workspace_preview_conversation", read_in_worker)
    verified = _preview_request(AuthPrincipal(kind="user", user_id=42, token_type=_JWT_ACCESS_CLASS))
    with scoped_context(user_id=42):
        result = await workspace_tool_preview.preview_workspace_tools(
            verified, db=chat_db, hub_repo=live.repo, protocol=preview.protocol, conversation_id="saved-chat",
            candidate_profile_id=live.profile,
        )
    assert result is not None
    assert [(row.name, row.requires_confirmation, row.max_calls_per_turn) for row in result] == [
        ("media.search", True, 2),
    ]

    catalog = preview.protocol.module_registry.snapshot_workspace_tool_definition_revisions
    changed = False

    async def revoke_after_first_read():
        nonlocal changed
        if not changed:
            changed = True
            async with live.pool.transaction() as conn:
                await rbac_admin_repo.upsert_user_override(
                    conn, is_postgres=live.is_postgres, user_id=42,
                    permission_id=live.permission_ids["tools.execute:media.search"], granted=False, expires_at=None,
                )
        return await catalog()

    monkeypatch.setattr(
        preview.protocol.module_registry, "snapshot_workspace_tool_definition_revisions", revoke_after_first_read,
    )
    with scoped_context(user_id=42):
        assert await workspace_tool_preview.preview_workspace_tools(
            verified, db=chat_db, hub_repo=live.repo, protocol=preview.protocol, conversation_id="saved-chat",
            candidate_profile_id=live.profile,
        ) is None
    assert changed


@pytest.fixture
async def initialized_preview_app_services(
    initialized_workspace_preview, seeded_preview, chat_db,
) -> AsyncIterator[AppServices]:
    from asyncio import Event as AsyncEvent

    runtime = ChaChaRuntimeManager()
    await runtime.get_db("isolated-owner", lambda: chat_db, user_id=42)
    try:
        yield AppServices(
            db_pool=initialized_workspace_preview.pool,
            chacha_runtime=runtime,
            mcp_server=SimpleNamespace(initialized=True, shutdown_event=AsyncEvent(), protocol=seeded_preview.protocol),
        )
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_unmounted_preview_returns_only_visible_posture_for_owned_chat(
    initialized_preview_app_services, initialized_workspace_preview, preview_maintenance,
) -> None:
    body = json.dumps({"conversation_id": "saved-chat", "candidate_profile_id": initialized_workspace_preview.profile})
    response = await _serve_http(_http_request(body.encode(), services=initialized_preview_app_services))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert json.loads(response.body) == {"tools": [{
        "name": "media.search", "disposition": "conditional", "max_calls_per_turn": 2, "requires_confirmation": True,
    }]}


async def _probe_receiving_worker_readiness(auth_path: str, content_path: str) -> None:
    # This function runs in a fresh Python process; nothing is inherited from the warm fixture.
    from asyncio import Event as AsyncEvent

    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
    from tldw_Server_API.app.core.MCP_unified.server import MCPServer
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    content_file = Path(content_path)
    assert Path(auth_path).is_file() and content_file.is_file()
    services = app_services()
    assert services.db_pool is None and services.chacha_runtime is None and services.mcp_server is None
    pool = DatabasePool(Settings(_env_file=None, AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{auth_path}"))
    statuses = {}

    async def probe(phase: str, *, ready: bool = False) -> None:
        runtime, server = services.chacha_runtime, services.mcp_server
        cached = runtime.cached_instances() if runtime is not None else ()
        registry = server.protocol.module_registry if server is not None else None
        evidence = await registry.snapshot_workspace_tool_definition_revisions() if registry is not None else {}

        def unexpected(*_args, **_kwargs):
            pytest.fail(f"Preview initiated readiness work or dispatch during {phase}")

        with pytest.MonkeyPatch.context() as guard:
            for target, methods in (
                (ChaChaRuntimeManager, ("__init__", "get_db")),
                (CharactersRAGDB, ("__init__",)),
                (MCPServer, ("__init__", "initialize")),
                (ModuleRegistry, (
                    "__init__", "register_module", "refresh_module_registries",
                    "check_all_health", "start_health_monitoring",
                )),
                (MediaModule, ("get_tools", "execute_tool", "health_check", "check_health")),
                (MCPProtocol, ("execute_prepared_tool_call",)),
            ):
                for method in methods:
                    guard.setattr(target, method, unexpected)
            if not ready:
                guard.setattr(McpHubRepo, "workspace_preview_storage_ready", unexpected)
                guard.setattr(tool_policy_preview, "run_revision_in_worker", unexpected)
            response = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))

        assert services.chacha_runtime is runtime and services.mcp_server is server
        assert services.db_pool is pool
        if runtime is not None:
            assert runtime.cached_instances() == cached
        if server is not None:
            assert server.protocol.module_registry is registry
            assert await registry.snapshot_workspace_tool_definition_revisions() == evidence
        statuses[phase] = response.status_code
        assert response.headers["cache-control"] == "no-store"
        if ready:
            assert response.status_code == 200
            assert json.loads(response.body) == {"tools": [{
                "name": "media.search", "disposition": "conditional", "max_calls_per_turn": 2,
                "requires_confirmation": True,
            }]}
        else:
            assert response.status_code == 503
            assert json.loads(response.body) == {"error": "preview_service_unavailable"}

    async def no_media_io(_module):
        pass

    async def healthy_fixture(_module):
        return {"fixture": True}

    async def forbidden_server_initialize():
        pytest.fail("Preview tried to initialize the receiving worker's MCP server")

    try:
        await pool.initialize()
        assert pool.backend_type == "sqlite" and pool._initialized
        services.db_pool = pool
        await probe("cold")

        runtime = services.chacha_runtime = ChaChaRuntimeManager()
        foreign = await runtime.get_db(
            "other-owner", lambda: _preview_sqlite_db(content_file.with_name("other-owner.db"), owner_id="43"),
            user_id=43,
        )
        assert runtime.cached_instances() == (foreign,) and foreign.owner_user_id == "43"
        catalog = ModuleRegistry()
        with pytest.MonkeyPatch.context() as hooks:
            # Exercise native publication, not Media database bootstrap or health I/O.
            hooks.setattr(MediaModule, "on_initialize", no_media_io)
            hooks.setattr(MediaModule, "on_shutdown", no_media_io)
            hooks.setattr(MediaModule, "check_health", healthy_fixture)
            try:
                await catalog.register_module("media", MediaModule, ModuleConfig(name="media"))
                assert catalog.workspace_publication_available
                assert MEDIA in await catalog.snapshot_workspace_tool_definition_revisions()
                server = services.mcp_server = SimpleNamespace(
                    initialized=True, shutdown_event=AsyncEvent(), protocol=_preview_protocol(catalog),
                    initialize=forbidden_server_initialize,
                )
                await probe("registry-and-other-owner")

                services.mcp_server = None
                owner_db = await runtime.get_db("isolated-owner", lambda: _preview_sqlite_db(content_file), user_id=42)
                assert owner_db.owner_user_id == OWNER
                await probe("owner-without-registry")

                server.initialized = False
                services.mcp_server = server
                await probe("owner-with-unpublished-server")
                server.initialized = True
                await probe("both-ready", ready=True)

                server.shutdown_event.set()
                await probe("server-shutting-down")
            finally:
                await catalog.shutdown_all()
        print(json.dumps({"pid": os.getpid(), "statuses": statuses}))
    finally:
        try:
            if services.chacha_runtime is not None:
                await services.chacha_runtime.aclose()
        finally:
            await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
async def test_unmounted_preview_requires_local_owner_store_and_published_registry(
    initialized_preview_app_services, chat_db, preview_maintenance, tmp_path,
) -> None:
    services = initialized_preview_app_services
    warm = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))
    assert warm.status_code == 200

    with anyio.fail_after(30):
        completed = await anyio.run_process(
            [sys.executable, "-B", "-c", """
import asyncio
import sys
from tldw_Server_API.tests.Workspaces.test_workspace_tool_preview import _probe_receiving_worker_readiness
asyncio.run(_probe_receiving_worker_readiness(*sys.argv[1:]))
""", services.db_pool.db_path, chat_db.db_path_str],
            cwd=Path(__file__).resolve().parents[3],
            env={
                **os.environ,
                "SYSTEM_OPS_STORE_PATH": str(tmp_path / "isolated-system-ops.json"),
                "TLDW_CONTENT_DB_BACKEND": "sqlite",
                "TLDW_CONTENT_SQLITE_PATH": str(tmp_path / "media-default.db"),
            },
        )
    worker = json.loads(completed.stdout.splitlines()[-1])
    assert worker["pid"] != os.getpid()
    assert worker["statuses"] == {
        "cold": 503,
        "registry-and-other-owner": 503,
        "owner-without-registry": 503,
        "owner-with-unpublished-server": 503,
        "both-ready": 200,
        "server-shutting-down": 503,
    }
    assert len(services.chacha_runtime.cached_instances()) == 1


@pytest.mark.asyncio
async def test_unmounted_preview_distinguishes_empty_catalog_from_unpublished_registry(
    initialized_preview_app_services, preview, preview_maintenance, monkeypatch,
) -> None:
    preview.catalog.clear()
    services = initialized_preview_app_services
    body = b'{"conversation_id":"saved-chat"}'
    response = await _serve_http(_http_request(body, services=services))
    assert response.status_code == 200
    assert json.loads(response.body) == {"tools": []}

    monkeypatch.setattr(preview.protocol.module_registry, "_workspace_owner_pid", -1)
    response = await _serve_http(_http_request(body, services=services))
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_unmounted_preview_separates_schema_unreadiness_from_unavailable_resource(
    initialized_preview_app_services, chat_db, preview_maintenance,
) -> None:
    services = initialized_preview_app_services
    body = b'{"conversation_id":"not-an-owned-chat"}'
    missing = await _serve_http(_http_request(body, services=services))
    assert missing.status_code == 404
    assert b"not-an-owned-chat" not in missing.body

    with chat_db.transaction() as connection:
        if chat_db.backend_type is BackendType.POSTGRESQL:
            connection.execute("DROP TRIGGER conversation_scope_epoch_advance ON conversations")
        else:
            connection.execute("DROP TRIGGER conversation_scope_epoch_advance")
    response = await _serve_http(_http_request(body, services=services))
    assert response.status_code == 503
    assert b"conversation_scope_epoch_advance" not in response.body


@pytest.mark.asyncio
async def test_unmounted_preview_requires_hub_revision_guard_only_for_candidates(
    initialized_preview_app_services, initialized_workspace_preview, preview_maintenance,
) -> None:
    services, live = initialized_preview_app_services, initialized_workspace_preview
    await live.alter_owned_hub_schema(
        "DROP TRIGGER mcp_permission_profiles_revision_guard ON mcp_permission_profiles" if live.is_postgres
        else "DROP TRIGGER mcp_permission_profiles_revision_update"
    )

    candidate = json.dumps({"conversation_id": "saved-chat", "candidate_profile_id": live.profile}).encode()
    response = await _serve_http(_http_request(candidate, services=services))
    assert response.status_code == 503
    assert json.loads(response.body) == {"error": "preview_service_unavailable"}
    baseline = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))
    assert baseline.status_code == 200


@pytest.mark.asyncio
async def test_unmounted_preview_recognizes_incomplete_rbac_schema(
    initialized_preview_app_services, initialized_workspace_preview, preview_maintenance,
) -> None:
    await initialized_workspace_preview.alter_owned_hub_schema(
        "ALTER TABLE user_roles RENAME TO missing_preview_user_roles",
    )
    response = await _serve_http(_http_request(
        b'{"conversation_id":"saved-chat"}', services=initialized_preview_app_services,
    ))
    assert response.status_code == 503
    assert b"user_roles" not in response.body


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("shutdown_during", ["hub", "worker-queue"])
async def test_unmounted_preview_does_not_start_content_read_after_runtime_shutdown(
    initialized_preview_app_services, chat_db, preview_maintenance, monkeypatch, shutdown_during,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    services = initialized_preview_app_services

    async def stop_while_checking_hub(*_args, **_kwargs):
        services.chacha_runtime.shutdown()
        return True

    run_in_worker = tool_policy_preview.run_revision_in_worker

    async def stop_before_worker(*args, **kwargs):
        services.chacha_runtime.shutdown()
        return await run_in_worker(*args, **kwargs)

    def unexpected(*_args, **_kwargs):
        pytest.fail("Content read began on a shutting-down runtime")

    if shutdown_during == "hub":
        monkeypatch.setattr(McpHubRepo, "workspace_preview_storage_ready", stop_while_checking_hub)
    else:
        monkeypatch.setattr(tool_policy_preview, "run_revision_in_worker", stop_before_worker)
    monkeypatch.setattr(chat_db.workspace_store, "preview_storage_ready", unexpected)
    response = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))
    assert response.status_code == 503
    assert json.loads(response.body) == {"error": "preview_service_unavailable"}


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("phase", ["preflight", "conversation"])
async def test_unmounted_preview_deadline_leaves_a_blocked_read_owning_its_slot(
    initialized_preview_app_services, chat_db, preview_maintenance, monkeypatch, phase,
) -> None:
    from threading import BoundedSemaphore

    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    entered, release, finished = Event(), Event(), Event()
    calls = 0

    def blocked(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        try:
            return release.wait(timeout=3)
        finally:
            finished.set()

    slots = BoundedSemaphore(1)
    monkeypatch.setattr(tool_policy_preview, "_WORKSPACE_REVISION_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(tool_policy_preview, "_WORKSPACE_REVISION_READ_SLOTS", slots)
    store, method = {
        "preflight": (chat_db.workspace_store, "preview_storage_ready"),
        "conversation": (chat_db.conversation_store, "get_scope_revision"),
    }[phase]
    monkeypatch.setattr(store, method, blocked)
    services = initialized_preview_app_services
    try:
        first = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))
        assert first.status_code == 503 and entered.is_set() and not finished.is_set()
        second = await _serve_http(_http_request(b'{"conversation_id":"saved-chat"}', services=services))
        assert second.status_code == 503 and calls == 1
        assert not slots.acquire(blocking=False)
    finally:
        release.set()
        if entered.is_set():
            assert await anyio.to_thread.run_sync(finished.wait, 3)
    assert await anyio.to_thread.run_sync(lambda: slots.acquire(timeout=3))
    slots.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["postgres"], indirect=True)
async def test_unmounted_preview_shared_postgres_requires_an_existing_operation_pin(
    initialized_preview_app_services, chat_db, preview_maintenance, monkeypatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

    def request() -> Request:
        return _http_request(b'{"conversation_id":"saved-chat"}', services=initialized_preview_app_services)

    with chacha_operation(independent=True), monkeypatch.context() as patch:
        patch.setattr(chat_db, "_uses_shared_content_backend", True)
        assert (await _serve_http(request())).status_code == 503

    with chacha_operation(independent=True), monkeypatch.context() as patch:
        chat_db.get_connection()
        patch.setattr(chat_db, "_uses_shared_content_backend", True)
        request_thread = get_ident()
        get_idle = chat_db.ctx.idle_revision_backend

        def only_in_request(*args, **kwargs):
            assert get_ident() == request_thread, "A worker must not inspect the caller's pin"
            return get_idle(*args, **kwargs)

        patch.setattr(chat_db.ctx, "idle_revision_backend", only_in_request)
        assert (await _serve_http(request())).status_code == 200


@pytest.mark.asyncio
@pytest.mark.postgres
@pytest.mark.parametrize("chat_db", ["shared-postgres-1", "shared-postgres-2"], indirect=True)
async def test_unmounted_preview_shared_postgres_http_operation_needs_idle_pin_and_spare_checkout(
    initialized_preview_app_services, chat_db, preview_maintenance, monkeypatch,
) -> None:
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        ChaChaOperationMiddleware,
        current_connection_state,
        current_operation_holds_connection,
        current_operation_is_open,
    )

    pool = chat_db.backend.initialized_pool
    size = pool.config.pool_size
    get_connection = pool.get_connection
    checkouts = []

    def record_checkout(**kwargs):
        connection = None
        try:
            connection = get_connection(**kwargs)
            return connection
        finally:
            checkouts.append((get_ident(), kwargs.get("timeout"), connection))

    monkeypatch.setattr(pool, "get_connection", record_checkout)

    async def run(mode: str) -> int:
        checkout_start = len(checkouts)
        request = _http_request(b'{"conversation_id":"saved-chat"}', services=initialized_preview_app_services)
        responses = []

        async def send(message):
            if message["type"] == "http.response.start":
                assert current_operation_is_open()
                responses.append(message["status"])

        async def terminal(scope, receive, send):
            assert current_operation_is_open() and not current_operation_holds_connection(chat_db)
            incoming = Request(scope, receive)
            with scoped_context(user_id=42):
                if mode == "unpinned":
                    response = await workspace_tool_preview.serve_workspace_tool_preview(incoming)
                    assert not current_operation_holds_connection(chat_db)
                else:
                    pin = chat_db.get_connection()._connection
                    request_thread = get_ident()
                    assert pin.info.transaction_status.name == "IDLE"
                    if mode == "transaction":
                        with chat_db.transaction():
                            pin.execute("SELECT 1")
                            assert pin.info.transaction_status.name == "INTRANS"
                            response = await workspace_tool_preview.serve_workspace_tool_preview(incoming)
                    elif mode == "driver-transaction":
                        with pin.transaction():
                            pin.execute("SELECT 1")
                            assert pin.info.transaction_status.name == "INTRANS"
                            assert current_connection_state(chat_db).tx_depth == 0
                            response = await workspace_tool_preview.serve_workspace_tool_preview(incoming)
                    else:
                        with pool.connection(timeout=1.0) if mode == "saturated" else nullcontext():
                            response = await workspace_tool_preview.serve_workspace_tool_preview(incoming)
                    assert current_connection_state(chat_db).conn is pin
                    assert pin.info.transaction_status.name == "IDLE"
                    readers = [(timeout, con) for thread, timeout, con in checkouts[checkout_start:]
                               if thread != request_thread]
                    if response.status_code == 200:
                        assert readers and all(timeout == 1.0 and con is not None and con is not pin
                                               for timeout, con in readers)
                    elif mode == "saturated" or (mode == "idle" and size == 1):
                        assert readers == [(1.0, None)]
                    else:
                        assert not readers
                await response(scope, receive, send)

        await ChaChaOperationMiddleware(terminal)(request.scope, request.receive, send)
        assert not current_operation_is_open()
        assert len(responses) == 1
        return responses[0]

    assert await run("unpinned") == 503
    assert checkouts == []  # Opening the ASGI operation must not acquire a connection.
    assert await run("transaction") == 503
    assert await run("driver-transaction") == 503
    assert await run("idle") == (200 if size == 2 else 503)
    if size == 2:
        assert await run("saturated") == 503
        assert await run("idle") == 200  # The request pins and the reader checkout were returned.


@pytest.fixture
def unmounted_preview_ingress(initialized_preview_app_services, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.bearer_only_ingress import classify_bearer_only_ingress
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.scope_context import set_scope

    # Leave the canonical verifier's result in request state, as in the separate auth tests.
    async def verified(request, *, token):
        assert token == _TEST_BEARER and request.state.auth.principal.user_id == 42
        set_scope(user_id=42)

    monkeypatch.setattr(workspace_tool_preview, "get_settings", lambda: SimpleNamespace(AUTH_MODE="multi_user"))
    monkeypatch.setattr(workspace_tool_preview, "verify_jwt_and_fetch_user", verified)

    def make_request(body=b'{"conversation_id":"saved-chat"}', *, disconnect=None):
        request = _http_request(body, services=initialized_preview_app_services, disconnect=disconnect)
        request.scope["path"] = "/__test-preview__"
        request.app.state._tldw_bearer_only_ingress_path = request.scope["path"]
        classify_bearer_only_ingress(request)
        return request

    async def invoke(request):
        with chacha_operation(independent=True):
            return await workspace_tool_preview.serve_workspace_tool_preview_ingress(request)

    return make_request, invoke


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
async def test_buffered_disconnect_stops_before_preview_resources(
    unmounted_preview_ingress, preview_maintenance, monkeypatch,
) -> None:
    import asyncio

    make_request, invoke = unmounted_preview_ingress
    disconnect = asyncio.Event()
    disconnect.set()
    monkeypatch.setattr(
        workspace_tool_preview, "_published_resources",
        lambda *_args: pytest.fail("A disconnected request must not look up preview resources"),
    )

    with pytest.raises(ClientDisconnect):
        await invoke(make_request(disconnect=disconnect))


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
async def test_disconnect_stops_a_queued_preview_reader_before_it_borrows(
    unmounted_preview_ingress, preview_maintenance, monkeypatch,
) -> None:
    import asyncio

    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    make_request, invoke = unmounted_preview_ingress
    disconnect, frame_delivered = asyncio.Event(), asyncio.Event()
    request = make_request(disconnect=disconnect)
    run_worker = tool_policy_preview.run_revision_in_worker
    enter_worker = tool_policy_preview.committed_revision_worker
    worker_results, admitted = [], []

    async def receive():
        message = await request.receive()
        if message["type"] == "http.disconnect":
            frame_delivered.set()
        return message

    async def resume_worker_after_disconnect(read, **kwargs):
        # Exercise the worker admission check before the awaiter's abandonment finally runs.
        with anyio.fail_after(3, shield=True):
            disconnect.set()
            await frame_delivered.wait()
            result = await run_worker(read, **kwargs)
        worker_results.append(result)
        return result

    def observe_admission(*args, **kwargs):
        admitted.append(get_ident())
        return enter_worker(*args, **kwargs)

    monkeypatch.setattr(tool_policy_preview, "run_revision_in_worker", resume_worker_after_disconnect)
    monkeypatch.setattr(tool_policy_preview, "committed_revision_worker", observe_admission)
    with pytest.raises(ClientDisconnect):
        await invoke(Request(request.scope, receive))
    assert worker_results == [None] and not admitted


@pytest.mark.asyncio
@pytest.mark.parametrize("receive_fails", [False, True], ids=["extra-frame", "receive-failure"])
async def test_preview_stops_if_post_body_receive_is_unavailable(receive_fails: bool) -> None:
    async def receive():
        if receive_fails:
            raise RuntimeError("Private transport details")
        return {"type": "http.request", "body": b""}

    async def read(*_admission):
        pytest.fail("Preview must not start when the post-body receive is unavailable")

    response = await workspace_tool_preview._run_preview_while_connected(Request({"type": "http"}, receive), read)
    assert response.status_code == 503
    assert json.loads(response.body) == {"error": "preview_service_unavailable"}


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["caller", "deadline"])
async def test_preview_disconnect_does_not_mask_outer_cancellation(interrupt: str) -> None:
    import asyncio

    reading = asyncio.Event()
    loop = asyncio.get_running_loop()
    deadline = asyncio.timeout(None)

    async def receive():
        await reading.wait()
        # Queue independent cancellation before the awaiter can react to disconnect.
        if interrupt == "caller":
            loop.call_soon(owner.cancel, "request cancelled by caller")
        else:
            deadline.reschedule(loop.time())
        return {"type": "http.disconnect"}

    async def read(*_admission):
        reading.set()
        await anyio.sleep_forever()

    async def invoke():
        async with deadline:
            return await workspace_tool_preview._run_preview_while_connected(Request({"type": "http"}, receive), read)

    owner = asyncio.create_task(invoke())
    if interrupt == "caller":
        with pytest.raises(asyncio.CancelledError, match="request cancelled by caller"):
            await asyncio.wait_for(owner, 2)
    else:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(owner, 2)
        assert deadline.expired() and not owner.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("interrupt", ["disconnect", "caller"])
async def test_interruption_blocks_ready_pin_handoff(
    unmounted_preview_ingress, chat_db, preview_maintenance, monkeypatch, interrupt,
) -> None:
    import asyncio

    make_request, invoke = unmounted_preview_ingress
    disconnect, frame_delivered = asyncio.Event(), asyncio.Event()
    request = make_request(disconnect=disconnect)
    attach_decisions = []

    async def receive():
        message = await request.receive()
        if message["type"] == "http.disconnect":
            frame_delivered.set()
        return message

    async def prepare(_db, *, owner_id, can_attach):
        assert owner_id == OWNER
        attach_decisions.append(can_attach())
        # A ready checkout can reach the predicate before it observes task cancellation.
        if interrupt == "caller":
            owner.cancel("request cancelled before handoff")
        else:
            with anyio.fail_after(2, shield=True):
                disconnect.set()
                await frame_delivered.wait()
        attach_decisions.append(can_attach())
        return None

    monkeypatch.setattr(chat_db.ctx, "idle_revision_backend", lambda **_kwargs: None)
    monkeypatch.setattr(workspace_tool_preview, "prepare_workspace_preview_pin", prepare)
    owner = asyncio.create_task(invoke(Request(request.scope, receive)))
    if interrupt == "caller":
        with pytest.raises(asyncio.CancelledError, match="request cancelled before handoff"):
            await owner
    else:
        with pytest.raises(ClientDisconnect):
            await owner
    assert attach_decisions == [True, False]


@pytest.fixture
async def preview_leases(chat_db, monkeypatch):
    """Follow each checkout through real attachment and asynchronous return to the original pool."""
    from threading import Lock

    from tldw_Server_API.app.core.DB_Management.chacha import preview_pin

    pool = chat_db.backend.initialized_pool
    assert pool is not None
    acquire, checkin = preview_pin._PinLease.acquire, preview_pin._PinLease._checkin
    attach = preview_pin.attach_prepared_checkout
    lock = Lock()
    pending = {}
    attachments = []
    checked_in = []

    def snapshot():
        with lock:
            return tuple(pending.values())

    async def drain(since=0):
        results = [await anyio.to_thread.run_sync(done.wait, 4) for done in snapshot()[since:]]
        return all(results)

    def observe_preparation(lease, backend, owner_id):
        assert lease.pool is pool
        with lock:
            pending[lease] = Event()
        return acquire(lease, backend, owner_id)

    def observe_checkin(lease, conn, *, discard=False):
        checkin(lease, conn, discard=discard)
        with lock:
            checked_in.append((conn, discard))
            pending[lease].set()

    def observe_attachment(db, state, backend, conn, **kwargs):
        attachments.append(conn)
        return attach(db, state, backend, conn, **kwargs)

    monkeypatch.setattr(preview_pin._PinLease, "acquire", observe_preparation)
    monkeypatch.setattr(preview_pin._PinLease, "_checkin", observe_checkin)
    monkeypatch.setattr(preview_pin, "attach_prepared_checkout", observe_attachment)
    yield SimpleNamespace(snapshot=snapshot, drain=drain, attachments=attachments, checked_in=checked_in)
    assert await drain(), "A preview lease outlived its request and never checked in"
    assert len(checked_in) == len(snapshot())


@pytest.mark.asyncio
@pytest.mark.postgres
@pytest.mark.parametrize("chat_db", ["shared-postgres-2"], indirect=True)
@pytest.mark.parametrize("interrupt", ["disconnect", "caller"])
async def test_interruption_returns_a_prepared_postgres_pin_without_attachment(
    preview_leases, unmounted_preview_ingress, chat_db, preview_maintenance, monkeypatch, interrupt,
) -> None:
    import asyncio

    from tldw_Server_API.app.core.DB_Management.chacha import preview_pin

    pool = chat_db.backend.initialized_pool
    assert pool is not None
    published, resume, returned = Event(), Event(), Event()
    disconnect, frame_delivered = asyncio.Event(), asyncio.Event()
    acquire = preview_pin._PinLease.acquire
    checkin = pool.return_connection
    prepared = None
    ready_decisions = []

    def hold_published_lease(lease, backend, owner_id):
        nonlocal prepared
        acquire(lease, backend, owner_id)
        prepared = lease.connection
        assert prepared is not None and prepared.info.transaction_status.name == "IDLE"
        published.set()
        assert resume.wait(5)

    async def resume_ready_handoff(db, *, owner_id, can_attach):
        def observe_ready_decision():
            allowed = can_attach()
            if published.is_set():
                ready_decisions.append(allowed)
            return allowed

        # Let the real helper reach handoff despite pending child cancellation.
        with anyio.CancelScope(shield=True):
            return await preview_pin.prepare_workspace_preview_pin(
                db, owner_id=owner_id, can_attach=observe_ready_decision,
            )

    def observe_return(conn):
        checkin(conn)
        if conn is prepared:
            returned.set()

    make_request, invoke = unmounted_preview_ingress
    request = make_request(disconnect=disconnect)

    async def receive():
        message = await request.receive()
        if message["type"] == "http.disconnect":
            frame_delivered.set()
        return message

    monkeypatch.setattr(preview_pin._PinLease, "acquire", hold_published_lease)
    monkeypatch.setattr(pool, "return_connection", observe_return)
    monkeypatch.setattr(workspace_tool_preview, "prepare_workspace_preview_pin", resume_ready_handoff)

    task = asyncio.create_task(invoke(Request(request.scope, receive)))
    try:
        assert await anyio.to_thread.run_sync(published.wait, 2)
        if interrupt == "disconnect":
            disconnect.set()
            await asyncio.wait_for(frame_delivered.wait(), 1)
            error = ClientDisconnect
        else:
            task.cancel()
            error = asyncio.CancelledError
        resume.set()
        with pytest.raises(error):
            await asyncio.wait_for(task, 3)
    finally:
        resume.set()
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        if published.is_set():
            assert await anyio.to_thread.run_sync(returned.wait, 3)
    assert ready_decisions == [False]
    assert returned.is_set() and not preview_leases.attachments
    assert await preview_leases.drain()
    assert preview_leases.checked_in == [(prepared, False)]


@pytest.fixture
def paused_preview_pool(chat_db, monkeypatch):
    """Hold the first real checkout and checkin independently, including after request cancellation."""
    backend = chat_db.backend
    pool = backend.initialized_pool
    assert pool is not None
    borrow, checkin = pool.get_connection, pool.return_connection
    apply_scope = backend.apply_and_verify_scope
    trace = SimpleNamespace(
        pin_ready=Event(), allow_prepare=Event(), checkin_started=Event(), allow_checkin=Event(),
        pin_returned=Event(), checkouts=[], prepared_connection=None, pin_returns=[], verified_pins=[],
        tracking=True, checkin_resumed=False, checkin_thread=None,
    )
    request_thread = get_ident()

    def record_checkout(*, timeout=None):
        assert get_ident() != request_thread
        conn = borrow(timeout=timeout)
        trace.checkouts.append((timeout, conn.info.backend_pid))
        if len(trace.checkouts) == 1:
            trace.prepared_connection = conn
            trace.pin_ready.set()
            if not trace.allow_prepare.wait(6):
                checkin(conn)
                pytest.fail("Pin preparation never resumed")
        return conn

    def record_checkin(conn):
        if trace.tracking and conn is trace.prepared_connection:
            # The lease catches reset errors. Check the thread and wait result on the caller.
            trace.checkin_thread = get_ident()
            trace.pin_returns.append(conn)
            trace.checkin_started.set()
            trace.checkin_resumed = trace.allow_checkin.wait(6)
            checkin(conn)
            trace.pin_returned.set()
        else:
            checkin(conn)

    def observe_scope(conn, **kwargs):
        if conn is trace.prepared_connection:
            trace.verified_pins.append(conn)
        apply_scope(conn, **kwargs)

    monkeypatch.setattr(pool, "get_connection", record_checkout)
    monkeypatch.setattr(pool, "return_connection", record_checkin)
    monkeypatch.setattr(backend, "apply_and_verify_scope", observe_scope)
    try:
        yield trace
    finally:
        trace.allow_prepare.set()
        trace.allow_checkin.set()


@pytest.mark.asyncio
@pytest.mark.postgres
@pytest.mark.parametrize("chat_db", ["shared-postgres-2"], indirect=True)
@pytest.mark.parametrize("interruption", [
    "overlap", "cancel", "timeout", "pool-withdrawn", "pool-replaced", "pool-closed", "authority-changed",
    "withdraw-after-handoff",
])
async def test_unmounted_ingress_prepares_an_idle_pin_without_leaking_capacity(
    unmounted_preview_ingress, chat_db, preview_maintenance, monkeypatch, interruption, preview_leases, paused_preview_pool,
) -> None:
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.DB_Management import content_backend
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation

    make_request, invoke = unmounted_preview_ingress
    backend = chat_db.backend
    pool = backend.initialized_pool
    trace = paused_preview_pool
    checkouts = trace.checkouts

    def unexpected_attachment(*_args, **_kwargs):
        pytest.fail("A stale checkout used the replacement pool")

    def withdraw():
        assert content_backend.is_published_content_backend(backend)
        monkeypatch.setattr(content_backend, "_cached_backend", None)
        assert not content_backend.is_published_content_backend(backend)
        assert not pool.closed

    if interruption == "withdraw-after-handoff":
        hub_ready = McpHubRepo.workspace_preview_storage_ready

        async def withdraw_backend(repo, *, require_candidate: bool) -> bool:
            assert chat_db.ctx.idle_revision_backend(for_worker=True) is backend
            assert await hub_ready(repo, require_candidate=require_candidate)
            assert not pool.closed
            withdraw()
            return True

        monkeypatch.setattr(McpHubRepo, "workspace_preview_storage_ready", withdraw_backend)
    if interruption == "overlap":
        assert (await invoke(make_request(b"{"))).status_code == 422
        preview_maintenance["enabled"] = True
        assert (await invoke(make_request(None))).status_code == 503
        preview_maintenance["enabled"] = False
        assert checkouts == []
    request = make_request()
    with monkeypatch.context() as replacement:
        task = asyncio.create_task(invoke(request))
        try:
            if not await anyio.to_thread.run_sync(trace.pin_ready.wait, 3):
                status = (await task).status_code if task.done() else "pending"
                pytest.fail(f"Validated ingress never checked out a pin (response {status})")
            assert checkouts[0][0] == 1.0

            if interruption == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif interruption == "timeout":
                assert (await task).status_code == 503
            elif interruption == "pool-withdrawn":
                withdraw()
            elif interruption == "pool-replaced":
                replacement.setattr(backend, "_pool", SimpleNamespace(
                    get_connection=unexpected_attachment, return_connection=unexpected_attachment,
                ))
            elif interruption == "pool-closed":
                await anyio.to_thread.run_sync(pool.close_all)
            elif interruption == "authority-changed":
                request.state.auth.principal.user_id = 43

            if interruption in {"overlap", "cancel", "timeout"}:
                assert (await invoke(make_request())).status_code == 503
                assert len(checkouts) == 1

            trace.allow_prepare.set()
            if interruption not in {"cancel", "timeout"}:
                response = await task
                assert response.status_code == {"overlap": 200, "authority-changed": 403}.get(interruption, 503)
                if interruption == "overlap":
                    assert checkouts[1:] and all(timeout == 1.0 and pid != checkouts[0][1] for timeout, pid in checkouts[1:])

            assert await anyio.to_thread.run_sync(trace.checkin_started.wait, 3)
            if interruption in {"overlap", "cancel", "timeout"}:
                before = len(checkouts)
                assert (await invoke(make_request())).status_code == 503
                assert len(checkouts) == before
            if interruption != "overlap":
                assert len(checkouts) == 1
            if interruption in {"cancel", "timeout", "pool-closed"}:
                assert not trace.verified_pins
            if interruption == "withdraw-after-handoff":
                assert content_backend._cached_backend is None
        finally:
            trace.allow_prepare.set()
            trace.allow_checkin.set()
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if trace.pin_ready.is_set():
                assert await anyio.to_thread.run_sync(trace.pin_returned.wait, 4)
    assert trace.checkin_resumed, "Pin checkin timed out before the caller released it"
    assert trace.checkin_thread != get_ident(), "Preview pin checkin must not block the request loop"
    assert backend.initialized_pool is pool
    assert await preview_leases.drain()
    assert preview_leases.checked_in == [(trace.prepared_connection, False)]
    if interruption in {"overlap", "withdraw-after-handoff"}:
        assert preview_leases.attachments == [trace.prepared_connection]
    else:
        assert not preview_leases.attachments

    def check_both_slots():
        pin = pool.get_connection(timeout=1.0)
        try:
            spare = pool.get_connection(timeout=1.0)
            try:
                assert pin.info.backend_pid != spare.info.backend_pid
            finally:
                pool.return_connection(spare)
        finally:
            pool.return_connection(pin)

    trace.tracking = False
    if interruption == "pool-closed":
        assert trace.prepared_connection.closed
    else:
        await anyio.to_thread.run_sync(check_both_slots)
    assert trace.pin_returns == [trace.prepared_connection]

    if interruption == "overlap":
        with scoped_context(user_id=42), chacha_operation(independent=True):
            raw = (await anyio.to_thread.run_sync(chat_db.get_connection))._connection
            before = len(checkouts)
            with raw.transaction():
                raw.execute("SELECT 1")
                assert (await workspace_tool_preview.serve_workspace_tool_preview_ingress(make_request())).status_code == 503
                assert len(checkouts) == before and raw.info.transaction_status.name == "INTRANS"
            assert (await workspace_tool_preview.serve_workspace_tool_preview_ingress(make_request())).status_code == 200
            assert checkouts[before:] and all(pid != raw.info.backend_pid for _, pid in checkouts[before:])


@pytest.fixture
async def signed_preview_owner(initialized_workspace_preview, monkeypatch):
    """Use the isolated AuthNZ database for membership, identity and token revocation."""
    from datetime import datetime, timedelta, timezone
    from secrets import token_urlsafe

    from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as user_handling
    from tldw_Server_API.app.core.AuthNZ import jwt_service
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.repos import users_repo
    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
    from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings

    owner = int(OWNER)
    auth_pool = initialized_workspace_preview.pool
    jwt = jwt_service.JWTService(Settings(
        _env_file=None, AUTH_MODE="multi_user", DATABASE_URL="sqlite:///:memory:", JWT_ALGORITHM="HS256",
        JWT_SECRET_KEY=token_urlsafe(48),
    ))
    token = jwt.create_access_token(owner, "preview-owner", "user")
    auth_reads = []
    token_id = jwt.verify_token(token, token_type="access")["jti"]
    blacklist = AuthnzTokenBlacklistRepo(auth_pool)
    await blacklist.ensure_schema()

    async def local_pool():
        return auth_pool

    async def fetch_user(query, *params):
        assert query == "SELECT * FROM users WHERE id = ?" and params == (owner,)
        auth_reads.append("user")
        return await DatabasePool.fetchone(auth_pool, query, *params)

    async def revoked(bearer, jti):
        assert bearer == token and jti == token_id
        auth_reads.append("revocation")
        return await blacklist.get_active_expiry_for_jti(jti, datetime.now(timezone.utc)) is not None

    async def revoke():
        assert await blacklist.insert_blacklisted_token(
            jti=token_id, user_id=owner, token_type="access", expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            reason="logout", revoked_by=owner, ip_address=None,
        )

    async def denied(bearer, default):
        assert bearer == token
        assert await blacklist.get_reason_for_jti(token_id) == "logout"
        return default

    async def local_session_manager():
        return SimpleNamespace(is_token_blacklisted=revoked, revoked_token_exception=denied)

    monkeypatch.setattr(auth_pool, "fetchone", fetch_user)
    monkeypatch.setattr(users_repo, "get_db_pool", local_pool)
    monkeypatch.setattr(
        user_handling, "list_active_scope_memberships_for_user",
        AuthnzOrgsTeamsRepo(auth_pool).list_active_scope_memberships_for_user,
    )
    monkeypatch.setattr(user_handling, "get_session_manager", local_session_manager)
    monkeypatch.setattr(user_handling, "_enrich_user_with_rbac", lambda *_args, **_kwargs: (["user"], [], False))
    monkeypatch.setattr(jwt_service, "get_jwt_service", lambda: jwt)
    monkeypatch.setattr(user_handling, "get_jwt_service", lambda: jwt)
    settings = user_handling.get_settings()
    monkeypatch.setattr(settings, "AUTH_MODE", "multi_user")
    monkeypatch.setattr(settings, "USAGE_LOG_ENABLED", False)
    monkeypatch.setattr(settings, "ORG_RBAC_PROPAGATION_ENABLED", False)
    monkeypatch.delenv("RG_POLICY_PATH", raising=False)
    monkeypatch.setenv("RG_ENABLED", "1")
    monkeypatch.setenv("ROUTES_ENABLE", "workspaces")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")

    return SimpleNamespace(token=token, auth_reads=auth_reads, settings=settings, revoke=revoke)


@pytest.fixture
def preview_reads(chat_db, cancel_at, monkeypatch):
    """Observe PostgreSQL session state on the actual reader and coordinate interrupted checkouts."""
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_connection_state
    from tldw_Server_API.app.core.Workspaces import tool_policy_preview

    backend = chat_db.backend
    pool = backend.initialized_pool
    assert pool is not None and pool.config.pool_size == 2
    borrow, return_connection, discard_connection = pool.get_connection, pool.return_connection, pool.discard_connection
    execute = backend.execute
    borrows, reader_roles, pins = [], [], []
    paused, resume, reader_returned = Event(), Event(), Event()
    reader_discarded = Event()
    revision_workers = []
    first_revision_results = []
    state = SimpleNamespace(held_reader=None, checkout_attempts=0)
    reader_thread = None
    hub_ready = McpHubRepo.workspace_preview_storage_ready
    run_revision = tool_policy_preview.run_revision_in_worker

    def observe_borrow(*, timeout=None):
        state.checkout_attempts += 1
        conn = borrow(timeout=timeout)
        borrows.append((timeout, conn.info.backend_pid, conn.info.user))
        if cancel_at == "checkout" and not paused.is_set():
            paused.set()
            if not resume.wait(10):
                return_connection(conn)
                pytest.fail("Checkout never resumed")
        return conn

    def observe_return(conn):
        is_held_reader = conn is state.held_reader and not reader_returned.is_set()
        if is_held_reader:
            assert get_ident() == reader_thread, "Only the reader may return its checkout"
        return_connection(conn)
        if is_held_reader:
            reader_returned.set()

    def observe_discard(conn):
        if conn is state.held_reader:
            reader_discarded.set()
        discard_connection(conn)

    async def observe_revision(read, **kwargs):
        entered, finished = Event(), Event()
        first = not revision_workers
        revision_workers.append((entered, finished))

        def track_worker():
            entered.set()
            try:
                result = read()
                if first:
                    first_revision_results.append(result)
                return result
            finally:
                finished.set()

        return await run_revision(track_worker, **kwargs)

    async def observe_hub(repo, *, require_candidate):
        operation = current_connection_state(chat_db)
        pin = operation.conn
        assert operation.prepared_checkout and pin.info.transaction_status.name == "IDLE"
        pins.append(pin)
        return await hub_ready(repo, require_candidate=require_candidate)

    def observe_reader(query, *args, **kwargs):
        nonlocal reader_thread
        # The committed query supplies its bound parameters; transaction setup does not.
        if args and kwargs.get("connection") is not None:
            if cancel_at == "reader" and not paused.is_set():
                state.held_reader = kwargs["connection"]
                reader_thread = get_ident()
                paused.set()
                assert resume.wait(10)
            reader_roles.append(execute(
                "SELECT session_user::text AS login, current_user::text AS role, "
                "current_setting('transaction_read_only') AS read_only, "
                "current_setting('app.current_user_id') AS owner, "
                "(SELECT setting::int FROM pg_settings WHERE name = 'statement_timeout') AS timeout_ms",
                connection=kwargs["connection"],
            ).first)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(pool, "get_connection", observe_borrow)
    monkeypatch.setattr(pool, "return_connection", observe_return)
    monkeypatch.setattr(pool, "discard_connection", observe_discard)
    monkeypatch.setattr(McpHubRepo, "workspace_preview_storage_ready", observe_hub)
    monkeypatch.setattr(backend, "execute", observe_reader)
    if cancel_at is not None:
        monkeypatch.setattr(tool_policy_preview, "run_revision_in_worker", observe_revision)

    try:
        yield SimpleNamespace(
            state=state, paused=paused, resume=resume, reader_returned=reader_returned, reader_discarded=reader_discarded,
            revision_workers=revision_workers, first_revision_results=first_revision_results,
            borrows=borrows, reader_roles=reader_roles, pins=pins,
        )
    finally:
        resume.set()


@pytest.mark.asyncio
@pytest.mark.postgres
@pytest.mark.parametrize("chat_db", ["shared-postgres-nonowner-2"], indirect=True)
@pytest.mark.parametrize("initialized_workspace_preview", ["separate-postgres"], indirect=True)
@pytest.mark.parametrize(("cancel_at", "trigger"), [
    pytest.param(None, None, id="admission"),
    pytest.param("checkout", "task", id="cancel-checkout"),
    pytest.param("reader", "task", id="cancel-reader"),
    pytest.param("checkout", "disconnect", id="disconnect-checkout"),
    pytest.param("reader", "disconnect", id="disconnect-reader"),
])
async def test_signed_preview_prepares_pin_through_assembled_middleware(
    chat_db, migrated_runtime, initialized_preview_app_services, initialized_workspace_preview,
    preview_maintenance, ingress_fallback_lookups, cancel_at, trigger, signed_preview_owner, preview_leases, preview_reads,
) -> None:
    """Join the real ingress gates and the non-owner checkout without registering a route."""
    import asyncio

    from httpx import ASGITransport, AsyncClient

    from tldw_Server_API.app.api.v1.utils.exception_handlers import client_disconnect_handler
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
        current_operation_holds_connection,
        current_operation_is_open,
    )
    from tldw_Server_API.app.core.Resource_Governance.governor import MemoryResourceGovernor
    from tldw_Server_API.app.services.app_lifecycle import get_or_create_lifecycle_state
    from tldw_Server_API.tests.helpers.app_main_state import app_main_isolated, reload_app_main

    owner = int(OWNER)
    token, auth_reads, settings = signed_preview_owner.token, signed_preview_owner.auth_reads, signed_preview_owner.settings
    reads = preview_reads
    borrows, reader_roles, pins = reads.borrows, reads.reader_roles, reads.pins
    adapter_cancelled = Event()
    disconnect = asyncio.Event()
    path = "/api/v1/__verification__"
    loader = SimpleNamespace(
        get_snapshot=lambda: SimpleNamespace(route_map={"by_path": {path: "probe"}}, tenant={}, policies={}),
        get_policy=lambda _: {"requests": {"rpm": 60, "burst": 60}, "scopes": ["user", "ip"]},
    )
    arrivals = []

    async def terminal(scope, receive, send):
        request = Request(scope, receive)
        assert current_operation_is_open() and not current_operation_holds_connection(chat_db)
        assert request.state.rg_policy_id == "probe"
        is_cancellation_target = cancel_at is not None and not arrivals
        arrivals.append(request.state.rg_ingress_entity)
        try:
            response = await workspace_tool_preview.serve_workspace_tool_preview_ingress(request)
        except asyncio.CancelledError:
            if is_cancellation_target:
                adapter_cancelled.set()
            raise
        except ClientDisconnect as exc:
            assert trigger == "disconnect" and is_cancellation_target
            response = await client_disconnect_handler(request, exc)
        await response(scope, receive, send)

    with app_main_isolated():
        assembled = reload_app_main().app
        assert not getattr(assembled.state, "_tldw_bearer_only_ingress_path", None)
        probe = Starlette(middleware=assembled.user_middleware)
        probe.router.default = terminal
        probe.state.services = initialized_preview_app_services
        probe.state._tldw_bearer_only_ingress_path = path
        probe.state.rg_policy_loader = loader
        probe.state.rg_governor = MemoryResourceGovernor(policy_loader=loader)
        lifecycle = get_or_create_lifecycle_state(probe)
        headers = {"authorization": f"Bearer {token}"}
        body = {"conversation_id": "saved-chat", "candidate_profile_id": initialized_workspace_preview.profile}
        async with AsyncClient(transport=ASGITransport(app=probe), base_url="http://127.0.0.1") as client:
            async def post(request_headers):
                before = len(preview_leases.snapshot())
                try:
                    return await client.post(path, headers=request_headers, json=body)
                finally:
                    assert await preview_leases.drain(before)

            async def overlap():
                reached, started = (len(arrivals), len(auth_reads)), time.monotonic()
                try:
                    async with asyncio.timeout(2):  # Shorter than the first request's preparation/read wait.
                        return await client.post(path, headers=headers, json=body)
                except TimeoutError:  # Happened once in CI (TASK-16558): say how far the request got.
                    auth = initialized_preview_app_services.db_pool.pool
                    pytest.fail(
                        f"Overlap got no answer in {time.monotonic() - started:.2f}s: arrivals {arrivals[reached[0]:]}, "
                        f"auth reads {auth_reads[reached[1]:]}, auth pool {auth.get_idle_size()} idle of {auth.get_size()}"
                    )

            async def post_with_disconnect():
                async def disconnectable_probe(scope, receive, send):
                    body_done = False

                    async def receive_or_disconnect():
                        nonlocal body_done
                        if body_done:
                            await disconnect.wait()
                            return {"type": "http.disconnect"}
                        message = await receive()
                        body_done = message["type"] == "http.request" and not message.get("more_body", False)
                        return message

                    await probe(scope, receive_or_disconnect, send)

                async with AsyncClient(transport=ASGITransport(app=disconnectable_probe), base_url="http://127.0.0.1") as wire:
                    return await wire.post(path, headers=headers, json=body)

            if cancel_at is None:
                lifecycle.draining = True
                response = await post(headers)
                assert response.status_code == 503 and response.json()["reason"] == "shutdown_in_progress"
                lifecycle.draining = False
                probe.state.rg_policy_loader = None
                assert (await post(headers)).status_code == 503
                assert not arrivals and not auth_reads and not borrows
                probe.state.rg_policy_loader = loader

                cookie = f"{settings.SINGLE_USER_SESSION_COOKIE_NAME}=ignored"
                key_response = await post({"x-api-key": "ignored", "cookie": cookie})
                assert key_response.status_code == 401
                assert not auth_reads and not borrows
                preview_maintenance["enabled"] = True
                assert (await post(headers)).status_code == 503
                assert auth_reads == ["revocation", "user"] and not borrows
                preview_maintenance["enabled"] = False
            else:
                pending = asyncio.create_task(
                    post_with_disconnect() if trigger == "disconnect" else client.post(path, headers=headers, json=body),
                )
                try:
                    assert await anyio.to_thread.run_sync(reads.paused.wait, 4)
                    (original_cleanup,) = preview_leases.snapshot()
                    expected_borrows = 1 if cancel_at == "checkout" else 2
                    assert len(borrows) == expected_borrows
                    if cancel_at == "reader":
                        assert (await overlap()).status_code == 503
                        assert reads.state.checkout_attempts == expected_borrows and not reads.reader_returned.is_set()
                    assert not pending.done()
                    if trigger == "disconnect":
                        disconnect.set()
                        finished, _ = await asyncio.wait({pending}, timeout=2)
                        assert finished, "Adapter did not stop on http.disconnect"
                        response = await pending
                        assert response.status_code == 499
                        assert response.json()["error"]["code"] == "client_disconnected"
                    else:
                        pending.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await pending
                        assert adapter_cancelled.is_set()
                    if cancel_at == "checkout":
                        assert not pins and not original_cleanup.is_set()
                        # Cancellation cannot make the still-borrowed slot available.
                        assert (await overlap()).status_code == 503
                        assert reads.state.checkout_attempts == expected_borrows and not pins
                    else:
                        # The abandoned read must keep its own checkout, not the request's pin.
                        assert await anyio.to_thread.run_sync(original_cleanup.wait, 4)
                        assert not reads.reader_returned.is_set() and not reads.reader_discarded.is_set()
                        reader = reads.state.held_reader
                        assert reader is not None and reader is not pins[0] and not reader.closed
                        assert reader.info.transaction_status.name == "INTRANS"
                finally:
                    reads.resume.set()
                    if not pending.done():
                        pending.cancel()
                    try:
                        with suppress(asyncio.CancelledError):
                            await pending
                    finally:
                        pins_clean = await preview_leases.drain()
                        # A worker entering after adapter exit sees abandonment before borrowing.
                        readers_clean = [
                            await anyio.to_thread.run_sync(finished.wait, 4)
                            for entered, finished in reads.revision_workers if entered.is_set()
                        ]
                        assert pins_clean and all(readers_clean)
                        assert reads.state.held_reader is None or (
                            reads.first_revision_results == [True] and reads.reader_returned.is_set() and not reads.reader_discarded.is_set()
                        )
                assert len(pins) == (0 if cancel_at == "checkout" else 1)

            role = migrated_runtime.role
            prior_pins = len(pins)
            for attempt in range(2 if cancel_at is None else 1):
                borrows.clear()
                reader_roles.clear()
                response = await post(headers)
                assert response.status_code == 200, response.text
                assert response.headers["cache-control"] == "no-store"
                assert response.json() == {"tools": [{
                    "name": "media.search", "disposition": "conditional", "max_calls_per_turn": 2,
                    "requires_confirmation": True,
                }]}
                assert len(pins) == prior_pins + attempt + 1
                (pin_checkout, *readers) = borrows
                pid = pins[-1].info.backend_pid
                assert pin_checkout == (1.0, pid, role)
                assert readers and all(t == 1.0 and reader_pid != pid and login == role for t, reader_pid, login in readers)
                assert reader_roles == [
                    {"login": role, "role": role, "read_only": "on", "owner": OWNER, "timeout_ms": 1000},
                ] * len(readers)
            expected_arrivals = (["ip:127.0.0.1"] if cancel_at is None else []) + [f"user:{owner}"] * 3
            assert arrivals == expected_arrivals
            assert preview_leases.attachments == pins
            assert auth_reads == ["revocation", "user"] * 3
            if cancel_at is None:
                before = reads.state.checkout_attempts
                await signed_preview_owner.revoke()
                rejected = await post(headers)
                assert rejected.status_code == 401
                assert rejected.json() == {"error": "preview_authentication_required"}
                # Ingress identifies the signed subject before the adapter checks revocation.
                assert arrivals == [*expected_arrivals, f"user:{owner}"]
                assert reads.state.checkout_attempts == before
                assert auth_reads == ["revocation", "user"] * 3 + ["revocation"]
        assert not probe.routes and not ingress_fallback_lookups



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
