"""External discovery inventory uses the same nullable scope filters on both databases."""

import secrets
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def external_repo(request, tmp_path, monkeypatch):
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        config = backend.config
        backend.get_pool().close_all()
        url = (
            f"postgresql://{config.pg_user}:{config.pg_password}@{config.pg_host}:{config.pg_port}/{config.pg_database}"
        )
        monkeypatch.setenv("TLDW_USER_DB_BACKEND", "postgres")
    else:
        url = f"sqlite:///{tmp_path / 'users.db'}"
        monkeypatch.setenv("TLDW_USER_DB_BACKEND", "sqlite")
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
        if request.param == "sqlite":
            ensure_authnz_tables(tmp_path / "users.db")
        repo = McpHubRepo(pool)
        await repo.ensure_tables()
        yield repo
    finally:
        await pool.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("populated", [False, True])
async def test_external_server_nullable_filters_preserve_inventory_and_order(external_repo, populated):
    repo = external_repo
    if populated:
        for server_id, name, scope, owner in (
            ("d", "D", "org", 7),
            ("c", "C", "user", 8),
            ("b2", "B", "user", 7),
            ("a", "A", "global", None),
            ("b1", "B", "user", 7),
        ):
            await repo.upsert_external_server(
                server_id=server_id,
                name=name,
                transport="stdio",
                config_json='{"cmd":"npx"}',
                owner_scope_type=scope,
                owner_scope_id=owner,
                enabled=False,
                actor_id=None,
            )
    for filters, expected in (
        ({}, ["a", "b1", "b2", "c", "d"]),
        ({"owner_scope_type": "global", "owner_scope_id": None}, ["a"]),
        ({"owner_scope_type": "user"}, ["b1", "b2", "c"]),
        ({"owner_scope_type": "user", "owner_scope_id": 7}, ["b1", "b2"]),
        ({"owner_scope_id": 7}, ["b1", "b2", "d"]),
        ({"owner_scope_type": "org", "owner_scope_id": 7}, ["d"]),
        ({"owner_scope_type": "user", "owner_scope_id": 99}, []),
    ):
        rows = await repo.list_external_servers(**filters)
        assert [row["id"] for row in rows] == (expected if populated else [])  # nosec B101 -- real DB filters and name/id order must preserve exact owner inventory.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,filters",
    [
        (method, filters)
        for method in ("list_workspace_set_objects", "list_shared_workspace_entries")
        for filters in ({}, {"owner_scope_type": "user", "owner_scope_id": 7})
    ]
    + [("list_shared_workspace_entries", {"workspace_id": "rowan"})],
)
async def test_governance_audit_inventory_nullable_filters(external_repo, method, filters):
    assert await getattr(external_repo, method)(**filters) == []  # nosec B101 -- actual remaining audit inventory queries must work with null and non-null scope filters.


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["update", "delete"])
@pytest.mark.parametrize("exists", [False, True])
async def test_external_server_mutation_acknowledges_actual_persistence(external_repo, operation, exists):
    repo = external_repo
    if exists:
        await repo.upsert_external_server(
            server_id="lifecycle",
            name="Before",
            transport="stdio",
            config_json='{"cmd":"npx"}',
            owner_scope_type="global",
            owner_scope_id=None,
            enabled=True,
            actor_id=None,
        )
    if operation == "update":
        result = await repo.update_external_server(
            "lifecycle",
            name="After",
            transport="stdio",
            config_json='{"cmd":"npx"}',
            owner_scope_type="global",
            owner_scope_id=None,
            enabled=False,
            actor_id=None,
        )
        stored = await repo.get_external_server("lifecycle")
        assert (stored["name"], stored["enabled"]) == ("After", False) if exists else stored is None  # nosec B101 -- first establish actual persisted update/no-create behavior.
        assert result == stored  # nosec B101 -- a committed PostgreSQL update must not be reported as missing.
    else:
        result = await repo.delete_external_server("lifecycle")
        assert await repo.get_external_server("lifecycle") is None  # nosec B101 -- deletion/no-op both leave no server.
        assert result is exists  # nosec B101 -- affected-row acknowledgement must distinguish existing versus missing.


@pytest.mark.parametrize(
    "result,expected",
    [
        ("UPDATE 1", True),
        ("update 2", True),
        ("DELETE 1", True),
        ("INSERT 0 1", True),
        ("UPDATE 0", False),
        ("DELETE 0", False),
        ("INSERT 0 0", False),
        ("UPDATE broken", False),
        ("UPDATE extra 1", False),
        ("INSERT broken 1", False),
        ("SELECT 1", False),
        ("", False),
        (None, False),
        (SimpleNamespace(rowcount=1), True),
        (SimpleNamespace(rowcount=0), False),
        (SimpleNamespace(rowcount=-1), False),
    ],
)
def test_mcp_command_result_requires_positive_actual_row_count(result, expected):
    assert McpHubRepo._command_touched_rows(result) is expected  # nosec B101 -- zero/malformed DB command tags cannot authorize a successful mutation.


@pytest.mark.asyncio
async def test_mcp_trust_policy_stale_write_has_no_success_acknowledgement(external_repo):
    repo = external_repo
    first = await repo.upsert_governance_pack_trust_policy(policy_document={"revision": 1}, actor_id=None)
    await repo.upsert_governance_pack_trust_policy(
        policy_document={"revision": 2},
        actor_id=None,
        expected_policy_document_json=first["policy_document_json_raw"],
    )
    stale = await repo.upsert_governance_pack_trust_policy(
        policy_document={"revision": 3},
        actor_id=None,
        expected_policy_document_json=first["policy_document_json_raw"],
    )
    current = await repo.get_governance_pack_trust_policy()
    assert current["policy_document"] == {"revision": 2}  # nosec B101 -- the competing committed policy must remain authoritative.
    assert stale is None  # nosec B101 -- PostgreSQL INSERT0 0 is a conflict, never a successful stale save.


@pytest.mark.asyncio
async def test_mcp_empty_workspace_rebind_is_not_reported_as_changed(external_repo):
    changed = await external_repo.rebind_policy_assignment_workspaces(old_assignment_id=998, new_assignment_id=999)
    assert changed is False  # nosec B101 -- both backends must reject a success acknowledgement for zero affected workspaces.

_SLOT_KIND = "bearer_token"


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["profile", "assignment"])
async def test_binding_put_replaces_only_the_selected_slot(external_repo, target: str) -> None:
    """Exercise the real Hub repository for both target types and slot variants."""
    repo = external_repo
    await _binding_server(repo)
    await repo.create_external_server_credential_slot(
        server_id="docs",
        slot_name="read",
        display_name="Read",
        secret_kind=_SLOT_KIND,
        privilege_class="read",
        is_required=True,
        actor_id=1,
    )
    key = {"binding_target_type": target, "binding_target_id": "11"}
    original = {
        **key,
        "external_server_id": "docs",
        "credential_ref": "server",
        "binding_mode": "grant",
        "usage_rules": {"tools": ["find"]},
        "actor_id": 1,
    }
    first = await repo.upsert_credential_binding(**original)
    replay = await repo.upsert_credential_binding(**original)
    assert replay["id"] == first["id"]
    slot = await repo.upsert_credential_binding(**{**original, "slot_name": "Read", "credential_ref": "slot"})
    changed = await repo.upsert_credential_binding(
        **{**original, "credential_ref": "managed_secret_ref:42", "usage_rules": {"limit": 2}, "actor_id": 2}
    )
    assert changed["id"] == first["id"]
    assert changed["managed_secret_ref_id"] == 42
    assert changed["usage_rules"] == {"limit": 2}
    assert changed["created_at"] == first["created_at"]
    assert (changed["created_by"], changed["updated_by"]) == (1, 2)
    if target == "assignment":
        changed = await repo.upsert_credential_binding(
            **{**original, "credential_ref": "", "binding_mode": "disable", "actor_id": 3}
        )
        assert (changed["binding_mode"], changed["credential_ref"], changed["updated_by"]) == ("disable", "server", 3)
        assert changed["managed_secret_ref_id"] is None
    replacement = await repo.upsert_credential_binding(
        **{**original, "slot_name": "read", "credential_ref": "managed_secret_ref:9", "actor_id": 4}
    )
    assert replacement["id"] == slot["id"]
    assert replacement["managed_secret_ref_id"] == 9
    assert replacement["created_by"] == 1
    with pytest.raises(ValueError, match="already exists"):
        await repo.create_credential_binding(**original)
    assert await repo.list_credential_bindings(**key) == [changed, replacement]


async def _binding_server(repo: McpHubRepo) -> None:
    """Install a managed server without contacting any remote provider."""
    await repo.upsert_external_server(
        server_id="docs",
        name="Docs",
        transport="stdio",
        config_json="{}",
        owner_scope_type="global",
        owner_scope_id=None,
        enabled=False,
        actor_id=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("create_only", [False, True])
async def test_binding_writers_compete_on_the_composite_key(external_repo, monkeypatch, create_only: bool) -> None:
    """Synchronize writers after server resolution so both pass any preflight lookup."""
    import asyncio

    repo = external_repo
    await _binding_server(repo)
    get_server = repo.get_external_server
    barrier = asyncio.Barrier(2)

    async def resolve_together(server_id: str) -> dict | None:
        server = await get_server(server_id)
        await asyncio.wait_for(barrier.wait(), timeout=10)
        return server

    monkeypatch.setattr(repo, "get_external_server", resolve_together)
    key = {"binding_target_type": "profile", "binding_target_id": "11"}
    write = repo.create_credential_binding if create_only else repo.upsert_credential_binding
    results = await asyncio.gather(
        *(
            write(
                **key,
                external_server_id="docs",
                credential_ref=f"managed_secret_ref:{actor}",
                binding_mode="grant",
                usage_rules={"actor": actor},
                actor_id=actor,
            )
            for actor in (1, 2)
        ),
        return_exceptions=True,
    )
    [stored] = await repo.list_credential_bindings(**key)
    if create_only:
        [error] = [value for value in results if isinstance(value, Exception)]
        assert isinstance(error, ValueError) and "already exists" in str(error)
        assert stored["created_by"] == stored["updated_by"]
    else:
        assert stored["created_by"] != stored["updated_by"]
    for actor, row in enumerate(results, 1):
        if create_only and isinstance(row, ValueError):
            continue
        assert isinstance(row, dict), row
        assert row["id"] == stored["id"]
        assert row["created_by"] == stored["created_by"]
        assert row["updated_by"] == row["managed_secret_ref_id"] == row["usage_rules"]["actor"] == actor
    assert stored == results[stored["updated_by"] - 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["profile", "assignment"])
@pytest.mark.parametrize("slot_name", [None, _SLOT_KIND], ids=["server", "named-slot"])
async def test_binding_put_routes_preserve_identity_and_replace_credentials(
    external_repo: McpHubRepo, monkeypatch: pytest.MonkeyPatch, target: str, slot_name: str | None
) -> None:
    """Replay and replace each public PUT using real Hub targets and a scoped managed reference."""
    from unittest.mock import AsyncMock

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from tldw_Server_API.app.api.v1.endpoints import mcp_hub_management as routes
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.repos.managed_secret_refs_repo import ManagedSecretRefsRepo
    from tldw_Server_API.app.services.mcp_hub_service import McpHubService

    repo = external_repo
    scope = {"owner_scope_type": "user", "owner_scope_id": 11}
    await _binding_server(repo)
    await repo.create_external_server_credential_slot(
        server_id="docs",
        slot_name=_SLOT_KIND,
        display_name="Read",
        secret_kind=_SLOT_KIND,
        privilege_class="read",
        is_required=True,
        actor_id=11,
    )
    if target == "profile":
        record = await repo.create_permission_profile(
            **scope,
            name="Docs",
            mode="custom",
            policy_document={},
            actor_id=11,
        )
        resource = "permission-profiles"
    else:
        record = await repo.create_policy_assignment(
            **scope,
            target_type="default",
            target_id=None,
            profile_id=None,
            inline_policy_document={},
            approval_policy_id=None,
            actor_id=11,
        )
        resource = "policy-assignments"
    refs = ManagedSecretRefsRepo(repo.db_pool)
    await refs.ensure_tables()
    await refs.ensure_backend_registration(name="local_encrypted", display_name="Local encrypted")
    ref = await refs.upsert_ref(
        **scope,
        backend_name="local_encrypted",
        provider_key="docs",
        backend_ref=None,
        metadata={},
    )
    collection = f"{resource}/{record['id']}/credential-bindings"
    path = f"{collection}/docs" + (f"/{slot_name}" if slot_name else "")
    implicit_ref = "slot" if slot_name else "server"
    principal = AuthPrincipal(kind="user", user_id=11, roles=["admin"])
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    service = McpHubService(repo)
    app.dependency_overrides[routes.get_mcp_hub_service] = lambda: service
    app.dependency_overrides[routes.get_auth_principal] = lambda: principal
    monkeypatch.setattr("tldw_Server_API.app.services.mcp_hub_service.emit_mcp_hub_audit", AsyncMock())

    async with AsyncClient(transport=ASGITransport(app), base_url="http://test/api/v1/mcp/hub/") as client:

        async def put(payload: dict) -> dict:
            response = await client.put(path, json=payload)
            assert response.status_code == 200, response.text
            return response.json()

        original = await put({})
        replay = await put({})
        assert (original["binding_target_type"], original["binding_target_id"], original["slot_name"]) == (
            target,
            str(record["id"]),
            slot_name,
        )
        assert (original["credential_ref"], original["binding_mode"], original["usage_rules"]) == (
            implicit_ref,
            "grant",
            {},
        )
        assert replay["id"] == original["id"]
        principal = principal.model_copy(update={"user_id": 22})
        updated = await put({"managed_secret_ref_id": ref["id"]})
        assert (updated["id"], updated["created_at"], updated["created_by"], updated["updated_by"]) == (
            original["id"],
            original["created_at"],
            11,
            22,
        )
        assert (updated["credential_ref"], updated["managed_secret_ref_id"]) == (
            f"managed_secret_ref:{ref['id']}",
            ref["id"],
        )
        if target == "assignment":
            updated = await put({"binding_mode": "disable"})
            assert (
                updated["id"],
                updated["binding_mode"],
                updated["managed_secret_ref_id"],
                updated["credential_ref"],
            ) == (
                original["id"],
                "disable",
                None,
                implicit_ref,
            )
        # A caller who can configure servers still needs a matching credential grant.
        principal = AuthPrincipal(kind="user", user_id=33, permissions=["system.configure"])
        assert (await client.put(path, json={})).status_code == 403
        listing = await client.get(collection)
        assert listing.status_code == 200
        assert listing.json() == [updated]
