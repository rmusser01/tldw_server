"""Consent and live owner authority for workspace source vector indexing."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from dataclasses import replace
from pathlib import Path
from stat import S_ISDIR
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import Request

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling, auth_principal_resolver
from tldw_Server_API.app.core.AuthNZ.org_rbac import ScopedPermissionsResult
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProof, VectorSpace
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.DB_Management.UserDatabase_v2 import UserDatabase
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.workspace_vector_contract import matches_deployment, validate_vector_payload

# Import this here: a first import while a test fakes vector_deployment_id keeps the fake for the whole run.
from tldw_Server_API.app.core.Workspaces import vector_execution as run
from tldw_Server_API.app.core.Workspaces import vector_policy as policy
from tldw_Server_API.tests.Jobs.conftest import jobs_pg_dsn  # noqa: F401 -- pytest discovers the imported fixture in this module
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import (
    DEPLOYMENT,
    acquire,
    admit,
)
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import storage as storage

USE_SHARED_JOBS_POSTGRES = True
pytest_plugins = [
    "tldw_Server_API.tests._plugins.authnz_isolated_fixtures",
    "tldw_Server_API.tests.Jobs.workspace_vector_helpers",
]
INDEX = "workspaces.sources.index"


def _single_user_principal(credential_kind: str) -> AuthPrincipal:
    """Build the same user-kind principal as the API-key and browser-session paths."""
    return auth_principal_resolver._build_principal_from_user(
        User_DB_Handling.get_single_user_instance(),
        kind="user", subject="single_user", token_type=credential_kind, request=Request({"type": "http"}),
    )


@pytest.mark.asyncio
async def test_admin_without_explicit_grant_cannot_resolve_offer() -> None:
    """Reject a missing request grant before touching any source or provider."""
    principal = AuthPrincipal(kind="user", user_id=401, is_admin=True)
    with pytest.raises(PermissionError, match="vector_permission_denied"):
        await policy.resolve_vector_offer(principal, "ws", "source")


@pytest.fixture
def source(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vector_manager: JobManager
) -> Iterator[SimpleNamespace]:
    """Use real owner, workspace, Media and Jobs stores. Substitute only the service boundaries."""
    settings = get_settings()
    monkeypatch.setattr(settings, "AUTH_MODE", "single_user")
    monkeypatch.setattr(settings, "SINGLE_USER_FIXED_ID", 401)
    monkeypatch.setattr(settings, "SINGLE_USER_DEFAULT_PERMISSIONS", [INDEX])
    monkeypatch.setattr(policy, "JobManager", lambda: vector_manager)
    monkeypatch.setattr(policy, "vector_deployment_id", lambda: DEPLOYMENT)
    monkeypatch.setattr(User_DB_Handling, "_single_user_instance", None)
    principal = _single_user_principal("api_key")
    route = SimpleNamespace(
        space=VectorSpace("test", "model", 2, "f" * 64),
        revision="opaque-route",
        max_batch_chunks=1, max_batch_bytes=512, timeout_seconds=4.0, validate_text=Mock(),
    )
    resolve = AsyncMock(return_value=route)
    preflight = Mock(return_value=None)
    monkeypatch.setattr(policy, "resolve_approved_route", resolve)
    monkeypatch.setattr(policy, "preflight_vectors", preflight)
    backend = request.getfixturevalue("pg_restricted_backend") if vector_manager.backend == "postgres" else None
    with scoped_context(user_id=401):
        db = CharactersRAGDB(db_path=str(tmp_path / "workspace.db"), client_id="401", owner_user_id="401")
        media = MediaDatabase(str(tmp_path / "media.db"), client_id="401", backend=backend)
        try:
            mid, _, _ = media.add_media_with_keywords(
                title="Document", media_type="document", content="first last", owner_user_id=401, chunks=[],
            )
            media.process_unvectorized_chunks(mid, [
                {"chunk_text": "first", "chunk_index": 0}, {"chunk_text": "last", "chunk_index": 1},
            ])
            db.workspace_store.upsert_workspace("ws", "Workspace")
            db.workspace_store.add_workspace_source("ws", {"id": "s", "media_id": mid, "selected": False})
            monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_owner", AsyncMock(return_value=db))
            monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda owner: nullcontext(media))
            yield SimpleNamespace(
                principal=principal, jobs=vector_manager, media=media, workspace=db.workspace_store,
                route=route, resolve=resolve, preflight=preflight, settings=settings,
            )
        finally:
            media.close_connection()
            db.close_connection()


@pytest.fixture
def account(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Model live AuthNZ reads independently of the authenticated request claims."""
    # Only policy reads this test account; Jobs has its own blocked-owner cache.
    monkeypatch.setattr(policy, "get_settings", lambda: SimpleNamespace(AUTH_MODE="multi_user"))
    db = Mock(spec=UserDatabase)
    db.get_user.return_value = {"id": 401, "is_active": True, "roles": ["admin", "user"]}
    db.is_account_locked.return_value = False
    db.get_user_permissions.return_value = [INDEX]
    db.get_active_permission_overrides.return_value = {}
    monkeypatch.setattr(policy, "get_configured_user_database", Mock(return_value=db))
    monkeypatch.setattr(policy, "list_active_scope_memberships_for_user", AsyncMock(return_value=[]))
    scoped = AsyncMock(return_value=ScopedPermissionsResult([], None, None))
    monkeypatch.setattr(policy, "resolve_scoped_permissions", scoped)
    return db


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["inactive", "security_locked", "temporarily_locked", "missing"])
async def test_blocked_account_cannot_index(account: Mock, state: str) -> None:
    """An existing grant cannot override the current account state."""
    if state == "inactive":
        account.get_user.return_value["is_active"] = False
    elif state == "security_locked":
        account.get_user.return_value["security_locked_at"] = "unreadable"
    elif state == "temporarily_locked":
        account.is_account_locked.return_value = True
    else:
        account.get_user.return_value = None
    with pytest.raises(PermissionError, match="^vector_permission_denied$"):
        await policy._live_owner(401)


@pytest.mark.asyncio
async def test_override_failure_blocks_role_grant(account: Mock) -> None:
    """Never treat a failed direct denial read as permission to proceed."""
    account.get_active_permission_overrides.side_effect = RuntimeError("private details")
    with pytest.raises(RuntimeError, match="^vector_policy_unavailable$"):
        await policy._live_owner(401)


@pytest.mark.asyncio
async def test_live_multi_user_grant_and_revocation(
    source: SimpleNamespace, account: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject stale request grants and recheck role and scoped grants before dispatch."""
    principal = AuthPrincipal(kind="user", user_id=401, permissions=[INDEX], is_admin=True)
    offer = await policy.resolve_vector_offer(principal, "ws", "s")
    live = source.resolve.await_args.args[0]
    assert not live.is_admin and live.roles == ["user"]
    payload = offer.payload(11)
    assert admit(source.jobs, **payload).kind == "created"
    attempt = acquire(source.jobs)
    account.get_user_permissions.return_value = []
    with pytest.raises(PermissionError):
        await policy.resolve_vector_offer(principal, "ws", "s")
    with pytest.raises(PermissionError):
        await policy.validate_vector_attempt(attempt, offer.snapshot, payload=payload)
    monkeypatch.setattr(policy, "resolve_scoped_permissions", AsyncMock(
        return_value=ScopedPermissionsResult([INDEX], None, None),
    ))
    account.get_active_permission_overrides.return_value = {INDEX: False}
    with pytest.raises(PermissionError):
        await policy.load_vector_snapshot(payload)
    source.resolve.assert_awaited_once()
    account.get_active_permission_overrides.return_value = {}
    assert await policy.load_vector_snapshot(payload) == offer.snapshot
    source.preflight.side_effect = lambda *_: account.get_user.return_value.update(is_active=False)
    with pytest.raises(PermissionError):
        await policy.validate_vector_attempt(attempt, offer.snapshot, payload=payload)


@pytest.mark.asyncio
async def test_revoke_while_waiting_for_prepared_storage_stops_transport(
    source: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grant can disappear during the final guarded generation read after quota."""
    from tldw_Server_API.app.core.Workspaces import vector_publication as publication

    journal = publication.journal
    storage = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(publication, "_storage", lambda: storage)
    monkeypatch.setattr(publication, "resolve_vector_space", lambda *_: source.route.space)
    monkeypatch.setattr(policy, "preflight_vectors", publication.preflight_vectors)
    monkeypatch.setattr(run, "vector_deployment_id", policy.vector_deployment_id)
    source.route.timeout_seconds = 60
    offer = await policy.resolve_vector_offer(source.principal, "ws", "s")
    monkeypatch.setattr(journal, "locked_projection", lambda *_: nullcontext((source.media, lambda: offer.snapshot)))
    payload = offer.payload(journal.reserve_media_generation("401", storage))
    assert admit(source.jobs, **payload).kind == "created"
    attempt = acquire(source.jobs)
    prepared_target = journal.prepared_target
    transport = Mock()

    def revoke_during_read(*args, **kwargs):
        source.settings.SINGLE_USER_DEFAULT_PERMISSIONS = []
        return prepared_target(*args, **kwargs)

    async def after_quota(route, texts, *, before_send):
        monkeypatch.setattr(journal, "prepared_target", revoke_during_read)
        await before_send()
        transport()
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(run, "embed_approved_batch", after_quota)
    assert await run.execute_vector_attempt(attempt, manager=source.jobs) is None
    transport.assert_not_called()
    assert source.jobs.get_job(attempt.job_id)["error_code"] == "workspace_vector_permission_denied"


@pytest.mark.asyncio
async def test_retry_rechecks_consent_on_each_batch(source: SimpleNamespace) -> None:
    """An attempt must use its admitted predecessor and always recheck live authority."""
    with scoped_context(user_id=401, is_admin=True):
        first = await policy.resolve_vector_offer(source.principal, "ws", "s")
        scope = get_scope()
        assert scope is not None and scope.is_admin
    assert not source.resolve.await_args.args[0].is_admin
    assert source.route.validate_text.call_count == 2
    payload = first.payload(11)
    assert payload == validate_vector_payload(payload)
    assert "first" not in str(payload) and "opaque-route" not in str(payload)
    job = admit(source.jobs, **payload).job
    assert job is not None
    assert source.jobs.cancel_job(job["id"])
    session = _single_user_principal("single_user_session")
    retry = await policy.resolve_vector_offer(session, "ws", "s")
    payload = retry.payload(12)
    assert (payload["action"], payload["predecessor_uuid"]) == ("retry", job["uuid"])
    assert first.offer_revision != retry.offer_revision
    assert admit(source.jobs, **payload).kind == "created"
    attempt = acquire(source.jobs)
    snapshot = await policy.load_vector_snapshot(payload)

    async def validate() -> policy.ApprovedRoute:
        return await policy.validate_vector_attempt(attempt, snapshot, payload=payload)

    assert await validate() is source.route
    with scoped_context(user_id=402), pytest.raises(PermissionError):
        await validate()
    with pytest.raises(ValueError, match="vector_refresh_required"):
        await policy.validate_vector_attempt(attempt, replace(snapshot, chunks=snapshot.chunks[:1]), payload=payload)
    source.resolve.return_value = SimpleNamespace(**vars(source.route))
    source.resolve.return_value.revision = "same-label-changed-destination"
    with pytest.raises(ValueError, match="vector_refresh_required"):
        await validate()
    source.resolve.return_value = source.route
    source.settings.SINGLE_USER_DEFAULT_PERMISSIONS = []
    with pytest.raises(PermissionError):
        await validate()
    source.settings.SINGLE_USER_DEFAULT_PERMISSIONS = [INDEX]
    source.preflight.side_effect = lambda *_: source.workspace.delete_workspace_source("ws", "s")
    with pytest.raises(LookupError):
        await validate()


@pytest.mark.asyncio
async def test_offer_preflight_rejects_unknown_policy_limits_and_trashed_media(source: SimpleNamespace) -> None:
    """No provider disclosure is needed to fail these checks."""
    async def offer() -> policy.VectorOffer:
        return await policy.resolve_vector_offer(source.principal, "ws", "s")

    source.resolve.side_effect = RuntimeError("vector_route_unavailable")
    with pytest.raises(RuntimeError, match="^vector_route_unavailable$"):
        await offer()
    source.resolve.side_effect = None
    source.route.space = replace(source.route.space, dimensions=4097)
    with pytest.raises(ValueError, match="vector_limit"):
        await offer()
    source.route.space = replace(source.route.space, dimensions=2)
    first = await offer()
    assert source.media.mark_as_trash(first.snapshot.media_id)
    with pytest.raises(LookupError):
        await offer()


@pytest.mark.asyncio
async def test_proof_preconditions_and_exact_rebuild(
    source: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only confirmed damage to a matching completed generation enables rebuild."""
    initial = await policy.resolve_vector_offer(source.principal, "ws", "s")
    assert admit(source.jobs, **initial.payload(11)).kind == "created"
    attempt = acquire(source.jobs)
    snapshot = initial.snapshot
    proof = VectorProof(
        snapshot.media_id, 11, "collection", snapshot.media_uuid, snapshot.input_revision,
        source.route.space.space_fingerprint, attempt.job_uuid, attempt.binding.generation,
        len(snapshot.chunks), "now", True, "test", "model", 2,
    )
    source.preflight.return_value = proof
    with pytest.raises(ValueError):
        await policy.validate_vector_attempt(attempt, snapshot, payload=initial.payload(11))
    assert source.jobs.mark_vector_dispatched(attempt)
    assert source.jobs.begin_vector_publication(attempt)
    assert source.jobs.settle_vector_attempt(attempt, published=True)
    # Publication projects the Media flag, advancing the parent version but not the indexed input.
    mark_media_as_processed(source.media, snapshot.media_id)
    projected = await policy.load_vector_snapshot(initial.payload(11))
    assert projected.revision > snapshot.revision
    assert projected == snapshot
    source.preflight.return_value = None
    with monkeypatch.context() as published, pytest.raises(ValueError, match="vector_refresh_required"):
        published.setattr(policy, "_published_generation", lambda *_: 11)
        await policy.validate_vector_attempt(attempt, projected, payload=initial.payload(11))
    for current in (proof, None):
        source.preflight.return_value = current
        with pytest.raises(ValueError):
            await policy.resolve_vector_offer(source.principal, "ws", "s")
    source.preflight.return_value = replace(proof, valid=False)
    rebuild = await policy.resolve_vector_offer(source.principal, "ws", "s")
    assert rebuild.action == "rebuild" and rebuild.generation == 11
    payload = rebuild.payload(12)
    assert admit(source.jobs, **payload).kind == "created"
    successor = acquire(source.jobs)
    assert await policy.validate_vector_attempt(successor, projected, payload=payload) is source.route
    source.preflight.return_value = proof
    with pytest.raises(ValueError):
        await policy.validate_vector_attempt(successor, projected, payload=payload)


def test_capability_requires_policy_and_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither an unreadable override store nor missing storage is a worker capability."""
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    settings = get_settings()
    monkeypatch.setattr(settings, "AUTH_MODE", "single_user")
    monkeypatch.setattr(settings, "SINGLE_USER_DEFAULT_PERMISSIONS", [INDEX])
    monkeypatch.setattr(overrides, "llm_provider_overrides_status", lambda: "unavailable")
    with pytest.raises(RuntimeError, match="vector_policy_unavailable"):
        policy.vector_deployment_id()
    monkeypatch.setattr(overrides, "llm_provider_overrides_status", lambda: "healthy")
    monkeypatch.setattr(policy, "vector_storage_id", lambda: "first")
    monkeypatch.setattr(policy, "vector_recovery_id", lambda: "0" * 32)
    monkeypatch.setattr(policy, "embedding_deployment_revision", lambda: "route-a")
    deployment = policy.vector_deployment_id()
    monkeypatch.setattr(policy, "embedding_deployment_revision", lambda: "route-b")
    assert deployment != policy.vector_deployment_id()
    monkeypatch.setattr(policy, "embedding_deployment_revision", lambda: "route-a")
    monkeypatch.setattr(policy, "vector_storage_id", lambda: "second")
    assert deployment != policy.vector_deployment_id()
    monkeypatch.setattr(policy, "vector_storage_id", lambda: "")
    with pytest.raises(RuntimeError, match="vector_storage_unavailable"):
        policy.vector_deployment_id()
    monkeypatch.delenv("WORKSPACE_VECTOR_INDEX_ENABLED")
    with pytest.raises(RuntimeError, match="vector_disabled"):
        policy.vector_deployment_id()


def test_recovery_tag_outlives_the_deployment_that_admitted_the_work(
    storage: dict, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rotated key, a changed device or a restored directory may still settle what is in the journal."""
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    settings = get_settings()
    monkeypatch.setattr(settings, "AUTH_MODE", "single_user")
    monkeypatch.setattr(settings, "SINGLE_USER_DEFAULT_PERMISSIONS", [INDEX])
    monkeypatch.setattr(overrides, "llm_provider_overrides_status", lambda: "healthy")
    monkeypatch.setattr(policy, "embedding_deployment_revision", lambda: "route")
    admitted = policy.vector_deployment_id()
    assert policy.vector_deployment_id() == admitted

    def survives() -> bool:
        current = policy.vector_deployment_id()
        assert not matches_deployment(admitted, current, reconciliation=False)
        return matches_deployment(admitted, current, reconciliation=True)

    with monkeypatch.context() as changed:
        changed.setattr(policy, "derive_hmac_key", lambda: b"rotated" * 8)
        assert survives()
    with monkeypatch.context() as changed:
        changed.setattr(policy, "vector_storage_id", lambda: "another device")
        assert survives()
    base = Path(storage["USER_DB_BASE_DIR"])
    restored = tmp_path_factory.mktemp("restored") / "data"
    shutil.copytree(base, restored)
    with monkeypatch.context() as changed:
        changed.setenv("USER_DB_BASE_DIR", str(restored))
        assert survives()
        (restored / ".workspace-vector-storage-id").unlink()
        assert not survives()


def test_recovery_id_is_created_once_and_read_strictly(storage: dict) -> None:
    """Concurrent first starts share one name. A damaged name is never replaced."""
    from tldw_Server_API.app.core.Workspaces.vector_publication import vector_recovery_id

    barrier = Barrier(8)

    def start(_: int) -> str:
        barrier.wait()
        return vector_recovery_id()

    with ThreadPoolExecutor(8) as pool:
        (name,) = set(pool.map(start, range(8)))
    base = Path(storage["USER_DB_BASE_DIR"])
    path = base / ".workspace-vector-storage-id"
    assert path.read_text() == name and len(name) == 32
    assert path.stat().st_mode & 0o777 == 0o600
    assert [entry.name for entry in base.iterdir() if entry.is_file()] == [path.name]
    for damaged in ("", name[:-1], name + "\n", name.upper() + "G"):
        path.write_text(damaged)
        with pytest.raises(RuntimeError, match="vector_storage_unavailable"):
            vector_recovery_id()
        assert path.read_text() == damaged
    path.unlink()
    path.symlink_to(base / "elsewhere")
    with pytest.raises(RuntimeError, match="^vector_storage_unavailable$"):
        vector_recovery_id()
    assert not (base / "elsewhere").exists()


def test_recovery_id_problems_name_the_file_and_nothing_private(storage: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """An operator must learn that the storage failed, or that a lost name was replaced."""
    from tldw_Server_API.app.core.Workspaces import vector_publication as publication

    name = ".workspace-vector-storage-id"
    path = Path(storage["USER_DB_BASE_DIR"]) / name
    logs: list[str] = []
    sink = publication.logger.add(logs.append, format="{message}", level="INFO")

    def refused(*_args: object) -> None:
        """Behave like a volume without hard links, whose error names the private paths."""
        raise OSError(errno.EPERM, "Operation not permitted", str(path))

    def problem() -> str:
        logs.clear()
        with pytest.raises(RuntimeError, match="^vector_storage_unavailable$") as raised:
            publication.vector_recovery_id()
        assert raised.value.__suppress_context__
        (line,) = logs
        assert name in line and str(path.parent) not in line
        return line

    try:
        with monkeypatch.context() as unsupported:
            unsupported.setattr(publication.os, "link", refused)
            assert "hard links" in problem()
        assert not [entry for entry in path.parent.iterdir() if entry.is_file()]
        logs.clear()
        created = publication.vector_recovery_id()
        (line,) = logs
        assert name in line and str(path.parent) not in line and created not in line
        logs.clear()
        assert publication.vector_recovery_id() == created and not logs
        path.write_text("damaged")
        assert "damaged" not in problem()
        monkeypatch.setattr(publication, "_storage", lambda: {"USER_DB_BASE_DIR": str(path.parent / "unmounted")})
        problem()
    finally:
        publication.logger.remove(sink)


@pytest.mark.parametrize("make", [
    pytest.param(os.mkdir, id="directory"),
    pytest.param(
        getattr(os, "mkfifo", None), id="fifo",
        marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="this platform has no FIFO"),
    ),
])
def test_refused_recovery_id_leaves_no_open_descriptor(storage: dict, monkeypatch: pytest.MonkeyPatch, make) -> None:
    """A container mount can put a directory in place of a missing file. Each status read would leak a descriptor."""
    from tldw_Server_API.app.core.Workspaces import vector_publication as publication

    path = Path(storage["USER_DB_BASE_DIR"]) / ".workspace-vector-storage-id"
    make(path)
    opened, open_file = [], os.open

    def record(target, *args, **options) -> int:
        descriptor = open_file(target, *args, **options)
        if target == path:
            opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(publication.os, "open", record)
    with pytest.raises(RuntimeError, match="^vector_storage_unavailable$"):
        publication.vector_recovery_id()
    (descriptor,) = opened
    # Another thread may already have reused the number, so compare what it refers to.
    with suppress(OSError):
        assert not os.path.samestat(os.fstat(descriptor), path.stat()), "the descriptor is still open"


def test_new_recovery_id_is_flushed_with_its_directory(storage: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """A name lost with a power failure would strand the attempt that already carries it."""
    from tldw_Server_API.app.core.Workspaces import vector_publication as publication

    base = Path(storage["USER_DB_BASE_DIR"])
    fsync, linked = os.fsync, []

    def record(descriptor: int) -> None:
        if S_ISDIR(os.fstat(descriptor).st_mode):
            linked.append((base / ".workspace-vector-storage-id").exists())
        fsync(descriptor)

    monkeypatch.setattr(publication.os, "fsync", record)
    publication.vector_recovery_id()
    assert linked == [True]
