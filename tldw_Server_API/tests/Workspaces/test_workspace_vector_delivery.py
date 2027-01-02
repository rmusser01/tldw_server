"""From a recipient's confirmed offer to native storage and post-commit redelivery."""

import contextlib
import shutil
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workspaces as api
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.Chunking import DEFAULT_CHUNK_OPTIONS, improved_chunking_process
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Jobs import admin_operations
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter
from tldw_Server_API.app.core.Workspaces import vector_commands, vector_execution
from tldw_Server_API.app.core.Workspaces import vector_policy as policy
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.app.services.media_ingest_jobs_worker import _handle_job, _ProgressState
from tldw_Server_API.app.services.workspace_vector_worker import VectorRoute, dispatch
from tldw_Server_API.tests.Jobs.conftest import jobs_pg_dsn as jobs_pg_dsn
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import enable_vector_jobs
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager
from tldw_Server_API.tests.Workspaces.test_workspace_vector_provider import deployment as deployment
from tldw_Server_API.tests.Workspaces.test_workspace_vector_provider import local_settings as local_settings
from tldw_Server_API.tests.Workspaces.test_workspace_vector_provider import post as post
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import storage as storage

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


def _workspace_client(principal, db, content, manager):
    """Isolate auth and per-owner handles, retaining the real router and command boundaries."""
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1/workspaces")
    app.dependency_overrides[get_auth_principal] = lambda: principal
    app.dependency_overrides[api.get_request_user] = lambda: SimpleNamespace(id=principal.user_id)
    app.dependency_overrides[api.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[api.try_get_media_db_for_user] = lambda: content
    app.dependency_overrides[api.try_get_workspace_job_manager] = lambda: manager
    for route in api.router.routes:
        if route.path.endswith("/vector-index"):
            for dep in route.dependant.dependencies:
                if hasattr(dep.call, "_tldw_rate_limit_resource"):
                    app.dependency_overrides[dep.call] = lambda: None
    app.dependency_overrides[api.WORKSPACES_READ_RATE_LIMIT] = lambda: None
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test/api/v1/workspaces/ws/",
        headers={"X-TLDW-Expected-User-ID": str(principal.user_id)},
    )


async def _outlives_every_change(client, manager, claim, route, content, storage, mid, previous):
    """After a completed index, a changed source always leads to one fresh confirmation."""
    owner, name = "401", "user_401_media_embeddings"
    search = ChromaDBAdapter(VectorStoreConfig(VectorStoreType.CHROMADB, {}, 384, user_id=owner))

    async def searchable():
        try:
            return bool(await search.vector_search_snapshot((mid,)))
        except VectorSearchUnavailable:
            return False

    async def current():
        # A registration lasts 60 seconds. Like a live worker, renew it: a loaded machine takes longer than that.
        manager.register_vector_worker(**claim)
        return (await client.get("sources/status")).raise_for_status().json()["sources"][0]["vector_index"]

    async def confirm(previous):
        index = await current()
        assert (index["availability"], index.get("action")) == ("needs_indexing", "initial"), index
        assert not await searchable()
        assert manager.acquire_vector_job(**claim) is None
        accepted = await client.post(
            "sources/s/vector-index", json={"action": "initial", "offer_revision": index["offer_revision"]},
        )
        assert accepted.status_code == 202, accepted.text
        job = manager.acquire_vector_job(**claim)
        assert job["payload"]["predecessor_uuid"] == previous
        await dispatch(job, manager, route, reconciliation=False)
        assert (await current())["availability"] == "ready" and await searchable()
        return job["uuid"]

    # Vectors hold chunk text only, so a new title costs nothing.
    content.apply_media_item_update(media_id=mid, fields={"title": "Renamed"})
    assert (await current())["availability"] == "ready" and await searchable()

    # The stored chunks still hold the old text: neither search them nor offer to pay for them.
    content.apply_media_item_update(media_id=mid, fields={"content": "revised"})
    assert not await searchable()
    index = await current()
    assert index["reason"] == "vector_source_unavailable" and index["action"] is None
    parent = content.get_media_by_id(mid)
    content.update_media_reprocess_state(
        mid, chunking_status="completed", reset_vector_processing=True,
        source_revision=(parent["uuid"], parent["version"]),
        replacement_chunks=[{"chunk_text": "revised", "chunk_index": 0}],
    )
    previous = await confirm(previous)

    with ChromaDBManager(owner, storage) as chroma:
        chroma.reset_chroma_collection(name)
    previous = await confirm(previous)

    # A reset nobody recorded leaves a proof for a collection that no longer exists.
    with ChromaDBManager(owner, storage) as chroma, chroma.storage_access():
        chroma.client.delete_collection(name)
        chroma.client.create_collection(name)
    previous = await confirm(previous)

    with ChromaDBManager(owner, storage) as chroma:
        chroma.publish_media_vectors(
            mid, journal.reserve_media_generation(owner, storage), texts=["ordinary"], embeddings=[[1.0] * 384],
            metadatas=[{"media_id": str(mid)}], model="fixture",
        )
    await confirm(previous)

    # Confirmed damage is a repair of that generation, never a fresh start.
    with ChromaDBManager(owner, storage) as chroma, chroma.storage_access():
        chroma.client.get_collection(name).delete(ids=[f"media_{mid}_chunk_0"])
    index = await current()
    checked = await client.post("sources/s/vector-index", json={
        "action": "recheck", "generation": index["generation"], "offer_revision": index["offer_revision"],
    })
    assert checked.json()["source"]["vector_index"]["availability"] == "repair_required"
    assert (await current())["action"] == "rebuild"


@contextmanager
def recipient_copy(request, tmp_path, monkeypatch, manager, chunks=("sample",)):
    """One recipient-owned copy in real stores. Only sign-in and the per-owner handles are substituted."""
    owner = 401
    settings = get_settings()
    grant = "workspaces.sources.index"
    monkeypatch.setattr(settings, "AUTH_MODE", "single_user")
    monkeypatch.setattr(settings, "SINGLE_USER_FIXED_ID", owner)
    monkeypatch.setattr(settings, "SINGLE_USER_DEFAULT_PERMISSIONS", [grant])
    monkeypatch.setattr(policy, "JobManager", lambda: manager)
    monkeypatch.setattr(overrides, "llm_provider_overrides_status", lambda: "healthy")
    if manager.backend == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        monkeypatch.setattr(media, "managed_media_database", partial(media.managed_media_database, backend=backend))
    principal = AuthPrincipal(kind="user", subject="single_user", user_id=owner, permissions=[grant])
    claim = {"worker_id": "indexer", "queue": vector_queue("default"), "deployment_id": policy.vector_deployment_id()}
    db = CharactersRAGDB(db_path=str(tmp_path / "workspace.db"), client_id=str(owner), owner_user_id=str(owner))
    try:
        with scoped_context(user_id=owner), media.managed_media_database(
            str(owner), db_path=str(DatabasePaths.get_media_db_path(str(owner))), initialize=False,
        ) as content:
            mid, _, _ = content.add_media_with_keywords(
                title="Copy", media_type="document", content="sample", owner_user_id=owner,
                chunks=[{"text": text} for text in chunks],
            )
            db.workspace_store.upsert_workspace("ws", "Independent copy")
            db.workspace_store.add_workspace_source("ws", {"id": "s", "media_id": mid, "selected": False})
            monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_owner", AsyncMock(return_value=db))
            monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda user: nullcontext(content))
            monkeypatch.setattr(vector_commands, "JobManager", lambda: manager)
            monkeypatch.setattr(api._service_capabilities, "collect_workspace_service_capabilities", AsyncMock(return_value={}))
            yield SimpleNamespace(principal=principal, db=db, content=content, mid=mid, claim=claim)
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_paid_delivery_and_proof_only_recovery(
    request, tmp_path, monkeypatch, vector_manager, storage, deployment, post,
):
    """Interrupt Jobs settlement after native commit. The next worker must never re-embed."""
    owner = 401
    manager = vector_manager
    with recipient_copy(request, tmp_path, monkeypatch, manager) as copy:
        principal, db, content, mid, claim = copy.principal, copy.db, copy.content, copy.mid, copy.claim
        identity = claim["deployment_id"]
        route = VectorRoute(**claim, lease_seconds=60)
        path = "sources/s/vector-index"
        manager.register_vector_worker(**claim)
        async with _workspace_client(principal, db, content, manager) as client:
            status = (await client.get("sources/status")).raise_for_status().json()
            context = (await client.get("context")).raise_for_status().json()
            index = status["sources"][0]["vector_index"]
            assert index == context["sources"]["items"][0]["vector_index"]
            assert index["action"] == "initial" and index["destination"] == "remote"
            assert deployment["embedding_api_url"] not in str(index)
            command = {"action": "initial", "offer_revision": index["offer_revision"]}
            accepted = await client.post(path, json=command)
            assert accepted.status_code == 202, accepted.text
            assert accepted.json()["source"]["vector_index"]["activity"] == "queued"
            replayed = await client.post(path, json=command)
            assert replayed.status_code == 202 and replayed.json()["outcome"] == "replayed"
            assert accepted.json()["job_uuid"] == replayed.json()["job_uuid"]
        post.assert_not_awaited()
        job = manager.acquire_vector_job(**claim)
        generation = job["payload"]["media_generation"]
        assert job["uuid"] == accepted.json()["job_uuid"]
        with monkeypatch.context() as crash:
            crash.setattr(manager, "settle_vector_attempt", lambda *args, **kwargs: False)
            await dispatch(job, manager, route, reconciliation=False)
        interrupted = manager.get_job(job["id"])
        assert interrupted["status"] == "processing", interrupted.get("error_code")
        post.assert_awaited_once()
        proof = journal.read_proofs(str(owner), [mid], config=storage)[mid]
        assert proof.job_uuid == job["uuid"] and proof.generation == generation
        assert proof.input_revision == media.read_vector_snapshot(content, mid).input_revision

        sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (job["uuid"],))
        # Reconciliation owns no provider work. A replacement may have a new
        # credential, but never different storage.
        deployment["embedding_api_key"] = "replacement-only"
        with monkeypatch.context() as changed:
            changed.setattr(policy, "vector_recovery_id", lambda: "0" * 32)
            claim["deployment_id"] = policy.vector_deployment_id()
            manager.register_vector_worker(**claim)
            assert manager.acquire_vector_reconciliation(**claim) is None
        claim["deployment_id"] = policy.vector_deployment_id()
        assert claim["deployment_id"] != identity
        manager.register_vector_worker(**claim)
        route = VectorRoute(**claim, lease_seconds=60)
        recovered = manager.acquire_vector_reconciliation(**claim)
        assert recovered is not None and recovered["uuid"] == job["uuid"]
        with pytest.raises(ValueError, match="Invalid vector delivery"):
            await dispatch(recovered, manager, route, reconciliation=False)
        await dispatch(recovered, manager, route, reconciliation=True)
        assert manager.get_job(job["id"])["status"] == "completed"
        async with _workspace_client(principal, db, content, manager) as client:
            replayed = await client.post(path, json=command)
            assert replayed.status_code == 200 and replayed.json()["outcome"] == "replayed"
            row = (await client.get("sources/status")).raise_for_status().json()["sources"][0]
            assert row["readiness"]["vector_ready"]
            index = row["vector_index"]
            assert index["action"] == "recheck" and index["generation"] == generation
            checked = await client.post(path, json={
                "action": "recheck", "generation": generation, "offer_revision": index["offer_revision"],
            })
            assert checked.status_code == 200 and checked.json()["outcome"] == "checked"
            assert checked.json()["source"]["vector_index"]["availability"] == "ready"
            post.assert_awaited_once()
            await _outlives_every_change(client, manager, claim, route, content, storage, mid, job["uuid"])


@pytest.mark.pg_jobs
@pytest.mark.asyncio
async def test_restricted_role_delivers_under_row_security(
    request, tmp_path, monkeypatch, pg_server, jobs_pg_dsn, storage, deployment, post,
):
    """The attempt runs in the owner's scope, which must still see the worker that holds its lease.

    pg_server reads its administrator once per session, so it must do that before the restricted role is set.
    """
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip

    enable_vector_jobs(monkeypatch)
    _, restricted = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(jobs_pg_dsn)
    manager = JobManager(backend="postgres", db_url=restricted)

    def worker():
        return manager.scoped_rls_context(is_admin=True, domain_allowlist="media_ingest", owner_user_id=None)

    with recipient_copy(request, tmp_path, monkeypatch, manager) as copy:
        with worker():
            manager.register_vector_worker(**copy.claim)
        offer = await policy.resolve_vector_offer(copy.principal, "ws", "s")
        accepted = await vector_commands.submit_vector_command(
            copy.principal, "ws", "s", {"action": "initial", "offer_revision": offer.offer_revision},
        )
        assert accepted.outcome == "accepted"
        with worker():
            job = manager.acquire_vector_job(**copy.claim)
        assert job["uuid"] == accepted.job_uuid
        await _handle_job(
            job, manager, _ProgressState(), route=VectorRoute(**copy.claim, lease_seconds=60),
        )
        post.assert_awaited_once()
        with worker():
            assert manager.get_job(job["id"])["status"] == "completed"
        assert journal.read_proofs("401", [copy.mid], config=storage)[copy.mid].job_uuid == job["uuid"]


@pytest.mark.asyncio
async def test_restored_deployment_settles_its_interrupted_publication(
    request, tmp_path, tmp_path_factory, monkeypatch, vector_manager, storage, deployment, post,
):
    """Restoring the data elsewhere under a new signing key must not hold the owner's only slot forever."""
    with recipient_copy(request, tmp_path, monkeypatch, vector_manager) as copy:
        manager, claim = vector_manager, copy.claim
        manager.register_vector_worker(**claim)
        offer = await policy.resolve_vector_offer(copy.principal, "ws", "s")
        await vector_commands.submit_vector_command(
            copy.principal, "ws", "s", {"action": "initial", "offer_revision": offer.offer_revision},
        )
        job = manager.acquire_vector_job(**claim)
        with monkeypatch.context() as crash:
            crash.setattr(manager, "settle_vector_attempt", lambda *args, **kwargs: False)
            await dispatch(job, manager, VectorRoute(**claim, lease_seconds=60), reconciliation=False)
        sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (job["uuid"],))

        restored = tmp_path_factory.mktemp("restored") / "data"
        shutil.copytree(storage["USER_DB_BASE_DIR"], restored)
        monkeypatch.setenv("USER_DB_BASE_DIR", str(restored))
        monkeypatch.setattr(policy, "derive_hmac_key", lambda: b"rotated" * 8)
        claim["deployment_id"] = policy.vector_deployment_id()
        manager.register_vector_worker(**claim)
        assert manager.acquire_vector_job(**claim) is None
        recovered = manager.acquire_vector_reconciliation(**claim)
        assert recovered is not None and recovered["uuid"] == job["uuid"]
        await dispatch(recovered, manager, VectorRoute(**claim, lease_seconds=60), reconciliation=True)
        assert manager.get_job(job["id"])["status"] == "completed"
        post.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("native_write", [False, True], ids=["before-the-write", "during-the-write"])
async def test_owner_can_index_again_after_an_operator_release(
    request, tmp_path, monkeypatch, vector_manager, storage, deployment, post, native_write,
):
    """Without its storage name the attempt fits no worker. Ending it must leave the journal usable."""
    manager = vector_manager
    with recipient_copy(request, tmp_path, monkeypatch, manager) as copy:
        claim = copy.claim
        manager.register_vector_worker(**claim)

        async def confirm(action, **predecessor):
            offer = await policy.resolve_vector_offer(copy.principal, "ws", "s")
            assert offer.action == action
            await vector_commands.submit_vector_command(
                copy.principal, "ws", "s", {"action": action, "offer_revision": offer.offer_revision, **predecessor},
            )
            return manager.acquire_vector_job(**claim)

        job = await confirm("initial")
        with monkeypatch.context() as crash:
            if native_write:
                # The undo record is armed and stays pending, as after a killed process.
                crash.setattr(journal, "_commit", Mock(side_effect=OSError("lost")))
                crash.setattr(journal, "_restore", Mock(side_effect=OSError("lost")))
            else:
                crash.setattr(vector_execution, "publish_vectors", Mock(side_effect=OSError("lost")))
            crash.setattr(vector_execution, "recover_publication", Mock(side_effect=OSError("lost")))
            with contextlib.suppress(OSError):
                await dispatch(job, manager, VectorRoute(**claim, lease_seconds=60), reconciliation=False)
        assert manager.get_job(job["id"])["status"] == "processing"
        sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (job["uuid"],))

        manager.withdraw_vector_worker(worker_id=claim["worker_id"], queue=claim["queue"])
        (Path(storage["USER_DB_BASE_DIR"]) / ".workspace-vector-storage-id").unlink()
        claim["deployment_id"] = policy.vector_deployment_id()
        manager.register_vector_worker(**claim)
        assert manager.acquire_vector_reconciliation(**claim) is None
        assert admin_operations.batch_cancel(
            manager, domain="media_ingest", queue=None, job_type=None, job_id=job["id"], dry_run=False, force=True,
        ) == 1
        async with _workspace_client(copy.principal, copy.db, copy.content, manager) as client:
            (row,) = (await client.get("sources/status")).raise_for_status().json()["sources"]
        assert row["vector_index"]["action"] == "initial", row["vector_index"]

        successor = await confirm("initial")
        await dispatch(successor, manager, VectorRoute(**claim, lease_seconds=60), reconciliation=False)
        assert manager.get_job(successor["id"])["status"] == "completed"
        assert post.await_count == 2


@pytest.mark.asyncio
async def test_default_chunks_need_a_model_with_a_larger_window(
    request, tmp_path, monkeypatch, vector_manager, storage, deployment, post,
):
    """Normal ingest splits at 400 words. The small model must refuse that text, never shorten it."""
    chunks = [
        chunk["text"] for chunk in improved_chunking_process("workspace indexing " * 450, dict(DEFAULT_CHUNK_OPTIONS))
    ]
    assert len(chunks) > 1 and max(len(text.split()) for text in chunks) == 400
    manager = vector_manager
    with recipient_copy(request, tmp_path, monkeypatch, manager, chunks) as copy:

        async def current():
            claim = {**copy.claim, "deployment_id": policy.vector_deployment_id()}
            manager.register_vector_worker(**claim)
            async with _workspace_client(copy.principal, copy.db, copy.content, manager) as client:
                (row,) = (await client.get("sources/status")).raise_for_status().json()["sources"]
                refused = await client.post(
                    "sources/s/vector-index", json={"action": "initial", "offer_revision": "0" * 64},
                )
            return claim, row["vector_index"], refused

        _, index, refused = await current()
        assert (index["availability"], index["reason"]) == ("unsupported", "vector_chunk_too_long")
        assert index["action"] is None
        assert refused.status_code == 413 and refused.json()["detail"]["code"] == "vector_chunk_too_long"

        deployment.update(embedding_model="bge-m3:latest", embedding_dimension=384)
        monkeypatch.setitem(config.settings, "EMBEDDING_MODEL_MAX_TOKENS", {"local_api:bge-m3:latest": 8192})
        post.side_effect = lambda **request: httpx.Response(
            200, json={"embeddings": [[1.0] * 384 for _ in request["json"]["texts"]]}
        )
        claim, index, _ = await current()
        assert (index["action"], index["model"]) == ("initial", "bge-m3:latest"), index
        await vector_commands.submit_vector_command(
            copy.principal, "ws", "s", {"action": "initial", "offer_revision": index["offer_revision"]},
        )
        job = manager.acquire_vector_job(**claim)
        await dispatch(job, manager, VectorRoute(**claim, lease_seconds=60), reconciliation=False)
        assert manager.get_job(job["id"])["status"] == "completed"
        assert [text for call in post.await_args_list for text in call.kwargs["json"]["texts"]] == chunks


@pytest.mark.asyncio
async def test_offer_from_a_stale_policy_snapshot_is_refused_at_admission(
    request, tmp_path, monkeypatch, vector_manager, storage, deployment, post,
):
    """Status may show an offer for a few seconds after the policy changed. It cannot be bought."""
    loaded = {}
    stored = overrides.refresh_llm_provider_overrides.return_value

    async def refresh(**_):
        loaded.update(stored)

    monkeypatch.setattr(overrides, "refresh_llm_provider_overrides", refresh)
    monkeypatch.setattr(
        overrides, "capture_provider_override_call_snapshot",
        lambda provider: overrides.ProviderOverrideCallSnapshot(provider, loaded.get(provider)),
    )
    with recipient_copy(request, tmp_path, monkeypatch, vector_manager) as copy:
        vector_manager.register_vector_worker(**copy.claim)
        stored["local_api"] = overrides.LLMProviderOverride("local_api", is_enabled=False)
        async with _workspace_client(copy.principal, copy.db, copy.content, vector_manager) as client:
            (row,) = (await client.get("sources/status")).raise_for_status().json()["sources"]
            assert row["vector_index"]["action"] == "initial" and not loaded
            refused = await client.post("sources/s/vector-index", json={
                "action": "initial", "offer_revision": row["vector_index"]["offer_revision"],
            })
        assert refused.status_code == 503 and loaded
        assert vector_manager.acquire_vector_job(**copy.claim) is None
        stored["local_api"] = loaded["local_api"] = overrides.LLMProviderOverride(
            "local_api", allowed_models=[deployment["embedding_model"]],
        )
        with pytest.raises(vector_commands.VectorCommandError) as changed:
            await vector_commands.submit_vector_command(
                copy.principal, "ws", "s",
                {"action": "initial", "offer_revision": row["vector_index"]["offer_revision"]},
            )
        assert (changed.value.status_code, changed.value.code) == (409, "vector_refresh_required")
    post.assert_not_awaited()
