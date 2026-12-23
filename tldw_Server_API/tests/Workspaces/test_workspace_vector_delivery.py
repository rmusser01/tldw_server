"""From a recipient's confirmed offer to native storage and post-commit redelivery."""

from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workspaces as api
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSearchUnavailable
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter
from tldw_Server_API.app.core.Workspaces import vector_commands
from tldw_Server_API.app.core.Workspaces import vector_policy as policy
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.app.services.workspace_vector_worker import VectorRoute, dispatch
from tldw_Server_API.tests.Jobs.conftest import jobs_pg_dsn as jobs_pg_dsn
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql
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


@pytest.mark.asyncio
async def test_paid_delivery_and_proof_only_recovery(
    request, tmp_path, monkeypatch, vector_manager, storage, deployment, post,
):
    """Interrupt Jobs settlement after native commit. The next worker must never re-embed."""
    owner = 401
    manager = vector_manager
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
    queue = vector_queue("default")
    identity = policy.vector_deployment_id()
    claim = {"worker_id": "indexer", "queue": queue, "deployment_id": identity}
    route = VectorRoute(**claim, lease_seconds=60)

    db = CharactersRAGDB(db_path=str(tmp_path / "workspace.db"), client_id=str(owner), owner_user_id=str(owner))
    try:
        with scoped_context(user_id=owner), media.managed_media_database(
            str(owner), db_path=str(DatabasePaths.get_media_db_path(str(owner))), initialize=False,
        ) as content:
            mid, _, _ = content.add_media_with_keywords(
                title="Copy", media_type="document", content="sample", owner_user_id=owner,
                chunks=[{"text": "sample"}],
            )
            db.workspace_store.upsert_workspace("ws", "Independent copy")
            db.workspace_store.add_workspace_source("ws", {"id": "s", "media_id": mid, "selected": False})
            monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_owner", AsyncMock(return_value=db))
            monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda user: nullcontext(content))
            monkeypatch.setattr(vector_commands, "JobManager", lambda: manager)
            monkeypatch.setattr(api._service_capabilities, "collect_workspace_service_capabilities", AsyncMock(return_value={}))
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
            # credential, but never different storage or a different authority.
            deployment["embedding_api_key"] = "replacement-only"
            with monkeypatch.context() as changed:
                changed.setattr(policy, "vector_storage_id", lambda: "different-store")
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
    finally:
        db.close_connection()
