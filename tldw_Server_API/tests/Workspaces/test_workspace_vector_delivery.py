"""From a recipient's confirmed offer to native storage and post-commit redelivery."""

from contextlib import nullcontext
from functools import partial
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.API_Deps import DB_Deps
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides
from tldw_Server_API.app.core.Workspaces import vector_policy as policy
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.app.services.workspace_vector_worker import VectorRoute, dispatch
from tldw_Server_API.tests.Jobs.conftest import jobs_pg_dsn as jobs_pg_dsn
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import admit
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager
from tldw_Server_API.tests.Workspaces.test_workspace_vector_provider import deployment as deployment
from tldw_Server_API.tests.Workspaces.test_workspace_vector_provider import local_settings as local_settings
from tldw_Server_API.tests.Workspaces.test_workspace_vector_provider import post as post
from tldw_Server_API.tests.Workspaces.test_workspace_vector_publication import storage as storage

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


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
    manager.register_vector_worker(**claim)
    route = VectorRoute(**claim, lease_seconds=60)

    db = CharactersRAGDB(db_path=str(tmp_path / "workspace.db"), client_id=str(owner), owner_user_id=str(owner))
    try:
        with scoped_context(user_id=owner), media.managed_media_database(
            str(owner), db_path=str(DatabasePaths.get_media_db_path(str(owner))), initialize=False,
        ) as content:
            mid, _, _ = content.add_media_with_keywords(
                title="Copy", media_type="document", content="sample", owner_user_id=owner,
            )
            content.process_unvectorized_chunks(mid, [{"chunk_text": "sample", "chunk_index": 0}])
            db.workspace_store.upsert_workspace("ws", "Independent copy")
            db.workspace_store.add_workspace_source("ws", {"id": "s", "media_id": mid, "selected": False})
            monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_owner", AsyncMock(return_value=db))
            monkeypatch.setattr(DB_Deps, "managed_media_db_for_owner", lambda user: nullcontext(content))
            offer = await policy.resolve_vector_offer(principal, "ws", "s")
            post.assert_not_awaited()
            generation = journal.reserve_media_generation(str(owner), storage)
            assert admit(manager, **offer.payload(generation)).kind == "created"
            job = manager.acquire_vector_job(**claim)
            with monkeypatch.context() as crash:
                crash.setattr(manager, "settle_vector_attempt", lambda *args, **kwargs: False)
                await dispatch(job, manager, route, reconciliation=False)
            post.assert_awaited_once()
            assert manager.get_job(job["id"])["status"] == "processing"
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
            post.assert_awaited_once()
    finally:
        db.close_connection()
