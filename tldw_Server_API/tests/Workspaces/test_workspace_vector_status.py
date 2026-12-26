"""Task 6: one live, owner-scoped vector read model on SQLite and PostgreSQL."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProof
from tldw_Server_API.app.core.Workspaces import vector_policy as policy
from tldw_Server_API.app.core.Workspaces.status_projection import build_source_status_projection
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.tests.Jobs.conftest import jobs_pg_dsn as jobs_pg_dsn
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import admit
from tldw_Server_API.tests.Workspaces.test_workspace_vector_policy import source as source

USE_SHARED_JOBS_POSTGRES = True
pytest_plugins = [
    "tldw_Server_API.tests._plugins.authnz_isolated_fixtures",
    "tldw_Server_API.tests.Jobs.workspace_vector_helpers",
]
pytestmark = pytest.mark.asyncio


async def test_ingest_survives_terminal_vector_attempt():
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    ingest = {"uuid": "ingest", "status": "processing"}
    row = {"job": ingest}
    index = {}
    access = status._Access(Mock(), False, None, None, None)
    status._attempt_status(row, {
        "phase": "settled", "status": "failed", "job_uuid": "index",
        "live_status": "failed", "error_code": "workspace_vector_dispatch_uncertain",
    }, access, index)
    assert index["reason"] == "vector_dispatch_uncertain"
    assert row["job"] == ingest


@pytest.mark.parametrize("archived", [True, False])
async def test_failed_rebuild_retains_charge_warning(monkeypatch, archived):
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    attempt = {
        "owner_user_id": "401", "workspace_id": "ws", "source_id": "s", "media_uuid": "media",
        "binding_revision": "binding", "removed_at": None, "phase": "settled", "status": "failed",
        "job_uuid": "bad-rebuild", "live_status": None if archived else "failed",
        "error_code": None if archived else "workspace_vector_dispatch_uncertain",
    }
    proof = VectorProof(
        1, 42, "collection", "media", "revision", "f" * 64, "original", 1, 1,
        "2026-11-20T00:00:00Z", False, "test", "model", 2,
    )
    snapshot = SimpleNamespace(media_id=1, media_uuid="media", input_revision="revision", chunks=[1])
    route = SimpleNamespace(space=status.VectorSpace("test", "model", 2, "f" * 64), destination="remote")
    access = status._Access(SimpleNamespace(user_id=401), True, route, "deployment", None)
    monkeypatch.setattr(status, "plan_batches", Mock())
    monkeypatch.setattr(policy, "matches_source_binding", Mock(return_value=True))
    monkeypatch.setattr(policy, "build_vector_offer", Mock(return_value=SimpleNamespace(
        action="retry", predecessor_uuid="bad-rebuild", offer_revision="a" * 64,
    )))
    row = {"workspace_id": "ws", "id": "s"}
    status._project_row(row, "epoch", snapshot, access, {"s": attempt}, proof, 42, storage_verified=True)
    assert row["vector_index"]["availability"] == "repair_required"
    assert row["vector_index"]["action"] == "retry"
    assert row["vector_index"]["reason"] == "vector_dispatch_uncertain"
    assert "blocked_reason" not in row["vector_index"]
    for blocked in ("vector_refresh_required", "vector_worker_unavailable", "vector_queue_paused"):
        disabled = replace(
            access, blocked=blocked, deployment=None, route=None if blocked == "vector_refresh_required" else route,
        )
        status._project_row(row, "epoch", snapshot, disabled, {"s": attempt}, proof, 42, storage_verified=True)
        assert row["vector_index"]["availability"] == "repair_required"
        assert row["vector_index"]["reason"] == "vector_dispatch_uncertain"
        assert "action" not in row["vector_index"]
        assert row["vector_index"]["blocked_reason"] == blocked


async def test_mixed_spaces_cannot_certify_selected_coverage(monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    proofs = {
        mid: VectorProof(
            mid, 42, "collection", str(mid), "revision", str(mid) * 64, "job", 1, 1,
            "2026-11-20T00:00:00Z", True, "test", "model", 2,
        ) for mid in (1, 2)
    }
    uncertain = set()
    monkeypatch.setattr(status, "read_vector_status_state", lambda *_: (
        {1: (42, False), 2: (42, False)}, proofs, uncertain,
    ))
    monkeypatch.setattr(status, "read_vector_snapshot", lambda _, mid: SimpleNamespace(
        media_id=mid, media_uuid=str(mid), input_revision="revision", chunks=[1],
    ))
    monkeypatch.setattr(status, "_usable_proof", lambda *_: True)
    access = status._Access(SimpleNamespace(user_id=401), False, None, None, "vector_route_unavailable")
    rows = [
        {"id": str(mid), "workspace_id": "ws", "media_id": mid, "state": "queryable",
         "selected": True, "readiness": {}, "added_at": "epoch"} for mid in (1, 2)
    ]

    def coverage():
        return status._project(access, "ws", rows, {"sources": rows}, Mock(), None)["summary"]["vector_search"]

    assert coverage() == {"availability": "unknown", "verified": 2, "selected": 2}
    rows[1]["selected"] = False
    uncertain.add(2)
    assert coverage() == {"availability": "ready", "verified": 1, "selected": 1}
    assert rows[1]["vector_index"]["availability"] == "unknown"


async def test_binding_tracks_exact_source_and_ordered_content(source):
    """A lost response is replayable across a flag projection but not a source edit."""
    snapshot, added = await policy.authorized_vector_source(source.principal, "ws", "s")
    offer = await policy.resolve_vector_offer(source.principal, "ws", "s")

    def matches(current, epoch):
        return policy.matches_source_binding(offer.binding_revision, "401", "ws", "s", current, epoch)

    assert matches(replace(snapshot, revision=snapshot.revision + 1), added)
    assert not matches(snapshot, added + "1")
    assert not matches(replace(snapshot, chunks=snapshot.chunks[::-1]), added)
    with pytest.raises(PermissionError):
        await policy.authorized_vector_source(source.principal.model_copy(update={"permissions": []}), "ws", "s")


async def test_projection_matches_new_offer_and_isolates_jobs(source, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    source.route.destination = "remote"
    evidence = Mock(return_value=({}, {}, set()))
    monkeypatch.setattr(status, "read_vector_status_state", evidence)
    rows = source.workspace.list_workspace_sources("ws")
    rows[0]["selected"] = True
    rows.append(dict(rows[0], id="sibling", selected=False))
    read_attempts = Mock(wraps=source.jobs.read_vector_attempts)
    monkeypatch.setattr(source.jobs, "read_vector_attempts", read_attempts)

    async def read(**overrides):
        projection = build_source_status_projection(
            workspace_id="ws", sources=rows, media_db=source.media, jobs=[],
        )
        return await status.enrich_vector_status(
            overrides.get("principal", source.principal), "ws", rows, projection,
            media_db=source.media, jm=overrides.get("manager", source.jobs), workspace={},
        )

    result = await read()
    index = result["sources"][0]["vector_index"]
    assert index["action"] == "initial" and index["destination"] == "remote"
    assert result["summary"]["vector_search"] == {"selected": 1, "verified": 0, "availability": "needs_indexing"}
    evidence.assert_called_once()
    read_attempts.assert_called_once()
    source.preflight.assert_not_called()
    approved = await policy.resolve_vector_offer(source.principal, "ws", "s")
    assert approved.offer_revision == index["offer_revision"]
    denied = await read(principal=source.principal.model_copy(update={"permissions": []}))
    assert "action" not in denied["sources"][0]["vector_index"]
    assert (await read(manager=None))["sources"][0]["vector_index"]["activity"] == "unknown"
    job = admit(source.jobs, **approved.payload(11)).job
    active = await read()
    first, other = active["sources"]
    assert first["job"]["uuid"] == job["uuid"] and other["job"] is None
    assert active["summary"]["processing"] == 1
    assert first["vector_index"]["activity"] == "queued"
    assert first["readiness"]["fts_ready"]
    source.jobs.withdraw_vector_worker(queue=vector_queue("default"), worker_id="indexer")
    delayed = (await read())["sources"][0]["vector_index"]
    assert delayed["reason"] == "vector_worker_unavailable" and "action" not in delayed
    assert source.jobs.cancel_job(job["id"])
    assert "action" not in (await read())["sources"][0]["vector_index"]
    source.jobs.register_vector_worker(queue=vector_queue("default"), worker_id="indexer", deployment_id=approved.deployment_id)
    retry = (await read())["sources"][0]["vector_index"]
    assert retry["action"] == "retry" and retry["predecessor_uuid"] == job["uuid"]

    from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire

    approved_retry = await policy.resolve_vector_offer(source.principal, "ws", "s")
    assert admit(source.jobs, **approved_retry.payload(12)).kind == "created"
    attempt = acquire(source.jobs)
    assert source.jobs.mark_vector_dispatched(attempt)
    assert source.jobs.fail_job(
        attempt.job_id, error="private diagnostic", error_code="workspace_vector_dispatch_uncertain",
        retryable=False, quarantine=False, require_live_lease=True,
        expected_uuid=attempt.job_uuid, worker_id=attempt.worker_id, lease_id=attempt.lease_id,
    )
    failed = (await read())["sources"][0]
    assert failed["vector_index"]["action"] == "retry"
    assert failed["vector_index"]["reason"] == "vector_dispatch_uncertain"
    assert "private diagnostic" not in str(failed)

    snap = approved.snapshot
    proof = VectorProof(
        snap.media_id, 42, "collection", snap.media_uuid, snap.input_revision,
        source.route.space.space_fingerprint, job["uuid"], 1, len(snap.chunks),
        "2026-11-20T00:00:00Z", True, "test", "model", 2,
    )
    evidence.return_value = ({snap.media_id: (42, False)}, {snap.media_id: proof}, set())
    verified = await read()
    assert verified["summary"]["vector_search"] == {"availability": "ready", "verified": 1, "selected": 1}
    assert all(row["vector_index"]["action"] == "recheck" for row in verified["sources"])
    assert verified["sources"][1]["job"] is None
    rows[0]["selected"] = False
    assert (await read())["summary"]["vector_search"]["availability"] != "ready"
    source.resolve.side_effect = RuntimeError("provider offline")
    check = (await read())["sources"][0]["vector_index"]
    assert check["action"] == "recheck" and "provider offline" not in str(check)
    evidence.side_effect = RuntimeError("collection unavailable")
    candidates = Mock(return_value=evidence.return_value[:2])
    monkeypatch.setattr(status, "read_vector_state", candidates)
    recovery = (await read())["sources"][0]
    assert recovery["vector_index"]["action"] == "recheck"
    assert recovery["vector_index"]["availability"] == "unknown"
    assert not recovery["readiness"]["vector_ready"]
    candidates.side_effect = RuntimeError("private storage error")
    unknown = (await read())["sources"][0]["vector_index"]
    assert unknown["availability"] == "unknown" and "action" not in unknown


async def test_tombstone_requires_new_initial_confirmation(source, monkeypatch):
    """An intentional deletion must never be presented as a paid repair."""
    from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire

    monkeypatch.setattr(policy, "_published_generation", lambda *_: None)
    offer = await policy.resolve_vector_offer(source.principal, "ws", "s")
    assert admit(source.jobs, **offer.payload(11)).kind == "created"
    attempt = acquire(source.jobs)
    assert source.jobs.mark_vector_dispatched(attempt)
    assert source.jobs.begin_vector_publication(attempt)
    assert source.jobs.settle_vector_attempt(attempt, published=True)
    monkeypatch.setattr(policy, "_published_generation", lambda *_: 12)
    fresh = await policy.resolve_vector_offer(source.principal, "ws", "s")
    assert fresh.action == "initial" and fresh.generation == 12
    assert fresh.offer_revision != offer.offer_revision
    assert admit(source.jobs, **fresh.payload(13)).kind == "created"


@pytest.mark.parametrize("edited", [False, True])
async def test_owner_can_cancel_queued_work_no_worker_can_claim(source, monkeypatch, edited):
    """A changed deployment strands a queued job in the owner's only slot, even after the text changes."""
    import httpx
    from fastapi import FastAPI

    from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs as api
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    source.route.destination = "remote"
    monkeypatch.setattr(status, "read_vector_status_state", Mock(return_value=({}, {}, set())))
    rows = source.workspace.list_workspace_sources("ws")

    async def read():
        projection = build_source_status_projection(workspace_id="ws", sources=rows, media_db=source.media, jobs=[])
        result = await status.enrich_vector_status(
            source.principal, "ws", rows, projection, media_db=source.media, jm=source.jobs, workspace={},
        )
        return result["sources"][0]

    offer = await policy.resolve_vector_offer(source.principal, "ws", "s")
    job = admit(source.jobs, **offer.payload(11)).job
    queue, changed = vector_queue("default"), "e" * 64
    source.jobs.withdraw_vector_worker(queue=queue, worker_id="indexer")
    source.jobs.register_vector_worker(queue=queue, worker_id="indexer", deployment_id=changed)
    monkeypatch.setattr(policy, "vector_deployment_id", lambda: changed)
    assert source.jobs.acquire_vector_job(worker_id="indexer", queue=queue, deployment_id=changed) is None
    if edited:
        source.media.apply_media_item_update(media_id=offer.snapshot.media_id, fields={"content": "other text"})

    row = await read()
    assert row["vector_index"]["activity"] == "queued"
    assert row["vector_index"]["reason"] == "vector_worker_unavailable"
    assert "action" not in row["vector_index"]
    assert row["job"]["id"] == job["id"] and row["job"]["uuid"] == job["uuid"]

    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1/media")
    user = SimpleNamespace(id=402)
    app.dependency_overrides[api.get_request_user] = lambda: user
    app.dependency_overrides[api.get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=user.id)
    app.dependency_overrides[api.get_scoped_job_manager] = lambda: source.jobs
    app.dependency_overrides[api.check_rate_limit] = lambda: None
    url = f"/api/v1/media/ingest/jobs/{job['id']}"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.delete(url)).status_code == 403
        user.id = 401
        assert (await client.delete(url)).status_code == 200
        assert (await client.delete(url)).status_code == 400

    row = await read()
    assert row["vector_index"]["activity"] == ("idle" if edited else "cancelled")
    if not edited:
        assert row["vector_index"]["reason"] == "vector_index_cancelled"
        # The new deployment is a new binding, so the owner confirms it from the start.
        fresh = await policy.resolve_vector_offer(source.principal, "ws", "s")
        assert row["vector_index"]["action"] == fresh.action == "initial" and fresh.deployment_id == changed
        payload = fresh.payload(12)
        monkeypatch.setattr("tldw_Server_API.tests.Jobs.workspace_vector_helpers.DEPLOYMENT", changed)
        assert admit(source.jobs, **payload).kind == "created"


async def test_cancelling_dispatched_work_keeps_the_charge_warning(source, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_status as status
    from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire

    source.route.destination = "remote"
    monkeypatch.setattr(status, "read_vector_status_state", Mock(return_value=({}, {}, set())))
    offer = await policy.resolve_vector_offer(source.principal, "ws", "s")
    admit(source.jobs, **offer.payload(11))
    attempt = acquire(source.jobs)
    assert source.jobs.mark_vector_dispatched(attempt)
    rows = source.workspace.list_workspace_sources("ws")
    projection = build_source_status_projection(workspace_id="ws", sources=rows, media_db=source.media, jobs=[])
    assert source.jobs.cancel_job(attempt.job_id, expected_uuid=attempt.job_uuid)
    result = await status.enrich_vector_status(
        source.principal, "ws", rows, projection, media_db=source.media, jm=source.jobs, workspace={},
    )
    index = result["sources"][0]["vector_index"]
    assert index["activity"] == "cancelled" and index["action"] == "retry", index
    assert index["reason"] == "vector_dispatch_uncertain"


async def _index(source, **options):
    """Read the one attached source as the status endpoint does."""
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    rows = source.workspace.list_workspace_sources("ws")
    projection = build_source_status_projection(workspace_id="ws", sources=rows, media_db=source.media, jobs=[])
    result = await status.enrich_vector_status(
        source.principal, "ws", rows, projection, media_db=source.media, jm=source.jobs, workspace={}, **options,
    )
    return result["sources"][0]["vector_index"]


async def test_withheld_offer_keeps_the_sources_own_reason(source, monkeypatch):
    """A receipt may not start paid work, which says nothing about the deployment's settings."""
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    evidence = Mock(return_value=({}, {}, set()))
    monkeypatch.setattr(status, "read_vector_status_state", evidence)
    index = await _index(source, allow_paid=False)
    assert (index["availability"], index["reason"]) == ("needs_indexing", "vector_needs_indexing")
    assert "action" not in index
    snap = (await policy.resolve_vector_offer(source.principal, "ws", "s")).snapshot
    retired = VectorProof(
        snap.media_id, 42, "collection", snap.media_uuid, snap.input_revision,
        source.route.space.space_fingerprint, "job", 1, len(snap.chunks),
        "2026-11-20T00:00:00Z", False, "test", "model", 2,
    )
    evidence.return_value = ({snap.media_id: (42, False)}, {snap.media_id: retired}, set())
    index = await _index(source, allow_paid=False)
    assert (index["availability"], index["reason"]) == ("repair_required", "vector_repair_required")
    assert "action" not in index and "blocked_reason" not in index


async def test_unreadable_row_is_not_reported_as_changed_settings(source, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    monkeypatch.setattr(status, "read_vector_status_state", Mock(return_value=({}, {}, set())))
    monkeypatch.setattr(status, "read_vector_snapshot", Mock(side_effect=RuntimeError("private diagnostic")))
    index = await _index(source)
    assert index == {"availability": "unknown", "activity": "unknown", "reason": "vector_status_unavailable"}


@pytest.mark.parametrize("model,offered", [
    ("nomic-embed-text:latest", True), ("org/model@sha256", True), (":latest", False),
    ("task-embed", True), ("org/task-embed:v1", True),
    ("https://host.invalid/v1", False), ("sk-secret", False), ("Bearer secret", False),
    ("user:pass@10.0.0.5:11434/v1", False), ("Authorization: Bearer abc", False), ("key:sk-abc", False),
    ("org/SK-abc", False),
])
async def test_only_a_plain_label_reaches_the_confirmation(source, monkeypatch, model, offered):
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    source.route.destination = "local"
    source.route.space = replace(source.route.space, model=model)
    monkeypatch.setattr(status, "read_vector_status_state", Mock(return_value=({}, {}, set())))
    index = await _index(source)
    assert index.get("model") == (model if offered else None)
    assert index["reason"] == ("vector_needs_indexing" if offered else "vector_route_unavailable")


async def test_one_chunk_over_the_release_ceiling_has_its_own_reason(source, monkeypatch):
    """The read refuses it before any model is known, for the same reason and remedy."""
    from tldw_Server_API.app.core.Workspaces import vector_status as status

    monkeypatch.setattr(status, "read_vector_status_state", Mock(return_value=({}, {}, set())))
    media_id = source.workspace.list_workspace_sources("ws")[0]["media_id"]
    source.media.process_unvectorized_chunks(media_id, [{"chunk_text": "a" * 32769, "chunk_index": 2}])
    index = await _index(source)
    assert (index["availability"], index["reason"]) == ("unsupported", "vector_chunk_too_long")
    with pytest.raises(ValueError, match="^vector_chunk_too_long$"):
        await policy.resolve_vector_offer(source.principal, "ws", "s")
