"""Owner-scoped workspace vector commands on real SQLite and PostgreSQL stores."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workspaces as api
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProof
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.app.core.Workspaces import vector_commands as commands
from tldw_Server_API.app.core.Workspaces import vector_policy as policy
from tldw_Server_API.tests.Jobs.conftest import jobs_pg_dsn  # noqa: F401 -- pytest discovers the imported fixture in this module
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import archive, sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire
from tldw_Server_API.tests.Workspaces import test_workspace_vector_policy

USE_SHARED_JOBS_POSTGRES = True
pytest_plugins = [
    "tldw_Server_API.tests._plugins.authnz_isolated_fixtures",
    "tldw_Server_API.tests.Jobs.workspace_vector_helpers",
]
pytestmark = pytest.mark.asyncio
policy_source = test_workspace_vector_policy.source


@pytest.fixture
def target(policy_source: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Use the policy fixture's live owner, media, workspace and Jobs databases."""
    policy_source.reserve = Mock(side_effect=iter(range(101, 110)))
    monkeypatch.setattr(policy, "_published_generation", lambda owner, media_id: None)
    monkeypatch.setattr(commands, "JobManager", lambda: policy_source.jobs)
    monkeypatch.setattr(commands, "_reserve_generation", policy_source.reserve)
    return policy_source


async def offer(target: SimpleNamespace) -> policy.VectorOffer:
    """Issue a real offer before each simulated user confirmation."""
    return await policy.resolve_vector_offer(target.principal, "ws", "s")


def body(approved: policy.VectorOffer) -> dict:
    """Send only the action-specific public fields."""
    data = {"action": approved.action, "offer_revision": approved.offer_revision}
    if approved.action != "initial":
        data["predecessor_uuid"] = approved.predecessor_uuid
    if approved.action == "rebuild":
        data["generation"] = approved.generation
    return data


async def submit(target: SimpleNamespace, data: dict) -> commands.VectorCommandResult:
    """Invoke the service as the authenticated fixture owner."""
    return await commands.submit_vector_command(target.principal, "ws", "s", data)


async def rejected(target: SimpleNamespace, data: dict, status: int, code: str) -> None:
    """Check the sanitized API error boundary."""
    with pytest.raises(commands.VectorCommandError) as error:
        await submit(target, data)
    assert (error.value.status_code, error.value.code) == (status, code)


async def test_lost_response_and_archived_retry(target: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Historical and expired-current replays need neither a provider nor a new reservation."""
    data = body(await offer(target))
    first = await submit(target, data)
    assert first.outcome == "accepted" and first.active
    job = sql(target.jobs, "SELECT * FROM jobs", rows=True)[0]
    assert target.jobs.cancel_job(job["id"])
    archive(target.jobs, job)
    retry = body(await offer(target))
    assert retry["action"] == "retry" and retry["predecessor_uuid"] == first.job_uuid
    await rejected(target, dict(retry, predecessor_uuid=job["resource_authority_uuid"]), 409, "vector_refresh_required")
    second = await submit(target, retry)
    assert second.outcome == "accepted" and second.job_uuid != first.job_uuid
    target.resolve.side_effect = AssertionError("provider touched during replay")
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "unavailable")
    monkeypatch.setattr(target.jobs, "admit_resource_job", Mock(side_effect=AssertionError("admission")))
    monkeypatch.setattr(target.jobs, "_quota_get", Mock(side_effect=AssertionError("quota")))
    assert await submit(target, data) == commands.VectorCommandResult("replayed", first.job_uuid, False)
    sql(target.jobs, "UPDATE job_resource_request_receipts SET expires_at='2000-01-01'")
    assert await submit(target, retry) == commands.VectorCommandResult("replayed", second.job_uuid, True)
    assert target.reserve.call_count == 2


async def test_completed_pruned_replay_and_rebuild(target: SimpleNamespace) -> None:
    """Publication's version bump is not a content edit; only confirmed loss permits rebuild."""
    initial = await offer(target)
    data = body(initial)
    first = await submit(target, data)
    attempt = acquire(target.jobs)
    assert target.jobs.mark_vector_dispatched(attempt)
    assert target.jobs.begin_vector_publication(attempt)
    assert target.jobs.settle_vector_attempt(attempt, published=True)
    mark_media_as_processed(target.media, initial.snapshot.media_id)
    sql(target.jobs, "UPDATE job_resource_request_receipts SET expires_at='2000-01-01'")
    sql(target.jobs, "DELETE FROM jobs WHERE uuid=?", (first.job_uuid,))
    target.resolve.side_effect = AssertionError("provider touched during replay")
    assert await submit(target, data) == commands.VectorCommandResult("replayed", first.job_uuid, False)
    target.resolve.side_effect = None
    snapshot, _ = await policy.authorized_vector_source(target.principal, "ws", "s")
    target.preflight.return_value = VectorProof(
        snapshot.media_id,
        101,
        "collection",
        snapshot.media_uuid,
        snapshot.input_revision,
        target.route.space.space_fingerprint,
        first.job_uuid,
        attempt.binding.generation,
        len(snapshot.chunks),
        "now",
        False,
        "test",
        "model",
        2,
    )
    rebuild = body(await offer(target))
    assert rebuild["action"] == "rebuild" and rebuild["generation"] == 101
    await rejected(target, dict(rebuild, generation=102), 409, "vector_refresh_required")
    result = await submit(target, rebuild)
    assert result.outcome == "accepted" and result.job_uuid != first.job_uuid
    assert await submit(target, rebuild) == replace(result, outcome="replayed")
    assert target.reserve.call_count == 2


async def test_live_grant_and_content_required_for_replay(target: SimpleNamespace) -> None:
    """Even retained commands aren't grants and must not disclose changed targets."""
    initial = await offer(target)
    data = body(initial)
    await submit(target, data)
    target.resolve.side_effect = AssertionError("provider touched during replay")
    permissions = target.settings.SINGLE_USER_DEFAULT_PERMISSIONS
    target.settings.SINGLE_USER_DEFAULT_PERMISSIONS = []
    await rejected(target, data, 403, "vector_permission_denied")
    target.settings.SINGLE_USER_DEFAULT_PERMISSIONS = permissions
    mid = initial.snapshot.media_id
    target.media.process_unvectorized_chunks(mid, [{"chunk_text": "different", "chunk_index": 2}])
    await rejected(target, data, 409, "vector_refresh_required")
    assert target.media.mark_as_trash(mid)
    await rejected(target, data, 404, "vector_source_unavailable")
    target.reserve.assert_called_once()


async def test_simultaneous_confirmation_converges(target: SimpleNamespace) -> None:
    """A winner appearing during policy resolution must yield replay, not a stale conflict."""
    data = body(await offer(target))
    left, right = await asyncio.gather(submit(target, data), submit(target, data))
    assert sorted([left.outcome, right.outcome]) == ["accepted", "replayed"]
    assert left.job_uuid == right.job_uuid
    assert len(sql(target.jobs, "SELECT uuid FROM jobs", rows=True)) == 1


async def test_stale_disabled_and_unavailable(target: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinguish stale confirmation, feature gate and dependency failures without leaking details."""
    data = body(await offer(target))
    await rejected(target, dict(data, offer_revision="0" * 64), 409, "vector_refresh_required")
    monkeypatch.delenv("WORKSPACE_VECTOR_INDEX_ENABLED")
    await rejected(target, data, 503, "vector_disabled")
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    target.resolve.side_effect = RuntimeError("private credential detail")
    await rejected(target, data, 503, "vector_unavailable")
    target.reserve.assert_not_called()


async def test_api_never_offers_or_accepts_text_that_changed_after_splitting(
    target: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary embedding after an edit hides neither from the status nor from the command that the chunks are old."""
    monkeypatch.setattr(api._service_capabilities, "collect_workspace_service_capabilities", AsyncMock(return_value={}))
    target.route.destination = "remote"
    db = await chacha_db_provider.get_chacha_db_for_owner(401)
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1/workspaces")
    app.dependency_overrides.update({
        api.get_request_user: lambda: SimpleNamespace(id=401), api.get_chacha_db_for_user: lambda: db,
        api.try_get_media_db_for_user: lambda: target.media, api.try_get_workspace_job_manager: lambda: target.jobs,
        get_auth_principal: lambda: target.principal, api.WORKSPACES_READ_RATE_LIMIT: lambda: None,
    })
    for route in api.router.routes:
        if route.path.endswith("/vector-index"):
            for dep in route.dependant.dependencies:
                if hasattr(dep.call, "_tldw_rate_limit_resource"):
                    app.dependency_overrides[dep.call] = lambda: None
    root, headers = "/api/v1/workspaces/ws/sources", {"X-TLDW-Expected-User-ID": "401"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers) as client:
        async def index() -> dict:
            response = await client.get(f"{root}/status")
            assert response.status_code == 200, response.text
            return response.json()["sources"][0]["vector_index"]

        offered = await index()
        assert offered["action"] == "initial"
        command = {"action": "initial", "offer_revision": offered["offer_revision"]}
        media_id = db.workspace_store.get_workspace_source("ws", "s")["media_id"]
        target.media.apply_media_item_update(media_id=media_id, fields={"content": "other text"})
        mark_media_as_processed(target.media, media_id)

        shown = await index()
        assert shown["availability"] == "unsupported"
        assert not shown.get("action") and not shown.get("offer_revision")
        refused = await client.post(f"{root}/s/vector-index", json=command)
        assert refused.status_code == 404, refused.text
        assert "other text" not in refused.text
        assert sql(target.jobs, "SELECT uuid FROM jobs", rows=True) == []
        target.reserve.assert_not_called()


async def test_creation_controls(target: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Quota exhaustion and missing workers are not successful admissions."""
    monkeypatch.setenv("JOBS_QUOTA_SUBMITS_PER_MIN_MEDIA_INGEST_USER_401", "1")
    data = body(await offer(target))
    first = await submit(target, data)
    job = sql(target.jobs, "SELECT id FROM jobs", rows=True)[0]
    assert target.jobs.cancel_job(job["id"])
    retry = body(await offer(target))
    await rejected(target, retry, 429, "vector_quota_exceeded")
    target.jobs.withdraw_vector_worker(worker_id="indexer", queue=vector_queue("default"))
    await rejected(target, retry, 503, "vector_worker_unavailable")
    assert await submit(target, data) == commands.VectorCommandResult("replayed", first.job_uuid, False)
    assert len(sql(target.jobs, "SELECT uuid FROM jobs", rows=True)) == 1


async def test_free_recheck(target: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Match exact proof and generation without Jobs, provider resolution or reservation."""
    from tldw_Server_API.app.core.Workspaces import vector_recheck

    snapshot, added = await policy.authorized_vector_source(target.principal, "ws", "s")
    proof = VectorProof(
        snapshot.media_id,
        11,
        "collection",
        snapshot.media_uuid,
        snapshot.input_revision,
        target.route.space.space_fingerprint,
        "00000000-0000-0000-0000-000000000001",
        1,
        len(snapshot.chunks),
        "now",
        True,
        "test",
        "model",
        2,
    )
    revision = policy.recheck_revision("401", "ws", "s", snapshot, added, proof)
    data = {"action": "recheck", "offer_revision": revision, "generation": 11}
    check = Mock(return_value=proof)
    observed_root = object()
    monkeypatch.setattr(vector_recheck, "read_recheck_candidate", lambda owner, media_id: (proof, observed_root))
    monkeypatch.setattr(vector_recheck, "recheck_vectors", check)
    monkeypatch.setattr(commands, "JobManager", Mock(side_effect=AssertionError("paid Jobs")))
    target.resolve.side_effect = AssertionError("provider")
    await rejected(target, dict(data, generation=12), 409, "vector_refresh_required")
    await rejected(target, dict(data, offer_revision="0" * 64), 409, "vector_refresh_required")
    assert await submit(target, data) == commands.VectorCommandResult("checked", None, False)
    check.assert_called_once_with("401", snapshot, proof, observed_root=observed_root)
    check.side_effect = ValueError("vector_refresh_required")
    await rejected(target, data, 409, "vector_refresh_required")
    check.side_effect = RuntimeError("vector_recheck_unavailable")
    await rejected(target, data, 503, "vector_unavailable")
    target.reserve.assert_not_called()
