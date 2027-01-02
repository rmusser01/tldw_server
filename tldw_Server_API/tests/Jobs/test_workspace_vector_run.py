"""Real, lease-enforced workspace vector execution on both Jobs backends."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.DB_Management.media_db.repositories.chunks_repository import VectorChunk, VectorSnapshot
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorSpace
from tldw_Server_API.app.core.DB_Management.media_vector_publication import PublicationOutcome
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context, llm_call_context
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.app.core.Workspaces.vector_provider import VectorRequestRefused
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import DEPLOYMENT, acquire, admit
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


def test_redelivery_does_not_restart_execution_budget(vector_manager):
    manager = vector_manager
    admit(manager)
    first = acquire(manager)
    sql(manager, "UPDATE jobs SET started_at='2000-01-01', leased_until='2000-01-02' WHERE uuid=?", (first.job_uuid,))
    assert manager.recover_expired_lease(first.job_id, first.lease_id)
    second = acquire(manager)
    assert str(manager.get_job(second.job_id)["started_at"]).startswith("2000-01-01")


@pytest.fixture
def runtime(vector_manager, monkeypatch):
    from tldw_Server_API.app.core.Workspaces import vector_execution as run

    manager = vector_manager
    job = admit(manager).job
    assert job is not None
    attempt = acquire(manager)
    texts = ["alpha", "beta", "gamma"]
    snapshot = VectorSnapshot(
        1, manager.get_job(job["id"])["payload"]["media_uuid"], 1, "rev",
        tuple(VectorChunk(i, text, None, None) for i, text in enumerate(texts)),
    )
    route = SimpleNamespace(
        space=VectorSpace("test", "test", 2, "b" * 64), revision="r",
        max_batch_chunks=2, max_batch_bytes=500, timeout_seconds=60, validate_text=lambda text: None,
    )
    committed = PublicationOutcome(True, 101, 3)
    state = SimpleNamespace(
        route=route, attempt=attempt, run=run, manager=manager, committed=committed,
        validate=AsyncMock(return_value=route), recover=Mock(return_value=committed),
        publish=Mock(return_value=committed), prepare=Mock(), snapshot=AsyncMock(return_value=snapshot),
    )

    async def provider(current, batch, *, before_send):
        await before_send()
        context = current_llm_call_context()
        scope = get_scope()
        assert scope is not None and context.user_id == scope.user_id == 1
        assert not scope.is_admin and not context.exempt and not context.prechecked
        assert context.provider_credentials is None
        assert not manager._RLS_IS_ADMIN.get() and manager._RLS_OWNER_USER_ID.get() == "1"
        receipt = manager.read_vector_attempts(owner_user_id="1", workspace_id="w1", source_ids=["s1"])
        assert receipt["s1"]["phase"] == "dispatched"
        return [[1.0, 0.0] for _ in batch]

    state.embed = AsyncMock(side_effect=provider)
    monkeypatch.setattr(run, "load_vector_snapshot", state.snapshot)
    monkeypatch.setattr(run, "validate_vector_attempt", state.validate)
    monkeypatch.setattr(run, "embed_approved_batch", state.embed)
    monkeypatch.setattr(run, "prepare_publication", state.prepare)
    monkeypatch.setattr(run, "publish_vectors", state.publish)
    monkeypatch.setattr(run, "recover_publication", state.recover)
    monkeypatch.setattr(run, "vector_deployment_id", lambda: DEPLOYMENT)
    return state


async def test_batches_are_owner_scoped_and_success_is_not_repeated(runtime):
    r = runtime
    with scoped_context(user_id=99, is_admin=True), llm_call_context(
        exempt=True, user_id=99, provider_credentials=object(), prechecked=True,
    ):
        assert await r.run.execute_vector_attempt(r.attempt, manager=r.manager) == r.committed
        scope = get_scope()
        assert scope is not None and scope.user_id == 99 and current_llm_call_context().exempt
    assert await r.run.execute_vector_attempt(r.attempt, manager=r.manager) is None
    assert [call.args[1] for call in r.embed.await_args_list] == [["alpha", "beta"], ["gamma"]]
    initial, *checkpoints = r.validate.await_args_list
    assert not initial.kwargs.get("prepared")
    assert len(checkpoints) == 5 and all(call.kwargs["prepared"] for call in checkpoints)
    assert r.publish.call_count == 1
    assert r.manager.get_job(r.attempt.job_id)["status"] == "completed"


@pytest.mark.parametrize("reason", ["cancel", "lease", "membership", "invalid", "timeout", "ambiguous", "withdraw"])
async def test_no_later_disclosure_or_publication(runtime, reason, monkeypatch):
    r = runtime
    manager, attempt = r.manager, r.attempt
    if reason == "timeout":
        # Keep database latency out of the simulated provider timeout. Expire
        # the real asyncio deadline only once the dispatch marker has landed.
        deadline = asyncio.timeout(None)
        timeout = asyncio.timeout
        monkeypatch.setattr(
            asyncio, "timeout", lambda delay: deadline if delay == r.route.timeout_seconds else timeout(delay),
        )

    async def interrupted(route, texts, *, before_send):
        await before_send()
        if reason == "cancel":
            manager.cancel_job(attempt.job_id, expected_uuid=attempt.job_uuid)
        elif reason == "lease":
            sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (attempt.job_uuid,))
        elif reason == "membership":
            r.validate.side_effect = PermissionError("private info")
        elif reason == "invalid":
            return [[0, 0]] * len(texts)
        elif reason == "timeout":
            deadline.reschedule(asyncio.get_running_loop().time())
            await asyncio.sleep(0)
        elif reason == "withdraw":
            manager.withdraw_vector_worker(worker_id="indexer", queue=vector_queue("default"))
        else:
            raise ConnectionError("private info")
        return [[1, 2]] * len(texts)

    r.embed.side_effect = interrupted
    assert await r.run.execute_vector_attempt(attempt, manager=manager) is None
    assert r.embed.await_count == 1
    r.publish.assert_not_called()
    job = manager.get_job(attempt.job_id)
    assert job["status"] == {"cancel": "cancelled", "lease": "processing", "withdraw": "processing"}.get(reason, "failed")
    assert "private info" not in str(job)
    # The first batch was sent, so whatever stops the run may still have cost money.
    if job["status"] == "failed":
        assert job["error_code"] == "workspace_vector_dispatch_uncertain"


@pytest.mark.parametrize("batch", [1, 2])
async def test_refusal_before_a_request_claims_only_earlier_charges(runtime, batch):
    """An egress or policy denial sends nothing, even though the attempt is already marked dispatched."""
    r = runtime
    calls = []

    async def refuse(route, texts, *, before_send):
        await before_send()
        calls.append(texts)
        if len(calls) == batch:
            raise VectorRequestRefused("vector_request_refused")
        return [[1, 2]] * len(texts)

    r.embed.side_effect = refuse
    assert await r.run.execute_vector_attempt(r.attempt, manager=r.manager) is None
    assert len(calls) == batch
    job = r.manager.get_job(r.attempt.job_id)
    assert job["status"] == "failed"
    assert job["error_code"] == (
        "workspace_vector_attempt_failed" if batch == 1 else "workspace_vector_dispatch_uncertain"
    )


@pytest.mark.parametrize("error", [TimeoutError, LookupError, ValueError])
async def test_failure_between_paid_batches_keeps_the_charge_warning(runtime, error):
    r = runtime

    async def paid(route, texts, *, before_send):
        await before_send()
        r.validate.side_effect = error("private info")
        return [[1, 2]] * len(texts)

    r.embed.side_effect = paid
    await r.run.execute_vector_attempt(r.attempt, manager=r.manager)
    assert r.embed.await_count == 1
    assert r.manager.get_job(r.attempt.job_id)["error_code"] == "workspace_vector_dispatch_uncertain"


async def test_presence_loss_before_dispatch_leaves_reservation_recoverable(runtime):
    r = runtime
    r.manager.withdraw_vector_worker(worker_id="indexer", queue=vector_queue("default"))
    await r.run.execute_vector_attempt(r.attempt, manager=r.manager)
    r.embed.assert_not_called()
    job = r.manager.get_job(r.attempt.job_id)
    assert job["status"] == "processing"
    sql(r.manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (r.attempt.job_uuid,))
    assert r.manager.recover_expired_lease(r.attempt.job_id, r.attempt.lease_id)
    assert r.manager.get_job(r.attempt.job_id)["status"] == "queued"


@pytest.mark.parametrize("batch_size", [2, 32])
async def test_generation_superseded_during_first_call_stops_next_call_or_cutoff(runtime, batch_size):
    r = runtime
    r.route.max_batch_chunks = batch_size
    calls: list[list[str]] = []

    async def validate(attempt, snapshot, *, payload, prepared=False):
        if prepared and calls:
            raise ValueError("superseded")
        return r.route

    async def supersede(route, texts, *, before_send):
        await before_send()
        calls.append(texts)
        return [[1, 2]] * len(texts)

    r.validate.side_effect = validate
    r.embed.side_effect = supersede
    await r.run.execute_vector_attempt(r.attempt, manager=r.manager)
    assert len(calls) == 1
    r.publish.assert_not_called()
    assert r.manager.get_job(r.attempt.job_id)["status"] == "failed"


async def test_expired_original_budget_denies_first_call(runtime):
    r = runtime
    sql(r.manager, "UPDATE jobs SET started_at='2000-01-01' WHERE uuid=?", (r.attempt.job_uuid,))
    await r.run.execute_vector_attempt(r.attempt, manager=r.manager)
    r.embed.assert_not_called()
    job = r.manager.get_job(r.attempt.job_id)
    assert job["status"] == "failed"
    assert job["error_code"] == "workspace_vector_deadline"


async def test_cancellation_while_waiting_for_quota_stops_transport(runtime):
    r = runtime
    sends = []

    async def after_quota(route, texts, *, before_send):
        r.manager.cancel_job(r.attempt.job_id, expected_uuid=r.attempt.job_uuid)
        await before_send()
        sends.append(texts)
        return [[1, 2]] * len(texts)

    r.embed.side_effect = after_quota
    await r.run.execute_vector_attempt(r.attempt, manager=r.manager)
    assert r.embed.await_count == 1 and not sends
    assert r.manager.get_job(r.attempt.job_id)["status"] == "cancelled"
    r.publish.assert_not_called()


async def test_cutoff_rechecks_permissions_after_last_batch(runtime):
    r = runtime
    r.route.max_batch_chunks = 32

    async def revoke(route, texts, *, before_send):
        await before_send()
        r.validate.side_effect = PermissionError()
        return [[1, 2]] * len(texts)

    r.embed.side_effect = revoke
    await r.run.execute_vector_attempt(r.attempt, manager=r.manager)
    assert r.embed.await_count == 1
    r.publish.assert_not_called()
    job = r.manager.get_job(r.attempt.job_id)
    assert (job["status"], job["error_code"]) == ("failed", "workspace_vector_dispatch_uncertain")


@pytest.mark.parametrize("committed", [True, False])
async def test_recovery_only_uses_journal(runtime, committed):
    r = runtime
    manager, attempt = r.manager, r.attempt
    assert manager.mark_vector_dispatched(attempt)
    if committed:
        assert manager.begin_vector_publication(attempt)
    sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (attempt.job_uuid,))
    lease = manager.acquire_vector_reconciliation(
        worker_id="indexer", queue=vector_queue("default"), deployment_id=DEPLOYMENT,
    )
    replacement = replace(attempt, lease_id=lease["lease_id"])
    r.recover.return_value = PublicationOutcome(committed, 101, 3 if committed else 0)
    await r.run.execute_vector_attempt(replacement, manager=manager, reconciliation=True)
    assert manager.get_job(attempt.job_id)["status"] == ("completed" if committed else "failed")
    r.embed.assert_not_called()
    r.validate.assert_not_called()
    r.snapshot.assert_not_called()
    r.recover.assert_called_once()


async def test_uncertain_publication_stays_protected_until_storage_returns(runtime):
    r = runtime
    r.publish.side_effect = OSError("private info")
    r.recover.side_effect = OSError("storage unavailable")
    assert await r.run.execute_vector_attempt(r.attempt, manager=r.manager) is None
    assert r.manager.get_job(r.attempt.job_id)["status"] == "processing"
    assert await r.run.execute_vector_attempt(r.attempt, manager=r.manager) is None
    assert r.embed.await_count == 2
    r.publish.assert_called_once()
