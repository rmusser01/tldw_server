"""Exercise the mounted Chat endpoints, durable Jobs queue and native publication together."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.Chat import document_generator
from tldw_Server_API.app.core.DB_Management.chacha.document_generation_store import DocumentGenerationStore
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env
from tldw_Server_API.tests.Chat.integration import test_document_store_backends as backends

client = backends.client
owner_databases = backends.owner_databases
API = backends.API
OWNER = {"x-test-owner": "101"}


@pytest.fixture
def jobs(owner_databases, monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_URL", f"sqlite:///{tmp_path}/jobs.db")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    owner = AsyncMock(return_value=owner_databases["101"][0])
    monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_user_id", owner)
    monkeypatch.setenv("AUTH_MODE", "single_user")
    return jobs_manager_from_env()


def payload(databases, *, bulk=False):
    cid = databases["101"][1]
    common = {"provider": "ollama", "model": "local", "async_generation": True}
    if bulk:
        return dict(common, conversation_ids=[cid], document_types=["summary", "timeline"])
    return dict(common, conversation_id=cid, document_type="summary", specific_message="focus", custom_prompt="private")


async def dispatch(jobs):
    from tldw_Server_API.app.core.Chat.document_jobs_worker import run_chat_document_jobs_worker

    stop = asyncio.Event()
    async with asyncio.timeout(15):
        task = asyncio.create_task(run_chat_document_jobs_worker(stop))
        try:
            while not task.done():
                rows = jobs.list_jobs(domain="chat_documents")
                if rows and all(row["status"] in {"completed", "failed", "cancelled"} for row in rows):
                    return rows
                await asyncio.sleep(0.025)
        finally:
            stop.set()
            await task
    raise AssertionError("Worker exited before consuming the queue")


@pytest.mark.parametrize("bulk", [False, True])
async def test_ordinary_worker_publishes_each_public_job_once(client, owner_databases, jobs, bulk, monkeypatch):
    request = payload(owner_databases, bulk=bulk)
    request["api_key"] = "unused-test-value"
    response = await client.post(API + ("/bulk" if bulk else "/generate"), headers=OWNER, json=request)
    assert response.status_code == 200, response.text
    ids = response.json()["job_ids"] if bulk else [response.json()["job_id"]]
    assert len(ids) == (2 if bulk else 1)
    rows = jobs.list_jobs(domain="chat_documents", owner_user_id="101")
    assert len(rows) == 1
    assert "unused-test-value" not in json.dumps(rows[0]["payload"])
    assert "private" not in json.dumps(rows[0]["payload"])
    db = owner_databases["101"][0]
    for job_id in ids:
        status = await client.get(f"{API}/jobs/{job_id}", headers=OWNER)
        assert status.json()["status"] == "pending"
        assert (await client.get(f"{API}/jobs/{job_id}", headers={"x-test-owner": "202"})).status_code == 404
    calls = []

    def generate(**kwargs):
        running = DocumentGenerationStore(db).job(ids[len(calls)])
        calls.append(kwargs)
        assert running["status"] == "in_progress"
        assert kwargs["credentials_resolved"] and kwargs["api_key"] == "local-fixture"
        return "Document " + running["document_type"]

    monkeypatch.setattr(document_generator, "chat_api_call", generate)
    finished = await dispatch(jobs)
    assert finished[0]["status"] == "completed"
    assert len(calls) == len(ids)
    if not bulk:
        assert "private" in calls[0]["messages_payload"][0]["content"]
    for job_id in ids:
        status = (await client.get(f"{API}/jobs/{job_id}", headers=OWNER)).json()
        assert status["status"] == "completed"
        doc = await client.get(f"{API}/{status['document_id']}", headers=OWNER)
        assert doc.json()["content"] == status["result_content"] == "Document " + status["document_type"]
    assert len((await client.get(API, headers=OWNER)).json()["documents"]) == len(ids)


async def test_batch_rolls_back_before_retry(client, owner_databases, jobs, monkeypatch):
    store = DocumentGenerationStore
    original = store.create_job
    calls = []

    def fail_second(self, *args):
        calls.append(args[0])
        if len(calls) == 2:
            raise RuntimeError("mid-batch failure")
        return original(self, *args)

    monkeypatch.setattr(store, "create_job", fail_second)
    body = dict(payload(owner_databases, bulk=True), api_key="ignored")
    rejected = await client.post(f"{API}/bulk", headers=OWNER, json=body)
    assert rejected.status_code == 500
    assert jobs.list_jobs(domain="chat_documents") == []
    with chacha_operation(independent=True):
        assert store(owner_databases["101"][0]).statistics()["total_jobs"] == 0
    accepted = await client.post(f"{API}/bulk", headers=OWNER, json=body)
    assert accepted.status_code == 200, accepted.text
    assert len(set(accepted.json()["job_ids"])) == 2
    assert len(jobs.list_jobs(domain="chat_documents")) == 1


async def test_batch_validation_precedes_storage(client, owner_databases, jobs):
    body = dict(payload(owner_databases, bulk=True), api_key="ignored")
    for overrides in (
        {"document_types": ["summary", "summary"]},
        {"conversation_ids": [1, "1"]},
        {"document_types": ["summary"] * 301},
        {"async_generation": False},
    ):
        response = await client.post(f"{API}/bulk", headers=OWNER, json={**body, **overrides, "api_key": "ignored"})
        assert response.status_code == 422
    assert not jobs.list_jobs(domain="chat_documents")


async def test_upstream_failure_and_cancel_do_not_publish(client, owner_databases, jobs, monkeypatch):
    response = await client.post(f"{API}/bulk", headers=OWNER, json=payload(owner_databases, bulk=True))
    assert response.status_code == 200, response.text
    first, second = response.json()["job_ids"]
    cancelled = await client.delete(f"{API}/jobs/{second}", headers=OWNER)
    assert cancelled.status_code == 200
    calls = []

    def fail(**kwargs):
        calls.append(kwargs["model"])
        raise RuntimeError("private provider diagnostic")

    monkeypatch.setattr(document_generator, "chat_api_call", fail)
    rows = await dispatch(jobs)
    assert calls == ["local"]
    failed = (await client.get(f"{API}/jobs/{first}", headers=OWNER)).json()
    assert failed["status"] == "failed" and failed["error_message"]
    assert "private provider diagnostic" not in str([failed, rows])
    assert (await client.get(f"{API}/jobs/{second}", headers=OWNER)).json()["status"] == "cancelled"
    assert (await client.get(API, headers=OWNER)).json()["documents"] == []


async def test_reclaimed_dispatch_skips_completed_work(client, owner_databases, jobs, monkeypatch):
    """Crash between the native publication commit and the Jobs acknowledgement."""
    from tldw_Server_API.app.core.Chat.document_jobs_worker import handle_document_job

    response = await client.post(f"{API}/generate", headers=OWNER, json=payload(owner_databases))
    assert response.status_code == 200
    claim = jobs.acquire_next_job(domain="chat_documents", queue="default", lease_seconds=60, worker_id="first")
    assert (await handle_document_job(jobs, claim))["completed"] == 1
    assert jobs.release_job(claim["id"], worker_id="first", lease_id=claim["lease_id"], enforce=True)
    monkeypatch.setattr(document_generator, "chat_api_call", lambda **kwargs: pytest.fail("duplicate model call"))
    assert (await dispatch(jobs))[0]["status"] == "completed"
    assert len((await client.get(API, headers=OWNER)).json()["documents"]) == 1


async def test_jobs_cancellation_is_visible_to_public_poll(client, owner_databases, jobs):
    """An operator cancelling a queued dispatch must also settle the public status."""
    response = await client.post(f"{API}/generate", headers=OWNER, json=payload(owner_databases))
    (row,) = jobs.list_jobs(domain="chat_documents")
    assert jobs.cancel_job(row["id"], expected_uuid=row["uuid"])
    status = await client.get(f"{API}/jobs/{response.json()['job_id']}", headers=OWNER)
    assert status.json()["status"] == "cancelled"


async def test_cancellation_while_provider_is_running_blocks_publication(client, owner_databases, jobs, monkeypatch):
    """The native cancellation CAS takes precedence over the blocked provider result."""
    import threading

    response = await client.post(f"{API}/generate", headers=OWNER, json=payload(owner_databases))
    target = f"{API}/jobs/{response.json()['job_id']}"
    started = threading.Event()
    resume = threading.Event()

    def provider(**kwargs):
        started.set()
        assert resume.wait(10)
        return "late result"

    monkeypatch.setattr(document_generator, "chat_api_call", provider)
    runner = asyncio.create_task(dispatch(jobs))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        assert (await client.delete(target, headers=OWNER)).status_code == 200
    finally:
        resume.set()
        await runner
    assert (await client.get(target, headers=OWNER)).json()["status"] == "cancelled"
    assert (await client.get(API, headers=OWNER)).json()["documents"] == []


async def test_queue_refusal_rolls_back_native_jobs(client, owner_databases, jobs, monkeypatch):
    """Queue refusal must not strand an unreported prefix of the batch."""

    def refuse(*args, **kwargs):
        raise RuntimeError("rejected")

    monkeypatch.setattr(type(jobs), "create_job", refuse)
    response = await client.post(f"{API}/bulk", headers=OWNER, json=payload(owner_databases, bulk=True))
    assert response.status_code == 500
    with chacha_operation(independent=True):
        assert DocumentGenerationStore(owner_databases["101"][0]).statistics()["total_jobs"] == 0


async def test_lost_lease_during_staging_rolls_back_publication(client, owner_databases, jobs, monkeypatch):
    """Staging must leave Jobs writable until we commit, and losing the lease discards the draft."""
    from contextlib import contextmanager

    from tldw_Server_API.app.core.Chat.document_jobs_worker import WorkerLeaseLost, handle_document_job

    response = await client.post(f"{API}/generate", headers=OWNER, json=payload(owner_databases))
    public_id = response.json()["job_id"]
    claim = jobs.acquire_next_job(domain="chat_documents", queue="default", lease_seconds=60, worker_id="old")
    lease = jobs.lock_live_lease
    finish = DocumentGenerationStore.finish_attempt
    holding_lease = False

    @contextmanager
    def observe_lease(*args):
        nonlocal holding_lease
        with lease(*args) as live:
            holding_lease = True
            try:
                yield live
            finally:
                holding_lease = False

    def release_after_staging(store, *args):
        # Avoid blocking SQLite on a nested Jobs write if lock ordering regresses.
        assert not holding_lease
        assert finish(store, *args)
        assert jobs.release_job(claim["id"], worker_id="old", lease_id=claim["lease_id"], enforce=True)
        return True

    with monkeypatch.context() as patch:
        patch.setattr(jobs, "lock_live_lease", observe_lease)
        patch.setattr(DocumentGenerationStore, "finish_attempt", release_after_staging)
        with pytest.raises(WorkerLeaseLost):
            await handle_document_job(jobs, claim)
    assert (await client.get(API, headers=OWNER)).json()["documents"] == []
    assert (await client.get(f"{API}/jobs/{public_id}", headers=OWNER)).json()["status"] == "in_progress"
    assert (await dispatch(jobs))[0]["status"] == "completed"
    assert len((await client.get(API, headers=OWNER)).json()["documents"]) == 1


async def test_mixed_batch_rejects_in_band_failures_without_losing_siblings(client, owner_databases, jobs, monkeypatch):
    """Partial content, refusals and error strings must never become published documents."""
    replies = iter(
        [
            {"choices": [{"message": {"content": "First document"}, "finish_reason": "stop"}]},
            "Error: private diagnostic",
            {"choices": [{"message": {"content": "private partial"}, "finish_reason": "length"}]},
            {"choices": [{"message": {"content": "private refusal"}, "finish_reason": "content_filter"}]},
            {"choices": [{"message": {"content": "provider_unavailable"}}]},
            "Final document",
        ]
    )
    monkeypatch.setattr(document_generator, "chat_api_call", lambda **kwargs: next(replies))
    body = payload(owner_databases, bulk=True)
    body["document_types"] = [kind.value for kind in document_generator.DocumentType]
    response = await client.post(f"{API}/bulk", headers=OWNER, json=body)
    assert response.status_code == 200, response.text
    rows = await dispatch(jobs)
    receipts = [
        (await client.get(f"{API}/jobs/{job_id}", headers=OWNER)).json() for job_id in response.json()["job_ids"]
    ]
    assert [item["status"] for item in receipts] == ["completed", *["failed"] * 4, "completed"]
    assert rows[0]["status"] == "failed"
    assert "private" not in str([receipts, rows])
    assert all(item["document_id"] is None and item["error_message"] for item in receipts[1:-1])
    documents = (await client.get(API, headers=OWNER)).json()["documents"]
    assert {document["content"] for document in documents} == {"First document", "Final document"}


async def test_full_batch_admits_every_pair_in_request_order(client, owner_databases, jobs):
    """At the published limit, one queue dispatch must cover all 300 receipts in order."""
    db, first = owner_databases["101"]
    with chacha_operation(independent=True):
        card = db.add_character_card({"name": "Batch source"})
        conversations = [first] + [
            db.add_conversation({"character_id": card, "title": f"Source {n}", "client_id": "101"}) for n in range(49)
        ]
    types = [kind.value for kind in document_generator.DocumentType]
    body = dict(payload(owner_databases, bulk=True), conversation_ids=conversations, document_types=types)
    response = await client.post(f"{API}/bulk", headers=OWNER, json=body)
    assert response.status_code == 200, response.text
    ids = response.json()["job_ids"]
    assert len(set(ids)) == response.json()["total_jobs"] == 300
    (dispatch_row,) = jobs.list_jobs(domain="chat_documents")
    assert dispatch_row["payload"]["generation_ids"] == ids
    with chacha_operation(independent=True):
        store = DocumentGenerationStore(db)
        pairs = []
        for job_id in ids:
            receipt = store.job(job_id)
            assert receipt is not None, job_id
            pairs.append((receipt["conversation_id"], receipt["document_type"]))
    assert pairs == [(cid, kind) for cid in conversations for kind in types]


async def test_bulk_rejects_byok_policy_and_missing_credentials_before_admission(
    client, owner_databases, jobs, monkeypatch
):
    """Bulk admission maps ByokResolutionError and missing API keys without queueing jobs."""
    from tldw_Server_API.app.api.v1.endpoints import chat_documents as routes

    class _PolicyDeniedRuntime:
        def __init__(self, **_kwargs):
            self.closed = False

        async def resolve(self, _provider, **_kwargs):
            raise routes.ByokResolutionError("credential_scope_revoked", "ollama")

        async def close(self):
            self.closed = True

    body = payload(owner_databases, bulk=True)
    with monkeypatch.context() as patch:
        patch.setattr(routes, "ProviderCredentialRuntime", _PolicyDeniedRuntime)
        res = await client.post(f"{API}/bulk", headers=OWNER, json=body)
        assert res.status_code == 403
        assert res.json()["detail"]["error_code"] == "credential_scope_revoked"

    class _MissingKeyRuntime:
        def __init__(self, **_kwargs):
            pass

        async def resolve(self, _provider, **_kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(api_key=None, app_config=None, credentials_resolved=False)

        async def close(self):
            pass

    with monkeypatch.context() as patch:
        patch.setattr(routes, "ProviderCredentialRuntime", _MissingKeyRuntime)
        res = await client.post(f"{API}/bulk", headers=OWNER, json={**body, "provider": "openai", "model": "gpt-4o"})
        assert res.status_code == 503
        assert res.json()["detail"]["error_code"] == "missing_provider_credentials"

    assert jobs.list_jobs(domain="chat_documents") == []


async def test_owner_runtime_revalidates_multi_user_status_and_memberships(monkeypatch):
    """Multi-user workers reject inactive users or revoked team/org memberships and admit active ones."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Chat import document_jobs_worker as worker

    monkeypatch.setattr(worker, "get_settings", lambda: SimpleNamespace(AUTH_MODE="multi_user"))
    state = {"user": {"id": 101, "is_active": True}, "teams": [{"team_id": 7}], "orgs": [{"org_id": 9, "status": "active"}]}

    class _Repo:
        async def get_user_by_id(self, _uid):
            return state["user"]

    monkeypatch.setattr(worker.AuthnzUsersRepo, "from_pool", AsyncMock(return_value=_Repo()))
    monkeypatch.setattr(worker, "list_active_team_memberships_for_user", AsyncMock(side_effect=lambda _u: state["teams"]))
    monkeypatch.setattr(worker, "list_org_memberships_for_user", AsyncMock(side_effect=lambda _u: state["orgs"]))

    rt = await worker._owner_runtime(101, {"team_ids": [7], "org_ids": [9]})
    await rt.close()

    state["user"] = {"id": 101, "is_active": False}
    with pytest.raises(worker.GenerationFailed, match="Document owner unavailable"):
        await worker._owner_runtime(101, {"team_ids": [7], "org_ids": [9]})

    state["user"] = {"id": 101, "is_active": True}
    state["teams"] = []
    with pytest.raises(worker.GenerationFailed, match="Team membership unavailable"):
        await worker._owner_runtime(101, {"team_ids": [7], "org_ids": [9]})

    state["teams"] = [{"team_id": 7}]
    state["orgs"] = [{"org_id": 9, "status": "revoked"}]
    with pytest.raises(worker.GenerationFailed, match="Organization membership unavailable"):
        await worker._owner_runtime(101, {"team_ids": [7], "org_ids": [9]})


@pytest.mark.parametrize("dispatch_status", ["failed", "quarantined"])
async def test_poll_reconciles_failed_or_quarantined_dispatch(client, owner_databases, jobs, dispatch_status):
    """GET /documents/jobs/{id} settles pending items when the backing Jobs dispatch failed or was quarantined."""
    response = await client.post(f"{API}/generate", headers=OWNER, json=payload(owner_databases))
    assert response.status_code == 200
    public_id = response.json()["job_id"]
    (row,) = jobs.list_jobs(domain="chat_documents")
    claim = jobs.acquire_next_job(domain="chat_documents", queue="default", lease_seconds=60, worker_id="w1")
    assert claim["id"] == row["id"]
    jobs.fail_job(
        claim["id"],
        error="permanent failure",
        retryable=False,
        worker_id="w1",
        lease_id=claim["lease_id"],
        enforce=True,
    )
    if dispatch_status == "quarantined":
        with jobs._connect() as conn:
            conn.execute("UPDATE jobs SET status = 'quarantined' WHERE id = ?", (row["id"],))
    polled = await client.get(f"{API}/jobs/{public_id}", headers=OWNER)
    assert polled.status_code == 200
    assert polled.json()["status"] == "failed"


async def test_historical_pending_job_without_dispatch_stays_pollable_and_cancellable(client, owner_databases, jobs):
    """Legacy pending generation_jobs rows lacking dispatch metadata can be polled and cancelled cleanly."""
    db, cid = owner_databases["101"]
    with chacha_operation(independent=True):
        legacy_id = "legacy-job-no-dispatch"
        DocumentGenerationStore(db).create_job(legacy_id, cid, "summary", "ollama", "local", {})
    polled = await client.get(f"{API}/jobs/{legacy_id}", headers=OWNER)
    assert polled.status_code == 200
    assert polled.json()["status"] == "pending"
    cancelled = await client.delete(f"{API}/jobs/{legacy_id}", headers=OWNER)
    assert cancelled.status_code == 200
    assert (await client.get(f"{API}/jobs/{legacy_id}", headers=OWNER)).json()["status"] == "cancelled"
