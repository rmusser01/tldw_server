"""Media-ingest Jobs routes must bind claims to PostgreSQL's real FORCE policies."""

import json
from urllib.parse import quote

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.media import ingest_jobs
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.fixture
def owned_jobs(pg_restricted_backend, monkeypatch):
    """Reuse the official non-bypass role and unchanged Jobs schema/policies."""
    config = pg_restricted_backend.config
    dsn = "postgresql://{}:{}@{}:{}/{}".format(
        quote(config.pg_user, safe=""),
        quote(config.pg_password, safe=""),
        config.pg_host,
        config.pg_port,
        config.pg_database,
    )
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "1")
    monkeypatch.delenv("JOBS_PG_RLS_ROLE", raising=False)
    monkeypatch.delenv("JOBS_PG_SKIP_SCHEMA_INIT", raising=False)
    manager = JobManager(backend="postgres", db_url=dsn)
    rows = {}
    try:
        for owner in (11, 22):
            JobManager.set_rls_context(is_admin=False, domain_allowlist="media_ingest", owner_user_id=str(owner))
            rows[owner] = manager.create_job(
                domain="media_ingest",
                queue="default",
                job_type="media_ingest_item",
                owner_user_id=str(owner),
                payload={"source": f"private-owner-{owner}.txt", "source_kind": "file", "media_type": "document"},
            )
        JobManager.clear_rls_context()
        yield manager, rows
    finally:
        JobManager.clear_rls_context()


def component_client(manager, principal):
    """Exercise the real route dependency graph with fixed authenticated test claims."""
    app = FastAPI()
    app.include_router(ingest_jobs.router, prefix="/api/v1/media")

    async def user():
        return ingest_jobs.User(id=principal.user_id, username="scope-user", email=None, is_active=True)

    async def claims():
        return principal

    async def rate_limit():
        return None

    app.dependency_overrides[ingest_jobs.get_request_user] = user
    app.dependency_overrides[ingest_jobs.get_auth_principal] = claims
    app.dependency_overrides[ingest_jobs.get_job_manager] = lambda: manager
    app.dependency_overrides[ingest_jobs.check_rate_limit] = rate_limit
    return TestClient(app)


@pytest.mark.parametrize(
    ("actor", "roles", "admin_hint", "target", "expected"),
    [
        (11, ["user"], False, 11, 200),
        (22, ["user"], False, 22, 200),
        (11, ["user"], False, 22, 404),
        (22, ["user"], False, 11, 404),
        (33, ["admin"], False, 11, 200),
        (11, ["user"], True, 22, 404),
    ],
    ids=["alice-own", "bob-own", "alice-foreign", "bob-foreign", "claimed-admin", "untrusted-admin-hint"],
)
def test_media_ingest_status_binds_real_postgres_scope(owned_jobs, actor, roles, admin_hint, target, expected):
    manager, rows = owned_jobs
    principal = AuthPrincipal(kind="user", user_id=actor, roles=roles, permissions=["media.read"], is_admin=admin_hint)
    with component_client(manager, principal) as client:
        response = client.get(f"/api/v1/media/ingest/jobs/{rows[target]['id']}")
    assert response.status_code == expected  # nosec B101 # Real owner/admin positive and reciprocal denials.
    if expected == 200:
        body = response.json()
        assert (
            body["owner_user_id"] == str(target) and body["source"] == f"private-owner-{target}.txt"
        )  # nosec B101 # Actual returned owner/content.
    else:
        assert (
            f"private-owner-{target}.txt" not in response.text
        )  # nosec B101 # Denial must not disclose source metadata.


@pytest.mark.parametrize("actor", [11, 22])
def test_media_ingest_stream_keeps_postgres_actor_in_producer(owned_jobs, monkeypatch, actor):
    """The response task must inherit scope until its final SSE body is drained."""
    manager, rows = owned_jobs
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("JOBS_SSE_TEST_MAX_SECONDS", "0.2")
    monkeypatch.setenv("JOBS_EVENTS_POLL_INTERVAL", "0.02")
    principal = AuthPrincipal(kind="user", user_id=actor, roles=["user"], permissions=["media.read"])
    with component_client(manager, principal) as client:
        response = client.get("/api/v1/media/ingest/jobs/events/stream")
    assert response.status_code == 200  # nosec B101 # Real scoped streaming response.
    data = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    snapshot = next(item for item in data if "jobs" in item)
    assert [job["id"] for job in snapshot["jobs"]] == [rows[actor]["id"]]  # nosec B101 # Owned snapshot is usable.
    events = [item for item in data if "job_id" in item]
    assert events and all(
        item["job_id"] == rows[actor]["id"] for item in events
    )  # nosec B101 # Producer sees only its actor.
    assert f"private-owner-{33-actor}.txt" not in response.text  # nosec B101 # Foreign metadata never enters SSE.


@pytest.mark.asyncio
@pytest.mark.parametrize("termination", ["stop", "cancel"])
@pytest.mark.parametrize("outbox", [False, True], ids=["without-outbox", "with-outbox"])
async def test_trusted_media_worker_completes_other_owners_and_restores_ambient_scope(
    owned_jobs, monkeypatch, termination, outbox
):
    """The real SDK must acquire under service authority, then process as each owner."""
    import asyncio

    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
    from tldw_Server_API.app.services import media_ingest_jobs_worker as worker

    manager, rows = owned_jobs
    with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="other", owner_user_id="11"):
        sentinel = manager.create_job(
            domain="other", queue="default", job_type="untouched", owner_user_id="11", payload={}
        )
    # The outbox opens its own connection independently of the worker manager.
    monkeypatch.setenv("JOBS_DB_URL", manager.db_url)
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "1" if outbox else "0")
    # The fixture already installed the real restricted schema. Reuse its
    # manager so the scope test doesn't run a second migration under load.
    monkeypatch.setattr(worker, "_jobs_manager", lambda: manager)
    seen = []

    async def work(job, _manager, _progress):
        scope = get_scope()
        seen.append((job["owner_user_id"], scope.user_id, scope.is_admin))
        return {"owner": job["owner_user_id"]}

    stop = asyncio.Event()
    running = asyncio.current_task()
    remaining = {row["id"] for row in rows.values()}
    settle = worker._sync_settled_media_job

    async def finish_after_durable_completion(job, outcome, **kwargs):
        # Synchronize on the SDK's acknowledgement instead of blocking the
        # worker loop with two independent PostgreSQL reads every 10 ms.
        await settle(job, outcome, **kwargs)
        remaining.remove(job["id"])
        if not remaining:
            if termination == "cancel":
                running.cancel()
            else:
                stop.set()

    monkeypatch.setattr(worker, "_sync_settled_media_job", finish_after_durable_completion)
    monkeypatch.setattr(worker, "_handle_job_in_scope", work)
    with (
        JobManager.scoped_rls_context(is_admin=False, domain_allowlist="ambient", owner_user_id="999"),
        scoped_context(user_id=999, is_admin=False) as content_scope,
    ):
        before = (
            JobManager._RLS_IS_ADMIN.get(),
            JobManager._RLS_DOMAIN_ALLOWLIST.get(),
            JobManager._RLS_OWNER_USER_ID.get(),
        )
        if termination == "cancel":
            with pytest.raises(asyncio.CancelledError):
                async with asyncio.timeout(5):
                    await worker.run_media_ingest_jobs_worker(stop, worker_id="scope-regression")
        else:
            async with asyncio.timeout(5):
                await worker.run_media_ingest_jobs_worker(stop, worker_id="scope-regression")
        after = (
            JobManager._RLS_IS_ADMIN.get(),
            JobManager._RLS_DOMAIN_ALLOWLIST.get(),
            JobManager._RLS_OWNER_USER_ID.get(),
        )
        assert (
            after == before and get_scope() is content_scope
        )  # nosec B101 # Service authority must not escape its lifetime.
    assert sorted(seen) == [
        ("11", 11, False),
        ("22", 22, False),
    ]  # nosec B101 # Actual handlers retain queued content ownership.
    for owner in (11, 22):
        with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="media_ingest", owner_user_id=str(owner)):
            completed = manager.get_job(rows[owner]["id"])
            events = manager.list_job_events_after(
                job_id=rows[owner]["id"], domain="media_ingest", owner_user_id=str(owner),
                event_types=("job.acquired", "job.completed"),
            )
        expected = ["job.acquired", "job.completed"] if outbox else []
        assert [event["event_type"] for event in events] == expected
        assert (completed["status"], completed["result"]) == (
            "completed",
            {"owner": str(owner)},
        )  # nosec B101 # Real SDK durable completion.
    with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="other", owner_user_id="11"):
        untouched = manager.get_job(sentinel["id"])
    assert untouched == sentinel  # nosec B101 # Worker capability remains limited to its configured domain.


def test_bound_plan_recovers_only_the_owners_published_job_without_writing(owned_jobs, pg_restricted_backend, monkeypatch):
    """A lost submit ACK on PostgreSQL reads the original job under the ordinary user's FORCE policy."""
    from tldw_Server_API.app.api.v1.endpoints.media.collections import _recover_plan_job
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
    from tldw_Server_API.app.core.DB_Management.scope_context import reset_scope, set_scope

    manager, _ = owned_jobs
    monkeypatch.setenv("JOBS_DB_URL", manager.db_url)
    backend = pg_restricted_backend
    token = set_scope(user_id=11)
    try:
        db = CollectionsDatabase.from_backend("11", backend)
        _, rows = db.put_quick_ingest_plan(
            "draft", {"name": "Talks", "kind": "conference"}, [("talk", {"source_url": "https://example.test/talk"})]
        )
        item = rows["talk"]
        key = item.idempotency_key
        db.claim_quick_ingest_source("draft", "talk")
        _, row = db.begin_quick_ingest_dispatch("draft", "talk", transport="jobs", retry_count=0, idempotency_key=key)
        payload = {
            "collection_id": str(item.collection_id),
            "planned_item_id": str(item.id),
            "idempotency_key": key,
            "source_kind": "url",
            "source": item.source_url,
        }
        for owner, queue in (("22", "low"), ("11", "default")):
            with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="media_ingest", owner_user_id=owner):
                job = manager.create_job(
                    domain="media_ingest",
                    queue=queue,
                    job_type="media_ingest_item",
                    owner_user_id=owner,
                    payload=payload,
                    idempotency_key=f"media-collection-url:2:11:{key}",
                )
        with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="other", owner_user_id="22"):
            observed = _recover_plan_job(db, "draft", "talk", row, ingest_jobs.get_job_manager, persist=False)
        assert observed.latest_job_id == str(job["id"])
        assert db.get_quick_ingest_source("draft", "talk").latest_job_id is None
        assert _recover_plan_job(db, "draft", "talk", row, ingest_jobs.get_job_manager).latest_job_id == str(job["id"])
    finally:
        reset_scope(token)
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))


def test_recover_upload_after_postgres_commit_under_owner_scope(owned_jobs, monkeypatch, tmp_path):
    """The submit route can reconcile its own upload under FORCE RLS and return a usable receipt."""
    import tempfile
    from pathlib import Path

    manager, _ = owned_jobs
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("TEST_MODE", "true")

    def lose_receipt(*args, **kwargs):
        raise OSError("post-commit failure")

    monkeypatch.setattr(manager, "_emit_create_side_effects", lose_receipt)
    principal = AuthPrincipal(kind="user", user_id=11, roles=["user"], permissions=["media.create", "media.read"])
    with component_client(manager, principal) as client:
        response = client.post(
            "/api/v1/media/ingest/jobs",
            data={"media_type": "document"},
            files={"files": ("source.txt", b"owned upload", "text/plain")},
        )
    assert response.status_code == 200, response.text
    receipt = response.json()["jobs"][0]
    with JobManager.scoped_rls_context(is_admin=False, domain_allowlist="media_ingest", owner_user_id="11"):
        job = manager.get_job(receipt["id"])
        assert job["uuid"] == receipt["uuid"]
        assert Path(job["payload"]["source"]).read_bytes() == b"owned upload"
