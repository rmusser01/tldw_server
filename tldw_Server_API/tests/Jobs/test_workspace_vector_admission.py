"""Workspace vector admission across queue, process and history boundaries."""

import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from importlib import import_module
from threading import Event
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import CreateJobCommand
from tldw_Server_API.app.core.Jobs.operations.resource import ResourceAdmissionStore
from tldw_Server_API.app.core.workspace_vector_contract import DOMAIN, vector_queue
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import archive, snapshot, sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire, admit, make_command, make_request, vector_manager

USE_SHARED_JOBS_POSTGRES = True
pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]


def test_missing_predecessor_never_authorizes_a_fresh_job(tmp_path, monkeypatch):
    """Even the backend alone must check the predecessor before creation controls."""
    from tldw_Server_API.app.core.Jobs.operations.sqlite import create_job_admission

    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    manager = JobManager(tmp_path / "missing.db", backend="sqlite")
    command = replace(make_command(action="retry", predecessor_uuid=str(uuid4())), priority=5)
    with closing(manager._connect()) as conn:
        outcome = create_job_admission(
            conn,
            command=command,
            resource_request=make_request(command),
            prepare_command=lambda candidate: candidate,
            uuid_value=str(uuid4()),
            now=datetime.now(timezone.utc),
            max_queued_quota=0,
            submits_per_minute_quota=0,
            counters_enabled=False,
        )
    assert not sql(manager, "SELECT uuid FROM jobs", rows=True)
    assert outcome.kind == "request_conflict"


def test_generic_backend_refuses_reserved_queue(vector_manager):
    """A caller bypassing the facade cannot insert an ordinary Job on the route."""
    manager = vector_manager
    operation = import_module(f"tldw_Server_API.app.core.Jobs.operations.{manager.backend}").create_job_admission
    command = CreateJobCommand("media_ingest", "workspace-vector-v1-default", "ordinary", {}, "1", priority=5)
    conn = manager._connect()
    args = (conn, manager._pg_cursor) if manager.backend == "postgres" else (conn,)
    try:
        with pytest.raises(ValueError):
            operation(
                *args,
                command=command,
                uuid_value=str(uuid4()),
                now=datetime.now(timezone.utc),
                max_queued_quota=0,
                submits_per_minute_quota=0,
                counters_enabled=False,
            )
    finally:
        conn.close()


@contextmanager
def transaction(manager):
    """Use the facade's SQL context, including any current owner RLS scope."""
    with closing(manager._connect()) as conn, conn:
        if manager.backend == "postgres":
            with manager._pg_cursor(conn) as cur:
                yield ResourceAdmissionStore(cur, postgres=True)
        else:
            conn.execute("BEGIN IMMEDIATE")
            yield ResourceAdmissionStore(conn)


def pointer(manager):
    return sql(manager, "SELECT * FROM workspace_vector_attempts", rows=True)[0]


def expire(manager):
    sql(manager, "UPDATE job_resource_request_receipts SET expires_at='2000-01-01 00:00:00'")


def test_winning_reservation_survives_queue_change_and_lost_response(vector_manager, monkeypatch):
    manager = vector_manager
    first = admit(manager)
    assert first.kind == "created"
    row = pointer(manager)
    assert (row["job_uuid"], row["media_generation"], row["phase"]) == (first.job["uuid"], 101, "reserved")
    assert (row["authority_uuid"], row["resource_generation"]) == (first.job["resource_authority_uuid"], 1)
    assert first.job["idempotency_key"] is None
    assert admit(manager, source_id="s2").kind == "active_conflict"
    assert admit(manager, offer_revision="f" * 64).kind == "active_conflict"
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "other")
    for expired in (False, True):
        if expired:
            expire(manager)
        before = snapshot(manager)
        replay = admit(manager, base="other", media_generation=202)
        assert replay.kind == "request_replayed"
        assert (replay.job["uuid"], replay.job["queue"]) == (row["job_uuid"], vector_queue("default"))
        assert pointer(manager) == row
        assert snapshot(manager) == before


def test_only_new_work_must_follow_configured_route(vector_manager, monkeypatch):
    manager = vector_manager
    original = replace(make_command(), priority=5)
    first = manager.admit_resource_job(original, request=make_request(original)).job
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "other")
    stale = replace(make_command(owner_user_id="2"), priority=5)
    request = make_request(stale)
    assert manager.admit_resource_job(stale, request=request).kind == "rejected"
    assert manager.admit_resource_job(original, request=make_request(original)).job["uuid"] == first["uuid"]
    moved = replace(stale, queue=vector_queue("other"))
    assert manager.admit_resource_job(moved, request=request).kind == "created"


def test_creation_requires_enabled_compatible_worker_but_replay_does_not(vector_manager, monkeypatch):
    manager = vector_manager
    first = admit(manager)
    manager.withdraw_vector_worker(worker_id="indexer", queue=vector_queue("default"))
    assert admit(manager, owner_user_id="2").kind == "rejected"
    assert admit(manager).job["uuid"] == first.job["uuid"]
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "false")
    assert admit(manager, owner_user_id="2").kind == "rejected"
    assert admit(manager).job["uuid"] == first.job["uuid"]


def test_terminal_history_and_numeric_id_reuse(vector_manager, monkeypatch):
    manager = vector_manager
    first = admit(manager).job
    assert manager.cancel_job(first["id"])
    archive(manager, first)
    foreign = admit(manager, owner_user_id="2").job
    sql(manager, "UPDATE jobs SET id=? WHERE uuid=?", (first["id"], foreign["uuid"]))
    replay = admit(manager)
    assert replay.job["archived"] and replay.job["uuid"] == first["uuid"]
    expire(manager)
    sql(manager, "DELETE FROM jobs_archive WHERE uuid=?", (first["uuid"],))
    replay = admit(manager, media_generation=102)
    assert replay.kind == "request_replayed"
    assert replay.job["uuid"] == first["uuid"] and replay.job["status"] == "cancelled"
    assert replay.job.get("id") is None
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "other")
    retry = dict(action="retry", predecessor_uuid=first["uuid"], media_generation=103)
    successor = admit(manager, base="other", **retry)
    assert successor.kind == "created"
    assert successor.job["resource_generation"] == 2
    assert manager.cancel_job(successor.job["id"])
    assert admit(manager, **retry).job["uuid"] == successor.job["uuid"]
    assert admit(manager, offer_revision="e" * 64, **retry).kind == "request_conflict"
    assert admit(manager).kind == "request_conflict"


@pytest.mark.parametrize("vector_manager", ["postgres"], indirect=True)
@pytest.mark.parametrize("single_update", ["true", "false"])
@pytest.mark.pg_jobs
def test_replay_during_claim_locks_job_before_pointer(vector_manager, monkeypatch, single_update):
    """Pause a real claim between its Job write and its pointer update."""
    manager = vector_manager
    monkeypatch.setenv("JOBS_PG_SINGLE_UPDATE_ACQUIRE", single_update)
    first = admit(manager).job
    claiming = Event()
    resolving = Event()
    execute = ResourceAdmissionStore.execute
    locks = []

    def synchronize(store, statement, values=()):
        if statement.startswith("UPDATE workspace_vector_attempts SET status='processing'"):
            claiming.set()
            assert resolving.wait(15)
        elif "FOR UPDATE" in statement:
            if "FROM jobs WHERE uuid=" in statement:
                locks.append("job")
                resolving.set()
            elif "FROM workspace_vector_attempts" in statement:
                locks.append("pointer")
        return execute(store, statement, values)

    monkeypatch.setattr(ResourceAdmissionStore, "execute", synchronize)
    with ThreadPoolExecutor(max_workers=1) as pool:
        claim = pool.submit(acquire, manager)
        try:
            assert claiming.wait(15)
            replay = admit(manager, media_generation=102)
        finally:
            resolving.set()
        assert claim.result(timeout=15).job_uuid == first["uuid"]
    assert locks[:2] == ["job", "pointer"]
    assert replay.kind == "request_replayed"
    assert replay.job["uuid"] == first["uuid"] and replay.job["status"] == "processing"


@pytest.mark.parametrize("history", ["live", "archive", "pruned"])
def test_lost_terminal_pointer_never_renews_consent(vector_manager, monkeypatch, history):
    manager = vector_manager
    first = admit(manager).job
    assert manager.cancel_job(first["id"])
    if history == "archive":
        archive(manager, first)
    if history == "pruned":
        expire(manager)
        monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "false")
        sql(manager, "UPDATE jobs SET completed_at='2000-01-01' WHERE uuid=?", (first["uuid"],))
        assert manager.prune_jobs(domain=DOMAIN, older_than_days=1) == 1
        assert not sql(manager, "SELECT uuid FROM jobs_archive", rows=True)
    sql(manager, "DELETE FROM workspace_vector_attempts WHERE job_uuid=?", (first["uuid"],))
    if history != "pruned":
        assert admit(manager).kind == "request_conflict"
        expire(manager)
    before = snapshot(manager)
    assert admit(manager, media_generation=102).kind == "request_conflict"
    assert admit(manager, binding_revision="c" * 64, media_generation=103).kind == "request_conflict"
    assert snapshot(manager) == before


def test_archived_failure_allows_only_one_successor(vector_manager, monkeypatch):
    manager = vector_manager
    first = admit(manager).job
    attempt = acquire(manager)
    assert manager.mark_vector_dispatched(attempt)
    assert manager.begin_vector_publication(attempt)
    assert manager.settle_vector_attempt(attempt, published=False)
    monkeypatch.setenv("JOBS_ARCHIVE_BEFORE_DELETE", "true")
    sql(manager, "UPDATE jobs SET completed_at='2000-01-01' WHERE uuid=?", (first["uuid"],))
    assert manager.prune_jobs(domain=DOMAIN, older_than_days=1) == 0
    expire(manager)
    assert manager.prune_jobs(domain=DOMAIN, older_than_days=1) == 1
    replay = admit(manager, media_generation=102)
    assert replay.job["uuid"] == first["uuid"] and replay.job["archived"]
    assert replay.job["status"] == "failed"
    retry = dict(action="retry", predecessor_uuid=first["uuid"])
    successor = admit(manager, **retry, media_generation=103)
    assert successor.kind == "created"
    assert manager.cancel_job(successor.job["id"])
    expire(manager)
    assert admit(manager, **retry, media_generation=104).job["uuid"] == successor.job["uuid"]
    assert admit(manager, **retry, offer_revision="e" * 64, media_generation=105).kind == "request_conflict"


def test_binding_reversion_requires_current_epoch(vector_manager):
    manager = vector_manager
    first = admit(manager).job
    assert manager.cancel_job(first["id"])
    next_epoch = dict(binding_revision="c" * 64, media_generation=102)
    assert admit(manager, **next_epoch).kind == "request_conflict"
    assert admit(manager, action="retry", predecessor_uuid=first["uuid"], **next_epoch).kind == "request_conflict"
    assert admit(manager, predecessor_uuid=first["uuid"]).kind == "request_conflict"
    second = admit(manager, predecessor_uuid=first["uuid"], **next_epoch).job
    assert manager.cancel_job(second["id"])
    assert admit(manager).job["uuid"] == first["uuid"]
    expire(manager)
    assert admit(manager).kind == "request_conflict"
    third = admit(manager, predecessor_uuid=second["uuid"], media_generation=103)
    assert third.kind == "created"
    assert third.job["uuid"] not in (first["uuid"], second["uuid"])


def test_rebuild_names_successful_generation(vector_manager):
    manager = vector_manager
    first = admit(manager).job
    attempt = acquire(manager)
    assert manager.mark_vector_dispatched(attempt)
    assert manager.begin_vector_publication(attempt)
    assert manager.settle_vector_attempt(attempt, published=True)
    successor = dict(predecessor_uuid=first["uuid"], media_generation=102)
    assert admit(manager, action="retry", **successor).kind == "request_conflict"
    assert admit(manager, action="rebuild", generation=1, **successor).kind == "request_conflict"
    assert admit(manager, action="rebuild", generation=101, **successor).kind == "created"


def test_pointer_write_fault_rolls_back_entire_admission(vector_manager, monkeypatch):
    manager = vector_manager
    before = snapshot(manager)
    execute = ResourceAdmissionStore.execute

    def fault(store, statement, values=()):
        result = execute(store, statement, values)
        if "INSERT INTO workspace_vector_attempts" in statement:
            raise RuntimeError("pointer write failed")
        return result

    monkeypatch.setattr(ResourceAdmissionStore, "execute", fault)
    with pytest.raises(RuntimeError, match="pointer write failed"):
        admit(manager)
    assert snapshot(manager) == before
    assert not sql(manager, "SELECT * FROM workspace_vector_attempts", rows=True)
    assert not sql(manager, "SELECT * FROM workspace_vector_epochs", rows=True)


@pytest.mark.parametrize("action,reason", [("pause", "queue_paused"), ("drain", "queue_draining")])
def test_flags_only_block_creation(vector_manager, action, reason):
    manager = vector_manager
    first = admit(manager).job
    manager.set_queue_control(DOMAIN, first["queue"], action)
    refused = admit(manager, owner_user_id="2")
    assert refused.kind == "rejected"
    assert refused.rejection.admission_rejection_reason.value == reason
    assert admit(manager).job["uuid"] == first["uuid"]


def test_encrypted_winning_payload(vector_manager, monkeypatch):
    import base64

    monkeypatch.setenv("JOBS_ENCRYPT_MEDIA_INGEST", "true")
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(b"k" * 32).decode())
    first = admit(vector_manager).job
    assert "_encrypted" in first["payload"]
    assert pointer(vector_manager)["media_generation"] == 101
    assert admit(vector_manager, media_generation=102).job["uuid"] == first["uuid"]


def test_corrupt_receipt_or_pointer_is_not_consent(vector_manager):
    manager = vector_manager
    first = admit(manager).job
    sql(manager, "UPDATE job_resource_request_receipts SET settings_json='{}'")
    with pytest.raises(RuntimeError):
        admit(manager)
    expire(manager)
    sql(manager, "UPDATE workspace_vector_attempts SET media_generation=100")
    with pytest.raises(RuntimeError):
        admit(manager)
    assert pointer(manager)["job_uuid"] == first["uuid"]


def test_scoped_status_and_removal_retention(vector_manager):
    from tldw_Server_API.app.core.Jobs.operations.workspace_vector import (
        mark_vector_removed, prune_vector_attempts, read_vector_attempts,
    )

    manager = vector_manager
    first = admit(manager).job
    scope = dict(owner_user_id="1", workspace_id="w1")
    target = dict(**scope, source_id="s1", job_uuid=first["uuid"])
    with transaction(manager) as store:
        assert read_vector_attempts(store, **scope, source_ids=[]) == {}
        assert read_vector_attempts(store, owner_user_id="2", workspace_id="w1", source_ids=["s1"]) == {}
        assert read_vector_attempts(store, owner_user_id="1", workspace_id="w2", source_ids=["s1"]) == {}
        ids = [f"s{i}" for i in range(1200)]
        found = read_vector_attempts(store, **scope, source_ids=ids)
        assert list(found) == ["s1"] and found["s1"]["job_uuid"] == first["uuid"]
        assert not mark_vector_removed(store, **dict(target, job_uuid=str(uuid4())))
        assert mark_vector_removed(store, **target)
    age = "UPDATE workspace_vector_attempts SET removed_at='2000-01-01', updated_at='2000-01-01'"
    sql(manager, age)
    with transaction(manager) as store:
        assert prune_vector_attempts(store) == 0
    assert manager.cancel_job(first["id"])
    with transaction(manager) as store:
        assert prune_vector_attempts(store) == 0
    assert admit(manager, action="retry", predecessor_uuid=first["uuid"]).kind == "request_conflict"
    expire(manager)
    sql(manager, age)
    assert admit(manager, source_id="s2", media_generation=102).kind == "created"
    with transaction(manager) as store:
        assert prune_vector_attempts(store) == 1
        assert prune_vector_attempts(store) == 0
    assert sql(manager, "SELECT source_id FROM workspace_vector_epochs", rows=True) == [{"source_id": "s2"}]


def _race_successor(backend, database, predecessor, reservation, barrier, results):
    """Use independent processes and connections, never inherited SQLite or PG sessions."""
    manager = JobManager(backend=backend, **{"db_path" if backend == "sqlite" else "db_url": database})
    barrier.wait(timeout=45)
    outcome = admit(manager, action="retry", predecessor_uuid=predecessor, media_generation=reservation)
    results.put((outcome.kind, outcome.job["uuid"], reservation))


def test_process_race_for_one_successor(vector_manager):
    manager = vector_manager
    first = admit(manager).job
    assert manager.cancel_job(first["id"])
    database = manager.db_path if manager.backend == "sqlite" else manager.db_url
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    results = ctx.Queue()
    children = [
        ctx.Process(target=_race_successor, args=(manager.backend, database, first["uuid"], n, barrier, results))
        for n in (102, 103)
    ]
    try:
        for child in children:
            child.start()
        for child in children:
            child.join(60)
            assert child.exitcode == 0
        winner, replay = sorted(results.get(timeout=5) for _ in children)
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join()
        results.close()
    assert (winner[0], replay[0]) == ("created", "request_replayed")
    row = pointer(manager)
    assert row["job_uuid"] == winner[1] == replay[1]
    assert row["media_generation"] == winner[2]
    assert len(snapshot(manager)["jobs"]) == 2


@pytest.mark.pg_jobs
def test_restricted_owner_cannot_read_replace_or_remove_foreign_attempt(jobs_pg_dsn, monkeypatch):
    import psycopg

    from tldw_Server_API.app.core.Jobs.operations.workspace_vector import mark_vector_removed, read_vector_attempts
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip
    from tldw_Server_API.tests.Jobs.workspace_vector_helpers import DEPLOYMENT

    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "true")
    monkeypatch.delenv("JOBS_DISABLE_LEASE_ENFORCEMENT", raising=False)
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "default")
    monkeypatch.setenv("JOBS_ALLOWED_QUEUES_MEDIA_INGEST", "default," + vector_queue("default"))
    seed = JobManager(backend="postgres", db_url=jobs_pg_dsn)
    seed.register_vector_worker(worker_id="indexer", queue=vector_queue("default"), deployment_id=DEPLOYMENT)
    foreign = admit(seed).job
    _, restricted = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(jobs_pg_dsn)
    manager = JobManager(backend="postgres", db_url=restricted)
    with manager.scoped_rls_context(is_admin=False, domain_allowlist=DOMAIN, owner_user_id="2"):
        own = admit(manager, owner_user_id="2")
        assert own.kind == "created" and own.job["uuid"] != foreign["uuid"]
        assert admit(manager, owner_user_id="2").job["uuid"] == own.job["uuid"]
        with transaction(manager) as store:
            scope = dict(owner_user_id="1", workspace_id="w1")
            assert read_vector_attempts(store, **scope, source_ids=["s1"]) == {}
            assert not mark_vector_removed(store, **scope, source_id="s1", job_uuid=foreign["uuid"])
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            admit(manager)
