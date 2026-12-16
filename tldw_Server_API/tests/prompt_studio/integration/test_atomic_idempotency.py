"""Atomic Prompt Studio create and retry through independent database sessions."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError
from uuid import uuid4

import pytest
from fastapi import HTTPException, Request

from tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps import get_security_config
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_optimization as optimizations,
)
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_projects as projects,
)
from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
    prompt_studio_prompts as prompts,
)
from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.jobs_adapter import PromptStudioJobsAdapter

pytestmark = pytest.mark.integration
ACTOR = "test-user-123"


def _sources(db, owner=ACTOR):
    project = db.create_project("source-" + uuid4().hex, user_id=owner)
    prompt = db.create_prompt(project_id=project["id"], name="source")
    case = db.create_test_case(
        project_id=project["id"], name="case", inputs={"q": "a"}, expected_outputs={"answer": "a"}
    )
    return project["id"], prompt["id"], case["id"]


def _submit(db, kind, key, name, sources, actor=ACTOR):
    project, initial, case = sources
    kwargs = {
        "db": db,
        "idempotency_key": key,
        "user_context": {"user_id": actor, "is_admin": False, "client_id": db.client_id},
    }
    request = Request({"type": "http", "headers": []})
    if kind == "project":
        response = asyncio.run(projects.create_project(projects.ProjectCreate(name=name), request, **kwargs))
        return response.data.id, None
    if kind == "prompt":
        data = prompts.PromptCreate(project_id=project, name=name, system_prompt="Summarize", user_prompt="{{q}}")
        response = asyncio.run(prompts.create_prompt(data, security_config=get_security_config(), **kwargs))
        return response.data.id, None
    data = optimizations.OptimizationCreate(
        project_id=project,
        initial_prompt_id=initial,
        name=name,
        test_case_ids=[case],
        optimization_config={"optimizer_type": "iterative", "max_iterations": 2, "target_metric": "accuracy"},
    )
    response = asyncio.run(
        optimizations.create_optimization(data, request, security_config=get_security_config(), **kwargs)
    )
    return response.data["optimization"]["id"], response.data["job_id"]


def _created(db, kind, project, actor=ACTOR):
    if kind == "project":
        rows = db.list_projects(user_id=actor)["projects"]
    elif kind == "prompt":
        rows = db.list_prompts(project)["prompts"]
    else:
        rows = db.list_optimizations(project_id=project)["optimizations"]
    return {r["id"] for r in rows if r["name"].startswith("submit-")}


@pytest.fixture
def jobs(monkeypatch):
    receipts = {}

    def create(self, **kwargs):
        key = kwargs.get("idempotency_key") or uuid4().hex
        return receipts.setdefault(key, {"uuid": uuid4().hex, **kwargs})

    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", create)
    return receipts


@pytest.mark.parametrize("kind", ["project", "prompt", "optimization"])
def test_different_names_one_commit_across_sessions(prompt_studio_dual_backend_db, monkeypatch, jobs, kind):
    _, db = prompt_studio_dual_backend_db
    other = PromptStudioDatabase(db.db_path_str, db.client_id, backend=db.backend)
    sources, key = _sources(db), uuid4().hex
    start, overlap = Barrier(2), Barrier(2)

    def worker(session, suffix):
        start.wait(timeout=10)
        try:
            return _submit(session, kind, key, "submit-" + suffix, sources)
        finally:
            session.close_connection()

    lookup = PromptStudioDatabase.lookup_idempotency

    def read_together(*args, **kwargs):
        found = lookup(*args, **kwargs)
        # Old unlocked readers both observe a miss. A serialized reader
        # necessarily proceeds alone before the other can see its commit.
        if found is None:
            try:
                overlap.wait(timeout=0.4)
            except BrokenBarrierError:
                pass
        return found

    try:
        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as workers:
            patch.setattr(PromptStudioDatabase, "lookup_idempotency", read_together)
            left = workers.submit(worker, db, "a")
            right = workers.submit(worker, other, "b")
            first, second = left.result(timeout=20), right.result(timeout=20)
        assert first == second == _submit(other, kind, key, "submit-replay", sources)
        assert _created(db, kind, sources[0]) == {first[0]}
        if kind == "optimization":
            assert len(jobs) == 1 and first[1]
    finally:
        other.close()


@pytest.mark.parametrize("kind", ["project", "prompt", "optimization"])
def test_mapping_failure_rolls_back_then_retry_is_durable(prompt_studio_dual_backend_db, monkeypatch, jobs, kind):
    _, db = prompt_studio_dual_backend_db
    sources, key = _sources(db), uuid4().hex

    def abort(*args, **kwargs):
        raise DatabaseError("mapping storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(db, "record_idempotency", abort)
        with pytest.raises(HTTPException) as error:
            _submit(db, kind, key, "submit-failed", sources)
    assert error.value.status_code == 500
    assert _created(db, kind, sources[0]) == set()
    assert not jobs
    result = _submit(db, kind, key, "submit-winner", sources)
    db.close_connection()
    assert _submit(db, kind, key, "submit-retry", sources) == result
    assert _created(db, kind, sources[0]) == {result[0]}


@pytest.mark.parametrize("kind", ["project", "prompt", "optimization"])
def test_owner_and_project_scopes(prompt_studio_dual_backend_db, jobs, kind):
    _, db = prompt_studio_dual_backend_db
    a, b = _sources(db), _sources(db, "other")
    key = uuid4().hex
    first = _submit(db, kind, key, "submit-a", a)
    second = _submit(db, kind, key, "submit-b", b, "other")
    assert first[0] != second[0]
    if kind != "project":
        c = _sources(db)
        third = _submit(db, kind, key, "submit-c", c)
        assert third[0] != first[0]
        assert _submit(db, kind, key, "submit-d", c) == third
    assert _submit(db, kind, key, "submit-again", a) == first


def test_dispatch_retry_uses_original_snapshot_and_job(prompt_studio_dual_backend_db, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    sources, key = _sources(db), uuid4().hex
    project = sources[0]
    replacement = db.create_prompt(project_id=project, name="replacement")
    case = db.create_test_case(project_id=project, name="other", inputs={"q": "b"}, expected_outputs={"answer": "b"})
    retry = (project, replacement["id"], case["id"])
    enqueue = PromptStudioJobsAdapter.create_job

    def fail(*args, **kwargs):
        raise RuntimeError("no acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(PromptStudioJobsAdapter, "create_job", fail)
        with pytest.raises(HTTPException) as pending:
            _submit(db, "optimization", key, "submit-first", sources)
    assert pending.value.status_code == 503
    enqueued = []

    def lose_ack(*args, **kwargs):
        enqueued.append(enqueue(*args, **kwargs))
        raise RuntimeError("job committed but acknowledgement lost")

    with monkeypatch.context() as patch:
        patch.setattr(PromptStudioJobsAdapter, "create_job", lose_ack)
        with pytest.raises(HTTPException) as pending:
            _submit(db, "optimization", key, "submit-second", retry)
    assert pending.value.status_code == 503
    monkeypatch.setenv("PROMPT_STUDIO_JOBS_QUEUE", "high")
    result = _submit(db, "optimization", key, "submit-third", retry)
    (job,) = enqueued
    payload = json.loads(job["payload"]) if isinstance(job["payload"], str) else job["payload"]
    assert result == (payload["optimization_id"], str(job["uuid"]))
    assert payload["initial_prompt_id"] == sources[1]
    assert payload["test_case_ids"] == [sources[2]]
    assert _created(db, "optimization", project) == {result[0]}
    monkeypatch.setattr(PromptStudioJobsAdapter, "create_job", fail)
    assert _submit(db, "optimization", key, "submit-replay", sources) == result


def test_cancelled_dispatch_pending_replay_does_not_enqueue(prompt_studio_dual_backend_db, jobs, monkeypatch):
    _, db = prompt_studio_dual_backend_db
    sources, key = _sources(db), uuid4().hex

    def unavailable(*args, **kwargs):
        raise RuntimeError("queue unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(PromptStudioJobsAdapter, "create_job", unavailable)
        with pytest.raises(HTTPException) as pending:
            _submit(db, "optimization", key, "submit-first", sources)
    assert pending.value.status_code == 503
    optimization_id = pending.value.detail["optimization_id"]
    db.update_optimization(optimization_id, {"status": "cancelled"})
    assert _submit(db, "optimization", key, "submit-retry", sources) == (optimization_id, None)
    assert not jobs


def test_same_name_fallback_binds_existing_project(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    sources, key = _sources(db), uuid4().hex
    existing = db.create_project("submit-existing", user_id=ACTOR)
    assert _submit(db, "project", key, "submit-existing", sources) == (existing["id"], None)
    assert db.lookup_idempotency("project", key, ACTOR) == existing["id"]
    assert _submit(db, "project", key, "submit-new", sources) == (existing["id"], None)


def test_deleted_legacy_prompt_key_only_blocks_its_original_project(prompt_studio_dual_backend_db):
    """An unscoped pre-upgrade key still belongs to the original prompt's project."""
    _, db = prompt_studio_dual_backend_db
    original, other, key = _sources(db), _sources(db), uuid4().hex
    db.record_idempotency("prompt", key, original[1], ACTOR)
    assert db.delete_prompt(original[1])

    with pytest.raises(HTTPException) as error:
        _submit(db, "prompt", key, "submit-deleted", original)
    assert error.value.status_code == 409
    assert not _created(db, "prompt", original[0])

    created = _submit(db, "prompt", key, "submit-other", other)
    assert _submit(db, "prompt", key, "submit-replay", other) == created
    assert _created(db, "prompt", other[0]) == {created[0]}
    assert db.lookup_idempotency("prompt", key, ACTOR) == original[1]


def test_missing_legacy_prompt_cannot_establish_project_scope(prompt_studio_dual_backend_db):
    """An absent row cannot prove the old key belongs to another project."""
    _, db = prompt_studio_dual_backend_db
    original, other, key = _sources(db), _sources(db), uuid4().hex
    db.record_idempotency("prompt", key, original[1], ACTOR)
    assert db.delete_prompt(original[1], hard_delete=True)

    with pytest.raises(HTTPException) as error:
        _submit(db, "prompt", key, "submit-unknown", other)
    assert error.value.status_code == 409
    assert not _created(db, "prompt", other[0])


def test_legacy_scope_checks_and_conflicting_receipts(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    a, b, key = _sources(db), _sources(db), uuid4().hex
    db.record_idempotency("prompt", key, a[1], ACTOR)
    assert _submit(db, "prompt", key, "submit-legacy", a) == (a[1], None)
    second = _submit(db, "prompt", key, "submit-new", b)
    assert second[0] != a[1]
    assert _submit(db, "prompt", key, "submit-another", b) == second
    with pytest.raises(DatabaseError):
        db.record_idempotency("prompt", key, b[1], ACTOR)
    assert db.lookup_idempotency("prompt", key, ACTOR) == a[1]
    db.record_idempotency("project", key, a[0], "other")
    with pytest.raises(HTTPException) as error:
        _submit(db, "project", key, "submit-wrong-owner", b, "other")
    assert error.value.status_code == 409
    assert not _created(db, "project", b[0], "other")


@pytest.mark.parametrize("ordinary_first", [True, False])
def test_shared_optimization_key_rejects_switching_bootstrap(prompt_studio_dual_backend_db, ordinary_first):
    _, db = prompt_studio_dual_backend_db
    from tldw_Server_API.tests.prompt_studio.integration.test_bootstrap_holdout_admission import launch, seed

    data, key = seed(db), uuid4().hex
    ordinary = {
        **data,
        "optimization_config": {"optimizer_type": "iterative", "max_iterations": 2, "target_metric": "accuracy"},
    }
    first, second = (ordinary, data) if ordinary_first else (data, ordinary)
    accepted = asyncio.run(launch(db, first, key))
    with pytest.raises(HTTPException) as error:
        asyncio.run(launch(db, second, key))
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "idempotency_conflict"
    assert asyncio.run(launch(db, first, key))["optimization"]["id"] == accepted["optimization"]["id"]
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ordinary_first", [True, False])
async def test_shared_optimization_key_rejects_switching_ablation(
    prompt_studio_dual_backend_db, monkeypatch, jobs, ordinary_first
):
    from tldw_Server_API.tests.prompt_studio.integration import test_ablation_admission as ablation
    from tldw_Server_API.tests.prompt_studio.integration.test_bootstrap_holdout_admission import launch

    _, db = prompt_studio_dual_backend_db
    monkeypatch.setenv("TLDW_PS_ABLATION_ENABLED", "true")
    data, key = ablation.selection(db), uuid4().hex
    preview = await ablation.preview(db, data)
    ordinary = {
        "project_id": data["project_id"],
        "initial_prompt_id": data["initial_prompt_id"],
        "test_case_ids": data["test_case_ids"],
        "optimization_config": {"optimizer_type": "iterative", "max_iterations": 2, "target_metric": "accuracy"},
    }

    async def submit(use_ordinary):
        if use_ordinary:
            return await launch(db, ordinary, key)
        return await ablation.launch(db, data, preview, key)

    accepted = await submit(ordinary_first)
    with pytest.raises(HTTPException) as error:
        await submit(not ordinary_first)
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "idempotency_conflict"
    assert (await submit(ordinary_first))["optimization"]["id"] == accepted["optimization"]["id"]
    assert db.list_optimizations(project_id=data["project_id"])["pagination"]["total"] == 1
    assert len(jobs) == 1


def test_committed_project_keys_follow_postgres_tenant_policy(pg_restricted_backend):
    """Two Studio tenants can use one project key with independent receipts."""
    from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import ensure_prompt_studio_rls

    assert ensure_prompt_studio_rls(pg_restricted_backend)
    key = uuid4().hex
    first = PromptStudioDatabase(":memory:", "first", backend=pg_restricted_backend)
    second = PromptStudioDatabase(":memory:", "second", backend=pg_restricted_backend)
    try:
        first_sources = _sources(first, "first")
        second_sources = _sources(second, "second")
        left = _submit(first, "project", key, "submit-left", first_sources, "first")
        first.close_connection()
        right = _submit(second, "project", key, "submit-right", second_sources, "second")
        assert right != left
        assert second.lookup_idempotency("project", key, "first") is None
        second.close_connection()
        assert _submit(first, "project", key, "submit-again", first_sources, "first") == left
        assert first.lookup_idempotency("project", key, "second") is None
    finally:
        first.close()
        second.close()
