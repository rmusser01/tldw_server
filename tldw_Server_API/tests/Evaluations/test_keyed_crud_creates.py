"""Exercise the mounted create APIs against independent native database connections."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_crud as crud
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_datasets as datasets
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service as services

SAMPLE = {"input": {"text": "one"}, "expected": "one"}
EVAL = {"name": "exact", "eval_type": "exact_match", "eval_spec": {}, "dataset": [SAMPLE]}
DATASET = {"name": "data", "samples": [SAMPLE]}
RUN = {"target_model": "local", "config": {"first": 1, "second": 2}}
BASE = "/api/v1/evaluations"


@pytest.fixture(params=["sqlite", "postgres"])
def mounted(request, tmp_path, monkeypatch):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = EvaluationsDatabase(str(tmp_path / "business.db"), backend=backend)
    service = services.UnifiedEvaluationService(str(tmp_path / "service.db"), enable_webhooks=False)
    service.db = db
    runner = AsyncMock()
    monkeypatch.setattr(service, "_run_evaluation_async", runner)
    monkeypatch.setattr(services, "get_unified_evaluation_service_for_user", lambda _scope: service)
    for name in ("log_run_started_async", "log_dataset_created_async", "log_evaluation_created_async"):
        monkeypatch.setattr(services, name, AsyncMock())
    quota = AsyncMock(return_value=None)
    monkeypatch.setattr(crud, "enforce_llm_quota_on_own_key", quota)

    async def user(x_owner: int = Header(17)):
        return SimpleNamespace(id=x_owner, username=f"user{x_owner}", roles=["admin"], permissions=[])

    app = FastAPI()
    app.include_router(crud.crud_router, prefix=BASE)
    app.include_router(datasets.datasets_router, prefix=BASE)
    app.dependency_overrides[crud.get_eval_request_user] = user
    app.dependency_overrides[crud.verify_api_key] = lambda: "test"
    for r in app.routes:
        for dependency in getattr(r, "dependencies", []):
            app.dependency_overrides[dependency.dependency] = lambda: True
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    with TestClient(
        app, headers={"X-API-KEY": get_settings().SINGLE_USER_API_KEY}, raise_server_exceptions=False
    ) as client:
        yield SimpleNamespace(client=client, db=db, runner=runner, quota=quota, service=service)
    if backend:
        backend.get_pool().close_all()


def path_and_body(env, kind):
    if kind == "dataset":
        return BASE + "/datasets", DATASET
    if kind == "evaluation":
        return BASE + "/", EVAL
    eval_id = env.db.create_evaluation("parent", "exact_match", {}, created_by="17")
    return BASE + f"/{eval_id}/runs", RUN


def post(env, path, body, key="same", owner="17"):
    return env.client.post(path, json=body, headers={"Idempotency-Key": key, "X-Owner": owner})


@pytest.mark.parametrize("kind", ["evaluation", "dataset", "run"])
def test_competing_posts_replay_one_matching_resource(mounted, kind):
    path, body = path_and_body(mounted, kind)
    start = Barrier(4)

    def submit(_index):
        start.wait(timeout=15)
        return post(mounted, path, body)

    with ThreadPoolExecutor(max_workers=4) as threads:
        replies = list(threads.map(submit, range(4)))
    assert [r.status_code for r in replies] == [202 if kind == "run" else 201] * 4, [r.text for r in replies]
    assert len({r.json()["id"] for r in replies}) == 1
    assert sum(r.headers.get("X-Idempotent-Replay") == "true" for r in replies) == 3
    assert mounted.runner.call_count == (1 if kind == "run" else 0)
    table = {"evaluation": "evaluations", "dataset": "datasets", "run": "evaluation_runs"}[kind]
    with mounted.db.get_connection() as conn:
        assert conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"] == 1
        if kind == "evaluation":
            assert conn.execute("SELECT COUNT(*) AS n FROM datasets").fetchone()["n"] == 1
    conflict = dict(body)
    conflict["target_model" if kind == "run" else "name"] = "different"
    assert post(mounted, path, conflict).status_code == 409
    if kind == "run":
        other_path, _ = path_and_body(mounted, kind)
        assert post(mounted, other_path, body).status_code == 409
        assert mounted.runner.call_count == 1
    else:
        other = post(mounted, path, body, owner="23")
        assert other.status_code == 201 and other.json()["id"] != replies[0].json()["id"]


@pytest.mark.parametrize("table", ["idempotency_keys", "evaluation_create_receipts"])
@pytest.mark.parametrize("kind", ["dataset", "evaluation", "run"])
def test_mapping_write_failure_rolls_back_business_rows(mounted, kind, table):
    path, body = path_and_body(mounted, kind)
    with mounted.db.get_connection() as conn:
        if mounted.db.backend_type.value == "sqlite":
            conn.execute(f"""CREATE TRIGGER fail_receipt BEFORE INSERT ON {table}
                            BEGIN SELECT RAISE(ABORT,'injected'); END""")
        else:
            conn.execute(f"ALTER TABLE {table} ADD CHECK (idempotency_key <> 'fail')")
        conn.commit()
    failed = post(mounted, path, body, key="fail")
    assert failed.status_code == 500
    assert "idempotency" in failed.json()["detail"]["error"]["message"].lower()
    assert "injected" not in failed.text
    with mounted.db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM datasets").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM evaluation_runs").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM evaluations").fetchone()["n"] == (kind == "run")
        assert conn.execute("SELECT COUNT(*) AS n FROM idempotency_keys").fetchone()["n"] == 0
    assert mounted.runner.call_count == 0


def test_failed_local_handoff_retries_same_committed_run(mounted, monkeypatch):
    import asyncio
    from unittest.mock import patch

    path, payload = path_and_body(mounted, "run")
    create_task = asyncio.create_task

    def reject_submission(coroutine, **kwargs):
        if coroutine.__qualname__.endswith("after_commit"):
            raise RuntimeError("local worker unavailable")
        return create_task(coroutine, **kwargs)

    with patch.object(asyncio, "create_task", reject_submission):
        assert post(mounted, path, payload).status_code == 500
    with mounted.db.get_connection() as conn:
        run = conn.execute("SELECT id, status FROM evaluation_runs").fetchone()
        assert run["status"] == "pending"
    assert mounted.runner.await_count == 0

    handle = object()
    mounted.quota.return_value = handle

    def retry(_):
        return post(mounted, path, {**payload, "config": {"second": 2, "first": 1}})

    with ThreadPoolExecutor(max_workers=4) as threads:
        replays = list(threads.map(retry, range(4)))
    assert all(reply.status_code == 202 and reply.json()["id"] == run["id"] for reply in replays)
    assert all(reply.headers["X-Idempotent-Replay"] == "true" for reply in replays)
    assert mounted.runner.await_args.kwargs["eval_config"]["provider_credentials"] is handle
    mounted.quota.side_effect = AssertionError("completed handoff must not reacquire credentials")
    assert post(mounted, path, payload).json()["id"] == run["id"]
    assert post(mounted, path, {**payload, "dataset_override": {"samples": [SAMPLE]}}).status_code == 409
    assert mounted.runner.await_count == 1


@pytest.mark.parametrize("kind", ["evaluation", "dataset", "run"])
def test_legacy_receipts_replay_only_compatible_owner_scoped_rows(mounted, kind):
    path, payload = path_and_body(mounted, kind)
    original = mounted.client.post(path, json=payload)
    assert original.status_code in (201, 202), original.text
    row_id = original.json()["id"]
    mounted.db.record_idempotency(kind, "legacy", row_id, "17")
    replay = post(mounted, path, payload, key="legacy")
    assert replay.status_code == original.status_code and replay.json()["id"] == row_id, replay.text
    if kind == "run":
        assert (
            post(mounted, path, {**payload, "dataset_override": {"samples": [SAMPLE]}}, key="legacy").status_code == 409
        )
        other, _ = path_and_body(mounted, kind)
        assert post(mounted, other, payload, key="legacy").status_code == 409
        assert mounted.runner.await_count == 1
    else:
        assert post(mounted, path, {**payload, "name": "different"}, key="legacy").status_code == 409
    mounted.db.record_idempotency(kind, "wrong-owner", row_id, "23")
    assert post(mounted, path, payload, key="wrong-owner", owner="23").status_code == 409


def test_failed_mandatory_run_audit_rolls_back_row_and_claim(mounted, monkeypatch):
    from tldw_Server_API.app.core.Evaluations.audit_adapter import MandatoryAuditWriteError

    path, body = path_and_body(mounted, "run")
    monkeypatch.setattr(services, "log_run_started_async", AsyncMock(side_effect=MandatoryAuditWriteError("injected")))
    assert post(mounted, path, body).status_code == 503
    with mounted.db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM evaluation_runs").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM idempotency_keys").fetchone()["n"] == 0
    assert mounted.runner.call_count == 0


def test_run_key_is_independent_for_owners_and_entities(mounted):
    path, body = path_and_body(mounted, "run")
    original = post(mounted, path, body)
    other_eval = mounted.db.create_evaluation("other", "exact_match", {}, created_by="23")
    other = post(mounted, BASE + f"/{other_eval}/runs", body, owner="23")
    dataset = post(mounted, BASE + "/datasets", DATASET)
    assert original.status_code == other.status_code == 202 and dataset.status_code == 201
    assert original.json()["id"] != other.json()["id"]
    assert mounted.runner.await_count == 2


def test_handoff_rollback_never_executes_scheduled_task(mounted, monkeypatch):
    from contextlib import contextmanager

    from tldw_Server_API.app.core.DB_Management.evaluation_creation import EvaluationCreateRepository

    transaction = EvaluationCreateRepository.transaction

    @contextmanager
    def fail_ack(repo, **options):
        with transaction(repo, **options) as conn:
            yield conn
            ack = conn.execute("SELECT dispatch_pending FROM evaluation_create_receipts").fetchone()
            if ack and not ack["dispatch_pending"]:
                raise RuntimeError("injected before acknowledgement commit")

    path, body = path_and_body(mounted, "run")
    with monkeypatch.context() as change:
        change.setattr(EvaluationCreateRepository, "transaction", fail_ack)
        assert post(mounted, path, body).status_code == 500
    assert mounted.runner.await_count == 0
    assert post(mounted, path, body).status_code == 202
    assert mounted.runner.await_count == 1


def test_cancelled_pending_handoff_replays_without_credentials(mounted, monkeypatch):
    from tldw_Server_API.app.core.Evaluations import keyed_creation

    path, body = path_and_body(mounted, "run")
    with monkeypatch.context() as change:
        change.setattr(keyed_creation, "_handoff", AsyncMock(side_effect=RuntimeError("injected")))
        assert post(mounted, path, body).status_code == 500
    run_id = mounted.db.lookup_idempotency("run", "same", "17")
    mounted.db.update_run_status(run_id, "cancelled")
    mounted.quota.side_effect = AssertionError("cancelled run cannot be dispatched")
    replay = post(mounted, path, body)
    assert replay.status_code == 202 and replay.json()["status"] == "cancelled"
    assert mounted.runner.await_count == 0


def test_original_fingerprint_survives_later_definition_updates(mounted):
    path, body = path_and_body(mounted, "evaluation")
    original = post(mounted, path, body)
    mounted.db.update_evaluation(original.json()["id"], {"description": "edited later"}, created_by="17")
    replay = post(mounted, path, body)
    assert replay.status_code == 201 and replay.json()["description"] == "edited later"
    assert post(mounted, path, {**body, "description": "edited later"}).status_code == 409


@pytest.mark.parametrize("kind", ["evaluation", "dataset", "run"])
def test_business_write_failure_releases_key_and_inline_dataset(mounted, kind):
    path, good = path_and_body(mounted, kind)
    table, field = {
        "run": ("evaluation_runs", "target_model"),
        "dataset": ("datasets", "name"),
        "evaluation": ("evaluations", "name"),
    }[kind]
    with mounted.db.get_connection() as conn:
        if mounted.db.backend_type.value == "sqlite":
            conn.execute(f"""CREATE TRIGGER reject_item BEFORE INSERT ON {table} WHEN NEW.{field} = 'rejected'
                             BEGIN SELECT RAISE(ABORT, 'injected'); END""")
        else:
            conn.execute(f"ALTER TABLE {table} ADD CHECK ({field} <> 'rejected')")
        conn.commit()
    rejected = post(mounted, path, {**good, field: "rejected"})
    assert rejected.status_code == 500
    with mounted.db.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) AS n FROM idempotency_keys").fetchone()["n"] == 0
        assert conn.execute("SELECT COUNT(*) AS n FROM datasets").fetchone()["n"] == 0
    retry = post(mounted, path, good)
    assert retry.status_code == (202 if kind == "run" else 201)
    assert "X-Idempotent-Replay" not in retry.headers


def test_postgres_receipt_reads_and_handoffs_use_the_authenticated_owner(pg_restricted_backend, tmp_path):
    from tldw_Server_API.app.core.DB_Management.evaluation_creation import EvaluationCreateRepository

    db = EvaluationsDatabase(str(tmp_path / "unused.db"), backend=pg_restricted_backend)
    evaluation = db.create_evaluation("owner-test", "exact_match", {}, created_by="17")
    payload = {
        "eval_id": evaluation,
        "target_model": "local",
        "config": {},
        "dataset_override": None,
        "webhook_url": None,
    }
    repo = EvaluationCreateRepository(db, "17", "run", "key", payload)
    created = repo.publish(lambda _: None)
    assert repo.read().row["id"] == created.row["id"]
    starts = []
    repo.handoff(created.row["id"], lambda: starts.append("17"))
    assert starts == ["17"]
    with db.get_connection() as conn, db.backend.transaction(conn._conn):
        flags = conn.execute(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE oid = 'evaluation_create_receipts'::regclass"
        ).fetchone()
        assert flags["relrowsecurity"] and flags["relforcerowsecurity"]
        conn.execute("SELECT set_config('app.current_user_id', '23', true)")
        assert conn.execute("SELECT request_digest FROM evaluation_create_receipts").fetchone() is None
        changed = conn.execute("UPDATE evaluation_create_receipts SET dispatch_pending = TRUE WHERE user_id = '17'")
        assert changed.rowcount == 0
        conn.execute("SELECT set_config('app.current_user_id', '17', true)")
        assert (
            conn.execute("SELECT dispatch_pending FROM evaluation_create_receipts").fetchone()["dispatch_pending"]
            is False
        )
