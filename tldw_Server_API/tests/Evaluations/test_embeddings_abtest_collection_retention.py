"""Exercise collection expiry, reference lifetimes and the public experiment history."""

import asyncio
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as route
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import EmbeddingsABTestConfig
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service
from tldw_Server_API.app.core.Jobs.manager import JobManager


class Vectors:
    """Small local collection client that records physical effects."""

    def __init__(self):
        self.collections = {}
        self.deleted = []

    def list_collections(self):
        return [SimpleNamespace(name=name) for name in self.collections]

    def delete_collection(self, name):
        del self.collections[name]
        self.deleted.append(name)

    def store_in_chroma(self, *, texts, collection_name, **kwargs):
        self.collections[collection_name] = tuple(texts)


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("TESTING", "true")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return EvaluationsDatabase(str(tmp_path / "evaluations.db"))


@pytest.fixture
def vectors(monkeypatch):
    index = Vectors()
    monkeypatch.setattr(service, "get_collection_manager", lambda **kwargs: index)
    return index


def config(**opts):
    return EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "openai", "model": "text-embedding-3-small"}],
            "chunking": {"method": "sentences", "size": 200, "overlap": 20},
            "media_ids": [],
            "queries": [{"text": "ordinary text", "expected_ids": [1]}],
            "retrieval": {"k": 1, "search_mode": "vector"},
            **opts,
        }
    )


def _ready_identity(cfg, owner, *, media=None, shared=False):
    snapshot = service.load_snapshot(cfg, media, owner)
    revision = service._get_model_revision(cfg.arms[0].provider, cfg.arms[0].model)
    key = service._compute_collection_hash(cfg, 0, corpus_hash=snapshot.digest, revision=revision)
    return {
        "collection_hash": key,
        "dimensions": 2,
        "stats_json": {"embedding_dim": 2},
        "metadata_json": dict(
            revision, corpus_hash=snapshot.digest, collection_hash=key, requested_dimensions=None,
            embedding_dim=2, shared_collection=shared,
        ),
    }


def ready(db, vectors, name, *, shared=False, owner="17", seed_result=True, cfg=None):
    if cfg is None:
        cfg = config()
    test_id = db.create_abtest(name="sample", config=cfg.model_dump(), created_by=owner)
    arm_id = db.upsert_abtest_arm(
        test_id=test_id,
        arm_index=0,
        provider=cfg.arms[0].provider,
        model_id=cfg.arms[0].model,
        collection_name=name,
        status="ready",
        **_ready_identity(cfg, owner, shared=shared),
    )
    (query_id,) = db.insert_abtest_queries(test_id, [{"text": "ordinary text", "expected_ids": [1]}])
    if seed_result:
        db.insert_abtest_result(test_id, arm_id, query_id, ["1"], metrics={"ndcg": 1.0})
    db.set_abtest_status(test_id, "completed")
    db.record_idempotency("emb_abtest_run", test_id, test_id, owner)
    vectors.collections.setdefault(name, ("ordinary text",))
    return test_id, arm_id


async def score_fixture_arms(db, config, test_id, user_id, arms, *, execution_id, media_db=None):
    """Publish one deterministic result per built arm using the admitted execution."""
    prefix = service.abtest_result_prefix(execution_id)
    (query,) = db.get_abtest_queries(test_id)
    query_id = query["query_id"]
    aggregates = {}
    for rank, arm in enumerate(arms, start=1):
        arm_id = arm["arm_id"]
        metrics = {"ndcg": 1.0 / rank}
        db.insert_abtest_result(
            test_id, arm_id, query_id, [str(rank)], metrics=metrics, result_id=f"{prefix}{arm_id}:{query_id}",
        )
        aggregates[arm_id] = metrics
    return aggregates


def cleanup(db, test, *, owner="17", explicit=False):
    return service.cleanup_abtest_resources(
        db, owner, test, delete_db=explicit, delete_idempotency=explicit, created_by=owner
    )


@pytest.mark.parametrize("policy", ["on_complete", "ttl_hours"])
def test_automatic_cleanup_preserves_status_results_export_and_replay(db, vectors, tmp_path, monkeypatch, policy):
    name = "owned_collection"
    policy_options = {"on_complete": True} if policy == "on_complete" else {"ttl_hours": 2}
    cfg = config(
        arms=[
            {"provider": "openai", "model": "text-embedding-3-small"},
            {"provider": "openai", "model": "text-embedding-3-large"},
        ],
        cleanup_policy=policy_options,
    )
    test, arm = ready(db, vectors, name, seed_result=False, cfg=cfg)
    second_arm = db.upsert_abtest_arm(
        test_id=test,
        arm_index=1,
        provider=cfg.arms[1].provider,
        model_id=cfg.arms[1].model,
        status="ready",
        collection_name="second_collection",
    )
    vectors.collections["second_collection"] = ("second arm",)
    svc = SimpleNamespace(db=db)
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda owner: svc)
    monkeypatch.setattr(unified_evaluation_service, "get_unified_evaluation_service_for_user", lambda owner: svc)
    async def built(*args, **kwargs):
        return [{"arm_id": arm, "collection_name": name}, {"arm_id": second_arm, "collection_name": "second_collection"}]

    jobs = JobManager(db_path=tmp_path / "jobs.db", backend="sqlite")
    monkeypatch.setattr(service, "abtest_jobs_manager", lambda: jobs)
    monkeypatch.setattr(service, "build_collections_vector_only", built)
    monkeypatch.setattr(service, "run_vector_search_and_score", score_fixture_arms)
    asyncio.run(service.run_abtest_full(db, cfg, test, "17", None))
    if policy == "ttl_hours":
        (job,) = jobs.list_jobs(domain="evaluations", job_type=worker.ABTEST_JOBS_CLEANUP_TYPE, owner_user_id="17")
        assert job["available_at"] > job["created_at"]  # nosec B101
        assert set(vectors.collections) == {name, "second_collection"}  # nosec B101
        asyncio.run(worker.handle_abtest_job(job))
        asyncio.run(worker.handle_abtest_job(job))

    app = FastAPI()
    app.include_router(route.router, prefix="/api/v1")
    app.dependency_overrides[route.verify_api_key] = lambda: "fixture"
    app.dependency_overrides[route.get_eval_request_user] = lambda: User(id=17, username="reader", is_active=True)
    app.dependency_overrides[route.check_evaluation_rate_limit] = lambda: None
    app.dependency_overrides[get_media_db_for_user] = lambda: None
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=17, roles=["admin"], is_admin=True
    )
    address = f"/api/v1/evaluations/embeddings/abtest/{test}"
    with TestClient(app, headers={"X-API-KEY": get_settings().SINGLE_USER_API_KEY}) as client:
        status = client.get(address)
        assert status.status_code == 200, status.text  # nosec B101
        assert status.json()["status"] == "completed"  # nosec B101
        results = client.get(address + "/results").json()["results"]
        assert {r["arm_id"]: r["metrics"]["ndcg"] for r in results} == {arm: 1.0, second_arm: 0.5}  # nosec B101
        exported = client.get(address + "/export")
        assert exported.status_code == 200, exported.text  # nosec B101
        assert {r["arm_id"]: r["ranked_ids"] for r in exported.json()["results"]} == {arm: ["1"], second_arm: ["2"]}  # nosec B101
        assert db.lookup_idempotency("emb_abtest_run", test, "17") == test  # nosec B101
        replay = client.post(
            address + "/run", json={"config": cfg.model_dump()}, headers={"Idempotency-Key": test}
        )
        assert replay.status_code == 200, replay.text  # nosec B101
        assert replay.headers["X-Idempotent-Replay"] == "true"  # nosec B101
        assert client.delete(address).status_code == 200  # nosec B101
        assert client.get(address).status_code == 404  # nosec B101
    assert name not in vectors.collections  # nosec B101
    assert vectors.deleted == [name, "second_collection"]  # nosec B101
    assert db.lookup_idempotency("emb_abtest_run", test, "17") is None  # nosec B101


@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
@pytest.mark.parametrize("borrower_first", [False, True])
def test_historical_shares_release_only_on_last_owned_reference(db, vectors, request, monkeypatch, engine, borrower_first):
    if engine == "postgres":
        # Write a historical native JSONB row through the supported direct backend.
        monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "legacy")
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        db = EvaluationsDatabase(None, backend=backend)

    shared = "shared_" + uuid4().hex
    original, _ = ready(db, vectors, shared, shared=True)
    borrower, _ = ready(db, vectors, shared, shared=True)
    other, _ = ready(db, vectors, "other_" + uuid4().hex)
    with db.get_connection() as conn:
        raw = conn.execute("SELECT metadata_json FROM embedding_abtest_arms WHERE test_id = ?", (original,)).fetchone()
        assert isinstance(raw["metadata_json"], dict if engine == "postgres" else str)  # nosec B101
    order = [borrower, original] if borrower_first else [original, borrower]
    cleanup(db, order[0], explicit=True)
    assert db.get_abtest(order[1], created_by="17") is not None  # nosec B101
    assert list(vectors.collections[shared]) == ["ordinary text"]  # nosec B101
    cleanup(db, order[1], owner="18", explicit=True)
    assert shared in vectors.collections  # nosec B101
    cleanup(db, order[1], explicit=True)
    assert shared not in vectors.collections  # nosec B101
    assert db.get_abtest(other, created_by="17") is not None  # nosec B101
    assert vectors.deleted == [shared]  # nosec B101


def test_concurrent_last_releases_remove_shared_bytes_once(db, vectors):
    name = "shared_collection"
    tests = [ready(db, vectors, name, shared=True)[0] for _ in range(2)]
    gate = threading.Barrier(2)

    def release(test):
        handle = EvaluationsDatabase(db.db_path)
        gate.wait(timeout=5)
        return cleanup(handle, test)

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(release, tests))
    assert sum(result["collections_deleted"] for result in results) == 1  # nosec B101
    assert vectors.deleted == [name]  # nosec B101
    assert all(db.get_abtest(test)["status"] == "completed" for test in tests)  # nosec B101


def test_failed_physical_release_can_retry_after_reopen(db, vectors, monkeypatch):
    name = "transient"
    test, _ = ready(db, vectors, name)
    real_delete = vectors.delete_collection

    def unavailable(collection):
        raise RuntimeError("fixture index unavailable")

    monkeypatch.setattr(vectors, "delete_collection", unavailable)
    with pytest.raises(RuntimeError):
        cleanup(db, test, explicit=True)
    assert db.get_abtest(test, created_by="17") is not None  # nosec B101
    assert name in vectors.collections  # nosec B101
    monkeypatch.setattr(vectors, "delete_collection", real_delete)
    cleanup(EvaluationsDatabase(db.db_path), test, explicit=True)
    assert vectors.deleted == [name]  # nosec B101
    assert db.get_abtest(test, created_by="17") is None  # nosec B101


@pytest.mark.parametrize("operation", ["cleanup", "rebuild", "claim"])
@pytest.mark.parametrize("ignore", [False, True])
def test_refused_reference_write_preserves_searchable_vectors(db, vectors, monkeypatch, operation, ignore):
    source, arm = ready(db, vectors, "previous")
    cfg = config(reuse_existing=False)
    media = SimpleNamespace(get_media_by_id=lambda _: {"content": "ordinary attached evidence"})
    if operation == "claim":
        cfg = config(reuse_existing=True, media_ids=[1])
        donor = db.create_abtest("donor", cfg.model_dump(), "17")
        db.upsert_abtest_arm(test_id=donor, arm_index=0, provider="openai", model_id=cfg.arms[0].model,
                             collection_name="live_donor", status="ready", **_ready_identity(cfg, "17", media=media))
        vectors.collections["live_donor"] = ("other document",)
    with db.get_connection() as conn:
        conn.execute("CREATE TABLE rejected_arm (arm_id TEXT)")
        conn.execute("INSERT INTO rejected_arm VALUES (?)", (arm,))
        trigger = """CREATE TRIGGER refuse_reference_change BEFORE UPDATE OF collection_name ON embedding_abtest_arms
                     WHEN OLD.arm_id IN (SELECT arm_id FROM rejected_arm) BEGIN """
        conn.execute(trigger + ("SELECT RAISE(IGNORE); END" if ignore else "SELECT RAISE(ABORT, 'unavailable'); END"))
        conn.commit()
    original_lock = db._abtest_collection_transaction
    attempts = 0

    def bounded_lock(*args):
        nonlocal attempts
        attempts += 1
        if attempts > 3:
            pytest.fail("cleanup retried a suppressed reference write without making progress")
        return original_lock(*args)

    monkeypatch.setattr(db, "_abtest_collection_transaction", bounded_lock)
    with pytest.raises((sqlite3.IntegrityError, DatabaseError)):
        if operation == "cleanup":
            cleanup(db, source, explicit=True)
        else:
            asyncio.run(service.build_collections_vector_only(db, cfg, source, "17", media))
    assert vectors.collections["previous"] == ("ordinary text",)  # nosec B101
    assert db.get_abtest_arms(source)[0]["collection_name"] == "previous"  # nosec B101
    assert db.get_abtest(source)["status"] == "completed"  # nosec B101


def test_retired_build_cannot_publish_after_cleanup(db, vectors, monkeypatch):
    cfg = config(media_ids=[1])
    test = db.create_abtest("in progress", cfg.model_dump(), "17")
    corpus = SimpleNamespace(get_media_by_id=lambda _: {"content": "Evidence waiting for embeddings."})

    async def embed(provider, model, texts, **kwargs):
        cleanup(EvaluationsDatabase(db.db_path), test, explicit=True)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(service, "_embed_texts", embed)
    with pytest.raises(service.EmbeddingsABTestRunError, match="released before publication"):
        asyncio.run(service.build_collections_vector_only(db, cfg, test, "17", corpus))
    assert not vectors.collections  # nosec B101
    assert db.get_abtest(test) is None  # nosec B101


def test_reuse_falls_back_to_live_donor_if_own_collection_is_missing(db, vectors, monkeypatch):
    target, _ = ready(db, vectors, "missing")
    ready(db, vectors, "live_donor")
    del vectors.collections["missing"]
    cfg = config(reuse_existing=True)

    async def unexpected_embed(*args, **kwargs):
        pytest.fail("a matching collection is already present")

    monkeypatch.setattr(service, "_embed_texts", unexpected_embed)
    arm, = asyncio.run(service.build_collections_vector_only(db, cfg, target, "17", None))
    assert arm["collection_name"] == "live_donor"  # nosec B101


def test_build_does_not_reuse_a_concurrently_released_collection(db, vectors, monkeypatch):
    original, _ = ready(db, vectors, "shared_before_release")
    config_ = config(reuse_existing=True)
    borrower = db.create_abtest("borrower", config_.model_dump(), "17")
    claim = db.claim_reusable_abtest_arm

    def competing_cleanup(**kwargs):
        cleanup(EvaluationsDatabase(db.db_path), original)
        return claim(**kwargs)

    async def embed(provider, model, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(db, "claim_reusable_abtest_arm", competing_cleanup)
    monkeypatch.setattr(service, "_embed_texts", embed)
    monkeypatch.setenv("TESTING", "true")
    (built,) = asyncio.run(service.build_collections_vector_only(db, config_, borrower, "17", None))
    assert built["collection_name"] != "shared_before_release"  # nosec B101
    assert vectors.collections[built["collection_name"]]  # nosec B101
    assert db.get_abtest_arms(original)[0]["collection_name"] is None  # nosec B101


@pytest.mark.parametrize("partial_cleanup", [True, False])
def test_borrower_checks_physical_donor_and_failed_cleanup_retains_progress(db, vectors, monkeypatch, partial_cleanup):
    source, _ = ready(db, vectors, "source_first")
    db.upsert_abtest_arm(
        test_id=source, arm_index=1, provider="openai", model_id="other", collection_hash="different",
        collection_name="source_second", status="ready",
    )
    vectors.collections["source_second"] = ("keep until retry",)
    cfg = config(reuse_existing=True)
    borrower = db.create_abtest("borrower", cfg.model_dump(), "17")
    writer = EvaluationsDatabase(db.db_path)
    remove = vectors.delete_collection

    def fail_second(name):
        if name == "source_second":
            raise OSError("second collection temporarily unavailable")
        remove(name)

    claim = db.claim_reusable_abtest_arm

    def race_with_claim(**kwargs):
        if partial_cleanup:
            with pytest.raises(OSError):
                cleanup(writer, source, explicit=True)
        else:
            # Model a physical delete whose process exited before its database commit.
            remove("source_first")
        return claim(**kwargs)

    async def embed(_provider, _model, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(vectors, "delete_collection", fail_second)
    monkeypatch.setattr(db, "claim_reusable_abtest_arm", race_with_claim)
    monkeypatch.setattr(service, "_embed_texts", embed)
    monkeypatch.setenv("TESTING", "true")
    (built,) = asyncio.run(service.build_collections_vector_only(db, cfg, borrower, "17", None))
    assert vectors.collections[built["collection_name"]]  # nosec B101
    assert db.get_abtest(source)["status"] == "completed"  # nosec B101
    if partial_cleanup:
        assert [arm["collection_name"] for arm in db.get_abtest_arms(source)] == [None, "source_second"]  # nosec B101
        assert db.list_abtest_results(source)[1] == 1  # nosec B101
    monkeypatch.setattr(vectors, "delete_collection", remove)
    cleanup(writer, source, explicit=True)
    assert vectors.deleted == ["source_first", "source_second"]  # nosec B101
    assert db.get_abtest(source) is None  # nosec B101
    assert built["collection_name"] in vectors.collections  # nosec B101


def test_rebuilding_origin_preserves_borrowers_searchable_collection(db, vectors, monkeypatch):
    async def embed(provider, model, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(service, "_embed_texts", embed)
    monkeypatch.setenv("TESTING", "false")
    cfg = config(media_ids=[1])
    corpus = SimpleNamespace(get_media_by_id=lambda _: {"content": "First saved content."})
    original = db.create_abtest("original", cfg.model_dump(), "17")
    (first,) = asyncio.run(service.build_collections_vector_only(db, cfg, original, "17", corpus))
    borrower = db.create_abtest("borrower", cfg.model_dump(), "17")
    (reused,) = asyncio.run(
        service.build_collections_vector_only(
            db,
            cfg.model_copy(update={"reuse_existing": True}),
            borrower,
            "17",
            corpus,
        )
    )
    prior = reused["collection_name"]
    assert prior == first["collection_name"]  # nosec B101
    other = db.create_abtest("other", cfg.model_dump(), "18")
    (separate,) = asyncio.run(
        service.build_collections_vector_only(
            db,
            cfg.model_copy(update={"reuse_existing": True}),
            other,
            "18",
            corpus,
        )
    )
    assert separate["collection_name"] != prior  # nosec B101
    corpus.get_media_by_id = lambda _: {"content": "Second saved content."}
    (next_build,) = asyncio.run(
        service.build_collections_vector_only(
            db,
            cfg.model_copy(update={"reuse_existing": False}),
            original,
            "17",
            corpus,
        )
    )
    assert vectors.collections[prior] == ("First saved content.",)  # nosec B101
    assert vectors.collections[next_build["collection_name"]] == ("Second saved content.",)  # nosec B101
    cleanup(db, borrower, explicit=True)
    assert prior not in vectors.collections  # nosec B101
    assert next_build["collection_name"] in vectors.collections  # nosec B101
    assert separate["collection_name"] in vectors.collections  # nosec B101


def test_immediate_failure_queues_only_cleanup_and_replays_after_reopen(db, vectors, monkeypatch):
    test, arm = ready(db, vectors, "retry_collection", seed_result=False)
    jobs = []
    monkeypatch.setattr(
        service, "abtest_jobs_manager", lambda: SimpleNamespace(create_job=lambda **job: jobs.append(job))
    )
    original_delete = vectors.delete_collection

    def offline(name):
        raise OSError("vector store temporarily unavailable")

    async def built(*args, **kwargs):
        return [{"arm_id": arm, "collection_name": "retry_collection"}]

    monkeypatch.setattr(vectors, "delete_collection", offline)
    monkeypatch.setattr(service, "build_collections_vector_only", built)
    monkeypatch.setattr(service, "run_vector_search_and_score", score_fixture_arms)
    asyncio.run(service.run_abtest_full(db, config(cleanup_policy={"on_complete": True}), test, "17", None))
    (job,) = jobs
    assert job["job_type"] == worker.ABTEST_JOBS_CLEANUP_TYPE  # nosec B101
    assert db.get_abtest(test)["status"] == "completed"  # nosec B101
    handle = EvaluationsDatabase(db.db_path)
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda _: SimpleNamespace(db=handle))
    with pytest.raises(OSError):
        asyncio.run(worker.handle_abtest_job(job))
    assert handle.get_abtest_arms(test)[0]["collection_name"] == "retry_collection"  # nosec B101
    monkeypatch.setattr(vectors, "delete_collection", original_delete)
    asyncio.run(worker.handle_abtest_job(job))
    asyncio.run(worker.handle_abtest_job(job))
    assert vectors.deleted == ["retry_collection"]  # nosec B101
    assert handle.list_abtest_results(test)[1] == 1  # nosec B101


@pytest.mark.parametrize("borrower_first", [True, False])
def test_live_chroma_remains_queryable_until_the_last_reference(db, tmp_path, monkeypatch, borrower_first):
    chromadb = pytest.importorskip("chromadb")
    client = chromadb.PersistentClient(path=str(tmp_path / "vectors"))
    name = "saved_local_vectors"
    collection = client.create_collection(name, embedding_function=None)
    collection.add(ids=["saved"], documents=["Original evidence."], embeddings=[[1.0, 0.0]])
    monkeypatch.setattr(service, "get_collection_manager", lambda **kwargs: client)
    original, _ = ready(db, Vectors(), name)
    cfg = config(reuse_existing=True)
    borrower = db.create_abtest("borrower", cfg.model_dump(), "17")
    (arm,) = asyncio.run(service.build_collections_vector_only(db, cfg, borrower, "17", None))
    assert arm["collection_name"] == name  # nosec B101
    first, last = (borrower, original) if borrower_first else (original, borrower)
    cleanup(db, first, explicit=True)
    remaining = client.get_collection(db.get_abtest_arms(last)[0]["collection_name"], embedding_function=None)
    assert remaining.query(query_embeddings=[[1.0, 0.0]], n_results=1)["documents"] == [["Original evidence."]]  # nosec B101
    cleanup(db, last, explicit=True)
    assert not client.list_collections()  # nosec B101


@pytest.mark.parametrize("policy", [{"ttl_hours": 2}, {"on_complete": True}])
@pytest.mark.parametrize(
    "jobs_exc",
    [
        DatabaseError("jobs database temporarily unavailable"),
        sqlite3.OperationalError("database is locked"),
    ],
)
def test_cleanup_enqueue_db_error_preserves_completed_status(db, vectors, monkeypatch, policy, jobs_exc):
    test, arm = ready(db, vectors, "enqueue_error_collection", seed_result=False)

    async def built(*args, **kwargs):
        return [{"arm_id": arm, "collection_name": "enqueue_error_collection"}]

    def fail_create_job(**_kwargs):
        raise jobs_exc

    if policy.get("on_complete"):
        monkeypatch.setattr(
            vectors,
            "delete_collection",
            lambda _name: (_ for _ in ()).throw(OSError("vector store temporarily unavailable")),
        )
    monkeypatch.setattr(service, "abtest_jobs_manager", lambda: SimpleNamespace(create_job=fail_create_job))
    monkeypatch.setattr(service, "build_collections_vector_only", built)
    monkeypatch.setattr(service, "run_vector_search_and_score", score_fixture_arms)

    asyncio.run(service.run_abtest_full(db, config(cleanup_policy=policy), test, "17", None))
    assert db.get_abtest(test)["status"] == "completed"  # nosec B101
    assert db.list_abtest_results(test)[1] == 1  # nosec B101


def test_run_abtest_full_blank_user_id_normalizes_created_by_to_none(db, vectors, monkeypatch):
    test, arm = ready(db, vectors, "blank_owner_collection", owner=None, seed_result=False)
    seen_created_by = []
    real_cleanup = service.cleanup_abtest_resources

    def spy_cleanup(*args, **kwargs):
        seen_created_by.append(kwargs.get("created_by"))
        return real_cleanup(*args, **kwargs)

    async def built(*args, **kwargs):
        return [{"arm_id": arm, "collection_name": "blank_owner_collection"}]

    enqueued = []
    monkeypatch.setattr(
        service, "abtest_jobs_manager", lambda: SimpleNamespace(create_job=lambda **job: enqueued.append(job))
    )
    monkeypatch.setattr(service, "cleanup_abtest_resources", spy_cleanup)
    monkeypatch.setattr(service, "build_collections_vector_only", built)
    monkeypatch.setattr(service, "run_vector_search_and_score", score_fixture_arms)

    asyncio.run(service.run_abtest_full(db, config(cleanup_policy={"on_complete": True}), test, "", None))
    assert seen_created_by == [None]  # nosec B101
    assert enqueued == []  # nosec B101
    assert db.get_abtest(test)["status"] == "completed"  # nosec B101
    assert vectors.deleted == ["blank_owner_collection"]  # nosec B101
    assert db.get_abtest_arms(test)[0]["collection_name"] is None  # nosec B101


@pytest.mark.parametrize(
    "finish_exc",
    [
        DatabaseError("evaluations database unavailable"),
        sqlite3.OperationalError("database is locked"),
    ],
)
def test_build_error_marks_arm_failed_off_event_loop_and_suppresses_db_errors(db, vectors, monkeypatch, finish_exc):
    cfg = config(media_ids=[1])
    test = db.create_abtest("build failure", cfg.model_dump(), "17")
    corpus = SimpleNamespace(get_media_by_id=lambda _: {"content": "Evidence for failed build."})
    finish_calls = []

    async def fail_embed(*_args, **_kwargs):
        raise RuntimeError("embedding provider down")

    def failing_finish(**kwargs):
        finish_calls.append((threading.get_ident(), kwargs["status"]))
        raise finish_exc

    monkeypatch.setattr(service, "_embed_texts", fail_embed)
    monkeypatch.setattr(db, "finish_abtest_arm_build", failing_finish)

    async def run_and_capture():
        loop_thread = threading.get_ident()
        with pytest.raises(service.EmbeddingsABTestRunError, match="embedding provider down"):
            await service.build_collections_vector_only(db, cfg, test, "17", corpus)
        return loop_thread

    loop_thread = asyncio.run(run_and_capture())
    assert len(finish_calls) == 1  # nosec B101
    finish_thread, finish_status = finish_calls[0]
    assert finish_status == "failed"  # nosec B101
    assert finish_thread != loop_thread  # nosec B101
