"""Score publication through the Jobs worker, both persistent stores, and the export API."""

import asyncio
import json
from threading import Barrier
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import EmbeddingsABTestConfig
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlalchemy", "legacy"])
def prepare(request, tmp_path, monkeypatch):
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", request.param)
    db = EvaluationsDatabase(str(tmp_path / "scores.db"))
    assert (db._abtest_store is not None) == (request.param == "sqlalchemy")
    svc = SimpleNamespace(db=db)
    monkeypatch.setattr(worker, "get_unified_evaluation_service_for_user", lambda _: svc)
    monkeypatch.setattr(worker, "_build_media_db", lambda _: None)
    monkeypatch.setattr(service, "validate_abtest_policy", lambda _: None)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.unified_evaluation_service.get_unified_evaluation_service_for_user",
        lambda _: svc,
    )

    def setup(mode="vector", arms=2, queries=10):
        config = EmbeddingsABTestConfig.model_validate(
            {
                "arms": [{"provider": "local", "model": str(i)} for i in range(arms)],
                "retrieval": {"k": 1, "search_mode": mode},
                "queries": [{"text": str(i), "expected_ids": [1]} for i in range(queries)],
            }
        )
        test = db.create_abtest(name="checkpoint", config=config.model_dump(), created_by="1")
        arm_ids = [db.upsert_abtest_arm(test, i, arm.provider, arm.model) for i, arm in enumerate(config.arms)]
        db.insert_abtest_queries(test, [q.model_dump() for q in config.queries])
        state = SimpleNamespace(
            calls=[], fail_at=None, barrier=None, structured=False, succeed_empty=False, fts_fallback=False
        )

        def retrieve(arm):
            state.calls.append(arm)
            call = len(state.calls)
            if state.barrier and call <= 2:
                state.barrier.wait(timeout=10)
                if call == 2:
                    return []
            if len(state.calls) == state.fail_at:
                if state.structured:
                    return None
                raise ConnectionError("provider unavailable")
            return ["1"] if arm == arm_ids[0] and not state.succeed_empty else []

        async def build(*_, **__):
            return [{"arm_id": a, "collection_name": a} for a in arm_ids]

        async def embed(_provider, _model, texts, **_):
            return [[1.0] for _ in texts]

        def collection(arm):
            def query(**_):
                ids = retrieve(arm)
                return {} if ids is None else {"ids": [ids]}

            return SimpleNamespace(query=query)

        async def hybrid(config):
            ids = retrieve(config.as_kwargs()["index_namespace"])
            failed = ids is None
            if failed and state.fts_fallback:
                ids = ["fts-doc"]
            return SimpleNamespace(
                documents=[SimpleNamespace(id=i, metadata={}, content=i, score=1.0) for i in ids or []],
                errors=["document_retrieval_failed"] if failed else [],
                metadata={"fallbacks": {"media_db_fts_on_error": True}} if failed and state.fts_fallback else {},
            )

        monkeypatch.setattr(service, "build_collections_vector_only", build)
        monkeypatch.setattr(service, "_embed_texts", embed)
        monkeypatch.setattr(
            service, "get_collection_manager", lambda **_: SimpleNamespace(get_or_create_collection=collection)
        )
        if mode == "hybrid":
            monkeypatch.setattr("tldw_Server_API.app.core.RAG.rag_service.unified_pipeline.run_rag_pipeline", hybrid)
        job = {
            "id": 17,
            "uuid": "run-A",
            "job_type": worker.ABTEST_JOBS_JOB_TYPE,
            "owner_user_id": "1",
            "max_retries": 2,
            "payload": {"test_id": test, "config": config.model_dump()},
        }
        return db, test, arm_ids, state, job

    return setup


@pytest.mark.asyncio
async def test_worker_resumes_after_nineteen_pairs_with_matching_export_and_summary(prepare):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_unified as api

    db, test, arms, provider, job = prepare()
    provider.fail_at = 20
    with pytest.raises(service.EmbeddingsABTestRunError, match="query") as caught:
        await worker.handle_abtest_job(job)
    assert caught.value.retryable
    assert db.list_abtest_results(test)[1] == 19
    assert db.get_abtest(test)["status"] == "running"
    await worker.handle_abtest_job(dict(job, id=88, retry_count=1))
    assert len(provider.calls) == 21
    response = await api.export_embeddings_abtest(
        test_id=test,
        current_user=SimpleNamespace(id="1"),
        principal=SimpleNamespace(roles=["admin"], permissions=[]),
        format="json",
        user_ctx="1",
        idempotency_key=None,
    )
    rows = json.loads(response.body)["results"]
    assert len(rows) == len({(row["arm_id"], row["query_id"]) for row in rows}) == 20
    assert db.get_abtest(test)["status"] == "completed"
    stats = json.loads(db.get_abtest(test)["stats_json"])
    for arm in arms:
        scores = [row["metrics_json"]["ndcg"] for row in rows if row["arm_id"] == arm]
        assert stats["aggregates"][arm]["ndcg"] == sum(scores) / len(scores)
    assert stats["significance"][arms[0]][arms[1]] == pytest.approx(2 / 2**10)
    await worker.handle_abtest_job(dict(job, uuid="run-B", id=99))
    assert db.list_abtest_results(test)[1] == 40


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,structured", [("vector", False), ("vector", True), ("hybrid", False), ("hybrid", True)])
@pytest.mark.parametrize("failed_call", [1, 2])
async def test_retrieval_failure_and_genuine_empty_are_distinct(prepare, mode, structured, failed_call):
    db, test, _, provider, job = prepare(mode, arms=1, queries=2)
    provider.succeed_empty = True
    provider.fail_at = failed_call
    provider.structured = structured
    with pytest.raises(service.EmbeddingsABTestRunError, match="query"):
        await worker.handle_abtest_job(dict(job, max_retries=0))
    assert db.get_abtest(test)["status"] == "failed"
    rows, count = db.list_abtest_results(test)
    assert count == failed_call - 1
    if rows:
        assert json.loads(rows[0]["ranked_ids"]) == []
        assert json.loads(rows[0]["metrics_json"])["ndcg"] == 0
    await worker.handle_abtest_job(job)
    assert db.list_abtest_results(test)[1] == 2
    assert db.get_abtest(test)["status"] == "completed"


def test_overlapping_job_deliveries_publish_one_pair(prepare):
    from concurrent.futures import ThreadPoolExecutor

    db, test, _, provider, job = prepare(arms=1, queries=1)
    provider.barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(asyncio.run, worker.handle_abtest_job(job)) for _ in range(2)]
        for future in futures:
            future.result(timeout=30)
    rows, count = db.list_abtest_results(test)
    assert count == 1
    stats = json.loads(db.get_abtest(test)["stats_json"])
    assert stats["aggregates"][rows[0]["arm_id"]]["ndcg"] == json.loads(rows[0]["metrics_json"])["ndcg"]


@pytest.mark.asyncio
async def test_older_observations_remain_exportable_and_do_not_enter_a_fresh_run(prepare):
    db, test, arms, _, job = prepare(queries=1)
    query = db.get_abtest_queries(test)[0]["query_id"]
    for value in (0, 1):
        db.insert_abtest_result(test, arms[0], query, ["1"], metrics={"ndcg": value})
    old_rows, _ = db.list_abtest_results(test)
    assert len({row["result_id"] for row in old_rows}) == 2
    assert service.compute_significance(db, test)[arms[0]][arms[1]] == 1.0
    await worker.handle_abtest_job(job)
    all_rows, total = db.list_abtest_results(test)
    assert total == 4
    assert {r["result_id"] for r in old_rows} <= {r["result_id"] for r in all_rows}
    assert service.compute_significance(db, test) == json.loads(db.get_abtest(test)["stats_json"])["significance"]


@pytest.mark.asyncio
async def test_stale_delivery_cannot_replace_completed_summary(prepare, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    db, test, _, _, job = prepare(arms=1, queries=1)
    building, release = Event(), Event()
    build = service.build_collections_vector_only

    async def blocked_build(*args, **kwargs):
        if not building.is_set():
            building.set()
            if not release.wait(timeout=15):
                raise AssertionError("concurrent delivery failed to finish")
            raise service.EmbeddingsABTestRunError("provider disconnected")
        return await build(*args, **kwargs)

    monkeypatch.setattr(service, "build_collections_vector_only", blocked_build)
    with ThreadPoolExecutor(max_workers=1) as pool:
        stale = pool.submit(asyncio.run, worker.handle_abtest_job(dict(job, max_retries=0)))
        try:
            assert building.wait(timeout=10)
            await worker.handle_abtest_job(job)
            saved = db.get_abtest(test)["stats_json"]
        finally:
            release.set()
        with pytest.raises(service.EmbeddingsABTestRunError):
            stale.result(timeout=10)
    row = db.get_abtest(test)
    assert (row["status"], row["stats_json"]) == ("completed", saved)


@pytest.mark.asyncio
async def test_redelivery_after_a_new_completed_run_preserves_the_new_summary(prepare):
    db, test, arms, provider, old = prepare(arms=1, queries=1)
    await worker.handle_abtest_job(old)
    provider.succeed_empty = True
    await worker.handle_abtest_job(dict(old, uuid="new-run", id=28))
    latest = db.get_abtest(test)["stats_json"]
    assert json.loads(latest)["aggregates"][arms[0]]["ndcg"] == 0
    await worker.handle_abtest_job(old)
    assert db.get_abtest(test)["stats_json"] == latest
    assert db.list_abtest_results(test)[1] == 2
    assert len(provider.calls) == 2


@pytest.mark.parametrize("late_failure", [True, False], ids=["late-failure", "late-completion"])
def test_superseded_worker_cannot_publish_state_after_new_run(prepare, monkeypatch, late_failure):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    db, test, _, _, old = prepare(arms=1, queries=1)
    building, release = Event(), Event()
    build = service.build_collections_vector_only

    async def delayed_build(*args, **kwargs):
        if not building.is_set():
            building.set()
            assert release.wait(timeout=15)
            if late_failure:
                raise service.EmbeddingsABTestRunError("late retrieval error")
        return await build(*args, **kwargs)

    monkeypatch.setattr(service, "build_collections_vector_only", delayed_build)
    with ThreadPoolExecutor(max_workers=1) as pool:
        stale = pool.submit(asyncio.run, worker.handle_abtest_job(dict(old, max_retries=0)))
        try:
            assert building.wait(timeout=10)
            asyncio.run(worker.handle_abtest_job(dict(old, uuid="new-run", id=28)))
            latest = db.get_abtest(test)["stats_json"]
        finally:
            release.set()
        if late_failure:
            with pytest.raises(service.EmbeddingsABTestRunError):
                stale.result(timeout=10)
        else:
            stale.result(timeout=10)
    assert (db.get_abtest(test)["status"], db.get_abtest(test)["stats_json"]) == ("completed", latest)


@pytest.mark.asyncio
async def test_interrupted_fresh_run_significance_excludes_older_pairs(prepare):
    from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as api

    db, test, arms, provider, first = prepare(arms=2, queries=4)
    await worker.handle_abtest_job(first)
    previous = service.compute_significance(db, test)
    assert previous[arms[0]][arms[1]] == pytest.approx(0.125)
    provider.succeed_empty = True
    provider.fail_at = len(provider.calls) + 2
    with pytest.raises(service.EmbeddingsABTestRunError):
        await worker.handle_abtest_job(dict(first, id=28, uuid="new-run"))
    assert db.get_abtest(test)["status"] == "running"
    current = await api.get_embeddings_abtest_significance(
        test_id=test,
        metric="ndcg",
        current_user=SimpleNamespace(id=1),
    )
    assert current[arms[0]][arms[1]] == 1.0


@pytest.mark.asyncio
async def test_keyed_delete_clears_score_admissions_even_without_sqlite_cascades(prepare, monkeypatch):
    from contextlib import contextmanager

    db, test, _, _, job = prepare(arms=1, queries=1)
    await worker.handle_abtest_job(job)
    native = db.get_connection

    @contextmanager
    def legacy_connection():
        with native() as connection:
            connection.execute("PRAGMA foreign_keys=OFF")
            yield connection

    monkeypatch.setattr(db, "get_connection", legacy_connection)
    options = {"owner": "1", "remove_collection": lambda _: False}
    db.release_abtest_collections(test, delete_history=False, delete_idempotency=False, **options)
    with db.get_connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM embedding_abtest_score_runs").fetchone()[0] == 1
    db.release_abtest_collections(
        test, delete_history=True, delete_idempotency=True, delete_key="delete-score", **options
    )
    with db.get_connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM embedding_abtest_score_runs").fetchone()[0] == 0
    assert db.lookup_idempotency("emb_abtest_delete", "delete-score", "1") == test


@pytest.mark.asyncio
async def test_native_json_database_values_keep_ground_truth_and_measured_metrics(prepare, monkeypatch):
    from decimal import Decimal

    db, test, arms, _, job = prepare(queries=3)
    get_queries, get_scores = db.get_abtest_queries, db.get_abtest_run_scores

    def native_rows(rows, field):
        for row in rows:
            if isinstance(row[field], str):
                row[field] = json.loads(row[field], parse_float=Decimal)
            if field == "metrics_json":
                row["latency_ms"] = Decimal(str(row["latency_ms"]))
        return rows

    monkeypatch.setattr(db, "get_abtest_queries", lambda test_id: native_rows(get_queries(test_id), "ground_truth_ids"))
    monkeypatch.setattr(db, "get_abtest_run_scores", lambda *args: native_rows(get_scores(*args), "metrics_json"))
    await worker.handle_abtest_job(job)
    stats = json.loads(db.get_abtest(test)["stats_json"])
    assert stats["aggregates"][arms[0]]["ndcg"] == 1.0
    assert stats["significance"][arms[0]][arms[1]] == 0.25


@pytest.mark.asyncio
async def test_failed_hybrid_retrieval_with_fts_fallback_is_not_a_measured_hybrid_rank(prepare):
    db, test, _, provider, job = prepare("hybrid", arms=1, queries=1)
    provider.fail_at = 1
    provider.structured = provider.fts_fallback = True
    with pytest.raises(service.EmbeddingsABTestRunError, match="Hybrid retrieval failed"):
        await worker.handle_abtest_job(dict(job, max_retries=0))
    assert db.list_abtest_results(test)[1] == 0
    assert db.get_abtest(test)["status"] == "failed"


@pytest.mark.parametrize("owner", [None, "1"])
def test_legacy_result_pagination_reads_the_named_postgres_count(monkeypatch, owner):
    from contextlib import nullcontext
    from unittest.mock import Mock

    db = object.__new__(EvaluationsDatabase)
    db._abtest_store = None
    cursor = Mock()
    cursor.fetchone.return_value = {"total": 1}
    cursor.fetchall.return_value = [{"result_id": "res_1"}]
    conn = SimpleNamespace(cursor=lambda: cursor)
    monkeypatch.setattr(db, "get_connection", lambda: nullcontext(conn))
    assert db.list_abtest_results("abtest", created_by=owner) == ([{"result_id": "res_1"}], 1)
    assert "count(*) as total" in cursor.execute.call_args_list[0].args[0].lower()
