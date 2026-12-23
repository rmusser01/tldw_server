"""Paired retrieval significance through the evaluation database and public route."""

import json
from contextlib import contextmanager
from fractions import Fraction
from math import comb
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import strategies as st
from sqlalchemy import MetaData, Text, create_engine, event
from sqlalchemy.engine import Engine

from tldw_Server_API.app.api.v1.endpoints.evaluations import evaluations_embeddings_abtest as endpoint
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import EmbeddingsABTestConfig
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import _normalize_sqlalchemy_postgres_url
from tldw_Server_API.app.core.Evaluations import embeddings_abtest_service as service
from tldw_Server_API.app.core.Evaluations import unified_evaluation_service
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_repository import (
    Base,
    EmbeddingABTestRepository,
    EmbeddingsABTestStore,
    RepositoryConfig,
)


def _seed(db, *, result_prefix: str | None = None):
    test_id = db.create_abtest("paired", {}, created_by="alice")
    a, b, c = [db.upsert_abtest_arm(test_id, i, "precomputed", str(i)) for i in range(3)]
    queries = db.insert_abtest_queries(test_id, [{"text": f"query {i}"} for i in range(7)])
    next_id = 0

    def add(arm, query, **metrics):
        nonlocal next_id
        next_id += 1
        result_id = f"{result_prefix}{next_id}" if result_prefix else None
        return db.insert_abtest_result(
            test_id,
            arm,
            query,
            ["doc"],
            metrics=metrics,
            ranked_documents=["bulky document"],
            scores=[0.1],
            result_id=result_id,
        )

    # A rerun writes a replacement observation for this arm and query.
    earlier = add(a, queries[0], ndcg=0, hit_at_k=1)
    with db.get_connection() as connection:
        connection.execute(
            "UPDATE embedding_abtest_results SET created_at = '2020-01-01 00:00:00' WHERE result_id = ?",
            (earlier,),
        )
        connection.commit()
    for i, query in enumerate(queries[:5]):
        add(a, query, ndcg=1 if i < 4 else 0, hit_at_k=0, recall_at_k=1, mrr=0.5)
        add(b, query, ndcg=0, hit_at_k=1 if i < 4 else 0, recall_at_k=1, mrr=0.5)
    add(a, queries[5], mrr=0.5)  # This row has no nDCG observation.
    add(b, queries[5], ndcg=1)
    add(a, queries[6], ndcg=0)  # B did not answer this query.
    # A retained orphan association from a different test is not a paired observation.
    other_id = db.create_abtest("other", {}, created_by="bob")
    (foreign,) = db.insert_abtest_queries(other_id, [{"text": "foreign"}])
    add(a, foreign, ndcg=0)
    add(b, foreign, ndcg=1)
    return test_id, (a, b, c)


@pytest.mark.integration
def test_all_paired_metrics_skip_absent_values_and_calculate_each_pair_once(abtest_database, monkeypatch):
    test_id, (a, b, c) = _seed(abtest_database)
    monkeypatch.setattr(service, "_SIGNIFICANCE_BATCH_SIZE", 2, raising=False)
    calls = []
    original = service._sign_test_pvalue

    def counted(wins, losses):
        calls.append((wins, losses))
        return original(wins, losses)

    monkeypatch.setattr(service, "_sign_test_pvalue", counted)
    for metric, pair in (("ndcg", 0.125), ("hit_at_k", 0.125), ("recall_at_k", 1.0), ("mrr", 1.0)):
        matrix = service.compute_significance(abtest_database, test_id, metric)
        assert matrix == {a: {a: 1.0, b: pair, c: 1.0}, b: {a: pair, b: 1.0, c: 1.0}, c: {a: 1.0, b: 1.0, c: 1.0}}  # nosec B101
        assert len(calls) == 3  # nosec B101
        calls.clear()
    with pytest.raises(ValueError, match="metric"):
        service.compute_significance(abtest_database, test_id, "misspelled")


@contextmanager
def _trace_sqlite_reads(abtest_database, monkeypatch):
    seen: list[str] = []
    batch_sizes: list[int | None] = []
    connect = abtest_database.get_connection

    @contextmanager
    def traced():
        with connect() as connection:
            connection.set_trace_callback(seen.append)
            wrapped = Mock(wraps=connection)
            cursor = Mock(wraps=connection.cursor())
            wrapped.cursor.return_value = cursor
            yield wrapped
            batch_sizes.extend(call.args[0] for call in cursor.fetchmany.call_args_list)

    def trace(_conn, _cursor, statement, _params, context, _many):
        seen.append(statement)
        if "embedding_abtest_results" in statement:
            batch_sizes.append(context.execution_options.get("yield_per"))

    monkeypatch.setattr(abtest_database, "get_connection", traced)
    event.listen(Engine, "before_cursor_execute", trace)
    try:
        yield seen, batch_sizes
    finally:
        event.remove(Engine, "before_cursor_execute", trace)


@pytest.mark.integration
@pytest.mark.parametrize("abtest_database", ["sqlite-repo", "sqlite-legacy"], indirect=True)
def test_sqlite_significance_reads_only_the_metric_projection(abtest_database, monkeypatch):
    test_id, _ = _seed(abtest_database)
    monkeypatch.setattr(service, "_SIGNIFICANCE_BATCH_SIZE", 2, raising=False)
    with _trace_sqlite_reads(abtest_database, monkeypatch) as (seen, batch_sizes):
        service.compute_significance(abtest_database, test_id)
    metric_reads = [s.lower() for s in seen if "embedding_abtest_results" in s.lower()]
    assert metric_reads  # nosec B101
    assert batch_sizes and set(batch_sizes) == {2}  # nosec B101
    assert all("ranked_" not in s and "rerank_scores" not in s and "*" not in s for s in metric_reads)  # nosec B101


@pytest.mark.integration
@pytest.mark.asyncio
async def test_run_abtest_full_persists_paired_significance(abtest_database, monkeypatch):
    db = abtest_database
    execution_id = "paired-significance-run"
    test_id, (a, b, _) = _seed(db, result_prefix=service.abtest_result_prefix(execution_id))
    cfg = EmbeddingsABTestConfig.model_validate(
        {
            "arms": [{"provider": "local", "model": "small"}],
            "media_ids": [],
            "queries": [{"text": "query"}],
            "retrieval": {"k": 1},
        }
    )
    monkeypatch.setenv("EMBEDDINGS_ENFORCE_POLICY", "false")

    async def precomputed(*_args, **_kwargs):
        return {}

    monkeypatch.setattr(service, "build_collections_vector_only", precomputed)
    monkeypatch.setattr(service, "run_vector_search_and_score", precomputed)
    await service.run_abtest_full(db, cfg, test_id, "alice", None, execution_id=execution_id)
    saved = db.get_abtest(test_id)
    stats = saved["stats_json"]
    if isinstance(stats, str):
        stats = json.loads(stats)
    assert saved["status"] == "completed"  # nosec B101
    assert stats["significance"][a][b] == 0.125  # nosec B101
    assert stats["significance"] == service.compute_significance(db, test_id)  # nosec B101


@pytest.mark.integration
def test_mounted_significance_endpoint_honors_owner_and_metric(abtest_database, monkeypatch):
    db = abtest_database
    test_id, (a, b, _) = _seed(db)
    expected = service.compute_significance(db, test_id)

    def user(request: Request):
        return SimpleNamespace(id_str=request.headers["X-Test-Owner"])

    monkeypatch.setattr(
        unified_evaluation_service,
        "get_unified_evaluation_service_for_user",
        lambda _scope: SimpleNamespace(db=db),
    )
    app = FastAPI()
    app.include_router(endpoint.abtest_router, prefix="/api/v1/evaluations")
    app.dependency_overrides.update(
        {
            endpoint.get_eval_request_user: user,
            endpoint.verify_api_key: lambda: "test",
            endpoint.check_evaluation_rate_limit: lambda: None,
        }
    )
    url = f"/api/v1/evaluations/embeddings/abtest/{test_id}/significance"
    with TestClient(app, headers={"X-Test-Owner": "alice"}) as client:
        assert client.get(url).json() == expected  # nosec B101
        assert client.get(url, params={"metric": "mrr"}).json()[a][b] == 1.0  # nosec B101
        assert client.get(url, params={"metric": "latency_ms"}).status_code == 422  # nosec B101
        assert client.get(url, headers={"X-Test-Owner": "bob"}).status_code == 404  # nosec B101


@pytest.mark.integration
def test_decisive_rows_beyond_100000_are_included(abtest_database):
    db = abtest_database
    test_id = db.create_abtest("large", {}, created_by="alice")
    a, b = [db.upsert_abtest_arm(test_id, i, "local", str(i)) for i in range(2)]
    with db.get_connection() as conn:
        conn.execute(
            """
            WITH RECURSIVE numbers(n) AS (VALUES(1) UNION ALL SELECT n+1 FROM numbers WHERE n < 50004)
            INSERT INTO embedding_abtest_queries (query_id, test_id, text)
            SELECT CAST(n AS TEXT), ?, 'query' FROM numbers
        """,
            (test_id,),
        )
        conn.execute(
            """
            INSERT INTO embedding_abtest_results
                (result_id,test_id,arm_id,query_id,ranked_ids,metrics_json,created_at)
            SELECT a.arm_id || q.query_id, a.test_id, a.arm_id, q.query_id, '[]', '{"ndcg":0}', '2026-01-01 00:00:00'
            FROM embedding_abtest_queries q JOIN embedding_abtest_arms a ON a.test_id = q.test_id
            WHERE a.test_id = ?
        """,
            (test_id,),
        )
        conn.execute(
            "UPDATE embedding_abtest_results SET created_at='2026-01-02 00:00:00'"
            " WHERE test_id=? AND CAST(query_id AS INTEGER)>50000",
            (test_id,),
        )
        conn.execute(
            """UPDATE embedding_abtest_results SET metrics_json='{"ndcg":1}'
               WHERE test_id=? AND arm_id=? AND CAST(query_id AS INTEGER)>50000""",
            (test_id, a),
        )
        conn.commit()
    assert service.compute_significance(db, test_id)[a][b] == 0.125  # nosec B101


@pytest.mark.postgres
def test_native_standalone_repository_keeps_historical_text_json(pg_temp_db):
    # Recreate the standalone layout (before JSONB), including a result pair
    # written via the historical TEXT columns before the current repository opens.
    url = _normalize_sqlalchemy_postgres_url(pg_temp_db["dsn"])
    engine = create_engine(url)
    historical = MetaData()
    json_columns = {
        "config_json", "stats_json", "metadata_json", "ground_truth_ids", "ranked_ids", "scores",
        "metrics_json", "ranked_distances", "ranked_metadatas", "ranked_documents", "rerank_scores",
    }
    for table in Base.metadata.sorted_tables:
        old_table = table.to_metadata(historical)
        for column in old_table.columns:
            if column.name in json_columns:
                column.type = Text()
    test_id, a, b = "historical", "a", "b"
    try:
        with engine.begin() as conn:
            historical.create_all(conn)
            conn.exec_driver_sql("""
                INSERT INTO embedding_abtests (test_id,name,created_by,created_at,status,config_json)
                VALUES ('historical','before upgrade','alice',now(),'completed','{}')
            """)
            conn.exec_driver_sql("""
                INSERT INTO embedding_abtest_arms (arm_id,test_id,arm_index,provider,model_id,status)
                VALUES ('a','historical',0,'local','a','ready'), ('b','historical',1,'local','b','ready')
            """)
            conn.exec_driver_sql("""
                INSERT INTO embedding_abtest_queries (query_id,test_id,text,created_at)
                VALUES ('old','historical','old query',now())
            """)
            conn.exec_driver_sql("""
                INSERT INTO embedding_abtest_results (result_id,test_id,arm_id,query_id,ranked_ids,metrics_json,created_at)
                VALUES ('old-a','historical','a','old','[]','{"ndcg":1}',now()),
                       ('old-b','historical','b','old','[]','{"ndcg":0}',now())
            """)
    finally:
        engine.dispose()
    repo = EmbeddingABTestRepository.from_config(RepositoryConfig(url))
    store = EmbeddingsABTestStore(repo)
    try:
        assert store.get_abtest(test_id, created_by="alice")["name"] == "before upgrade"  # nosec B101
        for query in store.insert_abtest_queries(test_id, [{"text": str(i)} for i in range(3)]):
            for arm, score in ((a, 1), (b, 0)):
                store.insert_abtest_result(test_id, arm, query, ["doc"], metrics={"ndcg": score})
        with repo._engine.connect() as connection:
            stored_type = connection.exec_driver_sql(
                "SELECT pg_typeof(metrics_json)::text FROM embedding_abtest_results LIMIT 1"
            ).scalar_one()
        assert stored_type == "text"  # nosec B101
        assert service.compute_significance(store, test_id)[a][b] == 0.125  # nosec B101
    finally:
        repo._engine.dispose()


@given(st.integers(0, 55), st.integers(0, 55))
def test_sign_test_agrees_with_exact_binomial_reference(wins, losses):
    n = wins + losses
    numerator = 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1))
    reference = min(Fraction(1), Fraction(numerator, 2**n))
    assert service._sign_test_pvalue(wins, losses) == pytest.approx(float(reference), rel=1e-12, abs=0)  # nosec B101


def test_sign_test_preserves_representable_extreme_tail():
    assert service._sign_test_pvalue(1075, 0) == float.fromhex("0x0.0000000000001p-1022")  # nosec B101


@pytest.mark.parametrize(("n", "k"), [(1083, 1), (1092, 2), (1608, 100), (3023, 500)])
def test_subnormal_sign_tests_round_the_combined_tail(n, k):
    reference = (2 * sum(comb(n, i) for i in range(k + 1))) / (1 << n)
    assert service._sign_test_pvalue(k, n - k) == reference  # nosec B101


def test_large_nearly_balanced_sign_test_excludes_only_the_central_outcome():
    n = 40000
    reference = 1 - comb(n, n // 2) / 2**n
    assert service._sign_test_pvalue(20001, 19999) == pytest.approx(reference, rel=1e-12)  # nosec B101
