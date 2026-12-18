"""Persisted A/B evidence carried into the embeddings recipe's recommendation slots."""

import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _collect_embeddings_candidate_results
from tldw_Server_API.app.core.Evaluations.recipes.embeddings_retrieval import EmbeddingsRetrievalRecipe


def _verify_report(db, size):
    test_id = "page-boundary"
    arms = ["A", "B"]
    queries_per_arm = (size + 1) // 2
    timestamp = "2026-01-01 00:00:00"
    query_rows = [(f"q{i:04}", test_id, "Example", '["target"]', timestamp) for i in range(queries_per_arm)]
    rows = []
    scores = {arm: [] for arm in arms}
    latencies = {arm: [] for arm in arms}
    expected = {arm: [] for arm in arms}
    for position in range(size):
        arm = arms[position // queries_per_arm]
        query = query_rows[position % queries_per_arm][0]
        hit = int(position < 120 if arm == arms[0] else position >= 1000)
        latency = 100 if position >= 1000 else 5
        ranked = '["target"]' if hit else '["other"]'
        metrics = json.dumps(dict.fromkeys(("recall_at_k", "mrr", "ndcg"), hit))
        rows.append((f"r{position:05}", test_id, arm, query, ranked, metrics, latency, timestamp))
        expected[arm].append(query)
        scores[arm].append(hit)
        latencies[arm].append(latency)

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO embedding_abtests (test_id,name,config_json,created_by) VALUES (?, ?, ?, ?)",
            (test_id, "persisted evidence", "{}", "user_51"),
        )
        cursor.executemany(
            "INSERT INTO embedding_abtest_arms (arm_id,test_id,arm_index,provider,model_id) VALUES (?,?,?,?,?)",
            [(arm, test_id, index, "local", arm) for index, arm in enumerate(arms)],
        )
        cursor.executemany(
            "INSERT INTO embedding_abtest_queries (query_id,test_id,text,ground_truth_ids,created_at) VALUES (?,?,?,?,?)",
            query_rows,
        )
        # Insert tied timestamps out of identifier order, including across the page boundary.
        cursor.executemany(
            "INSERT INTO embedding_abtest_results (result_id,test_id,arm_id,query_id,ranked_ids,metrics_json,latency_ms,created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            rows[1::2] + rows[::2],
        )
        conn.commit()
    record = SimpleNamespace(metadata={})
    candidates = _collect_embeddings_candidate_results(db=db, test_id=test_id, user_id="51", record=record)
    observed = {c["candidate_id"]: [r["query_id"] for r in c["query_results"]] for c in candidates}
    assert {arm: len(ids) for arm, ids in observed.items()} == {arm: len(ids) for arm, ids in expected.items()}  # nosec B101
    assert observed == expected  # nosec B101
    assert _collect_embeddings_candidate_results(db=db, test_id=test_id, user_id="52", record=record) == []  # nosec B101
    report = EmbeddingsRetrievalRecipe().build_report(dataset_mode="labeled", review_sample={}, candidate_results=candidates)
    means = {arm: sum(values) / len(values) for arm, values in scores.items()}
    for candidate in report["candidates"]:
        arm = candidate["candidate_id"]
        assert candidate["sample_count"] == len(expected[arm])  # nosec B101
        assert candidate["latency_ms"] == pytest.approx(sum(latencies[arm]) / len(latencies[arm]))  # nosec B101
        assert candidate["quality_score"] == pytest.approx(means[arm])  # nosec B101
    assert report["best_overall"]["candidate_id"] == max(means, key=means.get)  # nosec B101

    if size > 1000:
        # A later append belongs to the next report, even if it commits between fetches.
        with closing(db.iter_abtest_recipe_result_pages(test_id, created_by="51")) as snapshot:
            first_page = next(snapshot)
            with db.get_connection() as conn:
                conn.execute(
                    "INSERT INTO embedding_abtest_results (result_id,test_id,arm_id,query_id,ranked_ids,created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)", ("r-last", test_id, arms[0], query_rows[0][0], "[]", "2026-02-01 00:00:00"),
                )
                conn.commit()
            assert len(first_page) == 1000  # nosec B101
            assert len(first_page) + sum(len(page) for page in snapshot) == size  # nosec B101
            assert first_page[0]["query_id"] == expected[arms[0]][0]  # nosec B101
        assert sum(len(page) for page in db.iter_abtest_recipe_result_pages(test_id, created_by="51")) == size + 1  # nosec B101


@pytest.mark.parametrize("persistence", ["sqlalchemy", "legacy"])
@pytest.mark.parametrize("size", [999, 1000, 1001, 1200])
def test_complete_sqlite_recipe_report(tmp_path, monkeypatch, persistence, size):
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", persistence)
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    assert (db._abtest_store is not None) == (persistence == "sqlalchemy")  # nosec B101
    with db.get_connection() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    _verify_report(db, size)


@pytest.mark.postgres
@pytest.mark.parametrize("persistence", ["sqlalchemy", "legacy"])
def test_complete_postgres_recipe_report(pg_database_config, monkeypatch, persistence):
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend

    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", persistence)
    backend = PostgreSQLBackend(pg_database_config)
    try:
        db = EvaluationsDatabase(None, backend=backend)
        assert (db._abtest_store is not None) == (persistence == "sqlalchemy")  # nosec B101
        _verify_report(db, 1200)
    finally:
        backend.get_pool().close_all()


def test_relative_sqlite_path_reads_the_configured_ab_store(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.DB_Management import db_path_utils

    run_directory = tmp_path / "working-directory"
    run_directory.mkdir()
    monkeypatch.chdir(run_directory)
    monkeypatch.setattr(db_path_utils, "get_project_root", lambda: str(tmp_path))
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "sqlalchemy")
    db = EvaluationsDatabase("relative.db")
    test_id = db.create_abtest("relative path", {}, created_by="51")
    arm = db.upsert_abtest_arm(test_id, 0, "local", "A")
    query, = db.insert_abtest_queries(test_id, [{"text": "question", "expected_ids": ["target"]}])
    db.insert_abtest_result(test_id, arm, query, ["target"])
    candidates = _collect_embeddings_candidate_results(db=db, test_id=test_id, user_id="51", record=SimpleNamespace(metadata={}))
    assert [r["query_id"] for r in candidates[0]["query_results"]] == [query]  # nosec B101
