"""Judged evidence across embedding recipe collection, reporting and configuration previews."""

from types import SimpleNamespace

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import _collect_embeddings_candidate_results
from tldw_Server_API.app.core.Evaluations.recipes.embeddings_recipe_hints import build_embedding_recipe_apply_preview
from tldw_Server_API.app.core.Evaluations.recipes.embeddings_retrieval import EmbeddingsRetrievalRecipe


def test_unjudged_queries_keep_review_and_latency_without_quality_support():
    recipe = EmbeddingsRetrievalRecipe()
    sample = {"required": True, "sample_size": 1, "sample_query_ids": ["q1"]}
    for count in (1, 20):
        candidates = [
            {
                "candidate_id": arm,
                "candidate_run_id": arm,
                "model": arm,
                "provider": "test",
                "is_local": True,
                "cost_usd": cost,
                "results": [{"ranked_ids": ["item"], "latency_ms": 20, "expected_ids": []} for _ in range(count)],
            }
            for arm, cost in (("a", 1.0), ("b", 2.0))
        ]
        report = recipe.build_report(dataset_mode="unlabeled", review_sample=sample, candidate_results=candidates)
        assert report["review_sample"] == sample  # nosec B101
        assert report["confidence_summary"]["sample_count"] == 0  # nosec B101
        assert report["confidence_summary"]["confidence"] == 0  # nosec B101
        for slot in ("best_local", "best_overall"):
            assert report["recommendation_slots"][slot]["reason_code"] == "not_available"  # nosec B101
        assert report["best_cheap"]["query_count"] == count  # nosec B101
        assert report["best_cheap"]["latency_ms"] == 20  # nosec B101


def test_explicit_zero_judgments_and_labels_survive_unjudged_rows():
    rows = [
        {"ranked_ids": ["no"], "expected_ids": ["yes"]},
        {"metrics": {"ndcg": 0.0, "mrr": 0.0, "recall_at_k": 0.0}},
        {"latency_ms": 12, "ranked_ids": ["no"]},
    ]
    report = EmbeddingsRetrievalRecipe().build_report(
        dataset_mode="unlabeled",
        review_sample={},
        candidate_results=[
            {"candidate_id": "a", "candidate_run_id": "a", "model": "a", "provider": "test", "results": rows}
        ],
    )
    assert report["confidence_summary"]["sample_count"] == 2  # nosec B101
    assert report["best_overall"]["quality_score"] == 0.0  # nosec B101


def test_old_unjudged_quality_winner_cannot_be_applied():

    report = {
        "run": {
            "run_id": "r",
            "recipe_id": "embeddings_model_selection",
            "status": "completed",
            "metadata": {"dataset_mode": "unlabeled"},
        },
        "recommendation_slots": {
            "best_overall": {
                "candidate_run_id": "arm",
                "metadata": {"provider": "openai", "model": "test", "apply_eligible": True, "quality_score": 0},
            }
        },
    }
    service = SimpleNamespace(get_report=lambda _: report)
    preview = build_embedding_recipe_apply_preview(service, "r", "best_overall", live_apply_supported=True)
    assert not preview["apply_eligible"] and not preview["apply_available"]  # nosec B101
    assert "judg" in preview["blocked_reason"].lower()  # nosec B101

    # An explicitly judged zero on the same unlabeled dataset is a genuine score.
    report["recommendation_slots"]["best_overall"]["metadata"]["judged_query_count"] = 1
    preview = build_embedding_recipe_apply_preview(service, "r", "best_overall", live_apply_supported=True)
    assert preview["apply_eligible"]  # nosec B101


def test_recipe_collector_distinguishes_historical_zeros_on_the_same_arm(tmp_path):

    db = EvaluationsDatabase(str(tmp_path / "prior-scores.db"))
    test_id = db.create_abtest(name="historical", config={}, created_by="tester")
    arm_id = db.upsert_abtest_arm(test_id, 0, "test", "model")
    query_ids = db.insert_abtest_queries(test_id, [{"text": "labeled", "expected_ids": [2]}, {"text": "unlabeled"}])
    for query_id in query_ids:
        db.insert_abtest_result(
            test_id=test_id,
            arm_id=arm_id,
            query_id=query_id,
            ranked_ids=["mid1_ch0"],
            scores=None,
            metrics={"mrr": 0, "recall_at_k": 0, "ndcg": 0},
            latency_ms=10,
        )
    rows = _collect_embeddings_candidate_results(
        db=db, test_id=test_id, user_id="tester", record=SimpleNamespace(metadata={})
    )
    report = EmbeddingsRetrievalRecipe().build_report(dataset_mode="mixed", review_sample={}, candidate_results=rows)
    assert report["confidence_summary"]["sample_count"] == 1  # nosec B101
    assert report["best_overall"]["quality_score"] == 0  # nosec B101
    assert report["best_overall"]["latency_ms"] == 10  # nosec B101


def test_partial_external_measurement_does_not_vote_in_composite_quality():
    rows = [{"metrics": {"recall_at_k": 0, "mrr": 0, "ndcg": 0}}, {"metrics": {"ndcg": 1}}]
    report = EmbeddingsRetrievalRecipe().build_report(
        dataset_mode="unlabeled",
        review_sample={},
        candidate_results=[{"candidate_id": "a", "candidate_run_id": "a", "model": "test", "results": rows}],
    )
    assert report["best_overall"]["sample_count"] == 1  # nosec B101
    assert report["best_overall"]["ndcg"] == 0.5  # nosec B101
    assert report["best_overall"]["quality_score"] == 0.0  # nosec B101
