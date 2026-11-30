from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Evaluations.recipes.summarization_quality import (
    SummarizationQualityRecipe,
)


def test_summarization_recipe_validates_unlabeled_dataset_and_reserves_review_sample() -> None:
    recipe = SummarizationQualityRecipe()

    result = recipe.validate_dataset(
        [
            {"input": "First source text."},
            {"input": "Second source text."},
            {"input": "Third source text."},
            {"input": "Fourth source text."},
        ]
    )

    assert result["valid"] is True
    assert result["dataset_mode"] == "unlabeled"
    assert result["review_sample"]["required"] is True
    assert result["review_sample"]["sample_size"] == 3
    assert result["review_sample"]["sample_ids"] == ["sample-0", "sample-1", "sample-2"]


def test_summarization_recipe_builds_weighted_report_from_geval_metrics() -> None:
    recipe = SummarizationQualityRecipe()

    report = recipe.build_report(
        dataset_mode="labeled",
        review_sample={"required": False, "sample_size": 0, "sample_ids": []},
        weights={"grounding": 0.5, "coverage": 0.3, "usefulness": 0.2},
        candidate_results=[
            {
                "candidate_id": "candidate-openai",
                "candidate_run_id": "candidate-openai",
                "model": "gpt-4.1-mini",
                "provider": "openai",
                "cost_usd": 0.02,
                "sample_results": [
                    {
                        "sample_id": "sample-0",
                        "metrics": {
                            "grounding": 0.90,
                            "coverage": 0.85,
                            "usefulness": 0.80,
                        },
                        "latency_ms": 120.0,
                    },
                    {
                        "sample_id": "sample-1",
                        "metrics": {
                            "grounding": 0.86,
                            "coverage": 0.84,
                            "usefulness": 0.79,
                        },
                        "latency_ms": 140.0,
                    },
                ],
            },
            {
                "candidate_id": "candidate-local",
                "candidate_run_id": "candidate-local",
                "model": "llama3.1:8b",
                "provider": "ollama",
                "is_local": True,
                "cost_usd": 0.0,
                "sample_results": [
                    {
                        "sample_id": "sample-0",
                        "metrics": {
                            "grounding": 0.82,
                            "coverage": 0.80,
                            "usefulness": 0.81,
                        },
                        "latency_ms": 80.0,
                    },
                    {
                        "sample_id": "sample-1",
                        "metrics": {
                            "grounding": 0.81,
                            "coverage": 0.78,
                            "usefulness": 0.80,
                        },
                        "latency_ms": 82.0,
                    },
                ],
            },
        ],
    )

    assert report["best_overall"]["candidate_id"] == "candidate-openai"
    assert report["best_cheap"]["candidate_id"] == "candidate-local"
    assert report["best_local"]["candidate_id"] == "candidate-local"
    assert report["recommendation_slots"]["best_overall"]["candidate_run_id"] == "candidate-openai"
    assert report["candidates"][0]["metrics"]["quality_score"] > report["candidates"][1]["metrics"]["quality_score"]
    assert report["confidence_summary"]["sample_count"] == 2
    assert report["confidence_inputs"]["winner_margin"] > 0.0


def test_summarization_recipe_single_candidate_has_zero_winner_margin() -> None:
    recipe = SummarizationQualityRecipe()

    report = recipe.build_report(
        dataset_mode="labeled",
        review_sample={"required": False, "sample_size": 0, "sample_ids": []},
        weights={"grounding": 0.5, "coverage": 0.3, "usefulness": 0.2},
        candidate_results=[
            {
                "candidate_id": "candidate-openai",
                "candidate_run_id": "candidate-openai",
                "model": "gpt-4.1-mini",
                "provider": "openai",
                "sample_results": [
                    {
                        "sample_id": "sample-0",
                        "metrics": {
                            "grounding": 0.90,
                            "coverage": 0.85,
                            "usefulness": 0.80,
                        },
                    }
                ],
            }
        ],
    )

    assert report["confidence_inputs"]["winner_margin"] == 0.0

def test_labeled_historical_summary_without_a_reference_judgment_is_excluded():
    metrics = {"coherence": 4, "consistency": 5, "relevance": 5, "fluency": 3}
    sample = {"sample_id": "ferry", "metrics": metrics, "reference_summary": "The ferry leaves at noon."}
    historical = {"candidate_id": "old", "candidate_run_id": "old", "sample_results": [sample]}
    current = {"candidate_id": "new", "candidate_run_id": "new",
               "sample_results": [{**sample, "judgment_status": "completed"}]}
    report = SummarizationQualityRecipe().build_report(
        dataset_mode="labeled", review_sample={}, candidate_results=[historical, current],
    )
    assert report["unavailable_judgments"] == {"old": ["ferry"]}
    assert report["recommendation_slots"]["best_overall"]["candidate_run_id"] == "new"

@pytest.mark.parametrize("assessment,scores", [
    ("Provider evaluation failed.", [0, 0, 0, 0]),
    ("Validation error: Summary is empty.", [0, 0, 0, 0]),
    ("The summary has been evaluated on four key metrics.\nAverage scores: Fluency: 0.00,", [4, 4, 4, 0]),
    ("The summary is well-written and captures the main points effectively.", [4.5, 4.2, 4.3, 4.8]),
])
def test_historical_unlabeled_failures_and_fixture_scores_do_not_outweigh_a_measured_minimum(assessment, scores):
    def candidate(name, raw_scores, assessment):
        metrics = dict(zip(("coherence", "consistency", "relevance", "fluency"), raw_scores, strict=True))
        return {"candidate_id": name, "candidate_run_id": name, "sample_results": [{
            "sample_id": "ferry", "summary": "Depart at noon.", "reference_summary": None,
            "assessment": assessment, "metrics": metrics, "average_score": sum(raw_scores) / len(raw_scores),
        }]}

    report = SummarizationQualityRecipe().build_report(
        dataset_mode="unlabeled", review_sample={},
        candidate_results=[candidate("a-unmeasured", scores, assessment),
                           candidate("z-measured", [1, 1, 1, 1], "The summary has been evaluated on four key metrics.")],
    )
    assert report["unavailable_judgments"] == {"a-unmeasured": ["ferry"]}
    assert report["best_overall"]["candidate_id"] == "z-measured"
    assert report["best_overall"]["metrics"]["quality_score"] == 0.0
