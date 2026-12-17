"""Exercise the G-Eval scales through both recipe reports and the real reference judge."""

import pytest

from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution
from tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality import RAGAnswerQualityRecipe
from tldw_Server_API.app.core.Evaluations.recipes.reporting import reference_judgment_score
from tldw_Server_API.app.core.Evaluations.recipes.summarization_quality import SummarizationQualityRecipe
from tldw_Server_API.tests.Evaluations.test_geval_judge_contract import record_provider


def candidate(name: str, sample: dict) -> dict:
    return {"candidate_id": name, "candidate_run_id": name, "sample_results": [{"sample_id": "ferry", **sample}]}


@pytest.mark.parametrize(
    "dimension,maximum,summary_key,weight",
    [
        ("consistency", 5, "grounding", 1.0),
        ("relevance", 5, "coverage", 1.0),
        ("coherence", 5, "usefulness", 0.5),
        ("fluency", 3, "usefulness", 0.5),
    ],
)
def test_reports_rank_raw_judgments_on_their_metric_scales(
    monkeypatch: pytest.MonkeyPatch, dimension: str, maximum: int, summary_key: str, weight: float
) -> None:
    summaries = []
    rag_runs = []
    for name, score in (("minimum", 1), ("middle", 2), ("maximum", maximum)):

        def response(prompt: str, score: int = score) -> str:
            return str(score) if f"{dimension.title()} (1-{maximum})" in prompt else "1"

        prompts = record_provider(monkeypatch, response)
        sample = execution._score_sample(
            query="When does the ferry leave?",
            contexts=[{"text": "The ferry leaves at noon."}],
            answer="It leaves at noon.",
            reference_answer="Twelve o'clock.",
            expected_behavior="answer",
            candidate={},
            run_config={"judge_config": {"provider": "openai", "model": "judge", "api_key": "fixture"}},
            supervision_mode="reference_answer",
            grounding_threshold=0.0,
            weights={"grounding": 1.0},
        )
        assert len(prompts) == 4
        raw = sample["reference_comparison"]["metrics"]
        assert raw == {**dict.fromkeys(("consistency", "relevance", "coherence", "fluency"), 1), dimension: score}
        summaries.append(candidate(name, {"metrics": raw, "judgment_status": "completed"}))
        rag_runs.append(candidate(name, sample))
    summary = SummarizationQualityRecipe().build_report(
        dataset_mode="labeled", review_sample={}, candidate_results=summaries
    )
    rag = RAGAnswerQualityRecipe().build_report(
        dataset_mode="labeled",
        review_sample={},
        supervision_mode="reference_answer",
        grounding_threshold=0.0,
        candidate_results=rag_runs,
    )
    for report in (summary, rag):
        assert [c["candidate_id"] for c in report["candidates"]] == ["maximum", "middle", "minimum"]
        assert report["best_overall"]["candidate_id"] == "maximum"
    by_name = {c["candidate_id"]: c["metrics"] for c in summary["candidates"]}
    for name, normalized in (("minimum", 0.0), ("middle", 1 / (maximum - 1)), ("maximum", 1.0)):
        assert by_name[name][summary_key] == pytest.approx(weight * normalized)
    # All three runs have identical lexical evidence. The reference mean alone changes
    # the blend, by 40% in grounding and 50% in relevance.
    by_name = {c["candidate_id"]: c["metrics"] for c in rag["candidates"]}
    for name, mean in (("middle", 1 / (4 * (maximum - 1))), ("maximum", 0.25)):
        assert by_name[name]["grounding"] - by_name["minimum"]["grounding"] == pytest.approx(0.4 * mean)
        assert by_name[name]["answer_relevance"] - by_name["minimum"]["answer_relevance"] == pytest.approx(0.5 * mean)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "not a score"])
def test_summary_report_keeps_named_unit_scores_and_ignores_unmeasured_scores(bad: object) -> None:
    measured = {"grounding": 1.0, "coverage": 0.5, "usefulness": 0.0}
    report = SummarizationQualityRecipe().build_report(
        dataset_mode="labeled",
        review_sample={},
        candidate_results=[
            candidate("measured", {"metrics": measured}),
            candidate("invalid", {"metrics": {**measured, "coverage": bad}}),
        ],
    )
    assert [c["candidate_id"] for c in report["candidates"]] == ["measured"]
    result = report["best_overall"]["metrics"]
    assert {key: result[key] for key in measured} == measured


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "not a score"])
def test_reference_report_excludes_unmeasured_reference_artifact(bad: object) -> None:
    artifact = {"status": "ok", "metrics": {"fluency": bad}}
    rubric = {"grounding": 1.0, "answer_relevance": 1.0, "format_style": 1.0, "abstention_behavior": 1.0}
    report = RAGAnswerQualityRecipe().build_report(
        dataset_mode="labeled",
        review_sample={},
        supervision_mode="reference_answer",
        candidate_results=[candidate("invalid", {"metrics": rubric, "reference_comparison": artifact})],
    )
    assert report["unavailable_judgments"] == {"invalid": ["ferry"]}
    assert report["best_overall"] is None


def test_historical_partial_reference_uses_its_available_dimension() -> None:
    comparison = {"metrics": {"fluency": "2", "coherence": float("nan")}}
    assert reference_judgment_score(comparison) == 0.5
