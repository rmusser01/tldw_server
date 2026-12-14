"""Public aggregate score contracts for Prompt Studio."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import EvaluationMetrics


def test_empty_aggregate_preserves_zero_counts_and_omits_undefined_median() -> None:
    assert EvaluationMetrics.calculate_aggregate_metrics([]) == {
        "total_tests": 0,
        "passed": 0,
        "failed": 0,
        "average_score": 0.0,
        "pass_rate": 0.0,  # nosec B105 - numeric proportion of passing cases
        "min_score": 0.0,
        "max_score": 0.0,
    }


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([0.5], 0.5), ([0, 1], 0.5), ([1, 0.2, 0, 0.8], 0.5), ([0.7, 0, 0.9], 0.7)],
)
def test_median_preserves_aggregate_shape_and_inclusive_threshold(scores: list[float], expected: float) -> None:
    passed = sum(score >= 0.5 for score in scores)
    assert EvaluationMetrics.calculate_aggregate_metrics([{"score": score} for score in scores]) == {
        "total_tests": len(scores),
        "passed": passed,
        "failed": len(scores) - passed,
        "average_score": sum(scores) / len(scores),
        "pass_rate": passed / len(scores),
        "min_score": min(scores),
        "max_score": max(scores),
        "median_score": expected,
    }


@given(st.lists(st.integers(min_value=0, max_value=100), min_size=1, max_size=40))
def test_complementary_scores_have_half_median(values: list[int]) -> None:
    results = [{"score": score / 100} for value in values for score in (value, 100 - value)]
    assert EvaluationMetrics.calculate_aggregate_metrics(results)["median_score"] == pytest.approx(0.5)
