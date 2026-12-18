"""Numerical and work-bound regressions for one-to-one proposition scoring."""

from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chunking.utils import proposition_eval as scoring
from tldw_Server_API.app.core.Evaluations import proposition_limits as limits

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("method", ["semantic", "jaccard"])
@pytest.mark.parametrize("second", ["black cat", "black cat sleeps"])
def test_contested_reference_uses_best_remaining_match(method, second):
    if method == "semantic":
        pytest.importorskip("sklearn")
    result = scoring.evaluate_propositions(
        ["black cat", "black cat", "dog"], ["black cat", second], method=method, threshold=0.4
    )
    assert (result.matched, result.precision, result.recall, result.f1) == pytest.approx((2, 2 / 3, 1, 0.8))
    assert result.details["effective_method"] == method
    assert result.details["matched_reference_indices"] == 2


def test_equal_scores_choose_first_eligible_reference():
    result = scoring.evaluate_propositions(["red blue", "blue"], ["red", "blue"], "jaccard", 0.5)
    assert (result.matched, result.precision, result.recall, result.f1) == (2, 1, 1, 1)


@pytest.mark.parametrize(
    ("extracted", "reference", "scores"),
    [
        ([" "], [""], (0, 1, 1, 1)),
        ([" "], ["x"], (0, 0, 0, 0)),
        (["x", "y"], ["X", "z"], (1, 0.5, 0.5, 0.5)),
        (["?!"], ["?!"], (1, 1, 1, 1)),
    ],
)
def test_empty_tokens_and_no_vectorizable_vocabulary(extracted, reference, scores):
    result = scoring.evaluate_propositions(extracted, reference)
    assert (result.matched, result.precision, result.recall, result.f1) == scores
    assert result.details["requested_method"] == "semantic"
    if result.total_extracted and result.total_reference:
        assert result.details["effective_method"] == "jaccard"


def test_missing_dependency_honors_explicit_threshold(monkeypatch):
    monkeypatch.setattr(scoring, "_SKLEARN_AVAILABLE", False)
    for threshold, count in [(0.5, 1), (0.6, 0)]:
        result = scoring.evaluate_propositions(["red blue"], ["red"], "semantic", threshold)
        assert result.matched == count
        assert result.details["method"] == 0.0
        assert result.details["requested_method"] == "semantic"
        assert result.details["effective_method"] == "jaccard"
        assert result.details["threshold"] == threshold


def test_jaccard_tokenizes_once_per_claim(monkeypatch):
    tokenize = Mock(wraps=scoring.simple_tokenize)
    monkeypatch.setattr(scoring, "simple_tokenize", tokenize)
    claims = [f"word {i}" for i in range(30)]
    result = scoring.evaluate_propositions(claims, claims, "jaccard")
    assert result.matched == len(claims)
    assert tokenize.call_count == 2 * len(claims)
    assert result.avg_prop_len_tokens == 2


def test_semantic_block_boundary_retains_previous_assignments(monkeypatch):
    pytest.importorskip("sklearn")
    shapes = []
    similarity = scoring.cosine_similarity

    def measure(left, right):
        scores = similarity(left, right)
        shapes.append(scores.size)
        return scores

    monkeypatch.setattr(scoring, "cosine_similarity", measure)
    monkeypatch.setattr(scoring, "MAX_SIMILARITY_CELLS", 12, raising=False)
    result = scoring.evaluate_propositions(["red", "green", "red", "blue"], ["red", "green", "blue", "yellow"])
    assert result.matched == 3
    assert max(shapes) <= 12


def test_input_rejected_before_vectorization(monkeypatch):
    pytest.importorskip("sklearn")
    scorer = Mock(side_effect=AssertionError("excessive work reached TF-IDF"))
    monkeypatch.setattr(scoring, "TfidfVectorizer", scorer)
    monkeypatch.setattr(limits, "MAX_COMPARISONS", 8)
    with pytest.raises(ValueError, match="comparisons"):
        scoring.evaluate_propositions(["red"] * 3, ["red"] * 3)
    scorer.assert_not_called()


_CLAIMS = st.lists(st.sampled_from(["red", "red blue", "blue", "green", "green red"]), max_size=9)


@given(_CLAIMS, _CLAIMS, st.sampled_from([0.0, 0.5, 1.0]))
def test_jaccard_agrees_with_ordered_removal(extracted, reference, threshold):
    remaining = [set(r.split()) for r in reference]
    for claim in extracted:
        if not remaining:
            break
        words = set(claim.split())
        scores = [len(words & other) / len(words | other) for other in remaining]
        if max(scores) >= threshold:
            remaining.pop(scores.index(max(scores)))
    result = scoring.evaluate_propositions(extracted, reference, "jaccard", threshold)
    assert result.matched == len(reference) - len(remaining)


def test_identical_semantic_claims_meet_exact_threshold_despite_cosine_roundoff():
    pytest.importorskip("sklearn")
    claim = " ".join(f"term{i}" for i in range(13))
    result = scoring.evaluate_propositions([claim] * 2, [claim] * 2, threshold=1.0)
    assert (result.matched, result.precision, result.recall, result.f1) == (2, 1, 1, 1)
