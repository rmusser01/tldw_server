"""RAG answer-quality scoring uses the same contract at launch, execution and reporting."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution
from tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality import RAGAnswerQualityRecipe

KEYS = ("grounding", "answer_relevance", "format_style", "abstention_behavior")
DATASET = [{"input": "Which color?", "contexts": [{"text": "The sky is blue."}]}]
CONFIG = {"candidates": [{"provider": "openai", "model": "example"}]}
INVALID = [
    {"weights": {"grounding": -1, "answer_relevance": 2}},
    {"weights": {"grounding": "NaN"}},
    {"weights": {"answer_relevance": "Infinity"}},
    {"weights": {"unknown": 1}},
    {"weights": dict.fromkeys(KEYS, 0)},
    {"weights": {"grounding": []}},
    {"grounding_threshold": "NaN"},
    {"grounding_threshold": "-Infinity"},
    {"grounding_threshold": {}},
]


def _execute(config):
    record = SimpleNamespace(metadata={"run_config": config, "inline_dataset": DATASET})
    return execution.execute_rag_answer_quality_recipe_run(record=record, db=None, user_id="1", service=None)


def _report(candidates, **config):
    return RAGAnswerQualityRecipe().build_report(
        dataset_mode="labeled", review_sample={}, candidate_results=candidates, **config
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("override", INVALID)
async def test_invalid_scoring_configuration_is_rejected_before_launch(
    async_api_client, auth_headers, monkeypatch, override
):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid scoring configuration reached run persistence")

    monkeypatch.setattr(EvaluationsDatabase, "create_recipe_run", unexpected)
    config = {**CONFIG, **override}
    for path in ("validate-dataset", "runs"):
        response = await async_api_client.post(
            f"/api/v1/evaluations/recipes/rag_answer_quality/{path}",
            json={"dataset": DATASET, "run_config": config},
            headers=auth_headers,
        )
        assert response.status_code == 400, response.text
        assert next(iter(override)) in response.text


@pytest.mark.parametrize("override", INVALID)
def test_stored_scoring_configuration_is_validated_before_inference_and_reporting(override):
    field = next(iter(override))
    with patch.object(execution, "_generate_answer_for_candidate") as provider:
        with pytest.raises(ValueError, match=field):
            _execute({**CONFIG, **override})
        provider.assert_not_called()
    with pytest.raises(ValueError, match=field):
        _report([], **override)


def test_implicit_and_explicit_defaults_share_the_same_persisted_configuration():
    recipe = RAGAnswerQualityRecipe()
    defaults = recipe.normalize_run_config(CONFIG)["weights"]
    assert recipe.normalize_run_config({**CONFIG, "weights": {}})["weights"] == defaults
    assert recipe.normalize_run_config({**CONFIG, "weights": defaults})["weights"] == defaults


def test_partial_weights_keep_unspecified_defaults_and_allow_zero():
    config = {**CONFIG, "weights": {"grounding": 0, "answer_relevance": "2"}}
    weights = RAGAnswerQualityRecipe().normalize_run_config(config)["weights"]
    assert weights == pytest.approx(dict(zip(KEYS, (0, 2 / 2.3, 0.2 / 2.3, 0.1 / 2.3))))


weight = st.floats(min_value=0, allow_nan=False, allow_infinity=False)
unit = st.floats(min_value=0, max_value=1, allow_nan=False, allow_infinity=False)


@given(raw=st.tuples(weight, weight, weight, weight).filter(any), metrics=st.tuples(unit, unit, unit, unit))
@example(raw=(sys.float_info.max,) * 4, metrics=(1.0,) * 4)
@example(raw=(5e-324, 5e-324, 0.0, 0.0), metrics=(1.0, 0.0, 0.0, 0.0))
def test_finite_weights_produce_the_same_bounded_scores_across_recipe_paths(raw, metrics):
    config = {**CONFIG, "weights": dict(zip(KEYS, raw))}
    admitted = RAGAnswerQualityRecipe().normalize_run_config(config)
    assert sum(admitted["weights"].values()) == pytest.approx(1)
    rubric = dict(zip(KEYS, metrics))
    with (
        patch.object(execution, "_generate_answer_for_candidate", return_value="Blue."),
        patch.object(execution, "_build_rubric_artifact", return_value=rubric),
    ):
        result = _execute(admitted)["metadata"]
    report = _report(
        **{k: result["recipe_report_inputs"][k] for k in ("weights", "grounding_threshold")},
        candidates=result["candidate_results"],
    )
    candidate = result["candidate_results"][0]
    scores = [
        candidate["sample_results"][0]["metrics"]["quality_score"],
        candidate["metrics"]["quality_score"],
        report["candidates"][0]["metrics"]["quality_score"],
    ]
    scale = max(raw)
    scaled = [value / scale for value in raw]
    expected = sum(w * m for w, m in zip(scaled, metrics)) / sum(scaled)
    assert all(0 <= score <= 1 for score in scores)
    assert scores == pytest.approx([expected] * 3)
