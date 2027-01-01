"""RAG answer-quality scoring uses the same contract at launch, execution and reporting."""

import math
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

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
    {"weights": {"grounding": "-1e-400"}},
    {"grounding_threshold": "-1e-400"},
    {"grounding_threshold": "1.00000000000000000001"},
    {"weights": {"grounding": "1__0"}},
    {"grounding_threshold": "0._5"},
    {"weights": {"grounding": True}},
    {"weights": {"grounding": False}},
    {"grounding_threshold": True},
    {"grounding_threshold": False},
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


@pytest.mark.parametrize("unit", ["1e-400", "1e400", 10**400])
def test_finite_relative_weights_normalize_even_outside_float_range(unit):
    weights = dict.fromkeys(KEYS, unit)
    config = RAGAnswerQualityRecipe().normalize_run_config({**CONFIG, "weights": weights})
    assert config["weights"] == dict.fromkeys(KEYS, 0.25)


@pytest.mark.parametrize(("threshold", "passes"), [("1e-400", False), ("5e-324", False), ("0", True), ("-0", True)])
def test_zero_grounding_only_passes_an_explicit_zero_threshold(threshold, passes):
    admitted = RAGAnswerQualityRecipe().normalize_run_config({**CONFIG, "grounding_threshold": threshold})
    with patch.object(execution, "_generate_answer_for_candidate", return_value="Unrelated."):
        report_inputs = _execute(admitted)["metadata"]["recipe_report_inputs"]
    candidate = report_inputs["candidate_results"][0]
    report = RAGAnswerQualityRecipe().build_report(**report_inputs)
    for metrics in (
        candidate["sample_results"][0]["metrics"], candidate["metrics"], report["candidates"][0]["metrics"],
    ):
        assert metrics["grounding"] == 0
        assert metrics["grounding_gate_passed"] is passes


def scoring_examples():
    """Generate reproducible finite cases spanning subnormals through maximum weights."""
    yield pytest.param((sys.float_info.max,) * 4, (1.0,) * 4, id="overflowing-total")
    yield pytest.param((4.0, 3.0, 2.0, 1.0), (0.9, 0.2, 0.75, 0.125), id="ordinary")
    yield pytest.param((5e-324, 5e-324, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), id="subnormal")
    for seed in range(100):
        rng = random.Random(seed)  # nosec B311 - fixed seeds reproduce numerical test vectors
        weights = [rng.choice((0.0, rng.random(), math.ldexp(rng.random(), rng.randint(-1074, 1024)))) for _ in KEYS]
        if not any(weights):
            weights[0] = 1.0
        metrics = [rng.choice((0.0, 1.0, rng.random(), math.ldexp(rng.random(), rng.randint(-1074, 0)))) for _ in KEYS]
        yield pytest.param(weights, metrics, id=f"finite-{seed}")


@pytest.mark.parametrize(("raw", "metrics"), scoring_examples())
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
