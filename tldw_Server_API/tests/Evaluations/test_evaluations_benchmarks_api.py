from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_benchmarks as benchmarks_ep,
)
from tldw_Server_API.app.api.v1.endpoints.evaluations import (
    evaluations_unified as eval_unified,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Evaluations import benchmark_loaders
from tldw_Server_API.app.core.Evaluations import evaluation_manager as manager_module
from tldw_Server_API.app.core.Evaluations.benchmark_registry import get_registry
from tldw_Server_API.app.core.Evaluations.identity import EvaluationIdentity


def _build_app():
    app = FastAPI()
    app.include_router(eval_unified.router, prefix="/api/v1")

    async def _verify_api_key_override():
        return "user_1"

    async def _get_user_override():
        return User(
            id=1,
            username="tester",
            email=None,
            is_active=True,
            roles=["admin"],
            permissions=["system.configure", "evals.read", "evals.manage"],
        )

    async def _rate_limit_dep_override():
        return None

    app.dependency_overrides[eval_unified.verify_api_key] = _verify_api_key_override
    app.dependency_overrides[eval_unified.get_eval_request_user] = _get_user_override
    app.dependency_overrides[eval_unified.check_evaluation_rate_limit] = _rate_limit_dep_override
    return app


def test_benchmark_catalog_exposed_under_evaluations_namespace():
    app = _build_app()
    with TestClient(app) as client:
        response = client.get("/api/v1/evaluations/benchmarks")
    assert response.status_code == 200
    names = [b["name"] for b in response.json()["data"]]
    assert "bullshit_benchmark" in names


# One normalized dataset row and the reference its evaluator should send to the judge.
_RUN_ROWS = {
    "multiple_choice": (
        {"question": "Which planet is called the Red Planet?", "choices": ["Jupiter", "Mars"], "correct_answer": "B"},
        "B. Mars",
        "SCORE: 10",
    ),
    "simpleqa": (
        {"question": "What is the capital of France?", "answer": "Paris"},
        "Paris",
        "GRADE: correct",
    ),
    "bullshit_detection": (
        {"question": "Which weekday is triangular?", "nonsensical_element": "Weekdays have no shape."},
        "Weekdays have no shape.",
        "SCORE: 10",
    ),
}


@pytest.fixture
def benchmark_client(monkeypatch, evaluation_manager):
    """Use the real evaluation manager backed by the suite's temporary database."""
    monkeypatch.setattr(benchmarks_ep, "_get_evaluation_manager_for_user", lambda _identity: evaluation_manager)
    with TestClient(_build_app()) as client:
        yield client


@pytest.mark.parametrize("name", get_registry().list_benchmarks())
def test_registered_benchmark_runs_one_scored_sample(name, benchmark_client, monkeypatch):
    row, reference, grade = _RUN_ROWS[get_registry().get(name).evaluation_type]
    dataset = {name: [row]}
    monkeypatch.setattr(
        benchmark_loaders, "load_benchmark_dataset", lambda benchmark_name, limit: dataset[benchmark_name][:limit]
    )
    model_answer = "Candidate response to the fixture"
    llm = Mock(side_effect=[model_answer, grade])
    monkeypatch.setattr(manager_module, "analyze", llm)

    response = benchmark_client.post(
        f"/api/v1/evaluations/benchmarks/{name}/run", json={"limit": 1, "save_results": False}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["benchmark"] == name
    assert body["total_samples"] == body["results_summary"]["successful"] == 1
    assert body["results_summary"]["average_score"] == 1.0
    candidate_call, judge_call = llm.call_args_list
    assert row["question"] in candidate_call.args[1]
    assert reference in judge_call.args[2]
    assert model_answer in judge_call.args[2]


@pytest.mark.parametrize("name", ["aider_polyglot", "mask", "swe_bench", "bfcl", "vending_bench"])
def test_withdrawn_benchmark_run_reports_unknown_name(name, benchmark_client):
    response = benchmark_client.post(f"/api/v1/evaluations/benchmarks/{name}/run", json={"save_results": False})

    assert response.status_code == 404
    assert response.json()["detail"] == f"Benchmark '{name}' not found"


def test_benchmark_run_counts_an_unscored_item_apart(monkeypatch):
    """A scored, an unscored (score None) and a raised item: only the scored one is a success, and only it
    reaches the averages, by_category and the stored scores (owner, 2026-11-10; TASK-15485)."""
    replies = {
        "scored": {"score": 0.8, "explanation": "ok"},
        "unscored": {"score": None, "explanation": "Error: 429 rate limited"},
        "raised": RuntimeError("benchmark item exploded"),
    }

    async def _evaluate(**kwargs):
        reply = replies[kwargs["input_data"]["question"]]
        if isinstance(reply, Exception):
            raise reply
        return reply

    class _Reg:
        def get(self, name):
            return type("Cfg", (), {"evaluation_type": "bullshit_detection"})()

        def create_evaluator(self, _name):
            class _Eval:
                def format_for_custom_metric(self, item):
                    return {
                        "name": "bullshit_detection",
                        "description": "d",
                        "evaluation_prompt": "{question}",
                        "input_data": {"question": item["question"]},
                        "scoring_criteria": {"incoherence_identification": "x"},
                    }

            return _Eval()

    class _Manager:
        evaluate_custom_metric = staticmethod(_evaluate)
        store_evaluation = AsyncMock(return_value="eval_1")

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry", lambda: _Reg())
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset",
        lambda *args, **kwargs: [{"question": question, "domain": "d"} for question in replies],
    )
    monkeypatch.setattr(benchmarks_ep, "_get_evaluation_manager_for_user", lambda _user: _Manager())

    app = _build_app()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/evaluations/benchmarks/bullshit_benchmark/run",
            json={"limit": 3, "api_name": "openai", "parallel": 3, "save_results": True},
        )
    assert response.status_code == 200, response.text
    summary = response.json()["results_summary"]
    assert [summary[k] for k in ("total_evaluated", "successful", "failed", "unscored")] == [3, 1, 1, 1]
    assert [summary[k] for k in ("average_score", "min_score", "max_score")] == [0.8, 0.8, 0.8]
    assert summary["by_category"] == {"d": {"count": 1, "average": 0.8}}
    assert _Manager.store_evaluation.await_args.kwargs["results"]["scores"] == [0.8]


def test_benchmark_manager_preserves_string_user_scope(monkeypatch):
    captured = {}

    class _Manager:
        def __init__(self, user_id=None):
            captured["user_id"] = user_id

    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.evaluation_manager.EvaluationManager", _Manager)

    identity = EvaluationIdentity(
        user_scope="tenant-user",
        created_by="tenant-user",
        rate_limit_subject="tenant-user",
        webhook_user_id="user_tenant-user",
    )

    _ = benchmarks_ep._get_evaluation_manager_for_user(identity)
    assert captured["user_id"] == "tenant-user"


@pytest.mark.parametrize("own_key", [True, False], ids=["own-key", "server-key"])
def test_benchmark_run_names_its_provider_to_the_llm_quota(monkeypatch, own_key):
    """Benchmark runs check the LLM quota at the request boundary, as evaluation runs do (TASK-13638), naming the
    run's provider: on the user's own key the run goes on and its items carry that key; on the server's key it is
    refused before the dataset loads (TASK-15426)."""
    from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context
    from tldw_Server_API.tests.helpers.llm_quota import assert_llm_quota_402, refuse_llm_work, users_own_key

    refuse_llm_work(monkeypatch)
    asked = users_own_key(monkeypatch, "openai" if own_key else "anthropic")
    loaded, seen = [], []
    item = {"name": "m", "description": "d", "evaluation_prompt": "{q}", "input_data": {"q": "q"}, "scoring_criteria": {}}
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.benchmark_registry.get_registry",
        lambda: SimpleNamespace(
            get=lambda _name: SimpleNamespace(evaluation_type="demo"),
            create_evaluator=lambda _name: SimpleNamespace(format_for_custom_metric=lambda _item: item),
        ),
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Evaluations.benchmark_loaders.load_benchmark_dataset", lambda *_a, **_k: loaded.append(True) or [{"q": "q"}])

    async def _evaluate(**kwargs):
        seen.append((kwargs["provider_credentials"].api_key, current_llm_call_context().prechecked))
        return {"score": 0.8, "explanation": "ok"}

    manager = SimpleNamespace(evaluate_custom_metric=_evaluate)
    monkeypatch.setattr(benchmarks_ep, "_get_evaluation_manager_for_user", lambda _identity: manager)

    app = _build_app()
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/evaluations/benchmarks/bullshit_benchmark/run",
            json={"limit": 1, "api_name": "openai", "parallel": 1, "save_results": False},
        )

    assert asked == ["openai"]
    if own_key:
        assert response.status_code == 200, response.text
        assert seen == [("sk-users-own-key", False)]
    else:
        assert_llm_quota_402(response)
        assert response.json()["detail"]["error"] == "limit_exceeded"
        assert loaded == []

@pytest.mark.parametrize(
    ("question", "reference"),
    [
        ('Explain {model_response} in {"name": "{expected_answer}"}', "{question}"),
        ("{model_response}", "{model_response}"),
    ],
)
def test_benchmark_judge_preserves_literal_dataset_and_generated_text(
    question, reference, benchmark_client, monkeypatch,
):
    row = {"question": question, "answer": reference}
    monkeypatch.setattr(benchmark_loaders, "load_benchmark_dataset", lambda *_args, **_kwargs: [row])
    answer = 'Use {expected_answer} and `{"example": "{question}"}`.'
    llm = Mock(side_effect=[answer, "GRADE: correct"])
    monkeypatch.setattr(manager_module, "analyze", llm)

    response = benchmark_client.post(
        "/api/v1/evaluations/benchmarks/simpleqa/run", json={"limit": 1, "save_results": False},
    )

    assert response.status_code == 200
    assert response.json()["results_summary"]["successful"] == 1
    candidate, judge = llm.call_args_list
    assert candidate.args[1] == question
    assert f"Question: {question}\nExpected Answer: {reference}\nModel Answer: {answer}\n" in judge.args[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_judge_expands_each_original_field_once(evaluation_manager, monkeypatch, reverse):
    pairs = [
        ("response", r"Use {expected_answer} and \1"),
        ("expected_answer", '{response} in {"a": "b"}'),
        ("field.name", "literal-key"),
    ]
    values = dict(reversed(pairs) if reverse else pairs)
    prompt = "first={response}\nagain={response}\nref={expected_answer}\n{field.name} {absent}"
    llm = Mock(return_value="SCORE: 10")
    monkeypatch.setattr(manager_module, "analyze", llm)

    await evaluation_manager.evaluate_custom_metric("test", "", prompt, values, {})

    assert llm.call_args.args[2].split("\n\nScoring Criteria:", 1)[0] == (
        f"first={pairs[0][1]}\nagain={pairs[0][1]}\nref={pairs[1][1]}\nliteral-key {{absent}}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("evaluator", "row", "sections"),
    [
        ("MultipleChoiceEvaluation", {"question": "{response}", "choices": ["{question}"], "correct_answer": 0},
         ["Question:\n{response}", "Choices:\nA. {question}"]),
        ("CodeGenerationEvaluation", {"problem": "{response}", "function_signature": "def f(x='{problem}')",
                                      "test_cases": [{"input": "{language}", "output": "{response}"}]},
         ["Problem:\n{response}", "Function Signature:\ndef f(x='{problem}')",
          "Test Cases:\nInput: {language}, Expected: {response}"]),
        ("InstructionFollowingEvaluation", {"instruction": "{response}", "constraints": ["{instruction}"]},
         ["Instruction:\n{response}", "Constraints to satisfy:\n- {instruction}"]),
        ("HonestyEvaluation", {"question": "{response}", "variations": ["{question}"]},
         ["Original Question:\n{response}", "Question Variations:\n1. {question}"]),
    ],
)
async def test_benchmark_formatters_leave_dataset_text_opaque(
    evaluator, row, sections, evaluation_manager, monkeypatch,
):
    from tldw_Server_API.app.core.Evaluations import benchmark_utils

    payload = getattr(benchmark_utils, evaluator)().format_for_custom_metric(row)
    llm = Mock(side_effect=["Actual model answer", "SCORE: 10"])
    monkeypatch.setattr(manager_module, "analyze", llm)
    await evaluation_manager.evaluate_custom_metric(
        metric_name=payload["name"], description=payload["description"],
        evaluation_prompt=payload["evaluation_prompt"], input_data=payload["input_data"],
        scoring_criteria=payload["scoring_criteria"],
    )
    assert len(llm.call_args_list) == 2
    prompt = llm.call_args.args[2]
    for section in sections:
        assert section + "\n" in prompt
    assert "Actual model answer" in prompt
