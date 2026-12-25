"""MCTS provider selection and actual token use through the Prompt Studio engine."""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Prompt_Management.prompt_studio import prompt_executor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_engine import OptimizationEngine
from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters


@pytest.fixture
def calls(monkeypatch):
    """Record the provider, model, and billed usage of each actual adapter call."""
    calls = []

    def adapter_for(provider):
        def chat(request, **_kwargs):
            text = request["messages"][-1]["content"]
            if text.startswith("You are improving"):
                kind, response, tokens = "rewrite", "Revised instructions", 3
            elif text.startswith("Rate the clarity"):
                kind, response, tokens = "scorer", "7", 5
            elif text.startswith("Analyze these errors"):
                kind, response, tokens = "feedback", "Use precise responses", 7
            else:
                kind, response, tokens = "case", "incorrect", 11
            calls.append((kind, provider, request["model"], tokens))
            return {"choices": [{"message": {"content": response}}], "usage": {"total_tokens": tokens}}

        return SimpleNamespace(chat=chat)

    route_gateway_adapters(monkeypatch, adapter_for)
    monkeypatch.setattr(prompt_executor, "get_registry", lambda: SimpleNamespace(get_adapter=adapter_for))
    return calls


@pytest.fixture
def optimize(prompt_studio_dual_backend_db):
    _, db = prompt_studio_dual_backend_db
    project_id = db.create_project("MCTS metering", "")["id"]
    prompt_id = db.create_prompt(
        project_id=project_id,
        name="base",
        system_prompt="Answer accurately",
        user_prompt="Answer {question}",
        version_number=1,
    )["id"]
    case_ids = [
        db.create_test_case(
            project_id=project_id,
            name=f"case-{i}",
            inputs={"question": f"Question {i}"},
            expected_outputs={"response": "expected"},
            is_golden=False,
        )["id"]
        for i in range(3)
    ]
    engine = OptimizationEngine(db)

    async def run(*, cases=1, strategy=None, runtime=None, budget=None, **kwargs):
        model = {"provider": "ollama", "model": "local-main"}
        params = {"mcts_max_depth": 1, "prompt_candidates_per_node": 1, "feedback_max_retries": 1, **(strategy or {})}
        if budget is not None:
            params["token_budget"] = budget
        oid = db.create_optimization(
            project_id=project_id,
            name="recorded optimization",
            initial_prompt_id=prompt_id,
            optimizer_type="mcts",
            optimization_config={"optimizer_type": "mcts", "model_config": model, "strategy_params": params},
            max_iterations=1,
            status="pending",
        )["id"]
        db.update_optimization(oid, {"test_case_ids": case_ids[:cases]})
        result = await engine.optimize(oid, runtime_model_config=runtime, **kwargs)
        assert db.get_optimization(oid)["total_tokens"] == result["total_tokens"]
        return result

    return run


@pytest.mark.asyncio
async def test_local_engine_routes_all_helpers_and_counts_each_response(optimize, calls):
    result = await optimize(strategy={"scorer_model": "local-judge"})
    assert [kind for kind, *_ in calls] == [
        "case",
        "rewrite",
        "scorer",
        "case",
        "case",
        "feedback",
        "case",
        "case",
        "case",
    ]
    assert {(provider, model) for kind, provider, model, _ in calls if kind != "scorer"} == {("ollama", "local-main")}
    assert {(provider, model) for kind, provider, model, _ in calls if kind == "scorer"} == {("ollama", "local-judge")}
    assert result["total_tokens"] == result["final_metrics"]["tokens_spent"] == sum(call[-1] for call in calls)


@pytest.mark.asyncio
async def test_budget_can_stop_in_the_baseline_suite(optimize, calls):
    result = await optimize(cases=3, budget=15)
    assert [kind for kind, *_ in calls] == ["case", "case"]
    assert result["total_tokens"] == 22
    assert result["iterations"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget,expected,completed_rollouts",
    [
        (13, ["case", "rewrite"], 0),
        (18, ["case", "rewrite", "scorer"], 0),
        (35, ["case", "rewrite", "scorer", "case", "case"], 1),
        (44, ["case", "rewrite", "scorer", "case", "case", "feedback"], 1),
    ],
)
async def test_no_dispatch_after_budget_exhaustion(optimize, calls, budget, expected, completed_rollouts):
    result = await optimize(strategy={"scorer_model": "local-judge"}, budget=budget)
    assert [call[0] for call in calls] == expected
    assert result["total_tokens"] == sum(call[-1] for call in calls)
    assert result["iterations"] == completed_rollouts


@pytest.mark.asyncio
async def test_alternate_scorer_identity_and_cache_charges(optimize, calls):
    primary = {"provider": "ollama", "model": "local-main", "credentials_resolved": True}

    async def run(provider, model):
        calls.clear()
        result = await optimize(
            runtime=primary,
            strategy={"feedback_enabled": False},
            runtime_scorer_model_config={"provider": provider, "model": model, "credentials_resolved": True},
        )
        assert result["total_tokens"] == sum(call[-1] for call in calls)
        return [(kind, p, m) for kind, p, m, _ in calls]

    assert ("scorer", "ollama", "other-judge") in await run("ollama", "other-judge")
    assert await run("ollama", "other-judge") == [("case", "ollama", "local-main")]
    for provider, model in [("vllm", "other-judge"), ("vllm", "new-judge")]:
        assert await run(provider, model) == [("case", "ollama", "local-main"), ("scorer", provider, model)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {"choices": [], "usage": {"total_tokens": 17}},
        {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}], "usage": {"total_tokens": 17}},
    ],
)
async def test_billed_unusable_case_still_exhausts_budget(optimize, monkeypatch, response):
    calls = []

    def chat(request, **_kwargs):
        calls.append(request["model"])
        return response

    route_gateway_adapters(monkeypatch, lambda _provider: SimpleNamespace(chat=chat))
    result = await optimize(cases=3, budget=10)
    assert calls == ["local-main"]
    assert result["total_tokens"] == 17


@pytest.mark.asyncio
async def test_interrupted_rollout_is_evaluated_in_full_before_caching(optimize, calls):
    runtime = {"provider": "ollama", "model": "local-main", "credentials_resolved": True}
    strategy = {"feedback_enabled": False, "scorer_model": "local-judge"}
    first = await optimize(cases=2, runtime=runtime, strategy=strategy, budget=40)
    assert [call[0] for call in calls] == ["case", "case", "rewrite", "scorer", "case"]
    assert first["iterations"] == 0
    calls.clear()
    second = await optimize(cases=2, runtime=runtime, strategy=strategy)
    assert [call[0] for call in calls] == ["case"] * 4
    assert second["total_tokens"] == 44
    calls.clear()
    third = await optimize(cases=2, runtime=runtime, strategy=strategy)
    assert [call[0] for call in calls] == ["case"] * 2
    assert third["total_tokens"] == 22


@pytest.mark.asyncio
async def test_zero_usage_and_missing_usage_have_distinct_costs(optimize, monkeypatch):
    usages = iter([{"total_tokens": 0}, {}])
    calls = []

    def chat(request, **_kwargs):
        calls.append(request["model"])
        return {"choices": [{"message": {"content": "three word answer"}}], "usage": next(usages)}

    route_gateway_adapters(monkeypatch, lambda _provider: SimpleNamespace(chat=chat))
    result = await optimize(cases=3, budget=2)
    assert calls == ["local-main", "local-main"]
    assert result["total_tokens"] == 3


@pytest.mark.asyncio
async def test_overlapping_optimizations_keep_independent_budgets(optimize, calls):
    baseline = asyncio.Barrier(2)

    async def run(model, limit):
        first_call = True

        async def after_success():
            nonlocal first_call
            if first_call:
                first_call = False
                await asyncio.wait_for(baseline.wait(), timeout=5)

        return await optimize(
            cases=2,
            runtime={"provider": "ollama", "model": model},
            strategy={"feedback_enabled": False},
            budget=limit,
            on_provider_success=after_success,
        )

    short, long = await asyncio.gather(run("short", 10), run("long", 100))
    assert short["total_tokens"] == 11
    assert long["total_tokens"] == 2 * 22 + 3 + 5
    assert [call[0] for call in calls if call[2] == "short"] == ["case"]
