"""Provider measurements should survive scoring and have consistent USD estimates."""

import json
from collections.abc import Iterator
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat import chat_metrics, completion_pipeline
from tldw_Server_API.app.core.Chat.call_state import NonStreamCall
from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import evaluation_manager, gateway_call, prompt_executor
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.optimization_budget import OptimizationTokenBudget
from tldw_Server_API.app.core.Prompt_Management.prompt_studio.test_runner import TestRunner as Runner
from tldw_Server_API.app.core.Usage import pricing_catalog, usage_tracker

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def studio(
    prompt_studio_dual_backend_db: tuple[str, PromptStudioDatabase],
) -> tuple[PromptStudioDatabase, int, int]:
    """Use a real project and prompt so persisted runs can be read back."""
    _, db = prompt_studio_dual_backend_db
    project = db.create_project(name="Usage", user_id="1")
    prompt = db.create_prompt(project["id"], "Reply", user_prompt="Say hello.")
    return db, project["id"], prompt["id"]


@pytest.mark.parametrize("execution", ["direct", "managed", "budgeted"])
@pytest.mark.parametrize(
    ("response", "total"),
    [
        ({"content": "hello", "usage": {"total_tokens": 41}}, 41),
        ({"content": "hello", "usage": {"total_tokens": 0}}, 0),
        ("hello", None),
        ({"content": "hello", "usage": {"total_tokens": None}}, None),
    ],
)
async def test_scoring_retains_measured_tokens(
    studio: tuple[PromptStudioDatabase, int, int],
    monkeypatch: pytest.MonkeyPatch,
    execution: str,
    response: object,
    total: int | None,
) -> None:
    """Both execution paths preserve zero, missing usage and positive totals through a reload."""
    db, project_id, prompt_id = studio
    case = db.create_test_case(
        project_id=project_id,
        name="Greeting",
        inputs={},
        expected_outputs={"response": "hello"},
    )
    monkeypatch.setattr(gateway_call, "perform_chat_api_call", lambda **kwargs: response)
    monkeypatch.setattr(evaluation_manager, "is_test_mode", lambda: False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    config: dict[str, Any] = {"provider": "ollama", "model": "inert", "credentials_resolved": True}
    if execution != "direct":
        work = evaluation_manager.EvaluationManager(db).run_evaluation_async(prompt_id, [case["id"]], **config)
        if execution == "budgeted":
            budget = OptimizationTokenBudget(limit=100)
            evaluation = await budget.run(work)
            assert budget.spent == (total if total is not None else 1)  # nosec B101
        else:
            evaluation = await work
        run = evaluation["results"][0]
        run_id = evaluation["test_run_ids"][0]
        score = run["score"]
    else:
        run = await Runner(db).run_single_test(prompt_id=prompt_id, test_case_id=case["id"], model_config=config)
        run_id = run["id"]
        score = run["scores"]["aggregate_score"]

    assert score == 1.0  # nosec B101
    saved = db.get_test_run(run_id)
    assert saved is not None  # nosec B101
    assert saved["tokens_used"] == total  # nosec B101
    assert run["tokens_used"] == total  # nosec B101


@pytest.fixture
def collector(monkeypatch: pytest.MonkeyPatch) -> Iterator[chat_metrics.ChatMetricsCollector]:
    """Refresh the shared catalog after constructing the collector to exercise live overrides."""
    metrics = chat_metrics.ChatMetricsCollector()
    rates = {
        "openai": {"inert": {"prompt": 2, "completion": 8}},
        "anthropic": {"inert": {"prompt": 4, "completion": 10}},
        "ollama": {"inert": {"prompt": 0, "completion": 0}},
    }
    monkeypatch.setenv("PRICING_OVERRIDES", json.dumps(rates))
    monkeypatch.setattr(pricing_catalog, "_DEFAULT_CATALOG", pricing_catalog.PricingCatalog())
    chat_metrics.reset_endpoint_metrics_snapshot()
    yield metrics
    chat_metrics.reset_endpoint_metrics_snapshot()


@pytest.mark.parametrize(
    ("provider", "expected", "estimated"),
    [("openai", 3.5, False), ("anthropic", 5.5, False), ("ollama", 0.0, False), ("groq", 0.015, True)],
)
async def test_provider_qualified_usage_has_the_same_cost_across_surfaces(
    studio: tuple[PromptStudioDatabase, int, int],
    collector: chat_metrics.ChatMetricsCollector,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    expected: float,
    estimated: bool,
) -> None:
    """Changing providers selects that provider's rates for the same model and token split."""
    db, _, prompt_id = studio
    response = {"content": "hello", "usage": {"prompt_tokens": 750, "completion_tokens": 250, "total_tokens": 1000}}
    monkeypatch.setattr(gateway_call, "perform_chat_api_call", lambda **kwargs: response)
    result = await prompt_executor.PromptExecutor(db).execute_prompt(
        prompt_id, {}, {"provider": provider, "model": "inert"}, api_key_override="inert", credentials_resolved=True
    )
    collector.track_tokens(750, 250, model="inert", provider=provider)
    stats = chat_metrics.get_endpoint_metrics_snapshot()
    assert usage_tracker.compute_costs(provider, "inert", 750, 250)[2] == pytest.approx(expected)  # nosec B101
    assert stats["chat_llm_cost_estimate_usd"]["latest"] == pytest.approx(expected)  # nosec B101
    assert result["cost_estimate"] == pytest.approx(expected)  # nosec B101
    assert result["metadata"]["rate_estimated"] is estimated  # nosec B101
    assert result["metadata"]["token_split_estimated"] is False  # nosec B101


@pytest.mark.parametrize(("total", "expected"), [(41, 0.208), (0, 0.0)])
async def test_total_only_usage_estimates_split_without_replacing_zero(
    studio: tuple[PromptStudioDatabase, int, int],
    collector: chat_metrics.ChatMetricsCollector,
    monkeypatch: pytest.MonkeyPatch,
    total: int,
    expected: float,
) -> None:
    """A total-only response assigns the odd token to completion and labels the split."""
    db, _, prompt_id = studio
    response = {"content": "hello", "usage": {"total_tokens": total}}
    monkeypatch.setattr(gateway_call, "perform_chat_api_call", lambda **kwargs: response)
    result = await prompt_executor.PromptExecutor(db).execute_prompt(
        prompt_id, {}, {"provider": "openai", "model": "inert"}, api_key_override="inert", credentials_resolved=True
    )
    assert result["tokens_used"] == total  # nosec B101
    assert result["cost_estimate"] == pytest.approx(expected)  # nosec B101
    assert result["metadata"]["token_split_estimated"] is True  # nosec B101
    assert collector.token_costs["source"] == "Usage.pricing_catalog"  # nosec B101


async def test_chat_total_only_estimate_keeps_reported_count(
    collector: chat_metrics.ChatMetricsCollector, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chat's completion pipeline must retain the total when no split was provided."""

    async def skip_durable_write(**kwargs: Any) -> None:
        pass

    monkeypatch.setattr(usage_tracker, "log_llm_usage", skip_durable_write)
    state = NonStreamCall()
    state.metrics = collector
    state.request = None
    state.final_conversation_id = None
    state.cleaned_args = {}
    await completion_pipeline._record_dict_response_usage(
        state,
        response={"usage": {"total_tokens": 41}},
        messages=[],
        content="hello",
        provider_name="openai",
        model_name="inert",
        started_at=0,
    )
    stats = chat_metrics.get_endpoint_metrics_snapshot()
    assert stats["chat_tokens_total"]["latest"] == 41  # nosec B101
    assert stats["chat_llm_cost_estimate_usd"]["latest"] == pytest.approx(0.208)  # nosec B101
