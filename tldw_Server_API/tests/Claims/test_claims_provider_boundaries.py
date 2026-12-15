"""Exercise cancellation and per-window admission through the public claims engine."""

import asyncio
import json
import sys
import threading
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Chat.bounded_daemon import BoundedDaemonPool
from tldw_Server_API.app.core.Claims_Extraction import claims_engine as engine_mod
from tldw_Server_API.app.core.Claims_Extraction.budget_guard import ClaimsJobBudget, ClaimsJobContext
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_call_context

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
WINDOWS = [f"Window {name} " + "word " * 145 + "ends." for name in ("alpha", "beta", "gamma")]
ANSWER = " ".join(WINDOWS)
CLAIM = "An independently verifiable proposition."
DOCUMENTS = [SimpleNamespace(id="d1", content=CLAIM, score=0.8)]


@pytest.fixture
def observed(monkeypatch):
    """Capture only external effects. Use real dispatch, admission, and parsing."""
    state = SimpleNamespace(rows=[], health=[], fallback=[], pool=BoundedDaemonPool(1))

    async def log(**row):
        state.rows.append(row)

    monkeypatch.setattr(engine_mod, "SYNC_ADAPTER_CALL_POOL", state.pool)
    monkeypatch.setattr(engine_mod, "_resolve_claims_llm_config", lambda: ("ollama", "model", 0.3))
    monkeypatch.setattr(engine_mod, "_resolve_claims_extraction_passes", lambda: 1)
    monkeypatch.setattr(engine_mod, "_resolve_claims_context_window_chars", lambda: 0)
    monkeypatch.setattr(engine_mod, "estimate_claims_cost", lambda **kw: 1)
    monkeypatch.setattr(engine_mod, "should_throttle_claims_provider", lambda **kw: (False, None))
    monkeypatch.setattr(engine_mod, "record_claims_provider_request", lambda **kw: state.health.append(kw))
    monkeypatch.setattr(engine_mod, "record_claims_fallback", lambda **kw: state.fallback.append(kw))
    monkeypatch.setattr("tldw_Server_API.app.core.Usage.usage_tracker.log_llm_usage", log)
    return state


@pytest.mark.parametrize("available", [0, 1, 2])
async def test_aps_admits_and_accounts_each_window(observed, available):
    budget = ClaimsJobBudget(max_cost_usd=3, used_cost_usd=3 - available, strict=True)
    dispatches = []

    def analyze(provider, prompt, *args, model_override=None):
        dispatches.append(
            (
                provider,
                prompt,
                model_override,
                budget.used_cost_usd,
                current_llm_call_context().records_itself,
                observed.pool.active_count,
            )
        )
        return (json.dumps([f"{CLAIM} {len(dispatches)}"]), {"metadata": True})

    result = await engine_mod.ClaimsEngine(analyze).extract_claims_only(
        ANSWER,
        "aps",
        claims_max=5,
        job_budget=budget,
        job_context=ClaimsJobContext(user_id=19),
    )

    assert len(dispatches) == available
    for index, (provider, prompt, model, used, own_row, active) in enumerate(dispatches):
        assert (provider, model, used, own_row, active) == ("ollama", "model", 4 - available + index, True, 1)
        assert WINDOWS[index] in prompt and "Atomic propositions (JSON array)" in prompt
    assert [(row["operation"], row["user_id"], row["status"]) for row in observed.rows] == [
        ("claims_extract", 19, 200)
    ] * available
    assert len(observed.health) == available
    assert budget.used_tokens == sum(row["prompt_tokens"] + row["completion_tokens"] for row in observed.rows)
    if available:
        assert [claim.text for claim in result.claims] == [f"{CLAIM} {n + 1}" for n in range(available)]


async def test_aps_stops_after_enough_ordered_results_across_passes(observed, monkeypatch):
    monkeypatch.setattr(engine_mod, "_resolve_claims_extraction_passes", lambda: 3)
    calls = []

    def analyze(*args, **kwargs):
        calls.append(args[1])
        return json.dumps([CLAIM, "Also true.", "An independent second proposition."])

    result = await engine_mod.ClaimsEngine(analyze).extract_claims_only(ANSWER, "aps", claims_max=2)
    assert [claim.text for claim in result.claims] == [f"{CLAIM} Also true.", "An independent second proposition."]
    assert len(calls) == 1


async def test_aps_window_failure_preserves_later_results_and_duplicate_order(observed):
    calls = []

    def analyze(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 1:
            raise ValueError("offline")
        return json.dumps([CLAIM, CLAIM])

    result = await engine_mod.ClaimsEngine(analyze).extract_claims_only(ANSWER, "aps", claims_max=3)
    assert [claim.text for claim in result.claims] == [CLAIM, CLAIM, CLAIM]
    assert [row["status"] for row in observed.rows] == [500, 200, 200]


async def test_aps_empty_results_use_proposition_heuristics(observed):
    def analyze(*args, **kwargs):
        return "[]"

    result = await engine_mod.ClaimsEngine(analyze).extract_claims_only(
        "The main report was published because a team had verified it.", "aps", claims_max=3
    )
    assert [claim.text for claim in result.claims] == [
        "The main report was published",
        "because a team had verified it.",
    ]
    assert result.extractor_mode == "aps"
    assert [row["status"] for row in observed.rows] == [200]


@pytest.mark.parametrize("mode", ["aps", "llm", "verify"])
async def test_cancelled_worker_records_actual_usage_and_stops(observed, mode):
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls = []
    budget = ClaimsJobBudget(max_cost_usd=10, strict=True)

    def analyze(*args, **kwargs):
        calls.append(args)
        loop.call_soon_threadsafe(entered.set)
        release.wait(timeout=3)
        return json.dumps([CLAIM]) if mode == "aps" else json.dumps({"label": "supported", "claims": [CLAIM]})

    engine = engine_mod.ClaimsEngine(analyze)
    if mode == "verify":
        operation = engine.verify_claims_only(
            [engine_mod.Claim("c1", CLAIM), engine_mod.Claim("c2", "Second proposition.")],
            "Query",
            DOCUMENTS,
            claim_verifier="llm",
            claims_concurrency=1,
            job_budget=budget,
        )
    else:
        operation = engine.extract_claims_only(ANSWER, mode, claims_max=3, job_budget=budget)
    task = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0)
        assert observed.pool.active_count == 1
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert observed.pool.active_count == 0
    assert len(calls) == 1
    assert not observed.fallback
    assert [row.get("error") for row in observed.health] == [None]
    (row,) = observed.rows
    assert row["status"] == 200
    assert row["completion_tokens"] > 0
    assert budget.used_tokens == row["prompt_tokens"] + row["completion_tokens"]


@pytest.mark.parametrize("boundary", ["retrieval", "usage"])
async def test_cancelled_optional_await_never_yields_a_verdict(observed, monkeypatch, boundary):
    started = asyncio.Event()
    calls = []

    async def blocked(*args, **kwargs):
        started.set()
        await asyncio.Future()

    def analyze(*args, **kwargs):
        calls.append(args)
        return '{"label":"supported"}'

    if boundary == "usage":
        monkeypatch.setattr(engine_mod, "_log_claims_llm_usage", blocked)
    task = asyncio.create_task(
        engine_mod.ClaimsEngine(analyze).verify_claims_only(
            [engine_mod.Claim("c1", CLAIM)],
            "Query",
            DOCUMENTS,
            claim_verifier="llm",
            retrieve_fn=blocked if boundary == "retrieval" else None,
        )
    )
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)
    assert len(calls) == (1 if boundary == "usage" else 0)
    assert not observed.fallback
    assert all(row.get("error") is None for row in observed.health)


async def test_cancel_during_model_load_preserves_model_for_next_verification(observed, monkeypatch):
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    loads = []

    def model(_pair):
        return [[{"label": "entailment", "score": 0.99}]]

    def load(*args, **kwargs):
        loads.append(1)
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=3)
        return model

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(pipeline=load))
    monkeypatch.setattr(engine_mod, "_claims_local_nli_enabled", lambda: True)
    engine = engine_mod.ClaimsEngine(lambda *a, **kw: pytest.fail("unexpected provider fallback"))
    task = asyncio.create_task(
        engine.verify_claims_only(
            [engine_mod.Claim("c1", CLAIM)],
            "Query",
            DOCUMENTS,
            claim_verifier="hybrid",
        )
    )
    try:
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    finally:
        release.set()
    result = await engine.verify_claims_only([engine_mod.Claim("c2", CLAIM)], "Query", DOCUMENTS, claim_verifier="nli")
    assert result.verifications[0].label == "supported"
    assert loads == [1]
    assert not observed.fallback


@pytest.mark.parametrize("entry_point", ["run", "verify"])
async def test_cancelled_retrieval_stops_queued_sibling_claims(observed, entry_point):
    retrieved = []

    async def retrieve(claim, **kwargs):
        retrieved.append(claim)
        raise asyncio.CancelledError

    engine = engine_mod.ClaimsEngine(lambda *a, **kw: pytest.fail("unexpected provider fallback"))
    first = "The first claim is verifiable."
    second = "The second claim is verifiable."
    options = {"retrieve_fn": retrieve, "claims_concurrency": 1, "claim_verifier": "llm"}
    with pytest.raises(asyncio.CancelledError):
        if entry_point == "run":
            await engine.run(f"{first} {second}", "Query", DOCUMENTS, claim_extractor="heuristic", **options)
        else:
            await engine.verify_claims_only(
                [engine_mod.Claim("c1", first), engine_mod.Claim("c2", second)], "Query", DOCUMENTS, **options
            )
    assert retrieved == [first]
    assert not observed.fallback


async def test_aps_respects_strict_budget_exhausted_by_prior_work(observed):
    budget = ClaimsJobBudget(max_tokens=4096, strict=True)
    assert budget.reserve(tokens=4097) is False
    dispatches = []

    def analyze(*args, **kwargs):
        dispatches.append(args)
        return json.dumps([CLAIM])

    await engine_mod.ClaimsEngine(analyze).extract_claims_only(ANSWER, "aps", claims_max=1, job_budget=budget)
    assert not dispatches
    assert not observed.rows


@pytest.mark.parametrize("mode", ["aps", "llm", "verify"])
async def test_provider_cancellation_is_neutral_for_health(observed, mode):
    budget = ClaimsJobBudget(max_cost_usd=10)

    def cancelled_provider(*args, **kwargs):
        raise asyncio.CancelledError

    engine = engine_mod.ClaimsEngine(cancelled_provider)
    with pytest.raises(asyncio.CancelledError):
        if mode == "verify":
            await engine.verify_claims_only(
                [engine_mod.Claim("c1", CLAIM)], "Query", DOCUMENTS, claim_verifier="llm", job_budget=budget
            )
        else:
            await engine.extract_claims_only(ANSWER, mode, job_budget=budget)
    assert not observed.health
    assert not observed.fallback
    (row,) = observed.rows
    assert (row["status"], row["completion_tokens"]) == (499, 0)
    assert budget.used_tokens == row["prompt_tokens"]


async def test_aps_rechecks_provider_health_after_each_window(observed, monkeypatch):
    def throttle(**kwargs):
        return (True, "latency") if observed.health else (False, None)

    monkeypatch.setattr(engine_mod, "should_throttle_claims_provider", throttle)
    result = await engine_mod.ClaimsEngine(lambda *a, **kw: json.dumps([CLAIM])).extract_claims_only(
        ANSWER,
        "aps",
        claims_max=3,
    )
    assert [claim.text for claim in result.claims] == [CLAIM]
    assert [row["status"] for row in observed.rows] == [200]
    assert [row["reason"] for row in observed.fallback] == ["latency"]
