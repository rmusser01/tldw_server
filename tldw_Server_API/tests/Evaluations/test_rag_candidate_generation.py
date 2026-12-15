"""RAG answer candidate launch, persistence, and provider contracts."""

import hashlib
import json
from contextlib import nullcontext
from itertools import product
from unittest.mock import Mock

import httpx
import pytest

from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import build_recipe_run_job_payload
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs_worker import handle_recipe_run_job
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import RecipeRunsService
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as execution
from tldw_Server_API.app.core.Evaluations.recipes.rag_answer_quality import RAGAnswerQualityRecipe
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summarization
from tldw_Server_API.app.core.LLM_Calls.providers import openai_adapter

RECIPE = "rag_answer_quality"
MODEL = "openai:gpt-4.1-mini"
DATASET = [{"query": "Where?", "inline_contexts": [{"source": "guide", "text": "Paris."}]}]


def _config(candidates, **options):
    return {
        "evaluation_mode": "fixed_context",
        "supervision_mode": "rubric",
        "context_snapshot_ref": "frozen",
        "candidates": candidates,
        **options,
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"max_tokens": 20},
        {"temperature": True},
        {"temperature": "0.5"},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": None},
        ["temperature"],
    ],
)
def test_invalid_candidate_settings_have_typed_admission_error(settings):
    with pytest.raises(ValueError, match="generation_config") as error:
        RAGAnswerQualityRecipe().normalize_run_config(
            _config(
                [
                    {"generation_model": MODEL, "generation_config": settings},
                ]
            )
        )
    assert type(error.value).__name__ == "RecipeGenerationConfigError"


@pytest.mark.asyncio
async def test_unknown_settings_rejected_at_both_mounted_routes_before_run_creation(
    async_api_client, auth_headers, monkeypatch
):
    monkeypatch.setattr(EvaluationsDatabase, "create_recipe_run", Mock(side_effect=AssertionError))
    config = _config([{"generation_model": MODEL, "generation_config": {"private-input": 1}}])
    for endpoint in ("validate-dataset", "runs"):
        response = await async_api_client.post(
            f"/api/v1/evaluations/recipes/{RECIPE}/{endpoint}",
            json={"dataset": DATASET, "run_config": config},
            headers=auth_headers,
        )
        assert response.status_code == 400, response.text
        assert "generation_config" in response.text
        assert "private-input" not in response.text
    EvaluationsDatabase.create_recipe_run.assert_not_called()


@pytest.mark.parametrize(("historical", "policy"), [(False, 0.5), (True, 0.5), (False, None)])
def test_worker_sends_candidate_then_policy_temperature_to_openai_payload(tmp_path, monkeypatch, historical, policy):
    temperatures = [0, 1.25, None]
    candidates = [
        {"generation_model": MODEL, "generation_config": {"temperature": t} if t is not None else {}}
        for t in temperatures
    ]
    candidates[1]["candidate_id"] = "mine"
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    service = RecipeRunsService(db=db, user_id="1")
    record = service.create_run(
        RECIPE,
        dataset=DATASET,
        run_config=_config(
            candidates,
            execution_policy={"temperature": policy} if policy is not None else {},
        ),
    )
    stored = record.metadata["run_config"]["candidates"]
    ids = [f"{MODEL}::default::plain::1", "mine", f"{MODEL}::default::plain::3"]
    if historical:
        old_candidates = [dict(c) for c in candidates]
        old_candidates[0]["generation_config"] = {"obsolete": 3, "temperature": 0}
        old_candidates[2]["generation_config"] = {"temperature": "ignored-by-historical-worker"}
        old_config = {**record.metadata["run_config"], "candidates": old_candidates}
        db.update_recipe_run(record.run_id, metadata={**record.metadata, "run_config": old_config})
    else:
        assert [c["candidate_id"] for c in stored] == ids
        assert all((c["provider"], c["model"]) == ("openai", "gpt-4.1-mini") for c in stored)

    transport = Mock(
        return_value=httpx.Response(
            200,
            request=httpx.Request("POST", "https://example.test"),
            json={"choices": [{"message": {"content": "Paris."}, "finish_reason": "stop"}]},
        )
    )
    monkeypatch.setattr(summarization, "load_and_log_configs", lambda: {"openai_api": {"temperature": 0.625}})
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_ADAPTERS_NATIVE_HTTP_OPENAI", "1")
    monkeypatch.setattr(openai_adapter, "http_client_factory", lambda **kw: nullcontext(Mock(post=transport)))
    monkeypatch.setattr(execution, "run_geval", lambda **kw: {"metrics": {"consistency": 5, "relevance": 5}})
    result = handle_recipe_run_job(
        {
            "id": "job",
            "payload": build_recipe_run_job_payload(
                run_id=record.run_id,
                recipe_id=RECIPE,
                owner_user_id="1",
            ),
        },
        db=db,
        user_id="1",
    )
    assert result["status"] == "completed"
    payloads = [call.kwargs["json"] for call in transport.call_args_list]
    assert [(p["model"], p["temperature"]) for p in payloads] == [
        ("gpt-4.1-mini", t) for t in (0, 1.25, 0.625 if policy is None else policy)
    ]
    completed = db.get_recipe_run(record.run_id).metadata
    outcomes = completed["candidate_results"]
    assert completed["run_config"]["candidates"] == stored
    assert [c["candidate_id"] for c in outcomes] == ids
    assert [c["generation_config"] for c in outcomes] == [c["generation_config"] for c in candidates]
    assert all(c["generation_model"] == MODEL for c in outcomes)
    summaries = service.get_report(record.run_id).run.metadata["recipe_report"]["candidates"]
    by_id = {c["candidate_id"]: c for c in summaries}
    for outcome in outcomes:
        summary = by_id[outcome["candidate_id"]]
        for key in ("provider", "model", "generation_model", "generation_config"):
            assert summary[key] == outcome[key]


@pytest.mark.parametrize("temperature", [None, 0.75])
def test_completed_run_reuse_respects_historical_candidate_dispatch(tmp_path, temperature):
    """A legacy hash stays reusable only when its worker honored these settings."""
    db = EvaluationsDatabase(str(tmp_path / "evaluations.db"))
    service = RecipeRunsService(db=db, user_id="1")
    raw = {"generation_model": MODEL}
    if temperature is not None:
        raw["generation_config"] = {"temperature": temperature}
    request = _config([raw])
    canon = RAGAnswerQualityRecipe().normalize_run_config(request)
    fields = [
        "candidate_id",
        "provider",
        "model",
        "generation_model",
        "prompt_variant",
        "formatting_citation_mode",
        "is_local",
        "cost_usd",
    ]
    old_candidate = {k: raw.get(k) for k in fields}
    if temperature is not None:
        # An explicit candidate could already have matched today's canonical JSON.
        old_candidate = dict(canon["candidates"][0])
    old_candidate["generation_config"] = raw.get("generation_config", {})
    previous = {**canon, "candidates": [old_candidate]}
    valid = service.validate_dataset(RECIPE, dataset=DATASET, run_config=request)
    identity = {
        "recipe_id": RECIPE,
        "recipe_version": service.get_manifest(RECIPE).recipe_version,
        "dataset_snapshot_ref": valid["dataset_snapshot_ref"],
        "dataset_content_hash": valid["dataset_content_hash"],
    }
    encoded = json.dumps({**identity, "run_config": previous}, sort_keys=True, separators=(",", ":"))
    old_id = db.create_recipe_run(
        **identity,
        status="completed",
        metadata={
            "owner_user_id": "1",
            "run_config": previous,
            "reuse_hash": hashlib.sha256(encoded.encode()).hexdigest(),
        },
    )
    run = service.create_run(RECIPE, dataset=DATASET, run_config=request)
    assert (run.run_id == old_id) == (temperature is None)
    if temperature is None:
        explicit = _config([{"provider": "openai", "model": "gpt-4.1-mini"}])
        assert service.create_run(RECIPE, dataset=DATASET, run_config=explicit).run_id == old_id
    else:
        assert run.metadata["run_config"]["candidates"] == canon["candidates"]


def test_candidate_shorthands_and_canonical_rows_have_stable_identity():
    recipe = RAGAnswerQualityRecipe()
    for length in range(1, 4):
        for temperatures in product((0.0, 0.625, 2.0), repeat=length):
            shorthand = [
                {"generation_model": "ollama:llama3:8b", "generation_config": {"temperature": temperature}}
                for temperature in temperatures
            ]
            normalized = recipe.normalize_run_config(_config(shorthand))["candidates"]
            for index, candidate in enumerate(normalized, start=1):
                assert candidate["candidate_id"] == f"ollama:llama3:8b::default::plain::{index}"
                assert candidate["generation_config"]["temperature"] == temperatures[index - 1]
            explicit = [{**row, "provider": "ollama", "model": "llama3:8b"} for row in shorthand]
            assert recipe.normalize_run_config(_config(explicit))["candidates"] == normalized
            assert recipe.normalize_run_config(_config(normalized))["candidates"] == normalized
