"""G-Eval contracts through the provider boundary, mounted API and persisted recipe runs."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Evaluations import ms_g_eval
from tldw_Server_API.app.core.Evaluations import recipe_runs_jobs_worker as worker
from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import build_recipe_run_job_payload
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as rag_execution
from tldw_Server_API.app.core.Evaluations.webhook_manager import WebhookManager
from tldw_Server_API.app.core.exceptions import ChatAPIError
from tldw_Server_API.tests.Evaluations.test_recipe_runs_jobs_worker import (
    _rag_answer_quality_run_config,
    _run_config,
    _service,
)

SOURCE = "The printed timetable puts the northbound ferry at noon."
QUESTION = "When does the northbound ferry depart?"
CANDIDATE = "The northbound ferry departs at noon."
GOLD = "The official departure is twelve o'clock."
OTHER_GOLD = "The official departure is five in the evening."


def record_provider(monkeypatch, response):
    prompts = []

    def dispatch(*, messages, **kwargs):
        prompt = messages[-1]["content"]
        prompts.append(prompt)
        value = response(prompt) if callable(response) else response
        return {"choices": [{"message": {"content": value}}]}

    monkeypatch.setattr(ms_g_eval, "perform_chat_api_call", dispatch)
    monkeypatch.setattr(ms_g_eval, "wait_random_exponential", lambda **kwargs: lambda state: 0)
    return prompts


@pytest.mark.parametrize("key", ["test_recipe_fixture", "ordinary-fixture-value"])
def test_credentials_never_choose_fabricated_scores(monkeypatch, key):
    prompts = record_provider(monkeypatch, "2")
    value = ms_g_eval.run_geval(SOURCE, CANDIDATE, api_name="openai", api_key=key, model="judge")
    assert len(prompts) == 4
    assert value["metrics"] == dict.fromkeys(("coherence", "consistency", "relevance", "fluency"), 2.0)
    invalid = ms_g_eval.run_geval("", CANDIDATE, api_name="openai", api_key=key, model="judge")
    assert invalid.get("status") == "error" and not invalid["metrics"]
    assert len(prompts) == 4


@pytest.mark.usefixtures("offline_token_encodings")
@pytest.mark.asyncio
@pytest.mark.parametrize("selection,expected", [
    (["coherence"], {"coherence"}), (["fluency", "relevance", "fluency"], {"fluency", "relevance"}),
    (None, {"fluency", "consistency", "relevance", "coherence"}), ([], set()),
])
async def test_mounted_selection_matches_paid_calls_returned_and_stored_scores(
    monkeypatch, async_api_client, auth_headers, override_unified_service,
    healthy_no_override_tts_credential_snapshot, selection, expected,
):
    monkeypatch.setenv("OPENAI_API_KEY", "test_recording_judge")
    prompts = record_provider(monkeypatch, "2")
    payload = {"source_text": SOURCE, "summary": CANDIDATE, "api_name": "openai", "model": "judge"}
    if selection is not None:
        payload["metrics"] = selection
    response = await async_api_client.post("/api/v1/evaluations/geval", json=payload, headers=auth_headers)
    assert response.status_code == (200 if expected else 422), response.text
    assert len(prompts) == len(expected)
    if not expected:
        return
    body = response.json()
    assert set(body["metrics"]) == expected
    assert body["average_score"] == pytest.approx(sum(m["score"] for m in body["metrics"].values()) / len(expected))
    runs = override_unified_service.db.list_runs(eval_id=body["metadata"]["evaluation_id"])
    assert len(runs) == 1
    stored = runs[0]["results"]
    if isinstance(stored, str):
        stored = json.loads(stored)
    assert stored["metrics"] == dict.fromkeys(expected, 2.0)


@pytest.mark.parametrize("status,expected_calls,successful", [
    (404, 1, False), (501, 1, False), (505, 1, False), (429, 3, False), (503, 3, False), (503, 3, True),
])
def test_provider_retries_only_transient_faults(monkeypatch, status, expected_calls, successful):
    attempts = 0

    def provider(_prompt):
        nonlocal attempts
        attempts += 1
        if successful and attempts == expected_calls:
            return "1"
        raise ChatAPIError(message="private upstream text", status_code=status, provider="openai")

    record_provider(monkeypatch, provider)
    if successful:
        assert ms_g_eval.geval_summarization("Score the answer.", 5, "openai", "fixture", model="judge") == 1
    else:
        with pytest.raises(ChatAPIError) as raised:
            ms_g_eval.geval_summarization("Score the answer.", 5, "openai", "fixture", model="judge")
        assert raised.value.status_code == status
        assert "private upstream text" not in str(raised.value)
    assert attempts == expected_calls


def test_exhausted_deadline_prevents_a_second_provider_dispatch(monkeypatch):
    now = [100.0]
    timeouts = []

    def slow_provider(*, timeout, **kwargs):
        timeouts.append(timeout)
        now[0] += timeout
        raise ChatAPIError(message="temporary", status_code=503)

    monkeypatch.setattr(ms_g_eval, "monotonic", lambda: now[0])
    monkeypatch.setattr(ms_g_eval, "perform_chat_api_call", slow_provider)
    with pytest.raises(ChatAPIError) as raised:
        ms_g_eval.geval_summarization("Score the answer.", 5, "openai", "fixture", model="judge")
    assert raised.value.status_code == 504
    assert timeouts == [30.0]


@pytest.mark.asyncio
async def test_unreadable_response_never_persists_completed_metrics_or_sends_completion(monkeypatch, unified_service):
    prompts = record_provider(monkeypatch, "no score available")
    manager = AsyncMock()
    unified_service.enable_webhooks = True
    unified_service.webhook_manager = manager
    with pytest.raises(ChatAPIError):
        await unified_service.evaluate_geval(SOURCE, CANDIDATE, metrics=["coherence"], api_key="fixture", model="judge")
    assert len(prompts) == 1
    assert unified_service.db.list_runs(status="completed") == []
    manager.send_webhook.assert_not_awaited()


@pytest.mark.parametrize("reply", ["0", "-1", "6", "NaN", "1 or 2", {"usage": 2}])
def test_invalid_scores_make_one_call_and_keep_private_response_out_of_errors(monkeypatch, reply):
    calls = record_provider(monkeypatch, reply)
    with pytest.raises(ChatAPIError, match="invalid score"):
        ms_g_eval.run_geval(SOURCE, CANDIDATE, "fixture", "openai", model="judge", metrics=["consistency"])
    assert len(calls) == 1


@pytest.mark.usefixtures("offline_token_encodings")
@pytest.mark.asyncio
async def test_mounted_unreadable_score_leaves_only_the_started_event(
    monkeypatch, async_api_client, auth_headers, override_unified_service, healthy_no_override_tts_credential_snapshot,
):
    monkeypatch.setenv("OPENAI_API_KEY", "test_recording_judge")
    calls = record_provider(monkeypatch, "private unscored response")
    events: list[str] = []

    async def record_webhook(self, *, event, **_kwargs):
        events.append(event.value)

    monkeypatch.setattr(WebhookManager, "send_webhook", record_webhook)
    response = await async_api_client.post(
        "/api/v1/evaluations/geval",
        json={"source_text": SOURCE, "summary": CANDIDATE, "metrics": ["coherence"], "model": "judge"},
        headers=auth_headers,
    )
    assert response.status_code == 502
    assert "private unscored response" not in response.text
    assert len(calls) == 1
    assert override_unified_service.db.list_runs(status="completed") == []
    assert events == ["evaluation.started"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["1", "no score"])
async def test_dataset_runner_selects_one_rubric_and_distinguishes_a_measured_zero(tmp_path, monkeypatch, reply):
    calls = record_provider(monkeypatch, reply)
    runner = EvaluationRunner(db_path=str(tmp_path / "evaluations.db"))
    result = await runner._eval_summarization(
        {"input": {"source_text": SOURCE, "summary": CANDIDATE}},
        {"metrics": ["coherence"], "evaluator_model": "ollama", "model": "judge"}, {}, "sample-1",
    )
    assert len(calls) == 1
    if reply == "1":
        assert result["scores"] == {"coherence": 0.0}
    else:
        assert "error" in result and "scores" not in result


def run_recipe(tmp_path, monkeypatch, recipe, references, provider_response, mode="reference_answer"):
    db, service, user = _service(tmp_path)
    dataset = []
    if recipe == "rag_answer_quality":
        config = _rag_answer_quality_run_config()
        config["supervision_mode"] = mode
        config["candidates"] = [config["candidates"][1]]
        config["grounding_threshold"] = 0
        for index, gold in enumerate(references):
            dataset.append({"sample_id": str(index), "query": QUESTION, "expected_behavior": "answer",
                            "reference_answer": gold, "inline_contexts": [{"text": SOURCE}]})
        monkeypatch.setattr(rag_execution, "analyze", lambda *args, **kwargs: CANDIDATE)
    else:
        config = {**_run_config(), "candidate_model_ids": ["ollama:fixture"]}
        for index, gold in enumerate(references):
            sample = {"sample_id": str(index), "input": SOURCE}
            if gold is not None:
                sample["expected"] = gold
            dataset.append(sample)
        monkeypatch.setattr(worker, "_generate_summary_for_candidate", lambda **kwargs: CANDIDATE)
    config["judge_config"] = {"provider": "ollama", "model": "judge"}
    prompts = record_provider(monkeypatch, provider_response)
    record = service.create_run(recipe, dataset=dataset, run_config=config)
    payload = build_recipe_run_job_payload(run_id=record.run_id, recipe_id=record.recipe_id, owner_user_id=user)
    worker.handle_recipe_run_job({"id": "job-fixture", "payload": payload}, db=db, user_id=user)
    return db.get_recipe_run(record.run_id), prompts


@pytest.mark.parametrize("recipe,mode", [
    ("rag_answer_quality", "reference_answer"), ("rag_answer_quality", "mixed"),
    ("summarization_quality", "labeled"),
])
def test_worker_scores_change_with_the_supplied_reference(tmp_path, monkeypatch, recipe, mode):
    def judge(prompt):
        return "3" if GOLD in prompt else "1"

    run, prompts = run_recipe(tmp_path, monkeypatch, recipe, [GOLD, OTHER_GOLD], judge, mode)
    assert len(prompts) == 8
    for prompt, gold in zip(prompts, [GOLD] * 4 + [OTHER_GOLD] * 4, strict=True):
        assert gold in prompt and SOURCE in prompt and CANDIDATE in prompt
        if recipe == "rag_answer_quality":
            assert QUESTION in prompt
    samples = run.metadata["candidate_results"][0]["sample_results"]
    first, second = (s["reference_comparison"]["metrics"] if recipe == "rag_answer_quality" else s["metrics"]
                     for s in samples)
    assert first["consistency"] == 3 and second["consistency"] == 1
    assert run.recommendation_slots["best_overall"].candidate_run_id


@pytest.mark.parametrize("recipe", ["rag_answer_quality", "summarization_quality"])
def test_worker_preserves_partial_judgments_and_withholds_recommendations(tmp_path, monkeypatch, recipe):
    def judge(prompt):
        return "no usable score" if OTHER_GOLD in prompt else "1"

    run, _ = run_recipe(tmp_path, monkeypatch, recipe, [GOLD, OTHER_GOLD], judge)
    samples = run.metadata["candidate_results"][0]["sample_results"]
    first, failed = (s["reference_comparison"] if recipe == "rag_answer_quality" else s for s in samples)
    assert first["metrics"]["consistency"] == 1
    assert failed["metrics"] == {}
    assert all(slot.candidate_run_id is None for slot in run.recommendation_slots.values())
    assert run.recommendation_slots["best_overall"].reason_code == "judge_unavailable"
    assert run.confidence_summary.confidence == 0


def test_unlabeled_summary_keeps_the_source_only_rubric(tmp_path, monkeypatch):
    run, prompts = run_recipe(tmp_path, monkeypatch, "summarization_quality", [None], "2")
    assert len(prompts) == 4
    assert all(GOLD not in p and OTHER_GOLD not in p for p in prompts)
    assert run.metadata["dataset_mode"] == "unlabeled"
    assert run.recommendation_slots["best_overall"].candidate_run_id

@pytest.mark.usefixtures("offline_token_encodings")
@pytest.mark.asyncio
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("continue_on_error", [True, False])
async def test_batch_reports_failed_judge_items_and_keeps_other_measurements(
    workers, continue_on_error, monkeypatch, async_api_client, auth_headers, override_unified_service, healthy_no_override_tts_credential_snapshot,
):
    monkeypatch.setenv("OPENAI_API_KEY", "test_recording_judge")
    record_provider(monkeypatch, lambda prompt: "unreadable score" if "invalid-candidate" in prompt else "1")
    items = [
        {"source_text": SOURCE, "summary": answer, "model": "judge", "metrics": ["coherence"]}
        for answer in ("invalid-candidate summary", CANDIDATE)
    ]
    response = await async_api_client.post(
        "/api/v1/evaluations/batch",
        json={"evaluation_type": "geval", "items": items, "parallel_workers": workers, "continue_on_error": continue_on_error},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    statuses = [item["status"] for item in body["results"]]
    assert statuses[0] == "failed" and body["results"][0]["evaluation_id"] is None
    assert (body["successful"], body["failed"]) == (statuses.count("completed"), statuses.count("failed"))
    if continue_on_error:
        assert statuses == ["failed", "completed"]
        assert len(override_unified_service.db.list_runs(status="completed")) == 1

@pytest.mark.asyncio
async def test_postgres_persists_only_measured_selected_judgments(monkeypatch, pg_database_config, unified_service):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        db = EvaluationsDatabase(":memory:", backend=backend)
        monkeypatch.setattr(unified_service, "db", db)
        calls = record_provider(monkeypatch, lambda prompt: "no score" if "bad-candidate" in prompt else "1")
        selected = {"metrics": ["coherence"], "api_name": "ollama", "model": "judge"}
        result = await unified_service.evaluate_geval(SOURCE, CANDIDATE, **selected)
        with pytest.raises(ChatAPIError):
            await unified_service.evaluate_geval(SOURCE, "bad-candidate summary", **selected)
        assert len(calls) == 2
        assert db.get_unified_evaluation(result["evaluation_id"])["results"]["metrics"] == {"coherence": 1.0}
        assert len(db.list_runs(status="completed")) == 1
    finally:
        backend.get_pool().close_all()
