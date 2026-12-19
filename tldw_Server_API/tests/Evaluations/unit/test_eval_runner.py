import asyncio
from io import StringIO

import pytest
from loguru import logger

from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner
from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters


@pytest.mark.asyncio
async def test_eval_summarization_parses_geval_dict(monkeypatch, tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    def mock_run_geval(*args, **kwargs):

        assert kwargs.get("api_name") == "openai"
        assert kwargs.get("api_key") is None
        assert kwargs.get("model") == "gpt-4o-mini"
        return {
            "metrics": {
                "coherence": 4.0,
                "fluency": 3.0,
            }
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.eval_runner.run_geval",
        mock_run_geval,
    )

    sample = {"input": {"source_text": "source", "summary": "summary"}}
    eval_spec = {
        "metrics": ["coherence", "fluency"],
        "threshold": 0.7,
        "evaluator_model": "openai",
        "model": "gpt-4o-mini",
    }

    result = await runner._eval_summarization(sample, eval_spec, {}, "sample_000001")
    assert result["scores"]["coherence"] == pytest.approx(0.75)  # (4 - 1) / 4 on 1-5; was 4 / 5
    assert result["scores"]["fluency"] == pytest.approx(1.0)
    assert result["passed"] is True


@pytest.mark.asyncio
async def test_eval_summarization_respects_thresholds_dict(monkeypatch, tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    def mock_run_geval(*args, **kwargs):
        return {
            "metrics": {
                "coherence": 4.0,
                "fluency": 3.0,
            }
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.eval_runner.run_geval",
        mock_run_geval,
    )

    sample = {"input": {"source_text": "source", "summary": "summary"}}
    eval_spec = {
        "metrics": ["coherence", "fluency"],
        "thresholds": {"coherence": 0.85, "fluency": 0.9},
        "evaluator_model": "openai",
        "model": "gpt-4o-mini",
    }

    result = await runner._eval_summarization(sample, eval_spec, {}, "sample_000001")
    assert result["scores"]["coherence"] == pytest.approx(0.75)  # (4 - 1) / 4 on 1-5; was 4 / 5
    assert result["scores"]["fluency"] == pytest.approx(1.0)
    assert result["passed"] is False


def test_evaluate_passed_missing_metric_threshold_logs_warning(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    scores = {"coherence": 0.9}
    eval_spec = {"thresholds": {"coherence": 0.8, "fluency": 0.9}}
    log_buffer = StringIO()
    handler_id = logger.add(log_buffer, level="WARNING")
    try:
        passed = runner._evaluate_passed(scores, avg_score=0.9, eval_spec=eval_spec, default_threshold=0.7)
    finally:
        logger.remove(handler_id)

    assert passed is False
    assert "missing scores" in log_buffer.getvalue()


@pytest.mark.asyncio
async def test_eval_rag_parses_metric_dicts(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    class _FakeRagEval:
        async def evaluate(self, **kwargs):
            return {
                "metrics": {
                    "relevance": {"score": 0.9},
                    "faithfulness": {"score": 0.8},
                }
            }

    runner._rag_evaluator = _FakeRagEval()  # type: ignore

    sample = {
        "input": {"query": "q", "contexts": ["c"], "response": "r"},
        "expected": {"answer": "a"},
    }
    eval_spec = {"metrics": ["relevance", "faithfulness"], "threshold": 0.7}

    result = await runner._eval_rag(sample, eval_spec, {}, "sample_000002")
    assert result["scores"]["relevance"] == pytest.approx(0.9)
    assert result["scores"]["faithfulness"] == pytest.approx(0.8)


@pytest.mark.asyncio
async def test_eval_rag_accepts_string_expected(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    class _FakeRagEval:
        async def evaluate(self, **kwargs):
            assert kwargs.get("ground_truth") == "expected answer"
            return {
                "metrics": {
                    "relevance": {"score": 0.7},
                }
            }

    runner._rag_evaluator = _FakeRagEval()  # type: ignore

    sample = {
        "input": {"query": "q", "contexts": ["c"], "response": "r"},
        "expected": "expected answer",
    }
    eval_spec = {"metrics": ["relevance"], "threshold": 0.7}

    result = await runner._eval_rag(sample, eval_spec, {}, "sample_000004")
    assert result["scores"]["relevance"] == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_eval_response_quality_parses_metric_dicts(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    class _FakeQualityEval:
        async def evaluate(self, **kwargs):
            return {
                "metrics": {
                    "relevance": {"score": 0.9},
                    "clarity": {"score": 0.8},
                },
                "overall_quality": 0.85,
                "format_compliance": True,
            }

    runner._quality_evaluator = _FakeQualityEval()  # type: ignore

    sample = {"input": {"prompt": "p", "response": "r"}}
    eval_spec = {"metrics": ["relevance", "clarity"], "threshold": 0.7}

    result = await runner._eval_response_quality(sample, eval_spec, {}, "sample_000003")
    assert result["scores"]["relevance"] == pytest.approx(0.9)
    assert result["scores"]["clarity"] == pytest.approx(0.8)
    assert result["scores"]["overall_quality"] == pytest.approx(0.85)


@pytest.mark.asyncio
async def test_rag_pipeline_extracts_metric_scores(monkeypatch, tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    async def fake_unified_rag_pipeline(rcfg):
        return {
            "documents": [{"content": "ctx", "id": "doc1"}],
            "generated_answer": "answer",
            "timings": {"total": 0.01},
        }

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Evaluations.eval_runner.run_rag_pipeline",
        fake_unified_rag_pipeline,
    )

    class _FakeRagEval:
        async def evaluate(self, **kwargs):
            return {
                "metrics": {
                    "relevance": {"score": 0.9},
                },
                "overall_score": 0.9,
            }

    runner._rag_evaluator = _FakeRagEval()  # type: ignore

    eval_spec = {
        "metrics": ["relevance"],
        "rag_pipeline": {"custom_metrics": False},
    }
    samples = [{"input": {"question": "q"}, "expected": {"answer": "a"}}]

    evaluation = runner.db.create_evaluation("rag metrics", "model_graded", eval_spec)
    run_id = runner.db.create_run(evaluation)
    runner.db.update_run_status(run_id, "running")
    results, usage = await runner._execute_rag_pipeline_run(
        run_id=run_id,
        samples=samples,
        eval_spec=eval_spec,
        eval_config={},
    )

    assert usage == {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}
    per_sample = results["by_config"][0]["per_sample"][0]
    assert per_sample["scores"]["relevance"] == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_exact_match_accepts_string_expected(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    sample = {"input": {"output": "Hello"}, "expected": "hello"}
    eval_spec = {"threshold": 1.0}

    result = await runner._eval_exact_match(sample, eval_spec, {}, "sample_000005")
    assert result["scores"]["exact_match"] == pytest.approx(1.0)
    assert result["passed"] is True


@pytest.mark.asyncio
async def test_includes_accepts_list_expected(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    sample = {"input": {"output": "alpha beta"}, "expected": ["alpha", "gamma"]}
    eval_spec = {"threshold": 0.5}

    result = await runner._eval_includes(sample, eval_spec, {}, "sample_000006")
    assert result["scores"]["includes"] == pytest.approx(0.5)
    assert result["passed"] is True


@pytest.mark.asyncio
async def test_includes_respects_thresholds_dict(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    sample = {"input": {"output": "alpha beta"}, "expected": ["alpha", "gamma"]}
    eval_spec = {"thresholds": {"includes": 0.6}}

    result = await runner._eval_includes(sample, eval_spec, {}, "sample_000008")
    assert result["scores"]["includes"] == pytest.approx(0.5)
    assert result["passed"] is False


@pytest.mark.asyncio
async def test_fuzzy_match_accepts_string_expected(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    sample = {"input": {"output": "hello world"}, "expected": "hello world!"}
    eval_spec = {"threshold": 0.5}

    result = await runner._eval_fuzzy_match(sample, eval_spec, {}, "sample_000007")
    assert result["scores"]["fuzzy_match"] >= 0.5


@pytest.mark.asyncio
async def test_process_batch_honors_timeout(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"), eval_timeout=10)

    async def slow_eval(*, sample, eval_spec, config, sample_id):
        await asyncio.sleep(0.05)
        return {"sample_id": sample_id, "avg_score": 1.0}

    batch = [{"input": {}}, {"input": {}}]
    results = await runner._process_batch(
        batch=batch,
        eval_fn=slow_eval,
        eval_spec={},
        eval_config={},
        max_workers=2,
        start_index=0,
        timeout_seconds=0.01,
    )
    assert all("error" in r and "Timeout" in r["error"] for r in results)


@pytest.mark.asyncio
async def test_process_batch_honors_max_workers(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    current = 0
    max_seen = 0
    lock = asyncio.Lock()

    async def tracking_eval(*, sample, eval_spec, config, sample_id):
        nonlocal current, max_seen
        async with lock:
            current += 1
            max_seen = max(max_seen, current)
        await asyncio.sleep(0.05)
        async with lock:
            current -= 1
        return {"sample_id": sample_id, "avg_score": 1.0}

    batch = [{"input": {}}, {"input": {}}, {"input": {}}, {"input": {}}]
    await runner._process_batch(
        batch=batch,
        eval_fn=tracking_eval,
        eval_spec={},
        eval_config={},
        max_workers=2,
        start_index=0,
        timeout_seconds=1.0,
    )
    assert max_seen <= 2


def test_cancel_run_cleans_up_local_task_without_overwriting_completed_status(monkeypatch, tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    class _Task:
        def __init__(self) -> None:
            self.cancel_called = False

        def cancel(self) -> None:
            self.cancel_called = True

    task = _Task()
    runner.running_tasks["run_terminal"] = task

    monkeypatch.setattr(
        runner.db,
        "get_run",
        lambda run_id: {"id": run_id, "status": "completed"},
    )

    status_updates: list[tuple[str, str, str | None]] = []

    def _record_status(run_id: str, status: str, error_message: str | None = None) -> bool:
        status_updates.append((run_id, status, error_message))
        return True

    monkeypatch.setattr(runner.db, "update_run_status", _record_status)

    assert runner.cancel_run("run_terminal") is False
    assert status_updates == []
    assert task.cancel_called is True
    assert "run_terminal" not in runner.running_tasks


def test_cancel_run_keeps_task_registered_when_status_update_fails(monkeypatch, tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    class _Task:
        def __init__(self) -> None:
            self.cancel_called = False

        def cancel(self) -> None:
            self.cancel_called = True

    task = _Task()
    runner.running_tasks["run_db_error"] = task

    monkeypatch.setattr(
        runner.db,
        "get_run",
        lambda run_id: {"id": run_id, "status": "running"},
    )

    def _raise_status_error(run_id: str, status: str, error_message: str | None = None) -> bool:
        raise RuntimeError("db write failed")

    monkeypatch.setattr(runner.db, "update_run_status", _raise_status_error)

    with pytest.raises(RuntimeError, match="db write failed"):
        runner.cancel_run("run_db_error")

    assert task.cancel_called is True
    assert runner.running_tasks["run_db_error"] is task


@pytest.mark.asyncio
@pytest.mark.parametrize(("case_sensitive", "output", "expected", "passed"), [
    (True, "ORBIT-742", "orbit-742", False),
    (True, "ORBIT-742", "ORBIT-742", True),
    (False, "ORBIT-742", "orbit-742", True),
    (False, "ORBIT-999", "ORBIT-742", False),
    (None, "ORBIT-742", "orbit-742", True),
    (True, " ORBIT-742 ", "ORBIT-742", True),
])
async def test_exact_match_honors_advertised_case_sensitivity(
    tmp_path, case_sensitive, output, expected, passed
):
    """The UI's Case sensitive setting must alter comparison, not just saved metadata."""
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    spec = {} if case_sensitive is None else {"case_sensitive": case_sensitive}
    result = await runner._eval_exact_match(
        {"input": {"output": output}, "expected": {"output": expected}},
        spec, {}, "sample_000000",
    )
    assert result["passed"] is passed
    assert result["scores"]["exact_match"] == (1.0 if passed else 0.0)


@pytest.mark.parametrize("case_sensitive", [True, False])
@pytest.mark.parametrize("operation", ["create", "update"])
def test_evaluation_schema_preserves_case_sensitive_setting(case_sensitive, operation):
    """Both UI save paths must carry the option into the stored evaluation spec."""
    from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import (
        CreateEvaluationRequest,
        UpdateEvaluationRequest,
    )
    payload = {"eval_spec": {"metrics": ["exact_match"], "case_sensitive": case_sensitive}}
    if operation == "create":
        request = CreateEvaluationRequest(name="case_test", eval_type="exact_match", **payload)
    else:
        request = UpdateEvaluationRequest(**payload)
    assert request.eval_spec.model_dump().get("case_sensitive") is case_sensitive


@pytest.mark.asyncio
@pytest.mark.parametrize(("case_sensitive", "score", "passed"), [(True, 0.5, False), (False, 1.0, True)])
async def test_includes_honors_case_sensitivity_for_each_expected_item(tmp_path, case_sensitive, score, passed):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    result = await runner._eval_includes(
        {"input": {"output": "ORBIT-742 Cedar Ridge"}, "expected": {"includes": ["ORBIT-742", "cedar ridge"]}},
        {"case_sensitive": case_sensitive, "threshold": 1.0}, {}, "sample_000000",
    )
    assert result["scores"]["includes"] == score
    assert result["passed"] is passed


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("backend_kind", ["sqlite", "postgresql"])
@pytest.mark.parametrize(("case_sensitive", "second_output", "pass_rate"), [
    (True, "orbit-742", 0.5),
    (False, "orbit-742", 1.0),
    (False, "ORBIT-999", 0.5),
])
async def test_two_row_exact_match_run_retains_scores_and_dataset(
    tmp_path, monkeypatch, request, backend_kind, case_sensitive, second_output, pass_rate
):
    """Exercise API validation, the actual runner, aggregation and saved result readback."""
    from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import CreateEvaluationRequest

    evaluation_request = CreateEvaluationRequest(
        name="two_rows", eval_type="exact_match",
        eval_spec={"metrics": ["exact_match"], "case_sensitive": case_sensitive},
        dataset=[
            {"input": {"output": "ORBIT-742"}, "expected": {"output": "ORBIT-742"}},
            {"input": {"output": second_output}, "expected": {"output": "ORBIT-742"}},
        ],
    )
    # Reuse the official per-test database and real backend; no SQL or results are mocked.
    from functools import partial

    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.DB_Manager import create_evaluations_database
    from tldw_Server_API.app.core.Evaluations import eval_runner

    backend = None
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "off")
    if backend_kind == "postgresql":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        monkeypatch.setattr(eval_runner, "_create_evals_db", partial(create_evaluations_database, backend=backend))
    try:
        runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
        assert runner.db.backend_type.value == backend_kind
        samples = [sample.model_dump() for sample in evaluation_request.dataset]
        dataset_id = runner.db.create_dataset(name="two_rows", samples=samples, created_by="owner")
        eval_id = runner.db.create_evaluation(
            name=evaluation_request.name, eval_type=evaluation_request.eval_type,
            eval_spec=evaluation_request.eval_spec.model_dump(), dataset_id=dataset_id, created_by="owner",
        )
        run_id = runner.db.create_run(eval_id=eval_id, target_model="precomputed", config={})
        results = await runner.run_evaluation(run_id, eval_id, {"created_by": "owner"}, background=False)
        saved = runner.db.get_run(run_id, created_by="owner")
        assert saved["status"] == "completed"
        assert saved["eval_id"] == eval_id
        assert saved["results"] == results
        assert results["aggregate"]["total_samples"] == 2
        assert results["aggregate"]["pass_rate"] == pass_rate
        assert results["aggregate"]["mean_score"] == pass_rate
        assert results["failed_samples"] == []
        assert [item["sample_id"] for item in results["sample_results"]] == ["sample_000000", "sample_000001"]
        assert [item["passed"] for item in results["sample_results"]] == [True, pass_rate == 1.0]
        assert runner.db.get_dataset(dataset_id, include_samples=True, created_by="owner")["samples"] == samples
    finally:
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("model,expected_model,model_source", [
    ("openai:grader-fixture", "grader-fixture", "override"),
    (None, None, "provider_default"),
], ids=["override", "provider-default"])
async def test_model_run_persists_allowlisted_grader_rationale_and_rubric(
    tmp_path, model, expected_model, model_source,
):
    """The saved run must explain its scores without persisting provider secrets."""
    runner = EvaluationRunner(str(tmp_path / "grader-provenance.db"))

    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    judge = AsyncMock(return_value={"metrics": {"accuracy": {"score": 1.0, "raw_score": 5,
        "rationale": "The answer matches Mira Vale in the source.",
        "rubric": "Rate factual accuracy against the supplied source, 1-5.",
        "api_key": "must-not-persist"}}, "overall_quality": 1.0})
    runner._quality_evaluator = SimpleNamespace(evaluate=judge)
    dataset_id = runner.db.create_dataset(name="grounded", samples=[{
        "input": {"prompt": "Who leads Rowan? Source: Dr Mira Vale.", "response": "Dr Mira Vale"},
        "expected": "Dr Mira Vale",
    }], created_by="owner")
    evaluation_id = runner.db.create_evaluation(
        name="grounded", eval_type="model_graded", dataset_id=dataset_id, created_by="owner",
        eval_spec={"sub_type": "response_quality", "model": model},
    )
    run_id = runner.db.create_run(evaluation_id, target_model="display-label-only")
    await runner.run_evaluation(run_id, evaluation_id, {"created_by": "owner"}, background=False)
    judge.assert_awaited_once()
    assert judge.await_args.kwargs["api_name"] == "openai"  # nosec B101 - Check the real runner's provider selection.
    assert judge.await_args.kwargs["model"] == expected_model  # nosec B101 - Check the real runner's model selection.
    saved = runner.db.get_run(run_id, created_by="owner")
    row = saved["results"]["sample_results"][0]
    assert row["grader"] == {"provider": "openai", "model": expected_model, "model_source": model_source, "temperature": 0.1}  # nosec B101 - Pytest C03 causal behavior/ownership assertion.
    assert row["metric_results"] == {"accuracy": {"score": 1.0, "raw_score": 5,  # nosec B101 - Pytest C03 causal behavior/ownership assertion.
        "rationale": "The answer matches Mira Vale in the source.",
        "rubric": "Rate factual accuracy against the supplied source, 1-5."}}
    assert row["input"]["response"] == "Dr Mira Vale"  # nosec B101 - Pytest C03 causal behavior/ownership assertion.
    assert runner.db.get_run(run_id, created_by="foreign-owner") is None  # nosec B101 - Pytest C03 causal behavior/ownership assertion.


@pytest.mark.parametrize("score,minimum,passed", [(1.0, 0.7, True), (0.5, 0.7, False), (0.0, 0.0, True)])
def test_response_quality_saved_ui_min_score_is_a_global_threshold(tmp_path, score, minimum, passed):
    runner = EvaluationRunner(str(tmp_path / "ui-threshold.db"))
    assert runner._evaluate_passed({"accuracy": score, "overall_quality": score}, score, {  # nosec B101 - Existing UI threshold is a global minimum.
        "thresholds": {"min_score": minimum},
    }) is passed


_SAMPLE = {
    "input": {"source_text": "s", "summary": "s", "query": "q", "contexts": ["c"], "response": "r",
              "prompt": "p", "question": "q", "claim": "c", "evidence": "e"},
    "expected": "A",
}
_SPEC = {"allowed_labels": ["A", "B"]}


async def _own_key_run(monkeypatch, tmp_path):
    """A runner and a run config carrying the user's own-key handle for OpenAI (TASK-15426)."""
    from tldw_Server_API.app.core.Provider_Credentials.own_key import users_own_key_credentials
    from tldw_Server_API.tests.helpers.llm_quota import users_own_key

    users_own_key(monkeypatch, "openai")
    handle = await users_own_key_credentials(1, "openai")
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    return runner, handle, {"config": {"api_name": "openai"}, "provider_credentials": handle}


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["summarization", "rag", "response_quality"])
async def test_every_judge_evaluator_of_a_run_gets_the_users_handle(monkeypatch, tmp_path, eval_type):
    """A run started with the user's own-key handle passes it to G-Eval and to the RAG and quality judges."""
    from tldw_Server_API.app.core.Evaluations import eval_runner

    runner, handle, config = await _own_key_run(monkeypatch, tmp_path)
    seen: list = []

    class _Evaluator:
        def __init__(self, **kwargs):
            if "provider_credentials" in kwargs:
                seen.append(kwargs["provider_credentials"])

        async def evaluate(self, **kwargs):
            if "provider_credentials" in kwargs:
                seen.append(kwargs["provider_credentials"])
            return {"metrics": {"relevance": {"score": 0.5}}}

    def judge(**kwargs):
        seen.append(kwargs["provider_credentials"])
        return {"metrics": {"coherence": 2}}

    monkeypatch.setattr(eval_runner, "run_geval", judge)
    monkeypatch.setattr(eval_runner, "RAGEvaluator", _Evaluator)
    monkeypatch.setattr(eval_runner, "ResponseQualityEvaluator", _Evaluator)
    fn = {"summarization": runner._eval_summarization, "rag": runner._eval_rag,
          "response_quality": runner._eval_response_quality}[eval_type]

    result = await fn(_SAMPLE, _SPEC, config, "sample_000001")

    assert "error" not in result, result
    assert seen and all(item is handle for item in seen), seen


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
async def test_a_runs_direct_judge_calls_carry_the_users_key(monkeypatch, tmp_path, eval_type):
    """Label choice and NLI call the adapter directly: the request carries the user's key, recorded as theirs."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations import eval_runner
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    )
    from tldw_Server_API.app.core.Usage.llm_call_context import call_credential_source

    runner, handle, config = await _own_key_run(monkeypatch, tmp_path)
    requests: list[dict] = []

    def _chat(request, timeout=None):
        requests.append(request)
        return {"choices": [{"message": {"content": "A"}}]}

    route_gateway_adapters(monkeypatch, lambda _provider: SimpleNamespace(chat=_chat))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    result = await fn(_SAMPLE, _SPEC, config, "sample_000001")

    assert "error" not in result, result
    assert [(r["api_key"], call_credential_source(r), r.get(PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY)) for r in requests] == [
        ("sk-users-own-key", "user", handle)
    ]


@pytest.mark.asyncio
async def test_a_direct_judge_call_refuses_a_handle_for_another_provider(monkeypatch, tmp_path):
    """A handle issued for another provider fails the call before any adapter, so it never runs on a key (TASK-15426)."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.Evaluations import eval_runner

    _runner, handle, _config = await _own_key_run(monkeypatch, tmp_path)
    adapters: list[str] = []

    def _adapter(provider):
        adapters.append(provider)
        return SimpleNamespace(chat=lambda _request, timeout=None: {"choices": [{"message": {"content": "A"}}]})

    route_gateway_adapters(monkeypatch, _adapter)

    with pytest.raises(ChatConfigurationError) as refused:
        eval_runner._call_adapter_text(
            api_endpoint="anthropic", messages_payload=[{"role": "user", "content": "A or B?"}], model="claude-test",
            provider_credentials=handle,
        )
    assert (refused.value.provider, refused.value.message) == ("anthropic", "Provider credential context is invalid.")
    assert adapters == []


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
@pytest.mark.parametrize("failure", [ConnectionError("down"), TimeoutError("slow")])
async def test_a_failed_judge_call_is_a_sample_error_not_accuracy_zero(monkeypatch, tmp_path, eval_type, failure):
    """A label-choice or NLI judge call that raises leaves the sample unscored: an error, no score (TASK-15491)."""
    from types import SimpleNamespace

    from tldw_Server_API.app.core.Evaluations import eval_runner

    def _chat(_request, timeout=None):
        raise failure

    route_gateway_adapters(monkeypatch, lambda _provider: SimpleNamespace(chat=_chat))
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    result = await fn(_SAMPLE, _SPEC, {"config": {"api_name": "openai", "model": "m"}}, "sample_000001")

    assert result == {"sample_id": "sample_000001", "error": str(failure)}


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
async def test_a_judge_config_error_is_a_sample_error(monkeypatch, tmp_path, eval_type):
    """ChatConfigurationError (a refused handle, no model) is a sample error too (TASK-15491)."""
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.Evaluations import eval_runner

    def _refused(**_kwargs):
        raise ChatConfigurationError(provider="openai", message="Provider credential context is invalid.")

    monkeypatch.setattr(eval_runner, "_call_adapter_text", _refused)
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    result = await fn(_SAMPLE, _SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1")

    assert "error" in result and "scores" not in result and "avg_score" not in result, result


def test_the_aggregate_leaves_a_sample_error_out_of_mean_and_pass_rate(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    results = [{"avg_score": 1.0, "passed": True}, {"error": "judge down"}, {"avg_score": 0.0, "passed": False}]

    aggregate = runner._calculate_aggregate_results(results, None, 0.7)

    assert (aggregate["mean_score"], aggregate["pass_rate"], aggregate["min_score"]) == (0.5, 0.5, 0.0)
    assert (aggregate["total_samples"], aggregate["failed_samples"]) == (3, 1)


def test_an_all_unscored_run_reports_every_sample_failed(tmp_path):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))

    aggregate = runner._calculate_aggregate_results([{"error": "a"}, {"error": "b"}], None, 0.7)

    # No scored sample, so no mean or pass rate: None, never a 0.0 that reads as "every answer wrong"
    assert {k: aggregate[k] for k in ("mean_score", "std_dev", "min_score", "max_score", "pass_rate")} == dict.fromkeys(
        ("mean_score", "std_dev", "min_score", "max_score", "pass_rate")
    )
    assert (aggregate["total_samples"], aggregate["failed_samples"]) == (2, 2)
    assert runner._calculate_metric_stats([{"error": "a"}, {"error": "b"}], ["accuracy"]) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sub_type", "replies", "status"),
    [
        ("summarization", ["unreadable", "unreadable"], "failed"),
        (None, ["unreadable"], "failed"),
        ("summarization", ["unreadable", "1"], "completed"),
        (None, ["1"], "completed"),
    ],
    ids=["all-unavailable", "default-unavailable", "partial", "measured-minimum"],
)
async def test_dataset_geval_terminal_status_requires_a_measurement(tmp_path, monkeypatch, sub_type, replies, status):
    from tldw_Server_API.app.core.Evaluations import ms_g_eval

    runner = EvaluationRunner(str(tmp_path / "dataset-geval.db"))
    samples = [{"input": {"source_text": f"Source {index}", "summary": "Summary."}} for index in range(len(replies))]
    dataset_id = runner.db.create_dataset(name="Summaries", samples=samples, created_by="owner")
    spec = {"metrics": ["coherence"], "evaluator_model": "ollama", "model": "judge"}
    if sub_type is not None:
        spec["sub_type"] = sub_type
    evaluation_id = runner.db.create_evaluation(
        name="Summary quality", eval_type="model_graded", dataset_id=dataset_id, created_by="owner", eval_spec=spec
    )
    run_id = runner.db.create_run(evaluation_id, target_model="judge")
    pending_replies = iter(replies)
    provider_calls = 0

    def record_provider(**_kwargs):
        nonlocal provider_calls
        provider_calls += 1
        return next(pending_replies)

    monkeypatch.setattr(ms_g_eval, "perform_chat_api_call", record_provider)
    webhook_calls = []

    async def record_webhook(*args):
        webhook_calls.append(args)

    monkeypatch.setattr(runner, "_send_webhook", record_webhook)
    url = "https://receiver.invalid/eval"
    execution = runner.run_evaluation(
        run_id, evaluation_id, {"created_by": "owner", "config": {"batch_size": 1}, "webhook_url": url},
        background=False,
    )

    if status == "failed":
        with pytest.raises(RuntimeError, match="G-Eval"):
            await execution
    else:
        await execution

    saved = runner.db.get_run(run_id, created_by="owner")
    results = saved["results"]
    assert saved["status"] == status
    assert provider_calls == len(samples)
    assert results["aggregate"]["failed_samples"] == replies.count("unreadable")
    assert results["aggregate"]["mean_score"] == (None if status == "failed" else 0.0)
    assert results["failed_samples"] == [row for row in results["sample_results"] if row.get("error")]
    for row, reply in zip(results["sample_results"], replies, strict=True):
        if reply == "unreadable":
            assert "error" in row and "scores" not in row and "avg_score" not in row
        else:
            assert row["scores"] == {"coherence": 0.0} and row["passed"] is False
    event_data = {"error": saved["error_message"]} if status == "failed" else results
    assert webhook_calls == [(url, run_id, evaluation_id, status, event_data)]


@pytest.mark.parametrize("spec,want", [
    ({"evaluator_model": "openai"}, ("openai", None)),
    ({"evaluator_model": "Anthropic"}, ("anthropic", None)),
    ({"evaluator_model": "gpt-4"}, ("openai", "gpt-4")),
    ({"evaluator_model": "claude-2", "api_name": "anthropic"}, ("anthropic", "claude-2")),
    ({"evaluator_model": "gpt-4", "model": "gpt-4o"}, ("openai", "gpt-4o")),
    ({"evaluator_model": "anthropic:claude-3-opus"}, ("anthropic", "claude-3-opus")),
    ({"evaluator_model": "openrouter/meta-llama/llama-3"}, ("openrouter", "meta-llama/llama-3")),
    ({"evaluator_model": "ft:gpt-3.5-turbo:org"}, ("openai", "ft:gpt-3.5-turbo:org")),
    ({"model": "meta-llama/llama-3", "api_name": "openrouter"}, ("openrouter", "meta-llama/llama-3")),
    # a provider named in api_name/provider stops the split: these are the ids of OpenRouter, Together and Ollama
    ({"model": "anthropic/claude-3.5-sonnet", "api_name": "openrouter"}, ("openrouter", "anthropic/claude-3.5-sonnet")),
    ({"model": "google/gemma-2-9b", "provider": "openrouter"}, ("openrouter", "google/gemma-2-9b")),
    ({"model": "Qwen/Qwen2-72B-Instruct", "api_name": "together"}, ("together", "Qwen/Qwen2-72B-Instruct")),
    ({"model": "cohere/command-r", "api_name": "openrouter"}, ("openrouter", "cohere/command-r")),
    ({"model": "mistral:7b", "api_name": "ollama"}, ("ollama", "mistral:7b")),
    ({"model": "qwen:14b", "provider": "ollama"}, ("ollama", "qwen:14b")),
    ({"evaluator_model": "openai/gpt-4o", "api_name": "openrouter"}, ("openrouter", "openai/gpt-4o")),
    # evaluator_model is split once: the remainder is a model id, not "provider/model" again
    ({"evaluator_model": "openrouter/openai/gpt-4o"}, ("openrouter", "openai/gpt-4o")),
    ({"evaluator_model": "ollama:mistral:7b"}, ("ollama", "mistral:7b")),
    ({"evaluator_model": "together/Qwen/Qwen2-72B-Instruct"}, ("together", "Qwen/Qwen2-72B-Instruct")),
])
def test_evaluator_model_is_a_provider_only_when_it_names_one(spec, want):
    """A model name is a model, a provider name a provider, "provider:model" both; the run route names the same one."""
    from tldw_Server_API.app.core.Evaluations.eval_runner import run_llm_provider

    api_name, model, _key = EvaluationRunner._resolve_eval_provider_model_api_key(spec, {})

    assert (api_name, model) == want
    assert run_llm_provider({"eval_type": "label_choice", "eval_spec": spec}, {}) == (api_name, model)


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
async def test_an_unparseable_reply_from_a_successful_call_is_a_wrong_answer(monkeypatch, tmp_path, eval_type):
    """The call is the system under test, not a judge: a reply that names no allowed label is a wrong answer.

    Accuracy 0.0 fits the owner's unscored rule, which is about a grader's reply with no readable score (TASK-15491).
    """
    from tldw_Server_API.app.core.Evaluations import eval_runner

    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kwargs: "xyz")
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    result = await fn(_SAMPLE, _SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1")

    assert (result["scores"], result["passed"], result["avg_score"]) == ({"accuracy": 0.0}, False, 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
@pytest.mark.parametrize("message", [
    {"content": ""}, {"content": None}, {},
], ids=["empty", "null", "missing"])
async def test_an_empty_reply_from_a_successful_call_is_a_wrong_answer_not_a_label_in_its_repr(
    monkeypatch, tmp_path, eval_type, message
):
    """A reasoning model that spends max_tokens thinking returns empty content; the repr of that response is not read."""
    from types import SimpleNamespace

    empty = {"choices": [{"message": {"role": "assistant", **message}, "finish_reason": "length"}]}
    route_gateway_adapters(monkeypatch, lambda _provider: SimpleNamespace(chat=lambda _r, timeout=None: empty))
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    result = await fn(_SAMPLE, _SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1")

    assert (result["scores"], result["passed"], result["avg_score"]) == ({"accuracy": 0.0}, False, 0.0), result


@pytest.mark.parametrize("spec,expected", [
    ({"evaluator_model": "anthropic:claude-for-eval"}, ("anthropic", "claude-for-eval")),
    ({"provider": "openrouter", "evaluator_model": "anthropic/claude-for-eval"}, ("openrouter", "anthropic/claude-for-eval")),
    ({"api_name": "ollama", "model": "qwen:14b"}, ("ollama", "qwen:14b")),
    ({"api_name": "  ", "provider": "anthropic", "model": "claude-for-eval"}, ("anthropic", "claude-for-eval")),
    ({}, ("openai", "gpt-3.5-turbo")),
])
def test_created_evaluation_preserves_judge_selection_for_run_routing(spec, expected):
    from tldw_Server_API.app.api.v1.schemas.evaluation_schemas_unified import CreateEvaluationRequest
    from tldw_Server_API.app.core.Evaluations.eval_runner import run_llm_provider
    from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat

    created = CreateEvaluationRequest(name="finite-eval", eval_type="label_choice", eval_spec=spec)
    persisted = {"eval_type": created.eval_type, "eval_spec": model_dump_compat(created.eval_spec)}
    assert run_llm_provider(persisted, {}) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
@pytest.mark.parametrize("reply,score", [
    ('{"metadata":"A"}', 0.0), ('{"label":"A"}', 1.0),
])
async def test_structured_prediction_scores_only_its_label_field(monkeypatch, tmp_path, eval_type, reply, score):
    from tldw_Server_API.app.core.Evaluations import eval_runner

    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kwargs: reply)
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]
    result = await fn(_SAMPLE, {**_SPEC, "structured_output": True}, {"config": {"api_name": "openai", "model": "m"}}, "s1")

    assert (result["scores"], result["avg_score"]) == ({"accuracy": score}, score)


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["rag", "response_quality"])
@pytest.mark.parametrize("observed", [False, True])
async def test_null_metric_is_not_counted_but_a_real_zero_is(monkeypatch, tmp_path, eval_type, observed):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    metrics = {"absent": {"score": None}}
    if observed:
        metrics["measured"] = {"score": 0.0}
    evaluator = SimpleNamespace(evaluate=AsyncMock(return_value={"metrics": metrics, "overall_quality": None}))
    monkeypatch.setattr(runner, "_rag_evaluator" if eval_type == "rag" else "_quality_evaluator", evaluator)
    fn = runner._eval_rag if eval_type == "rag" else runner._eval_response_quality
    result = await fn(_SAMPLE, {}, {"config": {}}, "s1")

    if observed:
        assert result["scores"] == {"measured": 0.0} and result["avg_score"] == 0.0
    else:
        assert "error" in result and "avg_score" not in result and not result.get("scores")
