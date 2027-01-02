"""Regression tests for Workstream C (TASK-18268): Evaluations & Benchmark Integrity."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Evaluations import eval_runner
from tldw_Server_API.app.core.Evaluations import rag_evaluator as rag
from tldw_Server_API.app.core.Evaluations.eval_runner import EvaluationRunner
from tldw_Server_API.app.core.Evaluations.qa_benchmark_helper import QAEvaluation
from tldw_Server_API.app.core.Evaluations.recipes import rag_answer_quality_execution as raq_exec
from tldw_Server_API.app.core.Evaluations.simpleqa_eval import SimpleQAAnalyzer, SimpleQAEvaluation
from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import UnifiedEvaluationService
from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# P0-8: eval_runner.py (_eval_label_choice & _eval_nli_factcheck)
# ---------------------------------------------------------------------------


_LABEL_SAMPLE = {
    "input": {"question": "Pick A or B", "claim": "Sky is blue", "evidence": "The sky is blue."},
    "expected": {"label": "A"},
}
_LABEL_SPEC = {"allowed_labels": ["A", "B", "NEI"], "generate_predictions": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
async def test_eval_runner_default_and_configured_max_tokens(monkeypatch, tmp_path, eval_type):
    seen_max_tokens: list[int | None] = []

    def _fake_call(**kwargs):
        seen_max_tokens.append(kwargs.get("max_tokens"))
        return "A"

    monkeypatch.setattr(eval_runner, "_call_adapter_text", _fake_call)
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    res_default = await fn(_LABEL_SAMPLE, _LABEL_SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1")
    assert res_default["scores"] == {"accuracy": 1.0}
    assert seen_max_tokens[-1] is not None and seen_max_tokens[-1] >= 256

    res_spec = await fn(
        _LABEL_SAMPLE,
        {**_LABEL_SPEC, "max_tokens": 512},
        {"config": {"api_name": "openai", "model": "m"}},
        "s2",
    )
    assert res_spec["scores"] == {"accuracy": 1.0}
    assert seen_max_tokens[-1] == 512

    res_cfg = await fn(
        _LABEL_SAMPLE,
        _LABEL_SPEC,
        {"config": {"api_name": "openai", "model": "m", "max_tokens": 384}},
        "s3",
    )
    assert res_cfg["scores"] == {"accuracy": 1.0}
    assert seen_max_tokens[-1] == 384


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
@pytest.mark.parametrize(
    "response_payload",
    [
        {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}]},
        {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "length"}]},
        {"choices": [{"message": {"role": "assistant", "content": "<think>still thinking..."}, "finish_reason": "length"}]},
        {"choices": [{"message": {"role": "assistant", "content": "<think>still thinking..."}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "stop"}]},
    ],
    ids=["len-empty", "len-null", "len-thinking", "stop-thinking", "stop-empty", "stop-null"],
)
async def test_eval_runner_truncated_or_empty_response_is_unscored(monkeypatch, tmp_path, eval_type, response_payload):
    route_gateway_adapters(monkeypatch, lambda _provider: SimpleNamespace(chat=lambda _r, timeout=None: response_payload))
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    result = await fn(_LABEL_SAMPLE, _LABEL_SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1")

    assert "error" in result
    assert "scores" not in result
    assert "avg_score" not in result
    assert "passed" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("eval_type", ["label_choice", "nli_factcheck"])
async def test_eval_runner_strips_think_and_uses_word_boundaries(monkeypatch, tmp_path, eval_type):
    runner = EvaluationRunner(db_path=str(tmp_path / "evals.db"))
    fn = {"label_choice": runner._eval_label_choice, "nli_factcheck": runner._eval_nli_factcheck}[eval_type]

    # <think> mentions A, final answer is B -> must extract B (incorrect vs gold A)
    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kw: "<think>Maybe A? No, definitely B.</think>\nB")
    res = await fn(_LABEL_SAMPLE, _LABEL_SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1")
    assert res["details"]["prediction"] == "B"
    assert res["scores"] == {"accuracy": 0.0}

    # Closing-only </think> (e.g. prompt-primed reasoning models) must take text AFTER last </think>
    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kw: "...A seems likely...</think>\nB")
    res_close = await fn(_LABEL_SAMPLE, _LABEL_SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s1b")
    assert res_close["details"]["prediction"] == "B"
    assert res_close["scores"] == {"accuracy": 0.0}

    # Structured JSON after <think>...</think>
    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kw: '<think>reasoning</think>\n{"label": "A"}')
    res_json = await fn(
        _LABEL_SAMPLE,
        {**_LABEL_SPEC, "structured_output": True},
        {"config": {"api_name": "openai", "model": "m"}},
        "s2",
    )
    assert res_json["details"]["prediction"] == "A"
    assert res_json["scores"] == {"accuracy": 1.0}

    # Unclosed <think> must be unscored (error, no scores/avg_score/passed), never silently 0.0
    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kw: "<think>The answer is A")
    res_unclosed = await fn(_LABEL_SAMPLE, _LABEL_SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s3")
    assert "error" in res_unclosed
    assert "scores" not in res_unclosed
    assert "avg_score" not in res_unclosed
    assert "passed" not in res_unclosed

    # Word boundary: "WAIT" contains "A", "NEITHER" contains "NEI" -> must NOT false-match
    monkeypatch.setattr(eval_runner, "_call_adapter_text", lambda **_kw: "WAIT NEITHER")
    res_wb = await fn(_LABEL_SAMPLE, _LABEL_SPEC, {"config": {"api_name": "openai", "model": "m"}}, "s4")
    assert res_wb["details"]["prediction"] is None
    assert res_wb["scores"] == {"accuracy": 0.0}


@pytest.mark.parametrize(
    ("text", "allowed", "expected"),
    [
        ("B. A careful reading...", ["A", "B", "NEI"], None),
        ("The answer is B, not A.", ["A", "B", "NEI"], None),
        ("NOT SUPPORTED; the evidence REFUTED it", ["SUPPORTED", "REFUTED", "NEI"], None),
        ("NOT SUPPORTED; the evidence REFUTED it", ["NOT SUPPORTED", "SUPPORTED", "REFUTED"], None),
        ("Answer: NOT SUPPORTED", ["NOT SUPPORTED", "SUPPORTED", "REFUTED"], "NOT SUPPORTED"),
        ("...A seems likely...</think>\nB", ["A", "B", "NEI"], "B"),
        ("B.", ["A", "B", "NEI"], "B"),
        ("Answer: B", ["A", "B", "NEI"], "B"),
        ("UNSUPPORTED", ["SUPPORTED", "REFUTED", "NEI"], None),
    ],
    ids=[
        "ambiguous-leading-b-with-a",
        "ambiguous-b-not-a",
        "ambiguous-not-supported-and-refuted",
        "ambiguous-multi-word-and-refuted",
        "prefixed-multi-word-overlapping-label",
        "closing-only-think-tag",
        "exact-with-trailing-period",
        "single-unique-label-with-prefix",
        "unsupported-does-not-match-supported",
    ],
)
def test_match_allowed_label_ambiguity_and_closing_think(text, allowed, expected):
    assert eval_runner._match_allowed_label(text, allowed, structured=False) == expected


# ---------------------------------------------------------------------------
# P0-9: SimpleQAEvaluation & SimpleQAAnalyzer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("answer", ["1945", "Tokyo", "Gold", "2007", "Jupiter", "Real"])
def test_simpleqa_single_word_exact_matches_score_correct(answer):
    ev = SimpleQAEvaluation()
    score, grade = ev.score(answer, answer)
    assert (score, grade) == (1.0, "correct")


def test_simpleqa_anchored_substring_and_empty_expected_guard():
    ev = SimpleQAEvaluation()
    assert ev.score("not really", "Real") == (0.0, "incorrect")
    assert ev.score("The capital city is Tokyo.", "Tokyo") == (1.0, "correct")
    assert ev.score("The answer is 1945.", "1945") == (1.0, "correct")
    assert ev.score("In 1945, the war ended.", "1945") == (1.0, "correct")
    assert ev.score("any answer here", "") == (0.0, "incorrect")
    assert ev.score("any answer here", "   ") == (0.0, "incorrect")


def test_simpleqa_number_boundaries_and_single_word_non_attempts():
    ev = SimpleQAEvaluation()
    # Commas and decimals inside numbers must NOT act as word boundaries
    assert ev.score("2,000 people", "2") == (0.0, "incorrect")
    assert ev.score("3.5 million", "3") == (0.0, "incorrect")
    assert ev.score("3.5 million", "5") == (0.0, "incorrect")
    assert ev.score("The result is -5", "5") == (0.0, "incorrect")
    # Single-word non-attempts score not_attempted when they don't match expected
    assert ev.score("Unknown", "1945") == (0.0, "not_attempted")
    assert ev.score("N/A", "Tokyo") == (0.0, "not_attempted")
    assert ev.score("None", "1945") == (0.0, "not_attempted")
    # Exact matches still win over single-word non-attempt checks
    assert ev.score("None", "None") == (1.0, "correct")
    assert ev.score("1945", "1945") == (1.0, "correct")


def test_simpleqa_normalize_numbers_respects_word_boundaries():
    ev = SimpleQAEvaluation()
    assert ev._normalize_numbers("someone often sits on a stone") == "someone often sits on a stone"
    assert ev._normalize_numbers("one plus ten is 1,000") == "1 plus 10 is 1000"


def test_simpleqa_analyzer_handles_none_and_unknown_grades():
    results = [
        {"grade": "correct", "topic": "Science"},
        {"grade": "incorrect", "topic": "Science"},
        {"grade": None, "topic": "Science"},
        {"grade": "unparseable_grade", "topic": "History"},
    ]
    analysis = SimpleQAAnalyzer.analyze_results(results)
    assert analysis["total_questions"] == 4
    assert analysis["unscored_count"] == 2
    assert analysis["grade_distribution"]["correct"] == 1
    assert analysis["grade_distribution"]["incorrect"] == 1
    report = SimpleQAAnalyzer.generate_report(results)
    assert "Unscored: 2" in report
    assert "Science: 50.0% (1/2 correct)" in report


# ---------------------------------------------------------------------------
# P0-9: RAGEvaluator clamps & TEST_MODE synthetic embeddings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rag_evaluator_does_not_distort_llm_scores_with_lexical_clamps(monkeypatch):
    evaluator = rag.RAGEvaluator(embedding_provider=None, embedding_model=None)

    # Concise exact answer rated 5/5 must NOT be clamped down to 0.35
    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: "5")
    _, rel = await evaluator._evaluate_relevance("What is the capital of France?", "Paris", "openai")
    assert rel["score"] == pytest.approx(1.0)

    # Parroted question rated 1/5 must NOT be forced up to 0.75
    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: "1")
    _, rel_bad = await evaluator._evaluate_relevance(
        "What is the capital of France?", "What is the capital of France?", "openai"
    )
    assert rel_bad["score"] == pytest.approx(0.0)

    # Paraphrased grounded response rated 5/5 must NOT be clamped down to 0.55
    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: "5")
    _, faith_good = await evaluator._evaluate_faithfulness(
        "The canine sprinted swiftly.", ["A fast dog ran quickly."], "openai"
    )
    assert faith_good["score"] == pytest.approx(1.0)

    # Contradictory high-overlap response rated 1/5 must NOT be forced up to 0.70
    monkeypatch.setattr(rag, "analyze", lambda *_a, **_kw: "1")
    _, faith_bad = await evaluator._evaluate_faithfulness(
        "Paris is not the capital of France.", ["Paris is the capital of France."], "openai"
    )
    assert faith_bad["score"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_rag_evaluator_does_not_fake_embeddings_in_test_mode(monkeypatch):
    monkeypatch.setenv("TEST_MODE", "true")
    evaluator = rag.RAGEvaluator(
        embedding_provider="openai",
        embedding_model="text-embedding-3-small",
        api_key="sk-test-fake",
    )
    evaluator._embedding_available = True

    async def _fail_embed(*_args, **_kwargs):
        raise RuntimeError("embedding backend down")

    monkeypatch.setattr(evaluator, "_embed_pair", _fail_embed)
    monkeypatch.setattr(rag, "_run_bounded_rag_analyze", AsyncMock(return_value="4"))

    _, result = await evaluator._evaluate_answer_similarity(
        "Machine learning is a branch of AI.",
        "AI includes machine learning techniques.",
        api_name="openai",
    )
    assert result["method"] == "llm"
    assert result["method"] != "embeddings"


# ---------------------------------------------------------------------------
# P0-9: rag_answer_quality_execution pairwise token F1
# ---------------------------------------------------------------------------


def test_rag_answer_quality_pairwise_uses_token_f1():
    one_word = raq_exec._build_pairwise_artifact(
        answer="Paris",
        reference_answer="Paris is the capital of France and has over two million residents",
        expected_behavior="answer",
    )
    assert one_word is not None
    assert one_word["score"] < 0.5
    assert one_word["winner"] == "reference"

    exact = raq_exec._build_pairwise_artifact(
        answer="Paris is the capital of France",
        reference_answer="Paris is the capital of France",
        expected_behavior="answer",
    )
    assert exact is not None
    assert exact["score"] == pytest.approx(1.0)
    assert exact["winner"] == "answer"


# ---------------------------------------------------------------------------
# P0-9: unified_evaluation_service.evaluate_qa3 max_tokens forwarding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_evaluation_service_qa3_forwards_max_tokens(monkeypatch, tmp_path):
    import inspect

    import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as sgl

    sig = inspect.signature(UnifiedEvaluationService.evaluate_qa3)
    assert sig.parameters["max_tokens"].default >= 64

    captured: list[dict] = []

    def _fake_analyze(*args, **kwargs):
        captured.append({"args": args, "kwargs": kwargs})
        return "SUPPORTED"

    monkeypatch.setattr(sgl, "analyze", _fake_analyze)
    svc = UnifiedEvaluationService(db_path=str(tmp_path / "eval.db"), enable_webhooks=False)
    res = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Is water wet?", "label": "SUPPORTED"}],
        generate_predictions=True,
        max_tokens=320,
    )
    assert res["results"]["accuracy"] == pytest.approx(1.0)
    assert len(captured) == 1
    assert captured[0]["kwargs"].get("max_tokens") == 320
    assert captured[0]["kwargs"].get("raise_on_error") is True
    assert captured[0]["kwargs"].get("input_is_literal_text") is True


@pytest.mark.asyncio
async def test_unified_evaluation_service_qa3_rejects_unsupported_substring_and_errors(monkeypatch, tmp_path):
    import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as sgl

    svc = UnifiedEvaluationService(db_path=str(tmp_path / "eval_qa3.db"), enable_webhooks=False)

    # 1. "UNSUPPORTED" must NOT match "SUPPORTED" and must NOT default to "NEI"
    monkeypatch.setattr(sgl, "analyze", lambda *_a, **_kw: "UNSUPPORTED")
    res_unsupported = await svc.evaluate_qa3(
        items=[
            {"id": "1", "question": "Claim 1", "label": "SUPPORTED"},
            {"id": "2", "question": "Claim 2", "label": "NEI"},
        ],
        generate_predictions=True,
    )
    rows = res_unsupported["results"]["results"]
    assert rows[0]["pred"] is None
    assert rows[1]["pred"] is None
    assert res_unsupported["results"]["accuracy"] == pytest.approx(0.0)

    # 2. Provider errors, empty replies, and unclosed <think> must go to error branch (NOT scored as NEI)
    def _fail_analyze(*_a, **_kw):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(sgl, "analyze", _fail_analyze)
    res_err = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Claim", "label": "NEI"}],
        generate_predictions=True,
    )
    assert "error" in res_err["results"]["results"][0]
    assert "pred" not in res_err["results"]["results"][0]
    assert res_err["results"]["accuracy"] == pytest.approx(0.0)

    monkeypatch.setattr(sgl, "analyze", lambda *_a, **_kw: "   ")
    res_empty = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Claim", "label": "NEI"}],
        generate_predictions=True,
    )
    assert res_empty["results"]["results"][0]["error"] == "empty_response"
    assert "pred" not in res_empty["results"]["results"][0]
    assert res_empty["results"]["accuracy"] == pytest.approx(0.0)

    monkeypatch.setattr(sgl, "analyze", lambda *_a, **_kw: "<think>still reasoning...")
    res_unclosed = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Claim", "label": "NEI"}],
        generate_predictions=True,
    )
    assert res_unclosed["results"]["results"][0]["error"] == "unclosed_think"
    assert "pred" not in res_unclosed["results"]["results"][0]

    # 3. SummaryProviderError and "Error: ..." truncation strings must go to error branch (never matched as label "A")
    def _raise_summary_err(*_a, **_kw):
        raise sgl.SummaryProviderError("truncated", code="truncated")

    monkeypatch.setattr(sgl, "analyze", _raise_summary_err)
    res_sgl_err = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Q", "label": "A"}],
        allowed_labels=["A", "B", "C"],
        generate_predictions=True,
    )
    assert "error" in res_sgl_err["results"]["results"][0]
    assert "pred" not in res_sgl_err["results"]["results"][0]

    monkeypatch.setattr(
        sgl,
        "analyze",
        lambda *_a, **_kw: "Error: Provider analysis was truncated before completion. Try a shorter source or a higher output limit.",
    )
    res_trunc_str = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Q", "label": "A"}],
        allowed_labels=["A", "B", "C"],
        generate_predictions=True,
    )
    assert "error" in res_trunc_str["results"]["results"][0]
    assert "pred" not in res_trunc_str["results"]["results"][0]

    # 4. Closing-only </think> strips reasoning cleanly
    monkeypatch.setattr(sgl, "analyze", lambda *_a, **_kw: "...could be REFUTED...</think>\nSUPPORTED")
    res_think = await svc.evaluate_qa3(
        items=[{"id": "1", "question": "Claim", "label": "SUPPORTED"}],
        generate_predictions=True,
    )
    assert res_think["results"]["results"][0]["pred"] == "SUPPORTED"
    assert res_think["results"]["accuracy"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# P0-9: qa_benchmark_helper ungraded llm_judge returns score=None
# ---------------------------------------------------------------------------


def test_qa_benchmark_helper_llm_judge_ungraded_score_is_none():
    qa = QAEvaluation(scoring_method="llm_judge")
    res = qa.score("What is 2+2?", "4", "4")
    assert res["score"] is None
    assert "judge_prompt" in res
