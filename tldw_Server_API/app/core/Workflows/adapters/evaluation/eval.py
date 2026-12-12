"""Evaluation adapters for workflow steps.

This module provides adapters for evaluating LLM outputs, quiz answers,
text readability, and context window sizes.
"""

from __future__ import annotations

import asyncio
import re
import sys
from decimal import Decimal
from typing import Any

from loguru import logger
from pydantic import ValidationError

from tldw_Server_API.app.core.LLM_Calls.tokenizer_resolver import (
    resolve_tiktoken_encoding_or_default,
)
from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Workflows.adapters._common import (
    resolve_context_user_id,
)
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.evaluation._config import (
    ContextWindowCheckConfig,
    EvalReadabilityConfig,
    EvaluationsConfig,
    QuizEvaluateConfig,
    QuizGradingOptions,
)


@registry.register(
    "evaluations",
    category="evaluation",
    description="Run LLM evaluations (geval, rag, response_quality)",
    parallelizable=True,
    tags=["evaluation", "testing"],
    config_model=EvaluationsConfig,
)
async def run_evaluations_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Run LLM evaluations (geval, rag, response_quality) within a workflow step.

    Config:
      - action: Literal["geval", "rag", "response_quality", "get_run", "list_runs"]
      - response: Optional[str] (templated, defaults to last.text) - for geval/rag/response_quality
      - context: Optional[str] (templated) - source text for geval, context for response_quality
      - criteria: Optional[List[str]] - e.g., ["relevance", "coherence", "fluency"]
      - question: Optional[str] (templated) - for rag
      - retrieved_contexts: Optional[List[str]] - from last.documents or explicit
      - reference_answer: Optional[str] (templated) - for rag
      - run_id: Optional[str] - for get_run
      - api_name: Optional[str] - LLM provider for evaluation
      - limit: int = 20 (for list_runs)
    Output:
      - {"score": float, "metrics": {...}, "passed": bool, "details": {...}}
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    user_id = resolve_context_user_id(context)
    if not user_id:
        try:
            user_id = str(DatabasePaths.get_single_user_id())
        except Exception:
            return {"error": "missing_user_id"}
    user_id = str(user_id)

    action = str(config.get("action") or "").strip().lower()
    if not action:
        return {"error": "missing_action"}

    def _render(value: Any) -> Any:
        if isinstance(value, str):
            return apply_template_to_string(value, context) or value
        return value

    # Test mode simulation
    if is_test_mode():
        if action == "geval":
            criteria = config.get("criteria") or config.get("metrics")
            if isinstance(criteria, str):
                criteria = [c.strip() for c in criteria.split(",") if c.strip()]
            elif not isinstance(criteria, list):
                criteria = ["coherence", "relevance", "fluency"]
            simulated_metrics = {c: 0.8 + (hash(c) % 15) / 100 for c in criteria}
            avg_score = sum(simulated_metrics.values()) / len(simulated_metrics) if simulated_metrics else 0.85
            return {
                "evaluation_id": "test-eval-geval",
                "score": round(avg_score, 2),
                "metrics": simulated_metrics,
                "passed": avg_score >= float(config.get("threshold", 0.6)),
                "evaluation_time": 0.5,
                "simulated": True,
            }
        if action == "rag":
            return {
                "evaluation_id": "test-eval-rag",
                "score": 0.82,
                "metrics": {"faithfulness": 0.85, "answer_relevance": 0.80, "context_relevance": 0.81},
                "passed": True,
                "evaluation_time": 0.6,
                "simulated": True,
            }
        if action == "response_quality":
            return {
                "evaluation_id": "test-eval-quality",
                "score": 0.88,
                "metrics": {"clarity": 0.9, "completeness": 0.85, "accuracy": 0.89},
                "passed": True,
                "evaluation_time": 0.4,
                "simulated": True,
            }
        if action == "get_run":
            return {
                "run": {"id": config.get("run_id"), "status": "completed", "score": 0.85},
                "simulated": True,
            }
        if action == "list_runs":
            return {"runs": [], "has_more": False, "simulated": True}
        return {"error": f"unknown_action:{action}", "simulated": True}

    try:
        from tldw_Server_API.app.core.Evaluations.unified_evaluation_service import UnifiedEvaluationService

        service = UnifiedEvaluationService(enable_webhooks=False)
        await service.initialize()

        api_name = _render(config.get("api_name") or config.get("api_provider") or "openai")

        if action == "geval":
            response = config.get("response") or config.get("summary")
            if response is not None:
                response = _render(response)
            else:
                last = context.get("last") or {}
                if isinstance(last, dict):
                    response = last.get("text") or last.get("content") or last.get("summary") or ""
                else:
                    response = ""

            source_text = config.get("context") or config.get("source_text")
            source_text = _render(source_text) if source_text is not None else ""

            if not response:
                return {"error": "missing_response_for_geval"}

            criteria = config.get("criteria") or config.get("metrics")
            if isinstance(criteria, str):
                criteria = [c.strip() for c in criteria.split(",") if c.strip()]
            elif not isinstance(criteria, list):
                criteria = None

            result = await service.evaluate_geval(
                source_text=source_text,
                summary=response,
                metrics=criteria,
                api_name=api_name,
                user_id=user_id,
            )

            results = result.get("results") or {}
            avg_score = results.get("average_score", 0.0)
            return {
                "evaluation_id": result.get("evaluation_id"),
                "score": avg_score,
                "metrics": results.get("scores") or results,
                "passed": avg_score >= float(config.get("threshold", 0.6)),
                "evaluation_time": result.get("evaluation_time"),
                "details": results,
            }

        if action == "rag":
            question = config.get("question") or config.get("query")
            question = _render(question) if question is not None else ""

            response = config.get("response")
            if response is not None:
                response = _render(response)
            else:
                last = context.get("last") or {}
                response = last.get("text") or last.get("content") or "" if isinstance(last, dict) else ""

            retrieved_contexts = config.get("retrieved_contexts") or config.get("contexts")
            if retrieved_contexts is None:
                last = context.get("last") or {}
                if isinstance(last, dict):
                    docs = last.get("documents") or last.get("results") or []
                    if isinstance(docs, list):
                        retrieved_contexts = []
                        for d in docs:
                            if isinstance(d, dict):
                                txt = d.get("content") or d.get("text") or d.get("snippet") or ""
                                if txt:
                                    retrieved_contexts.append(txt)
                            elif isinstance(d, str):
                                retrieved_contexts.append(d)
            if not isinstance(retrieved_contexts, list):
                retrieved_contexts = []

            reference_answer = config.get("reference_answer") or config.get("ground_truth")
            if reference_answer is not None:
                reference_answer = _render(reference_answer)

            if not question or not response:
                return {"error": "missing_question_or_response_for_rag"}

            result = await service.evaluate_rag(
                query=question,
                contexts=retrieved_contexts,
                response=response,
                ground_truth=reference_answer,
                api_name=api_name,
                user_id=user_id,
            )

            results = result.get("results") or {}
            overall_score = results.get("overall_score")
            return {
                "evaluation_id": result.get("evaluation_id"),
                "score": overall_score,
                "metrics": results.get("metrics", {}),
                "passed": overall_score is not None and overall_score >= float(config.get("threshold", 0.6)),
                "evaluation_time": result.get("evaluation_time"),
                "details": results,
            }

        if action == "response_quality":
            prompt = config.get("prompt") or config.get("question")
            prompt = _render(prompt) if prompt is not None else ""

            response = config.get("response")
            if response is not None:
                response = _render(response)
            else:
                last = context.get("last") or {}
                response = last.get("text") or last.get("content") or "" if isinstance(last, dict) else ""

            if not response:
                return {"error": "missing_response_for_quality_eval"}

            expected_format = config.get("expected_format")
            custom_criteria = config.get("custom_criteria")

            result = await service.evaluate_response_quality(
                prompt=prompt,
                response=response,
                expected_format=expected_format,
                custom_criteria=custom_criteria,
                api_name=api_name,
                user_id=user_id,
            )

            results = result.get("results") or {}
            overall_score = results.get("overall_score", results.get("score", 0.0))
            return {
                "evaluation_id": result.get("evaluation_id"),
                "score": overall_score,
                "metrics": results.get("metrics") or results,
                "passed": overall_score >= float(config.get("threshold", 0.6)),
                "evaluation_time": result.get("evaluation_time"),
                "details": results,
            }

        if action == "get_run":
            run_id = config.get("run_id")
            if not run_id:
                return {"error": "missing_run_id"}
            run = await service.get_run(str(run_id))
            if run is None:
                return {"error": "run_not_found", "run_id": run_id}
            return {"run": run}

        if action == "list_runs":
            limit = int(config.get("limit") or 20)
            eval_id = config.get("eval_id")
            status = config.get("status")
            runs, has_more = await service.list_runs(
                eval_id=eval_id,
                status=status,
                limit=limit,
            )
            return {"runs": runs, "has_more": has_more}

        return {"error": f"unknown_action:{action}"}

    except LLMQuotaExceededError:
        raise
    except Exception:
        logger.error("Evaluations adapter error")
        return {"error": "evaluations_error"}


def _missing_quiz_answer(value: Any) -> bool:
    """Treat empty answer keys and submissions as missing while preserving zero and false."""
    return value is None or (isinstance(value, str) and not value.strip()) or value == [] or value == {}


def _equal_quiz_values(expected: Any, actual: Any) -> bool:
    """Keep boolean choices distinct from numeric indices in JSON answers."""
    return isinstance(expected, bool) == isinstance(actual, bool) and expected == actual


def _quiz_answer_credit(question_type: str, key: Any, answer: Any, partial: bool) -> float:
    """Give proportional or exact credit for distinct choices and matching pairs."""
    if question_type == "multi_select" and isinstance(key, list) and isinstance(answer, list):
        try:
            expected = {(isinstance(value, bool), value) for value in key}
            submitted = {(isinstance(value, bool), value) for value in answer}
        except TypeError:
            return 0
        matches = sum(not _missing_quiz_answer(value) for _, value in expected & submitted)
        total = len(expected | submitted)
        return matches / total if partial else int(matches == total)
    if question_type == "matching" and isinstance(key, dict) and isinstance(answer, dict):
        matches = sum(
            not _missing_quiz_answer(key[k]) and _equal_quiz_values(key[k], answer[k])
            for k in key.keys() & answer.keys()
        )
        total = len(key.keys() | answer.keys())
        return matches / total if partial else int(matches == total)
    if question_type in ("multi_select", "matching") and (
        isinstance(key, (list, dict)) or isinstance(answer, (list, dict))
    ):
        return 0
    if question_type == "multiple_choice":
        return int(_equal_quiz_values(key, answer))
    return int(str(key).strip().lower() == str(answer).strip().lower())


@registry.register(
    "quiz_evaluate",
    category="evaluation",
    description="Evaluate quiz answers and provide feedback",
    parallelizable=True,
    tags=["evaluation", "education"],
    config_model=QuizEvaluateConfig,
)
async def run_quiz_evaluate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Evaluate quiz answers and provide feedback."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    questions = config.get("questions")
    if not questions:
        prev = context.get("prev") or context.get("last") or {}
        questions = prev.get("questions") if isinstance(prev, dict) else []

    if not isinstance(questions, list) or not questions:
        return {"error": "missing_questions", "score": 0, "results": []}

    try:
        options = QuizGradingOptions.model_validate(config)
    except ValidationError:
        return {"error": "invalid_quiz_config", "score": 0, "results": []}
    if isinstance(options.user_answers, str):
        return {"error": "invalid_quiz_config", "score": 0, "results": []}

    by_id, by_position = {}, {}
    for position, entry in enumerate(options.user_answers):
        if isinstance(entry, dict) and "question_id" in entry and "user_answer" in entry:
            if isinstance(entry["question_id"], (int, str)):
                by_id[entry["question_id"]] = entry.get("user_answer")
        else:
            by_position[position] = entry.get("user_answer", entry) if isinstance(entry, dict) else entry

    results, points_earned, points_possible = [], 0, 0
    for i, q in enumerate(questions):
        if not isinstance(q, dict):
            continue
        qid = q.get("id", i)
        correct = q.get("correct_answer")
        user_ans = by_position.get(i)
        if isinstance(qid, (int, str)):
            user_ans = by_id.get(qid, user_ans)
        pts = 1 if options.scoring == "binary" else q.get("points", 1)
        if not isinstance(pts, (int, float)) or not 0 <= pts <= sys.float_info.max:
            return {"error": "invalid_quiz_points", "score": 0, "results": []}
        points_possible += pts
        if points_possible > sys.float_info.max:
            return {"error": "invalid_quiz_points", "score": 0, "results": []}
        credit = 0
        if _missing_quiz_answer(correct):
            explanation = "Missing answer key."
        elif _missing_quiz_answer(user_ans):
            explanation = "Unanswered."
        else:
            credit = _quiz_answer_credit(
                q.get("question_type", "multiple_choice"), correct, user_ans, options.scoring == "partial",
            )
            if credit == 1:
                explanation = "Correct."
            else:
                explanation = "Partially correct." if credit else "Incorrect."
        earned = pts * credit
        points_earned += earned
        result = {"question_id": qid, "is_correct": credit == 1, "points": earned}
        if options.provide_feedback:
            result["feedback"] = explanation
        results.append(result)

    score = (points_earned / points_possible * 100) if points_possible > 0 else 0
    return {
        "score": round(score, 2),
        "points_earned": points_earned,
        "points_possible": points_possible,
        "results": results,
        "passed": score >= options.passing_score,
    }


@registry.register(
    "eval_readability",
    category="evaluation",
    description="Calculate readability scores for text",
    parallelizable=True,
    tags=["evaluation", "readability"],
    config_model=EvalReadabilityConfig,
)
async def run_eval_readability_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Calculate readability scores for text."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text
    text = str(text).strip()
    if not text:
        prev = context.get("prev") or context.get("last") or {}
        text = str(prev.get("text") or prev.get("content") or "").strip() if isinstance(prev, dict) else ""

    if not text:
        return {"error": "missing_text", "scores": {}}

    try:
        options = EvalReadabilityConfig.model_validate({**config, "text": text})
    except ValidationError:
        return {"error": "invalid_readability_config", "scores": {}}

    return await asyncio.to_thread(_readability_report, options)


def _syllables(word: str) -> int:
    """Retain the workflow's local vowel-group estimate for English syllables."""
    word = word.lower()
    if len(word) <= 3:
        return 1
    if word.endswith("e"):
        word = word[:-1]
    return max(1, len(re.findall(r"[aeiouy]+", word)))


def _readability_report(options: EvalReadabilityConfig) -> dict[str, Any]:
    """Preserve both Flesch outputs while scoring only the additional requested metrics."""
    words = options.text.split()
    word_count = len(words)
    sentence_count = sum(bool(s.strip()) for s in re.split(r"[.!?]+", options.text)) or 1
    syllable_count = polysyllables = 0
    for word in words:
        count = _syllables(word)
        syllable_count += count
        polysyllables += count >= 3

    per_sentence = word_count / sentence_count
    per_word = syllable_count / word_count
    ease = 206.835 - 1.015 * per_sentence - 84.6 * per_word
    grade = 0.39 * per_sentence + 11.8 * per_word - 15.59
    scores = {"flesch_reading_ease": ease, "flesch_kincaid_grade": grade}
    report: dict[str, Any] = {
        "grade_level": round(grade, 1),
        "reading_ease": round(ease, 1),
        "word_count": word_count,
        "sentence_count": sentence_count,
    }
    metrics = set(options.metrics)
    if "flesch_kincaid" in metrics:
        scores["flesch_kincaid"] = grade
    if "gunning_fog" in metrics:
        scores["gunning_fog"] = 0.4 * (per_sentence + 100 * polysyllables / word_count)
    if "smog" in metrics:
        scores["smog"] = 1.043 * (30 * polysyllables / sentence_count) ** 0.5 + 3.1291
    if "ari" in metrics:
        characters = sum(c.isalnum() for c in options.text)
        scores["ari"] = 4.71 * characters / word_count + 0.5 * per_sentence - 21.43
    if "coleman_liau" in metrics:
        letters = sum(c.isalpha() for c in options.text)
        scores["coleman_liau"] = 5.88 * letters / word_count - 29.6 * sentence_count / word_count - 15.8
    if "dale_chall" in metrics:
        # The familiar-word vocabulary is supplied by the optional evaluation extra.
        try:
            import textstat

            scores["dale_chall"] = textstat.dale_chall_readability_score(options.text)
        except (ImportError, LookupError, OSError, RuntimeError, ValueError):
            report.update(error="readability_metric_unavailable", unavailable_metrics=["dale_chall"])
    if options.target_grade_level is not None:
        report["target_grade_level"] = options.target_grade_level
        report["meets_target"] = report["grade_level"] <= options.target_grade_level
    report["scores"] = {key: round(value, 2) for key, value in scores.items()}
    return report


def _count_context_tokens(text: str, model: str, encoding_name: str | None) -> tuple[int, str | None]:
    """Prefer the requested encoding and keep the offline four-character estimate."""
    try:
        import tiktoken

        if encoding_name is not None:
            encoding = tiktoken.get_encoding(encoding_name.strip())
        else:
            encoding = resolve_tiktoken_encoding_or_default(model)
        # A workflow document can contain literal special-token strings.
        return len(encoding.encode(text, disallowed_special=())), encoding.name
    except (ImportError, OSError):
        return (max(1, len(text) // 4) if text else 0), None


@registry.register(
    "context_window_check",
    category="evaluation",
    description="Check if content fits in model context window",
    parallelizable=True,
    tags=["evaluation", "utility"],
    config_model=ContextWindowCheckConfig,
)
async def run_context_window_check_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Check if content fits in model context window.

    Config:
      - text: str - Text to check
      - model: str - Model name (default: "gpt-4")
      - max_percentage: float - Maximum prompt share (default: 90)
      - reserve_tokens: int - Optional minimum response headroom
      - encoding: str - Optional tiktoken encoding name
    Output:
      - fits: bool
      - token_count: int
      - context_limit: int
      - available_tokens: int
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text

    if not text:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            text = prev.get("text") or prev.get("content") or ""

    try:
        options = ContextWindowCheckConfig.model_validate(
            {**config, "text": text, "model": str(config.get("model") or "gpt-4").strip()}
        )
    except ValidationError:
        return {"error": "invalid_context_window_config", "fits": False}

    # Model context limits (common models)
    context_limits = {
        "gpt-4": 8192,
        "gpt-4-turbo": 128000,
        "gpt-4o": 128000,
        "gpt-3.5-turbo": 16384,
        "claude-3-opus": 200000,
        "claude-3-sonnet": 200000,
        "claude-3-haiku": 200000,
        "llama-3": 8192,
        "mistral": 32768,
    }
    context_limit = context_limits.get(options.model, 8192)
    # Decimal boundaries such as 16.15% of 128000 must not lose a token to binary rounding.
    percentage_budget = int(context_limit * Decimal(str(options.max_percentage)) / 100)
    available = max(0, min(percentage_budget, context_limit - options.reserve_tokens))
    try:
        token_count, encoding = await asyncio.to_thread(
            _count_context_tokens, options.text, options.model, options.encoding
        )
    except (KeyError, ValueError):
        return {"error": "invalid_encoding", "fits": False}

    return {
        "fits": token_count <= available,
        "token_count": token_count,
        "encoding": encoding,
        "approximate": encoding is None,
        "context_limit": context_limit,
        "available_tokens": available,
        "excess_tokens": max(0, token_count - available),
    }
