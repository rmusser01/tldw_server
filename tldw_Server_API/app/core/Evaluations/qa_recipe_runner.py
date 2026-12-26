"""Evaluate configured question/answer rows with the existing QA scorers and provider adapters."""

import asyncio
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from random import Random
from typing import Any

from tldw_Server_API.app.core.Evaluations.benchmark_recipes import Generation, QARecipe, SimpleQARecipe
from tldw_Server_API.app.core.Evaluations.evaluation_manager import EvaluationManager
from tldw_Server_API.app.core.Evaluations.qa_benchmark_helper import QAEvaluation
from tldw_Server_API.app.core.Evaluations.simpleqa_eval import SimpleQAEvaluation
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    ensure_app_config,
    normalize_provider,
    resolve_provider_model,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call_async
from tldw_Server_API.app.core.LLM_Calls.provider_results import extract_response_content, raise_if_content_filtered
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCallCredentials,
)


def select_questions(rows: Iterable[dict], recipe: QARecipe | SimpleQARecipe, limit: int | None) -> list[dict]:
    """Stream ordered sampling and retain full-dataset semantics for shuffle and stratification."""
    sampling = recipe.sampling
    if isinstance(recipe, QARecipe):
        group = "category"
        allowed_groups = recipe.categories_to_test
        per_group = recipe.sampling.questions_per_category
        if recipe.difficulty_levels:
            rows = (r for r in rows if r.get("difficulty") in recipe.difficulty_levels)
    else:
        group = "topic"
        allowed_groups = recipe.sampling.filter_topics
        per_group = recipe.sampling.questions_per_topic
    if allowed_groups:
        rows = (r for r in rows if r.get(group) in allowed_groups)
    if sampling.random_sample:
        shuffled = list(rows)
        Random(sampling.random_seed).shuffle(shuffled)  # nosec B311 -- reproducible dataset sampling
        rows = shuffled
    limits = [v for v in (sampling.max_questions, limit) if v is not None]
    count = min(limits) if limits else None
    selected = []
    counts: Counter[str | None] = Counter()
    groups: defaultdict[str | None, deque[dict]] = defaultdict(deque)
    for row in rows:
        key = row.get(group)
        if per_group is not None:
            if counts[key] >= per_group:
                continue
            counts[key] += 1
        if sampling.stratified:
            if count is None or len(groups[key]) < count:
                groups[key].append(row)
        else:
            selected.append(row)
            if len(selected) == count:
                break
    pending = deque(groups.values())
    while pending and len(selected) != count:
        group_rows = pending.popleft()
        selected.append(group_rows.popleft())
        if group_rows:
            pending.append(group_rows)
    return selected


class QAProviderFailure(Exception):
    """A provider failed to return usable text for one sample."""


async def _complete(
    prompt: str,
    provider: str,
    key: str | None,
    surface: str,
    generation: Generation,
    system_prompt: str | None = None,
    *,
    provider_credentials: ProviderCallCredentials | None = None,
) -> tuple[str, dict]:
    provider = normalize_provider(provider)
    extra_kwargs: dict[str, Any] = {}
    if provider_credentials is None:
        app_config = ensure_app_config()
    else:
        app_config = provider_credentials.app_config or {}
        extra_kwargs[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = provider_credentials
    model = resolve_provider_model(provider, app_config)
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": prompt})
    try:
        response = await perform_chat_api_call_async(
            api_provider=provider,
            api_key=key,
            model=model,
            messages=messages,
            max_tokens=generation.max_tokens,
            temperature=generation.temperature,
            top_p=generation.top_p,
            stop=generation.stop_sequences or None,
            stream=False,
            app_config=app_config,
            llm_surface=surface,
            **extra_kwargs,
        )
        raise_if_content_filtered(response)
    except (LLMPolicyRefusal, LLMQuotaExceededError):
        raise
    except Exception as exc:  # noqa: BLE001 -- external adapters have provider-specific exception types
        raise QAProviderFailure(f"Provider call failed ({type(exc).__name__})") from exc
    text = extract_response_content(response)
    if not isinstance(text, str) or not text.strip():
        raise QAProviderFailure("provider returned no text")
    if (
        isinstance(response, dict)
        and response.get("choices")
        and response["choices"][0].get("finish_reason") == "length"
    ):
        raise QAProviderFailure("provider returned a truncated answer")
    if isinstance(response, dict):
        model = response.get("model") or model
    return text, {"provider": provider, "model": model}


async def grade_simpleqa_response(
    scorer: SimpleQAEvaluation,
    question: str,
    expected: str,
    answer: str,
    *,
    judge_key: str | None = None,
    temperature: float = 0.0,
    provider_credentials: ProviderCallCredentials | None = None,
) -> dict[str, Any]:
    """Judge a supplied answer once. Leave an unparseable grade unscored."""
    reply, _ = await _complete(
        scorer.grading_prompt(question, expected, answer),
        scorer.grading_model,
        judge_key,
        "internal.eval_judge",
        Generation(temperature=temperature),
        provider_credentials=provider_credentials,
    )
    return scorer.parse_grading_response(reply, require_grade=True)


async def _grade_factuality(
    scorer: SimpleQAEvaluation, recipe: SimpleQARecipe, question: str, expected: str, answer: str, judge_key: str | None
) -> dict:
    if any(
        phrase.strip() and phrase.casefold() in answer.casefold() for phrase in recipe.grading.non_attempt_indicators
    ):
        result = {"grade": "not_attempted", "explanation": "Matched a configured non-attempt phrase."}
    else:
        result = await grade_simpleqa_response(
            scorer,
            question,
            expected,
            answer,
            judge_key=judge_key,
            temperature=recipe.evaluation_params.grading_temperature,
        )
    grade = result["grade"]
    result["score"] = getattr(recipe.grading.scoring, grade) if grade is not None else None
    return result


async def evaluate_questions(
    name: str, rows: list[dict], recipe: QARecipe | SimpleQARecipe, provider: str, api_key: str | None, parallel: int
) -> list[dict]:
    """Generate candidate answers without exposing references, then apply the configured scorer."""
    generation: Generation
    if isinstance(recipe, QARecipe):
        qa_params = recipe.evaluation_params
        scorer = QAEvaluation(**qa_params.model_dump(exclude_none=True))
        generation = recipe.generation_params
        template = recipe.generation_params.prompt_template
        system = recipe.generation_params.system_prompt
        manager = EvaluationManager() if scorer.scoring_method == "llm_judge" else None
        judge = qa_params.judge_model
    else:
        params = recipe.evaluation_params
        simple_scorer = SimpleQAEvaluation(name, params.grading_model, params.strict_grading)
        generation = params.generation_params
        template = params.cot_prompt_template if params.use_cot and params.cot_prompt_template else params.prompt_template
        system = None
        judge = params.grading_model
    judge_key = api_key if normalize_provider(judge) == normalize_provider(provider) else None

    async def evaluate(row: dict) -> dict:
        question, expected = str(row["question"]), str(row["answer"])
        context = {key: row.get(key, "") for key in ("context", "category", "difficulty", "topic")}
        result = {
            key: row[key] for key in ("id", "category", "difficulty", "context", "topic", "metadata") if key in row
        }
        result.update(question=question, expected_answer=expected)
        try:
            answer, metadata = await _complete(
                template.format(question=question, **context), provider, api_key, "evaluations", generation, system
            )
            result["model_answer"] = answer
            if isinstance(recipe, QARecipe):
                if "metadata" in row:
                    metadata["dataset"] = row["metadata"]
                result["metadata"] = metadata
                scored = scorer.score(question, answer, expected, row.get("alternative_answers") or [])
                if manager is not None:
                    rating = await manager.evaluate_custom_metric(
                        name,
                        "QA answer quality",
                        scored.pop("judge_prompt"),
                        {},
                        {},
                        api_name=judge,
                        api_key=judge_key,
                    )
                    scored.update(score=rating["score"], explanation=rating["explanation"])
                elif scorer.scoring_method == "similarity" and qa_params.similarity_threshold is not None:
                    scored["meets_threshold"] = scored["score"] >= qa_params.similarity_threshold
            else:
                scored = await _grade_factuality(simple_scorer, recipe, question, expected, answer, judge_key)
            result.update(scored)
        except QAProviderFailure as exc:
            # A failed call or missing grade is unscored, following the evaluation CLI's existing result contract.
            result.update(score=None, explanation=str(exc))
        except LLMPolicyRefusal as exc:
            detail = getattr(exc, "detail", None) or str(exc) or "Provider call failed (LLMPolicyRefusal)"
            result.update(score=None, explanation=detail)
        return result

    for index, row in enumerate(rows, start=1):
        if any(row.get(key) is None for key in ("question", "answer")):
            raise ValueError(f"dataset row {index} requires mapped question and answer fields")
    results = []
    for start in range(0, len(rows), parallel):
        results.extend(await asyncio.gather(*(evaluate(row) for row in rows[start : start + parallel])))
    return results


def output_rows(results: list[dict[str, Any]], recipe: QARecipe | SimpleQARecipe) -> list[dict]:
    """Project saved rows after the complete, unprojected scores have been summarized."""
    output = recipe.output
    if isinstance(recipe, QARecipe):
        if not recipe.output.save_responses:
            return []
        exclude = set() if recipe.output.include_metadata else {"metadata"}
    else:
        if not recipe.output.save_per_question:
            return []
        exclude = set() if recipe.output.include_explanations else {"explanation"}
    return [
        {
            k: v
            for k, v in row.items()
            if k not in exclude and (output.output_fields is None or k in output.output_fields)
        }
        for row in results
    ]
