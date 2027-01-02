"""
Benchmark API endpoints for the evaluation system.

Provides endpoints for running and managing benchmarks.
"""

import asyncio
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger
from pydantic import BaseModel, Field

import tldw_Server_API.app.core.Evaluations.benchmark_loaders as _benchmark_loaders
import tldw_Server_API.app.core.Evaluations.benchmark_registry as _benchmark_registry
import tldw_Server_API.app.core.Evaluations.evaluation_manager as _evaluation_manager
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import enforce_llm_quota_on_own_key
from tldw_Server_API.app.api.v1.endpoints.evaluations.evaluations_auth import (
    get_eval_request_user,
    get_evaluation_identity,
    require_eval_permissions,
)
from tldw_Server_API.app.core.AuthNZ.permissions import EVALS_MANAGE, EVALS_READ
from tldw_Server_API.app.core.exceptions import ChatConfigurationError
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
from tldw_Server_API.app.core.LLM_Calls.provider_results import (
    ADMIN_REFUSAL_STATUS,
    PROVIDER_STREAM_ERROR_MESSAGES,
)

# Create router
router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])


# Request/Response schemas
class BenchmarkListResponse(BaseModel):
    """Response for benchmark list."""
    benchmarks: list[dict[str, Any]] = Field(..., description="List of available benchmarks")
    total: int = Field(..., description="Total number of benchmarks")


class BenchmarkInfoResponse(BaseModel):
    """Response for benchmark information."""
    name: str = Field(..., description="Benchmark name")
    description: str = Field(..., description="Benchmark description")
    evaluation_type: str = Field(..., description="Type of evaluation")
    dataset_source: str = Field(..., description="Dataset source")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class BenchmarkRunRequest(BaseModel):
    """Request to run a benchmark."""
    limit: Optional[int] = Field(None, ge=1, description="Limit number of samples")
    api_name: str = Field("openai", description="API to use for evaluation")
    api_key: Optional[str] = Field(None, description="API key if not in config")
    parallel: int = Field(4, ge=1, le=16, description="Number of parallel workers")
    save_results: bool = Field(True, description="Save results to database")
    filter_categories: Optional[list[str]] = Field(None, description="Filter by categories")


class BenchmarkRunResponse(BaseModel):
    """Response from benchmark run."""
    benchmark: str = Field(..., description="Benchmark name")
    total_samples: int = Field(..., description="Total samples evaluated")
    results_summary: dict[str, Any] = Field(..., description="Summary of results")
    evaluation_id: Optional[str] = Field(None, description="Evaluation ID if saved")


class BenchmarkSampleResponse(BaseModel):
    """Response with benchmark samples."""
    benchmark: str = Field(..., description="Benchmark name")
    samples: list[dict[str, Any]] = Field(..., description="Sample questions/items")
    total_available: int | None = Field(..., description="Exact count when the entire dataset fits on this page")
    has_more: bool = Field(..., description="More samples follow the returned page")


@router.get(
    "/list",
    response_model=BenchmarkListResponse,
    dependencies=[Depends(require_eval_permissions(EVALS_READ))],
)
async def list_benchmarks():
    """
    List all available benchmarks.

    Returns information about registered benchmarks including
    their types, descriptions, and metadata.
    """
    try:
        registry = _benchmark_registry.get_registry()
        benchmark_names = registry.list_benchmarks()

        benchmarks = []
        for name in benchmark_names:
            info = registry.get_benchmark_info(name)
            if info:
                benchmarks.append(info)

        return BenchmarkListResponse(
            benchmarks=benchmarks,
            total=len(benchmarks)
        )

    except Exception as e:
        logger.error("Failed to list benchmarks")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list benchmarks"
        ) from e


@router.get(
    "/{benchmark_name}/info",
    response_model=BenchmarkInfoResponse,
    dependencies=[Depends(require_eval_permissions(EVALS_READ))],
)
async def get_benchmark_info(benchmark_name: str):
    """
    Get detailed information about a specific benchmark.

    Args:
        benchmark_name: Name of the benchmark

    Returns:
        Detailed benchmark information including configuration and metadata.
    """
    try:
        registry = _benchmark_registry.get_registry()
        config = registry.get(benchmark_name)

        if not config:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Benchmark '{benchmark_name}' not found"
            )

        info = registry.get_benchmark_info(benchmark_name)
        return BenchmarkInfoResponse(**info)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get benchmark info")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get benchmark info"
        ) from e


@router.get(
    "/{benchmark_name}/samples",
    response_model=BenchmarkSampleResponse,
    dependencies=[Depends(require_eval_permissions(EVALS_READ))],
)
async def get_benchmark_samples(
    benchmark_name: str,
    limit: int = Query(5, ge=1, le=100, description="Number of samples to return")
):
    """
    Get sample items from a benchmark dataset.

    Useful for previewing benchmark questions before running full evaluation.

    Args:
        benchmark_name: Name of the benchmark
        limit: Number of samples to return (max 100)

    Returns:
        Sample items from the benchmark dataset.
    """
    try:
        registry = _benchmark_registry.get_registry()
        config = registry.get(benchmark_name)

        if not config:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Benchmark '{benchmark_name}' not found"
            )

        page = await _benchmark_loaders.load_benchmark_dataset_async(benchmark_name, config=config, limit=limit + 1)
        has_more = len(page) > limit
        return BenchmarkSampleResponse(
            benchmark=benchmark_name,
            samples=page[:limit],
            total_available=None if has_more else len(page),
            has_more=has_more,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get benchmark samples")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to get samples"
        ) from e


@router.post(
    "/{benchmark_name}/run",
    response_model=BenchmarkRunResponse,
    dependencies=[Depends(require_eval_permissions(EVALS_MANAGE))],
)
async def run_benchmark(
    benchmark_name: str,
    request: BenchmarkRunRequest,
    current_user: User = Depends(get_eval_request_user),
):
    """
    Run a benchmark evaluation.

    This endpoint loads the benchmark dataset, evaluates each item,
    and returns aggregated results.

    Args:
        benchmark_name: Name of the benchmark to run
        request: Run configuration
        current_user: The authenticated user; the run is stored in their evaluations database

    Returns:
        Summary of benchmark results.
    """
    # Usage quotas (LLM usage accounting spec §4a): checked before any work, as the evaluations route does, and
    # on the user's own key, if any. A raw ``api_key`` counts, so its run names no provider.
    provider = None if request.api_key else canonical_provider_name(request.api_name)
    own_key = await enforce_llm_quota_on_own_key(getattr(current_user, "id", None), provider)
    try:
        identity = get_evaluation_identity(current_user)
        registry = _benchmark_registry.get_registry()
        config = registry.get(benchmark_name)

        if not config:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Benchmark '{benchmark_name}' not found"
            )

        # Create evaluator
        evaluator = registry.create_evaluator(benchmark_name)
        if not evaluator:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail=f"Evaluator not implemented for benchmark type: {config.evaluation_type}"
            )

        dataset = await _benchmark_loaders.load_benchmark_dataset_async(
            benchmark_name, config=config, limit=request.limit, filter_categories=request.filter_categories
        )
        if not dataset:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Failed to load dataset for benchmark '{benchmark_name}'",
            )

        evaluation_manager = _evaluation_manager.EvaluationManager(user_id=identity.user_scope, defer_storage=True)
        # Process items in batches
        results = []
        batch_size = request.parallel

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i+batch_size]

            # Create evaluation tasks
            tasks = []
            for item in batch:
                # Format for evaluation
                eval_data = evaluator.format_for_custom_metric(item)

                # Create evaluation task
                task = evaluation_manager.evaluate_custom_metric(
                    metric_name=eval_data['name'],
                    description=eval_data['description'],
                    evaluation_prompt=eval_data['evaluation_prompt'],
                    input_data=eval_data['input_data'],
                    scoring_criteria=eval_data['scoring_criteria'],
                    require_grade=eval_data.get("require_grade", False),
                    api_name=request.api_name,
                    api_key=request.api_key,
                    provider_credentials=own_key,
                )
                tasks.append(task)

            # Run batch
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results
            for item, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    logger.error("Benchmark item evaluation failed")
                    results.append({
                        "item": item,
                        "score": 0.0,
                        "error": str(result)
                    })
                else:
                    results.append({
                        "item": item,
                        "score": result.get("score", 0.0),
                        "explanation": result.get("explanation", "")
                    })

        # Calculate summary statistics. An item with no score (its model or judge call failed, or the reply held
        # none) is neither successful nor failed: it is unscored, outside every average (owner, 2026-11-10).
        successful_results = [r for r in results if "error" not in r and r["score"] is not None]
        failed = sum("error" in r for r in results)
        scores = [r["score"] for r in successful_results]

        summary = {
            "total_evaluated": len(results),
            "successful": len(successful_results),
            "failed": failed,
            "unscored": len(results) - len(successful_results) - failed,
            "average_score": sum(scores) / len(scores) if scores else 0.0,
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0
        }

        # Add category breakdown if available
        categories = {}
        for r in successful_results:
            cat = r["item"].get("category") or r["item"].get("topic", "unknown")
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(r["score"])

        if categories:
            summary["by_category"] = {
                cat: {
                    "count": len(scores),
                    "average": sum(scores) / len(scores)
                }
                for cat, scores in categories.items()
            }

        # Save results if requested
        eval_id = None
        if request.save_results:
            eval_id = await evaluation_manager.store_evaluation(
                evaluation_type=benchmark_name,
                input_data={"dataset": [r["item"] for r in results[:10]]},  # Sample for storage
                results={
                    "summary": summary,
                    "scores": [r["score"] for r in successful_results]
                },
                metadata={
                    "api_name": request.api_name,
                    "user_id": identity.created_by,
                    "total_samples": len(dataset)
                }
            )

        return BenchmarkRunResponse(
            benchmark=benchmark_name,
            total_samples=len(results),
            results_summary=summary,
            evaluation_id=eval_id
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to run benchmark")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to run benchmark"
        ) from e


class SimpleQAAnswer(BaseModel):
    """Reference and candidate for one SimpleQA judgment."""

    expected_answer: str = Field(min_length=1, pattern=r"\S")
    model_response: str = Field(min_length=1, pattern=r"\S")


class SimpleQAResponse(BaseModel):
    """A completed SimpleQA judgment."""

    question: str
    grade: Literal["correct", "incorrect", "not_attempted"]
    explanation: str


@router.post(
    "/simpleqa/evaluate",
    response_model=SimpleQAResponse,
    dependencies=[Depends(require_eval_permissions(EVALS_MANAGE))],
)
async def evaluate_simpleqa(
    answer: SimpleQAAnswer,
    question: str = Query(..., min_length=1, pattern=r"\S"),
    api_name: str = Query("openai", min_length=1, pattern=r"\S", description="Grading provider"),
    strict_grading: bool = Query(True, description="Use strict grading"),
    current_user: User = Depends(get_eval_request_user),
) -> SimpleQAResponse:
    """Grade one supplied answer against a reference using the selected provider."""
    try:
        from tldw_Server_API.app.core.Evaluations.qa_recipe_runner import QAProviderFailure, grade_simpleqa_response
        from tldw_Server_API.app.core.Evaluations.simpleqa_eval import SimpleQAEvaluation
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="SimpleQA grader unavailable") from exc

    provider = canonical_provider_name(api_name)
    own_key = await enforce_llm_quota_on_own_key(getattr(current_user, "id", None), provider)
    try:
        result = await grade_simpleqa_response(
            SimpleQAEvaluation(grading_model=provider, strict_grading=strict_grading),
            question,
            answer.expected_answer,
            answer.model_response,
            provider_credentials=own_key,
        )
        if result["grade"] is None:
            raise HTTPException(status_code=502, detail="SimpleQA grader returned no grade")
        return SimpleQAResponse(question=question, grade=result["grade"], explanation=result["explanation"])
    except QAProviderFailure as exc:
        cause = exc.__cause__
        if isinstance(cause, ChatConfigurationError) and cause.error_code in ADMIN_REFUSAL_STATUS:
            code = cause.error_code
            raise HTTPException(
                status_code=ADMIN_REFUSAL_STATUS[code],
                detail={"error_code": code, "message": PROVIDER_STREAM_ERROR_MESSAGES[code]},
            ) from exc
        raise HTTPException(status_code=502, detail="SimpleQA grading failed") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("SimpleQA evaluation failed")
        raise HTTPException(status_code=500, detail="Evaluation failed") from exc
