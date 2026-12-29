# eval_runner.py - Async evaluation runner for OpenAI-compatible API
"""
Orchestrates evaluation runs asynchronously.

Handles:
- Async task execution
- Progress tracking
- Result aggregation
- Integration with existing evaluation backends
"""

import asyncio
import base64
import inspect
import json
import os
import re
import statistics
import time
from collections.abc import Mapping
from contextlib import suppress
from copy import deepcopy
from datetime import datetime
from http import HTTPStatus
from typing import Any, Callable, Optional
from uuid import uuid4

from fastapi import HTTPException
from loguru import logger

try:
    import httpx
except ImportError:
    httpx = None

try:
    import aiohttp
except ImportError:
    aiohttp = None

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError, ChatConfigurationError
from tldw_Server_API.app.core.Chat.chat_helpers import extract_response_content
from tldw_Server_API.app.core.Chunking import chunk_for_embedding
from tldw_Server_API.app.core.Chunking.utils.proposition_eval import evaluate_propositions_async
from tldw_Server_API.app.core.DB_Management.DB_Manager import (
    create_evaluations_database as _create_evals_db,
)
from tldw_Server_API.app.core.Evaluations.ephemeral_cleanup import delete_ephemeral_collection

# Import existing evaluation modules
from tldw_Server_API.app.core.Evaluations.ms_g_eval import run_geval
from tldw_Server_API.app.core.Evaluations.rag_evaluator import _CANONICAL_METRIC_FOR_ALIAS, RAGEvaluator
from tldw_Server_API.app.core.Evaluations.recipes.dataset_snapshot import build_dataset_content_hash
from tldw_Server_API.app.core.Evaluations.response_quality_evaluator import ResponseQualityEvaluator
from tldw_Server_API.app.core.Evaluations.run_state import (
    can_transition_run_status,
    normalize_run_status,
)
from tldw_Server_API.app.core.Evaluations.scoring import normalize_geval_metric
from tldw_Server_API.app.core.Evaluations.webhook_security import webhook_validator
from tldw_Server_API.app.core.Evaluations.webhook_transport import send_webhook_request
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.adapter_registry import ChatProviderRegistry
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    ensure_app_config,
    normalize_provider,
    resolve_provider_model,
    split_system_message,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call
from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
from tldw_Server_API.app.core.LLM_Calls.provider_results import raise_if_content_filtered
from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import SummaryProviderError
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    is_runtime_issued_provider_call_credentials,
)
from tldw_Server_API.app.core.RAG.rag_custom_metrics import get_custom_metrics
from tldw_Server_API.app.core.RAG.rag_service.hyde import _embed_texts_via_runtime
from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import RagRunConfig, run_rag_pipeline
from tldw_Server_API.app.core.RAG.rag_service.vector_stores import (
    create_from_settings_for_user,
)

_HTTPX_ERROR = getattr(httpx, "HTTPError", None) if httpx is not None else None
_AIOHTTP_ERROR = getattr(aiohttp, "ClientError", None) if aiohttp is not None else None
_OPTIONAL_HTTP_EXCEPTIONS = tuple(
    exc for exc in (_HTTPX_ERROR, _AIOHTTP_ERROR) if exc is not None
)

_EVAL_RUNNER_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    ChatConfigurationError,
) + _OPTIONAL_HTTP_EXCEPTIONS


class _EphemeralIndexEmbeddingError(RuntimeError):
    """The evaluation index could not be embedded: the run fails instead of scoring against the wrong corpus."""


_EPHEMERAL_INDEX_EMBEDDING_FAILED = "embedding_index_failed: The evaluation index could not be built."


_MAX_REFUSAL_REASON_LENGTH = 240  # the stream's bound on the same text


def _http_failure_message(exc: HTTPException) -> str:
    """``<code>: <message>`` for a run that failed on an HTTP error, without the raw detail of an unknown one."""
    from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

    detail = exc.detail
    if isinstance(detail, dict) and detail.get("error_code"):
        return f"{detail['error_code']}: {detail.get('message') or ''}".rstrip()
    if is_embeddings_refusal(exc):  # the runtime's own 400: a reason built from the server's embedding configuration
        return f"provider_request_invalid: {str(detail)[:_MAX_REFUSAL_REASON_LENGTH]}".rstrip()
    try:
        phrase = HTTPStatus(exc.status_code).phrase
    except ValueError:
        phrase = "HTTP error"
    return f"http_{exc.status_code}: {phrase}"


def _call_adapter_text(
    *,
    api_endpoint: str,
    messages_payload: list[dict[str, Any]],
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    system_message: Optional[str] = None,
    response_format: Optional[dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    user: Optional[str] = None,
    app_config: Optional[dict[str, Any]] = None,
    timeout: Optional[float] = None,
    provider_credentials: Any = None,
    **extra_kwargs: Any,
) -> str:
    provider = normalize_provider(api_endpoint)
    if not provider:
        raise ChatConfigurationError(provider=api_endpoint, message="LLM provider is required.")
    if provider_credentials is not None:  # the user's own key, recorded as theirs (TASK-15426)
        if not is_runtime_issued_provider_call_credentials(provider_credentials, provider=provider):
            raise ChatConfigurationError(provider=provider, message="Provider credential context is invalid.")
        api_key, app_config = provider_credentials.api_key, provider_credentials.app_config
        extra_kwargs.update({PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials, "credentials_resolved": True})
        # The gateway reads an own key's model only from its config section; keep DEFAULT_MODEL_<PROVIDER> (R6).
        model = model or resolve_provider_model(provider, ensure_app_config(app_config))
    system_msg = system_message
    cleaned_messages = messages_payload or []
    if not system_msg:
        system_msg, cleaned_messages = split_system_message(cleaned_messages)
    # Evaluated-model generation is moderated as ``evaluations``; R10: no caller-supplied mapping names its surface.
    extra_kwargs.pop("llm_surface", None)
    response = perform_chat_api_call(
        api_provider=provider,
        messages=cleaned_messages,
        system_message=system_msg,
        model=model,
        api_key=api_key,
        temperature=temperature,
        response_format=response_format,
        max_tokens=max_tokens,
        user=user,
        app_config=app_config,
        timeout=timeout,
        **extra_kwargs,
        llm_surface="evaluations",
    )
    raise_if_content_filtered(response)  # a refused answer is a sample error, never a prediction to score
    content = extract_response_content(response)
    # Empty content from a call that succeeded is a non-answer (""), not a label hiding in the response's repr (TASK-15491)
    return content if isinstance(content, str) else ""


_LLM_RUN_TYPES = frozenset({"model_graded", "label_choice", "nli_factcheck"})


def run_llm_provider(
    evaluation: Optional[Mapping[str, Any]], run_config: Optional[Mapping[str, Any]]
) -> tuple[Optional[str], Optional[str]]:
    """The provider and model every LLM call of an evaluation run uses, as the runner resolves them (TASK-15426).

    ``(None, None)`` when the run cannot be placed on one key: no evaluation, a type that makes no LLM
    call, a raw ``api_key`` in the spec or the run config (it counts), or a ``rag_pipeline`` run, whose
    pipeline stages pick their own providers.
    """
    spec = (evaluation or {}).get("eval_spec") or {}
    if (evaluation or {}).get("eval_type") not in _LLM_RUN_TYPES or spec.get("sub_type") == "rag_pipeline":
        return None, None
    api_name, model, api_key = EvaluationRunner._resolve_eval_provider_model_api_key(spec, {"config": run_config})
    return (None, None) if api_key else (canonical_provider_name(api_name), model)


def _is_known_provider(name: str) -> bool:
    return bool(name) and canonical_provider_name(name) in ChatProviderRegistry.DEFAULT_ADAPTERS


def _split_provider_prefix(api_name: str, value: str) -> tuple[str, str]:
    """``("openai", "gpt-4")`` for ``"openai:gpt-4"`` or ``"openai/gpt-4"``; ``(api_name, value)`` when the prefix is no provider."""
    match = re.fullmatch(r"([^:/]+)[:/](.+)", value, re.DOTALL)
    return (normalize_provider(match[1]), match[2]) if match and _is_known_provider(match[1]) else (api_name, value)


class EvaluationRunner:
    """Manages asynchronous evaluation execution"""

    def __init__(self, db_path: str, max_concurrent_evals: int = 10, eval_timeout: int = 60):
        """
        Initialize evaluation runner with concurrency controls.

        Args:
            db_path: Path to evaluations database
            max_concurrent_evals: Maximum number of concurrent evaluations
            eval_timeout: Timeout in seconds for each evaluation
        """
        # Use backend-aware factory so Postgres content backend is honored
        self.db = _create_evals_db(db_path=db_path)
        # Lazy initialization - create evaluators only when needed
        self._rag_evaluator = None
        self._quality_evaluator = None
        self.running_tasks = {}  # Track running evaluations

        # Concurrency control
        self.semaphore = asyncio.Semaphore(max_concurrent_evals)
        self.eval_timeout = eval_timeout

    @staticmethod
    def _resolve_eval_provider_model_api_key(
        eval_spec: dict[str, Any],
        eval_config: dict[str, Any],
    ) -> tuple[str, Optional[str], Optional[str]]:
        """Resolve provider, model override, and api_key for evaluator calls."""
        run_config = eval_config.get("config") if isinstance(eval_config, dict) else None
        if hasattr(run_config, "model_dump"):
            run_config = run_config.model_dump()
        elif hasattr(run_config, "dict"):
            run_config = run_config.dict()
        if not isinstance(run_config, dict):
            run_config = {}

        provider_names = (
            str(source.get(key) or "").strip()
            for source in (eval_spec, run_config)
            for key in ("api_name", "provider")
        )
        named = next((name for name in provider_names if name), "")
        api_name = named or "openai"
        api_key = (
            eval_spec.get("api_key")
            or eval_spec.get("apiKey")
            or run_config.get("api_key")
        )
        model_override = eval_spec.get("model") or run_config.get("model")
        model_from_spec = isinstance(model_override, str) and bool(model_override)

        # evaluator_model names a provider, a model, or "provider:model" / "provider/model". Only a
        # registered provider counts as one, so a model name such as "gpt-4" stays a model (TASK-15492).
        evaluator_model = str(eval_spec.get("evaluator_model") or "").strip()
        if _is_known_provider(evaluator_model):
            api_name = normalize_provider(evaluator_model)
        elif evaluator_model:
            if not named:  # a provider named in api_name/provider keeps "anthropic/claude-3.5-sonnet" a model id
                api_name, evaluator_model = _split_provider_prefix(api_name, evaluator_model)
            model_override = model_override or evaluator_model

        # Allow model strings like "provider:model" or "provider/model" to override provider, unless one is named
        # (a remainder taken from evaluator_model was already split once and is never split again)
        if not named and model_from_spec:
            api_name, model_override = _split_provider_prefix(api_name, model_override)

        return api_name, model_override, api_key

    @staticmethod
    def _normalize_metrics(metrics: Any, default: Optional[list[str]] = None) -> list[str]:
        """Normalize metric configuration to a clean list of metric names."""
        if metrics is None:
            return list(default or [])
        if isinstance(metrics, str):
            metric_name = metrics.strip()
            return [metric_name] if metric_name else []
        if isinstance(metrics, (list, tuple, set)):
            normalized_metrics: list[str] = []
            for metric in metrics:
                if metric is None:
                    continue
                metric_name = str(metric).strip()
                if metric_name:
                    normalized_metrics.append(metric_name)
            return normalized_metrics
        return list(default or [])

    @property
    def rag_evaluator(self) -> RAGEvaluator:
        """Get or create RAG evaluator instance (lazy initialization)."""
        if self._rag_evaluator is None:
            self._rag_evaluator = RAGEvaluator()
        return self._rag_evaluator

    @property
    def quality_evaluator(self) -> ResponseQualityEvaluator:
        """Get or create quality evaluator instance (lazy initialization)."""
        if self._quality_evaluator is None:
            self._quality_evaluator = ResponseQualityEvaluator()
        return self._quality_evaluator

    async def run_evaluation(
        self,
        run_id: str,
        eval_id: str,
        eval_config: dict[str, Any],
        background: bool = True
    ):
        """
        Run an evaluation asynchronously.

        Args:
            run_id: The run ID
            eval_id: The evaluation ID
            eval_config: Configuration including eval_type, samples, etc.
            background: If True, run in background task
        """
        if background:
            # Start background task
            task = asyncio.create_task(self._execute_evaluation(run_id, eval_id, eval_config))
            self.running_tasks[run_id] = task
            return {"status": "started", "run_id": run_id}
        else:
            # Run synchronously (for testing)
            return await self._execute_evaluation(run_id, eval_id, eval_config)

    def _update_active_progress(self, run_id: str, progress: dict[str, Any], **checkpoint: Any) -> None:
        """Stop this worker when another transaction has retired the run."""
        if not self.db.update_run_progress(run_id, progress, **checkpoint):
            raise asyncio.CancelledError("Run retired before progress checkpoint")

    async def _execute_evaluation(
        self,
        run_id: str,
        eval_id: str,
        eval_config: dict[str, Any]
    ):
        """Execute the evaluation"""
        try:
            # Update status to running
            if not self.db.update_run_status(run_id, "running"):
                raise asyncio.CancelledError("Run retired before start")
            start_time = time.time()

            # Get evaluation details
            evaluation = self.db.get_evaluation(eval_id)
            if not evaluation:
                raise ValueError(f"Evaluation {eval_id} not found")

            eval_type = evaluation["eval_type"]
            eval_spec = evaluation["eval_spec"]

            # Get samples
            samples = await self._get_samples(evaluation, eval_config)
            total_samples = len(samples)
            uses_override = bool(eval_config.get("dataset_override"))
            dataset_id = None if uses_override else evaluation.get("dataset_id")
            provenance = {
                "evaluation_id": eval_id,
                "evaluation_type": eval_type,
                "evaluation_content_hash": build_dataset_content_hash({
                    "eval_type": eval_type, "eval_spec": eval_spec,
                }),
                "dataset_id": dataset_id,
                "dataset_source": "override" if uses_override else "dataset" if dataset_id else "inline",
                "dataset_content_hash": build_dataset_content_hash(samples),
            }

            dispatch = eval_config.get("_dispatch")
            if dispatch and not dispatch.pin_inputs(run_id, provenance):
                raise asyncio.CancelledError("Evaluation attempt expired")

            # Initialize progress
            progress = {
                "total_samples": total_samples,
                "completed_samples": 0,
                "failed_samples": 0,
                "current_batch": 0
            }
            if not eval_config.get("_progress"):
                self._update_active_progress(run_id, progress)

            # Special-case: rag_pipeline orchestrates across configs and samples
            sub_type = None
            try:
                sub_type = eval_spec.get("sub_type")
            except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                sub_type = None

            if eval_type == "model_graded" and sub_type == "rag_pipeline":
                # Execute rag_pipeline evaluation end-to-end
                # This branch bypasses per-example processing; retain its former service deadline.
                try:
                    results, usage = await asyncio.wait_for(
                        self._execute_rag_pipeline_run(
                            run_id=run_id,
                            samples=samples,
                            eval_spec=eval_spec,
                            eval_config=eval_config,
                            run_user_id=evaluation.get("created_by"),
                        ),
                        timeout=30.0,
                    )
                except asyncio.TimeoutError as exc:
                    raise TimeoutError("RAG pipeline timed out after 30s") from exc

                # Store results and webhook
                results["provenance"] = provenance
                if not self.db.store_run_results(run_id, results, usage):
                    raise asyncio.CancelledError("Run retired before completion")
                webhook_url = eval_config.get("webhook_url")
                if webhook_url:
                    await self._send_webhook(webhook_url, run_id, eval_id, "completed", results)

                logger.info(f"Evaluation run {run_id} (rag_pipeline) completed in {time.time() - start_time:.2f}s")
                return results

            # Get evaluation function for standard types
            eval_fn = self._get_evaluation_function(eval_type, eval_spec)

            # Process samples in batches
            run_config = eval_config.get("config") if isinstance(eval_config, dict) else None
            if hasattr(run_config, "model_dump"):
                run_config = run_config.model_dump()
            elif hasattr(run_config, "dict"):
                run_config = run_config.dict()
            if not isinstance(run_config, dict):
                run_config = {}

            batch_size = run_config.get("batch_size", 10)
            max_workers = run_config.get("max_workers", 4)
            timeout_seconds = run_config.get("timeout_seconds", self.eval_timeout)
            try:
                batch_size = int(batch_size)
            except (TypeError, ValueError):
                batch_size = 10
            if batch_size < 1:
                batch_size = 1
            try:
                max_workers = int(max_workers)
            except (TypeError, ValueError):
                max_workers = 4
            if max_workers < 1:
                max_workers = 1
            try:
                timeout_seconds = float(timeout_seconds)
            except (TypeError, ValueError):
                timeout_seconds = float(self.eval_timeout)

            sample_results = []

            for i in range(0, total_samples, batch_size):
                batch = samples[i:i + batch_size]
                progress["current_batch"] = i // batch_size + 1

                # Process batch
                batch_results = await self._process_batch(
                    batch,
                    eval_fn,
                    eval_spec,
                    eval_config,
                    max_workers,
                    start_index=i,
                    timeout_seconds=timeout_seconds,
                )

                # Update progress
                for result in batch_results:
                    if result.get("error"):
                        progress["failed_samples"] += 1
                    else:
                        progress["completed_samples"] += 1

                    sample_results.append(result)

                # Never rewind a persisted checkpoint while reconstructing earlier batches.
                previous = eval_config.get("_progress") or {}
                if progress["current_batch"] < previous.get("current_batch", 0):
                    continue
                # A later cancellation must preserve completed batches and their inputs.
                metrics = self._normalize_metrics(eval_spec.get("metrics"), default=[])
                self._update_active_progress(
                    run_id, progress,
                    results={
                        "aggregate": self._calculate_aggregate_results(
                            sample_results, metrics, eval_spec.get("threshold", 0.7)
                        ),
                        "by_metric": self._calculate_metric_stats(sample_results, metrics),
                        "sample_results": sample_results,
                        "failed_samples": [r for r in sample_results if r.get("error")],
                        "provenance": provenance,
                    },
                    usage=self._calculate_usage(sample_results),
                )

                provider_error = next(
                    (row["error"] for row in batch_results if row.get("provider_error")), None
                )
                if provider_error:
                    raise RuntimeError(
                        f"{provider_error}. Check the provider settings and availability before starting a new run."
                    )

            # Calculate aggregate results (include failed samples)
            eval_metrics = self._normalize_metrics(eval_spec.get("metrics"), default=[])
            aggregate = self._calculate_aggregate_results(
                sample_results,
                eval_metrics,
                eval_spec.get("threshold", 0.7)
            )
            if aggregate["mean_score"] is None and eval_fn == self._eval_summarization:
                raise RuntimeError("G-Eval could not score any dataset sample.")

            # Calculate token usage
            usage = self._calculate_usage(sample_results)

            # Prepare final results
            duration = time.time() - start_time
            results = {
                "aggregate": aggregate,
                "by_metric": self._calculate_metric_stats(sample_results, eval_metrics),
                "sample_results": sample_results,
                "failed_samples": [r for r in sample_results if r.get("error")],
                "provenance": provenance,
            }

            # Store results
            if not self.db.store_run_results(run_id, results, usage):
                raise asyncio.CancelledError("Run retired before completion")

            # Send webhook if configured
            webhook_url = eval_config.get("webhook_url")
            if webhook_url:
                await self._send_webhook(webhook_url, run_id, eval_id, "completed", results)

            logger.info(f"Evaluation run {run_id} completed in {duration:.2f}s")
            return results

        except HTTPException as e:
            # An embeddings refusal (or any HTTP error) fails the run with its code instead of leaving it running.
            error_message = _http_failure_message(e)
            logger.error(f"Evaluation run {run_id} failed: {error_message}")
            if not self.db.update_run_status(run_id, "failed", error_message=error_message):
                raise asyncio.CancelledError("Run retired before failure") from e

            webhook_url = eval_config.get("webhook_url")
            if webhook_url:
                await self._send_webhook(webhook_url, run_id, eval_id, "failed", {"error": error_message})

            raise
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Evaluation run {run_id} failed: {e}")
            if not self.db.update_run_status(run_id, "failed", error_message=str(e)):
                raise asyncio.CancelledError("Run retired before failure") from e

            # Send failure webhook
            webhook_url = eval_config.get("webhook_url")
            if webhook_url:
                await self._send_webhook(webhook_url, run_id, eval_id, "failed", {"error": str(e)})

            raise
        finally:
            # Clean up running task
            if self.running_tasks.get(run_id) is asyncio.current_task():
                del self.running_tasks[run_id]

    # ============= RAG Pipeline Orchestration =============

    def _expand_values(self, value):
        """Normalize a value or list of values to a list."""
        if value is None:
            return [None]
        if isinstance(value, list):
            return value
        return [value]

    def _cartesian_product(self, dicts_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Cartesian product of parameter dictionaries.

        Each dict may contain fields that are single values or lists.
        Returns a list of flat dicts for each combination.
        """
        if not dicts_list:
            return [{}]
        from itertools import product
        # Merge multiple dicts into a single dict of key->list-of-values
        merged: dict[str, list[Any]] = {}
        for d in dicts_list:
            for k, v in (d or {}).items():
                vals = self._expand_values(v)
                merged.setdefault(k, [])
                # If multiple sweep blocks set the same key, append and deduplicate later
                merged[k].extend(vals)
        # Deduplicate per key preserving order
        for k, vals in merged.items():
            seen = set()
            deduped = []
            for x in vals:
                key = str(x)
                if key not in seen:
                    seen.add(key)
                    deduped.append(x)
            merged[k] = deduped
        # Build product
        keys = list(merged.keys())
        values_lists = [merged[k] for k in keys]
        combos = []
        for combo in product(*values_lists):
            combos.append(dict(zip(keys, combo)))
        return combos

    def _build_config_grid(self, eval_spec: dict[str, Any]) -> list[dict[str, Any]]:
        """Build configuration combinations from rag_pipeline spec."""
        rp = (eval_spec or {}).get("rag_pipeline", {}) or {}
        chunking = rp.get("chunking") or {}
        retrievers = rp.get("retrievers") or [{}]
        rerankers = rp.get("rerankers") or [{}]
        rag = rp.get("rag") or {}

        # Normalize blocks to list of dicts
        if isinstance(retrievers, dict):
            retrievers = [retrievers]
        if isinstance(rerankers, dict):
            rerankers = [rerankers]

        # Expand each block
        chunking_combos = self._cartesian_product([chunking]) if chunking else [{}]
        retriever_combos = []
        for r in retrievers:
            retriever_combos.extend(self._cartesian_product([r]))
        reranker_combos = []
        for rr in rerankers:
            reranker_combos.extend(self._cartesian_product([rr]))
        rag_combos = self._cartesian_product([rag]) if rag else [{}]

        # Cartesian across blocks
        from itertools import product
        grid = []
        for ck, rt, rr, rg in product(chunking_combos, retriever_combos, reranker_combos, rag_combos):
            cfg = {
                "chunking": ck,
                "retriever": rt,
                "reranker": rr,
                "rag": rg,
            }
            grid.append(cfg)

        # Apply search strategy/max_trials
        strategy = rp.get("search_strategy", "grid")
        max_trials = rp.get("max_trials")
        if max_trials and len(grid) > max_trials:
            if strategy == "random":
                import random
                # Deterministic sampling keeps experimental comparisons reproducible.
                random.seed(42)  # nosec B311
                grid = random.sample(grid, max_trials)  # nosec B311
            else:
                grid = grid[:max_trials]
        return grid

    @staticmethod
    def _rag_custom_metrics(rp: dict[str, Any]) -> tuple[bool, Any, float]:
        # Metrics helpers (lazy-load only if enabled)
        enable_custom_metrics = True
        try:
            enable_custom_metrics = bool(rp.get("custom_metrics", True))
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
            enable_custom_metrics = True

        custom_metrics = None
        if enable_custom_metrics:
            try:
                custom_metrics = get_custom_metrics()
            except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Custom metrics initialization skipped: {e}")
                custom_metrics = None

        # Resolve custom metrics timeout (seconds)
        metrics_timeout: float = 2.0
        try:
            if rp.get("custom_metrics_timeout_seconds") is not None:
                metrics_timeout = float(rp.get("custom_metrics_timeout_seconds"))
            else:
                env_val = os.getenv("TLDW_CUSTOM_METRICS_TIMEOUT_SECONDS")
                if env_val:
                    metrics_timeout = float(env_val)
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
            metrics_timeout = 2.0
        return enable_custom_metrics, custom_metrics, metrics_timeout

    @staticmethod
    def _rag_pipeline_options(
        cfg: dict[str, Any], rp: dict[str, Any], resolved_user_id: str,
    ) -> dict[str, Any]:
        """Build scoped retrieval and generation options for one grid entry."""
        rt = cfg.get("retriever", {}) or {}
        rr = cfg.get("reranker", {}) or {}
        rg = cfg.get("rag", {}) or {}

        # Map to unified_rag_pipeline args
        upr_args_common = {
            # Retrieval
            "search_mode": rt.get("search_mode") or "hybrid",
            "hybrid_alpha": rt.get("hybrid_alpha") if rt.get("hybrid_alpha") is not None else 0.7,
            "top_k": rt.get("top_k") or 10,
            "min_score": rt.get("min_score") or 0.0,
            "keyword_filter": rt.get("keyword_filter"),
            # Reranking
            "enable_reranking": True,
            "reranking_strategy": rr.get("strategy") or "flashrank",
            "rerank_top_k": rr.get("top_k") or rt.get("top_k") or 10,
            # Generation
            "enable_generation": True,
            "generation_model": (rg.get("model") or [None])[0] if isinstance(rg.get("model"), list) else rg.get("model"),
            "generation_prompt": (rg.get("prompt_template") or [None])[0] if isinstance(rg.get("prompt_template"), list) else rg.get("prompt_template"),
            "max_generation_tokens": (rg.get("max_tokens") or [None])[0] if isinstance(rg.get("max_tokens"), list) else (rg.get("max_tokens") or 500),
            "user_id": resolved_user_id,
        }

        # Additional retrieval knobs (safe pass-through)
        if rt.get("fts_level") in ("media", "chunk"):
            upr_args_common["fts_level"] = rt.get("fts_level")

        # Advanced pass-through from an optional 'advanced' block
        adv = rp.get("advanced") or {}
        if isinstance(adv, dict):
            allowed_adv_keys = {
                # Search/expansion/cache
                "expand_query","expansion_strategies","spell_check","enable_cache","cache_threshold","adaptive_cache",
                # Security/filters
                "enable_security_filter","detect_pii","redact_pii","sensitivity_level","content_filter",
                # Tables/VLM
                "enable_table_processing","table_method","enable_vlm_late_chunking","vlm_backend","vlm_detect_tables_only","vlm_max_pages","vlm_late_chunk_top_k_docs",
                # Context/chunking
                "enable_enhanced_chunking","chunk_type_filter","enable_parent_expansion","parent_context_size","include_parent_document","sibling_window","include_sibling_chunks",
                # Advanced retrieval
                "enable_multi_vector_passages","mv_span_chars","mv_stride","mv_max_spans","mv_flatten_to_spans","enable_numeric_table_boost",
                # Reranking extras
                "reranking_model","rerank_min_relevance_prob","rerank_sentinel_margin",
                # Citations/generation guardrails
                "enable_citations","citation_style","include_page_numbers","enable_chunk_citations","strict_extractive","require_hard_citations","enable_numeric_fidelity","numeric_fidelity_behavior",
                # Generation extras
                "enable_abstention","abstention_behavior","enable_multi_turn_synthesis","synthesis_time_budget_sec","synthesis_draft_tokens","synthesis_refine_tokens",
                # Post-verification/adaptive
                "enable_post_verification","adaptive_max_retries","adaptive_unsupported_threshold","adaptive_max_claims","adaptive_time_budget_sec","low_confidence_behavior","adaptive_advanced_rewrites","adaptive_rerun_on_low_confidence","adaptive_rerun_include_generation","adaptive_rerun_bypass_cache","adaptive_rerun_time_budget_sec","adaptive_rerun_doc_budget",
                # Observability/perf
                "enable_monitoring","enable_observability","trace_id","enable_performance_analysis","timeout_seconds",
                # Namespace and UX
                "index_namespace","highlight_results","highlight_query_terms","track_cost","debug_mode",
                # Claims/factuality
                "enable_claims","claim_extractor","claim_verifier","claims_top_k","claims_conf_threshold","claims_max","nli_model","claims_concurrency",
                # Filtering/date/media type
                "enable_date_filter","date_range","filter_media_types",
            }
            for k, v in adv.items():
                if k in allowed_adv_keys:
                    upr_args_common[k] = v

        return upr_args_common

    async def _execute_rag_pipeline_run(
        self,
        run_id: str,
        samples: list[dict[str, Any]],
        eval_spec: dict[str, Any],
        eval_config: dict[str, Any],
        run_user_id: Optional[str] = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run rag_pipeline across a config grid and dataset, aggregating a leaderboard.

        Returns (results_dict, usage_dict)
        """
        rp = (eval_spec or {}).get("rag_pipeline", {}) or {}
        rp.get("metrics") or {}
        config_grid = self._build_config_grid(eval_spec)
        eval_provider, eval_model, _ = self._resolve_eval_provider_model_api_key(eval_spec, eval_config)

        # Progress accounting
        total_work = max(1, len(config_grid) * max(1, len(samples)))
        completed = 0
        failed = 0

        per_config_results = []
        best = None
        leaderboard = []
        built_collections: list[str] = []

        enable_custom_metrics, custom_metrics, metrics_timeout = self._rag_custom_metrics(rp)

        # Resolve the user scope used by vector-store operations.
        resolved_user_id = self._resolve_rag_pipeline_user_id(run_user_id, eval_config)

        # Optional ephemeral indexing base namespace
        base_namespace = rp.get("index_namespace")

        # Initialize progress for total work units
        dispatch = eval_config.get("_dispatch")
        saved: dict[int, dict[str, Any]] = eval_config.get("_items", {})
        if not eval_config.get("_progress"):
            self._update_active_progress(
                run_id,
                {
                    "total_samples": total_work,
                    "completed_samples": 0,
                    "failed_samples": 0,
                },
            )

        weights = rp.get("aggregation_weights") or {"rag_overall": 1.0}
        rag_weight = weights.get("rag_overall", 1.0)

        # Iterate configs; a refusal that fails the run still deletes its collections (cleanup_collections)
        try:
            for idx, cfg in enumerate(config_grid):
                cfg_id = f"cfg_{idx+1:03d}"
                per_sample = []
                # Aggregate accumulators
                agg_scores = []
                agg_latency = []
                scored_samples = 0

                # Unpack blocks
                ck = cfg.get("chunking", {}) or {}
                upr_args_common = self._rag_pipeline_options(cfg, rp, resolved_user_id)

                # Enhanced chunking toggles (note: retrieval-time placeholder in unified pipeline)
                if ck:
                    upr_args_common.update({
                        "enable_enhanced_chunking": True,
                        "include_sibling_chunks": (ck.get("include_siblings") or [False])[0] if isinstance(ck.get("include_siblings"), list) else ck.get("include_siblings") or False,
                    })

                # Ephemeral indexing: build collection if dataset provides corpus and index_namespace is set
                offset = idx * len(samples)
                all_saved = bool(samples) and all(offset + i in saved for i in range(len(samples)))
                if all_saved:
                    chunk_index_stats = None
                    collection_name = next(
                        (
                            saved[offset + i].get("collection_name")
                            for i in range(len(samples))
                            if saved[offset + i].get("collection_name")
                        ),
                        None,
                    )
                else:
                    collection_name, chunk_index_stats = await self._prepare_ephemeral_collection(
                        base_namespace=base_namespace,
                        rp=rp,
                        cfg_id=cfg_id,
                        run_id=run_id,
                        samples=samples,
                        chunking_cfg=ck,
                        resolved_user_id=resolved_user_id,
                        upr_args_common=upr_args_common,
                        built_collections=built_collections,
                    )

                # Evaluate each sample
                for s_idx, sample in enumerate(samples):
                    position = offset + s_idx
                    if position in saved:
                        item = saved[position]
                        record = item["record"]
                        per_sample.append(record)
                        if record.get("overall") is not None:
                            agg_scores.append(record["overall"])
                        if record.get("latency_ms"):
                            agg_latency.append(record["latency_ms"])
                        completed += 1
                        scored_samples += int(item["scored"])
                        failed += int(not item["scored"])
                        continue
                    # Extract query and ground truth
                    inp = sample.get("input") or {}
                    exp = sample.get("expected") or {}
                    query = inp.get("question") or inp.get("query") or inp.get("prompt") or inp.get("text") or str(inp)
                    ground_truth = exp.get("answer") if isinstance(exp, dict) else (exp if isinstance(exp, str) else None)

                    try:
                        # Call unified RAG pipeline
                        upr_result = await run_rag_pipeline(RagRunConfig.from_kwargs(
                            query=query,
                            **upr_args_common
                        ))
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                        logger.error(f"unified_rag_pipeline failed for {cfg_id} sample {s_idx}: {e}")
                        per_sample.append({"sample_index": s_idx, "error": str(e)})
                        if dispatch and not dispatch.save_item(
                            run_id, position, {"record": per_sample[-1], "scored": False}
                        ):
                            raise asyncio.CancelledError("Evaluation attempt expired") from e
                        completed += 1
                        failed += 1
                        self._update_active_progress(
                            run_id,
                            {
                                "completed_samples": completed,
                                "total_samples": total_work,
                                "failed_samples": failed,
                            },
                        )
                        continue

                    # Extract contexts and response from pipeline result
                    documents = []
                    generated_answer = None
                    timings = {}
                    try:
                        if isinstance(upr_result, dict):
                            documents = upr_result.get("documents", [])
                            generated_answer = upr_result.get("generated_answer")
                            timings = upr_result.get("timings", {}) or {}
                        else:
                            # Dataclass UnifiedSearchResult
                            documents = getattr(upr_result, "documents", [])
                            generated_answer = getattr(upr_result, "generated_answer", None)
                            timings = getattr(upr_result, "timings", {}) or {}
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                        pass

                    # Convert documents to string contexts
                    ctx_texts: list[str] = []
                    try:
                        for d in (documents or [])[: upr_args_common.get("top_k", 10)]:
                            # Document may be dataclass with .content or dict
                            content = getattr(d, "content", None)
                            if content is None and isinstance(d, dict):
                                content = d.get("content")
                            if isinstance(content, str):
                                ctx_texts.append(content)
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                        pass

                    # Fallback: ensure we have a response
                    response = generated_answer or ""

                    # Compute RAG evaluation metrics (faithfulness, relevance, answer_similarity)
                    try:
                        rag_metrics = await self.rag_evaluator.evaluate(
                            query=query,
                            contexts=ctx_texts,
                            response=response,
                            ground_truth=ground_truth,
                            metrics=self._normalize_metrics(
                                eval_spec.get("metrics"),
                                default=["relevance", "faithfulness", "answer_similarity"],
                            ),
                            api_name=eval_provider,
                            model=eval_model,
                        )
                        # Extract normalized metric scores
                        scores = {}
                        def _extract_score(value: Any) -> Optional[float]:
                            raw_val = value
                            if isinstance(value, dict):
                                raw_val = value.get("score")
                                if raw_val is None:
                                    raw_val = value.get("raw_score")
                            else:
                                raw_val = getattr(value, "score", value)
                            try:
                                return float(raw_val)
                            except (TypeError, ValueError):
                                return None

                        for mname, mdata in rag_metrics.get("metrics", {}).items():
                            score_val = _extract_score(mdata)
                            if score_val is not None:
                                scores[mname] = score_val
                        overall = rag_metrics.get("overall_score")
                        if overall is not None:
                            overall = float(overall)
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                        logger.error(f"RAG metrics failed for {cfg_id} sample {s_idx}: {e}")
                        scores = {}
                        overall = None

                    # Optional: retrieval diversity/coverage (gated + timeboxed)
                    if enable_custom_metrics and custom_metrics is not None:
                        try:
                            cov = await asyncio.wait_for(
                                custom_metrics.evaluate_retrieval_coverage(query, ctx_texts),
                                timeout=metrics_timeout,
                            )
                        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                            cov = None
                            logger.debug(f"Coverage metric skipped: {e}")
                        try:
                            div = await asyncio.wait_for(
                                custom_metrics.evaluate_retrieval_diversity(ctx_texts),
                                timeout=metrics_timeout,
                            )
                        except HTTPException as e:
                            # A refusal or provider failure from the embeddings runtime: unscored, not a failed run.
                            div = None
                            logger.warning(f"Diversity metric skipped: embeddings answered {e.status_code}")
                        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                            div = None
                            logger.debug(f"Diversity metric skipped: {e}")

                        try:
                            if cov is not None:
                                cov_score = _extract_score(cov)
                                if cov_score is not None:
                                    scores["retrieval_coverage"] = cov_score
                            if div is not None:
                                div_score = _extract_score(div)
                                if div_score is not None:
                                    scores["retrieval_diversity"] = div_score
                        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                            pass

                    # Optional: retrieval nDCG/MRR when relevant IDs provided
                    try:
                        expected_rel = None
                        if isinstance(exp, dict):
                            expected_rel = exp.get("relevant_ids") or exp.get("relevant_doc_ids")
                        if expected_rel and isinstance(expected_rel, list):
                            retrieved_ids = []
                            for d in (documents or []):
                                did = getattr(d, "id", None) if not isinstance(d, dict) else d.get("id")
                                if did is not None:
                                    retrieved_ids.append(str(did))
                            mrr, ndcg = self._compute_mrr_ndcg(retrieved_ids, [str(x) for x in expected_rel])
                            scores["mrr"] = mrr
                            scores["ndcg"] = ndcg
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                        logger.debug(f"MRR/nDCG computation skipped: {e}")

                    # Aggregate per-sample record
                    latency = 0.0
                    with suppress(_EVAL_RUNNER_NONCRITICAL_EXCEPTIONS):
                        latency = float(timings.get("total", 0.0)) * 1000.0
                    rec = {
                        "sample_index": s_idx,
                        "scores": scores,
                        "overall": overall,
                        "latency_ms": latency,
                    }
                    if chunk_index_stats:
                        rec["chunk_index_stats"] = chunk_index_stats
                    per_sample.append(rec)
                    if overall is not None:
                        agg_scores.append(overall)
                    if rag_weight:
                        has_weighted_score = overall is not None
                    else:
                        evidence = {
                            "retrieval_coverage": scores.get("retrieval_coverage"),
                            "retrieval_diversity": scores.get("retrieval_diversity"),
                            "mrr": scores.get("mrr"),
                            "ndcg": scores.get("ndcg"),
                            "chunk_cohesion": (chunk_index_stats or {}).get("cohesion_mean"),
                            "chunk_separation": (chunk_index_stats or {}).get("separation_mean"),
                        }
                        has_weighted_score = any(weights.get(name) and value is not None for name, value in evidence.items())
                    saved_item: dict[str, Any] = {"record": rec, "scored": has_weighted_score}
                    if chunk_index_stats is not None:
                        saved_item["collection_name"] = collection_name
                    if dispatch and not dispatch.save_item(run_id, position, saved_item):
                        raise asyncio.CancelledError("Evaluation attempt expired")
                    if has_weighted_score:
                        scored_samples += 1
                    else:
                        failed += 1
                    if latency:
                        agg_latency.append(latency)

                    completed += 1
                    # Lightweight progress update
                    self._update_active_progress(
                        run_id,
                        {
                            "completed_samples": completed,
                            "total_samples": total_work,
                            "failed_samples": failed,
                        },
                    )

                prior_completed = (eval_config.get("_progress") or {}).get("completed_samples", 0)
                if dispatch and saved and completed >= prior_completed:
                    self._update_active_progress(
                        run_id,
                        {"completed_samples": completed, "total_samples": total_work, "failed_samples": failed},
                    )
                # Aggregate per-config
                mean_overall = statistics.mean(agg_scores) if agg_scores else None
                mean_latency = statistics.mean(agg_latency) if agg_latency else 0.0
                # Compute aggregated retrieval stats across samples if present
                def _mean_score(key: str, _per_sample=per_sample) -> float:
                    vals = []
                    for r in _per_sample:
                        v = r.get("scores", {}).get(key)
                        if isinstance(v, (int, float)):
                            vals.append(float(v))
                    return statistics.mean(vals) if vals else 0.0

                retrieval_cov_mean = _mean_score("retrieval_coverage")
                retrieval_div_mean = _mean_score("retrieval_diversity")
                mrr_mean = _mean_score("mrr")
                ndcg_mean = _mean_score("ndcg")

                # Include chunk stats if available
                chunk_stats = None
                for r in per_sample:
                    if r.get("chunk_index_stats"):
                        chunk_stats = r["chunk_index_stats"]
                        break
                cohesion_mean = (chunk_stats or {}).get("cohesion_mean", 0.0)
                separation_mean = (chunk_stats or {}).get("separation_mean", 0.0)

                # Aggregation weights for leaderboard score
                config_score = (
                    (rag_weight * (mean_overall or 0.0))
                    + (weights.get("retrieval_diversity", 0.0) * retrieval_div_mean)
                    + (weights.get("retrieval_coverage", 0.0) * retrieval_cov_mean)
                    + (weights.get("chunk_cohesion", 0.0) * cohesion_mean)
                    + (weights.get("chunk_separation", 0.0) * separation_mean)
                    + (weights.get("mrr", 0.0) * mrr_mean)
                    + (weights.get("ndcg", 0.0) * ndcg_mean)
                )

                if not scored_samples:
                    config_score = None

                config_summary: dict[str, object] = {
                    "config_id": cfg_id,
                    "config": cfg,
                    "aggregate": {
                        "overall": mean_overall,
                        "latency_ms": mean_latency,
                        "retrieval_coverage": retrieval_cov_mean,
                        "retrieval_diversity": retrieval_div_mean,
                        "mrr": mrr_mean,
                        "ndcg": ndcg_mean,
                        "chunk_cohesion": cohesion_mean,
                        "chunk_separation": separation_mean,
                        "config_score": config_score,
                    },
                    "per_sample": per_sample,
                }
                if chunk_index_stats is not None or (all_saved and collection_name):
                    config_summary["collection_name"] = collection_name
                per_config_results.append(config_summary)
                if config_score is None:
                    continue
                leaderboard.append({
                    "config_id": cfg_id,
                    "overall": mean_overall,
                    "latency_ms": mean_latency,
                    "config_score": config_score,
                    "config": cfg,
                })

                # Track best (by config_score then overall)
                if best is None:
                    best = config_summary
                else:
                    prev_score = best["aggregate"].get("config_score", best["aggregate"].get("overall", 0.0))
                    curr_score = config_summary["aggregate"].get("config_score", mean_overall)
                    if curr_score > prev_score:
                        best = config_summary
        finally:
            if rp.get("cleanup_collections") and built_collections:
                await self._cleanup_ephemeral_collections(
                    built_collections=built_collections,
                    resolved_user_id=resolved_user_id,
                )

        # Sort leaderboard
        leaderboard.sort(key=lambda x: (-x.get("config_score", x.get("overall", 0.0)), x["latency_ms"]))

        # Build final results structure
        results = {
            "leaderboard": leaderboard,
            "by_config": per_config_results,
            "best_config": best,
            "config_count": len(config_grid),
            "sample_count": len(samples),
            "notes": [
                "Chunking sweeps currently apply at retrieval-time only; indexing-time chunking comparison is planned."
            ]
        }

        usage = {
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

        return results, usage

    async def _prepare_ephemeral_collection(
        self,
        *,
        base_namespace: Optional[str],
        rp: dict[str, Any],
        cfg_id: str,
        run_id: str,
        samples: list[dict[str, Any]],
        chunking_cfg: dict[str, Any],
        resolved_user_id: str,
        upr_args_common: dict[str, Any],
        built_collections: list[str],
    ) -> tuple[Optional[str], Any]:
        """Build and register an ephemeral vector collection when index_namespace is set."""
        collection_name = None
        chunk_index_stats = None
        try:
            if base_namespace:
                # Leave room for pgvector's owner prefix, including a UUID owner.
                collection_name = base64.b32encode(uuid4().bytes).decode("ascii")[:22].lower()
                chunk_index_stats = await self._build_ephemeral_index(
                    collection_name=collection_name,
                    samples=samples,
                    chunking_cfg=chunking_cfg,
                    user_id=resolved_user_id,
                )
                upr_args_common["index_namespace"] = collection_name
                built_collections.append(collection_name)
                try:
                    ttl = int(rp.get("ephemeral_ttl_seconds") or 86400)
                    await asyncio.to_thread(
                        self.db.register_ephemeral_collection,
                        collection_name,
                        ttl_seconds=ttl,
                        run_id=run_id,
                        namespace=base_namespace,
                        user_id=resolved_user_id,
                    )
                except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as re:
                    logger.warning(f"Failed to register ephemeral collection {collection_name}: {re}")
        except (HTTPException, _EphemeralIndexEmbeddingError):
            # The build created the collection before embedding, and no TTL row or end-of-run cleanup covers it yet.
            if collection_name is not None:
                await self._cleanup_ephemeral_collections(
                    built_collections=[collection_name],
                    resolved_user_id=resolved_user_id,
                )
            raise
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Ephemeral indexing skipped for {cfg_id}: {e}")
        return collection_name, chunk_index_stats

    async def _cleanup_ephemeral_collections(
        self,
        *,
        built_collections: list[str],
        resolved_user_id: str,
    ) -> None:
        """Delete ephemeral collections built during a run and close the vector adapter."""
        try:
            from tldw_Server_API.app.core.config import settings as app_settings

            adapter = create_from_settings_for_user(app_settings, resolved_user_id)
            try:
                await adapter.initialize()
                for cname in built_collections:
                    try:
                        await delete_ephemeral_collection(self.db, adapter, cname, user_id=resolved_user_id)
                    except Exception as exc:  # noqa: BLE001 - registry entries remain retryable
                        logger.bind(error_type=type(exc).__name__).warning("Failed to delete evaluation collection")
            finally:
                close = getattr(adapter, "close", None)
                if close is not None:
                    maybe_closed = close()
                    if inspect.isawaitable(maybe_closed):
                        await maybe_closed
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"Ephemeral collection cleanup skipped: {e}")

    def _compute_mrr_ndcg(self, retrieved_ids: list[str], relevant_ids: list[str]) -> tuple[float, float]:
        """Compute MRR and nDCG@K for binary relevance.

        Args:
            retrieved_ids: Ranked list of retrieved document IDs
            relevant_ids: Set/list of relevant IDs
        Returns:
            (mrr, ndcg)
        """
        rel_set = set(relevant_ids)
        # MRR
        mrr = 0.0
        for i, rid in enumerate(retrieved_ids, start=1):
            if rid in rel_set:
                mrr = 1.0 / i
                break
        # nDCG
        import math
        gains = [1.0 if rid in rel_set else 0.0 for rid in retrieved_ids]
        dcg = 0.0
        for i, g in enumerate(gains, start=1):
            if g:
                dcg += 1.0 / math.log2(i + 1)
        # Ideal DCG with same number of relevant items
        R = min(len(rel_set), len(retrieved_ids))
        idcg = sum([1.0 / math.log2(i + 1) for i in range(1, R + 1)]) if R > 0 else 0.0
        ndcg = (dcg / idcg) if idcg > 0 else 0.0
        return mrr, ndcg

    async def _build_ephemeral_index(
        self,
        collection_name: str,
        samples: list[dict[str, Any]],
        chunking_cfg: dict[str, Any],
        user_id: str,
    ) -> dict[str, Any]:
        """Build an ephemeral index (collection) for a run-config if dataset provides a corpus.

        Supports dataset samples with input.corpus or input.documents as a list of strings or
        list of objects {id, text}.
        """
        # Gather corpus texts
        corpus: list[dict[str, str]] = []
        for s in samples:
            inp = s.get("input") or {}
            docs = inp.get("corpus") or inp.get("documents") or []
            if not isinstance(docs, list):
                continue
            for _i, d in enumerate(docs):
                if isinstance(d, str):
                    corpus.append({"id": f"doc_{len(corpus)+1}", "text": d})
                elif isinstance(d, dict):
                    tid = str(d.get("id") or f"doc_{len(corpus)+1}")
                    txt = d.get("text") or d.get("content")
                    if isinstance(txt, str) and txt.strip():
                        corpus.append({"id": tid, "text": txt})

        if not corpus:
            raise ValueError("No corpus provided in dataset input (expect input.corpus/documents)")

        # Create adapter
        from tldw_Server_API.app.core.config import settings as app_settings
        adapter = create_from_settings_for_user(app_settings, user_id)
        await adapter.initialize()
        await adapter.create_collection(collection_name)

        # Chunk and embed
        total_chunks = 0
        adj_sims = []
        sep_sims = []
        adj_ngram_jaccard = []
        entropy_vals = []
        type_counts = {"text": 0, "code": 0, "table": 0, "header": 0, "list": 0}
        from sklearn.metrics.pairwise import cosine_similarity

        for doc in corpus:
            chunks = chunk_for_embedding(doc["text"], file_name=doc["id"],
                                         method=(chunking_cfg.get("method") or ["sentences"])[0] if isinstance(chunking_cfg.get("method"), list) else (chunking_cfg.get("method") or "sentences"),
                                         max_size=(chunking_cfg.get("chunk_size") or [512])[0] if isinstance(chunking_cfg.get("chunk_size"), list) else (chunking_cfg.get("chunk_size") or 512),
                                         overlap=(chunking_cfg.get("overlap") or [64])[0] if isinstance(chunking_cfg.get("overlap"), list) else (chunking_cfg.get("overlap") or 64))
            if not chunks:
                continue
            ids = [f"{doc['id']}_ch_{i}" for i in range(len(chunks))]
            texts = [c["text"] for c in chunks]
            docs_text = [c.get("text_for_embedding") or c["text"] for c in chunks]
            metas = []
            for i, c in enumerate(chunks):
                m = c.get("metadata", {}).copy()
                m.update({"media_id": doc["id"], "chunk_index": i})
                metas.append(m)
            # Embeddings, through the runtime: admin policy applies to the index build (TASK-13950.222)
            # A refusal (HTTPException) propagates as itself; any other embedding failure fails the run (I4, R-I3).
            try:
                from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config

                vectors = await _embed_texts_via_runtime(docs_text, get_embedding_config())
            except (*_EVAL_RUNNER_NONCRITICAL_EXCEPTIONS, ImportError) as exc:
                logger.bind(error_type=type(exc).__name__).warning("Evaluation index embedding failed")
                raise _EphemeralIndexEmbeddingError(_EPHEMERAL_INDEX_EMBEDDING_FAILED) from None
            # Convert numpy arrays to lists if needed
            vecs = []
            for v in vectors:
                if hasattr(v, 'tolist'):
                    vecs.append(v.tolist())
                else:
                    vecs.append(v)
            # Upsert
            await adapter.upsert_vectors(collection_name, ids, vecs, texts, metas)

            # Cohesion/separation metrics using embeddings for this doc
            try:
                if len(vecs) >= 2:
                    # Adjacent similarities
                    for i in range(len(vecs) - 1):
                        s = cosine_similarity([vecs[i]], [vecs[i+1]])[0][0]
                        adj_sims.append(float(s))
                        # Adjacent n-gram Jaccard (bigrams)
                        def bigrams(t: str):
                            toks = [w for w in t.lower().split() if w]
                            return set(zip(toks, toks[1:])) if len(toks) > 1 else set()
                        b1 = bigrams(texts[i])
                        b2 = bigrams(texts[i+1])
                        if b1 or b2:
                            j = len(b1 & b2) / max(1, len(b1 | b2))
                            adj_ngram_jaccard.append(float(j))
                if len(vecs) >= 3:
                    # Non-adjacent separation: compare i and i+2
                    for i in range(len(vecs) - 2):
                        s = cosine_similarity([vecs[i]], [vecs[i+2]])[0][0]
                        sep_sims.append(float(s))
            except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                pass

            # Token entropy per chunk
            import math
            for t in texts:
                toks = [w for w in t.lower().split() if w]
                if not toks:
                    continue
                from collections import Counter
                counts = Counter(toks)
                total = sum(counts.values())
                probs = [c/total for c in counts.values()]
                H = -sum(p*math.log(p+1e-12, 2) for p in probs)
                # Normalize by log2(V)
                V = max(1, len(counts))
                Hn = H / math.log2(V+1e-12)
                entropy_vals.append(float(Hn))

            # Heuristic type detection counts
            for t in texts:
                tt = t.strip()
                ctype = "text"
                if "```" in tt or any(sym in tt for sym in ['{', '}', ';']) and tt.count('\n') > 0:
                    ctype = "code"
                elif tt.startswith('#'):
                    ctype = "header"
                elif tt.startswith(('- ', '* ', '1.')):
                    ctype = "list"
                elif tt.count('|') >= 3 and tt.count('\n') >= 1:
                    ctype = "table"
                type_counts[ctype] = type_counts.get(ctype, 0) + 1
            total_chunks += len(vecs)

        # Summarize chunk stats
        import statistics
        # Ratios for types
        type_ratios = {}
        if total_chunks > 0:
            for kind, frequency in type_counts.items():
                type_ratios[kind] = frequency / total_chunks
        chunk_stats = {
            "total_chunks": total_chunks,
            "cohesion_mean": statistics.mean(adj_sims) if adj_sims else 0.0,
            "cohesion_count": len(adj_sims),
            "separation_mean": statistics.mean(sep_sims) if sep_sims else 0.0,
            "separation_count": len(sep_sims),
            "ngram_overlap_mean": statistics.mean(adj_ngram_jaccard) if adj_ngram_jaccard else 0.0,
            "token_entropy_mean": statistics.mean(entropy_vals) if entropy_vals else 0.0,
            "type_ratios": type_ratios,
        }
        return chunk_stats

    @staticmethod
    def _resolve_rag_pipeline_user_id(
        run_user_id: Optional[str],
        eval_config: Optional[dict[str, Any]] = None,
    ) -> str:
        """Resolve a stable user identifier for rag-pipeline vector-store calls."""
        candidates: list[Optional[str]] = [run_user_id]

        if isinstance(eval_config, dict):
            candidates.append(eval_config.get("created_by"))
            candidates.append(eval_config.get("user_id"))
            run_cfg = eval_config.get("config")
            if isinstance(run_cfg, dict):
                candidates.append(run_cfg.get("user_id"))

        for value in candidates:
            if value is None:
                continue
            normalized = str(value).strip()
            if normalized:
                return normalized

        try:
            from tldw_Server_API.app.core.config import settings as app_settings

            fallback = app_settings.get("SINGLE_USER_FIXED_ID", "1")
            return str(fallback)
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
            return "1"

    async def _get_samples(
        self,
        evaluation: dict[str, Any],
        eval_config: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Get samples for evaluation"""
        # Check for dataset override
        override = eval_config.get("dataset_override")
        if override:
            try:
                if hasattr(override, "model_dump"):
                    override = override.model_dump()
                elif hasattr(override, "dict"):
                    override = override.dict()
            except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                pass
            if isinstance(override, dict) and "samples" in override:
                return override["samples"]
            if isinstance(override, list):
                return override
            if isinstance(override, dict):
                return [override]

        # Get from evaluation's dataset
        dataset_id = evaluation.get("dataset_id")
        if dataset_id:
            created_by = eval_config.get("created_by") or evaluation.get("created_by")
            dataset = self.db.get_dataset(dataset_id, created_by=created_by)
            if dataset:
                return dataset["samples"]

        # Check if evaluation has inline dataset
        if evaluation.get("dataset"):
            return evaluation["dataset"]

        raise ValueError("No samples found for evaluation")

    def _get_evaluation_function(
        self,
        eval_type: str,
        eval_spec: dict[str, Any]
    ) -> Callable:
        """Get the appropriate evaluation function"""
        if eval_type == "model_graded":
            sub_type = eval_spec.get("sub_type")
            # Default to summarization if sub_type is None or empty
            if not sub_type:
                sub_type = "summarization"

            if sub_type == "summarization":
                return self._eval_summarization
            elif sub_type == "rag":
                return self._eval_rag
            elif sub_type == "response_quality":
                return self._eval_response_quality
            else:
                raise ValueError(f"Unknown model_graded sub_type: {sub_type}")

        elif eval_type == "exact_match":
            return self._eval_exact_match

        elif eval_type == "includes":
            return self._eval_includes

        elif eval_type == "fuzzy_match":
            return self._eval_fuzzy_match

        elif eval_type == "proposition_extraction":
            return self._eval_propositions

        elif eval_type == "label_choice":
            return self._eval_label_choice

        elif eval_type == "nli_factcheck":
            return self._eval_nli_factcheck

        else:
            raise ValueError(f"Unknown evaluation type: {eval_type}")

    async def _process_batch(
        self,
        batch: list[dict[str, Any]],
        eval_fn: Callable,
        eval_spec: dict[str, Any],
        eval_config: dict[str, Any],
        max_workers: int,
        start_index: int = 0,
        timeout_seconds: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Process a batch of samples with proper concurrency control"""
        sample_snapshots = deepcopy(batch)
        run_timeout = timeout_seconds if timeout_seconds is not None else self.eval_timeout
        try:
            run_timeout = float(run_timeout)
        except (TypeError, ValueError):
            run_timeout = float(self.eval_timeout)
        if run_timeout <= 0:
            run_timeout = float(self.eval_timeout)

        try:
            max_workers = int(max_workers)
        except (TypeError, ValueError):
            max_workers = 1
        if max_workers < 1:
            max_workers = 1

        run_semaphore = asyncio.Semaphore(max_workers)

        async def eval_with_timeout_and_semaphore(sample, sample_id):
            """Evaluate a single sample with timeout and semaphore control"""
            async with self.semaphore, run_semaphore:
                try:
                    # Apply timeout to individual evaluation
                    result = await asyncio.wait_for(
                        eval_fn(
                            sample=sample,
                            eval_spec=eval_spec,
                            config=eval_config,
                            sample_id=sample_id
                        ),
                        timeout=run_timeout
                    )
                    return result
                except asyncio.TimeoutError:
                    logger.error(f"Evaluation timeout for {sample_id}")
                    return {"sample_id": sample_id, "error": f"Timeout after {run_timeout}s"}
                except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
                    logger.error(f"Evaluation failed for {sample_id}: {e}")
                    return {"sample_id": sample_id, "error": str(e)}

        saved: dict[int, dict[str, Any]] = eval_config.get("_items", {})
        dispatch = eval_config.get("_dispatch")

        async def evaluate_once(i: int) -> dict[str, Any]:
            position = start_index + i
            if position in saved:
                return saved[position]
            sample = sample_snapshots[i]
            ds_id = sample.get("id") or sample.get("sample_id")
            sample_id = f"sample_{position:06d}"
            if ds_id:
                sample_id = f"{sample_id}_{ds_id}"
            try:
                result: dict[str, Any] = await eval_with_timeout_and_semaphore(batch[i], sample_id)
            except Exception as exc:  # noqa: BLE001 - preserve per-sample gather failures
                result = {"sample_id": sample_id, "error": str(exc)}
                if isinstance(exc, SummaryProviderError) and exc.code:
                    result["provider_error"] = exc.code
            # Retain what was evaluated even if the evaluator mutates its sample.
            if isinstance(result, dict):
                result["input"] = sample.get("input")
                result["expected"] = sample.get("expected")
                if ds_id and "dataset_sample_id" not in result:
                    result["dataset_sample_id"] = ds_id
                if dispatch and not dispatch.save_item(eval_config["_run_id"], position, result):
                    raise asyncio.CancelledError("Evaluation attempt expired")
            return result

        tasks = [asyncio.create_task(evaluate_once(i)) for i in range(len(batch))]
        try:
            return list(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    # ============= Evaluation Functions =============

    async def _eval_summarization(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate summarization using G-Eval"""
        try:
            # Extract required fields
            source_text = sample["input"].get("source_text", "")
            summary = sample["input"].get("summary", "")

            # Resolve provider, model, and API key (if provided)
            api_name, model_override, api_key = self._resolve_eval_provider_model_api_key(eval_spec, config)

            # Run G-Eval with controlled thread pool usage
            loop = asyncio.get_event_loop()
            from functools import partial
            metrics_list = self._normalize_metrics(
                eval_spec.get("metrics"), default=["fluency", "consistency", "relevance", "coherence"],
            )
            call_geval = partial(
                run_geval,
                transcript=source_text,
                summary=summary,
                api_key=api_key,
                api_name=api_name,
                model=model_override,
                save=False,
                metrics=metrics_list,
                provider_credentials=config.get("provider_credentials"),
            )
            result = await loop.run_in_executor(None, call_geval)

            # Parse results
            scores: dict[str, float] = {}
            if isinstance(result, dict):
                if result.get("status") == "error":
                    return {"sample_id": sample_id, "error": "G-Eval could not score this input."}
                metric_blob = result.get("metrics") or result.get("scores") or {}
                for metric in metrics_list:
                    raw_val = metric_blob.get(metric)
                    if raw_val is None:
                        continue
                    if isinstance(raw_val, dict):
                        structured = raw_val
                        raw_val = structured.get("score")
                        if raw_val is None:
                            raw_val = structured.get("raw_score")
                    try:
                        raw = float(raw_val)
                    except (TypeError, ValueError):
                        continue
                    scores[metric] = normalize_geval_metric(metric, raw)
            else:
                # Legacy string output fallback
                import re
                for metric in metrics_list:
                    pattern = f"{metric}.*?([0-9.]+)"
                    match = re.search(pattern, str(result), re.IGNORECASE)
                    if match:
                        scores[metric] = normalize_geval_metric(metric, float(match.group(1)))

            if not scores:
                return {"sample_id": sample_id, "error": "G-Eval returned no scores."}
            # Calculate pass/fail
            avg_score = statistics.mean(scores.values())
            passed = self._evaluate_passed(scores, avg_score, eval_spec, default_threshold=0.7)

            return {
                "sample_id": sample_id,
                "scores": scores,
                "passed": passed,
                "avg_score": avg_score
            }

        except ChatAPIError:
            return {"sample_id": sample_id, "error": "G-Eval could not score this input."}
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Summarization eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_rag(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate RAG system"""
        try:
            # Extract fields
            query = sample["input"].get("query", "")
            contexts = sample["input"].get("contexts", [])
            response = sample["input"].get("response", "")
            expected = sample.get("expected")
            if isinstance(expected, dict):
                ground_truth = expected.get("answer", "")
            elif isinstance(expected, str):
                ground_truth = expected
            else:
                ground_truth = ""

            # Run RAG evaluation
            api_name, model_override, _ = self._resolve_eval_provider_model_api_key(eval_spec, config)
            handle = config.get("provider_credentials")
            # On the user's own key the similarity is the LLM's too, as on /evaluations/rag (TASK-15426).
            evaluator = self.rag_evaluator if handle is None else RAGEvaluator(
                embedding_provider=None, embedding_model=None, provider_credentials=handle
            )
            result = await evaluator.evaluate(
                query=query,
                contexts=contexts,
                response=response,
                ground_truth=ground_truth,
                metrics=self._normalize_metrics(
                    eval_spec.get("metrics"),
                    default=["relevance", "faithfulness"],
                ),
                api_name=api_name,
                model=model_override,
            )

            # Extract scores
            scores = {}
            for metric_name, metric_data in result.get("metrics", {}).items():
                score_val = metric_data
                if isinstance(metric_data, dict):
                    score_val = metric_data.get("score", metric_data.get("raw_score"))
                else:
                    score_val = getattr(metric_data, "score", metric_data)
                try:
                    scores[metric_name] = float(score_val)
                except (TypeError, ValueError):
                    continue

            # Calculate pass/fail. Alias keys (answer_relevance, ...) mirror their
            # canonical metric; averaging both would count that metric twice.
            scored = [
                value
                for name, value in scores.items()
                if _CANONICAL_METRIC_FOR_ALIAS.get(name) not in scores
            ]
            if not scored:
                return {"sample_id": sample_id, "error": "No RAG metric scores were returned."}
            avg_score = statistics.mean(scored)
            passed = self._evaluate_passed(scores, avg_score, eval_spec, default_threshold=0.7)

            return {
                "sample_id": sample_id,
                "scores": scores,
                "passed": passed,
                "avg_score": avg_score
            }

        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"RAG eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_response_quality(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate response quality"""
        try:
            # Extract fields
            prompt = sample["input"].get("prompt", "")
            response = sample["input"].get("response", "")
            expected_format = sample["input"].get("expected_format")

            # Run quality evaluation
            api_name, model_override, _ = self._resolve_eval_provider_model_api_key(eval_spec, config)
            result = await self.quality_evaluator.evaluate(
                prompt=prompt,
                response=response,
                expected_format=expected_format,
                custom_criteria=eval_spec.get("custom_criteria"),
                api_name=api_name,
                model=model_override,
                provider_credentials=config.get("provider_credentials"),
            )

            # Extract scores
            scores = {}
            for metric_name, metric_data in result.get("metrics", {}).items():
                score_val = metric_data
                if isinstance(metric_data, dict):
                    score_val = metric_data.get("score", metric_data.get("raw_score"))
                else:
                    score_val = getattr(metric_data, "score", metric_data)
                try:
                    scores[metric_name] = float(score_val)
                except (TypeError, ValueError):
                    continue

            overall = result.get("overall_quality")
            if isinstance(overall, (int, float)) and not isinstance(overall, bool):
                scores["overall_quality"] = float(overall)

            # Calculate pass/fail
            if not scores:
                return {"sample_id": sample_id, "error": "No response quality scores were returned."}
            avg_score = scores["overall_quality"] if "overall_quality" in scores else statistics.mean(scores.values())
            passed = self._evaluate_passed(scores, avg_score, eval_spec, default_threshold=0.7)

            return {
                "sample_id": sample_id,
                "scores": scores,
                "passed": passed,
                "avg_score": avg_score,
                "format_compliance": result.get("format_compliance", True),
                "grader": {
                    "provider": api_name, "model": model_override,
                    "model_source": "override" if model_override else "provider_default",
                    "temperature": 0.1,
                },
                "metric_results": {
                    name: {key: data[key] for key in ("score", "raw_score", "rationale", "rubric") if key in data}
                    for name, data in result.get("metrics", {}).items()
                    if isinstance(data, dict)
                },
            }

        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Quality eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_exact_match(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate exact match"""
        try:
            output = sample["input"].get("output", "")
            expected_field = sample.get("expected")
            if isinstance(expected_field, dict):
                expected = (
                    expected_field.get("output")
                    or expected_field.get("answer")
                    or expected_field.get("expected")
                )
            else:
                expected = expected_field
            expected = expected if expected is not None else ""

            # Preserve the historical whitespace normalization in both modes.
            output = str(output).strip()
            expected = str(expected).strip()
            if not eval_spec.get("case_sensitive", False):
                output = output.lower()
                expected = expected.lower()

            passed = output == expected
            score = 1.0 if passed else 0.0

            return {
                "sample_id": sample_id,
                "scores": {"exact_match": score},
                "passed": passed,
                "avg_score": score
            }

        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Exact match eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_includes(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate if output includes expected content"""
        try:
            output = str(sample["input"].get("output", ""))
            expected_field = sample.get("expected")
            if isinstance(expected_field, dict):
                expected_items = expected_field.get("includes")
                if expected_items is None:
                    expected_items = expected_field.get("output") or expected_field.get("answer") or []
            else:
                expected_items = expected_field or []

            if isinstance(expected_items, str) or not isinstance(expected_items, list):
                expected_items = [expected_items]

            case_sensitive = eval_spec.get("case_sensitive", False)
            if not case_sensitive:
                output = output.lower()
            found_count = 0
            for item in expected_items:
                expected = str(item) if case_sensitive else str(item).lower()
                if expected in output:
                    found_count += 1

            score = found_count / len(expected_items) if expected_items else 0
            threshold = self._resolve_metric_threshold(eval_spec, "includes", default=0.7)
            passed = score >= threshold

            return {
                "sample_id": sample_id,
                "scores": {"includes": score},
                "passed": passed,
                "avg_score": score,
                "found": found_count,
                "total": len(expected_items)
            }

        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Includes eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_fuzzy_match(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate fuzzy string matching"""
        try:
            from difflib import SequenceMatcher

            output = str(sample["input"].get("output", ""))
            expected_field = sample.get("expected")
            if isinstance(expected_field, dict):
                expected = (
                    expected_field.get("output")
                    or expected_field.get("answer")
                    or expected_field.get("expected")
                )
            else:
                expected = expected_field
            expected = str(expected or "")

            # Calculate similarity
            similarity = SequenceMatcher(None, output, expected).ratio()
            threshold = self._resolve_metric_threshold(eval_spec, "fuzzy_match", default=0.7)
            passed = similarity >= threshold

            return {
                "sample_id": sample_id,
                "scores": {"fuzzy_match": similarity},
                "passed": passed,
                "avg_score": similarity
            }

        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Fuzzy match eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_propositions(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate proposition extraction using precision/recall/F1 per sample."""
        try:
            extracted = sample.get("input", {}).get("extracted", []) or []
            reference = sample.get("input", {}).get("reference", []) or []
            method = eval_spec.get("method", "semantic")
            threshold = float(eval_spec.get("threshold", 0.7))
            f1_threshold = float(eval_spec.get("threshold_f1", threshold))

            result = await evaluate_propositions_async(extracted, reference, method, threshold)

            scores = {
                "precision": result.precision,
                "recall": result.recall,
                "f1": result.f1,
                "claim_density_per_100_tokens": result.claim_density_per_100_tokens,
                "avg_prop_len_tokens": result.avg_prop_len_tokens,
                "dedup_rate": result.dedup_rate,
            }

            passed = result.f1 >= f1_threshold
            avg_score = result.f1

            return {
                "sample_id": sample_id,
                "scores": scores,
                "passed": passed,
                "avg_score": avg_score,
                "details": result.details,
                "counts": {
                    "matched": result.matched,
                    "total_extracted": result.total_extracted,
                    "total_reference": result.total_reference,
                }
            }
        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Proposition eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_label_choice(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate single-label classification over a fixed set of allowed labels.

        Expected sample structure:
          sample = {
            "input": {
              "question"|"prompt": str,
              "context": Optional[str],
              "allowed_labels"|"choices": Optional[List[str]],
              "prediction": Optional[str]  # if generate_predictions is False
            },
            "expected": {"label": str} or a plain string label
          }

        eval_spec may include: allowed_labels, label_mapping, structured_output, generate_predictions,
        api_name, temperature, prompt_template.
        """
        try:
            # Resolve fields
            inp = sample.get("input", {}) or {}
            expected_field = sample.get("expected")
            if isinstance(expected_field, dict):
                gold = expected_field.get("label") or expected_field.get("answer") or expected_field.get("expected")
            else:
                gold = expected_field

            question = inp.get("question") or inp.get("prompt") or ""
            context = inp.get("context") or None

            # Allowed labels
            allowed = (
                inp.get("allowed_labels")
                or inp.get("choices")
                or eval_spec.get("allowed_labels")
                or []
            )
            allowed = [str(x).strip() for x in allowed if x is not None]
            if not allowed:
                raise ValueError("label_choice requires 'allowed_labels' (in sample or eval_spec)")

            # Normalization
            mapping = eval_spec.get("label_mapping") or {}
            canon = {k.strip().upper(): v.strip().upper() for k, v in mapping.items()} if mapping else {}
            allowed_up = [a.upper() for a in allowed]

            def norm_label(x: Optional[str]) -> Optional[str]:
                if x is None:
                    return None
                s = str(x).strip()
                up = s.upper()
                if up in canon:
                    up = canon[up]
                # If the canonical is not in allowed, leave as-is; otherwise ensure allowed variant
                return up

            # Try to get prediction without generation if provided
            pred = inp.get("prediction")

            # Generate prediction if needed
            if pred is None and eval_spec.get("generate_predictions", True):
                api_name, model_override, api_key = self._resolve_eval_provider_model_api_key(eval_spec, config)
                temperature = float(eval_spec.get("temperature", 0.0))
                structured = bool(eval_spec.get("structured_output", False))
                allowed_str = ", ".join(allowed)

                # Build messages and system prompt
                if eval_spec.get("prompt_template"):
                    user_prompt = eval_spec["prompt_template"].format(
                        question=question,
                        context=context or "",
                        allowed_labels=allowed_str
                    )
                    system_prompt = None
                else:
                    if structured:
                        system_prompt = "You return strict JSON only with no commentary."
                        user_prompt = (
                            f"Allowed labels: [{allowed_str}]\n"
                            + (f"Context:\n{context}\n\n" if context else "")
                            + f"Question:\n{question}\n\n"
                            + "Respond with exactly: {\"label\": \"<one of the allowed labels>\"}"
                        )
                    else:
                        system_prompt = "You must reply with exactly one label token, nothing else."
                        user_prompt = (
                            f"Allowed labels: {allowed_str}. Respond with only one of these labels.\n\n"
                            + (f"Context (optional):\n{context}\n\n" if context else "")
                            + f"Question:\n{question}\n\nAnswer (one token):"
                        )

                messages = [{"role": "user", "content": user_prompt}]
                response_format = {"type": "json_object"} if structured else None

                # The evaluated model's prediction (surface "evaluations"). A failed or refused call raises to the sample-error handler
                # below: unscored, not accuracy 0.0 (TASK-15491)
                resp = await asyncio.to_thread(
                    _call_adapter_text,
                    api_endpoint=api_name,
                    messages_payload=messages,
                    temperature=temperature,
                    system_message=system_prompt,
                    response_format=response_format,
                    max_tokens=16,
                    api_key=api_key,
                    model=model_override,
                    provider_credentials=config.get("provider_credentials"),
                )

                # Extract text content from provider response
                def _extract_content(r: Any) -> str:
                    if isinstance(r, str):
                        return r
                    if isinstance(r, dict):
                        try:
                            choices = r.get("choices")
                            if choices:
                                msg = choices[0].get("message", {})
                                content = msg.get("content")
                                if isinstance(content, list):
                                    return "".join(
                                        part.get("text", "") if isinstance(part, dict) else str(part)
                                        for part in content
                                    )
                                return content if isinstance(content, str) else str(content)
                            if "text" in r:
                                return str(r["text"])  # some providers
                        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                            pass
                    return str(r)

                pred = _extract_content(resp)

            # Parse prediction
            parsed: Optional[str] = None
            if isinstance(pred, (dict, list)):
                if isinstance(pred, dict):
                    parsed = pred.get("label")
            else:
                txt = str(pred).strip()
                if eval_spec.get("structured_output", False):
                    import json as _json
                    try:
                        obj = _json.loads(txt)
                        if isinstance(obj, dict) and "label" in obj:
                            parsed = obj["label"]
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                        parsed = None
                else:
                    up = txt.upper()
                    for lab in allowed_up:
                        if lab in up or up.strip() == lab:
                            parsed = lab
                            break

            pred_norm = norm_label(parsed) if isinstance(parsed, str) else None
            gold_norm = norm_label(gold)

            if pred_norm is None:
                # Unable to parse; count as incorrect
                return {
                    "sample_id": sample_id,
                    "scores": {"accuracy": 0.0},
                    "passed": False,
                    "avg_score": 0.0,
                    "details": {
                        "prediction_raw": pred,
                        "prediction": None,
                        "gold": gold_norm,
                        "allowed_labels": allowed,
                    }
                }

            correct = (gold_norm is not None) and (pred_norm == gold_norm)
            return {
                "sample_id": sample_id,
                "scores": {"accuracy": 1.0 if correct else 0.0},
                "passed": bool(correct),
                "avg_score": 1.0 if correct else 0.0,
                "details": {
                    "prediction": pred_norm,
                    "gold": gold_norm,
                    "allowed_labels": allowed,
                }
            }

        except (*_EVAL_RUNNER_NONCRITICAL_EXCEPTIONS, LLMPolicyRefusal) as e:  # a refusal is a sample error, never a score
            logger.error(f"label_choice eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    async def _eval_nli_factcheck(
        self,
        sample: dict[str, Any],
        eval_spec: dict[str, Any],
        config: dict[str, Any],
        sample_id: str
    ) -> dict[str, Any]:
        """Evaluate factual claims by NLI-style labeling (SUPPORTED/REFUTED/NEI or ENTAILMENT/CONTRADICTION/NEUTRAL).

        Expected sample structure:
          sample = {
            "input": {
              "claim"|"hypothesis": str,
              "evidence"|"premise"|"context": Union[str, List[str]],
              "prediction": Optional[str]
            },
            "expected": {"label": str} or a plain string label
          }

        eval_spec: allowed_labels (default to tri-label), label_mapping, structured_output, generate_predictions,
        api_name/temperature/prompt_template optionally supported.
        """
        try:
            inp = sample.get("input", {}) or {}
            expected_field = sample.get("expected")
            if isinstance(expected_field, dict):
                gold = expected_field.get("label") or expected_field.get("answer") or expected_field.get("expected")
            else:
                gold = expected_field

            claim = inp.get("claim") or inp.get("hypothesis") or ""
            ev = inp.get("evidence") or inp.get("premise") or inp.get("context") or ""
            evidence = "\n".join([str(x) for x in ev]) if isinstance(ev, list) else str(ev)

            # Default allowed labels if not provided
            default_allowed = ["SUPPORTED", "REFUTED", "NEI"]
            allowed = (
                inp.get("allowed_labels")
                or eval_spec.get("allowed_labels")
                or default_allowed
            )
            allowed = [str(x).strip() for x in allowed if x is not None]
            allowed_up = [a.upper() for a in allowed]

            # Normalization map including common aliases
            base_alias = {
                "TRUE": "SUPPORTED",
                "ENTAILMENT": "SUPPORTED",
                "FALSE": "REFUTED",
                "CONTRADICTION": "REFUTED",
                "NEUTRAL": "NEI",
                "NOT_ENTAILED": "NEI",
                "NOT_ENTAILMENT": "NEI",
            }
            mapping = eval_spec.get("label_mapping") or {}
            canon = {**{k.upper(): v.upper() for k, v in base_alias.items()}, **{k.upper(): v.upper() for k, v in mapping.items()}}

            def norm_label(x: Optional[str]) -> Optional[str]:
                if x is None:
                    return None
                s = str(x).strip().upper()
                s = canon.get(s, s)
                return s

            pred = inp.get("prediction")

            if pred is None and eval_spec.get("generate_predictions", True):
                api_name, model_override, api_key = self._resolve_eval_provider_model_api_key(eval_spec, config)
                temperature = float(eval_spec.get("temperature", 0.0))
                structured = bool(eval_spec.get("structured_output", False))

                allowed_str = ", ".join(allowed)
                if eval_spec.get("prompt_template"):
                    user_prompt = eval_spec["prompt_template"].format(
                        claim=claim,
                        evidence=evidence,
                        allowed_labels=allowed_str
                    )
                    system_prompt = None
                else:
                    if structured:
                        system_prompt = "You return strict JSON only with no commentary."
                        user_prompt = (
                            f"Allowed labels: [{allowed_str}]\n"
                            f"Evidence:\n{evidence}\n\nClaim:\n{claim}\n\n"
                            "Respond with exactly: {\"label\": \"<one of the allowed labels>\"}"
                        )
                    else:
                        system_prompt = "You must reply with exactly one label token, nothing else."
                        user_prompt = (
                            f"Allowed labels: {allowed_str}. Respond with only one of these labels.\n\n"
                            f"Evidence:\n{evidence}\n\nClaim:\n{claim}\n\nAnswer (one token):"
                        )

                messages = [{"role": "user", "content": user_prompt}]
                response_format = {"type": "json_object"} if structured else None

                # The evaluated model's prediction (surface "evaluations"). A failed or refused call raises to the sample-error handler
                # below: unscored, not accuracy 0.0 (TASK-15491)
                resp = await asyncio.to_thread(
                    _call_adapter_text,
                    api_endpoint=api_name,
                    messages_payload=messages,
                    temperature=temperature,
                    system_message=system_prompt,
                    response_format=response_format,
                    max_tokens=16,
                    api_key=api_key,
                    model=model_override,
                    provider_credentials=config.get("provider_credentials"),
                )

                def _extract_content(r: Any) -> str:
                    if isinstance(r, str):
                        return r
                    if isinstance(r, dict):
                        try:
                            choices = r.get("choices")
                            if choices:
                                msg = choices[0].get("message", {})
                                content = msg.get("content")
                                if isinstance(content, list):
                                    return "".join(
                                        part.get("text", "") if isinstance(part, dict) else str(part)
                                        for part in content
                                    )
                                return content if isinstance(content, str) else str(content)
                            if "text" in r:
                                return str(r["text"])  # other providers
                        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                            pass
                    return str(r)

                pred = _extract_content(resp)

            # Parse
            parsed: Optional[str] = None
            if isinstance(pred, (dict, list)):
                if isinstance(pred, dict):
                    parsed = pred.get("label")
            else:
                txt = str(pred).strip()
                if eval_spec.get("structured_output", False):
                    import json as _json
                    try:
                        obj = _json.loads(txt)
                        if isinstance(obj, dict) and "label" in obj:
                            parsed = obj["label"]
                    except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
                        parsed = None
                else:
                    up = txt.upper()
                    for lab in allowed_up:
                        if lab in up or up.strip() == lab:
                            parsed = lab
                            break

            pred_norm = norm_label(parsed) if isinstance(parsed, str) else None
            gold_norm = norm_label(gold)

            if pred_norm is None:
                return {
                    "sample_id": sample_id,
                    "scores": {"accuracy": 0.0},
                    "passed": False,
                    "avg_score": 0.0,
                    "details": {
                        "prediction_raw": pred,
                        "prediction": None,
                        "gold": gold_norm,
                        "allowed_labels": allowed,
                    }
                }

            correct = (gold_norm is not None) and (pred_norm == gold_norm)
            return {
                "sample_id": sample_id,
                "scores": {"accuracy": 1.0 if correct else 0.0},
                "passed": bool(correct),
                "avg_score": 1.0 if correct else 0.0,
                "details": {
                    "prediction": pred_norm,
                    "gold": gold_norm,
                    "allowed_labels": allowed,
                }
            }

        except (*_EVAL_RUNNER_NONCRITICAL_EXCEPTIONS, LLMPolicyRefusal) as e:  # a refusal is a sample error, never a score
            logger.error(f"nli_factcheck eval failed for {sample_id}: {e}")
            return {"sample_id": sample_id, "error": str(e)}

    # ============= Helper Methods =============

    @staticmethod
    def _coerce_threshold_value(raw: Any) -> Optional[float]:
        """Convert threshold values to float when possible."""
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    def _extract_threshold_config(
        self,
        eval_spec: dict[str, Any]
    ) -> tuple[Optional[float], dict[str, float]]:
        """Extract global and per-metric thresholds from eval_spec.

        Supports legacy `threshold` and new `thresholds` mappings.
        """
        global_threshold = self._coerce_threshold_value(eval_spec.get("threshold"))
        per_metric: dict[str, float] = {}

        thresholds = eval_spec.get("thresholds")
        if isinstance(thresholds, dict):
            if global_threshold is None:
                for key in ("pass", "overall", "default", "threshold", "min_score"):
                    if key in thresholds:
                        global_threshold = self._coerce_threshold_value(thresholds.get(key))
                        if global_threshold is not None:
                            break
            for key, value in thresholds.items():
                if key in {"pass", "overall", "default", "threshold", "excellent", "min_score"}:
                    continue
                metric_threshold = self._coerce_threshold_value(value)
                if metric_threshold is not None:
                    per_metric[key] = metric_threshold

        return global_threshold, per_metric

    def _resolve_metric_threshold(
        self,
        eval_spec: dict[str, Any],
        metric_name: Optional[str],
        *,
        default: float = 0.7
    ) -> float:
        """Resolve a threshold for a single metric."""
        global_threshold, per_metric = self._extract_threshold_config(eval_spec)
        if metric_name and metric_name in per_metric:
            return per_metric[metric_name]
        if global_threshold is not None:
            return global_threshold
        return default

    def _evaluate_passed(
        self,
        scores: dict[str, float],
        avg_score: float,
        eval_spec: dict[str, Any],
        *,
        default_threshold: float = 0.7
    ) -> bool:
        """Determine pass/fail from scores and eval_spec thresholds.

        If per-metric thresholds reference metrics missing from scores, log a warning
        and treat the per-metric check as failed.
        """
        global_threshold, per_metric = self._extract_threshold_config(eval_spec)
        if per_metric:
            missing_metrics = [metric for metric in per_metric if metric not in scores]
            if missing_metrics:
                logger.warning(
                    "Per-metric thresholds reference missing scores; failing per-metric check. "
                    f"missing={sorted(missing_metrics)} available={sorted(scores.keys())}"
                )
                per_metric_passed = False
            else:
                per_metric_passed = all(scores[metric] >= threshold for metric, threshold in per_metric.items())
            if global_threshold is not None:
                return per_metric_passed and avg_score >= global_threshold
            return per_metric_passed

        threshold = global_threshold if global_threshold is not None else default_threshold
        return avg_score >= threshold

    def _calculate_aggregate_results(
        self,
        results: list[dict[str, Any]],
        metrics: Optional[list[str]],
        threshold: float
    ) -> dict[str, Any]:
        """Calculate aggregate statistics"""
        _ = metrics
        _ = threshold
        if not results:
            return {
                "mean_score": None,  # nothing scored: no average, not a 0.0 that reads as "all wrong"
                "std_dev": None,
                "min_score": None,
                "max_score": None,
                "pass_rate": None,
                "total_samples": 0,
                "failed_samples": 0
            }

        # A sample with no score (an error, a failed judge call) is unscored: in no mean or pass rate
        all_scores = []
        passed_count = 0
        failed_samples = 0

        for result in results:
            try:
                score_val = float(result.get("avg_score"))
            except (TypeError, ValueError):
                failed_samples += 1
                continue
            all_scores.append(score_val)
            if result.get("passed", False):
                passed_count += 1

        if not all_scores:
            return {
                "mean_score": None,  # nothing scored: no average, not a 0.0 that reads as "all wrong"
                "std_dev": None,
                "min_score": None,
                "max_score": None,
                "pass_rate": None,
                "total_samples": len(results),
                "failed_samples": len(results)
            }

        return {
            "mean_score": statistics.mean(all_scores),
            "std_dev": statistics.stdev(all_scores) if len(all_scores) > 1 else 0,
            "min_score": min(all_scores),
            "max_score": max(all_scores),
            "pass_rate": passed_count / len(all_scores),
            "total_samples": len(results),
            "failed_samples": failed_samples
        }

    def _calculate_metric_stats(
        self,
        results: list[dict[str, Any]],
        metrics: Optional[list[str]]
    ) -> dict[str, dict[str, float]]:
        """Calculate per-metric statistics"""
        metric_names = self._normalize_metrics(metrics, default=[])
        if not metric_names:
            inferred_metrics: set[str] = set()
            for result in results:
                scores_blob = result.get("scores")
                if not isinstance(scores_blob, dict):
                    continue
                for metric_name in scores_blob:
                    if isinstance(metric_name, str) and metric_name:
                        inferred_metrics.add(metric_name)
            metric_names = sorted(inferred_metrics)

        metric_scores = {metric: [] for metric in metric_names}

        for result in results:
            scores_blob = result.get("scores")
            if not isinstance(scores_blob, dict):
                continue
            for metric, score in scores_blob.items():
                if metric not in metric_scores:
                    continue
                try:
                    metric_scores[metric].append(float(score))
                except (TypeError, ValueError):
                    continue

        metric_stats = {}
        for metric, scores in metric_scores.items():
            if scores:
                metric_stats[metric] = {
                    "mean": statistics.mean(scores),
                    "std": statistics.stdev(scores) if len(scores) > 1 else 0,
                    "min": min(scores),
                    "max": max(scores)
                }
        return metric_stats

    def _calculate_usage(self, results: list[dict[str, Any]]) -> dict[str, int]:
        """Calculate token usage"""
        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0

        for result in results:
            if "usage" in result:
                total_tokens += result["usage"].get("total_tokens", 0)
                prompt_tokens += result["usage"].get("prompt_tokens", 0)
                completion_tokens += result["usage"].get("completion_tokens", 0)

        return {
            "total_tokens": total_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens
        }

    async def _send_webhook(
        self,
        webhook_url: str,
        run_id: str,
        eval_id: str,
        status: str,
        summary: dict[str, Any]
    ):
        """Send webhook notification"""
        try:
            payload = {
                "event": f"run.{status}",
                "run_id": run_id,
                "eval_id": eval_id,
                "status": status,
                "completed_at": int(datetime.utcnow().timestamp()),
                "results_url": f"/api/v1/runs/{run_id}/results",
                "summary": summary,
            }
            target = await webhook_validator.resolve_safe_delivery_target_async(webhook_url)
            response = await send_webhook_request(
                target, method="POST", headers={"Content-Type": "application/json"},
                payload=json.dumps(payload, ensure_ascii=False, allow_nan=False), timeout=10,
            )
            if not response.acknowledged:
                raise RuntimeError("Webhook not acknowledged")
            logger.info(f"Webhook sent for run {run_id}")

        except _EVAL_RUNNER_NONCRITICAL_EXCEPTIONS:
            logger.error(f"Webhook delivery failed for run {run_id}")
            try:
                self.db.record_webhook_failure(run_id, eval_id)
            except Exception:  # noqa: BLE001 - Any notification bookkeeping failure must preserve the grade.
                logger.error(f"Could not persist webhook warning for run {run_id}")

    def cancel_run(self, run_id: str) -> bool:
        """Cancel a running evaluation"""
        task = self.running_tasks.get(run_id)
        if task is None:
            return False

        run = self.db.get_run(run_id)
        current_status = normalize_run_status(run.get("status") if run else None)

        task.cancel()

        if not can_transition_run_status(current_status, "cancelled"):
            self.running_tasks.pop(run_id, None)
            return False

        changed = self.db.update_run_status(run_id, "cancelled")
        self.running_tasks.pop(run_id, None)
        return changed

    def get_run_status(self, run_id: str) -> Optional[str]:
        """Get the status of a run"""
        run = self.db.get_run(run_id)
        if run:
            return normalize_run_status(run.get("status"))
        return None

    async def shutdown(self) -> None:
        """Cancel any running tasks and clear internal bookkeeping."""
        for task in list(self.running_tasks.values()):
            if task.done():
                continue
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self.running_tasks.clear()

    # Alias for compatibility with tests
    async def run_evaluation_async(self, run_id: str, eval_config: dict[str, Any]):
        """Alias for run_evaluation to match test expectations"""
        eval_id = eval_config.get("eval_id")
        if not eval_id:
            raise ValueError("eval_id required in eval_config")
        return await self.run_evaluation(run_id, eval_id, eval_config, background=True)
