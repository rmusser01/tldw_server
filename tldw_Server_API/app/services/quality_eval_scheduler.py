"""
Nightly RAG quality evaluation scheduler.

Runs a lightweight, configurable evaluation over a small eval set and emits
Prometheus/OTel metrics for Grafana dashboards (faithfulness/coverage trend).

Enable via env:
  - RAG_QUALITY_EVAL_ENABLED=true
  - RAG_QUALITY_EVAL_INTERVAL_SEC=86400  (default)
  - RAG_QUALITY_EVAL_DATASET=Docs/Deployment/Monitoring/Evals/nightly_rag_eval.jsonl

Dataset format (JSONL):
  {"query": "...", "expect": "optional expected aspects", "namespace": "optional"}

This scheduler runs inside the FastAPI lifespan if enabled.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.Metrics.metrics_manager import (
    set_gauge,
)
from tldw_Server_API.app.core.testing import env_flag_enabled

DEFAULT_EVAL_PATH = Path("Docs/Deployment/Monitoring/Evals/nightly_rag_eval.jsonl")


@dataclass
class EvalRecord:
    query: str
    expect: str | None = None
    namespace: str | None = None


def _load_eval_set(path: Path) -> list[EvalRecord]:
    """Read at most 50 usable queries in dataset order."""
    items: list[EvalRecord] = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    data = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not isinstance(data, dict):
                    continue
                query = data.get("query")
                if not isinstance(query, str) or not query.strip():
                    continue
                items.append(
                    EvalRecord(query=query.strip(), expect=data.get("expect"), namespace=data.get("namespace"))
                )
                if len(items) == 50:
                    break
    except (OSError, UnicodeError) as exc:
        logger.warning("Failed to load RAG evaluation dataset: {}", type(exc).__name__)
    return items


def _ratio(section: object, key: str) -> float | None:
    """Return a measured fraction, including zero, without inventing a value for missing data."""
    if not isinstance(section, Mapping):
        return None
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        return None
    try:
        ratio = float(value)
    except (ValueError, OverflowError):
        return None
    return ratio if 0 <= ratio <= 1 else None


async def _run_eval_once(dataset_path: Path, dataset_label: str) -> None:
    """Publish per-attempt sample counts and refresh faithfulness only after verification."""
    from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import RagRunConfig, run_rag_pipeline

    items = _load_eval_set(dataset_path)
    faithfulness: list[float] = []
    coverage: list[float] = []
    failed = 0
    for rec in items:
        try:
            resp = await run_rag_pipeline(
                RagRunConfig.from_kwargs(
                    query=rec.query,
                    index_namespace=rec.namespace,
                    search_mode="hybrid",
                    enable_reranking=True,
                    enable_citations=True,
                    enable_generation=True,
                    enable_post_verification=True,
                    adaptive_max_claims=12,
                    adaptive_time_budget_sec=10.0,
                )
            )
        except Exception as exc:
            failed += 1
            logger.debug("RAG evaluation query failed: {}", type(exc).__name__)
            continue

        if isinstance(resp, Mapping):
            metadata = resp.get("metadata")
            answer = resp.get("generated_answer")
        else:
            metadata = getattr(resp, "metadata", None)
            answer = getattr(resp, "generated_answer", None)
        if not isinstance(metadata, Mapping):
            continue
        measured = _ratio(metadata.get("hard_citations"), "coverage")
        if measured is not None:
            coverage.append(measured)
        verification = metadata.get("post_verification")
        if not isinstance(answer, str) or not answer.strip() or not isinstance(verification, Mapping):
            continue
        if verification.get("verification_available", True) is not True:
            continue
        unsupported = _ratio(verification, "unsupported_ratio")
        if unsupported is not None:
            faithfulness.append(1.0 - unsupported)

    now = time.time()
    labels = {"dataset": dataset_label}
    try:
        set_gauge("rag_eval_last_attempt_timestamp", now, labels=labels)
        set_gauge("rag_eval_attempted_queries", len(items), labels=labels)
        set_gauge("rag_eval_failed_queries", failed, labels=labels)
        set_gauge("rag_eval_faithfulness_samples", len(faithfulness), labels=labels)
        set_gauge("rag_eval_coverage_samples", len(coverage), labels=labels)
        if coverage:
            set_gauge("rag_eval_coverage_score", sum(coverage) / len(coverage), labels=labels)
        if faithfulness:
            set_gauge("rag_eval_faithfulness_score", sum(faithfulness) / len(faithfulness), labels=labels)
            set_gauge("rag_eval_last_run_timestamp", now, labels=labels)
    except Exception as exc:
        logger.warning("Failed to publish RAG evaluation gauges: {}", type(exc).__name__)


async def start_quality_eval_scheduler() -> asyncio.Task | None:
    """Start the periodic quality evaluation scheduler if enabled.

    Returns an asyncio.Task or None if disabled.
    """
    enabled = env_flag_enabled("RAG_QUALITY_EVAL_ENABLED")
    if not enabled:
        return None

    try:
        interval = int(os.getenv("RAG_QUALITY_EVAL_INTERVAL_SEC", "86400"))
    except Exception:
        interval = 86400
    dataset = os.getenv("RAG_QUALITY_EVAL_DATASET", str(DEFAULT_EVAL_PATH))
    dataset_path = Path(dataset)
    dataset_label = dataset_path.stem

    async def _runner():
        # Initial delay to avoid startup thundering herd
        await asyncio.sleep(min(30, interval))
        while True:
            await _run_eval_once(dataset_path, dataset_label)
            await asyncio.sleep(interval)

    task = asyncio.create_task(_runner(), name="rag_quality_eval_scheduler")
    logger.info(
        f"Started RAG quality eval scheduler: every {interval}s using dataset={dataset_path}"
    )
    return task
