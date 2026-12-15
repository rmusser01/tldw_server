"""Benchmark: reranker instantiation cost via ``create_reranker`` (TASK-13512, Stage 2).

Measures how expensive repeated reranker construction is on the RAG hot
path. Two samples:

- ``DiversityReranker`` (primary): needs no model download, so it runs the
  full default iteration count of first/second instantiation pairs and
  reports medians.
- ``FlashRankReranker`` (guarded second sample): only instantiated when a
  complete local weight bundle exists (offline guard — no download is ever
  attempted). Runs exactly one cold pair per process because the ranker
  load is ``lru_cache``-d process-wide, which would make repeated "first"
  instantiations meaningless.

Pre-fix expectation: ``ms_second_instantiation`` ~ ``ms_first_instantiation``
(no instance-level caching in ``create_reranker`` yet).

Run from the repo root (offline, no Docker/GPU):

    python -m tldw_Server_API.tests.perf.benchmarks.bench_reranker_instantiation

Prints exactly one JSON line; ``PERF_BENCH_ITERS`` overrides the diversity
sample's pair count (default 5; smoke tests use 1).
"""

from __future__ import annotations

import time
from typing import Any

from tldw_Server_API.tests.perf.benchmarks._fixtures import (
    emit_result,
    env_iterations,
    flashrank_cache_is_complete,
    median,
    quiet_app_logging,
    resolve_flashrank_model_dir,
)

BENCH_NAME = "reranker_instantiation"
DEFAULT_ITERATIONS = 5


def _time_instantiation(strategy: Any) -> tuple[float, float]:
    """Time two back-to-back ``create_reranker`` calls; return (first_ms, second_ms)."""
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        create_reranker,
    )

    first_start = time.perf_counter()
    create_reranker(strategy)
    second_start = time.perf_counter()
    create_reranker(strategy)
    second_end = time.perf_counter()
    return (
        (second_start - first_start) * 1000.0,
        (second_end - second_start) * 1000.0,
    )


def run_benchmark(iterations: int | None = None) -> dict[str, Any]:
    """Time reranker instantiation and return the result payload."""
    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
        RerankingStrategy,
        create_reranker,
    )

    iters = env_iterations(DEFAULT_ITERATIONS) if iterations is None else iterations

    # Primary sample: DiversityReranker (no model download).
    first_ms: list[float] = []
    second_ms: list[float] = []
    for _ in range(iters):
        first, second = _time_instantiation(RerankingStrategy.DIVERSITY)
        first_ms.append(first)
        second_ms.append(second)

    result: dict[str, Any] = {
        "bench": BENCH_NAME,
        "metric": "ms_second_instantiation",
        "value": round(median(second_ms), 3),
        "unit": "ms",
        "strategy": "diversity",
        "iterations": iters,
        "ms_first_instantiation": round(median(first_ms), 3),
        "ms_second_instantiation": round(median(second_ms), 3),
    }

    # Guarded second sample: FlashRankReranker with locally cached weights.
    # Exactly one pair — the ranker load is lru_cache-d per process.
    model_name, model_dir = resolve_flashrank_model_dir()
    if flashrank_cache_is_complete(model_dir):
        first, second = _time_instantiation(RerankingStrategy.FLASHRANK)
        result["flashrank"] = {
            "model_name": model_name,
            "ms_first_instantiation": round(first, 3),
            "ms_second_instantiation": round(second, 3),
        }
    else:
        result["flashrank"] = f"skipped: no complete local cache at {model_dir}"

    return result


def main() -> dict[str, Any]:
    """Run the benchmark, print one JSON line, and return the payload."""
    with quiet_app_logging():
        result = run_benchmark()
    emit_result(result)
    return result


if __name__ == "__main__":
    main()
