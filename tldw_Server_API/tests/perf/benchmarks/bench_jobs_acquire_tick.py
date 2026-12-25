"""Benchmark: Jobs empty-queue acquire tick cost (TASK-13512, Stage 2).

Inits a ``JobManager`` on a temp SQLite DB with an empty queue, then wraps
one ``acquire_next_job(domain="chatbooks")`` call in ``count_connections``
plus ``perf_counter``. The empty tick is the overhead every idle worker poll
pays; pre-fix expectation ~5-7 sqlite connections per tick.

Run from the repo root (offline, no Docker/GPU):

    python -m tldw_Server_API.tests.perf.benchmarks.bench_jobs_acquire_tick

Prints exactly one JSON line; ``PERF_BENCH_ITERS`` overrides the number of
measured ticks (default 5; smoke tests use 1).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tldw_Server_API.tests.perf.benchmarks._fixtures import (
    build_empty_job_manager,
    emit_result,
    env_iterations,
    fresh_temp_dir,
    median,
    quiet_app_logging,
)
from tldw_Server_API.tests.perf.query_counting import count_connections

BENCH_NAME = "jobs_acquire_tick"
DEFAULT_ITERATIONS = 5
TICK_DOMAIN = "chatbooks"


def _empty_tick(manager: Any) -> Any:
    """One acquire poll of an empty chatbooks queue (the measured operation)."""
    return manager.acquire_next_job(
        domain=TICK_DOMAIN,
        queue="default",
        lease_seconds=30,
        worker_id="perf-bench",
    )


def run_benchmark(iterations: int | None = None) -> dict[str, Any]:
    """Measure one empty-queue acquire tick and return the result payload."""
    iters = env_iterations(DEFAULT_ITERATIONS) if iterations is None else iterations

    with fresh_temp_dir() as tmp:
        manager = build_empty_job_manager(Path(tmp))
        # Warm-up tick so the counted window is steady-state (schema checked,
        # statement caches warm) rather than first-touch.
        _empty_tick(manager)

        connection_counts: list[float] = []
        tick_ms: list[float] = []
        for _ in range(iters):
            with count_connections() as counter:
                start = time.perf_counter()
                job = _empty_tick(manager)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
            if job is not None:
                raise RuntimeError(f"empty queue unexpectedly acquired a job: {job}")
            connection_counts.append(float(counter.count))
            tick_ms.append(elapsed_ms)

    connections = int(median(connection_counts))
    return {
        "bench": BENCH_NAME,
        "metric": "connections_per_empty_tick",
        "value": connections,
        "unit": "connections",
        "iterations": iters,
        "domain": TICK_DOMAIN,
        "ms_per_empty_tick": round(median(tick_ms), 3),
    }


def main() -> dict[str, Any]:
    """Run the benchmark, print one JSON line, and return the payload."""
    with quiet_app_logging():
        result = run_benchmark()
    emit_result(result)
    return result


if __name__ == "__main__":
    main()
