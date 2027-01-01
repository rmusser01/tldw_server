"""Smoke test: every perf benchmark module runs and returns a dict (TASK-13512).

Each benchmark in ``tldw_Server_API/tests/perf/benchmarks/`` must expose a
``main()`` that returns its result payload as a dict and prints exactly one
JSON line to stdout (the CLI contract ``python -m ...`` relies on). The
smoke run forces tiny iteration counts via ``PERF_BENCH_ITERS=1`` so it stays
fast and fully offline.
"""

from __future__ import annotations

import json
from types import ModuleType

import pytest

from tldw_Server_API.tests.perf.benchmarks import (
    bench_api_key_verify,
    bench_chat_history_assembly,
    bench_jobs_acquire_tick,
    bench_reranker_instantiation,
)

pytestmark = pytest.mark.unit

BENCHMARK_MODULES = [
    bench_api_key_verify,
    bench_reranker_instantiation,
    bench_chat_history_assembly,
    bench_jobs_acquire_tick,
]

REQUIRED_RESULT_KEYS = ("bench", "metric", "value", "unit")


@pytest.mark.parametrize("module", BENCHMARK_MODULES, ids=lambda m: m.__name__)
def test_benchmark_main_returns_dict(module: ModuleType, monkeypatch, capsys) -> None:
    """``main()`` honors PERF_BENCH_ITERS=1, returns a dict, prints one JSON line."""
    monkeypatch.setenv("PERF_BENCH_ITERS", "1")

    result = module.main()

    assert isinstance(result, dict)
    for key in REQUIRED_RESULT_KEYS:
        assert key in result, f"missing {key!r} in result: {result}"
    captured = capsys.readouterr()
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) == 1, f"expected exactly one stdout JSON line, got {lines!r}"
    parsed = json.loads(lines[0])
    assert isinstance(parsed, dict)
    for key in REQUIRED_RESULT_KEYS:
        assert key in parsed
