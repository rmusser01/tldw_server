"""Benchmark: AuthNZ API-key KDF verification cost (TASK-13512, Stage 2).

Measures the hot-path cost of verifying a single-user/multi-user API key
against its stored PBKDF2-HMAC-SHA256 hash (210k iterations — the production
default in ``api_key_crypto.API_KEY_KDF_ITERATIONS``).

Generates one ``tldw_...`` key via the AuthNZ manager helpers, stores its
KDF hash, then times ``verify_kdf_hash`` for a successful verification and a
failing one (wrong key, full iteration count still runs). Pre-fix
expectation: ~50-150ms per successful verify.

Run from the repo root (offline, no Docker/GPU):

    python -m tldw_Server_API.tests.perf.benchmarks.bench_api_key_verify

Prints exactly one JSON line; ``PERF_BENCH_ITERS`` overrides the iteration
count (default 5; smoke tests use 1).
"""

from __future__ import annotations

import time
from typing import Any

from tldw_Server_API.tests.perf.benchmarks._fixtures import (
    emit_result,
    env_iterations,
    make_api_key_pair,
    median,
    quiet_app_logging,
)

BENCH_NAME = "api_key_verify"
DEFAULT_ITERATIONS = 5


def run_benchmark(iterations: int | None = None) -> dict[str, Any]:
    """Time ``verify_kdf_hash`` and return the result payload."""
    from tldw_Server_API.app.core.AuthNZ.api_key_crypto import verify_kdf_hash

    iters = env_iterations(DEFAULT_ITERATIONS) if iterations is None else iterations

    full_key, stored_hash = make_api_key_pair()
    kdf_iterations = int(stored_hash.split("$", 3)[1])
    wrong_key = full_key[:-4] + "AAAA"

    successful_ms: list[float] = []
    failed_ms: list[float] = []
    for _ in range(iters):
        start = time.perf_counter()
        if not verify_kdf_hash(full_key, stored_hash):
            raise RuntimeError("benchmark key failed KDF verification")
        successful_ms.append((time.perf_counter() - start) * 1000.0)

        start = time.perf_counter()
        if verify_kdf_hash(wrong_key, stored_hash):
            raise RuntimeError("wrong key unexpectedly passed KDF verification")
        failed_ms.append((time.perf_counter() - start) * 1000.0)

    return {
        "bench": BENCH_NAME,
        "metric": "ms_per_successful_verify",
        "value": round(median(successful_ms), 3),
        "unit": "ms",
        "iterations": iters,
        "kdf_iterations": kdf_iterations,
        "ms_per_failed_verify": round(median(failed_ms), 3),
    }


def main() -> dict[str, Any]:
    """Run the benchmark, print one JSON line, and return the payload."""
    with quiet_app_logging():
        result = run_benchmark()
    emit_result(result)
    return result


if __name__ == "__main__":
    main()
