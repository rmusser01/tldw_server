"""Benchmark: chat-history assembly SQL statement count (TASK-13512, Stage 2).

Builds a temp ``ChaChaNotes_DB`` with 1 conversation x 100 messages (each
with a ``message_metadata`` row), then runs the *current* per-message loop
shape — ``get_messages_for_conversation`` followed by one
``get_message_metadata`` per message — under ``count_statements``.

Reports the total statement count and the DDL subset (statements starting
with ``CREATE TABLE``; every ``get_message_metadata`` call re-issues the
``_ensure_message_metadata_table`` DDL, which is the pre-fix waste this
batch's later fixes remove). Pre-fix expectation: 200+ statements per 100
messages including 100 DDL.

Run from the repo root (offline, no Docker/GPU):

    python -m tldw_Server_API.tests.perf.benchmarks.bench_chat_history_assembly

Prints exactly one JSON line; ``PERF_BENCH_ITERS`` overrides the number of
measured assembly passes (default 3; the count is deterministic, smoke
tests use 1).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tldw_Server_API.tests.perf.benchmarks._fixtures import (
    assemble_chat_history_per_message,
    build_chachanotes_conversation,
    emit_result,
    env_iterations,
    fresh_temp_dir,
    median,
    quiet_app_logging,
)
from tldw_Server_API.tests.perf.query_counting import count_statements

BENCH_NAME = "chat_history_assembly"
DEFAULT_ITERATIONS = 3
MESSAGE_COUNT = 100


def run_benchmark(iterations: int | None = None) -> dict[str, Any]:
    """Count statements for the assembly loop and return the result payload."""
    iters = env_iterations(DEFAULT_ITERATIONS) if iterations is None else iterations

    with fresh_temp_dir() as tmp:
        db, conversation_id, _message_ids = build_chachanotes_conversation(
            Path(tmp), MESSAGE_COUNT
        )
        try:
            conn = db.get_connection()
            # Warm-up pass so the counted window is steady-state (tables
            # exist, page cache warm) rather than first-touch.
            assembled = assemble_chat_history_per_message(db, conversation_id)
            if assembled != MESSAGE_COUNT:
                raise RuntimeError(
                    f"fixture built {assembled} messages, expected {MESSAGE_COUNT}"
                )

            statement_counts: list[float] = []
            ddl_counts: list[float] = []
            for _ in range(iters):
                with count_statements(conn) as counter:
                    assembled = assemble_chat_history_per_message(db, conversation_id)
                if assembled != MESSAGE_COUNT:
                    raise RuntimeError(
                        f"assembly returned {assembled} messages, expected {MESSAGE_COUNT}"
                    )
                statement_counts.append(float(counter.count))
                ddl_counts.append(float(counter.count_matching("CREATE TABLE")))
        finally:
            db.close_all_connections()

    statement_count = int(median(statement_counts))
    ddl_count = int(median(ddl_counts))
    return {
        "bench": BENCH_NAME,
        "metric": "statements_per_100_messages",
        "value": statement_count,
        "unit": "statements",
        "iterations": iters,
        "message_count": MESSAGE_COUNT,
        "statement_count": statement_count,
        "ddl_statement_count": ddl_count,
    }


def main() -> dict[str, Any]:
    """Run the benchmark, print one JSON line, and return the payload."""
    with quiet_app_logging():
        result = run_benchmark()
    emit_result(result)
    return result


if __name__ == "__main__":
    main()
