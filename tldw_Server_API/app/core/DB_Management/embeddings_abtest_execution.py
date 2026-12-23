"""Transactional admission and publication of an embedding A/B scoring execution."""

import json
from collections.abc import Callable
from typing import Any

SCORE_RUNS_DDL = """
    CREATE TABLE IF NOT EXISTS embedding_abtest_score_runs (
        test_id TEXT NOT NULL REFERENCES embedding_abtests(test_id) ON DELETE CASCADE,
        run_key TEXT NOT NULL,
        generation INTEGER NOT NULL,
        completed BOOLEAN NOT NULL DEFAULT FALSE,
        PRIMARY KEY (test_id, run_key),
        UNIQUE (test_id, generation)
    )
"""


SCORE_INPUTS_DDL = """
    CREATE TABLE IF NOT EXISTS embedding_abtest_score_inputs (
        test_id TEXT NOT NULL,
        run_key TEXT NOT NULL,
        identity_json TEXT NOT NULL,
        PRIMARY KEY (test_id, run_key),
        FOREIGN KEY (test_id, run_key) REFERENCES embedding_abtest_score_runs(test_id, run_key) ON DELETE CASCADE
    )
"""

SCORE_TABLES = (SCORE_RUNS_DDL, SCORE_INPUTS_DDL)
DELETE_SCORE_INPUTS = "DELETE FROM embedding_abtest_score_inputs WHERE test_id = ?"
DELETE_SCORE_RUNS = "DELETE FROM embedding_abtest_score_runs WHERE test_id = ?"


def ensure_score_tables(execute: Callable[..., Any]) -> None:
    """Install execution receipts and their optional input evidence together."""
    for statement in SCORE_TABLES:
        execute(statement)


def update_score_run(
    execute: Callable[..., Any],
    test_id: str,
    run_key: str,
    status: str,
    stats: dict[str, Any] | None,
    *,
    admit: bool,
) -> bool:
    """Transition a receipt under the caller's parent-row write lock.

    Superseded workers may finish their remaining measurements. Only the latest
    admitted execution publishes status or runs its post-completion cleanup.
    """
    if admit:
        execute(
            "INSERT INTO embedding_abtest_score_runs (test_id, run_key, generation) "
            "SELECT ?, ?, COALESCE(MAX(generation), 0) + 1 FROM embedding_abtest_score_runs WHERE test_id = ? "
            "ON CONFLICT (test_id, run_key) DO NOTHING",
            (test_id, run_key, test_id),
        )
    unfinished = execute(
        "SELECT 1 FROM embedding_abtest_score_runs WHERE test_id = ? AND run_key = ? AND NOT completed",
        (test_id, run_key),
    ).fetchone()
    if unfinished is None:
        return False
    if status == "completed":
        execute(
            "UPDATE embedding_abtest_score_runs SET completed = TRUE WHERE test_id = ? AND run_key = ?",
            (test_id, run_key),
        )
    # This also scopes live significance while a rerun has only partial observations.
    stats_json = json.dumps({**(stats or {}), "score_run": run_key}, sort_keys=True)
    changed = execute(
        "UPDATE embedding_abtests SET status = ?, stats_json = ? "
        "WHERE test_id = ? AND ? = (SELECT run_key FROM embedding_abtest_score_runs "
        "WHERE test_id = ? ORDER BY generation DESC LIMIT 1)",
        (status, stats_json, test_id, run_key, test_id),
    ).rowcount
    return bool(changed) or admit
