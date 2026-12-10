"""TASK-13950.222: guard the guard. The call-graph scan reports a blocking embedding call on a loop frame.

The enforcement is the ``backend-required`` CI step (``Helper_Scripts/ci/embeddings_call_graph.py``); these tests
only check that its positive control holds and that a hand-off missing from its allow-list fails the scan.
"""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - fixed argv, no shell
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "Helper_Scripts/ci/embeddings_call_graph.py"

pytestmark = pytest.mark.slow


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B603 - fixed argv
        [sys.executable, "-I", str(script), *args], cwd=REPO, capture_output=True, text=True, timeout=300, check=False
    )


def test_selftest_reports_every_blocking_call_on_a_loop_frame():
    result = _run(SCRIPT, "--selftest")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "SELFTEST OK" in result.stdout


def test_allowlist_failure_is_enforced(tmp_path):
    copy = tmp_path / SCRIPT.name  # no allow-list next to it
    shutil.copy(SCRIPT, copy)

    result = _run(copy, "--worktree", "--enforce")

    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    # It fails on the hand-offs alone: no frame is on the loop, and every pinned hand-off is now new.
    assert "ON-LOOP CALLERS (distinct async frame -> sync callee pairs): 0" in result.stdout
    assert re.search(r"HANDED OFF NEW \(not on the allow-list\): [1-9]", result.stdout)
