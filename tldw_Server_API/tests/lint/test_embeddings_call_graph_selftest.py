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


def _run(script: Path, *args: str, cwd: Path = REPO) -> subprocess.CompletedProcess:
    return subprocess.run(  # nosec B603 - fixed argv
        [sys.executable, "-I", str(script), *args], cwd=cwd, capture_output=True, text=True, timeout=300, check=False
    )


def test_selftest_reports_every_blocking_call_on_a_loop_frame():
    result = _run(SCRIPT, "--selftest")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "SELFTEST OK" in result.stdout


def test_the_scan_does_not_skip_a_source_moved_out_of_its_root(tmp_path, monkeypatch):
    from Helper_Scripts.ci.embeddings_call_graph import git

    for name in (
        "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    git("init", "--quiet")
    git("config", "--local", "diff.renames", "true")

    source = Path("tldw_Server_API/app/fixture.py")
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")
    git("add", "--", source.as_posix())
    base = git("write-tree").decode().strip()
    git("mv", "--", source.as_posix(), "moved_fixture.py")
    head = git("write-tree").decode().strip()

    result = _run(SCRIPT, "--worktree", "--enforce", "--only-if-changed", base, head, cwd=tmp_path)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "sink(s) not defined where the scan looks" in result.stderr


def test_allowlist_failure_is_enforced(tmp_path):
    copy = tmp_path / SCRIPT.name  # no allow-list next to it
    shutil.copy(SCRIPT, copy)

    result = _run(copy, "--worktree", "--enforce")

    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    # It fails on the hand-offs alone: no frame is on the loop, and every pinned hand-off is now new.
    assert "ON-LOOP CALLERS (distinct async frame -> sync callee pairs): 0" in result.stdout
    assert re.search(r"HANDED OFF NEW \(not on the allow-list\): [1-9]", result.stdout)


def test_a_sink_the_scan_cannot_find_fails_it(tmp_path):
    # A sink renamed or moved (say, re-exported from provider_runtime) would leave the scan with nothing to reach.
    source = SCRIPT.read_text(encoding="utf-8")
    old = '("create_embeddings_batch_blocking", '
    assert source.count(old) == 1
    copy = tmp_path / SCRIPT.name
    copy.write_text(source.replace(old, '("create_embeddings_batch_blocking_moved", '), encoding="utf-8")
    shutil.copy(SCRIPT.with_name("embeddings_call_graph_allowlist.txt"), tmp_path)

    result = _run(copy, "--worktree")  # no --enforce: a vacuous scan fails in every mode but the selftest

    assert result.returncode == 1, result.stdout[-2000:] + result.stderr[-2000:]
    assert "provider_runtime:create_embeddings_batch_blocking_moved" in result.stderr
