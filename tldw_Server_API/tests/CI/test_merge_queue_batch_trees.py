"""batch_trees against real git: a merge on a batch candidate must be the clean merge of its parents
(TASK-15790 review I4). A hand-made merge with the right parents and extra content is caught, the owner's
included, because the license gate judges only what each member's merge brought in.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess  # nosec B404 - the test drives git with fixed argv lists
from pathlib import Path

import pytest
from Helper_Scripts.ci import batch_trees

pytestmark = pytest.mark.unit

GIT = shutil.which("git")


def _git_version() -> tuple[int, int]:
    if GIT is None:
        return (0, 0)
    out = subprocess.run([GIT, "--version"], capture_output=True, text=True, check=True).stdout  # nosec B603
    major, minor = re.search(r"(\d+)\.(\d+)", out).groups()
    return int(major), int(minor)


needs_merge_tree = pytest.mark.skipif(_git_version() < (2, 38), reason="needs git 2.38+ (merge-tree --write-tree)")


def _run(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_NOSYSTEM": "1",
           "HOME": str(repo)}
    return subprocess.run([GIT, "-C", str(repo), *args], capture_output=True, text=True, check=True,  # nosec B603
                          env=env).stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-q", "-m", message)
    return _run(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> dict[str, str]:
    """dev (D), a candidate tip P1 = D + one change, a member head P2 off D, and three merges of P1+P2:
    clean, evil (an extra protected change) and one whose parents conflict."""
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-q", "-b", "dev")
    dev = _commit(root, {"src/a.py": "a\n", "apps/tldw-frontend/x.ts": "x\n"}, "dev")
    _run(root, "checkout", "-q", "-b", "candidate")
    p1 = _commit(root, {"src/b.py": "b\n"}, "first member")
    _run(root, "checkout", "-q", "-b", "member", dev)
    p2 = _commit(root, {"src/c.py": "c\n"}, "second member")
    _run(root, "checkout", "-q", "candidate")
    _run(root, "merge", "-q", "--no-ff", "-m", "clean", p2)
    clean = _run(root, "rev-parse", "HEAD")
    _run(root, "reset", "-q", "--hard", p1)
    _run(root, "merge", "-q", "--no-ff", "--no-commit", p2)
    (root / "apps/tldw-frontend/x.ts").write_text("laundered\n", encoding="utf-8")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "evil")
    evil = _run(root, "rev-parse", "HEAD")
    _run(root, "checkout", "-q", "-b", "other", dev)
    p3 = _commit(root, {"src/b.py": "different\n"}, "conflicts with the first member")
    _run(root, "checkout", "-q", "candidate")
    _run(root, "reset", "-q", "--hard", p1)
    subprocess.run([GIT, "-C", str(root), "merge", "-q", "--no-ff", p3], capture_output=True, check=False)  # nosec B603
    (root / "src/b.py").write_text("resolved by hand\n", encoding="utf-8")
    _run(root, "add", "-A")
    _run(root, "commit", "-q", "-m", "resolved")
    conflicted = _run(root, "rev-parse", "HEAD")
    return {"path": str(root), "dev": dev, "p1": p1, "p2": p2, "p3": p3, "clean": clean, "evil": evil,
            "conflicted": conflicted}


@needs_merge_tree
def test_the_clean_merge_of_its_parents_passes(repo):
    assert batch_trees.merge_problems(repo["path"], [(repo["clean"], repo["p1"], repo["p2"])]) == []


@needs_merge_tree
def test_a_merge_with_the_right_parents_and_an_extra_change_is_caught(repo):
    problems = batch_trees.merge_problems(repo["path"], [(repo["evil"], repo["p1"], repo["p2"])])
    assert len(problems) == 1 and "is not the clean merge of its parents" in problems[0]


@needs_merge_tree
def test_a_merge_whose_parents_conflict_is_caught(repo):
    problems = batch_trees.merge_problems(repo["path"], [(repo["conflicted"], repo["p1"], repo["p3"])])
    assert len(problems) == 1 and "could not be merged cleanly" in problems[0]


@needs_merge_tree
def test_claimed_parents_must_be_the_merges_own(repo):
    problems = batch_trees.merge_problems(repo["path"], [(repo["clean"], repo["p2"], repo["p1"])])
    assert len(problems) == 1 and "its parents are not" in problems[0]


def test_a_malformed_triple_fails_closed():
    assert batch_trees.merge_problems("/nonexistent", [("x", "y", "z")]) == ["merge x: not a commit SHA triple"]


def _fake_git(tip: str, fail_clone: bool = False):
    calls = []

    def git(args: list[str]) -> str:
        calls.append(args)
        if args[0] == "clone":
            if fail_clone:
                raise batch_trees.TreeCheckError("git clone failed (128): repository not found")
            return ""
        if args[2] == "rev-parse" and args[3].startswith("refs/heads/"):
            return tip + "\n"
        raise AssertionError(args)

    return git, calls


def test_candidate_problems_clones_blobless_and_refuses_a_moved_branch(tmp_path):
    git, calls = _fake_git("e" * 40)
    problems = batch_trees.candidate_problems("https://github.com/o/r.git", "queue/batch", "c" * 40, [], git=git,
                                              workdir=str(tmp_path))
    assert problems == ["queue/batch is at eeeeeeeeee, not at the candidate cccccccccc"]
    clone = calls[0]
    assert clone[:8] == ["clone", "--quiet", "--bare", "--filter=blob:none", "--single-branch", "--no-tags",
                         "--branch", "queue/batch"]
    assert "--depth" not in " ".join(clone), "the full history: merge-tree needs every merge base"


def test_candidate_problems_fails_closed_when_the_clone_fails(tmp_path):
    git, _ = _fake_git("c" * 40, fail_clone=True)
    problems = batch_trees.candidate_problems("https://github.com/o/r.git", "queue/batch", "c" * 40, [], git=git,
                                              workdir=str(tmp_path))
    assert len(problems) == 1 and "could not be read" in problems[0]


@pytest.mark.parametrize(("url", "branch", "candidate"), [
    ("https://github.com/o/r.git", "dev", "c" * 40),
    ("https://github.com/o/r.git", "queue/batch --upload-pack=x", "c" * 40),
    ("https://github.com/o/r.git", "queue/batch", "not-a-sha"),
    ("file:///etc", "queue/batch", "c" * 40),
])
def test_candidate_problems_refuses_malformed_inputs_without_running_git(tmp_path, url, branch, candidate):
    git, calls = _fake_git("c" * 40)
    assert batch_trees.candidate_problems(url, branch, candidate, [], git=git, workdir=str(tmp_path))
    assert calls == []
