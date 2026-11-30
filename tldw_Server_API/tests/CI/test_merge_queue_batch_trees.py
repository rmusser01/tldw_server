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


@needs_merge_tree
def test_a_merge_with_a_third_parent_is_caught(repo, tmp_path):
    """M11: `merge^1 merge^2` alone would pass an octopus merge that brings in a third head."""
    root = Path(repo["path"])
    _run(root, "checkout", "-q", "-b", "third", repo["dev"])
    p4 = _commit(root, {"src/d.py": "d\n"}, "a third head")
    _run(root, "checkout", "-q", "candidate")
    _run(root, "reset", "-q", "--hard", repo["p1"])
    _run(root, "merge", "-q", "--no-ff", "-m", "octopus", repo["p2"], p4)
    octopus = _run(root, "rev-parse", "HEAD")
    problems = batch_trees.merge_problems(repo["path"], [(octopus, repo["p1"], repo["p2"])])
    assert len(problems) == 1 and "its parents are not exactly" in problems[0]


@needs_merge_tree
def test_attributes_in_the_candidate_never_change_the_re_merge(tmp_path):
    """M11: a `merge=union` attribute makes a conflicting merge look clean. The re-merge reads no attributes
    (no file, no tree), so such a merge is a conflict, as on GitHub, which applies no merge driver."""
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-q", "-b", "dev")
    _commit(root, {".gitattributes": "notes.txt merge=union\n", "notes.txt": "base\n"}, "dev")
    _run(root, "checkout", "-q", "-b", "one")
    one = _commit(root, {"notes.txt": "base\none\n"}, "one")
    _run(root, "checkout", "-q", "-b", "two", "dev")
    two = _commit(root, {"notes.txt": "base\ntwo\n"}, "two")
    _run(root, "checkout", "-q", "one")
    _run(root, "merge", "-q", "--no-ff", "-m", "union", two)  # clean here: the worktree's union driver
    merge = _run(root, "rev-parse", "HEAD")
    bare = tmp_path / "bare.git"
    subprocess.run([GIT, "clone", "-q", "--bare", str(root), str(bare)], check=True, capture_output=True)  # nosec B603
    problems = batch_trees.merge_problems(str(bare), [(merge, one, two)])
    assert len(problems) == 1 and "its parents conflict" in problems[0]


def test_every_git_command_runs_with_pinned_configuration(monkeypatch):
    seen = {}

    def fake_run(argv, **kwargs):
        seen.update(argv=argv, env=kwargs["env"], timeout=kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")

    monkeypatch.setattr(batch_trees.subprocess, "run", fake_run)
    assert batch_trees.run_git(["--version"], timeout=7) == "ok"
    env = seen["env"]
    assert (env["GIT_CONFIG_NOSYSTEM"], env["GIT_CONFIG_GLOBAL"], env["GIT_TERMINAL_PROMPT"]) == ("1", os.devnull, "0")
    pinned = {env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"]))}
    assert pinned == {"core.attributesFile": os.devnull, "attr.tree": batch_trees.EMPTY_TREE}
    assert seen["timeout"] == 7


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired(["git"], 1), FileNotFoundError("git")],
                         ids=["timeout", "no-git"])
def test_a_git_that_hangs_or_is_missing_is_could_not_check(monkeypatch, failure):
    """M1, M2: neither escapes as anything but TreeCheckError, which callers file as "could not check"."""
    def fake_run(argv, **kwargs):
        raise failure

    monkeypatch.setattr(batch_trees.subprocess, "run", fake_run)
    with pytest.raises(batch_trees.TreeCheckError) as caught:
        batch_trees.run_git(["clone"])
    assert caught.value.returncode is None


def test_bounded_gives_each_command_what_is_left_and_stops_when_it_is_spent():
    clock = iter([0.0, 10.0, 250.0, 301.0])
    timeouts = []

    def git(args, timeout=None):
        timeouts.append(timeout)
        return ""

    run = batch_trees.bounded(git, 300.0, clock=lambda: next(clock))
    run(["a"])
    run(["b"])
    with pytest.raises(batch_trees.TreeCheckError) as spent:
        run(["c"])
    assert "used up its 300s" in str(spent.value) and spent.value.returncode is None
    assert timeouts == [batch_trees.GIT_TIMEOUT_S, 50.0]


def test_a_merge_tree_error_other_than_a_conflict_is_could_not_check():
    """A lazy blob fetch that hit the network (exit 128) says nothing about the merge."""
    merge, first, second = "a" * 40, "b" * 40, "c" * 40

    def git(args, timeout=None):
        if "merge-tree" in args:
            raise batch_trees.TreeCheckError("git -C repo merge-tree failed (128): fetch failed", 128)
        return f"{first}\n{second}\n" if args[-1].endswith("^@") else "t" * 40

    with pytest.raises(batch_trees.TreeCheckError):
        batch_trees.merge_problems("repo", [(merge, first, second)], git)


def test_a_malformed_triple_fails_closed():
    assert batch_trees.merge_problems("/nonexistent", [("x", "y", "z")]) == ["merge x: not a commit SHA triple"]


def _fake_git(tip: str, fail_clone: bool = False):
    calls = []

    def git(args: list[str], timeout: float | None = None) -> str:
        calls.append(args)
        if args[0] == "clone":
            if fail_clone:
                raise batch_trees.TreeCheckError("git clone failed (128): repository not found")
            return ""
        if args[2] == "rev-parse" and args[3].startswith("refs/heads/"):
            return tip + "\n"
        raise AssertionError(args)

    return git, calls


def test_candidate_problems_clones_blobless_and_a_moved_branch_was_not_checked(tmp_path):
    """The branch moved after it was read (a racing rebuild): that candidate was not checked at all."""
    git, calls = _fake_git("e" * 40)
    with pytest.raises(batch_trees.TreeCheckError, match="queue/batch is at eeeeeeeeee, not at the candidate"):
        batch_trees.candidate_problems("https://github.com/o/r.git", "queue/batch", "c" * 40, [], git=git,
                                       workdir=str(tmp_path))
    clone = calls[0]
    assert clone[:8] == ["clone", "--quiet", "--bare", "--filter=blob:none", "--single-branch", "--no-tags",
                         "--branch", "queue/batch"]
    assert "--depth" not in " ".join(clone), "the full history: merge-tree needs every merge base"


def test_a_clone_that_fails_is_could_not_check_never_clean(tmp_path):
    git, _ = _fake_git("c" * 40, fail_clone=True)
    with pytest.raises(batch_trees.TreeCheckError, match="repository not found"):
        batch_trees.candidate_problems("https://github.com/o/r.git", "queue/batch", "c" * 40, [], git=git,
                                       workdir=str(tmp_path))


@pytest.mark.parametrize(("branch", "candidate"), [
    ("dev", "c" * 40), ("queue/batch --upload-pack=x", "c" * 40), ("queue/batch", "not-a-sha"),
])
def test_candidate_problems_refuses_malformed_inputs_without_running_git(tmp_path, branch, candidate):
    git, calls = _fake_git("c" * 40)
    assert batch_trees.candidate_problems("https://github.com/o/r.git", branch, candidate, [], git=git,
                                          workdir=str(tmp_path))
    assert calls == []


def test_a_clone_url_off_github_is_refused_without_running_git(tmp_path):
    git, calls = _fake_git("c" * 40)
    with pytest.raises(batch_trees.TreeCheckError, match="malformed"):
        batch_trees.candidate_problems("file:///etc", "queue/batch", "c" * 40, [], git=git, workdir=str(tmp_path))
    assert calls == []
