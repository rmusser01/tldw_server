#!/usr/bin/env python3
"""Prove that every merge on a merge queue batch candidate is the clean merge of its two parents (TASK-15790).

The queue builds each merge commit with GitHub's merges API, so its tree is exactly what merging its two
parents gives. A merge commit pushed by hand to `queue/batch` could carry more: extra changes in a
merge with the right parents (an "evil merge"). A parents-only check misses that, and so does the license
gate, which skips the owner's members. Both the license gate's batch mode and the queue's landing
checks therefore re-merge every pair with `git merge-tree --write-tree` and require the result to be
the merge commit's tree.

Two kinds of answer, kept apart:

- a *mismatch* (returned as a problem line): the candidate is not what the queue built. Wrong or extra
  parents, parents that conflict, or a tree the parents do not give. The caller fails closed for good.
- *could not check* (TreeCheckError raised): git failed, timed out or is missing, or the clone or a lazy
  blob fetch hit the network. Nothing is known about the candidate; the caller tries again later and
  never takes it as clean meanwhile.

The history comes from a blobless clone of the candidate's branch (`--filter=blob:none`): every commit
and tree, no file contents up front. merge-tree fetches the few blobs it needs from the same remote.
"""

from __future__ import annotations

import os
import re

# subprocess runs only `git`, with fixed argv lists and never a shell.
import subprocess  # nosec B404
import tempfile
import time
from collections.abc import Callable, Iterable
from typing import Protocol

SHA = re.compile(r"[0-9a-f]{40}")
BRANCH = re.compile(r"queue/[A-Za-z0-9._/-]{1,100}")
# The longest any one git command may run.
GIT_TIMEOUT_S = 120.0
# The longest one candidate's whole check may run: the clone and every re-merge. The queue kick's
# timeout budget counts it (test_merge_queue_batch_workflows.py).
TREE_BUDGET_S = 300.0
# git's well-known empty tree: attributes are read from it, so none apply.
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
# Every git command runs with this configuration only: no system or global file (a runner's or a
# person's settings must not change what a merge gives), and no attributes from any file or tree.
# GitHub's merges API applies no merge driver, and dev's .gitattributes sets none; the merge here
# must not apply one either.
GIT_ENV = {
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "core.attributesFile",
    "GIT_CONFIG_VALUE_0": os.devnull,
    "GIT_CONFIG_KEY_1": "attr.tree",
    "GIT_CONFIG_VALUE_1": EMPTY_TREE,
}


class TreeCheckError(RuntimeError):
    """git failed, timed out or could not run: the candidate could not be checked (never taken as clean).

    Attributes:
        returncode: git's exit status, or None when it did not exit on its own (a timeout, no git).
    """

    def __init__(self, message: str, returncode: int | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode


class Git(Protocol):
    """Runs `git <args>` and returns its stdout; raises TreeCheckError on failure. Injected by tests."""

    def __call__(self, args: list[str], timeout: float = GIT_TIMEOUT_S) -> str: ...


def run_git(args: list[str], timeout: float = GIT_TIMEOUT_S) -> str:
    """Run git and return its stdout.

    Raises:
        TreeCheckError: git exited non-zero (with its exit status), timed out, or could not be started.
    """
    try:
        # Fixed argv: `git <args>`; every argument is a constant, a validated SHA, ref or URL, or a temp path.
        proc = subprocess.run(["git", *args], capture_output=True, text=True, check=False,  # nosec B603 B607
                              env={**os.environ, **GIT_ENV}, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise TreeCheckError(f"git {' '.join(args[:3])} timed out after {timeout:.0f}s") from exc
    except OSError as exc:
        raise TreeCheckError(f"git could not be run: {exc}") from exc
    if proc.returncode != 0:
        raise TreeCheckError(f"git {' '.join(args[:3])} failed ({proc.returncode}): {proc.stderr.strip()[:300]}",
                             proc.returncode)
    return proc.stdout


def bounded(git: Git, budget_s: float = TREE_BUDGET_S, clock: Callable[[], float] = time.monotonic) -> Git:
    """`git` with one deadline for every command it runs: each gets at most the time that is left.

    Raises (from the returned callable):
        TreeCheckError: The budget is spent.
    """
    deadline = clock() + budget_s

    def call(args: list[str], timeout: float = GIT_TIMEOUT_S) -> str:
        left = deadline - clock()
        if left <= 0:
            raise TreeCheckError(f"the tree check used up its {budget_s:.0f}s")
        return git(args, timeout=min(timeout, left))

    return call


def merge_problems(repo: str, merges: Iterable[tuple[str, str, str]], git: Git = run_git) -> list[str]:
    """Check each (merge, first parent, second parent) in a repository that has their history.

    Args:
        repo: The repository (a bare clone is enough).
        merges: The merge commits to check, with their parents.
        git: Runs git (injected by tests).

    Returns:
        One line per merge that is not exactly the clean merge of exactly these two parents; empty when
        all are.

    Raises:
        TreeCheckError: git could not answer (see the module docstring); nothing is known.
    """
    problems: list[str] = []
    for merge, first, second in merges:
        if not all(SHA.fullmatch(sha or "") for sha in (merge, first, second)):
            problems.append(f"merge {str(merge)[:10]}: not a commit SHA triple")
            continue
        # `^@` lists every parent: exactly these two, in this order.
        parents = git(["-C", repo, "rev-parse", f"{merge}^@"]).split()
        if parents != [first, second]:
            problems.append(f"merge {merge[:10]}: its parents are not exactly {first[:10]} and {second[:10]}")
            continue
        actual = git(["-C", repo, "rev-parse", f"{merge}^{{tree}}"]).strip()
        try:
            out = git(["-C", repo, "merge-tree", "--write-tree", first, second])
        except TreeCheckError as exc:
            if exc.returncode != 1:
                raise
            # Exit 1 is merge-tree's answer that the parents conflict; the API never makes such a merge.
            problems.append(f"merge {merge[:10]}: its parents conflict, so it could not be merged cleanly")
            continue
        expected = out.splitlines()[0].strip() if out.strip() else ""
        if not SHA.fullmatch(expected):
            raise TreeCheckError(f"merge-tree printed no tree for merge {merge[:10]}")
        if expected != actual:
            problems.append(f"merge {merge[:10]} is not the clean merge of its parents: it carries other changes")
    return problems


def clone(url: str, branch: str, repo: str, git: Git = run_git) -> str:
    """Clone one branch's full history blobless into `repo` (bare) and return the branch's tip.

    Raises:
        TreeCheckError: The branch or URL is malformed, or git failed.
    """
    if not BRANCH.fullmatch(branch) or not url.startswith("https://github.com/"):
        raise TreeCheckError("the branch or URL to clone is malformed")
    git(["clone", "--quiet", "--bare", "--filter=blob:none", "--single-branch", "--no-tags",
         "--branch", branch, url, repo])
    return git(["-C", repo, "rev-parse", f"refs/heads/{branch}"]).strip()


def candidate_problems(url: str, branch: str, candidate: str, merges: list[tuple[str, str, str]],
                       git: Git = run_git, workdir: str | None = None, budget_s: float = TREE_BUDGET_S) -> list[str]:
    """Clone a candidate branch blobless and check that its tip and every merge are what the queue built.

    Args:
        url: The repository's clone URL (public; no credentials).
        branch: The candidate branch (`queue/...`).
        candidate: The commit the branch must point at.
        merges: Every merge on the candidate's first-parent chain, with its parents.
        git: Runs git (injected by tests).
        workdir: Where to clone (default: a fresh temporary directory).
        budget_s: The time the clone and every re-merge may take together.

    Returns:
        The mismatches found; empty when the candidate is exactly the clean merges it claims.

    Raises:
        TreeCheckError: The candidate could not be checked (the clone failed, the branch is no longer at
            the candidate, git timed out, the budget ran out). Try again later; never take the candidate
            as clean.
    """
    if not BRANCH.fullmatch(branch) or not SHA.fullmatch(candidate):
        return ["the branch or candidate to check is malformed"]
    git = bounded(git, budget_s)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        repo = os.path.join(tmp, "candidate.git")
        tip = clone(url, branch, repo, git)
        if tip != candidate:
            # The branch moved after it was read (a racing rebuild, or a push): this candidate was not
            # checked, and the caller's next read of the branch decides what happens to it.
            raise TreeCheckError(f"{branch} is at {tip[:10]}, not at the candidate {candidate[:10]}")
        return merge_problems(repo, merges, git)
