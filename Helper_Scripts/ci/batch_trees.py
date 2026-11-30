#!/usr/bin/env python3
"""Prove that every merge on a merge queue batch candidate is the clean merge of its two parents (TASK-15790).

The queue builds each merge commit with GitHub's merges API, so its tree is exactly what merging its two
parents gives. A merge commit pushed by hand to `queue/batch` could carry more: extra changes in a
merge with the right parents (an "evil merge"). A parents-only check misses that, and so does the license
gate, which skips the owner's members. Both the license gate's batch mode and the queue's landing
checks therefore re-merge every pair with `git merge-tree --write-tree` and require the result to be
the merge commit's tree, failing closed on any difference, conflict or error.

The history comes from a blobless clone of the candidate's branch (`--filter=blob:none`): every commit
and tree, no file contents up front. merge-tree fetches the few blobs it needs from the same remote.
"""

from __future__ import annotations

import os
import re

# subprocess runs only `git`, with fixed argv lists and never a shell.
import subprocess  # nosec B404
import tempfile
from collections.abc import Callable, Iterable

SHA = re.compile(r"[0-9a-f]{40}")
BRANCH = re.compile(r"queue/[A-Za-z0-9._/-]{1,100}")


class TreeCheckError(RuntimeError):
    """A git command failed; the candidate is never taken as clean."""


Git = Callable[[list[str]], str]


def run_git(args: list[str]) -> str:
    """Run git and return its stdout; raise TreeCheckError on a non-zero exit."""
    # Fixed argv: `git <args>`; every argument is a constant, a validated SHA, ref or URL, or a temp path.
    proc = subprocess.run(["git", *args], capture_output=True, text=True, check=False,  # nosec B603 B607
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if proc.returncode != 0:
        raise TreeCheckError(f"git {' '.join(args[:3])} failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    return proc.stdout


def merge_problems(repo: str, merges: Iterable[tuple[str, str, str]], git: Git = run_git) -> list[str]:
    """Check each (merge, first parent, second parent) in a repository that has their history.

    Args:
        repo: The repository (a bare clone is enough).
        merges: The merge commits to check, with their parents.
        git: Runs git (injected by tests).

    Returns:
        One line per merge that is not exactly the clean merge of its parents; empty when all are.
    """
    problems: list[str] = []
    for merge, first, second in merges:
        if not all(SHA.fullmatch(sha or "") for sha in (merge, first, second)):
            problems.append(f"merge {str(merge)[:10]}: not a commit SHA triple")
            continue
        try:
            parents = git(["-C", repo, "rev-parse", f"{merge}^1", f"{merge}^2"]).split()
            actual = git(["-C", repo, "rev-parse", f"{merge}^{{tree}}"]).strip()
            # Exit 1 means the parents conflict; the API never makes such a merge.
            expected = git(["-C", repo, "merge-tree", "--write-tree", first, second]).splitlines()[0].strip()
        except (TreeCheckError, IndexError) as exc:
            problems.append(f"merge {merge[:10]}: its parents could not be merged cleanly ({exc})")
            continue
        if parents != [first, second]:
            problems.append(f"merge {merge[:10]}: its parents are not {first[:10]} and {second[:10]}")
        elif expected != actual:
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
                       git: Git = run_git, workdir: str | None = None) -> list[str]:
    """Clone a candidate branch blobless and check that its tip and every merge are what the queue built.

    Args:
        url: The repository's clone URL (public; no credentials).
        branch: The candidate branch (`queue/...`).
        candidate: The commit the branch must point at.
        merges: Every merge on the candidate's first-parent chain, with its parents.
        git: Runs git (injected by tests).
        workdir: Where to clone (default: a fresh temporary directory).

    Returns:
        The problems found; empty when the candidate is exactly the clean merges it claims.
    """
    if not BRANCH.fullmatch(branch) or not SHA.fullmatch(candidate):
        return ["the branch or candidate to check is malformed"]
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        repo = os.path.join(tmp, "candidate.git")
        try:
            tip = clone(url, branch, repo, git)
        except TreeCheckError as exc:
            return [f"the candidate's history could not be read: {exc}"]
        if tip != candidate:
            return [f"{branch} is at {tip[:10]}, not at the candidate {candidate[:10]}"]
        return merge_problems(repo, merges, git)
