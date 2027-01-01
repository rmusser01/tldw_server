#!/usr/bin/env python3
"""The frontend license gate's batch mode: one status for a merge queue batch candidate (TASK-15790).

Spec: Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md, section 6.

The batch PR is opened by the queue's token, so the PR author the audit job would judge is
`github-actions[bot]`, not the people whose changes the candidate carries. This mode judges each member
instead, with that member's own author:

- `resolve` checks the batch PR (open, into dev, from `queue/batch` in this repository, opened by the
  queue's token, at the head the queue asked about). It then walks the candidate's first-parent chain
  down to dev's tip. Every commit on that chain must be a merge whose second parent is the head of exactly
  one open PR into dev from this repository; that PR's author owns the merge. A chain that does not reach
  dev's tip within MAX_MEMBERS merges fails closed. It writes HEAD_SHA, STATUS_CONTEXT and the members
  file to GITHUB_ENV.
- `evaluate` clones the candidate's full history blobless. It requires every member's merge to be the
  clean merge of its two parents (`batch_trees`): a hand-made merge with the right parents can carry
  nothing extra, for the owner's members too. It then diffs each merge against its first parent, exactly
  the paths that member brought in, and judges them with `check_frontend_license_gate.evaluate` and the
  member's author. Any blocked path, any tree mismatch, or any error fails. When git could not check
  the candidate at all (the clone or a blob fetch failed, or git timed out: `batch_trees.TreeCheckError`),
  the verdict is `unchecked` and nothing is published: the status stays pending, and the queue dispatches
  this mode again once it is stale. One unchecked run therefore fails nothing; a second one in a row
  for the same candidate uses up the queue's dispatches (merge_queue_batch.LICENSE_DISPATCH_CAP), and the
  members go through the queue alone.

Run from a checkout of dev (the workflow's trusted policy checkout):
`python3 -m Helper_Scripts.ci.license_gate_batch resolve|evaluate`.
"""

from __future__ import annotations

import json
import os
import re

# subprocess runs only `gh`, with a fixed argv list and never a shell (git runs through batch_trees).
import subprocess  # nosec B404
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Callable

from Helper_Scripts.ci import batch_trees
from Helper_Scripts.ci.check_frontend_license_gate import evaluate as evaluate_paths

BATCH_BRANCH = "queue/batch"
BASE = "dev"
QUEUE_BOT_LOGIN = "github-actions[bot]"
MAX_MEMBERS = 6
NUMBER = re.compile(r"[1-9][0-9]{0,9}")
SHA = re.compile(r"[0-9a-f]{40}")
# The same login pattern as the dispatch job's resolve step.
LOGIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,38}(\[bot\])?")


class BatchLicenseError(RuntimeError):
    """The batch cannot be judged; the status is never success."""


@dataclass(frozen=True)
class MemberChange:
    """One member's merge on the candidate's first-parent chain.

    Attributes:
        number: The member PR.
        author: Its author's login.
        merge: The merge commit that brought it in.
        first_parent: That merge's first parent (the candidate before it).
        head: The member's head (the merge's second parent).
    """

    number: int
    author: str
    merge: str
    first_parent: str
    head: str


def _gh_api(path: str) -> object:
    """GET one REST path with the gh CLI."""
    # Fixed argv: `gh api <path>`; path is built from validated values only.
    proc = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=False)  # nosec B603 B607
    if proc.returncode != 0:
        raise BatchLicenseError(f"gh api {path} failed: {proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout)


def resolve(api: Callable[[str], object], repo: str, pr_input: str, head_input: str) -> tuple[str, list[MemberChange]]:
    """Check the batch PR and find every member on its candidate (see the module docstring).

    Args:
        api: GETs a REST path and returns the decoded JSON.
        repo: `owner/name`.
        pr_input: The dispatch's `pr` input.
        head_input: The dispatch's `head` input: the candidate the queue asked about.

    Returns:
        The candidate SHA and its members, oldest merge first.

    Raises:
        BatchLicenseError: Anything does not hold.
    """
    if not NUMBER.fullmatch(pr_input or ""):
        raise BatchLicenseError("the pr input is not a pull request number")
    if not SHA.fullmatch(head_input or ""):
        raise BatchLicenseError("the head input is not a commit SHA")
    pull = api(f"repos/{repo}/pulls/{pr_input}")
    if not isinstance(pull, dict) or str(pull.get("number")) != pr_input:
        raise BatchLicenseError("GitHub returned a different pull request")
    head = pull.get("head") or {}
    if (pull.get("state") != "open" or (pull.get("base") or {}).get("ref") != BASE
            or head.get("ref") != BATCH_BRANCH or (head.get("repo") or {}).get("full_name") != repo
            or (pull.get("user") or {}).get("login") != QUEUE_BOT_LOGIN):
        raise BatchLicenseError("the pull request is not the merge queue's open batch PR into dev")
    if head.get("sha") != head_input:
        raise BatchLicenseError("the batch PR's head is not the candidate the queue asked about")
    base = ((api(f"repos/{repo}/git/ref/heads/{BASE}") or {}).get("object") or {}).get("sha")
    if not SHA.fullmatch(str(base or "")):
        raise BatchLicenseError("dev's tip is not a commit SHA")

    chain: list[tuple[str, str, str]] = []
    sha = head_input
    while sha != base:
        if len(chain) >= MAX_MEMBERS:
            raise BatchLicenseError(f"the candidate's first-parent chain does not reach dev within {MAX_MEMBERS} merges")
        commit = api(f"repos/{repo}/git/commits/{sha}") or {}
        parents = [str(p.get("sha") or "") for p in commit.get("parents") or []]
        if len(parents) != 2 or not all(SHA.fullmatch(p) for p in parents):
            raise BatchLicenseError(f"commit {sha[:10]} on the candidate's chain is not a two-parent merge")
        chain.append((sha, parents[0], parents[1]))
        sha = parents[0]
    if not chain:
        raise BatchLicenseError("the candidate is dev itself")

    members: list[MemberChange] = []
    for merge, first_parent, member_head in reversed(chain):
        pulls = api(f"repos/{repo}/commits/{member_head}/pulls") or []
        owners = [p for p in pulls if isinstance(p, dict) and p.get("state") == "open"
                  and (p.get("base") or {}).get("ref") == BASE and (p.get("head") or {}).get("sha") == member_head
                  and ((p.get("head") or {}).get("repo") or {}).get("full_name") == repo]
        if len(owners) != 1:
            raise BatchLicenseError(f"merge {merge[:10]} does not bring in the head of exactly one open PR into dev")
        author = str((owners[0].get("user") or {}).get("login") or "")
        if not LOGIN.fullmatch(author):
            raise BatchLicenseError(f"PR #{owners[0].get('number')}'s author is not a well-formed login")
        members.append(MemberChange(int(owners[0]["number"]), author, merge, first_parent, member_head))
    return head_input, members


def judge(members: list[MemberChange], owner: str, paths_of: Callable[[MemberChange], list[str]]) -> list[str]:
    """Judge each member's own paths with its own author.

    Args:
        members: The members, from `resolve`.
        owner: The repository owner.
        paths_of: The paths a member's merge changed against its first parent.

    Returns:
        One line per blocked path, `#<pr> <author>: <path>`; empty when every member passes.
    """
    blocked: list[str] = []
    for member in members:
        if member.author.casefold() == owner.casefold():
            continue  # evaluate() allows the owner without reading paths, as the audit job does
        blocked += [f"#{member.number} {member.author}: {ascii(path)}"
                    for path in evaluate_paths(author=member.author, owner=owner, paths=paths_of(member))]
    return blocked


def _git(args: list[str], timeout: float = batch_trees.GIT_TIMEOUT_S) -> str:
    """Run git (batch_trees.run_git); a failure raises batch_trees.TreeCheckError."""
    return batch_trees.run_git(args, timeout=timeout)


def _git_paths(repo: str, member: MemberChange, git: batch_trees.Git) -> list[str]:
    """The paths a member's merge changed against its first parent: exactly what it brought in."""
    out = git(["-C", repo, "--no-pager", "diff", "--name-only", "-z", "--no-renames", "--no-ext-diff",
               "--no-textconv", member.first_parent, member.merge, "--"])
    return [path for path in out.split("\0") if path]


def evaluate_candidate(repo_name: str, candidate: str, members: list[MemberChange], owner: str,
                       git: batch_trees.Git | None = None, workdir: str | None = None) -> list[str]:
    """Everything that blocks the candidate; empty when it passes (see the module docstring).

    The candidate's full history is cloned blobless. Its tip must be the candidate, and every member's
    merge must be the clean merge of its two parents (batch_trees), so the diffs judged below are exactly
    what each member brought in: no path can hide in a hand-made merge, the owner's included.

    Raises:
        batch_trees.TreeCheckError: git could not check the candidate (it failed, timed out, or the whole
            check used up batch_trees.TREE_BUDGET_S).
    """
    git = batch_trees.bounded(git or _git)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        repo = os.path.join(tmp, "candidate.git")
        tip = batch_trees.clone(f"https://github.com/{repo_name}.git", BATCH_BRANCH, repo, git)
        if tip != candidate:
            return [f"{BATCH_BRANCH} moved away from the candidate while it was judged"]
        problems = batch_trees.merge_problems(repo, [(m.merge, m.first_parent, m.head) for m in members], git)
        if problems:
            return problems
        return judge(members, owner, lambda member: _git_paths(repo, member, git))


def _append(name: str, lines: list[str]) -> None:
    target = os.environ.get(name)
    if not target:
        raise BatchLicenseError(f"{name} is not set")
    with open(target, "a", encoding="utf-8") as fh:
        fh.writelines(f"{line}\n" for line in lines)


def _members_file() -> str:
    return os.path.join(os.environ.get("RUNNER_TEMP") or ".", "license-gate-batch-members.json")


def main(argv: list[str] | None = None) -> int:
    """`resolve` or `evaluate`, as the workflow's steps call them."""
    args = sys.argv[1:] if argv is None else argv
    repo = os.environ.get("STATUS_REPOSITORY", "")
    if args == ["resolve"]:
        try:
            candidate, members = resolve(_gh_api, repo, os.environ.get("PR_INPUT", ""), os.environ.get("HEAD_INPUT", ""))
        except BatchLicenseError as exc:
            print(f"::error::{exc}")
            return 1
        path = _members_file()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump([asdict(m) for m in members], fh)
        # Every value matched a pattern that admits no newline, so each line sets one variable.
        _append("GITHUB_ENV", [f"HEAD_SHA={candidate}", f"STATUS_CONTEXT=frontend-license-policy/trusted/{BASE}",
                               f"BATCH_MEMBERS_FILE={path}"])
        print(f"batch candidate {candidate[:10]}: " + ", ".join(f"#{m.number} by {m.author}" for m in members))
        return 0
    if args == ["evaluate"]:
        verdict = "failure"
        try:
            with open(os.environ.get("BATCH_MEMBERS_FILE") or _members_file(), encoding="utf-8") as fh:
                members = [MemberChange(**m) for m in json.load(fh)]
            candidate = os.environ.get("HEAD_SHA", "")
            if not SHA.fullmatch(candidate):
                raise BatchLicenseError("HEAD_SHA is not a commit SHA")
            blocked = evaluate_candidate(repo, candidate, members, os.environ.get("REPOSITORY_OWNER", ""),
                                         workdir=os.environ.get("RUNNER_TEMP") or None)
            if blocked:
                print("frontend license gate: protected changes are frozen", file=sys.stderr)
                for line in blocked:
                    print(f"- {line}", file=sys.stderr)
            else:
                verdict = "success"
                print("frontend license gate: every member allowed")
        except batch_trees.TreeCheckError as exc:
            # Nothing is known about the candidate: publish nothing (the publish step skips `unchecked`),
            # so the status stays pending and goes stale, and the queue dispatches this mode again.
            verdict = "unchecked"
            print(f"::error::the candidate could not be checked, so no result is published: {exc}")
        except (BatchLicenseError, OSError, ValueError, TypeError) as exc:
            print(f"::error::{exc}")
        _append("GITHUB_OUTPUT", [f"verdict={verdict}"])
        return 0 if verdict == "success" else 1
    print("usage: python3 -m Helper_Scripts.ci.license_gate_batch resolve|evaluate", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
