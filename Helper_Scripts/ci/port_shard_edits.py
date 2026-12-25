#!/usr/bin/env python3
"""Port a branch's ci.yml shard path edits into tldw_Server_API/tests/full_suite_shards.yml.

After the cutover, ci.yml no longer lists what each full-suite shard selects. A branch cut before it
that adds a test to a shard edits ``paths`` in ci.yml, which now conflicts. This rebuilds the branch
on ``--base`` as a linear history without a commit touching ``.github/workflows``: the merge queue
evicts a branch whose rebase GitHub refuses for workflow permissions and never tries a merge.

    python Helper_Scripts/ci/port_shard_edits.py <branch> [--base origin/dev]

It works in a temporary worktree and never moves ``<branch>``. On success it creates
``port/<branch>`` and prints the push command; it pushes nothing. Exit 0 means ported or nothing to
do, 3 means the branch needs a person (the reasons are printed).
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess  # nosec B404 - runs fixed git commands on the caller's own repository.
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Helper_Scripts.ci import check_shard_coverage  # noqa: E402 -- needs the repo root added just above.
from Helper_Scripts.ci.full_suite_shards import (  # noqa: E402 -- needs the repo root added just above.
    DEFAULT_CI_FILE,
    DEFAULT_SHARDS_FILE,
    ShardsError,
    full_suite_jobs,
    load_text,
    yaml_scalar,
)

DATA_COMMIT_MESSAGE = "Move shard selections to full_suite_shards.yml"


@dataclass
class Deltas:
    """Arguments each shard gains or loses, and the changes that need a person."""

    adds: dict[str, list[str]] = field(default_factory=dict)
    removes: dict[str, list[str]] = field(default_factory=dict)
    manual: list[str] = field(default_factory=list)


class PortResult(NamedTuple):
    status: Literal["ported", "manual", "nothing"]
    reasons: list[str]
    port_branch: str | None
    original_sha: str


def _rows(doc: dict) -> dict[str, dict[str, list[str]]]:
    return {
        job: {
            row["name"]: list(dict.fromkeys(str(row.get("paths", "")).split()))
            for row in doc["jobs"][job]["strategy"]["matrix"]["shard"]
        }
        for job in full_suite_jobs(doc)
    }


def _without_paths(doc: dict) -> dict:
    doc = copy.deepcopy(doc)
    for job in full_suite_jobs(doc):
        for row in doc["jobs"][job]["strategy"]["matrix"]["shard"]:
            row.pop("paths", None)
    return doc


def path_deltas(base_ci_doc: dict, head_ci_doc: dict) -> Deltas:
    """Return what the branch changed in shard ``paths`` between two pre-cutover ci.yml docs.

    A change is ported only when every job that runs the shard gains or loses the same arguments.
    """
    deltas = Deltas()
    base, head = _rows(base_ci_doc), _rows(head_ci_doc)
    if set(base) != set(head) or any(set(base[job]) != set(head[job]) for job in base):
        deltas.manual.append("full-suite rows were added, removed or renamed")
        return deltas
    if _without_paths(base_ci_doc) != _without_paths(head_ci_doc):
        deltas.manual.append("ci.yml changes more than shard paths")
    for name in dict.fromkeys(name for job in base for name in base[job]):
        changes = {}
        for job in (job for job in base if name in base[job]):
            old, new = base[job][name], head[job][name]
            changes[job] = ([a for a in new if a not in old], [a for a in old if a not in new])
        if len({(tuple(sorted(a)), tuple(sorted(r))) for a, r in changes.values()}) > 1:
            deltas.manual.append(f"{name}: changed in only some of the jobs that run it")
            continue
        adds, removes = next(iter(changes.values()))
        if adds:
            deltas.adds[name] = adds
        if removes:
            deltas.removes[name] = removes
    return deltas


def _item_value(line: str) -> object:
    return yaml.safe_load(line.strip()[2:])


def _paths_items(lines: list[str], shard: str) -> tuple[int, list[int]]:
    """Return the index of a shard's ``    paths:`` line and of each of its item lines."""
    start = next((i for i, line in enumerate(lines) if line.rstrip("\r\n") == f"  {shard}:"), None)
    if start is None:
        raise ShardsError(f"{shard}: no such shard in {DEFAULT_SHARDS_FILE}")
    # The block ends at the next line indented two spaces or less: the next shard or its comment.
    end = next((i for i in range(start + 1, len(lines)) if lines[i][:3].strip()), len(lines))
    head = next((i for i in range(start + 1, end) if lines[i].rstrip("\r\n") == "    paths:"), None)
    if head is None:
        raise ShardsError(f"{shard}: no paths list in {DEFAULT_SHARDS_FILE}")
    items = []
    for i in range(head + 1, end):
        if lines[i].startswith("      - "):
            items.append(i)
        elif lines[i].strip() and not lines[i].lstrip().startswith("#"):
            break
    if not items:
        raise ShardsError(f"{shard}: its paths items must be indented six spaces ('      - <arg>')")
    return head, items


def _ending(line: str) -> str:
    return line[len(line.rstrip("\r\n")):]


def edit_data_text(text: str, deltas: Deltas) -> str:
    """Apply ``deltas`` to the data file's text, keeping comments and line endings.

    An add already present or a remove already absent is skipped: the base already has it.
    """
    lines = text.splitlines(keepends=True)
    for shard, args in deltas.removes.items():
        _, items = _paths_items(lines, shard)
        drop = {i for i in items if _item_value(lines[i]) in args}
        lines = [line for i, line in enumerate(lines) if i not in drop]
    for shard, args in deltas.adds.items():
        for arg in args:
            head, items = _paths_items(lines, shard)
            if any(_item_value(lines[i]) == arg for i in items):
                continue
            after = items[-1]
            ending = _ending(lines[after]) or _ending(lines[0]) or "\n"
            if not _ending(lines[after]):  # the file's last line had no newline
                lines[after] += ending
            lines.insert(after + 1, f"      - {yaml_scalar(arg)}{ending}")
    return "".join(lines)


def _git(cwd: Path, *args: str, check: bool = True, data: bytes | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", *args], cwd=cwd, input=data, capture_output=True)  # nosec B603 B607
    if check and proc.returncode:
        raise ShardsError(f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc


def _out(cwd: Path, *args: str) -> str:
    return _git(cwd, *args).stdout.decode().strip()


def _ci_at(repo: Path, rev: str) -> dict:
    return yaml.safe_load(_git(repo, "show", f"{rev}:{DEFAULT_CI_FILE}").stdout.decode())


def _preflight(repo: Path, branch: str, mb: str) -> list[str]:
    commits = _out(repo, "log", "--no-merges", "--format=%H", f"{mb}..{branch}", "--", ".github/workflows")
    for commit in commits.split():
        touched = _out(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", commit, "--", ".github/workflows")
        if any(path != DEFAULT_CI_FILE for path in touched.split()):
            return [f"{commit[:10]} edits a workflow file other than ci.yml"]
    if not any(any(paths for paths in rows.values()) for rows in _rows(_ci_at(repo, mb)).values()):
        return ["branch was cut after the cutover"]
    return []


def _replay(wt: Path, mb: str, branch: str) -> list[str]:
    for commit in _out(wt, "rev-list", "--reverse", "--no-merges", f"{mb}..{branch}").split():
        patch = _git(wt, "diff", "--binary", "--full-index", "--no-color", "--no-ext-diff", f"{commit}^", commit,
                     "--", ".", f":!{DEFAULT_CI_FILE}").stdout
        if not patch.strip():
            continue
        if _git(wt, "apply", "--3way", "--index", check=False, data=patch).returncode:
            files = _out(wt, "diff", "--name-only", "--diff-filter=U") or "the patch"
            return [f"conflict in {', '.join(files.split())} replaying {commit[:10]}"]
        if _git(wt, "diff", "--cached", "--quiet", check=False).returncode:
            _git(wt, "commit", "-q", "-C", commit)
    return []


def _matches_merge(wt: Path, base: str, branch: str) -> list[str]:
    merged = _git(wt, "merge-tree", "--write-tree", "--name-only", "--no-messages", base, branch, check=False)
    if merged.returncode not in (0, 1):  # 1 means conflicts; anything else is a failure
        return [f"git merge-tree failed: {merged.stderr.decode(errors='replace').strip()}"]
    lines = merged.stdout.decode().split("\n")
    conflicts = [path for path in lines[1:] if path and path != DEFAULT_CI_FILE]
    if conflicts:
        return [f"conflict in {', '.join(conflicts)} merging {base}"]
    excluded = (f":!{DEFAULT_CI_FILE}", f":!{DEFAULT_SHARDS_FILE}")
    if _git(wt, "diff", "--quiet", lines[0], "HEAD", "--", ".", *excluded, check=False).returncode:
        return ["replay differs from merge; a merge commit carries changes of its own"]
    return []


def _selected_by(data: dict) -> dict[str, set[str]]:
    """Map each argument to the shards that select it in any job."""
    owners: dict[str, set[str]] = {}
    for name, entry in data["shards"].items():
        for items in [entry.get("paths") or [], *(entry.get("paths_by_job") or {}).values()]:
            for arg in items:
                owners.setdefault(arg, set()).add(name)
    return owners


def _moved_on_base(data: dict, deltas: Deltas, base: str) -> list[str]:
    """Deltas the base has made ambiguous by moving their argument to another shard."""
    owners = _selected_by(data)
    reasons = []
    for shard, args in deltas.adds.items():
        for arg in args:
            others = sorted(owners.get(arg, set()) - {shard})
            if others:
                reasons.append(f"{shard}: {arg} is already selected by {', '.join(others)} on {base}; port by hand")
    for shard, args in deltas.removes.items():
        for arg in args:
            others = sorted(owners.get(arg, set()) - {shard})
            if others and shard not in owners.get(arg, set()):
                reasons.append(f"{shard}: {arg} moved to {', '.join(others)} on {base}; port by hand")
    return reasons


def _port_in(wt: Path, branch: str, base: str, mb: str, deltas: Deltas) -> list[str]:
    if not (wt / DEFAULT_SHARDS_FILE).exists():
        return [f"{base} has no {DEFAULT_SHARDS_FILE}; the cutover has not landed there"]
    data = load_text((wt / DEFAULT_SHARDS_FILE).read_text(encoding="utf-8"))
    for shard in {**deltas.adds, **deltas.removes}:
        entry = data["shards"].get(shard)
        if entry is None:
            return [f"{shard}: not in {DEFAULT_SHARDS_FILE} on {base}"]
        if entry.get("paths_by_job"):
            return [f"{shard}: has paths_by_job; edit its per-job lists by hand"]
    reasons = _moved_on_base(data, deltas, base) or _replay(wt, mb, branch) or _matches_merge(wt, base, branch)
    if reasons:
        return reasons
    path = wt / DEFAULT_SHARDS_FILE
    path.write_bytes(edit_data_text(path.read_bytes().decode("utf-8"), deltas).encode("utf-8"))
    if _git(wt, "diff", "--quiet", "--", DEFAULT_SHARDS_FILE, check=False).returncode:
        _git(wt, "add", DEFAULT_SHARDS_FILE)
        _git(wt, "commit", "-q", "-m", DATA_COMMIT_MESSAGE)
    if check_shard_coverage.main(["--repo-root", str(wt)]):
        return ["the shard coverage guard fails on the port"]
    if _out(wt, "log", "--no-merges", "--format=%H", f"{base}..HEAD", "--", ".github/workflows"):
        return ["the port still has a commit touching .github/workflows"]
    return []


def port(repo: Path, branch: str, base: str = "origin/dev") -> PortResult:
    """Rebuild ``branch`` on ``base`` as ``port/<branch>``, its ci.yml shard edits moved to the data file."""
    orig = _out(repo, "rev-parse", f"{branch}^{{commit}}")
    mb = _out(repo, "merge-base", branch, base)
    if not _out(repo, "log", "--no-merges", "--format=%H", f"{mb}..{branch}", "--", DEFAULT_CI_FILE):
        if _git(repo, "diff", "--quiet", mb, branch, "--", DEFAULT_CI_FILE, check=False).returncode:
            return PortResult("manual", ["ci.yml changes only in a merge commit; port by hand"], None, orig)
        return PortResult("nothing", [], None, orig)
    reasons = _preflight(repo, branch, mb)
    deltas = Deltas() if reasons else path_deltas(_ci_at(repo, mb), _ci_at(repo, branch))
    reasons = reasons or deltas.manual
    if reasons:
        return PortResult("manual", reasons, None, orig)
    tmp = Path(tempfile.mkdtemp(prefix="port-shards-"))
    wt = tmp / "wt"
    try:
        _git(repo, "worktree", "add", "-q", "--detach", str(wt), base)
        reasons = _port_in(wt, branch, base, mb, deltas)
        if reasons:
            return PortResult("manual", reasons, None, orig)
        port_branch = f"port/{branch}"
        _git(repo, "branch", "-f", port_branch, _out(wt, "rev-parse", "HEAD"))
    finally:
        _git(repo, "worktree", "remove", "--force", str(wt), check=False)
        shutil.rmtree(tmp, ignore_errors=True)
        _git(repo, "worktree", "prune", check=False)
    print(f"git push --force-with-lease=refs/heads/{branch}:{orig} origin {port_branch}:refs/heads/{branch}")
    return PortResult("ported", [], port_branch, orig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("branch")
    parser.add_argument("--base", default="origin/dev")
    parser.add_argument("--repo", default=".")
    args = parser.parse_args(argv)
    try:
        result = port(Path(args.repo).resolve(), args.branch, args.base)
    except ShardsError as exc:
        print(f"port_shard_edits: {exc}", file=sys.stderr)
        return 3
    print(result.status)
    for reason in result.reasons:
        print(f"  {reason}")
    return 3 if result.status == "manual" else 0


if __name__ == "__main__":
    raise SystemExit(main())
