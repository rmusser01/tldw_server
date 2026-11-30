#!/usr/bin/env python3
"""Batching for the `dev` merge queue: test several armed PRs on one CI cycle, land them in one step.

Spec: Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md (TASK-15790, ADR-111).

Nothing here runs unless the repository variable `MERGE_QUEUE_BATCH` is `dry` or `on`. Unset or `off`,
`merge_queue.py` never calls this module and behaves exactly as it did before batching existed.

A batch goes through three steps:

1. **Build** (built-in `GITHUB_TOKEN`). A scratch branch `queue/build-<run>` is set to dev's tip, and the
   current head of each member is merged onto it with the REST merges API. Members are never rebased.
   `queue/batch` is then moved to the result, the *candidate*.
2. **Test.** A draft PR `queue/batch -> dev`, opened with `GITHUB_TOKEN`, carries the candidate. GitHub
   holds its `pull_request` runs for approval. The queue approves the required gates' runs, deletes the
   others, and dispatches the license gate's batch mode on dev.
3. **Land.** When every required context is green on the candidate, the queue kick's `queue-land` job
   fast-forwards dev to the candidate. Only that job holds a GitHub App token (Contents: write), and
   `land` makes the one write it allows: `refs/heads/dev`, never forced. GitHub enforces dev's required
   checks on that update. Each member PR, and the batch PR, is then marked merged by GitHub (an
   indirect merge).

A red batch is not bisected. Every member gets a `batch-solo` comment on its head and then goes through
the one-at-a-time path, whose retry and eviction rules decide its fate.

Run `python3 -m Helper_Scripts.ci.merge_queue_batch land` for the landing step. `merge_queue.py` calls
`advance` and `watch_from_env` for everything else.
"""

from __future__ import annotations

import hashlib
import json
import os
import re

# subprocess only ever runs the `gh` CLI with a fixed argv list, never a shell.
import subprocess  # nosec B404
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable, Protocol

from Helper_Scripts.ci import merge_queue as mq

BATCH_BRANCH = "queue/batch"
BUILD_PREFIX = "queue/build-"
# A build claims `queue/lock-<digest>` first. Every queue run that plans the same batch at the same moment
# computes the same digest, and GitHub creates a ref only once, so exactly one of them builds: two
# candidates would each start a full required CI cycle. The digest covers a LOCK_WINDOW_S time window,
# so a run that died after claiming blocks that batch for one window at most.
LOCK_PREFIX = "queue/lock-"
LOCK_WINDOW_S = 900
TITLE_PREFIX = "[merge-queue batch]"
MANIFEST_START = "<!-- merge-queue-batch"
MANIFEST_END = "-->"
MANIFEST_VERSION = 1
# A batch is two PRs at least: one PR goes through the one-at-a-time path, which keeps its retry rules.
MIN_SIZE = 2
DEFAULT_MAX = 4
HARD_MAX = 6
# How far down the line planning looks for members. A skipped PR keeps its place, so it is the front of
# a later pass; the bound keeps one planning pass to a few dozen calls.
SCAN = 10
FILES_PAGE = 100
# A PR with one of these labels asks for CI that only its own PR runs (the label is read from its own
# event payload), so it is never batched.
SOLO_LABELS = frozenset({"ci:full", "run-e2e"})
SOLO_MARKER = "batch-solo"
WORKFLOW_DIR = ".github/workflows/"
# A candidate whose required runs have not all appeared this long after it was built is rebuilt once,
# and goes solo after that.
NO_RUN_GAP = mq.STRIKE_GAP
# A watch kick (WAIT_RUN=watch-<run id>) waits for that run to finish, polling once a minute. With the
# queue pass after it, it must fit the kick job's 15-minute timeout. watch-0 waits WATCH_IDLE_S.
WATCH_TRIES = 9
WATCH_POLL_S = 60.0
WATCH_IDLE_S = 180.0
WATCH_INPUT = re.compile(r"watch-(\d{1,12})")
# The kick step sets this; only a run that has it hands a landing to the `queue-land` job.
LANDER_ENV = "MERGE_QUEUE_LANDER"
# The name of the environment variable that carries the App token, not a token.
LAND_TOKEN_ENV = "MQ_LAND_TOKEN"  # nosec B105
# A PR opened with GITHUB_TOKEN, as REST names its author.
QUEUE_BOT_LOGIN = "github-actions[bot]"
SHA = re.compile(r"[0-9a-f]{40}")
CONFLICT = "HTTP 409"


@dataclass(frozen=True)
class Member:
    """One PR in a batch, at the head the queue merged.

    Attributes:
        number: The PR number.
        head_sha: The head commit merged into the candidate.
        head_ref: The head branch name, quoted in the merge commit message.
        title: The PR title, quoted in the merge commit message and the batch PR body.
    """

    number: int
    head_sha: str
    head_ref: str = ""
    title: str = ""


@dataclass(frozen=True)
class Manifest:
    """What the queue built, as recorded in the batch PR's body.

    Attributes:
        base: dev's tip when the candidate was built.
        candidate: The candidate commit.
        members: The members, in merge order.
        built_at: When the candidate was built.
        license_at: When the license gate's batch mode was last dispatched for it.
        rebuilds: How often the candidate was rebuilt because its required runs never appeared.
    """

    base: str
    candidate: str
    members: tuple[Member, ...]
    built_at: datetime
    license_at: datetime | None = None
    rebuilds: int = 0


@dataclass(frozen=True)
class BatchPr:
    """The open batch PR.

    Attributes:
        number: Its number.
        head_sha: Its current head.
        manifest: The manifest in its body, or None when there is none or it does not parse.
    """

    number: int
    head_sha: str
    manifest: Manifest | None


@dataclass(frozen=True)
class Info:
    """What planning knows about one PR in the line.

    Attributes:
        pr: The PR as the line read it.
        title: Its title.
        labels: Its label names.
        files: The paths it changes, or None when there are more than FILES_PAGE of them.
        solo_marked: A batch it was in went red on this head (the `batch-solo` comment).
        own_green: Every required context passed on its own head, from its own runs. Planning reads
            this and `solo_marked` only for a PR nothing cheaper has ruled out.
    """

    pr: mq.PrState
    title: str = ""
    labels: frozenset[str] = frozenset()
    files: tuple[str, ...] | None = ()
    solo_marked: bool = False
    own_green: bool = False


@dataclass(frozen=True)
class BatchAction:
    """The decision for an open batch.

    Attributes:
        kind: `land`, `watch`, `license`, `rebuild`, `solo` or `abandon`.
        reason: Why, logged and quoted in comments.
        links: Failed run URLs, quoted in the `batch-solo` comments.
        run_id: For `watch`, a live required run on the candidate to wait for (None: wait a fixed time).
        drop: For `rebuild`, members to leave out.
        slug: `no-run` for a rebuild because the candidate's required runs never appeared.
    """

    kind: str
    reason: str
    links: tuple[str, ...] = ()
    run_id: int | None = None
    drop: tuple[int, ...] = ()
    slug: str = ""


class BatchApi(mq.GhApi, Protocol):
    """`GhApi` plus REST calls with a JSON body, for fields GitHub wants typed (booleans)."""

    def rest_json(self, method: str, path: str, payload: dict) -> object:
        """Call a REST endpoint with a JSON request body.

        Args:
            method: The HTTP method.
            path: The path relative to the API root.
            payload: The JSON body.

        Returns:
            The decoded JSON response, or None for an empty body.

        Raises:
            mq.GhError: The call failed.
        """
        ...


def _run_gh(args: list[str], stdin: str | None = None, token: str | None = None) -> str:
    """Run `gh` and return its stdout; raise GhError on a non-zero exit.

    `token`, when given, replaces GH_TOKEN for this one process, which is how `land` uses the App token
    without the rest of the run ever holding it.
    """
    env = dict(os.environ)
    if token:
        env["GH_TOKEN"] = token
    # `gh` is resolved from PATH (preinstalled on hosted runners); argv is a list built from constants
    # and API values, with no shell.
    proc = subprocess.run(  # nosec B603 B607
        ["gh", *args], input=stdin, capture_output=True, text=True, check=False, env=env,
    )
    if proc.returncode != 0:
        raise mq.GhError(f"gh {' '.join(args[:3])} failed: {proc.stderr.strip()[:500]}")
    return proc.stdout


class BatchGh(mq.Gh):
    """`merge_queue.Gh` with `rest_json`, optionally authenticated with another token."""

    def __init__(self, token: str | None = None) -> None:
        """Create the client.

        Args:
            token: The token for every call; None uses GH_TOKEN from the environment.
        """
        super().__init__(runner=lambda args: _run_gh(args, token=token))
        self._token = token

    def rest_json(self, method: str, path: str, payload: dict) -> object:
        """See `BatchApi.rest_json`."""
        out = _run_gh(["api", "-X", method, path, "--input", "-"], stdin=json.dumps(payload), token=self._token)
        return json.loads(out) if out.strip() else None


# --- modes ------------------------------------------------------------------------------------------


def batch_mode(value: str | None) -> str:
    """Normalise MERGE_QUEUE_BATCH: `dry` or `on`, else `` (off)."""
    mode = (value or "").strip().lower()
    return mode if mode in ("dry", "on") else ""


def batch_max(value: str | None) -> int:
    """Normalise MERGE_QUEUE_BATCH_MAX to MIN_SIZE..HARD_MAX; anything unreadable is DEFAULT_MAX."""
    raw = (value or "").strip()
    if not (raw.isascii() and raw.isdigit()):
        return DEFAULT_MAX
    return min(max(int(raw), MIN_SIZE), HARD_MAX)


# --- the manifest -----------------------------------------------------------------------------------


def _iso(moment: datetime | None) -> str | None:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if moment else None


def render_manifest(manifest: Manifest) -> str:
    """The manifest as the hidden block the batch PR's body ends with."""
    data = {
        "v": MANIFEST_VERSION,
        "base": manifest.base,
        "candidate": manifest.candidate,
        "members": [{"number": m.number, "head": m.head_sha, "ref": m.head_ref} for m in manifest.members],
        "built_at": _iso(manifest.built_at),
        "license_at": _iso(manifest.license_at),
        "rebuilds": manifest.rebuilds,
    }
    # `>` only ever occurs inside a JSON string here (a branch name may contain `-->`), and `\u003e` is the
    # same string to a JSON reader, so the block cannot be closed early.
    text = json.dumps(data, sort_keys=True).replace(">", "\\u003e")
    return f"{MANIFEST_START}\n{text}\n{MANIFEST_END}"


def parse_manifest(body: str | None) -> Manifest | None:
    """Read the manifest from a batch PR body; None unless every field is well formed.

    The body can be edited by anyone with write access. A manifest is only ever a claim: `decide_batch`
    and `verify_landing` check it against the branch, the commits and the live PRs before anything acts
    on it.
    """
    text = body or ""
    start = text.rfind(MANIFEST_START)
    if start < 0:
        return None
    end = text.find(MANIFEST_END, start + len(MANIFEST_START))
    if end < 0:
        return None
    try:
        data = json.loads(text[start + len(MANIFEST_START):end])
        members = tuple(
            Member(int(m["number"]), str(m["head"]), str(m.get("ref") or "")) for m in data["members"]
        )
        manifest = Manifest(
            base=str(data["base"]),
            candidate=str(data["candidate"]),
            members=members,
            built_at=mq._ts(data["built_at"]),
            license_at=mq._ts(data.get("license_at")),
            rebuilds=int(data.get("rebuilds") or 0),
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    shas_ok = all(SHA.fullmatch(s) for s in (manifest.base, manifest.candidate, *(m.head_sha for m in members)))
    numbers = [m.number for m in members]
    if (data.get("v") != MANIFEST_VERSION or not shas_ok or manifest.built_at is None
            or not MIN_SIZE <= len(members) <= HARD_MAX or len(set(numbers)) != len(numbers)
            or any(n <= 0 for n in numbers)):
        return None
    return manifest


def batch_body(manifest: Manifest) -> str:
    """The batch PR's body: who is in it, the rules, and the manifest."""
    rows = "".join(
        f"- #{m.number} at `{m.head_sha[:10]}`{f': {m.title}' if m.title else ''}\n" for m in manifest.members
    )
    return (
        "Merge queue batch. These PRs are tested together on one CI cycle and land together with one "
        f"fast-forward of `{mq.BASE}`:\n\n{rows}\n"
        f"Built on `{mq.BASE}` at `{manifest.base[:10]}`; candidate `{manifest.candidate[:10]}`.\n\n"
        f"The queue owns this PR and `{BATCH_BRANCH}`: never push to, rebase, merge or mark it ready. When "
        f"`{mq.BASE}` reaches the candidate, GitHub marks this PR and every member merged.\n\n"
        f"Spec: `Docs/superpowers/specs/2026-11-30-merge-queue-batching-design.md`.\n\n{render_manifest(manifest)}"
    )


def batch_title(manifest: Manifest) -> str:
    """The batch PR's title."""
    return f"{TITLE_PREFIX} {' '.join(f'#{m.number}' for m in manifest.members)}"


# --- the pure rules ---------------------------------------------------------------------------------


def cheap_reason(info: Info) -> str | None:
    """Why a PR cannot be a member, from what the line and one files query say; None if nothing does."""
    if info.pr.merge_state == "DIRTY":
        return "conflicts with dev"
    if info.files is None:
        return f"changes more than {FILES_PAGE} files, too many to inspect"
    if any(path.startswith(WORKFLOW_DIR) for path in info.files):
        return "changes a workflow file, which the built-in token cannot merge into a candidate"
    labels = sorted(info.labels & SOLO_LABELS)
    if labels:
        return f"has the {labels[0]} label, which only its own PR's CI reads"
    return None


def why_not_batchable(info: Info) -> str | None:
    """Why a PR cannot be a member of a batch, or None if it can (spec section 4)."""
    reason = cheap_reason(info)
    if reason:
        return reason
    if info.solo_marked:
        return "a batch it was in went red on this head, so it goes through the queue alone"
    if not info.own_green:
        return "its own required checks are not all green on this head"
    return None


def plan_batch(infos: Iterable[Info], max_size: int) -> tuple[list[Member], list[tuple[int, str]]]:
    """Choose the members of the next batch (spec section 4).

    The front PR must be behind dev (an up-to-date front is already being tested or merged by the
    one-at-a-time path) and batchable. Later PRs join in line order until `max_size`; one that cannot is
    skipped and keeps its place. `infos` is consumed lazily and no further than needed.

    Args:
        infos: The line, front first, as planning information.
        max_size: The largest batch.

    Returns:
        The members (empty when there is no batch of MIN_SIZE), and the (PR, reason) pairs skipped.
    """
    members: list[Member] = []
    skipped: list[tuple[int, str]] = []
    for index, info in enumerate(infos):
        if index >= SCAN:
            break
        if index == 0 and info.pr.merge_state != "BEHIND":
            return [], [(info.pr.number, f"the front is {info.pr.merge_state}, not behind: the one-at-a-time path has it")]
        reason = why_not_batchable(info)
        if reason:
            if index == 0:
                return [], [(info.pr.number, reason)]
            skipped.append((info.pr.number, reason))
            continue
        members.append(Member(info.pr.number, info.pr.head_sha, info.pr.head_ref, info.title))
        if len(members) >= max_size:
            break
    if len(members) < MIN_SIZE:
        return [], skipped
    return members, skipped


def _refs(numbers: Iterable[int]) -> str:
    return ", ".join(f"#{n}" for n in numbers)


def decide_batch(manifest: Manifest | None, *, pr_head: str, batch_tip: str | None, dev_tip: str,
                 line: dict[int, mq.PrState], checks: tuple[mq.CheckRun, ...], live_run: int | None,
                 now: datetime) -> BatchAction:
    """Decide what to do with the open batch (spec section 5).

    Args:
        manifest: The batch PR's manifest (None when it has none).
        pr_head: The batch PR's head.
        batch_tip: Where `queue/batch` points (None when the branch is gone).
        dev_tip: dev's tip.
        line: The armed line, by PR number.
        checks: The required contexts' runs on the candidate.
        live_run: A live required gate run on the candidate, if any.
        now: The current time (UTC).

    Returns:
        The one action to take.
    """
    if manifest is None:
        return BatchAction("abandon", "the batch PR has no readable manifest")
    if pr_head != manifest.candidate or batch_tip != manifest.candidate:
        return BatchAction("rebuild", f"{BATCH_BRANCH} is no longer the candidate the queue built")
    gone = tuple(m.number for m in manifest.members
                 if m.number not in line or line[m.number].head_sha != m.head_sha)
    if gone:
        return BatchAction("rebuild", f"{_refs(gone)} left the line or has a new head", drop=gone)
    if dev_tip != manifest.base:
        return BatchAction("rebuild", f"{mq.BASE} moved since the candidate was built")
    runs = {name: [c for c in checks if c.context == name] for name in mq.ALL_CONTEXTS}
    states = {name: mq.context_state(runs[name], now) for name in mq.ALL_CONTEXTS}
    failed = tuple(name for name in mq.ALL_CONTEXTS if states[name] in (mq.FAILED, mq.FAILED_TWICE))
    if failed:
        links = tuple(c.url for name in failed for c in runs[name]
                      if c.status == "completed" and c.conclusion not in mq.PASSING and c.url)
        return BatchAction("solo", f"{', '.join(failed)} failed on the candidate", links)
    running = tuple(name for name in mq.ALL_CONTEXTS if states[name] == mq.RUNNING)
    missing = tuple(name for name in mq.ALL_CONTEXTS if states[name] == mq.MISSING)
    if mq.LICENSE.name in missing and (manifest.license_at is None or now - manifest.license_at > mq.STALE_PENDING):
        return BatchAction("license", "no license status on the candidate")
    missing_checks = tuple(name for name in missing if mq.BY_NAME[name].kind == "check")
    if missing_checks and not running and now - manifest.built_at > NO_RUN_GAP:
        if manifest.rebuilds >= 1:
            return BatchAction("solo", f"no run of {', '.join(missing_checks)} on the candidate, after a rebuild")
        return BatchAction("rebuild", f"no run of {', '.join(missing_checks)} on the candidate", slug="no-run")
    if running or missing:
        waiting = ", ".join(running + missing)
        return BatchAction("watch", f"waiting for {waiting}", run_id=live_run)
    return BatchAction("land", "every required context passed on the candidate")


# --- reads ------------------------------------------------------------------------------------------


def _owner() -> str:
    return mq.REPO.split("/")[0]


def read_batch(gh: mq.GhApi) -> BatchPr | None:
    """The open batch PR: from `queue/batch` into dev, in this repository, opened by the queue's token."""
    pulls = gh.rest("GET", f"repos/{mq.REPO}/pulls?state=open&base={mq.BASE}&head={_owner()}:{BATCH_BRANCH}"
                           f"&per_page={mq.PER_PAGE}") or []
    ours = [p for p in pulls
            if (p.get("user") or {}).get("login") == QUEUE_BOT_LOGIN and (p.get("user") or {}).get("type") == "Bot"
            and (p.get("head") or {}).get("ref") == BATCH_BRANCH
            and ((p.get("head") or {}).get("repo") or {}).get("full_name") == mq.REPO]
    if not ours:
        return None
    pull = min(ours, key=lambda p: p["number"])
    return BatchPr(int(pull["number"]), str((pull.get("head") or {}).get("sha") or ""), parse_manifest(pull.get("body")))


def branch_tip(gh: mq.GhApi, branch: str) -> str | None:
    """Where a branch points, or None if it does not exist."""
    try:
        ref = gh.rest("GET", f"repos/{mq.REPO}/git/ref/heads/{branch}") or {}
    except mq.GhError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    return (ref.get("object") or {}).get("sha")


def _files_query(numbers: list[int]) -> str:
    fields = (f" number title labels(first: 20) {{ nodes {{ name }} }}"
              f" files(first: {FILES_PAGE}) {{ totalCount nodes {{ path }} }}")
    aliases = " ".join(f"p{n}: pullRequest(number: {n}) {{{fields} }}" for n in numbers)
    return f"query($owner: String!, $name: String!) {{ repository(owner: $owner, name: $name) {{ {aliases} }} }}"


def own_green(gh: mq.GhApi, sha: str) -> bool:
    """Whether every required context passed on a PR's own head, from its own runs.

    One runs read and one statuses read: each gate workflow's newest `pull_request` run on the head
    completed successfully, and the newest license status is success. A gate workflow that failed for any
    reason reads as not green, which only ever sends a PR down the one-at-a-time path.
    """
    runs = mq.runs_on(gh, sha)
    for workflow in mq.GATE_WORKFLOWS:
        mine = [r for r in runs if mq._workflow_name(r) == workflow and r.get("event") == "pull_request"]
        if not mine:
            return False
        newest = max(mine, key=lambda r: r.get("created_at") or "")
        if newest.get("status") != "completed" or newest.get("conclusion") != "success":
            return False
    statuses = mq.read_statuses(gh, sha)
    licence = [s for s in statuses if s.context == mq.LICENSE.name]
    return bool(licence) and licence[-1].status == "completed" and licence[-1].conclusion == "success"


def line_infos(gh: mq.GhApi, line: list[mq.PrState]) -> Iterator[Info]:
    """Planning information for the line, front first, read only as far as planning asks.

    One GraphQL query reads the titles, labels and files of the first SCAN PRs. The solo marker and the
    PR's own checks (three more calls) are read only for a PR nothing cheaper has ruled out.
    """
    if not line or line[0].merge_state != "BEHIND":
        if line:
            yield Info(line[0])
        return
    head = line[:SCAN]
    owner, name = mq._owner_name()
    data = gh.graphql(_files_query([p.number for p in head]), owner=owner, name=name)["data"]["repository"]
    for pr in head:
        node = data.get(f"p{pr.number}") or {}
        files_node = node.get("files") or {}
        paths = tuple(f["path"] for f in files_node.get("nodes") or [])
        info = Info(
            pr, title=str(node.get("title") or ""),
            labels=frozenset(lbl["name"] for lbl in (node.get("labels") or {}).get("nodes") or []),
            files=paths if int(files_node.get("totalCount") or 0) <= FILES_PAGE else None,
        )
        if cheap_reason(info):
            yield info
            continue
        marked = mq._marker(gh, pr.number, SOLO_MARKER, pr.head_sha) is not None
        yield replace(info, solo_marked=marked, own_green=(not marked) and own_green(gh, pr.head_sha))


# --- writes -----------------------------------------------------------------------------------------


def set_branch(api: BatchApi, branch: str, sha: str) -> None:
    """Point a `queue/` branch at a commit, creating it if needed. Never used for any other branch."""
    if not branch.startswith("queue/"):
        raise ValueError(f"the batch queue only moves queue/ branches, not {branch}")
    try:
        api.rest_json("PATCH", f"repos/{mq.REPO}/git/refs/heads/{branch}", {"sha": sha, "force": True})
    except mq.GhError as exc:
        if "HTTP 422" not in str(exc) and "HTTP 404" not in str(exc):
            raise
        api.rest_json("POST", f"repos/{mq.REPO}/git/refs", {"ref": f"refs/heads/{branch}", "sha": sha})


def _delete_branch(api: BatchApi, branch: str, log: Callable[[str], None]) -> None:
    if not branch.startswith((BUILD_PREFIX, LOCK_PREFIX)):
        raise ValueError(f"the batch queue only deletes its scratch branches, not {branch}")
    mq._best_effort(log, f"delete {branch}", lambda: api.rest("DELETE", f"repos/{mq.REPO}/git/refs/heads/{branch}"))


def claim_build(api: BatchApi, base: str, members: list[Member], previous: str | None, now: datetime) -> str | None:
    """Claim the right to build this batch (see LOCK_PREFIX).

    Args:
        api: The client (built-in token).
        base: dev's tip the batch is built on.
        members: The members, in order.
        previous: The candidate this build replaces, if any.
        now: The current time (UTC).

    Returns:
        The lock branch when this run won the claim, or None when a racing queue run holds it.

    Raises:
        mq.GhError: Any other refusal.
    """
    window = int(now.timestamp() // LOCK_WINDOW_S)
    key = "\n".join([base, previous or "", str(window), *(f"{m.number}:{m.head_sha}" for m in members)])
    lock = f"{LOCK_PREFIX}{hashlib.sha256(key.encode()).hexdigest()[:16]}"
    try:
        api.rest_json("POST", f"repos/{mq.REPO}/git/refs", {"ref": f"refs/heads/{lock}", "sha": base})
    except mq.GhError as exc:
        if "HTTP 422" in str(exc) and "already exists" in str(exc).lower():
            return None
        raise
    return lock


def _drop_old_locks(api: BatchApi, keep: str, log: Callable[[str], None]) -> None:
    """Delete every lock branch but this build's (best-effort)."""
    try:
        refs = api.rest("GET", f"repos/{mq.REPO}/git/matching-refs/heads/{LOCK_PREFIX}") or []
    except mq.GhError as exc:
        log(f"  best-effort list lock branches failed: {exc}")
        return
    for ref in refs:
        name = str(ref.get("ref") or "").removeprefix("refs/heads/")
        if name.startswith(LOCK_PREFIX) and name != keep:
            _delete_branch(api, name, log)


def _merge_message(member: Member, base: str) -> str:
    return (f"Merge pull request #{member.number} from {_owner()}/{member.head_ref}\n\n{member.title}\n\n"
            f"Merged by the merge queue into a batch built on {mq.BASE} at {base[:10]}.")


def merge_members(api: BatchApi, members: list[Member], base: str, log: Callable[[str], None],
                  run_id: str) -> tuple[str | None, list[Member], list[tuple[Member, str]]]:
    """Merge each member's head onto a scratch branch at `base`, in order.

    Args:
        api: The client (built-in token).
        members: The planned members.
        base: dev's tip.
        log: Receives one line per notable step.
        run_id: Names the scratch branch, so two racing queue runs never build on the same one.

    Returns:
        The candidate (None if nothing merged), the members merged, and the (member, reason) pairs left out.

    Raises:
        mq.GhError: A transient error, or an answer the queue does not know how to read.
    """
    build = f"{BUILD_PREFIX}{run_id}"
    set_branch(api, build, base)
    tip: str | None = None
    merged: list[Member] = []
    left: list[tuple[Member, str]] = []
    try:
        for member in members:
            try:
                out = api.rest("POST", f"repos/{mq.REPO}/merges",
                               {"base": build, "head": member.head_sha, "commit_message": _merge_message(member, base)})
            except mq.GhError as exc:
                if mq._transient(exc):
                    raise
                text = str(exc)
                if CONFLICT in text:
                    left.append((member, "conflicts with an earlier member"))
                elif all(word in text.lower() for word in mq.WORKFLOW_REFUSAL):
                    left.append((member, "its merge would write workflow files, which the built-in token may not"))
                else:
                    raise
                continue
            if not out:
                left.append((member, "its head is already in the candidate"))
                continue
            tip = str(out["sha"])
            merged.append(member)
    finally:
        _delete_branch(api, build, log)
    for member, reason in left:
        log(f"  #{member.number} left out of the batch: {reason}")
    return tip, merged, left


def _create_or_update_pr(api: BatchApi, existing: BatchPr | None, manifest: Manifest,
                         log: Callable[[str], None]) -> int:
    payload = {"title": batch_title(manifest), "body": batch_body(manifest)}
    if existing is not None:
        api.rest_json("PATCH", f"repos/{mq.REPO}/pulls/{existing.number}", payload)
        return existing.number
    try:
        created = api.rest_json("POST", f"repos/{mq.REPO}/pulls",
                                {**payload, "head": BATCH_BRANCH, "base": mq.BASE, "draft": True}) or {}
        return int(created["number"])
    except mq.GhError as exc:
        # A racing queue run opened it first: update that one.
        if "HTTP 422" not in str(exc):
            raise
        raced = read_batch(api)
        if raced is None:
            raise
        log(f"  batch PR #{raced.number} was opened by a racing queue run; updating it")
        api.rest_json("PATCH", f"repos/{mq.REPO}/pulls/{raced.number}", payload)
        return raced.number


def _update_manifest(api: BatchApi, number: int, manifest: Manifest) -> None:
    api.rest_json("PATCH", f"repos/{mq.REPO}/pulls/{number}",
                  {"title": batch_title(manifest), "body": batch_body(manifest)})


def dispatch_license(gh: mq.GhApi, number: int, candidate: str, log: Callable[[str], None]) -> None:
    """Start the license gate's batch mode on dev for the batch PR (spec section 6).

    Raises:
        mq.GhError: GitHub refused the dispatch.
    """
    mq.dispatch(gh, mq.LICENSE.workflow, mq.BASE, {"pr": str(number), "head": candidate, "batch": "true"})
    log(f"  dispatched {mq.LICENSE.workflow} (batch) on {mq.BASE} for batch PR #{number}")


def _candidate_held(run: dict, candidate: str) -> bool:
    """A held run on the candidate that the queue may approve: `merge_queue._queue_held` (a gate
    workflow's `pull_request` run, caused by the queue's token, in this repository), and the batch
    clause: on `queue/batch`, at exactly the candidate the queue built."""
    return mq._queue_held(run) and run.get("head_branch") == BATCH_BRANCH and run.get("head_sha") == candidate


def approve_candidate(gh: mq.GhApi, candidate: str, log: Callable[[str], None]) -> set[str]:
    """Approve the candidate's held gate runs and delete its other held queue runs (best-effort).

    Returns:
        The gate workflows whose held runs were approved.
    """
    try:
        held = mq.runs_on(gh, candidate, status="action_required")
    except mq.GhError as exc:
        log(f"  best-effort list held runs failed: {exc}")
        return set()
    approved: set[str] = set()
    for run in held:
        workflow = mq._workflow_name(run)
        if _candidate_held(run, candidate):
            try:
                gh.rest("POST", f"repos/{mq.REPO}/actions/runs/{run['id']}/approve")
            except mq.GhError as exc:
                log(f"  best-effort approve run {run['id']} failed: {exc}")
                continue
            approved.add(workflow)
            log(f"  approved held run {run['id']} ({workflow}) on the candidate")
        elif (mq._is_held(run) and run.get("head_branch") == BATCH_BRANCH
              and (run.get("triggering_actor") or {}).get("login") == mq.QUEUE_ACTOR
              and workflow not in mq.GATE_WORKFLOWS):
            mq._best_effort(log, f"delete held run {run['id']}",
                            lambda rid=run["id"]: gh.rest("DELETE", f"repos/{mq.REPO}/actions/runs/{rid}"))
    return approved


def _cancel_live(gh: mq.GhApi, sha: str, log: Callable[[str], None]) -> None:
    try:
        runs = mq.runs_on(gh, sha)
    except mq.GhError as exc:
        log(f"  best-effort list runs on {sha[:10]} failed: {exc}")
        return
    for run in runs:
        if run.get("status") in mq.LIVE_RUN_STATUSES and run.get("id") != mq._own_run_id() \
                and mq._workflow_name(run) != mq.QUEUE_WORKFLOW:
            mq._best_effort(log, f"cancel run {run['id']}",
                            lambda rid=run["id"]: gh.rest("POST", f"repos/{mq.REPO}/actions/runs/{rid}/cancel"))


def _close(api: BatchApi, batch: BatchPr, reason: str, log: Callable[[str], None]) -> None:
    """Close the batch PR with one comment saying why."""
    mq._best_effort(log, f"comment on batch PR #{batch.number}", lambda: mq.comment_once(
        api, batch.number, "batch-closed", batch.head_sha or "0" * 40, f"Merge queue: batch closed ({reason}).", log))
    api.rest_json("PATCH", f"repos/{mq.REPO}/pulls/{batch.number}", {"state": "closed"})
    log(f"  closed batch PR #{batch.number}: {reason}")


RACED = "raced"


def build(api: BatchApi, members: list[Member], base: str, existing: BatchPr | None, *, rebuilds: int,
          now: Callable[[], datetime], sleep: Callable[[float], None], log: Callable[[str], None],
          run_id: str) -> str | None:
    """Build and open (or update) the batch for these members (spec section 5, "Build").

    Returns:
        The candidate; RACED when a racing queue run is building the same batch (this pass then does
        nothing, so the one-at-a-time path never touches its members); or None when fewer than MIN_SIZE
        members merged (an open batch PR is then closed and the one-at-a-time path takes over).

    Raises:
        mq.GhError: A call the batch cannot do without failed.
    """
    previous = existing.manifest.candidate if existing is not None and existing.manifest is not None else None
    lock = claim_build(api, base, members, previous, now())
    if lock is None:
        log(f"  a racing queue run is building this batch on {base[:10]}; standing down")
        return RACED
    tip, merged, _left = merge_members(api, members, base, log, run_id)
    if tip is None or len(merged) < MIN_SIZE:
        if existing is not None:
            _close(api, existing, f"fewer than {MIN_SIZE} members could be merged", log)
        log(f"  no batch: {len(merged)} member(s) merged")
        return None
    set_branch(api, BATCH_BRANCH, tip)
    manifest = Manifest(base, tip, tuple(merged), now(), license_at=now(), rebuilds=rebuilds)
    number = _create_or_update_pr(api, existing, manifest, log)
    dispatch_license(api, number, tip, log)
    approved: set[str] = set()
    for attempt in range(mq.HELD_RUN_POLLS):
        if attempt:
            sleep(mq.HELD_RUN_POLL_S)
        approved |= approve_candidate(api, tip, log)
        if approved >= mq.GATE_WORKFLOWS:
            break
    if existing is not None and existing.manifest is not None and existing.manifest.candidate != tip:
        _cancel_live(api, existing.manifest.candidate, log)
    mq._comment_if_allowed(
        api, number, "batch", tip, log,
        f"Merge queue: candidate `{tip[:10]}` = `{mq.BASE}` at `{base[:10]}` + {_refs(m.number for m in merged)}. "
        f"Approved {len(approved)} of {len(mq.GATE_WORKFLOWS)} required gate runs; dispatched the license gate.",
    )
    # Nothing else wakes the queue when the candidate turns green (or when held runs are left
    # unapproved): start the chain of watch kicks (`watch_kick`).
    watch_kick(api, None, log)
    _drop_old_locks(api, lock, log)
    log(f"  built candidate {tip[:10]} for {_refs(m.number for m in merged)} on {base[:10]}")
    return tip


def go_solo(api: BatchApi, batch: BatchPr, action: BatchAction, log: Callable[[str], None]) -> None:
    """A red batch: tell every member it goes alone now, close the batch PR, stop its runs."""
    manifest = _required(batch.manifest)
    links = "".join(f"\n- {u}" for u in action.links)
    for member in manifest.members:
        mq._comment_if_allowed(
            api, member.number, SOLO_MARKER, member.head_sha, log,
            f"Merge queue: the batch this PR was in went red ({action.reason}; batch PR #{batch.number}). It now goes "
            f"through the queue alone, where a failure is retried once before it is removed. Nothing to do.{links}",
        )
    _cancel_live(api, manifest.candidate, log)
    _close(api, batch, action.reason, log)


def watch_kick(gh: mq.GhApi, run_id: int | None, log: Callable[[str], None]) -> None:
    """Wake a kick that waits for one of the candidate's runs before deciding (or a fixed time).

    A passing required run wakes nothing (each gate's queue-tick fires on failure only), so a candidate
    turning green is noticed by this chain of kicks. GitHub keeps one kick running and one pending, so
    repeated calls cost at most one queued kick.
    """
    mq._best_effort(log, "wake a watch kick", lambda: mq.dispatch(
        gh, mq.KICK_WORKFLOW, mq.BASE, {"queue_kick": "true", "wait_run": f"watch-{run_id or 0}"}))


def watch_from_env(gh: mq.GhApi, wait: str, sleep: Callable[[float], None], log: Callable[[str], None]) -> None:
    """A watch kick's wait (WAIT_RUN=watch-<run id>): until that run is done, bounded; watch-0 sleeps.

    Any other WAIT_RUN value is left to merge_queue.py's own wait, which reads only plain digits.
    """
    match = WATCH_INPUT.fullmatch((wait or "").strip())
    if not match:
        return
    run_id = int(match.group(1))
    if run_id == 0:
        sleep(WATCH_IDLE_S)
        return
    for _ in range(WATCH_TRIES):
        try:
            if gh.rest("GET", f"repos/{mq.REPO}/actions/runs/{run_id}").get("status") not in mq.LIVE_RUN_STATUSES:
                return
        except mq.GhError as exc:  # a failed read is retried within the bound
            log(f"  watch read of run {run_id} failed: {exc}")
        sleep(WATCH_POLL_S)
    log(f"run {run_id} still live after {WATCH_TRIES * WATCH_POLL_S:.0f}s; deciding anyway")


def _live_gate_run(runs: list[dict]) -> int | None:
    live = [r for r in runs if r.get("event") == "pull_request" and r.get("status") in mq.LIVE_RUN_STATUSES
            and mq._workflow_name(r) in mq.GATE_WORKFLOWS]
    return int(max(live, key=lambda r: (r.get("created_at") or "", int(r.get("id") or 0)))["id"]) if live else None


def _emit_land(candidate: str, log: Callable[[str], None]) -> None:
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"land={candidate}\n")
    log(f"  green: handing candidate {candidate[:10]} to the queue-land job")


def _required(manifest: Manifest | None) -> Manifest:
    """The manifest an action needs; decide_batch returns those actions only when there is one."""
    if manifest is None:
        raise ValueError("this batch action needs the batch PR's manifest")
    return manifest


def _decision(number: int, action: BatchAction) -> tuple[int, mq.Action]:
    return number, mq.Action("batch", f"{action.kind}: {action.reason}", action.links)


def _writer(gh: mq.GhApi) -> BatchApi:
    return gh if hasattr(gh, "rest_json") else BatchGh()  # type: ignore[return-value]


def advance(gh: mq.GhApi, prs: list[mq.PrState], mode: str, batch: str | None, *,
            now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
            sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print,
            max_size: int | None = None, lander: bool | None = None,
            run_id: str | None = None) -> list[tuple[int, mq.Action]] | None:
    """One batch pass, called by `merge_queue.run` before its one-at-a-time pass.

    Args:
        gh: The GitHub client (built-in token).
        prs: Every open PR into dev, as the queue read them.
        mode: The MERGE_QUEUE value.
        batch: The MERGE_QUEUE_BATCH value.
        now: The clock.
        sleep: Waits between polls.
        log: Receives the log lines.
        max_size: The largest batch (default: MERGE_QUEUE_BATCH_MAX).
        lander: Whether this run hands a landing to `queue-land` (default: MERGE_QUEUE_LANDER is set).
        run_id: Names this run's scratch branch (default: GITHUB_RUN_ID and GITHUB_RUN_ATTEMPT).

    Returns:
        The decisions when a batch owns this pass, or None to let the one-at-a-time pass run as usual.
        Batching off returns None without a single call.

    Raises:
        mq.GhError: A read or a non-best-effort call failed; the next event retries.
    """
    batch = batch_mode(batch)
    mode = (mode or "").strip().lower()
    if not batch or mode not in ("dry", "on"):
        return None
    acting = batch == "on" and mode == "on"
    if max_size is None:
        max_size = batch_max(os.environ.get("MERGE_QUEUE_BATCH_MAX"))
    if lander is None:
        lander = bool(os.environ.get(LANDER_ENV, "").strip())
    if run_id is None:
        run_id = f"{os.environ.get('GITHUB_RUN_ID', '0')}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    line = mq.line_of(prs)
    existing = read_batch(gh)
    if existing is None:
        if line and line[0].merge_state == "UNKNOWN":
            # Right after a merge the next front is routinely UNKNOWN for a while: settle it here, as the
            # one-at-a-time pass would, or it would rebase the front alone before a batch was considered.
            line[0] = mq.settle_unknown(gh, line[0], sleep)
        members, skipped = plan_batch(line_infos(gh, line), max_size)
        for number, reason in skipped:
            log(f"#{number}: not batched: {reason}")
        if not members:
            return None
        log(f"batch plan: {_refs(m.number for m in members)}")
        if not acting:
            return None
        api = _writer(gh)
        base = branch_tip(gh, mq.BASE) or ""
        tip = build(api, members, base, None, rebuilds=0, now=now, sleep=sleep, log=log, run_id=run_id)
        if tip is None:
            return None
        if tip == RACED:
            return [(members[0].number, mq.Action("batch", "a racing queue run is building this batch"))]
        return [(members[0].number, mq.Action("batch", f"built: {_refs(m.number for m in members)}"))]

    manifest = existing.manifest
    api = _writer(gh)
    dev_tip = branch_tip(gh, mq.BASE) or ""
    batch_tip = branch_tip(gh, BATCH_BRANCH)
    checks: tuple[mq.CheckRun, ...] = ()
    live_run = None
    if manifest is not None and batch_tip == manifest.candidate:
        runs = mq.runs_on(gh, manifest.candidate)
        live_run = _live_gate_run(runs)
        checks = mq.read_contexts(gh, manifest.candidate)
    action = decide_batch(manifest, pr_head=existing.head_sha, batch_tip=batch_tip, dev_tip=dev_tip,
                          line={p.number: p for p in line}, checks=checks, live_run=live_run, now=now())
    log(f"batch PR #{existing.number}: {action.kind} - {action.reason}")
    decisions = [_decision(existing.number, action)]
    if not acting:
        return None
    if action.kind in ("watch", "license"):
        # Held runs the build's own polls missed. Only for a candidate that is still current: approving a
        # stale one's runs would start a CI cycle nobody can land.
        approve_candidate(api, _required(manifest).candidate, log)
    if action.kind == "abandon":
        _close(api, existing, action.reason, log)
        return None
    if action.kind == "solo":
        go_solo(api, existing, action, log)
        return None
    if action.kind == "rebuild":
        manifest = _required(manifest)
        keep = [m for m in manifest.members if m.number not in action.drop]
        fresh = {p.number: p for p in line}
        members = [replace(m, head_ref=fresh[m.number].head_ref) for m in keep if m.number in fresh]
        rebuilds = manifest.rebuilds + (action.slug == "no-run")
        if len(members) < MIN_SIZE:
            _close(api, existing, f"{action.reason}; fewer than {MIN_SIZE} members left", log)
            return None
        if build(api, members, dev_tip, existing, rebuilds=rebuilds, now=now, sleep=sleep, log=log,
                 run_id=run_id) is None:
            return None
        return decisions
    if action.kind == "license":
        manifest = _required(manifest)
        dispatch_license(api, existing.number, manifest.candidate, log)
        _update_manifest(api, existing.number, replace(manifest, license_at=now()))
        watch_kick(api, live_run, log)
        return decisions
    if action.kind == "watch":
        watch_kick(api, action.run_id, log)
        return decisions
    # land
    manifest = _required(manifest)
    if lander:
        _emit_land(manifest.candidate, log)
    else:
        mq._wake_best_effort(api, log)
    return decisions


# --- landing (the queue-land job) -------------------------------------------------------------------


def required_contexts(gh: mq.GhApi) -> set[str]:
    """Every context dev's active rules require."""
    rules = mq._rest_pages(gh, f"repos/{mq.REPO}/rules/branches/{mq.BASE}")
    return {check["context"] for rule in rules if rule.get("type") == "required_status_checks"
            for check in rule["parameters"]["required_status_checks"]}


def chain_problems(gh: mq.GhApi, manifest: Manifest) -> list[str]:
    """Check that the candidate is exactly dev's old tip plus one merge commit per member, in order."""
    sha = manifest.candidate
    for member in reversed(manifest.members):
        commit = gh.rest("GET", f"repos/{mq.REPO}/git/commits/{sha}") or {}
        parents = [p.get("sha") for p in commit.get("parents") or []]
        if len(parents) != 2 or parents[1] != member.head_sha:
            return [f"commit {sha[:10]} is not the merge of #{member.number} at {member.head_sha[:10]}"]
        sha = str(parents[0])
    if sha != manifest.base:
        return [f"the candidate's first-parent chain ends at {sha[:10]}, not at {mq.BASE}'s {manifest.base[:10]}"]
    return []


def verify_landing(gh: mq.GhApi, candidate: str, now: datetime) -> list[str]:
    """Everything that must hold before dev is fast-forwarded to `candidate`; empty when all of it does.

    All reads use the built-in token. GitHub enforces dev's required checks on the update itself; this
    is the queue's own check, so that nothing it did not build and see green is ever landed.
    """
    batch = read_batch(gh)
    if batch is None or batch.manifest is None:
        return ["there is no open batch PR with a manifest"]
    manifest = batch.manifest
    if manifest.candidate != candidate or batch.head_sha != candidate:
        return [f"the batch PR is at {batch.head_sha[:10]}, its manifest names {manifest.candidate[:10]}, "
                f"and the job was asked to land {candidate[:10]}"]
    problems: list[str] = []
    if branch_tip(gh, BATCH_BRANCH) != candidate:
        problems.append(f"{BATCH_BRANCH} no longer points at the candidate")
    if branch_tip(gh, mq.BASE) != manifest.base:
        problems.append(f"{mq.BASE} moved since the candidate was built")
    problems += chain_problems(gh, manifest)
    for member in manifest.members:
        pr = mq.read_pr(gh, member.number)
        if pr.armed_at is None or pr.is_draft or not pr.same_repo or not pr.human_author:
            problems.append(f"#{member.number} is no longer an armed, same-repo, user-authored, ready PR")
        if pr.head_sha != member.head_sha:
            problems.append(f"#{member.number} has a new head")
    checks = mq.read_contexts(gh, candidate)
    for name in mq.ALL_CONTEXTS:
        state = mq.context_state([c for c in checks if c.context == name], now)
        if state != mq.PASSED:
            problems.append(f"{name} is {state} on the candidate")
    unknown = sorted(required_contexts(gh) - set(mq.ALL_CONTEXTS))
    if unknown:
        problems.append(f"{mq.BASE} requires contexts the queue does not judge: {', '.join(unknown)}")
    return problems


def land(gh: mq.GhApi, land_api: BatchApi, candidate: str, now: datetime, log: Callable[[str], None]) -> bool:
    """Fast-forward dev to a verified green candidate. The only write made with the App token.

    Args:
        gh: Reads, with the built-in token.
        land_api: The App-token client; its one call is the fast-forward below.
        candidate: The candidate the kick handed over.
        now: The current time (UTC).
        log: Receives the log lines.

    Returns:
        True if dev now points at the candidate.

    Raises:
        mq.GhError: A transient error, or a read failed.
    """
    problems = verify_landing(gh, candidate, now)
    if problems:
        for problem in problems:
            log(f"not landing {candidate[:10]}: {problem}")
        return False
    try:
        land_api.rest_json("PATCH", f"repos/{mq.REPO}/git/refs/heads/{mq.BASE}", {"sha": candidate, "force": False})
    except mq.GhError as exc:
        if mq._transient(exc):
            raise
        # Not a fast-forward (dev moved), or a rule GitHub enforces refused it: the next queue pass decides.
        log(f"GitHub refused to fast-forward {mq.BASE} to {candidate[:10]}: {exc}")
        return False
    log(f"landed: {mq.BASE} fast-forwarded to {candidate[:10]}")
    return True


def main(argv: list[str] | None = None) -> int:
    """`land`: the queue-land job's one step. Every input comes from the environment.

    Returns:
        0 when it landed or had nothing safe to land (the next queue pass decides); 1 on bad input.
    """
    args = sys.argv[1:] if argv is None else argv
    if args != ["land"]:
        print("usage: python3 -m Helper_Scripts.ci.merge_queue_batch land", file=sys.stderr)
        return 2
    mode = os.environ.get("MERGE_QUEUE", "").strip().lower()
    if mode != "on" or batch_mode(os.environ.get("MERGE_QUEUE_BATCH")) != "on":
        print("batching is not on (MERGE_QUEUE and MERGE_QUEUE_BATCH must both be 'on'); nothing to land")
        return 0
    candidate = os.environ.get("CANDIDATE", "").strip()
    token = os.environ.get(LAND_TOKEN_ENV, "").strip()
    if not SHA.fullmatch(candidate) or not token:
        print("::error::CANDIDATE must be a commit SHA and MQ_LAND_TOKEN must be set", file=sys.stderr)
        return 1
    gh = mq.Gh()
    mq._configure_server_ci_gate(gh)
    landed = land(gh, BatchGh(token=token), candidate, datetime.now(timezone.utc), print)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"## Merge queue land\n\n{'Landed' if landed else 'Did not land'} `{candidate}`.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
