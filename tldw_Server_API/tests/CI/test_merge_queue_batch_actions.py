"""The batch queue's action layer and landing, against a fake GitHub (TASK-15790; spec sections 5-7).

Also the off-switch proof: with MERGE_QUEUE_BATCH unset or `off`, `merge_queue.run` decides and calls
exactly what it did before batching existed, case by case over the existing `decide_front` table.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from urllib.parse import unquote

import pytest
from Helper_Scripts.ci import merge_queue as mq
from Helper_Scripts.ci import merge_queue_batch as mb

from tldw_Server_API.tests.CI import test_merge_queue_actions as qa
from tldw_Server_API.tests.CI import test_merge_queue_rules as qr

pytestmark = pytest.mark.unit

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
DEV = "d" * 40
OLD_CAND = "c" * 40
BOT_USER = {"login": "github-actions[bot]", "type": "Bot"}
GATES = tuple(sorted(c.workflow for c in mq.CONTEXTS if c.kind == "check"))
# dev's pull_request rule as `rules/branches/dev` lists it today (2026-11-29).
DEV_PR_RULE = {
    "allowed_merge_methods": ["merge"], "dismiss_stale_reviews_on_push": True, "require_code_owner_review": False,
    "require_extra_approval_for_unattributed_changes": True, "require_last_push_approval": False,
    "required_approving_review_count": 0, "required_review_thread_resolution": False, "required_reviewers": [],
}


def _sha(n: int) -> str:
    return f"{n:040x}"


@pytest.fixture(autouse=True)
def _trees(monkeypatch):
    """The tree check clones the real repository; here every candidate's trees are clean unless a test
    says otherwise. batch_trees itself is tested against real git in test_merge_queue_batch_trees.py."""
    checked = []

    def clean(manifest, merges):
        checked.append((manifest.candidate, list(merges)))
        return [], []

    monkeypatch.setattr(mb, "tree_problems", clean)
    return checked


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    for name in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "MERGE_QUEUE_BATCH", "MERGE_QUEUE_BATCH_MAX", mb.LANDER_ENV,
                 "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))


def _node(number, *, state="BEHIND", head=None, armed=True, draft=False, author="User", ref=None, labels=()):
    return {
        "number": number, "id": f"PR_{number}", "isDraft": draft, "headRefOid": head or _sha(number),
        "headRefName": ref or f"feat/{number}", "mergeStateStatus": state,
        "author": {"__typename": author}, "headRepository": {"nameWithOwner": mq.REPO},
        "autoMergeRequest": {"enabledAt": f"2026-11-30T0{min(number, 9)}:00:00Z"} if armed else None,
        "commits": {"nodes": [{"commit": {"committedDate": "2026-11-30T00:00:00Z"}}]},
        "labels": {"nodes": [{"name": name} for name in labels]},
    }


def _green_runs(sha, first=500, workflows=GATES, conclusion="success", status="completed", event="pull_request"):
    return [{"id": first + i, "path": f".github/workflows/{w}", "event": event, "status": status,
             "conclusion": conclusion if status == "completed" else None, "created_at": "2026-11-30T10:00:00Z",
             "head_sha": sha, "head_branch": mb.BATCH_BRANCH, "html_url": f"https://run/{first + i}",
             "check_suite_id": first + i} for i, w in enumerate(workflows)]


def _checks_for(sha, conclusion="success", first=500):
    """Each gate's check run, in the check suite of that gate's run from `_green_runs`."""
    gates = [c for c in mq.CONTEXTS if c.kind == "check"]
    return [{"name": c.name, "status": "completed", "conclusion": conclusion, "completed_at": "2026-11-30T11:58:00Z",
             "html_url": f"https://check/{c.name}", "check_suite": {"id": first + GATES.index(c.workflow)}}
            for c in gates]


def _licence(state="success"):
    return [{"context": mq.LICENSE.name, "state": state, "created_at": "2026-11-30T11:58:00Z", "target_url": "u"}]


def _held(rid, workflow, sha, branch=mb.BATCH_BRANCH, actor="github-actions[bot]"):
    return {"id": rid, "path": f".github/workflows/{workflow}", "event": "pull_request", "status": "completed",
            "conclusion": "action_required", "triggering_actor": {"login": actor}, "head_sha": sha,
            "head_branch": branch, "head_repository": {"full_name": mq.REPO}, "created_at": "2026-11-30T11:00:00Z",
            "html_url": f"https://run/{rid}"}


class FakeBatchGh:
    """A small model of the GitHub API the batch queue uses.

    Branches live in `refs`; `POST /merges` makes a merge commit on the named branch (or answers
    `outcomes[head]`: `conflict`, `noop` or `workflow`). The batch PR lives in `pulls`. Runs, check
    runs and statuses are served per commit; `held_after_push[sha]` are runs GitHub creates on a
    commit once a branch is moved to it. Every write is recorded in `calls`; `reads` counts reads.
    """

    def __init__(self, nodes=(), *, refs=None, pulls=(), meta=None, runs=None, checks=None, statuses=None,
                 comments=None, outcomes=None, commits=None, rules=None, held_after_push=None, run_status=None,
                 land_error=None, refuse=None, pr_rule=None):
        self.nodes = {n["number"]: n for n in nodes}
        self.refs = {"dev": DEV, **(refs or {})}
        self.pulls = [dict(p) for p in pulls]
        self.meta = meta or {}
        self.runs = {k: list(v) for k, v in (runs or {}).items()}
        self.checks = checks or {}
        self.statuses = statuses or {}
        # PR number -> [(comment id, body)], ids increasing as GitHub's are.
        self.comments = {k: [(i, b) for i, b in enumerate(v, start=1)] for k, v in (comments or {}).items()}
        self.comment_ids = 1000
        self.outcomes = outcomes or {}
        self.commits = dict(commits or {})
        self.rules = rules
        self.pr_rule = DEV_PR_RULE if pr_rule is None else pr_rule
        self.held_after_push = held_after_push or {}
        self.run_status = run_status or {}
        self.land_error = land_error
        # (method, path fragment) -> error text: GitHub refusing that write.
        self.refuse = dict(refuse or {})
        self.next_pr = 900
        self.calls = []
        self.pull_queries = []
        self.reads = 0
        self.made = 0

    # -- helpers
    def kinds(self):
        return [c[0] for c in self.calls]

    def _page(self, items, path):
        page = int(re.search(r"[?&]page=(\d+)", path).group(1))
        return items[(page - 1) * mq.PER_PAGE:page * mq.PER_PAGE]

    def _set_ref(self, branch, sha):
        self.refs[branch] = sha
        for run in self.held_after_push.pop(sha, []):
            self.runs.setdefault(sha, []).append(dict(run))
        for pull in self.pulls:
            if pull["head"]["ref"] == branch:
                pull["head"]["sha"] = sha

    # -- GhApi
    def graphql(self, query, **v):
        self.reads += 1
        if "files(first" in query:
            out = {}
            for alias, number in re.findall(r"(p\d+): pullRequest\(number: (\d+)\)", query):
                meta = self.meta.get(int(number), {})
                files = meta.get("files", ["src/x.py"])
                out[alias] = {"number": int(number), "title": meta.get("title", f"PR {number}"),
                              "baseRefName": meta.get("base", "dev"), "reviewDecision": meta.get("review"),
                              "labels": {"nodes": [{"name": n} for n in meta.get("labels", [])]},
                              "files": {"totalCount": meta.get("total", len(files)),
                                        "nodes": [{"path": f} for f in files]}}
            return {"data": {"repository": out}}
        if "comments(last" in query:
            nodes = [{"databaseId": i, "body": b, "createdAt": "2026-11-30T11:00:00Z", "author": qa.QUEUE_AUTHOR}
                     for i, b in self.comments.get(v["number"], [])]
            return {"data": {"repository": {"pullRequest": {"comments": {"nodes": nodes}}}}}
        if "pullRequest(number" in query:
            return {"data": {"repository": {"pullRequest": self.nodes[v["number"]]}}}
        raise AssertionError(f"unexpected query {query[:80]!r}")

    def _refused(self, method, path):
        for (m, fragment), error in self.refuse.items():
            if m == method and fragment in path:
                raise mq.GhError(error)

    def rest(self, method, path, fields=None):
        if method != "GET":
            self._refused(method, path)
        if method == "GET":
            self.reads += 1
            if "/pulls?state=open" in path:
                self.pull_queries.append(path)
                return [p for p in self.pulls if p["state"] == "open"]
            if "/git/ref/heads/" in path:
                branch = path.split("/git/ref/heads/")[1]
                if branch not in self.refs:
                    raise mq.GhError("gh: Not Found (HTTP 404)")
                return {"ref": f"refs/heads/{branch}", "object": {"sha": self.refs[branch]}}
            if "/actions/runs?" in path:
                sha = path.split("head_sha=")[1].split("&")[0]
                runs = self.runs.get(sha, [])
                if "status=action_required" in path:
                    runs = [r for r in runs if r.get("conclusion") == "action_required"]
                return {"total_count": len(runs), "workflow_runs": self._page(runs, path)}
            if "/check-runs" in path:
                name = unquote(re.search(r"[?&]check_name=([^&]+)", path).group(1))
                sha = path.split("/commits/")[1].split("/")[0]
                checks = [c for c in self.checks.get(sha, []) if c["name"] == name]
                return {"total_count": len(checks), "check_runs": self._page(checks, path)}
            if "/statuses" in path:
                sha = path.split("/commits/")[1].split("/")[0]
                return self._page(sorted(self.statuses.get(sha, []), key=lambda s: s["created_at"], reverse=True), path)
            if "/git/matching-refs/heads/" in path:
                prefix = path.split("/git/matching-refs/heads/")[1]
                return [{"ref": f"refs/heads/{b}", "object": {"sha": sha}} for b, sha in self.refs.items()
                        if b.startswith(prefix)]
            if "/git/commits/" in path:
                sha = path.rsplit("/", 1)[1]
                return {"sha": sha, "parents": [{"sha": p} for p in self.commits.get(sha, [])]}
            if "/rules/branches/" in path:
                contexts = list(mq.ALL_CONTEXTS) if self.rules is None else self.rules
                return self._page([{"type": "required_status_checks", "parameters": {
                    "required_status_checks": [{"context": c} for c in contexts]}},
                    {"type": "pull_request", "parameters": dict(self.pr_rule)}], path)
            if re.search(r"/actions/runs/\d+$", path):
                rid = int(path.rsplit("/", 1)[1])
                statuses = self.run_status.get(rid, ["completed"])
                return {"id": rid, "status": statuses.pop(0) if len(statuses) > 1 else statuses[0]}
            raise AssertionError(f"unexpected GET {path}")
        if method == "POST" and path.endswith("/merges"):
            head, branch = fields["head"], fields["base"]
            self.calls.append(("merge", branch, head))
            outcome = self.outcomes.get(head, "ok")
            if outcome == "conflict":
                raise mq.GhError("gh: Merge conflict (HTTP 409)")
            if outcome == "workflow":
                raise mq.GhError("gh: refusing to allow a GitHub App to create or update workflow "
                                 "`.github/workflows/x.yml` without `workflows` permission (HTTP 403)")
            if outcome == "noop":
                return None
            self.made += 1
            new = f"{0xE000 + self.made:040x}"
            self.commits[new] = [self.refs[branch], head]
            self.refs[branch] = new
            return {"sha": new}
        if method == "POST" and path.endswith("/dispatches"):
            self.calls.append(("dispatch", path.split("/workflows/")[1].split("/")[0], dict(fields)))
            return None
        if method == "POST" and path.endswith("/approve"):
            rid = int(path.split("/runs/")[1].split("/")[0])
            self.calls.append(("approve", rid))
            for runs in self.runs.values():
                for run in runs:
                    if run["id"] == rid:
                        run.update(status="queued", conclusion=None)
            return None
        if method == "POST" and path.endswith("/cancel"):
            self.calls.append(("cancel", int(path.split("/runs/")[1].split("/")[0])))
            return None
        if method == "POST" and path.endswith("/comments"):
            number = int(path.split("/issues/")[1].split("/")[0])
            self.calls.append(("comment", number, fields["body"]))
            self.comment_ids += 1
            self.comments.setdefault(number, []).append((self.comment_ids, fields["body"]))
            return {"id": self.comment_ids}
        if method == "DELETE" and "/git/refs/heads/" in path:
            branch = path.split("/git/refs/heads/")[1]
            self.calls.append(("delete-branch", branch))
            if self.refs.pop(branch, None) is None:
                raise mq.GhError("gh: Reference does not exist (HTTP 422)")
            for pull in self.pulls:  # GitHub closes a PR whose head branch is deleted
                if pull["head"]["ref"] == branch:
                    pull["state"] = "closed"
            return None
        if method == "DELETE" and "/actions/runs/" in path:
            self.calls.append(("delete-run", int(path.rsplit("/", 1)[1])))
            return None
        raise AssertionError(f"unexpected {method} {path}")

    def rest_json(self, method, path, payload):
        self._refused(method, path + " " + str(payload.get("ref", "")))
        if "/git/refs" in path:
            if method == "POST":
                branch = payload["ref"].removeprefix("refs/heads/")
                if branch in self.refs:
                    raise mq.GhError("gh: Reference already exists (HTTP 422)")
                self.calls.append(("claim" if branch.startswith(mb.LOCK_PREFIX) else "create-branch", branch,
                                   payload["sha"]))
                self._set_ref(branch, payload["sha"])
                return {}
            branch = path.split("/git/refs/heads/")[1]
            self.calls.append(("move-branch", branch, payload["sha"], payload["force"]))
            if branch == "dev" and self.land_error:
                raise mq.GhError(self.land_error)
            if branch not in self.refs:
                raise mq.GhError("gh: Reference does not exist (HTTP 422)")
            self._set_ref(branch, payload["sha"])
            return {}
        if method == "POST" and path.endswith("/pulls"):
            self.opened = dict(payload)
            number, self.next_pr = self.next_pr, self.next_pr + 1
            pull = {"number": number, "state": "open", "user": BOT_USER, "body": payload["body"],
                    "title": payload["title"], "base": {"ref": payload["base"]},
                    "head": {"ref": mb.BATCH_BRANCH, "sha": self.refs[mb.BATCH_BRANCH], "repo": {"full_name": mq.REPO}}}
            self.pulls.append(pull)
            self.calls.append(("open-pr", number, payload["title"]))
            return {"number": number}
        if method == "PATCH" and "/pulls/" in path:
            number = int(path.rsplit("/", 1)[1])
            pull = next(p for p in self.pulls if p["number"] == number)
            pull.update(payload)
            self.calls.append(("close-pr", number) if payload.get("state") == "closed" else ("update-pr", number))
            return {}
        raise AssertionError(f"unexpected {method} {path}")


def _prs(gh):
    return [mq._parse_pr(n) for n in gh.nodes.values()]


def _open_pull(gh):
    (pull,) = [p for p in gh.pulls if p["state"] == "open"]
    return pull


def _advance(gh, mode="on", batch="on", **kw):
    kw.setdefault("max_size", 4)
    kw.setdefault("lander", False)
    kw.setdefault("run_id", "77-1")
    return mb.advance(gh, _prs(gh), mode, batch, now=lambda: NOW, sleep=lambda s: None, log=lambda m: None, **kw)


def _qualified(*numbers, extra=None):
    """FakeBatchGh keyword arguments for line PRs whose own heads are green and unmarked."""
    runs, statuses = {}, {}
    for n in numbers:
        runs[_sha(n)] = _green_runs(_sha(n), first=100 * n)
        statuses[_sha(n)] = _licence()
    return {"runs": runs, "statuses": statuses, **(extra or {})}


def _batch_pull(manifest, head=None, state="open", user=BOT_USER, number=900):
    return {"number": number, "state": state, "user": user, "body": mb.batch_body(manifest), "title": "t",
            "base": {"ref": "dev"},
            "head": {"ref": mb.BATCH_BRANCH, "sha": head or manifest.candidate, "repo": {"full_name": mq.REPO}}}


def _manifest(members=(1, 2), candidate=OLD_CAND, base=DEV, **kw):
    built = kw.pop("built_at", NOW - timedelta(minutes=5))
    return mb.Manifest(base, candidate, tuple(mb.Member(n, _sha(n), f"feat/{n}") for n in members), built,
                       license_at=kw.pop("license_at", built), **kw)


def _chain(manifest):
    """The commit graph of a correctly built candidate."""
    commits, sha = {}, manifest.base
    shas = [f"{0xF000 + i:040x}" for i in range(len(manifest.members) - 1)] + [manifest.candidate]
    for member, merge in zip(manifest.members, shas):
        commits[merge] = [sha, member.head_sha]
        sha = merge
    return commits


# --- off means off ----------------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [None, "", "off", " OFF ", "nonsense"])
def test_batching_off_makes_no_call_at_all(batch):
    gh = FakeBatchGh([_node(1), _node(2)])
    assert _advance(gh, batch=batch) is None
    assert (gh.calls, gh.reads) == ([], 0)


def _decide_front_cases():
    """The existing decide_front table (test_merge_queue_rules), as (id, PrState, expected kind)."""
    mark = next(m for m in qr.test_decide_front_table.pytestmark if m.name == "parametrize")
    ids = mark.kwargs["ids"]
    return [pytest.param(pr, kind, id=case_id) for case_id, (pr, kind, _contexts) in zip(ids, mark.args[1])]


@pytest.mark.parametrize(("case", "kind"), _decide_front_cases())
@pytest.mark.parametrize("mode", ["dry", "on"])
def test_unset_or_off_batching_changes_no_queue_decision(monkeypatch, case, kind, mode):
    """Spec section 9: the switch's off position is today's queue. For every decide_front case, a full
    pass decides and calls exactly the same with MERGE_QUEUE_BATCH omitted, unset, `off` or garbage,
    and the batch module is never consulted for anything but that answer."""
    node = qa._node(1, head=qa.OLD, state=case.merge_state,
                    committed=case.head_committed_at.strftime("%Y-%m-%dT%H:%M:%SZ"))
    monkeypatch.setattr(mq, "read_contexts", lambda gh, sha: case.checks)
    consulted = []
    real_advance = mb.advance

    def watched(*args, **kwargs):
        consulted.append(args[3])
        result = real_advance(*args, **kwargs)
        assert result is None
        return result

    monkeypatch.setattr(mb, "advance", watched)
    outcomes = []
    for batch in (None, "", "off", "garbage"):
        gh = qa.FakeGh([dict(node)], behind_by={qa.OLD: 0}, runs={qa.NEW: []})
        try:
            decisions = mq.run(gh, mode, now=lambda: qr.NOW, sleep=lambda s: None, log=lambda m: None, batch_mode=batch)
        except mq.GhError as exc:
            decisions = [("raised", str(exc))]
        outcomes.append((decisions, gh.calls, gh.reads))
    assert all(outcome == outcomes[0] for outcome in outcomes)
    if mode == "dry":
        # A dry pass is decide_front's verdict as it stands (an `on` pass may wait out a young head first).
        assert outcomes[0][0][0][1].kind == kind
    assert consulted == ["off", "garbage"], "only a non-empty value reaches the batch module, which declines"


# --- building ---------------------------------------------------------------------------------------


def test_a_batch_is_built_merged_opened_licensed_approved_and_watched_in_that_order():
    gh = FakeBatchGh([_node(1), _node(2), _node(3)], **_qualified(1, 2, 3))
    decisions = _advance(gh)
    assert decisions and decisions[0][1].reason == "built: #1, #2, #3"
    assert {k: gh.opened[k] for k in ("draft", "head", "base")} == {"draft": True, "head": mb.BATCH_BRANCH, "base": "dev"}
    assert gh.opened["title"] == "[merge-queue batch] #1 #2 #3"
    assert all(q.endswith(f"&head={mq.REPO.split('/')[0]}:{mb.BATCH_BRANCH}&per_page=100") for q in gh.pull_queries)
    build = "queue/build-77-1"
    merges = [c for c in gh.calls if c[0] == "merge"]
    assert merges == [("merge", build, _sha(1)), ("merge", build, _sha(2)), ("merge", build, _sha(3))]
    candidate = gh.refs[mb.BATCH_BRANCH]
    assert gh.commits[candidate][1] == _sha(3)
    order = [c[:2] if c[0] in ("create-branch", "delete-branch") else c[0] for c in gh.calls
             if c[0] in ("claim", "create-branch", "merge", "delete-branch", "open-pr", "dispatch")]
    # queue/batch is created fresh at the candidate before the scratch branch goes.
    assert order == ["claim", ("create-branch", build), "merge", "merge", "merge",
                     ("create-branch", mb.BATCH_BRANCH), ("delete-branch", build), "open-pr", "dispatch", "dispatch"]
    licence, watch = [c for c in gh.calls if c[0] == "dispatch"]
    assert licence == ("dispatch", "frontend-license-gate.yml",
                       {"ref": "dev", "inputs[pr]": "900", "inputs[head]": candidate, "inputs[batch]": "true"})
    assert watch == ("dispatch", "security-required.yml",
                     {"ref": "dev", "inputs[queue_kick]": "true", "inputs[wait_run]": "watch-0"})
    assert build not in gh.refs, "the scratch branch is deleted"
    manifest = mb.parse_manifest(_open_pull(gh)["body"])
    assert manifest.candidate == candidate and manifest.base == DEV
    assert [m.number for m in manifest.members] == [1, 2, 3]
    (log,) = [c for c in gh.calls if c[0] == "comment"]
    assert log[1] == 900 and log[2].startswith(f"<!-- merge-queue:batch:{candidate} -->\n")


def test_build_approves_only_the_candidates_queue_held_gate_runs_and_deletes_the_rest():
    gh = FakeBatchGh([_node(1), _node(2)], **_qualified(1, 2))
    # The candidate's SHA is known only once built: the fake creates held runs when a branch reaches it.
    candidate = f"{0xE000 + 2:040x}"
    gh.held_after_push = {candidate: [
        _held(31, GATES[0], candidate),
        _held(32, "not-a-gate.yml", candidate),                  # not a gate: deleted
        _held(33, GATES[0], candidate, actor="someone"),         # someone else's: left alone
        _held(34, GATES[0], candidate, branch="feat/x"),         # not the batch branch: left alone
    ]}
    _advance(gh)
    assert ("approve", 31) in gh.calls and ("delete-run", 32) in gh.calls
    for call in (("approve", 33), ("approve", 34), ("approve", 32), ("delete-run", 33), ("delete-run", 34)):
        assert call not in gh.calls, call


def test_a_member_that_conflicts_with_an_earlier_one_is_left_out_and_the_batch_goes_on():
    gh = FakeBatchGh([_node(1), _node(2), _node(3)], outcomes={_sha(2): "conflict"}, **_qualified(1, 2, 3))
    _advance(gh)
    manifest = mb.parse_manifest(_open_pull(gh)["body"])
    assert [m.number for m in manifest.members] == [1, 3]


@pytest.mark.parametrize("outcome", ["conflict", "noop", "workflow"])
def test_no_batch_when_fewer_than_two_members_merge(outcome):
    gh = FakeBatchGh([_node(1), _node(2)], outcomes={_sha(2): outcome}, **_qualified(1, 2))
    assert _advance(gh) is None
    assert "open-pr" not in gh.kinds() and mb.BATCH_BRANCH not in gh.refs
    assert ("delete-branch", "queue/build-77-1") in gh.calls


def test_an_unknown_merge_error_falls_back_and_releases_the_claim_and_the_scratch_branch():
    """Batching never stops the queue (spec section 5): the one-at-a-time pass runs instead, and the
    claim goes so the next pass may try again at once."""
    gh = FakeBatchGh([_node(1), _node(2)], refuse={("POST", "/merges"): "gh: Something odd (HTTP 400)"},
                     **_qualified(1, 2))
    assert _advance(gh) is None
    (claim,) = [c for c in gh.calls if c[0] == "claim"]
    assert ("delete-branch", "queue/build-77-1") in gh.calls and ("delete-branch", claim[1]) in gh.calls
    assert "open-pr" not in gh.kinds() and mb.BATCH_BRANCH not in gh.refs


def test_planning_skips_unqualified_prs_and_reads_little():
    gh = FakeBatchGh([_node(1), _node(2), _node(3)], meta={2: {"files": [".github/workflows/x.yml"]}},
                     **_qualified(1, 3))
    _advance(gh)
    assert [m.number for m in mb.parse_manifest(_open_pull(gh)["body"]).members] == [1, 3]


def test_a_front_with_a_batch_solo_comment_on_its_head_is_not_batched():
    marker = f"<!-- merge-queue:{mb.SOLO_MARKER}:{_sha(1)} -->\nx"
    gh = FakeBatchGh([_node(1), _node(2)], comments={1: [marker]}, **_qualified(1, 2))
    assert _advance(gh) is None
    assert gh.calls == []


def test_no_planning_reads_while_the_front_is_up_to_date():
    gh = FakeBatchGh([_node(1, state="BLOCKED"), _node(2)], **_qualified(1, 2))
    assert _advance(gh) is None
    assert gh.calls == [] and gh.reads == 1, "only the batch PR lookup"


def test_dry_batching_plans_but_changes_nothing():
    gh = FakeBatchGh([_node(1), _node(2)], **_qualified(1, 2))
    lines = []
    assert mb.advance(gh, _prs(gh), "on", "dry", now=lambda: NOW, sleep=lambda s: None, log=lines.append,
                      max_size=4, lander=False, run_id="1-1") is None
    assert gh.calls == [] and "batch plan: #1, #2" in lines


def test_queue_dry_mode_keeps_batching_dry_too():
    gh = FakeBatchGh([_node(1), _node(2)], **_qualified(1, 2))
    assert _advance(gh, mode="dry", batch="on") is None and gh.calls == []


# --- an open batch ----------------------------------------------------------------------------------


def _open_batch(*, checks="success", members=(1, 2), dev=DEV, nodes=None, run_live=False, **kw):
    manifest = _manifest(members=members, **kw)
    runs = {OLD_CAND: _green_runs(OLD_CAND, status="in_progress" if run_live else "completed")}
    gh = FakeBatchGh(nodes or [_node(n) for n in members], refs={"dev": dev, mb.BATCH_BRANCH: OLD_CAND},
                     pulls=[_batch_pull(manifest)], runs=runs,
                     checks={OLD_CAND: [] if run_live else _checks_for(OLD_CAND, checks)},
                     statuses={OLD_CAND: _licence()}, commits=_chain(manifest))
    gh.next_pr = 901
    return gh, manifest


def test_a_green_batch_in_the_kick_hands_its_candidate_to_queue_land(tmp_path, monkeypatch):
    """N3: a refused landing wakes nothing, so the kick also queues a watch kick on its own run. It waits in
    the kick's concurrency group until this run (queue-land included) is done, then decides at once."""
    monkeypatch.setenv("GITHUB_RUN_ID", "4242")
    gh, _ = _open_batch()
    decisions = _advance(gh, lander=True)
    assert decisions[0][1].reason.startswith("land:")
    assert (tmp_path / "output").read_text() == f"land={OLD_CAND}\n"
    assert [c for c in gh.calls if c[0] == "dispatch"] == [
        ("dispatch", "security-required.yml", {"ref": "dev", "inputs[queue_kick]": "true",
                                               "inputs[wait_run]": "watch-4242"})]


def test_a_green_batch_elsewhere_wakes_a_kick_instead(tmp_path):
    gh, _ = _open_batch()
    _advance(gh, lander=False)
    assert [c for c in gh.calls if c[0] == "dispatch"] == [
        ("dispatch", "security-required.yml", {"ref": "dev", "inputs[queue_kick]": "true"})]
    assert not (tmp_path / "output").exists()


def test_a_running_batch_starts_a_watch_kick_on_one_of_its_live_runs():
    gh, _ = _open_batch(run_live=True)
    _advance(gh)
    (watch,) = [c for c in gh.calls if c[0] == "dispatch"]
    assert watch[2]["inputs[wait_run]"] == f"watch-{max(r['id'] for r in gh.runs[OLD_CAND])}"


def test_a_red_batch_sends_every_member_solo_and_closes_the_batch_pr():
    gh, _ = _open_batch(checks="failure")
    assert _advance(gh) is None, "the one-at-a-time pass runs in the same queue run"
    solo = [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)]
    assert [c[1] for c in solo] == [1, 2]
    for _, number, body in solo:
        assert body.startswith(f"<!-- merge-queue:{mb.SOLO_MARKER}:{_sha(number)} -->\n")
        assert "https://check/" in body
    assert ("close-pr", 900) in gh.calls
    assert "merge" not in gh.kinds() and "move-branch" not in gh.kinds()


def test_dev_moving_rebuilds_the_same_members_on_the_new_tip():
    gh, _ = _open_batch(dev="e" * 40)
    _advance(gh)
    manifest = mb.parse_manifest(_open_pull(gh)["body"])
    assert manifest.base == "e" * 40 and [m.number for m in manifest.members] == [1, 2]
    # queue/batch is never moved: the old PR is closed and its branch deleted, then both are made anew.
    assert [c[:2] for c in gh.calls if c[0] in ("close-pr", "open-pr") or c[:2] == ("delete-branch", mb.BATCH_BRANCH)
            or c[:2] == ("create-branch", mb.BATCH_BRANCH)] == [
        ("close-pr", 900), ("delete-branch", mb.BATCH_BRANCH), ("create-branch", mb.BATCH_BRANCH), ("open-pr", 901)]
    assert "move-branch" not in gh.kinds()
    assert ("cancel", 500) not in gh.calls  # the old candidate's runs were completed


def test_a_member_that_left_is_dropped_and_too_few_left_closes_the_batch():
    gh, _ = _open_batch(members=(1, 2), nodes=[_node(1), _node(2, armed=False)])
    assert _advance(gh) is None
    assert ("close-pr", 900) in gh.calls and "merge" not in gh.kinds()


def test_a_member_that_left_is_dropped_and_the_rest_rebuild():
    gh, _ = _open_batch(members=(1, 2, 3), nodes=[_node(1), _node(2, head="f" * 40), _node(3)])
    _advance(gh)
    assert [m.number for m in mb.parse_manifest(_open_pull(gh)["body"]).members] == [1, 3]


def test_a_batch_pr_without_a_manifest_is_closed():
    gh, _ = _open_batch()
    _open_pull(gh)["body"] = "edited by someone"
    assert _advance(gh) is None
    assert ("close-pr", 900) in gh.calls


def test_a_batch_pr_opened_by_anyone_else_is_ignored():
    gh, manifest = _open_batch()
    gh.pulls = [_batch_pull(manifest, user={"login": "rmusser01", "type": "User"})]
    gh.nodes = {}
    assert _advance(gh) is None
    assert gh.calls == []


def test_a_stale_missing_licence_is_dispatched_again_and_recorded():
    gh, _ = _open_batch(license_at=NOW - mq.STALE_PENDING - timedelta(minutes=1))
    gh.statuses = {}
    _advance(gh)
    assert [c[1] for c in gh.calls if c[0] == "dispatch"] == ["frontend-license-gate.yml", "security-required.yml"]
    assert mb.parse_manifest(_open_pull(gh)["body"]).license_at == NOW


def test_dry_mode_with_an_open_batch_only_logs():
    gh, _ = _open_batch(checks="failure")
    assert _advance(gh, batch="dry") is None
    assert gh.calls == []


# --- landing ----------------------------------------------------------------------------------------


def _landing(**kw):
    gh, manifest = _open_batch(**kw)
    for n in manifest.members:
        gh.nodes[n.number] = _node(n.number, state="BEHIND")
    return gh, manifest


def test_land_fast_forwards_dev_with_the_app_token_and_nothing_else():
    gh, _ = _landing()
    app = FakeBatchGh()
    app.refs = gh.refs
    assert mb.land(gh, app, OLD_CAND, NOW, lambda m: None) is True
    assert app.calls == [("move-branch", "dev", OLD_CAND, False)]
    assert not [c for c in gh.calls if c[0] in ("move-branch", "merge", "create-branch")], "no write with the built-in token"


@pytest.mark.parametrize("breakage", [
    "dev-moved", "branch-moved", "member-disarmed", "member-pushed", "context-red", "context-missing",
    "wrong-candidate", "extra-commit", "unknown-required-context", "no-batch-pr",
])
def test_land_refuses_anything_it_did_not_build_and_see_green(breakage):
    gh, manifest = _landing()
    candidate = OLD_CAND
    if breakage == "dev-moved":
        gh.refs["dev"] = "e" * 40
    elif breakage == "branch-moved":
        gh.refs[mb.BATCH_BRANCH] = "e" * 40
    elif breakage == "member-disarmed":
        gh.nodes[2] = _node(2, armed=False)
    elif breakage == "member-pushed":
        gh.nodes[2] = _node(2, head="e" * 40)
    elif breakage == "context-red":
        gh.checks[OLD_CAND] = _checks_for(OLD_CAND, "failure")
    elif breakage == "context-missing":
        gh.statuses = {}
    elif breakage == "wrong-candidate":
        candidate = "e" * 40
    elif breakage == "extra-commit":
        gh.commits[OLD_CAND] = ["a" * 40, _sha(2)]
    elif breakage == "unknown-required-context":
        gh.rules = [*mq.ALL_CONTEXTS, "Some new required check"]
    elif breakage == "no-batch-pr":
        gh.pulls = []
    app = FakeBatchGh()
    lines = []
    assert mb.land(gh, app, candidate, NOW, lines.append) is False
    assert app.calls == [] and lines


def test_a_refused_fast_forward_is_logged_not_raised():
    gh, _ = _landing()
    app = FakeBatchGh(land_error="gh: Update is not a fast forward (HTTP 422)")
    lines = []
    assert mb.land(gh, app, OLD_CAND, NOW, lines.append) is False
    assert any("refused" in line for line in lines)


def test_a_transient_error_on_the_fast_forward_fails_the_job():
    gh, _ = _landing()
    app = FakeBatchGh(land_error="gh: Server Error (HTTP 502)")
    with pytest.raises(mq.GhError):
        mb.land(gh, app, OLD_CAND, NOW, lambda m: None)


def test_land_main_needs_both_switches_on_a_sha_and_a_token(monkeypatch):
    monkeypatch.setenv("MERGE_QUEUE", "on")
    monkeypatch.setenv("MERGE_QUEUE_BATCH", "dry")
    monkeypatch.setattr(mb, "land", lambda *a, **k: pytest.fail("must not land"))
    assert mb.main(["land"]) == 0
    monkeypatch.setenv("MERGE_QUEUE_BATCH", "on")
    monkeypatch.setenv("CANDIDATE", "not-a-sha")
    monkeypatch.setenv(mb.LAND_TOKEN_ENV, "t")
    assert mb.main(["land"]) == 1
    assert mb.LAND_TOKEN_ENV not in mq.os.environ, "read once and removed, so no gh process inherits it"
    monkeypatch.setenv("CANDIDATE", OLD_CAND)
    monkeypatch.delenv(mb.LAND_TOKEN_ENV, raising=False)
    assert mb.main(["land"]) == 1
    assert mb.main([]) == 2


# --- watching ---------------------------------------------------------------------------------------


def test_watch_waits_for_the_run_then_returns():
    gh = FakeBatchGh(run_status={42: ["in_progress", "in_progress", "completed"]})
    slept = []
    mb.watch_from_env(gh, "watch-42", slept.append, lambda m: None)
    assert slept == [mb.WATCH_POLL_S, mb.WATCH_POLL_S]


def test_watch_is_bounded():
    gh = FakeBatchGh(run_status={42: ["in_progress"]})
    slept = []
    mb.watch_from_env(gh, "watch-42", slept.append, lambda m: None)
    assert len(slept) == mb.WATCH_TRIES


@pytest.mark.parametrize("value", ["", "42", "watch-", "watch-x", "watch-1; rm", " watch-1x"])
def test_anything_but_a_watch_value_is_not_a_watch(value):
    gh = FakeBatchGh()
    mb.watch_from_env(gh, value, lambda s: pytest.fail("slept"), lambda m: None)
    assert gh.reads == 0


def test_watch_zero_sleeps_a_fixed_time():
    slept = []
    mb.watch_from_env(FakeBatchGh(), "watch-0", slept.append, lambda m: None)
    assert slept == [mb.WATCH_IDLE_S]


def test_main_runs_the_watch_only_with_batching_set(monkeypatch):
    """merge_queue.main waits on a watch kick's run before its pass, and only with batching set."""
    gh = FakeBatchGh(run_status={9: ["in_progress", "completed"]})
    monkeypatch.setattr(mq, "Gh", lambda: gh)
    monkeypatch.setattr(mq, "run", lambda gh, mode, wait_run=None, batch_mode=None: [])
    monkeypatch.setattr(mq, "_configure_server_ci_gate", lambda gh: None)
    monkeypatch.setattr(mq.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("MERGE_QUEUE", "on")
    monkeypatch.setenv("WAIT_RUN", "watch-9")
    mq.main()
    unset_reads = gh.reads
    monkeypatch.setenv("MERGE_QUEUE_BATCH", "off")
    mq.main()
    off_reads = gh.reads
    monkeypatch.setenv("MERGE_QUEUE_BATCH", "on")
    mq.main()
    assert (unset_reads, off_reads, gh.reads) == (0, 0, 2), "polled run 9 until it completed, only when on"


# --- racing queue runs --------------------------------------------------------------------------------


def test_a_racing_run_that_lost_the_claim_builds_nothing_and_holds_the_pass():
    """A merge fires a push and a close for every member: the queue runs that wake must not each build
    a candidate, or every one of them would start a full required CI cycle."""
    first = FakeBatchGh([_node(1), _node(2)], **_qualified(1, 2))
    _advance(first)
    (claim,) = [c for c in first.calls if c[0] == "claim"]
    second = FakeBatchGh([_node(1), _node(2)], refs={claim[1]: DEV}, **_qualified(1, 2))
    decisions = _advance(second, run_id="78-1")
    assert decisions and decisions[0][1].reason == "a racing queue run is building this batch"
    assert "merge" not in second.kinds() and "open-pr" not in second.kinds()


def test_the_claim_is_the_same_for_the_same_plan_and_differs_for_another():
    gh = FakeBatchGh()
    members = [mb.Member(1, _sha(1)), mb.Member(2, _sha(2))]
    lock = mb.claim_build(gh, DEV, members, None, NOW)
    assert lock and lock.startswith(mb.LOCK_PREFIX)
    assert mb.claim_build(gh, DEV, members, None, NOW) is None
    assert mb.claim_build(gh, DEV, members[:1] + [mb.Member(3, _sha(3))], None, NOW)
    assert mb.claim_build(gh, DEV, members, OLD_CAND, NOW), "a rebuild of another candidate is a new claim"
    assert mb.claim_build(gh, DEV, members, None, NOW + timedelta(seconds=mb.LOCK_WINDOW_S)), "a claim expires"


def test_a_build_deletes_older_claims_but_its_own():
    gh = FakeBatchGh([_node(1), _node(2)], refs={f"{mb.LOCK_PREFIX}old": DEV}, **_qualified(1, 2))
    _advance(gh)
    (claim,) = [c for c in gh.calls if c[0] == "claim"]
    assert ("delete-branch", f"{mb.LOCK_PREFIX}old") in gh.calls
    assert claim[1] in gh.refs


def test_an_unknown_front_is_settled_before_planning(monkeypatch):
    gh = FakeBatchGh([_node(1, state="UNKNOWN"), _node(2)], **_qualified(1, 2))
    settled = mq.PrState(**{**mq._parse_pr(_node(1)).__dict__})
    monkeypatch.setattr(mq, "settle_unknown", lambda gh_, pr, sleep: settled)
    _advance(gh)
    assert [m.number for m in mb.parse_manifest(_open_pull(gh)["body"]).members] == [1, 2]


def test_held_runs_of_a_stale_candidate_are_never_approved():
    """dev moved: the old candidate's runs would test something that can no longer land."""
    gh, _ = _open_batch(dev="e" * 40)
    gh.runs[OLD_CAND].append(_held(77, GATES[0], OLD_CAND))
    gh.outcomes = {_sha(2): "conflict"}  # the rebuild then has too few members and closes the batch
    _advance(gh)
    assert ("approve", 77) not in gh.calls


def test_held_runs_of_a_current_candidate_are_approved_while_it_is_watched():
    gh, _ = _open_batch(run_live=True)
    gh.runs[OLD_CAND].append(_held(77, GATES[0], OLD_CAND))
    _advance(gh)
    assert ("approve", 77) in gh.calls


# --- review fixes: the error fallback, fresh branches, stuck states, reviews (TASK-15790 review) ------------


def test_a_stale_queue_batch_branch_is_deleted_and_created_fresh_never_moved():
    """Moving an old candidate's branch across a workflow-file change on dev is refused to the built-in
    token, so the queue never moves queue/batch."""
    gh = FakeBatchGh([_node(1), _node(2)], refs={mb.BATCH_BRANCH: OLD_CAND}, **_qualified(1, 2))
    _advance(gh)
    batch_calls = [c[:2] for c in gh.calls if len(c) > 1 and c[1] == mb.BATCH_BRANCH]
    assert batch_calls == [("delete-branch", mb.BATCH_BRANCH), ("create-branch", mb.BATCH_BRANCH)]
    assert "move-branch" not in gh.kinds()


def test_closing_a_batch_deletes_queue_batch():
    gh, _ = _open_batch(checks="failure")
    _advance(gh)
    assert ("close-pr", 900) in gh.calls and mb.BATCH_BRANCH not in gh.refs


@pytest.mark.parametrize("refusal", [
    {("POST", "refs/heads/queue/batch"): "gh: refusing to allow a GitHub App to create or update workflow "
                                         "`.github/workflows/x.yml` without `workflows` permission (HTTP 403)"},
    {("POST", "/pulls"): "gh: Validation Failed: A pull request already exists (HTTP 422)"},
    {("POST", "/dispatches"): "gh: Workflow does not have 'workflow_dispatch' trigger (HTTP 422)"},
], ids=["batch-branch-refused", "pr-refused", "licence-dispatch-refused"])
def test_a_build_error_falls_back_to_the_one_at_a_time_pass_and_cleans_up(refusal):
    gh = FakeBatchGh([_node(1), _node(2)], refuse=refusal, **_qualified(1, 2))
    assert _advance(gh) is None
    (claim,) = [c for c in gh.calls if c[0] == "claim"]
    assert ("delete-branch", claim[1]) in gh.calls, "the claim is released"
    assert not [p for p in gh.pulls if p["state"] == "open"], "no batch PR is left open"


def test_an_error_on_an_open_batch_closes_it_and_falls_back():
    gh, _ = _open_batch(run_live=True)
    gh.refuse = {("POST", "/dispatches"): "gh: Not Found (HTTP 404)"}
    original = gh.rest

    def rest(method, path, fields=None):
        if method == "GET" and "/check-runs" in path:
            raise mq.GhError("gh: Bad credentials (HTTP 401)")
        return original(method, path, fields)

    gh.rest = rest
    assert _advance(gh) is None
    assert ("close-pr", 900) in gh.calls and mb.BATCH_BRANCH not in gh.refs


def test_a_batch_path_error_lets_the_one_at_a_time_pass_decide_as_if_batching_were_off(monkeypatch):
    def broken(gh):
        raise mq.GhError("gh: Something unexpected (HTTP 400)")

    monkeypatch.setattr(mb, "read_batches", broken)
    outcomes = []
    for batch in (None, "on"):
        gh = qa.FakeGh([qa._node(1, state="BLOCKED")], checks={qa.OLD: _checks_for(qa.OLD)},
                       statuses={qa.OLD: _licence()})
        outcomes.append(mq.run(gh, "on", now=lambda: qa.NOW, sleep=lambda s: None, log=lambda m: None,
                               batch_mode=batch))
    assert outcomes[0] == outcomes[1] and outcomes[0][0][1].kind == "wait"


def test_a_pr_from_queue_batch_that_the_queue_did_not_open_pauses_batching():
    foreign = {"number": 77, "state": "open", "user": {"login": "rmusser01", "type": "User"}, "base": {"ref": "dev"},
               "head": {"ref": mb.BATCH_BRANCH, "sha": "e" * 40, "repo": {"full_name": mq.REPO}}}
    gh = FakeBatchGh([_node(1), _node(2)], pulls=[foreign], **_qualified(1, 2))
    lines = []
    assert mb.advance(gh, _prs(gh), "on", "on", now=lambda: NOW, sleep=lambda s: None, log=lines.append,
                      max_size=4, lander=False, run_id="1-1") is None
    assert gh.calls == [] and any("batching paused: #77" in line for line in lines)


def test_the_kick_verifies_records_the_hand_over_and_only_then_emits(tmp_path, _trees, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "4242")
    gh, _ = _open_batch()
    _advance(gh, lander=True)
    manifest = mb.parse_manifest(_open_pull(gh)["body"])
    assert (manifest.land_attempts, manifest.land_at, manifest.land_run) == (1, NOW, 4242)
    assert (tmp_path / "output").read_text() == f"land={OLD_CAND}\n"
    assert [c[0] for c in _trees] == [OLD_CAND], "the tree check ran before the hand-over"


def test_a_candidate_whose_trees_are_not_what_the_queue_built_goes_solo_at_hand_over(monkeypatch, tmp_path):
    monkeypatch.setattr(mb, "tree_problems", lambda manifest, merges: (["merge ffff is not the clean merge"], []))
    gh, _ = _open_batch()
    assert _advance(gh, lander=True) is None
    assert ("close-pr", 900) in gh.calls and not (tmp_path / "output").exists()
    solo = [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)]
    assert len(solo) == 2 and all("failed its landing checks" in c[2] for c in solo)


def test_a_state_problem_at_hand_over_is_held_recorded_and_watched(tmp_path):
    gh, _ = _open_batch()
    gh.meta = {2: {"labels": ["ci:full"]}}  # added after the batch was built
    assert _advance(gh, lander=True)
    assert not (tmp_path / "output").exists() and "close-pr" not in gh.kinds()
    assert mb.parse_manifest(_open_pull(gh)["body"]).holds == 1
    assert [c[2]["inputs[wait_run]"] for c in gh.calls if c[0] == "dispatch"] == ["watch-0"], \
        "nothing else wakes the queue for a hold"


def test_a_candidate_held_hold_cap_times_goes_solo():
    gh, _ = _open_batch(holds=mb.HOLD_CAP - 1)
    gh.meta = {2: {"labels": ["ci:full"]}}
    assert _advance(gh, lander=True) is None
    solo = [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)]
    assert len(solo) == 2 and all(f"held from landing {mb.HOLD_CAP} times" in c[2] for c in solo)


def test_a_tree_check_that_could_not_run_holds_instead_of_going_solo(monkeypatch, tmp_path):
    """N4b: a clone that hit the network says nothing about the candidate; it never sends members solo."""
    monkeypatch.setattr(mb, "tree_problems", lambda manifest, merges: ([], ["the candidate's trees could not be checked"]))
    gh, _ = _open_batch()
    assert _advance(gh, lander=True)
    assert "close-pr" not in gh.kinds() and not (tmp_path / "output").exists()
    assert not [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)]
    assert mb.parse_manifest(_open_pull(gh)["body"]).holds == 1


@pytest.mark.parametrize("minutes", [2, 12, 90])
def test_a_hand_over_whose_run_is_still_live_is_waited_for_however_long_it_takes(minutes):
    """N2: queue-land may wait for a runner well past any fixed grace. While its run is live, every pass,
    kick or not, watches that run instead of sending a green batch solo."""
    gh, _ = _open_batch(land_at=NOW - timedelta(minutes=minutes), land_attempts=1, land_run=4242)
    gh.run_status = {4242: ["queued"]}
    for lander in (False, True):
        assert _advance(gh, lander=lander)
    assert "close-pr" not in gh.kinds() and "comment" not in gh.kinds()
    assert {c[2]["inputs[wait_run]"] for c in gh.calls if c[0] == "dispatch"} == {"watch-4242"}


def test_a_finished_hand_over_that_did_not_land_is_handed_over_once_more_then_sent_solo(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "5000")
    gh, _ = _open_batch(land_at=NOW - timedelta(minutes=3), land_attempts=1, land_run=4242)
    gh.run_status = {4242: ["completed"]}
    _advance(gh, lander=True)
    manifest = mb.parse_manifest(_open_pull(gh)["body"])
    assert (manifest.land_attempts, manifest.land_run) == (2, 5000)
    assert (tmp_path / "output").read_text() == f"land={OLD_CAND}\n"
    gh.run_status = {5000: ["completed"]}
    assert _advance(gh, lander=True) is None
    assert ("close-pr", 900) in gh.calls
    solo = [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)]
    assert len(solo) == 2 and all("after 2 hand-overs" in c[2] for c in solo)


def test_a_landed_batch_is_left_alone(tmp_path):
    """M6: dev at the candidate means it landed; GitHub marks everything merged. Nothing is rebuilt, closed
    or handed over, and the one-at-a-time pass does not run on members that are being marked merged. A
    watch kick looks again, in case GitHub never marks the batch PR merged."""
    gh, _ = _open_batch(dev=OLD_CAND, land_at=NOW - timedelta(minutes=2), land_attempts=1, land_run=4242)
    decisions = _advance(gh, lander=True)
    assert decisions and decisions[0][1].reason.startswith("landed:")
    assert [(c[0], c[2]["inputs[wait_run]"]) for c in gh.calls] == [("dispatch", "watch-0")]
    assert not (tmp_path / "output").exists()


def test_a_landed_batch_pr_github_never_marked_merged_is_closed_after_the_grace():
    """m1 (third review): `landed` relies on GitHub marking the draft batch PR merged. One still open
    LANDED_GRACE after its hand-over is closed by the queue, so it cannot hold batching or the
    one-at-a-time pass for ever."""
    gh, _ = _open_batch(dev=OLD_CAND, land_at=NOW - mb.LANDED_GRACE - timedelta(seconds=1), land_attempts=1,
                        land_run=4242)
    assert _advance(gh, lander=True) is None
    assert ("close-pr", 900) in gh.calls and "dispatch" not in gh.kinds()
    assert not [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)], "landed members get no solo comment"


def test_a_landed_batch_pr_that_cannot_be_closed_lets_the_one_at_a_time_pass_run():
    gh, _ = _open_batch(dev=OLD_CAND, land_at=NOW - timedelta(hours=1), land_attempts=1, land_run=4242)
    gh.refuse = {("PATCH", "/pulls/900"): "gh: Server Error (HTTP 502)"}
    assert _advance(gh, lander=True) is None
    assert _open_pull(gh)["number"] == 900


def test_a_licence_status_that_never_appears_goes_solo_after_two_dispatches():
    stale = NOW - mq.STALE_PENDING - timedelta(minutes=1)
    gh, _ = _open_batch(license_at=stale, license_dispatches=2)
    gh.statuses = {}
    _advance(gh)
    assert ("close-pr", 900) in gh.calls
    assert "frontend-license-gate.yml" not in [c[1] for c in gh.calls if c[0] == "dispatch"]


def test_a_rebuild_keeps_titles_and_drops_a_member_that_gained_a_solo_label():
    gh, _ = _open_batch(members=(1, 2, 3), dev="e" * 40)
    gh.meta = {1: {"title": "Fix the thing"}, 2: {"labels": ["ci:full"]}, 3: {"title": "Other"}}
    seen = []
    original = gh.rest

    def rest(method, path, fields=None):
        if method == "POST" and path.endswith("/merges"):
            seen.append(fields["commit_message"])
        return original(method, path, fields)

    gh.rest = rest
    _advance(gh)
    assert [m.number for m in mb.parse_manifest(_open_pull(gh)["body"]).members] == [1, 3]
    assert [m.splitlines()[2] for m in seen] == ["Fix the thing", "Other"], "titles survive the rebuild"


def test_merge_commit_messages_carry_the_member_title():
    gh = FakeBatchGh([_node(1), _node(2)], meta={1: {"title": "Fix the thing"}}, **_qualified(1, 2))
    seen = []
    original = gh.rest

    def rest(method, path, fields=None):
        if method == "POST" and path.endswith("/merges"):
            seen.append(fields["commit_message"])
        return original(method, path, fields)

    gh.rest = rest
    _advance(gh)
    assert seen[0].startswith("Merge pull request #1 from rmusser01/feat/1\n\nFix the thing\n")


@pytest.mark.parametrize("review", ["REVIEW_REQUIRED", "CHANGES_REQUESTED"])
def test_a_member_awaiting_a_required_review_is_not_batched_or_landed(review, tmp_path):
    gh = FakeBatchGh([_node(1), _node(2), _node(3)], meta={2: {"review": review}}, **_qualified(1, 2, 3))
    _advance(gh)
    assert [m.number for m in mb.parse_manifest(_open_pull(gh)["body"]).members] == [1, 3]
    landing, _ = _landing()
    landing.meta = {2: {"review": review}}
    verdict = mb.verify_landing(landing, OLD_CAND, NOW)
    assert any("review decision" in problem for problem in verdict.state)


def test_verify_landing_refuses_a_member_whose_base_left_dev():
    gh, _ = _landing()
    gh.meta = {1: {"base": "main"}}
    assert any("its base is main" in problem for problem in mb.verify_landing(gh, OLD_CAND, NOW).state)


def test_an_unknown_front_is_settled_once_for_both_passes(monkeypatch):
    gh = FakeBatchGh([_node(1, state="UNKNOWN"), _node(2, state="BLOCKED")], **_qualified(1, 2))
    settled = mq._parse_pr(_node(1, state="BLOCKED"))
    calls = []
    monkeypatch.setattr(mq, "settle_unknown", lambda gh_, pr, sleep: calls.append(pr.number) or settled)
    prs = _prs(gh)
    done: set[int] = set()
    assert mb.advance(gh, prs, "on", "on", now=lambda: NOW, sleep=lambda s: None, log=lambda m: None,
                      max_size=4, lander=False, run_id="1-1", settled=done) is None
    assert calls == [1] and prs[0].merge_state == "BLOCKED", "the one-at-a-time pass sees the settled state"
    assert done == {1}, "and knows not to settle it again"


# --- second review: transient errors, error kinds, fresh reads, PR-rule parameters (TASK-15790) -------------

TRANSIENT = "gh: HTTP 502"


def _failing(gh, method, fragment, error):
    """Make one kind of call on the fake raise `error`."""
    original = gh.rest

    def rest(m, path, fields=None):
        if m == method and fragment in path:
            raise mq.GhError(f"gh api -X failed: {error}")
        return original(m, path, fields)

    gh.rest = rest


def test_a_transient_error_reading_the_batch_prs_keeps_everything_and_wakes_nothing():
    """N4a: a 502 on the very first read deletes nothing (deleting queue/batch would close a live batch PR)
    and holds the pass, so the one-at-a-time pass cannot rebase a member. I-new (third review): with
    nothing read there is nothing to count the keep on, so no kick either; the next event tries again."""
    gh, _ = _open_batch()
    _failing(gh, "GET", "/pulls?state=open", TRANSIENT)
    assert _advance(gh) == []
    assert mb.BATCH_BRANCH in gh.refs and _open_pull(gh)["number"] == 900
    assert gh.calls == []


def test_a_transient_error_on_an_open_batch_keeps_it_counts_it_and_tries_again():
    gh, _ = _open_batch()
    _failing(gh, "GET", "/check-runs", TRANSIENT)
    assert _advance(gh) == []
    assert "close-pr" not in gh.kinds() and mb.BATCH_BRANCH in gh.refs
    assert [c[0] for c in gh.calls] == ["update-pr", "dispatch"], "the keep is counted before the kick"
    assert mb.parse_manifest(_open_pull(gh)["body"]).kept == 1


def test_a_transient_error_after_the_decision_returns_it():
    gh, _ = _open_batch(license_at=NOW - mq.STALE_PENDING - timedelta(minutes=1))
    gh.statuses = {}
    gh.refuse = {("POST", "/dispatches"): "gh: Server Error (HTTP 502)"}  # the licence dispatch, then the kick
    decisions = _advance(gh)
    assert decisions and decisions[0][1].reason.startswith("license:")
    assert "close-pr" not in gh.kinds() and mb.parse_manifest(_open_pull(gh)["body"]).license_dispatches == 1


def test_a_transient_error_while_planning_with_no_batch_lets_the_one_at_a_time_pass_run():
    gh = FakeBatchGh([_node(1), _node(2)], **_qualified(1, 2))
    original = gh.graphql

    def graphql(query, **v):
        if "files(first" in query:
            raise mq.GhError("gh api graphql failed: gh: HTTP 502")
        return original(query, **v)

    gh.graphql = graphql
    assert _advance(gh) is None
    assert gh.calls == []


def test_a_transient_error_in_a_build_keeps_what_was_built_and_holds_the_pass(monkeypatch):
    kicks = []
    monkeypatch.setattr(mb, "watch_kick", lambda gh, run_id, log: kicks.append(run_id))
    gh = FakeBatchGh([_node(1), _node(2)], refuse={("POST", "/dispatches"): "gh: Server Error (HTTP 503)"},
                     **_qualified(1, 2))
    assert _advance(gh) == []
    assert kicks == [], "nothing to count the keep on (the new PR's manifest was not read): no kick"
    assert _open_pull(gh)["number"] == 900, "the batch PR stays; the next pass re-dispatches its licence"
    (claim,) = [c for c in gh.calls if c[0] == "claim"]
    assert ("delete-branch", claim[1]) in gh.calls, "the claim is released so the next pass may build"


def test_abandon_never_deletes_queue_batch_without_reading_its_prs():
    gh, _ = _open_batch()
    _failing(gh, "GET", "/pulls?state=open", "gh: Bad credentials (HTTP 401)")
    assert _advance(gh) is None
    assert mb.BATCH_BRANCH in gh.refs and "delete-branch" not in gh.kinds()


def test_abandon_leaves_queue_batch_alone_while_someone_elses_pr_is_open_from_it():
    gh = FakeBatchGh(refs={mb.BATCH_BRANCH: OLD_CAND})
    gh.pulls = [{"number": 77, "state": "open", "user": {"login": "rmusser01", "type": "User"},
                 "base": {"ref": "dev"}, "head": {"ref": mb.BATCH_BRANCH, "sha": OLD_CAND, "repo": {"full_name": mq.REPO}}}]
    mb._abandon(gh, lambda m: None)
    assert mb.BATCH_BRANCH in gh.refs


@pytest.mark.parametrize("breakage", ["merge-answer-without-sha", "output-file-unwritable"])
def test_errors_other_than_githubs_also_fall_back(breakage, monkeypatch, tmp_path):
    """M2: an answer the queue cannot read (KeyError) or a local failure (OSError) abandons the batch and
    lets the one-at-a-time pass run, like a GitHub error."""
    if breakage == "merge-answer-without-sha":
        gh = FakeBatchGh([_node(1), _node(2)], **_qualified(1, 2))
        original = gh.rest

        def rest(method, path, fields=None):
            if method == "POST" and path.endswith("/merges"):
                original(method, path, fields)
                return {"commit": "no sha key"}
            return original(method, path, fields)

        gh.rest = rest
        assert _advance(gh) is None
        assert not [p for p in gh.pulls if p["state"] == "open"]
    else:
        monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path))  # a directory: open() raises
        gh, _ = _open_batch()
        assert _advance(gh, lander=True) is None
        assert ("close-pr", 900) in gh.calls


def test_a_persistent_error_is_a_workflow_warning_and_a_summary_line(monkeypatch, tmp_path):
    """M3: only logged, a batch path that keeps failing would go unnoticed."""
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    gh = FakeBatchGh([_node(1), _node(2)], refuse={("POST", "/merges"): "gh: odd\n::set-output x (HTTP 400)"},
                     **_qualified(1, 2))
    lines = []
    assert mb.advance(gh, _prs(gh), "on", "on", now=lambda: NOW, sleep=lambda s: None, log=lines.append,
                      max_size=4, lander=False, run_id="1-1") is None
    (warning,) = [line for line in lines if line.startswith("::warning")]
    assert "\n" not in warning and "%0A::set-output" in warning, "the error text cannot start a second command"
    assert summary.read_text().startswith("**Merge queue batch:** the batch path failed (GhError")


def test_a_transient_error_is_not_a_warning(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    gh, _ = _open_batch()
    _failing(gh, "GET", "/check-runs", TRANSIENT)
    lines = []
    mb.advance(gh, _prs(gh), "on", "on", now=lambda: NOW, sleep=lambda s: None, log=lines.append, max_size=4,
               lander=False, run_id="1-1")
    assert not [line for line in lines if line.startswith("::warning")]
    assert not (tmp_path / "summary.md").exists()


def test_verify_landing_reads_members_and_dev_again_after_the_tree_check(monkeypatch):
    """M4: the clone takes a while; a push or a merge meanwhile is caught before the write."""
    gh, _ = _landing()

    def slow_check(manifest, merges):
        gh.nodes[2] = _node(2, head="e" * 40)  # the author pushed while the clone ran
        return [], []

    monkeypatch.setattr(mb, "tree_problems", slow_check)
    app = FakeBatchGh()
    assert mb.land(gh, app, OLD_CAND, NOW, lambda m: None) is False
    assert app.calls == []
    assert "#2 has a new head" in mb.verify_landing(gh, OLD_CAND, NOW).state


@pytest.mark.parametrize(("change", "problem"), [
    ({"automatic_copilot_code_review_enabled": True}, "parameters the queue does not judge: automatic_copilot"),
    ({"required_review_thread_resolution": True}, "resolved review threads"),
    ({"required_reviewers": [{"reviewer": {"id": 1, "type": "Team"}}]}, "required reviewers"),
    ({"allowed_merge_methods": ["squash"]}, "does not allow merge commits"),
])
def test_verify_landing_refuses_pr_rule_parameters_an_indirect_merge_would_skip_unjudged(change, problem):
    """M9: a batched PR skips dev's PR rule. The queue lands only while that rule holds nothing it has not
    weighed (ADR-111), just as it refuses a required context it does not judge."""
    gh, _ = _landing()
    gh.pr_rule = {**DEV_PR_RULE, **change}
    state = mb.verify_landing(gh, OLD_CAND, NOW).state
    assert any(problem in line for line in state), state


def test_devs_pr_rule_as_it_stands_today_passes():
    assert mb.pr_rule_problems([{"type": "pull_request", "parameters": DEV_PR_RULE}]) == []
    assert not mb.verify_landing(*_landing()[:1], OLD_CAND, NOW)


def test_run_does_not_settle_a_front_the_batch_pass_settled(monkeypatch):
    """M5: a front still UNKNOWN after the batch pass's rereads is not reread for another two minutes."""
    settles = []
    monkeypatch.setattr(mq, "settle_unknown", lambda gh, pr, sleep: settles.append(pr.number) or pr)

    def advance(gh, prs, mode, batch, **kw):
        kw["settled"].add(mq.line_of(prs)[0].number)
        return None

    monkeypatch.setattr(mb, "advance", advance)
    gh = qa.FakeGh([qa._node(1, state="UNKNOWN")], checks={qa.OLD: _checks_for(qa.OLD)},
                   statuses={qa.OLD: _licence()})
    decisions = mq.run(gh, "on", now=lambda: qa.NOW, sleep=lambda s: None, log=lambda m: None, batch_mode="on")
    assert settles == [] and decisions[0][1].kind == "wait"
    mq.run(gh, "on", now=lambda: qa.NOW, sleep=lambda s: None, log=lambda m: None, batch_mode=None)
    assert settles == [1], "with batching off the one-at-a-time pass settles it, as before"


def test_with_batching_off_main_makes_no_batch_call_and_skips_the_watch(monkeypatch):
    """M12: a watch value left in WAIT_RUN by a kick dispatched while batching was on is ignored once it is
    off: no wait, no batch read, and the same pass as with the variable unset."""
    outcomes = []
    real_run = mq.run
    for batch in (None, "off"):
        gh = qa.FakeGh([qa._node(1, state="BLOCKED")], checks={qa.OLD: _checks_for(qa.OLD)},
                       statuses={qa.OLD: _licence()})
        slept = []
        monkeypatch.setattr(mq, "Gh", lambda gh=gh: gh)
        monkeypatch.setattr(mq, "_configure_server_ci_gate", lambda gh: None)
        monkeypatch.setattr(mq.time, "sleep", slept.append)
        monkeypatch.setattr(mq, "run", lambda gh_, mode, slept=slept, **kw: real_run(
            gh_, mode, now=lambda: qa.NOW, sleep=slept.append, log=lambda m: None, **kw))
        monkeypatch.setattr(mb, "watch_from_env", lambda *a: pytest.fail("watched with batching off"))
        monkeypatch.setenv("MERGE_QUEUE", "on")
        monkeypatch.setenv("WAIT_RUN", "watch-9")
        if batch is None:
            monkeypatch.delenv("MERGE_QUEUE_BATCH", raising=False)
        else:
            monkeypatch.setenv("MERGE_QUEUE_BATCH", batch)
        assert mq.main() == 0
        outcomes.append((gh.calls, gh.reads, slept))
    assert outcomes[0] == outcomes[1]
    assert outcomes[1][2] == [], "no wait at all"


# --- third review: bounded keeps, landed PRs, rules at plan time, fresh reviews, slow hand-overs (TASK-15790) --


def test_a_transient_error_that_never_clears_ends_in_solo_and_never_in_an_endless_chain_of_kicks():
    """I-new: every queue run of 2026-11-30 died on a 502 that never cleared. Each kept pass counts the
    keep in the manifest before its kick; the keep that would reach KEEP_CAP sends the members solo, and
    after that nothing is batched or kicked again."""
    gh, _ = _open_batch()
    _failing(gh, "GET", "/check-runs", TRANSIENT)
    results = [_advance(gh) for _ in range(3 * mb.KEEP_CAP)]
    kicks = [c for c in gh.calls if c[0] == "dispatch"]
    assert len(kicks) == mb.KEEP_CAP - 1
    assert results[:mb.KEEP_CAP - 1] == [[]] * (mb.KEEP_CAP - 1), "the kept passes hold the one-at-a-time pass"
    assert results[mb.KEEP_CAP - 1:] == [None] * (2 * mb.KEEP_CAP + 1), "then it runs on every pass"
    assert ("close-pr", 900) in gh.calls and not [p for p in gh.pulls if p["state"] == "open"]
    solo = [c for c in gh.calls if c[0] == "comment" and c[1] in (1, 2)]
    assert len(solo) == 2 and all(f"GitHub errors kept the batch {mb.KEEP_CAP} times" in c[2] for c in solo)
    assert "open-pr" not in gh.kinds(), "solo members are not batched again"


def test_a_keep_that_cannot_be_counted_wakes_nothing():
    gh, _ = _open_batch()
    _failing(gh, "GET", "/check-runs", TRANSIENT)
    gh.refuse = {("PATCH", "/pulls/900"): "gh: Server Error (HTTP 502)"}
    assert _advance(gh) == []
    assert gh.calls == [] and mb.parse_manifest(_open_pull(gh)["body"]).kept == 0


@pytest.mark.parametrize("change", [{"automatic_copilot_code_review_enabled": True},
                                    {"required_review_thread_resolution": True}])
def test_planning_pauses_batching_while_devs_rules_would_refuse_the_landing(change, monkeypatch, tmp_path):
    """m2: the landing checks refuse such a rule, so a batch built under it would only waste its CI cycle.
    Planning reads the rules once it has members and lets the one-at-a-time pass run instead."""
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    gh = FakeBatchGh([_node(1), _node(2)], pr_rule={**DEV_PR_RULE, **change}, **_qualified(1, 2))
    lines = []
    assert mb.advance(gh, _prs(gh), "on", "on", now=lambda: NOW, sleep=lambda s: None, log=lines.append,
                      max_size=4, lander=False, run_id="1-1") is None
    assert gh.calls == []
    assert any(line.startswith("::warning title=Merge queue batch::batching paused") for line in lines)


def test_planning_also_pauses_for_a_required_context_the_queue_does_not_judge():
    gh = FakeBatchGh([_node(1), _node(2)], rules=[*mq.ALL_CONTEXTS, "new-gate"], **_qualified(1, 2))
    assert _advance(gh) is None and gh.calls == []


def test_an_unknown_pr_rule_parameter_that_is_off_is_no_problem():
    """m2: GitHub adds parameters over time, mostly off by default. Only one that asks something counts."""
    rule = {**DEV_PR_RULE, "automatic_copilot_code_review_enabled": False, "required_merge_queue": None,
            "new_list": []}
    assert mb.pr_rule_problems([{"type": "pull_request", "parameters": rule}]) == []
    gh = FakeBatchGh([_node(1), _node(2)], pr_rule=rule, **_qualified(1, 2))
    assert _advance(gh)[0][1].reason.startswith("built:")


@pytest.mark.parametrize(("meta", "problem"), [
    ({"review": "CHANGES_REQUESTED"}, "review decision is CHANGES_REQUESTED"),
    ({"labels": ["ci:full"]}, "has the ci:full label"),
    ({"base": "main"}, "its base is main"),
])
def test_a_review_label_or_base_change_during_the_clone_stops_the_landing(meta, problem, monkeypatch):
    """m3: the re-read after the tree check covers everything cheap_reason reads, not only heads."""
    gh, _ = _landing()

    def slow_check(manifest, merges):
        gh.meta[2] = meta  # changed while the clone ran
        return [], []

    monkeypatch.setattr(mb, "tree_problems", slow_check)
    app = FakeBatchGh()
    assert mb.land(gh, app, OLD_CAND, NOW, lambda m: None) is False
    assert app.calls == []
    assert any(problem in line for line in mb.verify_landing(gh, OLD_CAND, NOW).state)


@pytest.mark.parametrize(("minutes", "warned"), [(59, False), (61, True)])
def test_a_hand_over_still_waiting_after_an_hour_is_a_warning(minutes, warned):
    """m4: queue-land waiting that long points at a reviewer or wait timer on the merge-queue environment.
    The batch still waits for it."""
    gh, _ = _open_batch(land_at=NOW - timedelta(minutes=minutes), land_attempts=1, land_run=4242)
    gh.run_status = {4242: ["queued"]}
    lines = []
    assert mb.advance(gh, _prs(gh), "on", "on", now=lambda: NOW, sleep=lambda s: None, log=lines.append,
                      max_size=4, lander=True, run_id="1-1")
    warnings = [line for line in lines if line.startswith("::warning")]
    assert bool(warnings) is warned
    if warned:
        assert "run 4242 has waited 61 minutes" in warnings[0] and "merge-queue environment" in warnings[0]
    assert {c[2]["inputs[wait_run]"] for c in gh.calls if c[0] == "dispatch"} == {"watch-4242"}


def test_batch_planning_prioritizes_queue_priority_labeled_prs_ahead_of_older_fifo():
    gh = FakeBatchGh(
        [
            _node(1),
            _node(2),
            _node(3, labels=(mq.PRIORITY_LABEL,)),
            _node(4, labels=(mq.PRIORITY_LABEL, "Watchlists")),
        ],
        **_qualified(1, 2, 3, 4),
    )
    decisions = _advance(gh, max_size=2)
    assert [(n, a.kind) for n, a in decisions] == [(3, "batch")]
    assert decisions[0][1].reason == "built: #3, #4"
    manifest = mb.parse_manifest(_open_pull(gh)["body"])
    assert [m.number for m in manifest.members] == [3, 4]
