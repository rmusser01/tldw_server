"""The frontend license gate's batch mode (TASK-15790; spec section 6).

A batch PR is opened by the queue's token, so its own author says nothing. Every member is judged
instead, on exactly the paths its merge brought into the candidate, with its own author. Anything that
does not resolve cleanly fails closed.
"""

from __future__ import annotations

import json

import pytest
from Helper_Scripts.ci import license_gate_batch as lgb

pytestmark = pytest.mark.unit

REPO = "rmusser01/tldw_server"
DEV = "d" * 40
CAND = "c" * 40
MID = "b" * 40
H1, H2 = "1" * 40, "2" * 40


def _pull(number, head_sha, *, ref="feat/x", user="rmusser01", state="open", base="dev", repo=REPO):
    return {"number": number, "state": state, "user": {"login": user}, "base": {"ref": base},
            "head": {"ref": ref, "sha": head_sha, "repo": {"full_name": repo}}}


class Api:
    """GET-only fake: the batch PR #900 at CAND = DEV + merge(#1 at H1) + merge(#2 at H2)."""

    def __init__(self, **overrides):
        self.data = {
            f"repos/{REPO}/pulls/900": _pull(900, CAND, ref="queue/batch", user="github-actions[bot]"),
            f"repos/{REPO}/git/ref/heads/dev": {"object": {"sha": DEV}},
            f"repos/{REPO}/git/commits/{CAND}": {"parents": [{"sha": MID}, {"sha": H2}]},
            f"repos/{REPO}/git/commits/{MID}": {"parents": [{"sha": DEV}, {"sha": H1}]},
            f"repos/{REPO}/commits/{H1}/pulls": [_pull(1, H1, user="rmusser01")],
            f"repos/{REPO}/commits/{H2}/pulls": [_pull(2, H2, user="contributor"),
                                                 _pull(900, CAND, ref="queue/batch", user="github-actions[bot]")],
        }
        self.data.update(overrides)
        self.paths = []

    def __call__(self, path):
        self.paths.append(path)
        return json.loads(json.dumps(self.data[path]))


def _resolve(api=None, pr="900", head=CAND):
    return lgb.resolve(api or Api(), REPO, pr, head)


def test_resolve_finds_each_member_in_merge_order_with_its_own_author():
    candidate, members = _resolve()
    assert candidate == CAND
    assert [(m.number, m.author, m.merge, m.first_parent, m.head) for m in members] == [
        (1, "rmusser01", MID, DEV, H1), (2, "contributor", CAND, MID, H2)]


@pytest.mark.parametrize(("pr", "head", "overrides", "message"), [
    ("9x", CAND, {}, "not a pull request number"),
    ("900", "not-a-sha", {}, "not a commit SHA"),
    ("900", CAND, {f"repos/{REPO}/pulls/900": _pull(901, CAND, ref="queue/batch", user="github-actions[bot]")},
     "different pull request"),
    ("900", CAND, {f"repos/{REPO}/pulls/900": _pull(900, CAND, ref="queue/batch", user="rmusser01")},
     "not the merge queue's open batch PR"),
    ("900", CAND, {f"repos/{REPO}/pulls/900": _pull(900, CAND, ref="feat/y", user="github-actions[bot]")},
     "not the merge queue's open batch PR"),
    ("900", CAND, {f"repos/{REPO}/pulls/900": _pull(900, CAND, ref="queue/batch", user="github-actions[bot]",
                                                    repo="fork/tldw_server")},
     "not the merge queue's open batch PR"),
    ("900", CAND, {f"repos/{REPO}/pulls/900": _pull(900, CAND, ref="queue/batch", user="github-actions[bot]",
                                                    state="closed")},
     "not the merge queue's open batch PR"),
    ("900", "e" * 40, {}, "not the candidate the queue asked about"),
    ("900", CAND, {f"repos/{REPO}/git/commits/{MID}": {"parents": [{"sha": DEV}]}}, "not a two-parent merge"),
    ("900", CAND, {f"repos/{REPO}/commits/{H1}/pulls": []}, "exactly one open PR"),
    ("900", CAND, {f"repos/{REPO}/commits/{H1}/pulls": [_pull(1, H1), _pull(3, H1)]}, "exactly one open PR"),
    ("900", CAND, {f"repos/{REPO}/commits/{H1}/pulls": [_pull(1, H1, repo="fork/x")]}, "exactly one open PR"),
    ("900", CAND, {f"repos/{REPO}/commits/{H1}/pulls": [_pull(1, H1, user="-bad")]}, "well-formed login"),
], ids=["pr-not-numeric", "head-not-sha", "other-pr", "not-the-bot", "not-queue-batch", "fork", "closed",
        "head-moved", "not-a-merge", "no-member-pr", "two-member-prs", "member-from-fork", "bad-login"])
def test_resolve_fails_closed(pr, head, overrides, message):
    with pytest.raises(lgb.BatchLicenseError, match=message):
        _resolve(Api(**overrides), pr=pr, head=head)


def test_a_chain_that_never_reaches_dev_fails_closed():
    loop = {f"repos/{REPO}/git/commits/{CAND}": {"parents": [{"sha": CAND}, {"sha": H2}]}}
    with pytest.raises(lgb.BatchLicenseError, match="does not reach dev"):
        _resolve(Api(**loop))


def test_a_rejected_input_is_never_sent_to_the_api():
    api = Api()
    with pytest.raises(lgb.BatchLicenseError):
        _resolve(api, pr="900; rm -rf /")
    assert api.paths == []


def _members():
    return _resolve()[1]


def test_judge_allows_the_owner_without_reading_paths_and_checks_everyone_else():
    read = []

    def paths_of(member):
        read.append(member.number)
        return ["src/backend.py"]

    assert lgb.judge(_members(), "rmusser01", paths_of) == []
    assert read == [2], "the owner's member is allowed without a diff, as the audit job does"


def test_judge_blocks_a_non_owner_members_protected_paths_and_names_the_member():
    blocked = lgb.judge(_members(), "rmusser01", lambda m: ["apps/tldw-frontend/x.ts", "src/ok.py"])
    assert blocked == ["#2 contributor: 'apps/tldw-frontend/x.ts'"]


def test_an_owner_member_never_covers_another_members_protected_paths():
    """The member split is the point: the audit job would have judged the whole candidate by one author."""
    def paths_of(member):
        return ["apps/tldw-frontend/owner.ts"] if member.number == 1 else ["LICENSE"]

    assert lgb.judge(_members(), "rmusser01", paths_of) == ["#2 contributor: 'LICENSE'"]


def test_the_batch_script_is_itself_protected_policy_code():
    from Helper_Scripts.ci import check_frontend_license_gate as policy

    assert "Helper_Scripts/ci/license_gate_batch.py" in policy.PROTECTED_EXACT


def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("STATUS_REPOSITORY", REPO)
    monkeypatch.setenv("REPOSITORY_OWNER", "rmusser01")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_ENV", str(tmp_path / "env"))
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out"))


def test_resolve_step_writes_only_validated_values(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    monkeypatch.setenv("PR_INPUT", "900")
    monkeypatch.setenv("HEAD_INPUT", CAND)
    monkeypatch.setattr(lgb, "_gh_api", Api())
    assert lgb.main(["resolve"]) == 0
    lines = (tmp_path / "env").read_text().splitlines()
    members_file = str(tmp_path / "license-gate-batch-members.json")
    assert lines == [f"HEAD_SHA={CAND}", "STATUS_CONTEXT=frontend-license-policy/trusted/dev",
                     f"BATCH_MEMBERS_FILE={members_file}"]
    assert [m["number"] for m in json.loads(open(members_file).read())] == [1, 2]


def test_a_failed_resolve_writes_nothing(monkeypatch, tmp_path):
    _env(monkeypatch, tmp_path)
    monkeypatch.setenv("PR_INPUT", "900")
    monkeypatch.setenv("HEAD_INPUT", "e" * 40)
    monkeypatch.setattr(lgb, "_gh_api", Api())
    assert lgb.main(["resolve"]) == 1
    assert not (tmp_path / "env").exists()


def _evaluate(monkeypatch, tmp_path, *, tip=CAND, paths=None, evil=(), unreachable=False):
    """Run the evaluate step with git replaced: `evil` merges have a tree their parents do not give."""
    _env(monkeypatch, tmp_path)
    members = tmp_path / "license-gate-batch-members.json"
    members.write_text(json.dumps([m.__dict__ for m in _members()]))
    monkeypatch.setenv("BATCH_MEMBERS_FILE", str(members))
    monkeypatch.setenv("HEAD_SHA", CAND)
    parents = {MID: (DEV, H1), CAND: (MID, H2)}
    calls = []

    def git(args, timeout=None):
        calls.append(args)
        if args[0] == "clone":
            if unreachable:
                raise lgb.batch_trees.TreeCheckError("git clone failed (128): Could not resolve host", 128)
            return ""
        command = args[2:]
        if command[0] == "rev-parse" and command[1].startswith("refs/heads/"):
            return tip + "\n"
        if command[0] == "rev-parse" and command[1].endswith("^@"):
            merge = command[1][:-2]
            return "\n".join(parents[merge]) + "\n"
        if command[0] == "rev-parse" and command[1].endswith("^{tree}"):
            merge = command[1][: -len("^{tree}")]
            return ("e" * 34 if merge in evil else "f" * 34) + merge[:6] + "\n"
        if command[0] == "merge-tree":
            first, second = command[2], command[3]
            merge = next(m for m, ps in parents.items() if ps == (first, second))
            return "f" * 34 + merge[:6] + "\n"
        if command[:2] == ["--no-pager", "diff"]:
            merge = command[-2]
            return "\0".join((paths or {}).get(merge, ["src/ok.py"])) + "\0"
        raise AssertionError(args)

    monkeypatch.setattr(lgb, "_git", git)
    code = lgb.main(["evaluate"])
    return code, (tmp_path / "out").read_text(), calls


def test_evaluate_clones_blobless_re_merges_every_member_and_diffs_only_non_owners(monkeypatch, tmp_path):
    code, out, calls = _evaluate(monkeypatch, tmp_path)
    assert (code, out) == (0, "verdict=success\n")
    clone = calls[0]
    assert clone[:8] == ["clone", "--quiet", "--bare", "--filter=blob:none", "--single-branch", "--no-tags",
                         "--branch", "queue/batch"]
    assert clone[8] == f"https://github.com/{REPO}.git"
    merged = [c[-2:] for c in calls if "merge-tree" in c]
    assert merged == [[DEV, H1], [MID, H2]], "every member is re-merged, the owner's too"
    diffs = [c for c in calls if "diff" in c]
    assert [(c[-3], c[-2]) for c in diffs] == [(MID, CAND)], "only the non-owner member's paths are judged"


def test_evaluate_fails_a_non_owner_members_protected_change(monkeypatch, tmp_path):
    code, out, _ = _evaluate(monkeypatch, tmp_path, paths={CAND: ["apps/packages/ui/x.tsx"]})
    assert (code, out) == (1, "verdict=failure\n")


def test_evaluate_fails_when_the_branch_moved_while_it_was_judged(monkeypatch, tmp_path):
    code, out, _ = _evaluate(monkeypatch, tmp_path, tip="e" * 40)
    assert (code, out) == (1, "verdict=failure\n")


@pytest.mark.parametrize("evil", [MID, CAND], ids=["owner-members-merge", "contributors-merge"])
def test_a_hand_made_merge_that_carries_extra_changes_fails_closed(monkeypatch, tmp_path, evil):
    """An owner-authored member is never diffed, so only the re-merge stops a merge with the owner's head as
    its second parent from carrying someone else's protected change (review I4)."""
    code, out, calls = _evaluate(monkeypatch, tmp_path, evil=(evil,))
    assert (code, out) == (1, "verdict=failure\n")
    assert not [c for c in calls if "diff" in c], "nothing is judged on a candidate that is not what it claims"


def test_a_candidate_git_could_not_check_publishes_nothing(monkeypatch, tmp_path):
    """N4b: a clone that hit the network says nothing about the candidate. The verdict is `unchecked`, which
    the publish step skips: the status stays pending and goes stale, and the queue dispatches again."""
    code, out, calls = _evaluate(monkeypatch, tmp_path, unreachable=True)
    assert (code, out) == (1, "verdict=unchecked\n")
    assert [c[0] for c in calls] == ["clone"]
