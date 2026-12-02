"""Table tests for the batch queue's pure rules (TASK-15790; spec sections 4 and 5)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from Helper_Scripts.ci import merge_queue as mq
from Helper_Scripts.ci import merge_queue_batch as mb

pytestmark = pytest.mark.unit

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
DEV = "d" * 40
CAND = "c" * 40
# Whatever the queue judges (seven gates today, one aggregate after TASK-15788): the first gate and the license.
BACKEND = next(c.name for c in mq.CONTEXTS if c.kind == "check")
LICENSE = mq.LICENSE.name


def _sha(n: int) -> str:
    return f"{n:040x}"


def _pr(number: int, state: str = "BEHIND", head: str | None = None, armed: bool = True) -> mq.PrState:
    return mq.PrState(
        number=number, node_id=f"PR_{number}", head_sha=head or _sha(number), head_ref=f"feat/{number}",
        same_repo=True, armed_at=NOW - timedelta(hours=1) if armed else None, is_draft=False,
        merge_state=state, head_committed_at=NOW - timedelta(hours=2),
    )


def _info(number: int, **kw) -> mb.Info:
    pr_kw = {k: kw.pop(k) for k in ("state", "head") if k in kw}
    base = {"title": f"PR {number}", "files": ("src/a.py",), "own_green": True}
    base.update(kw)
    return mb.Info(_pr(number, **pr_kw), **base)


def _manifest(**kw) -> mb.Manifest:
    base = {
        "base": DEV, "candidate": CAND, "members": (mb.Member(1, _sha(1), "feat/1"), mb.Member(2, _sha(2), "feat/2")),
        "built_at": NOW - timedelta(minutes=5), "license_at": NOW - timedelta(minutes=5), "rebuilds": 0,
    }
    base.update(kw)
    return mb.Manifest(**base)


def _run(context: str, conclusion: str = "success", status: str = "completed", minutes_ago: int = 1) -> mq.CheckRun:
    done = NOW - timedelta(minutes=minutes_ago) if status == "completed" else None
    return mq.CheckRun(context, status, conclusion if status == "completed" else None, done, f"https://run/{context}")


def _green(without: tuple[str, ...] = ()) -> tuple[mq.CheckRun, ...]:
    return tuple(_run(name) for name in mq.ALL_CONTEXTS if name not in without)


def _line(*numbers: int) -> dict[int, mq.PrState]:
    return {n: _pr(n) for n in numbers}


def _decide(manifest=None, *, pr_head=CAND, batch_tip=CAND, dev_tip=DEV, line=None, checks=(), live_run=None,
            land_live=False):
    return mb.decide_batch(
        _manifest() if manifest is None else manifest, pr_head=pr_head, batch_tip=batch_tip, dev_tip=dev_tip,
        line=_line(1, 2) if line is None else line, checks=checks, live_run=live_run, now=NOW, land_live=land_live,
    )


# --- modes ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("value", "mode"), [
    (None, ""), ("", ""), ("off", ""), ("OFF", ""), ("dry", "dry"), (" On ", "on"), ("yes", ""), ("true", ""),
])
def test_batch_mode_is_off_unless_dry_or_on(value, mode):
    assert mb.batch_mode(value) == mode


@pytest.mark.parametrize(("value", "size"), [
    (None, 4), ("", 4), ("x", 4), ("-3", 4), ("1", 2), ("2", 2), ("3", 3), ("6", 6), ("60", 6), ("³", 4),
])
def test_batch_max_is_clamped_and_defaults_to_four(value, size):
    assert mb.batch_max(value) == size


# --- the manifest -----------------------------------------------------------------------------------


def test_manifest_round_trips_through_the_batch_pr_body():
    manifest = _manifest(rebuilds=1, license_dispatches=2, land_at=NOW, land_attempts=1, land_run=123456, holds=2,
                         kept=1)
    parsed = mb.parse_manifest(mb.batch_body(manifest))
    assert parsed == manifest


@pytest.mark.parametrize("mutate", [
    lambda body: body.replace(mb.MANIFEST_START, "<!-- other"),
    lambda body: body.replace(CAND, "not-a-sha"),
    lambda body: body.replace('"number": 2', '"number": 1'),
    lambda body: body.replace('"v": 1', '"v": 2'),
    lambda body: body.replace(mb.MANIFEST_END, ""),
    lambda body: body.replace('"built_at": "', '"built_at": "x'),
    lambda body: body[: body.index(mb.MANIFEST_START)] + mb.MANIFEST_START + "\n{not json}\n-->",
    lambda body: body.replace('"land_run": null', '"land_run": -4'),
    lambda body: body.replace('"land_run": null', '"land_run": "x"'),
], ids=["no-block", "bad-sha", "duplicate-member", "unknown-version", "unterminated", "bad-time", "not-json",
        "negative-run", "non-numeric-run"])
def test_a_malformed_manifest_reads_as_none(mutate):
    assert mb.parse_manifest(mutate(mb.batch_body(_manifest()))) is None


def test_a_one_member_manifest_is_not_a_batch():
    one = _manifest(members=(mb.Member(1, _sha(1)),))
    assert mb.parse_manifest(mb.batch_body(one)) is None


def test_the_body_names_every_member_and_the_title_lists_them():
    manifest = _manifest()
    assert mb.batch_title(manifest) == "[merge-queue batch] #1 #2"
    body = mb.batch_body(manifest)
    assert "- #1 at `0000000000`" in body and "never push to, rebase, merge or mark it ready" in body


# --- planning ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("info", "reason"), [
    (_info(1), None),
    (_info(1, state="DIRTY"), "conflicts with dev"),
    (_info(1, files=None), "changes more than 100 files, too many to inspect"),
    (_info(1, files=("src/a.py", ".github/workflows/ci.yml")), "changes a workflow file"),
    (_info(1, labels=frozenset({"ci:full"})), "has the ci:full label"),
    (_info(1, labels=frozenset({"run-e2e", "docs"})), "has the run-e2e label"),
    (_info(1, labels=frozenset({"docs"})), None),
    (_info(1, solo_marked=True), "a batch it was in went red on this head"),
    (_info(1, own_green=False), "its own required checks are not all green on this head"),
    # An indirect merge skips the PR rule's parameters, the extra approval for unattributed changes too.
    (_info(1, review="REVIEW_REQUIRED"), "its review decision is REVIEW_REQUIRED"),
    (_info(1, review="CHANGES_REQUESTED"), "its review decision is CHANGES_REQUESTED"),
    (_info(1, review="APPROVED"), None),
    (_info(1, base_ref="main"), "its base is main, not dev"),
], ids=["batchable", "dirty", "too-many-files", "workflow-file", "ci-full", "run-e2e", "other-label",
        "solo-marked", "not-green", "review-required", "changes-requested", "approved", "base-main"])
def test_why_not_batchable_table(info, reason):
    found = mb.why_not_batchable(info)
    assert (found is None) if reason is None else found.startswith(reason), found


def _plan(infos, size=4):
    members, skipped = mb.plan_batch(infos, size)
    return [m.number for m in members], skipped


def test_plan_takes_the_front_and_the_next_batchable_prs_in_line_order():
    assert _plan([_info(1), _info(2), _info(3)]) == ([1, 2, 3], [])


def test_plan_stops_at_the_maximum_size_without_reading_further():
    def infos():
        yield from (_info(1), _info(2))
        raise AssertionError("read past the maximum size")

    assert _plan(infos(), size=2) == ([1, 2], [])


def test_plan_skips_an_ineligible_pr_and_keeps_going():
    numbers, skipped = _plan([_info(1), _info(2, own_green=False), _info(3)])
    assert numbers == [1, 3]
    assert [n for n, _ in skipped] == [2]


@pytest.mark.parametrize("front", [
    _info(1, state="BLOCKED"), _info(1, state="CLEAN"), _info(1, state="UNKNOWN"), _info(1, own_green=False),
    _info(1, solo_marked=True), _info(1, files=(".github/workflows/x.yml",)),
], ids=["blocked", "clean", "unknown", "front-not-green", "front-solo", "front-workflows"])
def test_no_batch_when_the_front_is_not_a_behind_batchable_pr(front):
    """The one-at-a-time path keeps the front: a front already being tested or merged, or one that
    cannot be batched. Later PRs are not read."""
    def infos():
        yield front
        raise AssertionError("read past the front")

    numbers, skipped = _plan(infos())
    assert numbers == [] and [n for n, _ in skipped] == [1]


def test_no_batch_of_one():
    assert _plan([_info(1), _info(2, own_green=False)])[0] == []
    assert _plan([_info(1)])[0] == []
    assert _plan([])[0] == []


def test_plan_looks_no_further_than_scan_positions():
    infos = [_info(1)] + [_info(n, own_green=False) for n in range(2, mb.SCAN + 1)] + [_info(99)]
    assert _plan(infos)[0] == []


# --- deciding ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(("kwargs", "kind"), [
    ({"checks": _green()}, "land"),
    ({"manifest": None}, "abandon"),
    ({"pr_head": "e" * 40, "checks": _green()}, "rebuild"),
    ({"batch_tip": None, "checks": _green()}, "rebuild"),
    ({"dev_tip": "e" * 40, "checks": _green()}, "rebuild"),
    ({"line": _line(1), "checks": _green()}, "rebuild"),
    ({"line": {1: _pr(1), 2: _pr(2, head="e" * 40)}, "checks": _green()}, "rebuild"),
    ({"checks": _green((BACKEND,)) + (_run(BACKEND, "failure"),)}, "solo"),
    ({"checks": _green((LICENSE,)) + (_run(LICENSE, "failure"),)}, "solo"),
    ({"checks": _green((BACKEND,)) + (_run(BACKEND, status="in_progress"),), "live_run": 7}, "watch"),
    ({"checks": _green((BACKEND,))}, "watch"),
    ({"dev_tip": CAND, "batch_tip": None, "line": {}, "checks": ()}, "landed"),
], ids=["green-lands", "no-manifest-abandons", "pr-head-moved", "branch-gone", "dev-moved", "member-left",
        "member-pushed", "gate-red-goes-solo", "license-red-goes-solo", "running-watches", "young-missing-watches",
        "dev-at-candidate-landed"])
def test_decide_batch_table(kwargs, kind):
    kwargs = dict(kwargs)
    manifest = kwargs.pop("manifest", _manifest())
    if manifest is None:
        action = mb.decide_batch(None, pr_head=CAND, batch_tip=CAND, dev_tip=DEV, line=_line(1, 2), checks=(),
                                 live_run=None, now=NOW)
    else:
        action = _decide(manifest, **kwargs)
    assert action.kind == kind, action


def test_a_red_batch_links_every_failed_run_and_never_retries():
    action = _decide(checks=_green((BACKEND,)) + (_run(BACKEND, "failure"),))
    assert (action.kind, action.links) == ("solo", (f"https://run/{BACKEND}",))


def test_a_failure_goes_solo_even_while_other_contexts_still_run():
    still = tuple(_run(n, status="in_progress") for n in mq.ALL_CONTEXTS if n != BACKEND)
    assert _decide(checks=still + (_run(BACKEND, "failure"),)).kind == "solo"


def test_a_member_that_left_is_dropped_by_the_rebuild():
    action = _decide(line=_line(2), checks=_green())
    assert (action.kind, action.drop) == ("rebuild", (1,))


def test_watch_carries_the_live_run_to_wait_for():
    action = _decide(checks=_green((BACKEND,)) + (_run(BACKEND, status="queued"),), live_run=42)
    assert (action.kind, action.run_id) == ("watch", 42)


def test_a_missing_license_is_dispatched_again_only_once_its_last_dispatch_is_stale():
    fresh = _manifest(license_at=NOW - timedelta(minutes=5))
    stale = _manifest(license_at=NOW - mq.STALE_PENDING - timedelta(minutes=1))
    assert _decide(fresh, checks=_green((LICENSE,))).kind == "watch"
    assert _decide(stale, checks=_green((LICENSE,))).kind == "license"
    assert _decide(_manifest(license_at=None), checks=_green((LICENSE,))).kind == "license"


def test_required_runs_that_never_appear_rebuild_once_then_go_solo():
    old = NOW - mb.NO_RUN_GAP - timedelta(minutes=1)
    first = _decide(_manifest(built_at=old), checks=_green((BACKEND,)))
    assert (first.kind, first.slug) == ("rebuild", "no-run")
    assert _decide(_manifest(built_at=old, rebuilds=1), checks=_green((BACKEND,))).kind == "solo"
    # Still running elsewhere: not yet a missing run.
    running = _green((BACKEND, LICENSE)) + (_run(LICENSE, status="in_progress"),)
    assert _decide(_manifest(built_at=old), checks=running).kind == "watch"


def test_a_cancelled_required_run_is_no_run():
    cancelled = _green((BACKEND,)) + (_run(BACKEND, "cancelled"),)
    assert _decide(checks=cancelled).kind == "watch"
    old = _manifest(built_at=NOW - mb.NO_RUN_GAP - timedelta(minutes=1))
    assert _decide(old, checks=cancelled).kind == "rebuild"


def test_identity_checks_come_before_the_verdict():
    """A green verdict on a candidate the queue no longer owns, or for a moved dev, never lands."""
    red = _green((BACKEND,)) + (_run(BACKEND, "failure"),)
    assert _decide(dev_tip="e" * 40, checks=red).kind == "rebuild"
    assert _decide(pr_head="e" * 40, checks=_green()).kind == "rebuild"


def test_a_branch_name_cannot_close_the_manifest_block_early():
    tricky = _manifest(members=(mb.Member(1, _sha(1), "feat/a-->b"), mb.Member(2, _sha(2), "x>")))
    body = mb.batch_body(tricky)
    assert body.count(mb.MANIFEST_END) == 1
    assert mb.parse_manifest(body) == tricky


def test_a_title_cannot_plant_a_second_manifest():
    """The real manifest is the last block in the body; a title quoted above it is never read."""
    fake = mb.render_manifest(_manifest(candidate="e" * 40))
    members = (mb.Member(1, _sha(1), "feat/1", fake), mb.Member(2, _sha(2), "feat/2"))
    real = _manifest(members=members)
    assert mb.parse_manifest(mb.batch_body(real)).candidate == CAND



@pytest.mark.parametrize(("attempts", "live", "kind"), [
    (1, True, "watch"), (1, False, "land"), (mb.LAND_TRIES, True, "watch"), (mb.LAND_TRIES, False, "solo"),
], ids=["first-hand-over-live", "first-hand-over-done", "last-hand-over-live", "last-hand-over-done"])
def test_a_handed_over_candidate_waits_for_its_run_then_hands_over_again_then_goes_solo(attempts, live, kind):
    """dev has not moved (else it would rebuild or read as landed). However long queue-land waits for a
    runner, the batch waits while that run is live; only a finished run that did not land counts."""
    manifest = _manifest(land_at=NOW - timedelta(hours=2), land_attempts=attempts, land_run=555)
    action = _decide(manifest, checks=_green(), land_live=live)
    assert action.kind == kind
    if kind == "watch":
        assert action.run_id == 555, "the watch kick waits for the hand-over's own run"


def test_landed_comes_before_every_other_check():
    """Once dev is at the candidate the members have left the line and queue/batch may be gone: none of that
    is a reason to rebuild or close what has just landed."""
    action = _decide(dev_tip=CAND, batch_tip=None, pr_head="e" * 40, line={},
                     checks=_green((BACKEND,)) + (_run(BACKEND, "failure"),))
    assert action.kind == "landed"


def test_a_missing_license_goes_solo_once_the_dispatch_cap_is_reached():
    stale = NOW - mq.STALE_PENDING - timedelta(minutes=1)
    assert _decide(_manifest(license_at=stale, license_dispatches=1), checks=_green((LICENSE,))).kind == "license"
    capped = _decide(_manifest(license_at=stale, license_dispatches=mb.LICENSE_DISPATCH_CAP), checks=_green((LICENSE,)))
    assert (capped.kind, "2 dispatches" in capped.reason) == ("solo", True)
