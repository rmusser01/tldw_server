"""Table tests for the merge queue's pure rules (spec 4.1 and section 6)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from Helper_Scripts.ci import merge_queue as mq

pytestmark = pytest.mark.unit

NOW = datetime(2026, 10, 4, 12, 0, tzinfo=timezone.utc)
# The one gate context (the orchestrator's aggregate, TASK-15788) and the license status. The
# rules are per context, so these two exercise every row the seven gates used to.
GATE = "All required checks pass (v1)"
LICENSE = "frontend-license-policy/trusted/dev"


def _run(
    context: str = GATE,
    conclusion: str = "success",
    minutes_ago: int = 1,
    status: str = "completed",
    url: str = "u",
    started_ago: int | None = None,
) -> mq.CheckRun:
    done = NOW - timedelta(minutes=minutes_ago) if status == "completed" else None
    started = NOW - timedelta(minutes=started_ago) if started_ago is not None else None
    return mq.CheckRun(context, status, conclusion if status == "completed" else None, done, url, started_at=started)


def _green(minutes_ago: int = 1, without: tuple[str, ...] = ()) -> tuple[mq.CheckRun, ...]:
    """Every required context passed, except the ones named in `without`."""
    return tuple(_run(name, minutes_ago=minutes_ago) for name in mq.ALL_CONTEXTS if name not in without)


def _pr(**kw: object) -> mq.PrState:
    base = {
        "number": 1, "node_id": "PR_1", "head_sha": "a" * 40, "head_ref": "feat/x", "same_repo": True,
        "armed_at": NOW - timedelta(hours=1), "is_draft": False, "merge_state": "CLEAN",
        "head_committed_at": NOW - timedelta(hours=2), "checks": (),
    }
    base.update(kw)
    return mq.PrState(**base)


def test_the_required_contexts() -> None:
    """One gate check run, the orchestrator's aggregate, started by approving its held pull_request
    run; one license status dispatched on dev (spec 4.1, TASK-15788)."""
    assert [(c.name, c.workflow, c.kind) for c in mq.CONTEXTS] == [
        ("All required checks pass (v1)", "required-checks.yml", "check"),
        ("frontend-license-policy/trusted/dev", "frontend-license-gate.yml", "status"),
    ]
    assert {"required-checks.yml"} == mq.GATE_WORKFLOWS
    assert mq.CONTEXTS[0].name.startswith(mq.AGGREGATE_PREFIX) and mq.ORCHESTRATOR == "required-checks.yml"
    assert mq.LICENSE.name == "frontend-license-policy/trusted/dev"
    assert mq.REPO.count("/") == 1 and mq.BASE == "dev"


def test_line_is_armed_non_draft_same_repo_oldest_first() -> None:
    a = _pr(number=1, armed_at=NOW - timedelta(minutes=5))
    b = _pr(number=2, armed_at=NOW - timedelta(minutes=50))
    unarmed = _pr(number=3, armed_at=None)
    draft = _pr(number=4, is_draft=True)
    fork = _pr(number=5, same_repo=False)
    bot = _pr(number=6, human_author=False)
    assert [p.number for p in mq.line_of([a, b, unarmed, draft, fork, bot])] == [2, 1]


def test_rearmed_pr_rejoins_at_the_back() -> None:
    first = _pr(number=1, armed_at=NOW - timedelta(minutes=30))
    rearmed = _pr(number=2, armed_at=NOW - timedelta(minutes=1))  # was first before eviction
    assert [p.number for p in mq.line_of([rearmed, first])] == [1, 2]


def test_priority_label_sorts_ahead_of_fifo_and_preserves_tier_fifo() -> None:
    older_normal = _pr(number=1, armed_at=NOW - timedelta(hours=5))
    newer_normal = _pr(number=2, armed_at=NOW - timedelta(hours=1), labels=frozenset({"Watchlists"}))
    older_priority = _pr(number=3, armed_at=NOW - timedelta(minutes=20), labels=frozenset({mq.PRIORITY_LABEL}))
    newer_priority = _pr(
        number=4,
        armed_at=NOW - timedelta(minutes=5),
        labels=frozenset({"Watchlists", mq.PRIORITY_LABEL}),
    )
    unarmed_priority = _pr(number=5, armed_at=None, labels=frozenset({mq.PRIORITY_LABEL}))
    draft_priority = _pr(number=6, is_draft=True, labels=frozenset({mq.PRIORITY_LABEL}))
    fork_priority = _pr(number=7, same_repo=False, labels=frozenset({mq.PRIORITY_LABEL}))
    bot_priority = _pr(number=8, human_author=False, labels=frozenset({mq.PRIORITY_LABEL}))
    assert [
        p.number
        for p in mq.line_of([
            newer_normal,
            newer_priority,
            older_normal,
            older_priority,
            unarmed_priority,
            draft_priority,
            fork_priority,
            bot_priority,
        ])
    ] == [3, 4, 1, 2]


@pytest.mark.parametrize(
    ("runs", "state"),
    [
        ((), "missing"),
        ((_run(conclusion="cancelled"),), "missing"),
        ((_run(status="in_progress"),), "running"),
        ((_run(status="queued"), _run(conclusion="failure", minutes_ago=9)), "running"),
        ((_run(),), "passed"),
        # A context other than the aggregate (which must succeed) passes on neutral or skipped.
        ((_run(LICENSE, conclusion="neutral"),), "passed"),
        ((_run(LICENSE, conclusion="skipped"),), "passed"),
        ((_run(conclusion="failure"),), "failed"),
        ((_run(conclusion="timed_out"),), "failed"),
        ((_run(conclusion="failure", minutes_ago=9), _run(conclusion="cancelled", minutes_ago=2)), "failed"),
        ((_run(conclusion="failure", minutes_ago=9), _run(conclusion="failure", minutes_ago=2)), "failed twice"),
        ((_run(conclusion="failure", minutes_ago=9), _run(minutes_ago=2)), "passed"),
        ((_run(minutes_ago=9), _run(conclusion="failure", minutes_ago=2)), "failed"),
        ((_run(status="pending", started_ago=5),), "running"),
        ((_run(status="pending", started_ago=31),), "missing"),
        ((_run(conclusion="failure", minutes_ago=40), _run(status="pending", started_ago=31)), "failed"),
    ],
    ids=[
        "no-run", "only-cancelled", "live", "live-after-a-failure", "success", "neutral", "skipped",
        "one-failure", "timed-out", "failure-then-cancelled", "two-failures", "retry-that-passed",
        "failure-after-a-pass", "pending-status", "stale-pending-status", "stale-pending-after-a-failure",
    ],
)
def test_context_state_table(runs: list[mq.CheckRun], state: str) -> None:
    assert mq.context_state(list(runs), NOW) == state


@pytest.mark.parametrize(
    ("pr", "kind", "contexts"),
    [
        (_pr(merge_state="UNKNOWN"), "wait", ()),
        (_pr(merge_state="BEHIND"), "rebase", mq.ALL_CONTEXTS),
        (_pr(merge_state="DIRTY"), "evict", ()),
        # Spec 4.1, one row each.
        (_pr(merge_state="BLOCKED", checks=_green(without=(GATE,)) + (_run(GATE, status="in_progress"),)),
         "wait", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=_green(without=(GATE,)) + (
            _run(GATE, "failure", 30), _run(GATE, "failure", 2))), "evict", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=_green(without=(GATE,)) + (_run(GATE, "failure"),)), "retry", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=_green(without=(LICENSE,))), "start", (LICENSE,)),
        (_pr(merge_state="BLOCKED", checks=()), "start", mq.ALL_CONTEXTS),
        (_pr(merge_state="BLOCKED", checks=tuple(_run(n, "cancelled") for n in mq.ALL_CONTEXTS)),
         "start", mq.ALL_CONTEXTS),
        (_pr(merge_state="BLOCKED", checks=_green(without=(GATE,)), head_committed_at=NOW - timedelta(minutes=2)),
         "wait", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=_green(without=(GATE,)), head_committed_at=NOW + timedelta(minutes=5)),
         "start", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=_green(without=(GATE,)), head_committed_at=NOW + timedelta(seconds=30)),
         "wait", (GATE,)),
        # Section 6, the green rows.
        (_pr(merge_state="CLEAN", checks=_green(5)), "wait", ()),
        (_pr(merge_state="UNSTABLE", checks=_green(5)), "wait", ()),
        (_pr(merge_state="CLEAN", checks=_green(16)), "evict", ()),
        (_pr(merge_state="CLEAN", checks=_green(16, without=(GATE,)) + (_run(GATE, minutes_ago=14),)), "wait", ()),
        # dev does not require conversations to be resolved: BLOCKED with everything green is
        # the merge state lagging the checks, whatever the review threads say.
        (_pr(merge_state="BLOCKED", checks=_green()), "wait", ()),
        (_pr(merge_state="CLEAN", checks=_green(3) + (_run(GATE, "failure", 20),)), "wait", ()),
        (_pr(merge_state="DRAFT", checks=_green()), "wait", ()),
        # Combinations: the order of the 4.1 rows.
        (_pr(merge_state="BLOCKED", checks=(_run(GATE, "failure", 30), _run(GATE, "failure", 2),
                                            _run(LICENSE, "failure"))), "evict", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=(_run(GATE, "failure"),)), "retry", (GATE,)),
        (_pr(merge_state="BLOCKED", checks=(_run(GATE, status="queued"),)), "start", (LICENSE,)),
    ],
    ids=[
        "unknown-waits", "behind-rebases-and-starts-all", "dirty-evicts",
        "running-waits", "failed-twice-evicts", "failed-once-retries-only-that-context",
        "missing-dispatches-only-those-contexts", "no-run-at-all-dispatches-all",
        "only-cancelled-dispatches", "missing-on-a-young-head-waits", "future-dated-head-starts", "slightly-ahead-head-waits",
        "green-clean-waits", "green-unstable-waits", "stuck-green-evicts",
        "green-is-timed-from-the-last-context-to-finish",
        "green-blocked-waits-for-auto-merge", "retry-that-passed-waits", "green-other-merge-state-waits",
        "failed-twice-beats-failed-once", "failed-once-beats-missing", "missing-is-started-while-others-run",
    ],
)
def test_decide_front_table(pr: mq.PrState, kind: str, contexts: tuple[str, ...]) -> None:
    action = mq.decide_front(pr, NOW)
    assert (action.kind, action.contexts) == (kind, contexts)


def test_a_failure_is_acted_on_while_other_contexts_are_still_running() -> None:
    """Only a FAILED gate wakes the queue (spec 4.6). If it waited for the slower gates, and they
    then passed, nothing would wake it again and the failed context would never be retried."""
    still_running = tuple(_run(n, status="in_progress") for n in mq.ALL_CONTEXTS if n != GATE)
    once = mq.decide_front(_pr(merge_state="BLOCKED", checks=still_running + (_run(GATE, "failure"),)), NOW)
    assert (once.kind, once.contexts) == ("retry", (GATE,))
    twice = mq.decide_front(_pr(merge_state="BLOCKED", checks=still_running + (
        _run(GATE, "failure", 30), _run(GATE, "failure", 2))), NOW)
    assert (twice.kind, twice.contexts, twice.slug) == ("evict", (GATE,), "failed-twice")


def test_a_context_being_retried_is_running_not_failed() -> None:
    """The retry is in flight: no second retry, no eviction, until it finishes."""
    checks = _green(without=(GATE,)) + (_run(GATE, "failure", 9), _run(GATE, status="queued"))
    action = mq.decide_front(_pr(merge_state="BLOCKED", checks=checks), NOW)
    assert (action.kind, action.contexts) == ("wait", (GATE,))


def test_failed_twice_links_both_runs_of_each_such_context() -> None:
    checks = _green(without=(GATE, LICENSE)) + (
        _run(GATE, "failure", 40, url="b0"), _run(GATE, "failure", 30, url="b1"),
        _run(GATE, "failure", 2, url="b2"),
        _run(LICENSE, "failure", 20, url="l1"), _run(LICENSE, "failure", 1, url="l2"),
    )
    action = mq.decide_front(_pr(merge_state="BLOCKED", checks=checks), NOW)
    assert action.links == ("b1", "b2", "l1", "l2")
    assert action.reason == f"{GATE}, {LICENSE} failed twice"


def test_retry_links_the_failed_run_of_each_failed_context() -> None:
    checks = _green(without=(GATE, LICENSE)) + (_run(GATE, "failure", url="b"), _run(LICENSE, "failure", url="e"))
    action = mq.decide_front(_pr(merge_state="BLOCKED", checks=checks), NOW)
    assert (action.kind, action.contexts, action.links) == ("retry", (GATE, LICENSE), ("b", "e"))


def test_a_run_of_an_unknown_context_is_ignored() -> None:
    checks = _green() + (mq.CheckRun("ci / lint", "completed", "failure", NOW, "x"),)
    assert mq.decide_front(_pr(merge_state="CLEAN", checks=checks), NOW).kind == "wait"


def test_a_young_head_wait_is_marked_young() -> None:
    pr = _pr(merge_state="BLOCKED", checks=_green(without=(GATE,)), head_committed_at=NOW - timedelta(minutes=1))
    assert mq.decide_front(pr, NOW).slug == "young"


def test_a_missing_license_is_started_while_gates_run_unless_the_head_is_young() -> None:
    """The license gate runs on dev and has no queue-tick: left waiting behind running gates, nothing
    would start it once they finish."""
    running = _green(without=(GATE, LICENSE)) + (_run(GATE, status="in_progress"),)
    old = mq.decide_front(_pr(merge_state="BLOCKED", checks=running), NOW)
    assert (old.kind, old.contexts) == ("start", (LICENSE,))
    young = mq.decide_front(_pr(merge_state="BLOCKED", checks=running, head_committed_at=NOW - timedelta(minutes=1)), NOW)
    assert (young.kind, young.slug, young.contexts) == ("wait", "young", (LICENSE,))


@pytest.mark.parametrize("required", [False, True])
def test_server_ci_is_a_queue_gate_only_when_required_on_dev(monkeypatch, required):
    name = "Server CI verdict"
    contexts = [GATE, name] if required else [GATE]

    class BranchRules:
        def rest(self, method, path):
            assert method == "GET"
            assert path.startswith(f"repos/{mq.REPO}/rules/branches/dev?")
            return [{
                "type": "required_status_checks",
                "parameters": {"required_status_checks": [{"context": item} for item in contexts]},
            }]

    for attribute in ("CONTEXTS", "ALL_CONTEXTS", "BY_NAME", "GATE_WORKFLOWS"):
        monkeypatch.setattr(mq, attribute, getattr(mq, attribute))
    mq._configure_server_ci_gate(BranchRules())

    assert (name in mq.ALL_CONTEXTS) is required
    held = {
        "path": ".github/workflows/ci.yml",
        "event": "pull_request",
        "conclusion": "action_required",
        "triggering_actor": {"login": mq.QUEUE_ACTOR},
        "head_repository": {"full_name": mq.REPO},
    }
    assert mq._queue_held(held) is required
    assert not mq._queue_held({**held, "event": "workflow_dispatch"})

    pr = _pr(merge_state="BLOCKED", checks=_green(without=(name,)))
    action = mq.decide_front(pr, NOW)
    if required:
        assert action.contexts == (name,)
    else:
        assert action.slug == "green"


@pytest.mark.parametrize("conclusion", ["skipped", "neutral"])
def test_server_ci_verdict_requires_success(conclusion):
    run = _run("Server CI verdict", conclusion=conclusion)
    assert mq.context_state([run], NOW) == "failed"


@pytest.mark.parametrize("conclusion", ["skipped", "neutral"])
def test_the_aggregate_requires_success(conclusion):
    """It never skips by design (`if: always()`): a skipped or neutral aggregate is a failure here,
    whatever GitHub counts (TASK-15788)."""
    assert mq.context_state([_run(GATE, conclusion=conclusion)], NOW) == "failed"
    assert mq.context_state([_run(GATE)], NOW) == "passed"


@pytest.mark.parametrize(
    ("required", "judged"),
    [
        # The ruleset before the switch: the seven legacy names, reported by the same workflow.
        (["backend-required", "security-required", "coverage-required", "frontend-required", "e2e-required",
          "container-build-check", "E2E Critical (Tier 1 + Journeys)"], ("All required checks pass (v1)",)),
        (["All required checks pass (v1)"], ("All required checks pass (v1)",)),
        # A version bump goes with a ruleset update: the queue judges the version the ruleset names.
        (["All required checks pass (v2)"], ("All required checks pass (v2)",)),
        # Two versions at once (review M7): GitHub requires both, so the queue judges both.
        (["All required checks pass (v2)", "All required checks pass (v1)"],
         ("All required checks pass (v1)", "All required checks pass (v2)")),
    ],
    ids=["legacy-ruleset", "v1", "v2", "two-versions"],
)
def test_the_aggregate_name_follows_the_dev_ruleset(monkeypatch, required, judged):
    class BranchRules:
        def rest(self, method, path):
            return [{
                "type": "required_status_checks",
                "parameters": {"required_status_checks": [{"context": item} for item in required]},
            }]

    for attribute in ("CONTEXTS", "ALL_CONTEXTS", "BY_NAME", "GATE_WORKFLOWS"):
        monkeypatch.setattr(mq, attribute, getattr(mq, attribute))
    mq._configure_server_ci_gate(BranchRules())
    assert (*judged, LICENSE) == mq.ALL_CONTEXTS
    assert all(mq.BY_NAME[name].workflow == "required-checks.yml" for name in judged)
    assert {"required-checks.yml"} == mq.GATE_WORKFLOWS
