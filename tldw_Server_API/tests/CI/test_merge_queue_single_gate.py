"""The merge queue with its production table: one gate run per head (TASK-15788).

Every former required gate is a lane of required-checks.yml, whose aggregate,
`All required checks pass (v1)`, is the one gate context. test_merge_queue_actions.py exercises the
same machinery with several gate workflows; this file pins what one orchestrator run means:
held-run approval after a rebase, failure stand-ins, the cancelled-run restart and the retry.
"""

from __future__ import annotations

import pytest
from Helper_Scripts.ci import merge_queue as mq

from tldw_Server_API.tests.CI.test_merge_queue_actions import (
    LICENSE_GATE,
    NEW,
    OLD,
    FakeGh,
    _check,
    _held,
    _node,
    _run,
    _run_of,
    _status,
)

pytestmark = pytest.mark.unit

GATE = "All required checks pass (v1)"
ORCHESTRATOR = "required-checks.yml"


@pytest.fixture(autouse=True)
def _no_real_run_id(monkeypatch):
    monkeypatch.delenv("GITHUB_RUN_ID", raising=False)
    monkeypatch.delenv("GITHUB_WORKFLOW_REF", raising=False)


def _license(head=OLD):
    return {head: [_status()]}


def test_the_production_table_has_one_gate_from_the_orchestrator():
    assert [(c.name, c.workflow, c.kind) for c in mq.CONTEXTS if c.kind == "check"] == [(GATE, ORCHESTRATOR, "check")]
    assert {ORCHESTRATOR} == mq.GATE_WORKFLOWS


def test_a_rebase_approves_the_one_orchestrator_run_and_deletes_every_other_held_run():
    """After a queue rebase GitHub holds a run of every pull_request workflow (spec S2). The gate
    run is the orchestrator's; any other held run, the former gate workflows' included, is deleted."""
    gate, actionlint, legacy = _held(31, ORCHESTRATOR), _held(32, "actionlint.yml"), _held(33, "backend-required.yml")
    gh = FakeGh([_node(1)], runs={NEW: [gate, actionlint, legacy]})
    assert _run(gh)[0][1].kind == "rebase"
    calls = gh.calls
    license_at = calls.index(("dispatch", LICENSE_GATE, {"ref": "dev", "inputs[pr]": "1", "inputs[head]": NEW}))
    approvals = [i for i, c in enumerate(calls) if c[0] == "approve"]
    assert [calls[i][1] for i in approvals] == ["31"]
    assert license_at < approvals[0], "spec 4.4: the license is dispatched before the gate is approved"
    assert ("delete", "32") in calls and ("delete", "33") in calls and ("delete", "31") not in calls
    assert calls[-1][0] == "comment" and "approved its 1 required gate run." in calls[-1][2]
    assert len(gh.dispatched()) == 1, "nothing else is dispatched: the gate run was approved"


def test_a_live_orchestrator_run_without_its_check_is_running():
    """The aggregate needs every lane, so it has no check run until they finish: the run stands in."""
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [_run_of(ORCHESTRATOR, 70)]}, statuses=_license())
    decision = _run(gh, "dry")[0][1]
    assert (decision.kind, decision.contexts) == ("wait", (GATE,))


@pytest.mark.parametrize("conclusion", ["success", "failure", "startup_failure", "timed_out"])
def test_a_completed_orchestrator_run_without_the_aggregate_is_one_failure(conclusion):
    run = _run_of(ORCHESTRATOR, 70, "completed", conclusion, check_suite_id=700)
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [run]}, statuses=_license())
    decision = _run(gh, "dry")[0][1]
    assert (decision.kind, decision.contexts) == ("retry", (GATE,))


def test_a_failed_aggregate_re_runs_the_failed_jobs_of_the_orchestrator_run_once():
    failed = _run_of(ORCHESTRATOR, 70, "completed", "failure", check_suite_id=700)
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [failed]}, checks={OLD: [_check(GATE, "failure", suite=700)]},
                statuses=_license(), run_status={70: ["in_progress"]})
    assert _run(gh)[0][1].kind == "retry"
    assert ("rerun", "70", "failed") in gh.calls
    assert gh.calls[-1][0] == "comment" and f"merge-queue:retry-{GATE}:{OLD}" in gh.calls[-1][2]
    assert not gh.dispatched()


def test_a_second_failure_of_the_aggregate_evicts():
    checks = [_check(GATE, "failure", completed="2026-10-04T11:30:00Z", suite=700),
              _check(GATE, "failure", completed="2026-10-04T11:58:00Z", suite=700)]
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [_run_of(ORCHESTRATOR, 70, "completed", "failure",
                                                                  check_suite_id=700)]},
                checks={OLD: checks}, statuses=_license())
    _run(gh)
    assert [c[0] for c in gh.calls] == ["comment", "disarm"]
    assert f"merge-queue:evict-failed-twice:{OLD}" in gh.calls[0][2]


def test_a_cancelled_orchestrator_run_is_restarted_in_full_once():
    cancelled = _run_of(ORCHESTRATOR, 70, "completed", "cancelled", created_at="2026-10-04T11:00:00Z")
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [cancelled]}, statuses=_license(),
                run_status={70: ["in_progress"]})
    assert _run(gh)[0][1].kind == "start"
    assert ("rerun", "70", "all") in gh.calls
    assert gh.calls[-1][0] == "comment" and f"merge-queue:restart-{GATE}:{OLD}" in gh.calls[-1][2]


def test_the_legacy_contexts_the_orchestrator_reports_are_not_judged():
    """During the ruleset transition the orchestrator also reports the seven legacy names, which
    fail exactly when their lane fails the aggregate. The queue judges the aggregate alone."""
    run = _run_of(ORCHESTRATOR, 70, "completed", "success", check_suite_id=700)
    checks = [_check(GATE, "success", suite=700), _check("backend-required", "failure", suite=700)]
    gh = FakeGh([_node(1, state="CLEAN")], runs={OLD: [run]}, checks={OLD: checks}, statuses=_license())
    decision = _run(gh, "dry")[0][1]
    assert decision.slug == "green"
    assert gh.check_names_read == [GATE]


def test_a_dispatched_orchestrator_runs_aggregate_does_not_count():
    """Spec S5: a dispatched run's check never reaches the PR's rollup."""
    dispatched = _run_of(ORCHESTRATOR, 70, "completed", "success", event="workflow_dispatch", check_suite_id=700)
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [dispatched]}, checks={OLD: [_check(GATE, suite=700)]},
                statuses=_license())
    decision = _run(gh, "dry")[0][1]
    assert (decision.kind, decision.contexts) == ("start", (GATE,))


# --- review M6: a cancelled run's aggregate failure is no failure ----------------------------------


def _after_restart(attempt_one: str):
    """The aggregate failed in attempt 1 (which ended `attempt_one`), the queue restarted the run in
    full, and attempt 2's aggregate failed too."""
    run = _run_of(ORCHESTRATOR, 70, "completed", "failure", check_suite_id=700, run_attempt=2)
    checks = [_check(GATE, "failure", completed="2026-10-04T11:30:00Z", suite=700, cid=901),
              _check(GATE, "failure", completed="2026-10-04T11:58:00Z", suite=700, cid=902)]
    return FakeGh([_node(1, state="BLOCKED")], runs={OLD: [run]}, checks={OLD: checks}, statuses=_license(),
                  run_status={70: ["in_progress"]},
                  jobs={901: {"run_id": 70, "run_attempt": 1}, 902: {"run_id": 70, "run_attempt": 2}},
                  attempts={(70, 1): {"conclusion": attempt_one}, (70, 2): {"conclusion": "failure"}})


def test_a_failure_from_a_cancelled_attempt_is_not_the_first_of_two():
    """The aggregate runs in a cancelled run too (`if: always()`) and fails there. The queue restarts
    that run; if the restarted attempt then fails, that is the first real failure: it is retried,
    not evicted as failed twice."""
    gh = _after_restart("cancelled")
    decision = _run(gh)[0][1]
    assert decision.kind == "retry"
    assert ("rerun", "70", "failed") in gh.calls
    assert not any(c[0] == "disarm" for c in gh.calls)
    assert (70, 1) in gh.attempt_reads


def test_two_real_failures_still_evict():
    gh = _after_restart("failure")
    _run(gh)
    assert [c[0] for c in gh.calls] == ["comment", "disarm"]
    assert f"merge-queue:evict-failed-twice:{OLD}" in gh.calls[0][2]


def test_a_single_failure_reads_no_attempt():
    """Only a second failure needs the attempts: one failure is a retry either way."""
    failed = _run_of(ORCHESTRATOR, 70, "completed", "failure", check_suite_id=700)
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [failed]},
                checks={OLD: [_check(GATE, "failure", suite=700, cid=901)]}, statuses=_license(),
                run_status={70: ["in_progress"]}, jobs={901: {"run_id": 70, "run_attempt": 1}})
    assert _run(gh)[0][1].kind == "retry"
    assert gh.attempt_reads == []


# --- review M7: every aggregate version the ruleset names ------------------------------------------


@pytest.fixture
def two_versions(monkeypatch):
    """The dev ruleset names v1 and v2, as it would around a version bump."""
    for attribute in ("CONTEXTS", "ALL_CONTEXTS", "BY_NAME", "GATE_WORKFLOWS"):
        monkeypatch.setattr(mq, attribute, getattr(mq, attribute))

    class BranchRules:
        def rest(self, method, path):
            names = ["All required checks pass (v1)", "All required checks pass (v2)", "frontend-license-policy/trusted/dev"]
            return [{"type": "required_status_checks",
                     "parameters": {"required_status_checks": [{"context": n} for n in names]}}]

    mq._configure_server_ci_gate(BranchRules())
    return "All required checks pass (v2)"


def test_a_head_missing_one_listed_version_is_not_green(two_versions):
    """The orchestrator's run reported v1 only: v2 has no check in its suite, so the run stands in
    as a v2 failure instead of the queue calling the head green while GitHub blocks it."""
    run = _run_of(ORCHESTRATOR, 70, "completed", "success", check_suite_id=700)
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [run]}, checks={OLD: [_check(GATE, "success", suite=700)]},
                statuses=_license())
    decision = _run(gh, "dry")[0][1]
    assert (decision.kind, decision.contexts) == ("retry", (two_versions,))
    assert set(gh.check_names_read) == {GATE, two_versions}


def test_one_live_run_stands_in_for_every_listed_version(two_versions):
    gh = FakeGh([_node(1, state="BLOCKED")], runs={OLD: [_run_of(ORCHESTRATOR, 70)]}, statuses=_license())
    decision = _run(gh, "dry")[0][1]
    assert (decision.kind, decision.contexts) == ("wait", (GATE, two_versions))


def test_a_rebase_approves_the_one_run_for_both_versions(two_versions):
    gh = FakeGh([_node(1)], runs={NEW: [_held(31, ORCHESTRATOR)]})
    assert _run(gh)[0][1].kind == "rebase"
    assert [c[1] for c in gh.calls if c[0] == "approve"] == ["31"]
