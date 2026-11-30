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
