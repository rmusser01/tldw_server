"""Guard the event-dependent checkout boundary behind reviewed CodeQL alerts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tldw_Server_API.tests.CI.test_merge_queue_gate_workflows import _evaluate, _value

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = json.loads((ROOT / "Docs/Evidence/PR2761-codeql-actions.json").read_text())
CASES = {(p["workflow"], p["job"], p["event"]) for p in EVIDENCE["checkout_event_proofs"].values()}
# Coverage checkouts moved from the summary job to the two execution jobs.
COVERAGE_WORKFLOW = ".github/workflows/coverage-required.yml"
CASES.remove((COVERAGE_WORKFLOW, "coverage-required", "workflow_dispatch"))
CASES.update((COVERAGE_WORKFLOW, job, "workflow_dispatch") for job in ("global-coverage", "authnz-coverage"))
# TASK-15788: the required gates became lanes of required-checks.yml, which runs only for pull
# requests (review C1: a dispatched run would publish the required names on a commit that is also a
# PR head). No dispatch can reach those lanes any more, so their dispatch proofs no longer apply;
# test_the_required_gates_cannot_run_on_a_dispatch pins why.
ORCHESTRATOR = ".github/workflows/required-checks.yml"
PR_ONLY_LANES = tuple(
    f".github/workflows/{name}.yml"
    for name in ("backend-required", "coverage-required", "e2e-required", "frontend-required", "security-lane",
                 "container-build-check", "pre-commit")
)
for _gate in ("backend-required", "coverage-required", "e2e-required", "frontend-required", "security-required"):
    CASES.discard((f".github/workflows/{_gate}.yml", "changes", "workflow_dispatch"))
CASES.discard((".github/workflows/security-required.yml", "security-required", "workflow_dispatch"))
CASES = {case for case in CASES if case[0] not in PR_ONLY_LANES}
ADMISSION_GUARD = (
    "vars.LICENSE_FIRST_CI_ENABLED == 'true' && "
    "github.event_name == 'workflow_run' && "
    "github.event.workflow_run.conclusion == 'success'"
)
PR_FIELDS = {
    "github.event.workflow_run.pull_requests[0].head.sha",
    "github.event.pull_request.head.sha",
}
EVENT_SHA_BRANCHES = {
    "(github.event.pull_request.base.ref == 'main' && github.sha)",
    "(github.base_ref == 'dev' && github.sha)",
    "(inputs.qualification && github.sha)",
}


def test_backend_required_only_uses_direct_event_sources() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/backend-required.yml").read_text())
    # A lane of required-checks.yml (TASK-15788): its events are the orchestrator's.
    assert set(workflow.get("on", workflow.get(True))) == {"workflow_call"}
    assert "admission" not in workflow["jobs"] and "concurrency" not in workflow
    event_sources = yaml.safe_dump(workflow)
    assert "needs.admission" not in event_sources
    assert "github.event.workflow_run" not in event_sources


@pytest.mark.parametrize("job_name", ["changes", "light-backend"])
def test_ci_classification_and_smoke_use_the_qualification_commit(job_name: str) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert "workflow_run" not in workflow.get("on", workflow.get(True))
    steps = workflow["jobs"][job_name]["steps"]
    checkouts = [step for step in steps if step.get("uses", "").startswith("actions/checkout@")]
    assert checkouts == [steps[0]]
    assert steps[0]["with"]["ref"] == "${{ github.sha }}"
    assert steps[0]["with"]["persist-credentials"] is False


@pytest.mark.parametrize("event, expected", [("pull_request", "pr-head"), ("workflow_dispatch", "event-sha")])
def test_drift_report_scans_the_head_only_on_pull_requests(event: str, expected: str) -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ui-design-system-drift-report.yml").read_text())
    checkout = workflow["jobs"]["drift-report"]["steps"][0]
    expression = checkout["with"]["ref"].removeprefix("${{").removesuffix("}}")
    context = {"github.event_name": event, "github.event.pull_request.head.sha": "pr-head", "github.sha": "event-sha"}
    assert _value(expression, context) == expected


@pytest.mark.parametrize(
    "event, ref, allowed",
    [
        ("push", "refs/heads/dev", True),
        ("push", "refs/heads/main", True),
        ("push", "refs/heads/topic", False),
        ("push", "refs/tags/main", False),
        ("pull_request", "refs/pull/12/merge", False),
        ("workflow_dispatch", "refs/heads/main", False),
        ("schedule", "refs/heads/main", False),
    ],
)
def test_pip_cache_save_requires_a_trusted_branch_push(event: str, ref: str, allowed: bool) -> None:
    action = yaml.safe_load((ROOT / ".github/actions/setup-python-deps/action.yml").read_text())
    saves = [s for s in action["runs"]["steps"] if s.get("uses", "").startswith("actions/cache/save@")]
    assert len(saves) == 1
    context = {
        "github.event_name": event,
        "github.ref": ref,
        "inputs.enable-pip-cache": "true",
        "steps.pip-cache.outputs.cache-hit": "false",
    }
    assert _evaluate(saves[0]["if"], context) is allowed


def non_pr_checkout_ref(expression: str, jobs: dict[str, Any], job: dict[str, Any]) -> str:
    """Evaluate only the audited OR-chain form; reject unknown sources/operators.

    On schedule/workflow_dispatch the PR-specific event fields are absent. The
    reusable admission job can supply a SHA only on its guarded workflow_run.
    This deliberately does not interpret arbitrary GitHub expression syntax.
    """
    fields = expression.strip().removeprefix("${{").removesuffix("}}").strip().split("||")
    fields = [field.strip() for field in fields]
    assert fields[-1] == "github.sha"
    for field in fields:
        if field == "github.sha":
            return field
        if field in EVENT_SHA_BRANCHES:
            continue
        if field == "needs.admission.outputs.head_sha":
            assert " ".join(jobs["admission"]["if"].split()) == ADMISSION_GUARD
            needs = job.get("needs", [])
            assert "admission" in ([needs] if isinstance(needs, str) else needs)
        else:
            assert field in PR_FIELDS, f"Unreviewed checkout source: {field}"
    raise AssertionError("No event-commit fallback")


@pytest.mark.parametrize(("workflow_path", "job_id", "event"), sorted(CASES))
def test_cache_writing_events_checkout_the_event_commit(workflow_path: str, job_id: str, event: str) -> None:
    workflow = yaml.safe_load((ROOT / workflow_path).read_text())
    assert event in {"schedule", "workflow_dispatch"}
    triggers = workflow.get("on", workflow.get(True))
    assert event in triggers
    job = workflow["jobs"][job_id]
    checkouts = [step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@")]
    assert checkouts
    for step in checkouts:
        assert step["with"]["persist-credentials"] is False
        assert non_pr_checkout_ref(step["with"]["ref"], workflow["jobs"], job) == "github.sha"


@pytest.mark.parametrize(
    "expression",
    [
        "${{ inputs.head_sha || github.sha }}",
        "${{ (inputs.qualification && inputs.head_sha) || github.sha }}",
        "${{ (github.event.pull_request.base.ref == 'main' && github.event.pull_request.head.sha) || github.sha }}",
        "${{ github.event.inputs.head_sha || github.sha }}",
        "${{ needs.unchecked.outputs.head_sha || github.sha }}",
        "${{ github.event.pull_request.head.sha }}",
    ],
)
def test_dispatch_input_or_missing_fallback_is_rejected(expression: str) -> None:
    with pytest.raises(AssertionError):
        non_pr_checkout_ref(expression, {}, {})


@pytest.mark.parametrize("guard", ["always()", "github.event_name != 'workflow_run'", "true"])
def test_admission_output_without_workflow_run_guard_is_rejected(guard: str) -> None:
    with pytest.raises(AssertionError):
        non_pr_checkout_ref(
            "${{ needs.admission.outputs.head_sha || github.sha }}",
            {"admission": {"if": guard}},
            {"needs": "admission"},
        )


def test_the_required_gates_cannot_run_on_a_dispatch() -> None:
    """The proofs dropped above cover dispatches that can no longer happen: the orchestrator triggers
    only on pull_request, and each lane only through it (or post-merge.yml's push, for pre-commit)."""
    orchestrator = yaml.safe_load((ROOT / ORCHESTRATOR).read_text())
    assert set(orchestrator.get("on", orchestrator.get(True))) == {"pull_request"}
    for path in PR_ONLY_LANES:
        workflow = yaml.safe_load((ROOT / path).read_text())
        assert set(workflow.get("on", workflow.get(True))) == {"workflow_call"}, path
