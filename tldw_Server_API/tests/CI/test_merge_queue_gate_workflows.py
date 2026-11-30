"""What the merge queue needs from the required gate workflows (spec sections 4.3, 4.6 and 4.9).

Spec: Docs/superpowers/specs/2026-10-04-merge-queue-design.md. `frontend-required.yml` and
`frontend-license-gate.yml` have their own tests.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
from fnmatch import fnmatchcase
from itertools import product
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

# Workflow file -> id of the job whose `name` is the required context.
GATES = {
    "backend-required.yml": "backend-required",
    "security-required.yml": "security-required",
    "coverage-required.yml": "coverage-required",
    "e2e-required.yml": "e2e-required",
    "container-build-check.yml": "container-build-check",
    # Path-scoped by its `if:` rather than by no-op steps: see test_e2e_critical_skips_only_an_irrelevant_change.
    "frontend-e2e-tiers.yml": "critical",
}
# The gates with a `changes` job. container-build-check routes by target branch.
CHANGE_GATED = tuple(name for name in GATES if name != "container-build-check.yml")
# The gates whose license wait is a step of `changes` rather than an await_license job
# (TASK-15735). frontend-required.yml does the same; its own test file covers it.
IN_JOB_LICENSE = ("backend-required.yml", "security-required.yml", "coverage-required.yml", "e2e-required.yml")

LICENSE_STEP = "Require the license audit to have passed"
CHANGES_STEP = "Require change detection to have succeeded"


def _text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def _wf(name: str) -> dict:
    return yaml.safe_load(_text(name))


def _triggers(name: str) -> dict:
    wf = _wf(name)
    return wf.get("on", wf.get(True))  # `on` is a YAML 1.1 boolean


def _gate(name: str) -> dict:
    return _wf(name)["jobs"][GATES[name]]


def _step(job: dict, step_name: str) -> dict:
    (step,) = [s for s in job["steps"] if s.get("name") == step_name]
    return step


_TOKEN = re.compile(r"'[^']*'|&&|\|\||[=!]=|[!()]|[A-Za-z_][\w.-]*(?:\(\))?")


def _evaluate(expression: str, values: dict[str, str], cancelled: bool = False) -> bool:
    """Evaluate the part of the Actions expression language these `if:` conditions use.

    Covers `!`, `==`, `!=`, `&&`, `||`, parentheses, string literals, `always()`, `cancelled()`
    and context names, with GitHub's precedence. A name missing from `values` is a KeyError,
    so a condition cannot quietly read something the test did not set.
    """
    tokens = _TOKEN.findall(expression)
    assert "".join(tokens) == "".join(expression.split()), f"unsupported syntax in: {expression}"
    position = 0

    def peek() -> str | None:
        return tokens[position] if position < len(tokens) else None

    def take() -> str:
        nonlocal position
        position += 1
        return tokens[position - 1]

    def operand() -> object:
        token = take()
        if token == "(":
            value = either()
            assert take() == ")"
            return value
        if token == "!":
            return not operand()
        if token == "always()":
            return True
        if token == "cancelled()":
            return cancelled
        return token[1:-1] if token.startswith("'") else values[token]

    def comparison() -> object:
        left = operand()
        if peek() in ("==", "!="):
            return (take() == "==") == (left == operand())
        return left

    def both() -> object:
        value = comparison()
        while peek() == "&&":
            take()
            right = comparison()
            value = value and right
        return value

    def either() -> object:
        value = both()
        while peek() == "||":
            take()
            right = both()
            value = value or right
        return value

    result = either()
    assert position == len(tokens), f"trailing tokens in: {expression}"
    return bool(result)


DEV_STATUS_ONLY_WORKFLOWS = (
    "container-build-check.yml",
    "coverage-required.yml",
    "e2e-required.yml",
    "frontend-e2e-tiers.yml",
)


def test_dev_prs_only_trigger_sanity_and_required_status_workflows():
    eligible = set()
    for path in WORKFLOWS.glob("*.yml"):
        triggers = _triggers(path.name)
        if "pull_request" not in triggers:
            continue
        pr = triggers["pull_request"] or {}
        if any(fnmatchcase("dev", pattern) for pattern in pr.get("branches", ["**"])) and not any(
            fnmatchcase("dev", pattern) for pattern in pr.get("branches-ignore", [])
        ):
            eligible.add(path.name)
    assert eligible == {  # nosec B101 -- Branch routing contract.
        *DEV_STATUS_ONLY_WORKFLOWS,
        "actionlint.yml",
        "backend-required.yml",
        "frontend-required.yml",
        "merge-queue.yml",
        "pre-commit.yml",
        "security-required.yml",
    }


@pytest.mark.parametrize("name", DEV_STATUS_ONLY_WORKFLOWS)
def test_dev_reports_retired_required_contexts_without_starting_runners(name):
    assert _triggers(name)["pull_request"] == {"branches": ["main", "dev"]}  # nosec B101
    for job_id, job in _wf(name)["jobs"].items():
        # Admission is workflow_run-only. Queue tick needs a failed gate, which is skipped.
        if job_id not in {"admission", "queue-tick"}:
            assert "github.base_ref != 'dev'" in job["if"], (name, job_id)  # nosec B101


@pytest.mark.parametrize(("event", "base", "builds"), [
    ("pull_request", "dev", False),
    ("pull_request", "main", True),
    ("workflow_dispatch", "", True),
])
def test_container_matrix_and_result_follow_the_pr_target(event, base, builds):
    context = {
        "github.event_name": event,
        "github.base_ref": base,
        "needs.admission.result": "skipped",
        "needs.admission.outputs.should_run": "",
        "needs.await_license.result": "success" if base else "skipped",
        "needs.await_license.outputs.license_passed": "true" if base else "",
    }
    jobs = _wf("container-build-check.yml")["jobs"]
    assert _evaluate(jobs["build"]["if"], context) is builds  # nosec B101
    assert _evaluate(jobs["container-build-check"]["if"], context) is builds  # nosec B101


@pytest.mark.parametrize(("workflow", "heavy_jobs"), [
    ("backend-required", ("non-utc-tests", "chacha-owner-isolation", "rag-pipeline", "chat-executors")),
    ("frontend-required", ("frontend-unit-tests", "shared-ui-coverage", "shared-ui-coverage-report")),
])
def test_dev_rollups_run_without_their_full_suite_jobs(workflow, heavy_jobs):
    jobs = _wf(f"{workflow}.yml")["jobs"]
    for job_id in heavy_jobs:
        assert jobs[job_id]["if"].startswith(  # nosec B101
            "always() && !cancelled() && github.base_ref != 'dev' && "
        )
    assert "github.base_ref != 'dev'" not in jobs[workflow]["if"]  # nosec B101


def test_dev_backend_does_not_start_postgres():
    gate = _gate("backend-required.yml")
    image = gate["services"]["postgres"]["image"]
    predicate, _ = image.removeprefix("${{ ").split(" && 'mirror.gcr.io/", 1)
    values = {"needs.changes.result": "success", "needs.changes.outputs.backend_changed": "true"}
    assert not _evaluate(predicate, {**values, "github.base_ref": "dev"})  # nosec B101
    assert _evaluate(predicate, {**values, "github.base_ref": "main"})  # nosec B101


# --- 4.3: the comparison base on a dispatched run ---------------------------------------------


@pytest.mark.parametrize("name", CHANGE_GATED)
def test_gate_declares_an_optional_base_sha_dispatch_input(name):
    """Without the input a dispatch compares against HEAD^ and can no-op with nothing tested."""
    inputs = _triggers(name)["workflow_dispatch"]["inputs"]
    if name == "frontend-e2e-tiers.yml":
        # A dispatch runs its chosen tier whatever changed, so there is no base to compare against.
        assert set(inputs) == {"tier"}
        return
    assert set(inputs) == ({"base_sha", "queue_kick", "wait_run"} if name == "security-required.yml" else {"base_sha"})
    assert inputs["base_sha"]["type"] == "string"
    assert inputs["base_sha"]["required"] is False


def test_container_build_check_declares_no_dispatch_input():
    """The queue dispatches it with no inputs: it has no change detection to feed."""
    assert not (_triggers("container-build-check.yml")["workflow_dispatch"] or {}).get("inputs")


@pytest.mark.parametrize("name", GATES)
def test_no_dispatch_input_is_interpolated_into_a_shell_script(name):
    """An input reaches a script through `env:`, never as text spliced into the script."""
    for job_id, job in _wf(name)["jobs"].items():
        for step in job.get("steps", []):
            assert "inputs." not in step.get("run", ""), (name, job_id, step.get("name"))


@pytest.mark.parametrize(
    ("dispatch_base", "event_base", "expected"),
    [
        ("a" * 40, "", "a" * 40),  # queue dispatch: dev's tip
        ("", "b" * 40, "b" * 40),  # pull_request supplies the base
        ("", "", ""),  # hand dispatch without a base: falls through to the HEAD^ fallback
    ],
)
def test_backend_type_check_prefers_the_dispatch_base(dispatch_base, event_base, expected):
    """Run the step's own base resolution, up to its HEAD^ fallback."""
    step = _step(_gate("backend-required.yml"), "Type check changed backend modules")
    assert step["env"] == {"DISPATCH_BASE_SHA": "${{ inputs.base_sha }}"}
    resolution, fallback = step["run"].split('if [[ -z "${BASE_SHA:-}"', 1)
    assert "git rev-parse HEAD^" in fallback
    script = re.sub(r"\$\{\{[^}]*\}\}", event_base, resolution) + '\nprintf %s "$BASE_SHA"'
    result = subprocess.run(  # the workflow's own script, in a scratch shell
        ["bash", "-c", script],
        env={**os.environ, "DISPATCH_BASE_SHA": dispatch_base},
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert result.stdout == expected


def test_backlog_ratchet_base_prefers_the_dispatch_base():
    step = _step(_gate("backend-required.yml"), "Enforce CI contracts and code ratchets")
    assert step["env"]["BACKLOG_TASK_FORMAT_BASE"] == (
        "${{ inputs.base_sha || github.event.pull_request.base.sha || github.event.before }}"
    )


def test_dependency_review_runs_on_a_queue_dispatch():
    """It used to admit only pull_request and workflow_run, so a dispatched gate passed without it."""
    step = _step(_gate("security-required.yml"), "Dependency review (high/critical)")
    for event, base, runs in [
        ("pull_request", "", True),
        ("workflow_run", "", True),
        ("workflow_dispatch", "a" * 40, True),
        ("workflow_dispatch", "", False),  # no base to compare against
        ("push", "", False),
    ]:
        assert _evaluate(step["if"], {"github.event_name": event, "inputs.base_sha": base}) is runs, (event, base)
    assert step["with"] == {
        "base-ref": "${{ inputs.base_sha || github.event.pull_request.base.sha }}",
        # On a dispatch the first is empty and github.sha is the dispatched branch's head.
        "head-ref": "${{ github.event.pull_request.head.sha || github.sha }}",
        "fail-on-severity": "high",
    }
    assert "continue-on-error" not in step


@pytest.mark.parametrize("name", ["coverage-required.yml", "e2e-required.yml", "container-build-check.yml"])
def test_gate_resolves_no_comparison_base_of_its_own(name):
    """These reach a base only through detect-required-gate-changes, which reads the input.

    A step added here that resolves its own base must take `inputs.base_sha` first (spec 4.3).
    """
    text = _text(name)
    for marker in ("github.event.pull_request.base", "github.event.before", "HEAD^"):
        assert marker not in text, marker


# --- 4.9: a gate whose change detection failed is red -----------------------------------------


class Row(NamedTuple):
    """One combination of what a gate job can see when GitHub evaluates its `if`."""

    event: str
    admission: str
    should_run: str
    awaited: str
    license_passed: str
    changes: str
    cancelled: bool
    relevant: bool = True  # what `changes` found, read only by E2E Critical's path scope

    @property
    def admitted(self) -> bool:
        """Whether `changes` was let through, by admission or by the license verdict."""
        if self.event == "workflow_run":
            return self.admission == "success" and self.should_run == "true"
        return self.awaited == "skipped" or self.license_passed == "true"

    @property
    def license_negative(self) -> bool:
        return self.event != "workflow_run" and self.awaited != "skipped" and self.license_passed != "true"

    @property
    def values(self) -> dict[str, str]:
        return {
            "github.event_name": self.event,
            "github.base_ref": "main" if self.event == "pull_request" else "",
            "needs.admission.result": self.admission,
            "needs.admission.outputs.should_run": self.should_run,
            "needs.await_license.result": self.awaited,
            "needs.await_license.outputs.license_passed": self.license_passed,
            "needs.changes.result": self.changes,
            "github.event.inputs.queue_kick": "",
            "github.ref": "refs/pull/1/merge",
            **_e2e_scope(self.relevant),
        }


def _e2e_scope(relevant: bool) -> dict[str, str]:
    """The extra names E2E Critical's `if:` reads: the dispatched tier and the two path flags."""
    flag = "true" if relevant else "false"
    return {
        "github.event.inputs.tier": "critical",
        "needs.changes.outputs.backend_changed": flag,
        "needs.changes.outputs.e2e_changed": flag,
    }


def _rows(reachable_only: bool = True) -> list[Row]:
    """Every (event, admission, license verdict, changes result, cancelled) combination.

    `admission` runs only on workflow_run and `await_license` only on pull_request. `changes`
    carries the same admission condition as the gates, so it is skipped exactly when it was not
    admitted; `reachable_only=False` adds the other combinations too.
    """
    ran = [("success", "true"), ("success", "false"), ("failure", "")]
    skipped = [("skipped", "")]
    rows = []
    for event in ("pull_request", "workflow_dispatch", "workflow_run"):
        admissions = ran + skipped if event == "workflow_run" else skipped
        verdicts = ran if event == "pull_request" else skipped
        for (admission, should_run), (awaited, passed), changes, cancelled in product(
            admissions, verdicts, ("success", "failure", "cancelled", "skipped"), (False, True)
        ):
            row = Row(event, admission, should_run, awaited, passed, changes, cancelled)
            if not reachable_only or (changes == "skipped") != row.admitted:
                rows.append(row)
    return rows


@functools.cache
def _refusal_reason(script: str, changes_result: str) -> str:
    """Run a license refusal that judges CHANGES_RESULT: `license` or `changes`, by what it reports.

    Where the wait is a step of `changes` (TASK-15735), a `changes` that ended before the wait
    reported leaves no verdict, and the refusal says change detection did not finish instead of
    blaming the licence. Either way it fails the gate.
    """
    done = subprocess.run(  # the workflow's own script, in a scratch shell
        ["bash", "-e", "-c", script],
        env={**os.environ, "CHANGES_RESULT": changes_result},
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert done.returncode == 1 and done.stdout.startswith("::error::"), done
    if "License audit did not pass" in done.stdout:
        assert changes_result == "success", done.stdout
        return "license"
    assert f"ended as '{changes_result}' before the wait reported a verdict" in done.stdout, done.stdout
    assert "licence policy" not in done.stdout, done.stdout
    return "changes"


def _outcome(job: dict, row: Row) -> str:
    """What the gate job does for a row: `skipped`, red by `license`, red by `changes`, or `proceeds`."""
    if not _evaluate(job["if"], row.values, row.cancelled):
        return "skipped"
    for step in job["steps"]:  # a step without a status function runs only while none has failed
        if step.get("name") == LICENSE_STEP and _evaluate(step["if"], row.values):
            if "CHANGES_RESULT" not in step.get("env", {}):
                return "license"
            assert step["env"] == {"CHANGES_RESULT": "${{ needs.changes.result }}"}
            return _refusal_reason(step["run"], row.values["needs.changes.result"])
        if step.get("name") == CHANGES_STEP and _evaluate(step["if"], row.values):
            return "changes"
        if step.get("name") == "Reject cancelled coverage execution" and _evaluate(
            step["if"], row.values, row.cancelled
        ):
            return "cancelled"
    return "proceeds"


def _gate_rows(name: str, *, reachable_only: bool = True) -> list[Row]:
    """The await_license shape's rows; every gate still in that shape triggers on all three events."""
    assert name not in IN_JOB_LICENSE, name
    return _rows(reachable_only=reachable_only)


def _expected_outcome(name: str, row: Row) -> str:
    if row.cancelled and name != "coverage-required.yml":
        return "skipped"  # a cancelled run stays cancelled
    if row.license_negative:
        return "license"  # every gate turns a cancelled, failed or negative license wait red (TASK-13502)
    if not row.admitted:
        return "skipped"  # e.g. workflow_run with admission declined: skipped by design
    if row.cancelled and row.changes == "success":
        return "cancelled"  # coverage must report unverified work instead of a skipped required result
    return "proceeds" if row.changes == "success" else "changes"


class GateRow(NamedTuple):
    """What a gate job sees when its workflow waits for the license inside `changes` (TASK-15735).

    There is no await_license job. `changes` runs whenever the gate does, and reports the verdict
    as its `license_passed` output: 'true' when the audit passed or ordering does not apply (a
    dispatch, or LICENSE_FIRST_CI_ENABLED off), 'false' when it did not. A `changes` that ended
    otherwise than in success carries 'true' (the wait passed, then detection failed) or nothing
    (it ended before the wait reported: a failed checkout, a lost runner, a crashed or timed-out
    wait). On a pull request the gate's refusal fails it whenever there is no 'true', and says
    which: a licence failure when `changes` succeeded, change detection not finishing otherwise.
    """

    event: str
    changes: str
    license_passed: str
    cancelled: bool
    relevant: bool = True  # what `changes` found, as in Row

    @property
    def license_negative(self) -> bool:
        return self.event == "pull_request" and self.license_passed != "true"

    @property
    def values(self) -> dict[str, str]:
        return {
            "github.event_name": self.event,
            "github.base_ref": "main" if self.event == "pull_request" else "",
            "needs.changes.result": self.changes,
            "needs.changes.outputs.license_passed": self.license_passed,
            "github.event.inputs.queue_kick": "",
            "github.ref": "refs/pull/1/merge",
            **_e2e_scope(self.relevant),
        }


def _in_job_rows(reachable_only: bool = True) -> list[GateRow]:
    """Every (event, changes result, license output, cancelled) combination of the in-job shape.

    A successful `changes` always carries a verdict, 'false' only on a pull_request; one that
    ended otherwise carries 'true' or nothing. A skipped `changes` cannot be reached, since each
    gate skips exactly when its `changes` does; `reachable_only=False` adds those rows too.
    """
    rows = []
    for event, changes, passed, cancelled in product(
        ("pull_request", "workflow_dispatch"), ("success", "failure", "cancelled", "skipped"),
        ("true", "false", ""), (False, True),
    ):
        if changes == "success":
            reachable = passed == "true" or (event == "pull_request" and passed == "false")
        else:
            reachable = changes != "skipped" and passed in ("true", "")
        if reachable or not reachable_only:
            rows.append(GateRow(event, changes, passed, cancelled))
    return rows


def _expected_in_job_outcome(name: str, row: GateRow) -> str:
    """The in-job shape's outcomes: the same as `_expected_outcome` gives on every row both have."""
    if row.cancelled and name != "coverage-required.yml":
        return "skipped"  # a cancelled run stays cancelled
    if row.license_negative:
        # Red either way (TASK-13502). A negative verdict is a licence failure; no verdict because
        # `changes` ended first is reported as change detection not finishing.
        return "license" if row.changes == "success" else "changes"
    if row.cancelled and row.changes == "success":
        return "cancelled"
    return "proceeds" if row.changes == "success" else "changes"


def _rows_for(name: str, *, reachable_only: bool = True) -> list:
    if name in IN_JOB_LICENSE:
        return _in_job_rows(reachable_only=reachable_only)
    return _gate_rows(name, reachable_only=reachable_only)


def _expected_for(name: str, row) -> str:
    if isinstance(row, GateRow):
        return _expected_in_job_outcome(name, row)
    return _expected_outcome(name, row)


@pytest.mark.parametrize("name", CHANGE_GATED)
def test_gate_is_red_when_change_detection_did_not_succeed(name):
    """A skipped required job counts as satisfied, so the gate must run and fail instead.

    Checked over the whole truth table: the gate does what it did before on every row except
    those where `changes` ran and did not succeed, which are now red.
    """
    gate = _gate(name)
    newly_red = 0
    for row in _rows_for(name):
        assert _outcome(gate, row) == _expected_for(name, row), row
        newly_red += _outcome(gate, row) == "changes"
    assert newly_red, "no row exercised a failed change detection"


def test_e2e_critical_skips_only_an_irrelevant_change():
    """E2E Critical has no `paths:` filter, so it always reports; a PR that changes nothing
    E2E-relevant skips it, which GitHub counts as passing. Every other row keeps the shared gate
    outcome: a license wait that did not pass, or change detection that did not succeed, is red
    whatever the PR changed, and a dispatch runs its tier."""
    gate = _gate("frontend-e2e-tiers.yml")
    skipped = 0
    for row in _rows():
        row = row._replace(relevant=False)
        expected = _expected_outcome("frontend-e2e-tiers.yml", row)
        if expected == "proceeds" and row.event != "workflow_dispatch":
            expected = "skipped"
            skipped += 1
        assert _outcome(gate, row) == expected, row
    assert skipped, "no row exercised an irrelevant change"


@pytest.mark.parametrize("name", CHANGE_GATED)
def test_gate_that_sees_admission_is_red_if_changes_was_skipped_when_it_should_have_run(name):
    """A gate tells "skipped by design" from "skipped although admitted" (which the `changes`
    condition should make impossible). Where the license wait is in `changes` (TASK-15735) the
    gate skips exactly when `changes` does, so a skipped `changes` it sees is always red."""
    gate = _gate(name)
    if name in IN_JOB_LICENSE:
        assert "changes" in gate["needs"]
        assert not {"admission", "await_license"} & set(gate["needs"])
        rows = [r for r in _in_job_rows(reachable_only=False) if r.changes == "skipped" and not r.cancelled]
        assert rows
        for row in rows:
            assert _outcome(gate, row) == "changes", row
        return
    assert {"changes", "await_license"} <= set(gate["needs"])
    assert "admission" in gate["needs"]
    rows = [r for r in _gate_rows(name, reachable_only=False) if r.admitted and r.changes == "skipped" and not r.cancelled]
    assert rows
    for row in rows:
        assert _outcome(gate, row) == "changes", row


@pytest.mark.parametrize("name", CHANGE_GATED)
def test_change_detection_guard_fails_before_any_other_work(name):
    gate = _gate(name)
    steps = gate["steps"]
    names = [step.get("name") for step in steps]
    index = names.index(CHANGES_STEP)
    # Only the license refusal comes first: when it fails, the guard is skipped with the rest.
    assert names[:index] == [LICENSE_STEP]

    guard = steps[index]
    assert guard["if"] == "needs.changes.result != 'success'"
    assert guard["env"] == {"CHANGES_RESULT": "${{ needs.changes.result }}"}
    result = subprocess.run(  # the workflow's own script, in a scratch shell
        ["bash", "-e", "-c", guard["run"]],
        env={**os.environ, "CHANGES_RESULT": "failure"},
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 1
    assert result.stdout.startswith("::error::") and "'failure'" in result.stdout

    # Nothing can turn that failure back into a pass, and nothing after it runs. An evidence upload
    # may use always() only together with a successful `changes`, so it cannot run after the guard.
    assert "continue-on-error" not in guard and "continue-on-error" not in gate
    for step in steps[index + 1:]:
        condition = str(step.get("if", ""))
        if name == "coverage-required.yml" and step.get("name") == "Reject cancelled coverage execution":
            assert step == {
                "name": "Reject cancelled coverage execution",
                "if": "cancelled()",
                "run": 'echo "::error::Coverage workflow was cancelled; coverage is unverified."\nexit 1\n',
            }
            continue
        if " ".join(condition.split()) == "always() && needs.changes.result == 'success'":
            continue
        assert not re.search(r"\b(always|failure|cancelled)\(\)", condition), step.get("name")


@pytest.mark.parametrize("name", GATES)
def test_every_gate_turns_a_license_wait_that_did_not_pass_red(name):
    """Each workflow has its own license wait. When it is cancelled (a runner never picked it
    up), fails, or reports a negative verdict, the gate used to be skipped in every workflow but
    backend-required, and GitHub counts a skipped required job as satisfied (TASK-13502). Where
    the wait is a step of `changes` (TASK-15735), its job ending without a verdict is the same."""
    gate = _gate(name)
    refusal = gate["steps"][0]
    assert refusal["name"] == LICENSE_STEP
    if name in IN_JOB_LICENSE:
        assert not {"admission", "await_license"} & set(gate["needs"])
        assert " ".join(refusal["if"].split()) == (
            "github.event_name == 'pull_request' && needs.changes.outputs.license_passed != 'true'"
        )
        assert refusal["env"] == {"CHANGES_RESULT": "${{ needs.changes.result }}"}
        # A negative verdict is a licence failure; a `changes` that ended before its wait reported
        # one (a failed checkout, a lost runner, a crashed wait) is change detection not finishing.
        for changes, passed, reason in [
            ("success", "false", "license"), ("failure", "", "changes"),
            ("cancelled", "", "changes"), ("skipped", "", "changes"),
        ]:
            row = GateRow("pull_request", changes, passed, False, relevant=False)
            assert _evaluate(gate["if"], row.values), (changes, passed)
            assert _evaluate(refusal["if"], row.values), (changes, passed)
            assert _outcome(gate, row) == reason, (changes, passed)
        for row in (GateRow("pull_request", "success", "true", False),
                    GateRow("workflow_dispatch", "success", "true", False),
                    GateRow("workflow_dispatch", "failure", "", False)):
            assert not _evaluate(refusal["if"], row.values), row
        return
    assert refusal["run"] == (
        'echo "::error::License audit did not pass for this PR head, so the gates were not run. '
        'Fix the licence policy failure and re-run."\nexit 1\n'
    )
    assert "await_license" in gate["needs"]
    assert "admission" in gate["needs"]
    assert refusal["if"] == (
        "github.event_name != 'workflow_run' && needs.await_license.result != 'skipped' && "
        "needs.await_license.outputs.license_passed != 'true'"
    )
    outcomes = [("cancelled", ""), ("failure", ""), ("success", "false"), ("success", "")]
    for awaited, passed in outcomes:
        values = {
            "github.event_name": "pull_request",
            "github.base_ref": "main",
            "needs.admission.result": "skipped",
            "needs.admission.outputs.should_run": "",
            "needs.await_license.result": awaited,
            "needs.await_license.outputs.license_passed": passed,
            "needs.changes.result": "skipped",
            "github.event.inputs.queue_kick": "",
            "github.ref": "refs/pull/1/merge",
            **_e2e_scope(False),
        }
        assert _evaluate(gate["if"], values), (awaited, passed)
        assert _evaluate(refusal["if"], values), (awaited, passed)
    passing = {
        "github.event_name": "pull_request",
        "needs.admission.result": "skipped",
        "needs.admission.outputs.should_run": "",
        "needs.await_license.result": "success",
        "needs.await_license.outputs.license_passed": "true",
        "needs.changes.result": "success",
        "github.event.inputs.queue_kick": "",
        "github.ref": "refs/pull/1/merge",
        **_e2e_scope(True),
    }
    assert not _evaluate(refusal["if"], passing)


# --- 4.6: waking the queue after a red gate ---------------------------------------------------


KICK_RUN = (
    'gh api -X POST "repos/${REPOSITORY}/actions/workflows/security-required.yml/dispatches" '
    '-f ref=dev -f "inputs[queue_kick]=true" -f "inputs[wait_run]=${RUN_ID}"'
)


# All seven gate workflows. GATES above leaves out frontend-required.yml, which its own test file covers.
TICK_GATES = {**GATES, "frontend-required.yml": "frontend-required"}


@pytest.mark.parametrize("name", TICK_GATES)
def test_queue_tick_only_sends_a_kick(name):
    """Spec 4.6: the tick cannot re-run its own still-running run, so it asks a kick on dev to wait
    for it and run the queue. It needs nothing but `actions: write` and no checkout."""
    jobs = _wf(name)["jobs"]
    gate = TICK_GATES[name]
    tick = dict(jobs["queue-tick"])
    tick.pop("if")
    assert tick == {
        "name": "Merge queue tick",
        "needs": [gate],
        "runs-on": "ubuntu-latest",
        "timeout-minutes": 5,
        "permissions": {"actions": "write"},
        "steps": [{
            "name": "Wake the merge queue",
            "env": {"GH_TOKEN": "${{ github.token }}", "REPOSITORY": "${{ github.repository }}",
                    "RUN_ID": "${{ github.run_id }}"},
            "run": KICK_RUN,
        }],
    }


@pytest.mark.parametrize("name", TICK_GATES)
def test_queue_tick_runs_only_after_a_failed_gate_on_a_same_repo_pull_request(name):
    condition = _wf(name)["jobs"]["queue-tick"]["if"]
    events = [("workflow_dispatch", ""), ("pull_request", "owner/repo"), ("pull_request", "fork/repo"),
              ("workflow_run", ""), ("push", "")]
    ran = 0
    for (event, head_repo), result, mode, cancelled in product(
        events, ("failure", "success", "skipped", "cancelled"), ("", "off", "dry", "on"), (False, True)
    ):
        values = {
            f"needs.{TICK_GATES[name]}.result": result,
            "vars.MERGE_QUEUE": mode,
            "github.event_name": event,
            "github.event.pull_request.head.repo.full_name": head_repo,
            "github.repository": "owner/repo",
        }
        expected = (not cancelled and result == "failure" and mode in ("dry", "on")
                    and (event, head_repo) == ("pull_request", "owner/repo"))
        assert _evaluate(condition, values, cancelled) is expected, (event, head_repo, result, mode, cancelled)
        ran += expected
    assert ran == 2  # one event x two modes: never on a dispatch, never with MERGE_QUEUE unset


def _kick_values(event, flag, ref, mode="on"):
    return {"github.event_name": event, "github.event.inputs.queue_kick": flag, "github.ref": ref,
            "vars.MERGE_QUEUE": mode}


def test_the_kick_job_runs_only_for_a_flagged_dispatch_on_dev_with_the_queue_enabled():
    job = _wf("security-required.yml")["jobs"]["queue-kick"]
    for event, flag, ref, mode in product(("workflow_dispatch", "pull_request"), ("true", "false", ""),
                                          ("refs/heads/dev", "refs/heads/feat/x"), ("", "off", "dry", "on")):
        expected = event == "workflow_dispatch" and flag == "true" and ref == "refs/heads/dev" and mode in ("dry", "on")
        assert _evaluate(job["if"], _kick_values(event, flag, ref, mode)) is expected, (event, flag, ref, mode)


def test_the_kick_job_is_the_queue_job_reading_wait_run():
    job = dict(_wf("security-required.yml")["jobs"]["queue-kick"])
    job.pop("if")
    queue = _wf("merge-queue.yml")["jobs"]["queue"]
    steps = [dict(step) for step in queue["steps"]]
    steps[1] = dict(steps[1], env={**steps[1]["env"], "WAIT_RUN": "${{ github.event.inputs.wait_run }}"})
    assert job == {"name": "Merge queue kick", "runs-on": "ubuntu-latest", "timeout-minutes": queue["timeout-minutes"],
                   "permissions": queue["permissions"], "steps": steps}
    assert queue["timeout-minutes"] == 15, "a kick may wait 3 minutes and then re-run up to seven gates"


def test_security_required_kick_skips_every_gate_job_only_on_dev():
    """Spec 4.6: a flagged dispatch on dev runs only the kick; on any other ref, or without the flag,
    the gate jobs run as today."""
    jobs = _wf("security-required.yml")["jobs"]
    guard = "github.event.inputs.queue_kick != 'true' || github.ref != 'refs/heads/dev'"
    # `changes` needs no job, so it needs no always(); the gate keeps it to judge a failed `changes`.
    assert " ".join(jobs["changes"]["if"].split()) == guard
    assert " ".join(jobs["security-required"]["if"].split()) == f"always() && !cancelled() && ({guard})"
    kick = {"github.event.inputs.queue_kick": "true", "github.ref": "refs/heads/dev"}
    other_ref = {"github.event.inputs.queue_kick": "true", "github.ref": "refs/heads/feat/x"}
    unflagged = {"github.event.inputs.queue_kick": "", "github.ref": "refs/heads/dev"}
    base = {"github.event_name": "workflow_dispatch"}
    for job_id in ("changes", "security-required"):
        assert not _evaluate(jobs[job_id]["if"], {**base, **kick})
        assert _evaluate(jobs[job_id]["if"], {**base, **other_ref})
        assert _evaluate(jobs[job_id]["if"], {**base, **unflagged})


def test_a_kick_never_cancels_a_running_kick():
    concurrency = _wf("security-required.yml")["concurrency"]
    assert concurrency["cancel-in-progress"] == "${{ github.event.inputs.queue_kick != 'true' }}"


@pytest.mark.parametrize("name", GATES)
def test_queue_tick_cannot_turn_a_required_check_red(name):
    """Nothing waits on it, so the required job has reported before it starts."""
    for job_id, job in _wf(name)["jobs"].items():
        needs = job.get("needs", [])
        assert "queue-tick" not in ([needs] if isinstance(needs, str) else needs), job_id


@pytest.mark.parametrize("name", GATES)
def test_conditions_read_only_the_jobs_they_need(name):
    """`needs.<job>` is empty for a job that is not listed in `needs`, which reads as "not success"."""
    jobs = _wf(name)["jobs"]
    for job_id in (GATES[name], "queue-tick"):
        job = jobs[job_id]
        conditions = [job["if"], *(str(step.get("if", "")) for step in job["steps"])]
        read = {match for condition in conditions for match in re.findall(r"needs\.([\w-]+)\.", condition)}
        assert read <= set(job["needs"]), (job_id, read)


def test_non_utc_workload_has_its_own_required_job_budget():
    """The 14-minute timezone axis must not starve the backend's later gates."""
    jobs = _wf("backend-required.yml")["jobs"]
    assert "non-utc-tests" in jobs, "timezone work still shares the backend job budget"  # nosec B101
    timezone = jobs["non-utc-tests"]
    backend = jobs["backend-required"]
    assert "non-utc-tests" in backend["needs"]  # nosec B101
    assert timezone["timeout-minutes"] == 30  # nosec B101 - The isolated timezone budget stays bounded.
    assert backend["timeout-minutes"] == 45  # nosec B101 - Preserve the upstream backend gate budget.
    offset = _step(timezone, "Confirm the runner is not on UTC")
    suite = _step(timezone, "Timestamp-sensitive tests under a non-UTC timezone")
    assert offset["env"]["TZ"] == suite["env"]["TZ"] == "America/Los_Angeles"  # nosec B101
    assert timezone["steps"].index(offset) < timezone["steps"].index(suite)  # nosec B101
    assert "--timeout=300" in suite["run"] and "-p pytest_timeout" in suite["run"]  # nosec B101
    expected_paths = {
        "AuthNZ_SQLite/test_admin_endpoints_sqlite.py",
        "AuthNZ_SQLite/test_authnz_api_keys_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_llm_provider_overrides_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_mfa_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_monitoring_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_org_provider_secrets_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_rate_limits_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_sessions_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_token_blacklist_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_usage_repo_rollups_sqlite.py",
        "AuthNZ_SQLite/test_authnz_usage_repo_sqlite.py",
        "AuthNZ_SQLite/test_authnz_user_provider_secrets_repo_sqlite.py",
        "AuthNZ_SQLite/test_byok_endpoints_sqlite.py",
        "AuthNZ_SQLite/test_byok_oauth_state_repo_sqlite.py",
        "AuthNZ_SQLite/test_byok_rotation_sqlite.py",
        "AuthNZ_SQLite/test_byok_runtime_sqlite.py",
        "AuthNZ_SQLite/test_llm_budget_402_sqlite.py",
        "AuthNZ_SQLite/test_scheduler_auth_failure_monitor_sqlite.py",
        "Discord/test_discord_oauth_lifecycle.py",
        "Embeddings/test_request_signing_nonce_cleanup.py",
        "Flashcards/test_flashcards_endpoint_integration.py",
        "Flashcards/test_flashcards_timestamp_contract.py",
        "Flashcards/test_review_response_timestamp_contract.py",
        "Flashcards/test_source_review_plans_api.py",
        "Flashcards/test_study_response_timestamp_contract.py",
        "Media_DB/test_media_clone_snapshot_repository.py",
        "Personalization/test_companion_derivations.py",
        "Personalization/test_companion_proactive_policy.py",
        "Personalization/test_companion_reflection_jobs.py",
        "Personalization/test_personalization_endpoints.py",
        "Research/test_research_broker.py",
        "Research/test_research_discovery_legacy_execution_contract.py",
        "Sharing/test_shared_workspace_chat_endpoint.py",
        "Sharing/test_shared_workspace_clone_operations.py",
        "Sharing/test_shared_workspace_recipient_security_matrix.py",
    }
    paths = re.findall(r"tldw_Server_API/tests/([\w/]+\.py)", suite["run"])
    assert set(paths) == expected_paths and len(paths) == len(expected_paths)  # nosec B101
    assert suite not in backend["steps"] and offset not in backend["steps"]  # nosec B101
    assert not timezone.get("continue-on-error") and not suite.get("continue-on-error")  # nosec B101


@pytest.mark.parametrize("changed", ["true", "false", "", "unknown"])
@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped", ""])
def test_timezone_prerequisite_cannot_silently_satisfy_the_required_gate(changed, result):
    """Execute the real gate refusal, including missing and cancelled child results."""
    gate = _gate("backend-required.yml")
    guard = _step(gate, "Require non-UTC timestamp tests to have passed")
    row = GateRow("pull_request", "success", "true", False)
    values = {**row.values, "needs.non-utc-tests.result": result}
    assert _evaluate(gate["if"], values), "a negative child result skipped the protected gate"  # nosec B101
    assert guard["if"] == "github.base_ref != 'dev'"  # nosec B101 -- Only the full gate schedules the prerequisite.
    assert guard["env"] == {  # nosec B101
        "BACKEND_CHANGED": "${{ needs.changes.outputs.backend_changed }}",
        "TIMEZONE_RESULT": "${{ needs.non-utc-tests.result }}",
    }
    run = subprocess.run(  # nosec B603, B607 - execute the reviewed workflow guard with bounded literal cases
        ["bash", "-e", "-c", guard["run"]],
        env={**os.environ, "BACKEND_CHANGED": changed, "TIMEZONE_RESULT": result},
        capture_output=True, text=True, timeout=10, check=False,
    )
    allowed = (changed, result) in {("true", "success"), ("false", "skipped")}
    assert run.returncode == (0 if allowed else 1)  # nosec B101
    assert [s.get("name") for s in gate["steps"][:3]] == [  # nosec B101
        LICENSE_STEP, CHANGES_STEP, guard["name"],
    ]
    assert not guard.get("continue-on-error") and not gate.get("continue-on-error")  # nosec B101


def test_timezone_prerequisite_only_runs_after_admitted_backend_change():
    """No timezone checkout or test may outrun licensing or failed change detection."""
    jobs = _wf("backend-required.yml")["jobs"]
    assert "non-utc-tests" in jobs, "timezone prerequisite is missing"  # nosec B101
    child = jobs["non-utc-tests"]
    assert child["needs"] == ["changes"]  # nosec B101
    for row, relevant in product(_in_job_rows(reachable_only=False), (False, True)):
        row = row._replace(relevant=relevant)
        expected = row.license_passed == "true" and row.changes == "success" and relevant and not row.cancelled
        assert _evaluate(child["if"], row.values, row.cancelled) is expected, row  # nosec B101



@pytest.mark.parametrize(
    ("report", "pytest_exit", "expected"),
    [
        ("<testcase/>", "0", 0),
        ("<testcase><skipped/></testcase>", "0", 1),
        ("", "0", 1),
        ("<testcase/>", "1", 1),
    ],
    ids=["executed", "skipped", "unexecuted", "pytest-failed"],
)
def test_required_auth_teardown_rejects_missing_execution(tmp_path, report, pytest_exit, expected):
    gate = _gate("backend-required.yml")
    step = _step(gate, "Test Auth PostgreSQL fixture teardown")
    assert not gate.get("continue-on-error") and not step.get("continue-on-error")  # nosec B101
    assert step["env"]["TLDW_TEST_POSTGRES_REQUIRED"] == "1"  # nosec B101
    assert step["env"]["TLDW_TEST_NO_DOCKER"] == "1"  # nosec B101
    assert step["if"] == (  # nosec B101
        "github.base_ref != 'dev' && needs.changes.outputs.backend_changed == 'true'"
    )
    assert gate["services"]["postgres"]["image"] == (  # nosec B101
        "${{ github.base_ref != 'dev' && needs.changes.result == 'success' "
        "&& needs.changes.outputs.backend_changed == 'true' "
        "&& 'mirror.gcr.io/library/postgres:18-bookworm' || '' }}"
    )

    # Execute the workflow shell with controlled pytest outcomes.
    fake_pytest = """
    pytest() {
        for arg in "$@"; do
            case "$arg" in
                --junitxml=*) printf '<testsuites><testsuite>%s</testsuite></testsuites>' \\
                    "$CASE_REPORT" > "${arg#--junitxml=}" ;;
            esac
        done
        return "$PYTEST_EXIT"
    }
    """
    run = subprocess.run(  # nosec B603, B607 - local workflow command with controlled test outcomes
        ["bash", "-c", fake_pytest + step["run"]],
        env={
            **os.environ,
            "RUNNER_TEMP": str(tmp_path),
            "CASE_REPORT": report,
            "PYTEST_EXIT": pytest_exit,
        },
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert run.returncode == expected, run.stderr  # nosec B101


@pytest.mark.parametrize(
    ("mode", "event", "head_repository", "conclusion", "wakes"),
    [
        ("on", "pull_request", "owner/repo", "failure", True),
        ("on", "pull_request", "owner/repo", "cancelled", True),
        ("on", "pull_request", "owner/repo", "success", False),
        ("off", "pull_request", "owner/repo", "failure", False),
        ("on", "push", "owner/repo", "failure", False),
        ("on", "pull_request", "fork/repo", "failure", False),
    ],
)
def test_server_ci_wake_only_handles_this_repository_pr_failures(mode, event, head_repository, conclusion, wakes):
    name = "server-ci-queue-wake.yml"
    assert _triggers(name) == {"workflow_run": {"workflows": ["CI"], "types": ["completed"]}}
    workflow = _wf(name)
    assert workflow["permissions"] == {"actions": "write"}
    job = workflow["jobs"]["wake"]
    assert _evaluate(job["if"], {
        "vars.MERGE_QUEUE": mode,
        "github.event.workflow_run.event": event,
        "github.event.workflow_run.head_repository.full_name": head_repository,
        "github.repository": "owner/repo",
        "github.event.workflow_run.conclusion": conclusion,
    }) is wakes
    assert len(job["steps"]) == 1
    assert "rules/branches/dev" in job["steps"][0]["run"]
    assert '== "Server CI verdict"' in job["steps"][0]["run"]


@pytest.mark.parametrize(
    ("job_id", "step_name", "digest", "budget_minutes"),
    [
        ("global-coverage", "Run global coverage floor",
         "14996dc3ac2432f01223fc7d1df48a0841f228263e5086d53b260edd6dac5178", 30),
        # 45 since TASK-15679: tests/AuthNZ_SQLite took 26 to 28.5 of its 30 minutes before the
        # account-lock tests added about 10.5. The workload (the step's digest) is unchanged.
        ("authnz-coverage", "AuthNZ coverage floor",
         "f9e3f60c9777835ee1ff663d370509a2c3b9ca3f2083908e8bafd91bbdae49f1", 45),
    ],
)
def test_coverage_execution_has_an_independent_budget_and_unchanged_workload(
    job_id, step_name, digest, budget_minutes
):
    """TASK-15637: the two floors must not consume one shared 30-minute budget."""
    jobs = _wf("coverage-required.yml")["jobs"]
    assert job_id in jobs, "Each unchanged coverage execution needs its own runner and budget"
    job = jobs[job_id]
    assert job["timeout-minutes"] == budget_minutes
    assert job["runs-on"] == "ubuntu-latest"
    assert job["needs"] == ["changes"]
    assert not job.get("continue-on-error", False)
    step = _step(job, step_name)
    assert hashlib.sha256(json.dumps(step, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    assert not any(s.get("name") == step_name for s in jobs["coverage-required"]["steps"])
    assert jobs["coverage-required"]["needs"] == ["changes", "global-coverage", "authnz-coverage"]


@pytest.mark.parametrize("job_id", ["global-coverage", "authnz-coverage"])
def test_coverage_children_require_successful_license_and_relevant_change_detection(job_id):
    jobs = _wf("coverage-required.yml")["jobs"]
    assert job_id in jobs
    for row, relevant in product(_in_job_rows(reachable_only=False), (False, True)):
        values = {**row.values, "needs.changes.outputs.coverage_required": str(relevant).lower()}
        expected = row.license_passed == "true" and row.changes == "success" and relevant and not row.cancelled
        assert _evaluate(jobs[job_id]["if"], values, row.cancelled) is expected, (row, relevant)


@pytest.mark.parametrize(
    ("global_result", "authnz_result"),
    product(("success", "failure", "cancelled", "skipped", "timed_out", ""), repeat=2),
)
def test_coverage_rollup_requires_both_actual_executions_to_succeed(global_result, authnz_result):
    gate = _gate("coverage-required.yml")
    matching = [s for s in gate["steps"] if s.get("name") == "Require coverage executions to have passed"]
    assert len(matching) == 1, "The protected result must reject incomplete coverage executions"
    step = matching[0]
    assert step["env"] == {
        "GLOBAL_RESULT": "${{ needs.global-coverage.result }}",
        "AUTHNZ_RESULT": "${{ needs.authnz-coverage.result }}",
    }
    assert not step.get("continue-on-error", False)
    result = subprocess.run(
        ["/bin/bash", "-e", "-o", "pipefail", "-c", step["run"]],
        env={**os.environ, "GLOBAL_RESULT": global_result, "AUTHNZ_RESULT": authnz_result},
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert (result.returncode == 0) is (global_result == authnz_result == "success"), result.stdout


def test_coverage_rollup_keeps_the_existing_irrelevant_change_noop():
    gate = _gate("coverage-required.yml")
    noop = _step(gate, "No-op pass (coverage not required)")
    matching = [s for s in gate["steps"] if s.get("name") == "Require coverage executions to have passed"]
    assert len(matching) == 1
    result = matching[0]
    for relevant in (False, True):
        values = {"needs.changes.outputs.coverage_required": str(relevant).lower()}
        assert _evaluate(result["if"], values) is relevant
        assert _evaluate(noop["if"], values) is (not relevant)


@pytest.mark.parametrize("event", ["pull_request", "workflow_dispatch"])
@pytest.mark.parametrize("relevant", [False, True])
def test_coverage_rollup_reports_cancellation_instead_of_skipping(event, relevant):
    gate = _gate("coverage-required.yml")
    row = GateRow(event, "success", "true", True)
    values = {**row.values, "needs.changes.outputs.coverage_required": str(relevant).lower()}
    assert _evaluate(gate["if"], values, cancelled=True)
    refusal = _step(gate, "Reject cancelled coverage execution")
    assert _evaluate(refusal["if"], values, cancelled=True)
    assert not _evaluate(refusal["if"], values, cancelled=False)
    result = subprocess.run(
        ["/bin/bash", "-e", "-o", "pipefail", "-c", refusal["run"]],
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode != 0
