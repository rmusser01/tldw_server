from __future__ import annotations

import ast
import functools
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/license-first-admission.yml"
CHANGE_DETECTOR_PATH = REPO_ROOT / ".github/actions/detect-required-gate-changes/action.yml"
CHECKOUT_ACTION = "actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd"
OUTPUT_NAMES = ("pr_number", "head_sha", "base_sha", "base_ref", "should_run")
EXPECTED_PERMISSIONS = {
    "actions": "read",
    "contents": "read",
    "pull-requests": "read",
    "statuses": "read",
}


def test_ci_workflow_fits_github_file_limit() -> None:
    workflow = REPO_ROOT / ".github/workflows/ci.yml"
    size = workflow.stat().st_size
    assert size <= 500_000, f"{workflow.name} is {size:,} bytes; GitHub rejects workflows over 500 KB"


@pytest.mark.parametrize(
    ("workflow_name", "profile", "flag"),
    [
        ("backend-required", "backend", "backend_changed"),
        ("frontend-required", "browser", "outbound_browser_changed"),
    ],
)
def test_required_outbound_privacy_fails_closed(workflow_name: str, profile: str, flag: str) -> None:
    """The protected job requires the result of a fresh, non-dev runner when its flag is true."""
    jobs = yaml.safe_load((REPO_ROOT / f".github/workflows/{workflow_name}.yml").read_text())["jobs"]
    worker_name = f"outbound-{profile}"
    job = jobs.get(worker_name)
    assert job is not None, "outbound preparation and verification need a dedicated runner"
    assert worker_name in jobs[workflow_name]["needs"]
    assert "needs" not in job
    assert " ".join(job["if"].split()) == f"{NON_DEV_PR} && inputs.{flag} == 'true'"
    assert job["runs-on"] == "ubuntu-latest"
    assert not job.get("continue-on-error", False)
    checkout, smoke = job["steps"]
    assert checkout["uses"] == CHECKOUT_ACTION
    assert smoke["uses"] == "./.github/actions/outbound-privacy"
    assert smoke["with"] == {"profile": profile}
    assert not smoke.get("continue-on-error", False)
    assert not smoke.get("if")

    steps = jobs[workflow_name]["steps"]
    rollup = next(step for step in steps if step.get("name") == "Require outbound privacy to have passed")
    assert rollup["if"] == NON_DEV_PR
    assert rollup["env"] == {
        "OUTBOUND_DUE": "${{ inputs." + flag + " }}",
        "OUTBOUND_RESULT": "${{ needs." + worker_name + ".result }}",
    }
    for due, result, expected in [
        ("true", "success", 0), ("false", "skipped", 0), ("true", "skipped", 1),
        ("true", "cancelled", 1), ("true", "failure", 1), ("", "skipped", 1),
    ]:
        completed = subprocess.run(  # nosec B603
            ["/bin/bash", "-e", "-c", rollup["run"]],
            env={"OUTBOUND_DUE": due, "OUTBOUND_RESULT": result},
            capture_output=True,
            timeout=5,
            check=False,
        )
        assert completed.returncode == expected, (due, result)


@pytest.mark.parametrize(
    ("step_name", "arguments"),
    [
        ("Prepare outbound image", "-m Helper_Scripts.ci.outbound_isolation prepare browser"),
        ("Verify outbound privacy", "-m Helper_Scripts.ci.outbound_check browser"),
    ],
)
def test_outbound_job_preserves_command_failure(tmp_path: Path, step_name: str, arguments: str) -> None:
    action = REPO_ROOT / ".github/actions/outbound-privacy/action.yml"
    assert action.is_file(), "the fresh runners share the same measured smoke action"
    steps = yaml.safe_load(action.read_text())["runs"]["steps"]
    step = next(step for step in steps if step.get("name") == step_name)
    assert not step.get("continue-on-error", False)

    python = tmp_path / "python"
    python.write_text(
        f'#!/bin/sh\ncase "$*" in "{arguments} --report-dir "*)\n'
        '  printf "%s\\n" "inventory fail (runner/container_timeout)"\n'
        '  exit 37;;\nesac\nexit 99\n'
    )
    python.chmod(0o700)
    timeout = tmp_path / "timeout"
    timeout.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
    timeout.chmod(0o700)
    disk = tmp_path / "df"
    disk.write_text("#!/bin/sh\nprintf 'header\\n/dev/sda 24000 6000 18000 25%% /\\n'\n")
    disk.chmod(0o700)
    summary = tmp_path / "summary"
    result = subprocess.run(  # nosec B603
        ["/bin/bash", "-e", "-o", "pipefail", "-c", step["run"]],
        env={
            "PATH": f"{tmp_path}:{os.defpath}", "RUNNER_TEMP": str(tmp_path),
            "GITHUB_STEP_SUMMARY": str(summary), "OUTBOUND_PROFILE": "browser",
        },
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 37
    if step_name == "Prepare outbound image":
        assert "Lowest sampled free disk" in summary.read_text()
        assert "18000 KiB" in summary.read_text()
    else:
        assert "inventory fail (runner/container_timeout)" in summary.read_text()


ORDINARY_WORKFLOW_NAMES = (
    "actionlint.yml",
    "ci.yml",
    "codeql.yml",
    "e2e-smoke.yml",
    "frontend-ux-gates.yml",
    "jobs-suite.yml",
    "mcp-unified-rc.yml",
    "notes-remediation-targeted.yml",
    "onboarding-docs-gate.yml",
    "pypi-package.yml",
    "required-checks.yml",
    "sbom.yml",
    "ui-characters-harness-tests.yml",
    "ui-design-system-drift-report.yml",
    "ui-dictionaries-tests.yml",
    "ui-playground-quality-gates.yml",
    "ui-research-workspace-parity.yml",
    "ui-watchlists-a11y-gates.yml",
    "ui-watchlists-extension-e2e.yml",
    "ui-watchlists-help-tests.yml",
    "ui-watchlists-scale-gates.yml",
    "ui-worldbooks-tests.yml",
)
# Not ordinary PR workflows. Everything in this file freezes the workflows that run a pull
# request's own code, so that none of them can hold write credentials or skip the license
# audit. The merge queue (TASK-13462, ADR-063) is the opposite kind of workflow: it reacts to a
# PR being armed, disarmed or closed, never to a push of PR code, checks out `dev` only, and
# exists to hold the write credentials the ordinary workflows must not have.
# test_queue_control_workflows_never_run_pull_request_code pins exactly that, and
# test_merge_queue_workflow.py pins the rest of its shape.
QUEUE_CONTROL_WORKFLOWS = ("merge-queue.yml",)
# The one job in an ordinary workflow that may hold write credentials (TASK-13462, ADR-063):
# `queue-tick` wakes the merge queue after its workflow's required gate failed. It is exempt
# from the per-job rules below only in exactly the shape _assert_exact_queue_tick pins: it
# cannot run on the admitted (workflow_run) path or for a fork, nothing depends on it, it checks
# out `dev` rather than the pull request, and it runs one fixed command. A job that is merely
# named queue-tick, or one in a workflow not listed here, fails that assertion.
QUEUE_TICK_GATES = {
    # Since TASK-15788 one orchestrator runs every former gate as a lane, so one tick wakes the queue.
    "required-checks.yml": "all-required",
}
# Workflows that only report a skipped required context on dev PRs. Since TASK-15788 the
# orchestrator's plan keeps coverage, image builds and E2E off dev PRs instead, so none is left.
DEV_STATUS_ONLY: frozenset[str] = frozenset()
NON_DEV_PR = "github.base_ref != 'dev'"
DIRECT_TRIGGER_DIGESTS = {
    "actionlint.yml": "d31daa2c3e010b3a70dcbd640ef24f573bea18619228e7548c50992c54df0e99",
    "ci.yml": "00acac7a886a12db9fe1b5d773f88a50dfcfcf7d58831a671ffa4a641b94817e",
    "codeql.yml": "987f695800c3085392a9a3a6517e875ae19878bb7056fe5c7748688fba86d5f9",
    "e2e-smoke.yml": "3217f7fd56468bc046a71f6b5ee6b0cd98c14254228286578647dcdbfbc631a4",
    "frontend-ux-gates.yml": "e5a8fc8e75cc1b0367a87136b9d591a529d164483105027c4835196841d82242",
    "jobs-suite.yml": "72f0c6e7f6bf537da46b98ccb6221921b444427aaff44d5f4edce4c52d6805d7",
    "mcp-unified-rc.yml": "e0c90813d5bd8f1fad3958a5cab5ea2c2e3fc5096c2aba8687bdfadafb5c3ac9",
    "notes-remediation-targeted.yml": "baa4f56cfa9bfba2e8397428b8cb1610c23e8a6ce1b51692e2ade92b7036f45e",
    "onboarding-docs-gate.yml": "6d43bd6f71ece0d3d05b8c8fd6547363556f33eb93aad4685290d73d4a65c7eb",
    "pypi-package.yml": "62533f52539ef3361d4d7bb6a8eda768f8946ce4c814827ba64408bad740b603",
    "required-checks.yml": "7db6eb5a7220dfce9407101455ac843cb6dcc129d4c1f6d71ef2cef603f113b6",
    "sbom.yml": "584ef309e12bd9290fa3bb9ecd7322181beb50cfcc3d2d871c203e25cf4214e9",
    "ui-characters-harness-tests.yml": "8bf8fec5e9c62d2bf12c0e38894783cedb0b5e08102169f843097e1f8eff433d",
    "ui-design-system-drift-report.yml": "7ffa2977e18ff585fc2c493f7ceef375545c85969c07ccb3d7879935c4c612ec",
    "ui-dictionaries-tests.yml": "ff092c5764169d15ba17d03a9b00cb6c0077d27b655f980fd23d5b82030be06c",
    "ui-playground-quality-gates.yml": "ae1b350e0cf0de932ec84d6082c1e7403644a9592e57815955c4f68170616705",
    "ui-research-workspace-parity.yml": "3dc3e76627c7f264ea785fab2a4c7b18e2330ec877d355b5c0fdb9b641891f34",
    "ui-watchlists-a11y-gates.yml": "78eb7901731093005cec1a47277054888b619b2b8bfb32ca43cf78a8e26a260a",
    "ui-watchlists-extension-e2e.yml": "690889ee6fddfc3861bdab3b27d99f2910a538e0ea7c8f35780a742f81b11ab1",
    "ui-watchlists-help-tests.yml": "de4e73c85841c73d03b3d427ef056e6c65e6f0a71e84603edbb71051782a5e9c",
    "ui-watchlists-scale-gates.yml": "9d6966d8e04a7020eb94921749afd600ebbbfbe281282a242c7e67b581fbd821",
    "ui-worldbooks-tests.yml": "5f24910d2a7d80067cdb0c5a9e377b3ed276e0dddfc8fd359f45f1fec7656eb7",
}
ORIGINAL_JOB_NAMES = {
    "actionlint.yml": ("actionlint",),
    "ci.yml": (
        "http-client-patch-guard",
        "syntax-check",
        "preflight-python-312",
        "shard-coverage",
        "quickstart-dry-run",
        "lint",
        "frontend-lint",
        "wizard-tests",
        "changes",
        "full-suite-linux-312-shards",
        "full-suite-linux-312-summary",
        "full-suite-linux-313-shards",
        "full-suite-linux-313-summary",
        "full-suite-macos-312-shards",
        "full-suite-macos-312-summary",
        "full-suite-windows-312-shards",
        "full-suite-windows-312-summary",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
        "character-chat-rate-limits",
    ),
    "codeql.yml": ("analyze",),
    "e2e-smoke.yml": ("e2e-smoke",),
    "frontend-ux-gates.yml": ("onboarding-gate", "smoke-gate"),
    "jobs-suite.yml": ("jobs-sqlite", "jobs-postgres", "jobs-postgres-coverage"),
    "mcp-unified-rc.yml": ("internal-rc", "portable-stdio"),
    "notes-remediation-targeted.yml": ("notes-ui-remediation", "notes-backend-remediation"),
    "onboarding-docs-gate.yml": ("onboarding-docs-gate",),
    "pypi-package.yml": ("build-and-check",),
    "required-checks.yml": (
        "detect",
        "backend",
        "frontend",
        "security",
        "coverage",
        "e2e",
        "container",
        "e2e-critical",
        "pre-commit",
        "all-required",
        "queue-tick",
        "legacy-backend-required",
        "legacy-security-required",
        "legacy-coverage-required",
        "legacy-frontend-required",
        "legacy-e2e-required",
        "legacy-container-build-check",
        "legacy-e2e-critical",
    ),
    "sbom.yml": ("build-sbom",),
    "ui-characters-harness-tests.yml": ("characters-harness",),
    "ui-design-system-drift-report.yml": ("drift-report",),
    "ui-dictionaries-tests.yml": ("dictionaries-vitest",),
    "ui-playground-quality-gates.yml": ("playground-quality",),
    "ui-research-workspace-parity.yml": ("webui-research-workspace-parity", "extension-research-workspace-parity"),
    "ui-watchlists-a11y-gates.yml": ("watchlists-a11y-gate",),
    "ui-watchlists-extension-e2e.yml": ("watchlists-extension-e2e",),
    "ui-watchlists-help-tests.yml": ("watchlists-help-vitest",),
    "ui-watchlists-scale-gates.yml": ("watchlists-scale-gate",),
    "ui-worldbooks-tests.yml": ("worldbooks-vitest",),
}
ORIGINAL_DEPENDENCIES = {
    ("ci.yml", "full-suite-linux-312-shards"): ("lint", "syntax-check", "changes"),
    ("ci.yml", "full-suite-linux-312-summary"): ("full-suite-linux-312-shards", "changes"),
    ("ci.yml", "full-suite-linux-313-shards"): ("lint", "syntax-check", "changes"),
    ("ci.yml", "full-suite-linux-313-summary"): ("full-suite-linux-313-shards", "changes"),
    ("ci.yml", "full-suite-macos-312-shards"): ("lint", "syntax-check", "changes"),
    ("ci.yml", "full-suite-macos-312-summary"): ("full-suite-macos-312-shards", "changes"),
    ("ci.yml", "full-suite-windows-312-shards"): ("lint", "syntax-check", "changes"),
    ("ci.yml", "full-suite-windows-312-summary"): ("full-suite-windows-312-shards", "changes"),
    ("ci.yml", "full-suite-os-313-release-shards"): ("lint", "syntax-check", "changes"),
    ("ci.yml", "full-suite-windows-313-release-shards"): ("lint", "syntax-check", "changes"),
    ("ci.yml", "character-chat-rate-limits"): ("full-suite-linux-312-summary", "changes"),
    ("jobs-suite.yml", "jobs-postgres"): ("jobs-sqlite",),
    ("jobs-suite.yml", "jobs-postgres-coverage"): ("jobs-postgres",),
    ("required-checks.yml", "backend"): ("detect",),
    ("required-checks.yml", "frontend"): ("detect",),
    ("required-checks.yml", "security"): ("detect",),
    ("required-checks.yml", "coverage"): ("detect",),
    ("required-checks.yml", "e2e"): ("detect",),
    ("required-checks.yml", "container"): ("detect",),
    ("required-checks.yml", "e2e-critical"): ("detect",),
    ("required-checks.yml", "pre-commit"): ("detect",),
    ("required-checks.yml", "all-required"): (
        "detect",
        "backend",
        "frontend",
        "security",
        "coverage",
        "e2e",
        "container",
        "e2e-critical",
        "pre-commit",
    ),
    ("required-checks.yml", "queue-tick"): ("all-required",),
    ("required-checks.yml", "legacy-backend-required"): ("all-required",),
    ("required-checks.yml", "legacy-security-required"): ("all-required",),
    ("required-checks.yml", "legacy-coverage-required"): ("all-required",),
    ("required-checks.yml", "legacy-frontend-required"): ("all-required",),
    ("required-checks.yml", "legacy-e2e-required"): ("all-required",),
    ("required-checks.yml", "legacy-container-build-check"): ("all-required",),
    ("required-checks.yml", "legacy-e2e-critical"): ("all-required",),
}
ALWAYS_ROLLUPS = {
    ("ci.yml", "full-suite-linux-312-summary"),
    ("ci.yml", "full-suite-linux-313-summary"),
    ("ci.yml", "full-suite-macos-312-summary"),
    ("ci.yml", "full-suite-windows-312-summary"),
}
# The seven required gate jobs. Each turns a license wait that was cancelled, failed or negative
# red rather than being skipped, which GitHub would count as satisfied (TASK-13502).
# The required gate: it turns a license wait that was cancelled, failed or negative red rather than
# being skipped, which GitHub would count as satisfied (TASK-13502). Since TASK-15788 it is the
# orchestrator's aggregate; the seven gate jobs it replaced are lanes.
LICENSE_RED_GATES = {
    ("required-checks.yml", "all-required"),
}
DIRECT_ADMISSION_JOBS = ALWAYS_ROLLUPS | LICENSE_RED_GATES
NON_ADMITTED_ROOT_JOBS = {
    ("ci.yml", "preflight-python-312"),
}
BACKEND_CHANGED_JOBS = {
    "full-suite-linux-312-shards",
    "full-suite-linux-312-summary",
    "full-suite-linux-313-shards",
    "full-suite-linux-313-summary",
    "full-suite-macos-312-shards",
    "full-suite-macos-312-summary",
    "full-suite-windows-312-shards",
    "full-suite-windows-312-summary",
    "character-chat-rate-limits",
}
# Too many jobs to run on every PR; main pushes, releases and manual dispatch only.
NON_PR_FULL_SUITE_JOBS = {
    "full-suite-linux-313-shards",
    "full-suite-linux-313-summary",
    "full-suite-macos-312-shards",
    "full-suite-macos-312-summary",
    "full-suite-windows-312-shards",
    "full-suite-windows-312-summary",
}
FETCH_DEPTH_CHECKOUTS = {
    ("ci.yml", "changes"),
    ("onboarding-docs-gate.yml", "onboarding-docs-gate"),
}
CHANGE_CLASSIFIER_OUTPUTS = {
    "ci.yml": {"backend_changed"},
}
CHANGE_CLASSIFIER_JOBS = {(name, "changes") for name in CHANGE_CLASSIFIER_OUTPUTS}
# The workflows whose license wait is a step of their first job, named here, instead of an
# await_license job every other job needs (TASK-15735). Each job a workflow starts after another
# waits in the shared runner queue again, and the wait job cost a whole queue wait for seconds of
# work. Their admission jobs went too: those ran only on workflow_run, which none of them
# triggers on since 6dc0d9d14e.
IN_JOB_LICENSE_WORKFLOWS = {
    "required-checks.yml": "detect",
}
LICENSE_GATE_ACTION_PATH = REPO_ROOT / ".github/actions/license-first-gate/action.yml"
LICENSE_GATE_ENFORCE = "${{ vars.LICENSE_FIRST_CI_ENABLED == 'true' && github.event_name == 'pull_request' }}"
# A step of the first job, and a job after it, that may run only once the wait has passed.
LICENSE_PASSED_STEP = "steps.license.outputs.license_passed == 'true'"
LICENSE_PASSED_JOB = "needs.changes.outputs.license_passed == 'true'"
IN_JOB_LICENSE_REFUSAL = "github.event_name == 'pull_request' && needs.changes.outputs.license_passed != 'true'"
_PR_OR_DISPATCH = "github.event_name == 'pull_request' || github.event_name == 'workflow_dispatch'"
_QUEUE_KICK_GUARD = "github.event.inputs.queue_kick != 'true' || github.ref != 'refs/heads/dev'"
_GUARDED = f"always() && !cancelled() && {NON_DEV_PR} && {LICENSE_PASSED_JOB}"
# Every job of those workflows but queue-tick and queue-kick (pinned whole elsewhere). The first
# job carries only an event filter now. A job after it that does work requires a passed wait
# itself; a required gate deliberately does not, and refuses a wait that did not pass in its first
# step instead, since GitHub counts a skipped required job as satisfied (TASK-13502).
IN_JOB_CONDITIONS: dict[tuple[str, str], str | None] = {
    ("required-checks.yml", "detect"): None,
    **{("required-checks.yml", lane): f"needs.detect.outputs.run_{lane.replace('-', '_')} == 'true'" for lane in (
        "backend", "frontend", "security", "coverage", "e2e", "container", "e2e-critical", "pre-commit",
    )},
    # The aggregate never skips: GitHub counts a skipped required job as satisfied.
    ("required-checks.yml", "all-required"): "always()",
    **{("required-checks.yml", f"legacy-{key}"): (
        f"always() && !cancelled() && needs.all-required.outputs.legacy_{key.replace('-', '_')} != 'pass'"
    ) for key in (
        "backend-required", "security-required", "coverage-required", "frontend-required", "e2e-required",
        "container-build-check", "e2e-critical",
    )},
}


def _load_workflow() -> tuple[dict[str, Any], str]:
    assert WORKFLOW_PATH.exists(), "the reusable admission workflow is missing"
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    return data, text


def _trigger(data: dict[str, Any]) -> dict[str, Any]:
    trigger_key = "on" if "on" in data else True
    trigger = data[trigger_key]
    assert isinstance(trigger, dict)
    return trigger


def _load_ordinary_workflows() -> dict[str, tuple[dict[str, Any], str]]:
    workflows: dict[str, tuple[dict[str, Any], str]] = {}
    for path in sorted((REPO_ROOT / ".github/workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            continue
        trigger = _trigger(data)
        if "pull_request" in trigger and path.name not in QUEUE_CONTROL_WORKFLOWS:
            workflows[path.name] = (data, text)
    return workflows


def _needs(job: dict[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _normalized(expression: object) -> str:
    text = str(expression).strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2]
    return re.sub(r"\s+", "", text)


def _assert_exact_queue_tick(name: str, data: dict[str, Any]) -> None:
    """Pin the whole queue-tick job, so its exemption cannot be widened by editing the job."""
    gate = QUEUE_TICK_GATES[name]
    job = dict(data["jobs"]["queue-tick"])
    assert _normalized(job.pop("if")) == _normalized(
        f"""
        always() && !cancelled() &&
        needs.{gate}.result == 'failure' &&
        (vars.MERGE_QUEUE == 'dry' || vars.MERGE_QUEUE == 'on') &&
        github.event_name == 'pull_request' &&
        github.event.pull_request.head.repo.full_name == github.repository
        """
    ), name
    assert job == {
        "name": "Merge queue tick",
        "needs": [gate],
        "runs-on": "ubuntu-latest",
        "timeout-minutes": 5,
        "permissions": {"actions": "write"},
        "steps": [
            {
                "name": "Wake the merge queue",
                "env": {
                    "GH_TOKEN": "${{ github.token }}",
                    "REPOSITORY": "${{ github.repository }}",
                    "RUN_ID": "${{ github.run_id }}",
                },
                "run": (
                    'gh api -X POST "repos/${REPOSITORY}/actions/workflows/security-required.yml/dispatches" '
                    '-f ref=dev -f "inputs[queue_kick]=true" -f "inputs[wait_run]=${RUN_ID}"'
                ),
            },
        ],
    }, name
    # Nothing may wait on it: it can then never delay a required check or turn it red.
    for other_name, other in data["jobs"].items():
        assert "queue-tick" not in _needs(other), (name, other_name)


def _assert_exact_queue_kick(name: str, data: dict[str, Any]) -> None:
    """Pin the whole queue-kick job: valid only in security-required.yml, and only in this shape."""
    assert name == "security-required.yml", name
    job = dict(data["jobs"]["queue-kick"])
    assert _normalized(job.pop("if")) == _normalized(
        "github.event_name == 'workflow_dispatch' && github.event.inputs.queue_kick == 'true' && "
        "github.ref == 'refs/heads/dev' && (vars.MERGE_QUEUE == 'dry' || vars.MERGE_QUEUE == 'on')"
    ), name
    assert job == {
        "name": "Merge queue kick",
        "runs-on": "ubuntu-latest",
        # A batch watch, the line read with its retries, then one pass (TASK-15790; the budget is added
        # up in test_merge_queue_batch_workflows.py).
        "timeout-minutes": 25,
        "permissions": {
            "contents": "write",
            "pull-requests": "write",
            "actions": "write",
            "checks": "read",
            "statuses": "read",
        },
        # A green batch candidate for queue-land (TASK-15790), or empty.
        "outputs": {"land": "${{ steps.advance.outputs.land }}"},
        "steps": [
            {"name": "Checkout dev", "uses": CHECKOUT_ACTION, "with": {"ref": "dev", "persist-credentials": False}},
            {
                "name": "Advance the queue",
                "id": "advance",
                "env": {
                    "GH_TOKEN": "${{ github.token }}",
                    "MERGE_QUEUE": "${{ vars.MERGE_QUEUE }}",
                    "WAIT_RUN": "${{ github.event.inputs.wait_run }}",
                    "MERGE_QUEUE_BATCH": "${{ vars.MERGE_QUEUE_BATCH }}",
                    "MERGE_QUEUE_BATCH_MAX": "${{ vars.MERGE_QUEUE_BATCH_MAX }}",
                    "MERGE_QUEUE_LANDER": "queue-land",
                },
                "run": "python3 -m Helper_Scripts.ci.merge_queue",
            },
        ],
    }, name
    for other_name, other in data["jobs"].items():
        assert "queue-kick" not in _needs(other) or other_name == "queue-land", (name, other_name)


QUEUE_LAND_APP_TOKEN_ACTION = "actions/create-github-app-token@f418cff399f7aef4c2f0ad47e25ca7a6abbdd6fc"


def _assert_exact_queue_land(name: str, data: dict[str, Any]) -> None:
    """Pin the whole queue-land job (TASK-15790): the one job that holds a secret, the merge queue App's
    key, valid only in security-required.yml, only after a kick on dev, and only in this shape."""
    assert name == "security-required.yml", name
    job = dict(data["jobs"]["queue-land"])
    assert _normalized(job.pop("if")) == _normalized(
        "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/dev' && "
        "vars.MERGE_QUEUE == 'on' && vars.MERGE_QUEUE_BATCH == 'on' && needs.queue-kick.outputs.land != ''"
    ), name
    assert job == {
        "name": "Merge queue land",
        "needs": "queue-kick",
        "runs-on": "ubuntu-latest",
        "timeout-minutes": 10,
        "environment": "merge-queue",
        "permissions": {
            "contents": "read",
            "pull-requests": "read",
            "actions": "read",
            "checks": "read",
            "statuses": "read",
        },
        "steps": [
            {"name": "Checkout dev", "uses": CHECKOUT_ACTION, "with": {"ref": "dev", "persist-credentials": False}},
            {
                "name": "Mint the landing token",
                "id": "app",
                "uses": QUEUE_LAND_APP_TOKEN_ACTION,
                "with": {
                    "client-id": "${{ secrets.MQ_APP_CLIENT_ID }}",
                    "private-key": "${{ secrets.MQ_APP_PRIVATE_KEY }}",
                    "permission-contents": "write",
                },
            },
            {
                "name": "Fast-forward dev to the green candidate",
                "env": {
                    "GH_TOKEN": "${{ github.token }}",
                    "MQ_LAND_TOKEN": "${{ steps.app.outputs.token }}",
                    "CANDIDATE": "${{ needs.queue-kick.outputs.land }}",
                    "MERGE_QUEUE": "${{ vars.MERGE_QUEUE }}",
                    "MERGE_QUEUE_BATCH": "${{ vars.MERGE_QUEUE_BATCH }}",
                },
                "run": "python3 -m Helper_Scripts.ci.merge_queue_batch land",
            },
        ],
    }, name
    for other_name, other in data["jobs"].items():
        assert "queue-land" not in _needs(other), (name, other_name)


def _without_queue_land(name: str, data: dict[str, Any], text: str) -> str:
    """The workflow's text with the pinned queue-land job's secrets taken out, after checking that the
    job is exactly the pinned one: its two secrets are then the only ones the workflow may hold."""
    if name != "security-required.yml":
        return text
    _assert_exact_queue_land(name, data)
    assert text.count("${{ secrets.") == 2, name
    return text.replace("${{ secrets.MQ_APP_CLIENT_ID }}", "").replace("${{ secrets.MQ_APP_PRIVATE_KEY }}", "")


def _assert_fails_when_change_detection_did_not_succeed(name: str, job: dict[str, Any]) -> None:
    """TASK-13462: a skipped required job counts as satisfied, so these gates run and fail instead."""
    # The license refusal also reads CHANGES_RESULT where `changes` runs the wait (TASK-15735), to
    # say which of the two it is; it is pinned by _assert_in_job_refusal, not counted here.
    guards = [
        step for step in job["steps"][:2]
        if "CHANGES_RESULT" in step.get("env", {}) and step.get("name") != "Require the license audit to have passed"
    ]
    assert len(guards) == 1, name
    guard = guards[0]
    assert guard["env"] == {"CHANGES_RESULT": "${{ needs.changes.result }}"}, name
    assert guard.get("if") in (None, "needs.changes.result != 'success'"), name
    assert "::error::" in guard["run"], name
    assert re.search(r"(?m)^\s*exit 1\s*$", guard["run"]), name
    # No later step may run after the guard failed.
    for step in job["steps"]:
        condition = str(step.get("if", ""))
        assert (
            "always()" not in condition
            or "needs.changes.outputs." in condition
            or _normalized(condition) == "always()&&needs.changes.result=='success'"
        ), name
        assert "failure()" not in str(step.get("if", "")), name


def _top_level_conjuncts(expression: object) -> list[str]:
    """Split a normalized condition on the `&&` outside parentheses; [] if it has a top-level `||`."""
    text = _normalized(expression)
    parts, depth, start, index = [], 0, 0, 0
    while index < len(text):
        character = text[index]
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif depth == 0 and text.startswith("||", index):
            return []
        elif depth == 0 and text.startswith("&&", index):
            parts.append(text[start:index])
            start = index + 2
            index += 1
        index += 1
    return parts + [text[start:]]


def _assert_in_job_license_wait(name: str, job: dict[str, Any]) -> None:
    """The license wait is a step of the workflow's first job, and nothing after it runs unless it passed."""
    assert not _needs(job), name
    # What the await_license job held, and nothing more.
    assert job["permissions"] == {"contents": "read", "statuses": "read"}, name
    assert "continue-on-error" not in job, name
    steps = job["steps"]
    gates = [index for index, step in enumerate(steps) if step.get("id") == "license"]
    assert len(gates) == 1, name
    (index,) = gates
    assert steps[index] == {
        "id": "license",
        "name": "Wait for the license audit on this PR head",
        "timeout-minutes": 20,
        "uses": "./.github/actions/license-first-gate",
        "with": {"enforce": LICENSE_GATE_ENFORCE},
    }, name
    # Only the checkout the action is read from comes first.
    assert index == 1 and str(steps[0].get("uses", "")).startswith("actions/checkout@"), name
    for step in steps[index + 1:]:
        condition = step.get("if", "")
        assert _normalized(LICENSE_PASSED_STEP) in _top_level_conjuncts(condition), (name, step.get("name"))
        # A status function could run it after the wait failed, and continue-on-error could hide that.
        # The one exception is the classifier: it fails open, so that a diff it cannot compute runs
        # every lane, and its outcome is read by the plan (TASK-15788).
        assert not re.search(r"\b(always|failure|cancelled)\(\)", str(condition)), (name, step.get("name"))
        if step.get("id") != "detect":
            assert "continue-on-error" not in step, (name, step.get("name"))
    assert job["outputs"]["license_passed"] == "${{ steps.license.outputs.license_passed }}", name


def _assert_aggregate_refuses(name: str, job_name: str, job: dict[str, Any]) -> None:
    """The orchestrator's aggregate refuses a wait that did not pass, and a detect that did not finish.

    It judges `needs` in one script (test_required_checks_workflow.py executes it). A detect job that
    ended before its wait reported is change detection not finishing; only a detect that succeeded
    with a negative verdict is a licence failure (it runs only for pull requests). Both fail it, and it
    never skips.
    """
    assert job["if"] == "always()", (name, job_name)
    assert job["needs"][0] == IN_JOB_LICENSE_WORKFLOWS[name], (name, job_name)
    script = job["steps"][0]["run"]
    for needle in (
        'if detect.get("result") != "success":',
        'if outputs.get("license_passed") != "true":',
        "License audit did not pass for this PR head",
        "Change detection (the 'detect' job, which runs the license wait) ended as",
        "sys.exit(1 if errors else 0)",
    ):
        assert needle in script, (name, job_name, needle)


def _assert_in_job_refusal(name: str, job_name: str, job: dict[str, Any]) -> None:
    """The required gate's first step refuses a wait that did not pass, and says which way it failed.

    `changes` runs the wait, so a `changes` that ended before the wait reported (a failed checkout,
    a lost runner, a crashed or timed-out wait) leaves no verdict. That is reported as change
    detection not finishing, even with LICENSE_FIRST_CI_ENABLED unset; only a `changes` that
    succeeded with a negative verdict is called a licence failure. Both fail the gate.
    """
    refusal = job["steps"][0]
    assert refusal["name"] == "Require the license audit to have passed", (name, job_name)
    assert _normalized(refusal["if"]) == _normalized(IN_JOB_LICENSE_REFUSAL), (name, job_name)
    assert refusal["env"] == {"CHANGES_RESULT": "${{ needs.changes.result }}"}, (name, job_name)
    assert re.search(r"(?m)^\s*exit 1\s*$", refusal["run"]), (name, job_name)
    for changes_result in ("success", "failure", "cancelled", "skipped", ""):
        done = subprocess.run(  # nosec B603 B607 - the workflow's own refusal script
            ["bash", "-e", "-c", refusal["run"]],
            env={**os.environ, "CHANGES_RESULT": changes_result},
            capture_output=True, text=True, timeout=10, check=False,
        )
        assert done.returncode == 1 and done.stdout.startswith("::error::"), (name, job_name, changes_result)
        if changes_result == "success":
            assert "License audit did not pass for this PR head" in done.stdout, (name, job_name)
        else:
            assert f"ended as '{changes_result}' before the wait reported a verdict" in done.stdout, (name, job_name)
            assert "licence policy" not in done.stdout, (name, job_name, changes_result)


def _admission_job(data: dict[str, Any]) -> dict[str, Any]:
    assert set(data["jobs"]) == {"admission"}
    return data["jobs"]["admission"]


def _unquoted_shell_expansions(script: str) -> list[str]:
    expansions: list[str] = []
    pattern = re.compile(r"\$(?:\{[^}]+\}|\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)")
    in_single_quote = False
    for line in script.splitlines():
        visible = []
        for character in line:
            if character == "'":
                in_single_quote = not in_single_quote
                visible.append(" ")
            else:
                visible.append(" " if in_single_quote else character)
        visible_line = "".join(visible)
        for match in pattern.finditer(visible_line):
            prefix = visible_line[: match.start()]
            unescaped_double_quotes = len(re.findall(r'(?<!\\)"', prefix))
            if unescaped_double_quotes % 2 == 0:
                expansions.append(match.group())
    return expansions


def test_ordinary_pr_workflow_inventory_and_direct_triggers_are_frozen() -> None:
    workflows = _load_ordinary_workflows()
    assert tuple(workflows) == ORDINARY_WORKFLOW_NAMES
    assert set(DIRECT_TRIGGER_DIGESTS) == set(ORDINARY_WORKFLOW_NAMES)

    for name, (data, _) in workflows.items():
        direct_trigger = dict(_trigger(data))
        direct_trigger.pop("workflow_run", None)
        encoded = json.dumps(direct_trigger, sort_keys=True, separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == DIRECT_TRIGGER_DIGESTS[name], name


def test_design_system_drift_report_is_advisory_and_retains_failure_evidence() -> None:
    path = REPO_ROOT / ".github/workflows/ui-design-system-drift-report.yml"
    assert path.exists(), "the advisory drift workflow is missing"  # nosec B101 - regression assertion
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(_trigger(data)) == {"pull_request", "workflow_dispatch"}  # nosec B101 - regression assertion
    assert data["permissions"] == {"contents": "read"}  # nosec B101 - regression assertion
    job = data["jobs"]["drift-report"]
    assert job["name"] == "UI Design-System Drift Report"  # nosec B101 - regression assertion
    assert job["continue-on-error"] is True  # nosec B101 - regression assertion
    assert job["timeout-minutes"] == 20  # nosec B101 - regression assertion
    assert job["permissions"] == {"contents": "read"}  # nosec B101 - regression assertion
    assert _needs(job) == ["admission", "await_license"]  # nosec B101 - regression assertion
    assert job["env"]["SKIP_WXT_PREPARE"] == "1"  # nosec B101 - regression assertion
    steps = job["steps"]
    checkout = steps[0]
    assert checkout["uses"] == CHECKOUT_ACTION  # nosec B101 - regression assertion
    assert checkout["with"]["persist-credentials"] is False  # nosec B101 - regression assertion
    node = next(step for step in steps if step.get("uses", "").startswith("actions/setup-node@"))
    assert node["with"]["node-version"] == "24"  # nosec B101 - regression assertion
    bun = next(step for step in steps if step.get("uses") == "oven-sh/setup-bun@v2")
    assert bun["with"]["bun-version"] == "1.3.2"  # nosec B101 - regression assertion
    install = next(step for step in steps if step.get("name") == "Install workspace dependencies")
    assert (install["working-directory"], install["run"]) == (  # nosec B101 - regression assertion
        "apps", "bun install --frozen-lockfile",
    )
    scan = next(step for step in steps if step.get("id") == "drift")
    assert scan["working-directory"] == "apps/packages/ui"  # nosec B101 - regression assertion
    assert scan["continue-on-error"] is True  # nosec B101 - regression assertion
    assert scan["run"] == (  # nosec B101 - regression assertion
        'bun run report:design-system-drift --output "$RUNNER_TEMP/tldw-design-system-drift.json"'
    )
    upload = next(step for step in steps if step.get("name") == "Upload drift report")
    assert upload["if"] == "always()"  # nosec B101 - regression assertion
    assert upload["uses"] == "actions/upload-artifact@v7"  # nosec B101 - regression assertion
    assert upload["with"] == {  # nosec B101 - regression assertion
        "name": "ui-design-system-drift-${{ github.event.pull_request.head.sha || github.sha }}",
        "path": "${{ runner.temp }}/tldw-design-system-drift.json",
        "if-no-files-found": "warn",
    }
    summary = next(step for step in steps if step.get("name") == "Publish drift summary")
    assert summary["if"] == "always()"  # nosec B101 - regression assertion
    assert "GITHUB_STEP_SUMMARY" in summary["run"]  # nosec B101 - regression assertion
    assert "./apps/packages/ui/scripts/design-system-drift-report.mjs" in summary["run"]  # nosec B101 - regression assertion
    assert "formatDriftSummary(report, { limit: 25, reportPath })" in summary["run"]  # nosec B101 - regression assertion
    failure = steps[-1]
    assert _normalized(failure["if"]) == _normalized(  # nosec B101 - regression assertion
        "always() && steps.drift.outcome == 'failure'"
    )
    assert failure["run"] == "exit 1"  # nosec B101 - regression assertion
    assert steps.index(scan) < steps.index(upload) < steps.index(summary) < len(steps) - 1  # nosec B101 - regression assertion
    assert not any(  # nosec B101 - regression assertion
        "drift-report" in _needs(candidate)
        for workflow, _ in _load_ordinary_workflows().values()
        for candidate in workflow["jobs"].values()
    )


@pytest.mark.parametrize("report_state", ["missing", "complete", "incomplete", "malformed"])
def test_design_system_drift_summary_preserves_scan_status(tmp_path: Path, report_state: str) -> None:
    path = REPO_ROOT / ".github/workflows/ui-design-system-drift-report.yml"
    assert path.exists(), "the advisory drift workflow is missing"  # nosec B101 - regression assertion
    steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["drift-report"]["steps"]
    summary = next(step for step in steps if step.get("name") == "Publish drift summary")
    report_path = tmp_path / "tldw-design-system-drift.json"
    summary_path = tmp_path / "step-summary"
    if report_state != "missing":
        report_path.write_text(
            "{" if report_state == "malformed" else json.dumps({"status": report_state}),
            encoding="utf-8",
        )
    module = tmp_path / "apps/packages/ui/scripts/design-system-drift-report.mjs"
    module.parent.mkdir(parents=True)
    module.write_text(
        "export function formatDriftSummary(report, options) {\n"
        "  if (options.limit !== 25) throw new Error('wrong summary limit');\n"
        "  return `Status: ${report.status}; report: ${options.reportPath}\\n`;\n"
        "}\n",
        encoding="utf-8",
    )
    result = subprocess.run(  # nosec B603 B607 - execute the repository workflow under test
        ["bash", "-e", "-o", "pipefail", "-c", summary["run"]],
        cwd=tmp_path,
        env={**os.environ, "RUNNER_TEMP": str(tmp_path), "GITHUB_STEP_SUMMARY": str(summary_path)},
        capture_output=True, text=True, timeout=10, check=False,
    )
    text = summary_path.read_text(encoding="utf-8")
    if report_state == "missing":
        assert result.returncode == 0, result.stderr  # nosec B101 - regression assertion
        assert "scan did not produce a report" in text  # nosec B101 - regression assertion
        assert "setup/scan steps" in text  # nosec B101 - regression assertion
    elif report_state == "malformed":
        assert result.returncode != 0  # nosec B101 - regression assertion
        assert "could not be summarized" in text  # nosec B101 - regression assertion
    else:
        assert result.returncode == 0, result.stderr  # nosec B101 - regression assertion
        assert text == f"Status: {report_state}; report: {report_path}\n"  # nosec B101 - regression assertion


def test_queue_control_workflows_never_run_pull_request_code() -> None:
    """The exemption above is only sound while these workflows cannot execute PR-controlled code."""
    assert QUEUE_CONTROL_WORKFLOWS == ("merge-queue.yml",)
    for name in QUEUE_CONTROL_WORKFLOWS:
        text = (REPO_ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        trigger = _trigger(data)
        # Arm, disarm and close carry no new PR code; a push to dev is already-merged code.
        assert trigger == {
            "pull_request": {
                "types": ["auto_merge_enabled", "auto_merge_disabled", "closed"],
                "branches": ["dev"],
            },
            "push": {"branches": ["dev"]},
        }, name
        assert "${{ secrets." not in text, name
        assert "write" not in data.get("permissions", {}).values(), name
        for job_name, job in data["jobs"].items():
            assert "uses" not in job, (name, job_name)
            checkouts = [
                step for step in job["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")
            ]
            assert len(checkouts) == 1, (name, job_name)
            assert checkouts[0]["uses"] == CHECKOUT_ACTION, (name, job_name)
            assert checkouts[0]["with"] == {"ref": "dev", "persist-credentials": False}, (name, job_name)
            for step in job["steps"]:
                # No PR-controlled value may reach a shell or an action input.
                assert "github.event.pull_request" not in json.dumps(step), (name, job_name, step.get("name"))
                assert "github.head_ref" not in json.dumps(step), (name, job_name, step.get("name"))
                if "run" in step:
                    assert step["run"].strip() == "python3 -m Helper_Scripts.ci.merge_queue", (name, job_name)


def test_all_ordinary_workflows_keep_the_pr_license_wait() -> None:
    for name, (data, _) in _load_ordinary_workflows().items():
        assert "workflow_run" not in _trigger(data), name

        if name in IN_JOB_LICENSE_WORKFLOWS:
            # The wait is a step of the first job (TASK-15735), and no job of its own remains.
            assert not {"admission", "await_license"} & set(data["jobs"]), name
            assert "license-first-a" not in json.dumps(data), name
            _assert_in_job_license_wait(name, data["jobs"][IN_JOB_LICENSE_WORKFLOWS[name]])
            continue

        wait_condition = "github.event_name == 'pull_request'"
        if name in DEV_STATUS_ONLY:
            wait_condition += f" && {NON_DEV_PR}"
        expected_await = {
            "if": wait_condition,
            "uses": "./.github/workflows/license-first-await.yml",
            "permissions": {"contents": "read", "statuses": "read"},
        }
        assert data["jobs"]["await_license"] == expected_await, name

        admission = data["jobs"]["admission"]
        await_license = data["jobs"]["await_license"]
        assert (admission, await_license) == ({  # nosec B101 - regression assertion
            "if": (
                "vars.LICENSE_FIRST_CI_ENABLED == 'true' && "
                "github.event_name == 'workflow_run' && "
                "github.event.workflow_run.conclusion == 'success'"
            ),
            "uses": "./.github/workflows/license-first-admission.yml",
            "with": {"workflow_file": name},
            "permissions": EXPECTED_PERMISSIONS,
        }, expected_await), name


@pytest.mark.parametrize(
    ("state", "context", "api_failed", "expected"),
    [
        ("success", "frontend-license-policy/trusted/dev", False, "true"),
        ("failure", "frontend-license-policy/trusted/dev", False, "false"),
        ("error", "frontend-license-policy/trusted/dev", False, "false"),
        ("pending", "frontend-license-policy/trusted/dev", False, "false"),
        ("success", "frontend-license-policy/trusted/main", False, "false"),
        ("success", "frontend-license-policy/trusted/dev", True, "false"),
    ],
)
def test_pr_await_requires_successful_exact_head_and_base_status(
    tmp_path: Path, state: str, context: str, api_failed: bool, expected: str,
) -> None:
    """Execute the wait script: missing, wrong-base and API errors cannot admit PR work."""
    step = _license_gate_step()
    assert step["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
    assert step["env"]["CONTEXT"] == "frontend-license-policy/trusted/${{ github.base_ref }}"
    output = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-c", """
          gh() {
            [[ "$*" == 'api repos/owner/repo/commits/exact-pr-head/status' ]] || return 2
            [[ "$API_FAILED" != true ]] || return 1
            printf '%s' "$STATUS_PAYLOAD"
          }
          sleep() { :; }
        """ + step["run"]],
        env={
            **os.environ,
            "GITHUB_REPOSITORY": "owner/repo",
            "HEAD_SHA": "exact-pr-head",
            "CONTEXT": "frontend-license-policy/trusted/dev",
            "ENFORCE": "true",
            "GITHUB_OUTPUT": str(output),
            "STATUS_PAYLOAD": json.dumps({"statuses": [{"context": context, "state": state}]}),
            "API_FAILED": str(api_failed).lower(),
        },
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert output.read_text().splitlines() == [f"license_passed={expected}"], result.stdout


def _license_gate_step() -> dict[str, Any]:
    action = yaml.safe_load(LICENSE_GATE_ACTION_PATH.read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite"
    (step,) = action["runs"]["steps"]
    return step


@pytest.mark.parametrize(
    ("enforce", "expected"),
    [("false", "true"), ("", "false"), ("True", "false"), ("1", "false")],
)
def test_license_gate_passes_at_once_only_when_ordering_does_not_apply(
    tmp_path: Path, enforce: str, expected: str,
) -> None:
    """'false' passes without asking GitHub, as a skipped await_license job did; anything but
    'true' or 'false' (a caller that forgot the input) fails closed instead of admitting the gates."""
    step = _license_gate_step()
    assert step["env"]["ENFORCE"] == "${{ inputs.enforce }}"
    output = tmp_path / "github-output"
    subprocess.run(
        ["bash", "-c", "gh() { echo unexpected gh call >&2; return 2; }\n" + step["run"]],
        env={**os.environ, "GITHUB_REPOSITORY": "owner/repo", "HEAD_SHA": "exact-pr-head",
             "CONTEXT": "frontend-license-policy/trusted/dev", "ENFORCE": enforce,
             "GITHUB_OUTPUT": str(output)},
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert output.read_text().splitlines() == [f"license_passed={expected}"]


def test_license_gate_action_has_its_exact_interface() -> None:
    action = yaml.safe_load(LICENSE_GATE_ACTION_PATH.read_text(encoding="utf-8"))
    assert set(action) == {"name", "description", "inputs", "outputs", "runs"}
    assert set(action["inputs"]) == {"enforce"} and action["inputs"]["enforce"]["required"] is True
    assert action["outputs"]["license_passed"]["value"] == "${{ steps.wait.outputs.license_passed }}"
    step = _license_gate_step()
    assert (step["id"], step["shell"]) == ("wait", "bash")
    assert step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
        "CONTEXT": "frontend-license-policy/trusted/${{ github.base_ref }}",
        "ENFORCE": "${{ inputs.enforce }}",
    }
    # Every exit is a pass with a verdict; a crash or a timeout fails the step, and with it the job.
    assert not re.search(r"(?m)^\s*exit [1-9]", step["run"])
    assert "continue-on-error" not in step


def test_license_wait_has_one_implementation() -> None:
    """The polling script exists once: in the action, which license-first-await.yml runs as a job."""
    marker = 'commits/${HEAD_SHA}/status'
    holders = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in [*(REPO_ROOT / ".github/workflows").glob("*.yml"), *(REPO_ROOT / ".github/actions").rglob("*.yml")]
        if marker in path.read_text(encoding="utf-8")
    )
    assert holders == [".github/actions/license-first-gate/action.yml"]

    data = yaml.safe_load((REPO_ROOT / ".github/workflows/license-first-await.yml").read_text(encoding="utf-8"))
    assert _trigger(data) == {"workflow_call": {"outputs": {"license_passed": {
        "description": "Whether the license audit succeeded for this PR head.",
        "value": "${{ jobs.await.outputs.license_passed }}",
    }}}}
    assert data["permissions"] == {"contents": "read", "statuses": "read"}
    assert data["jobs"] == {"await": {
        "runs-on": "ubuntu-latest",
        "timeout-minutes": 20,
        "outputs": {"license_passed": "${{ steps.wait.outputs.license_passed }}"},
        "steps": [
            {
                "name": "Checkout the license gate",
                "uses": CHECKOUT_ACTION,
                "with": {
                    "ref": "${{ github.sha }}",
                    "sparse-checkout": ".github/actions/license-first-gate",
                    "persist-credentials": False,
                },
            },
            {
                "id": "wait",
                "name": "Wait for the license audit on this PR head",
                "uses": "./.github/actions/license-first-gate",
                # Its callers run it on the pull_request path only (pinned above).
                "with": {"enforce": "${{ vars.LICENSE_FIRST_CI_ENABLED == 'true' }}"},
            },
        ],
    }}


def _lane_gated_by_the_plan(condition: object) -> bool:
    """A lane of the orchestrator runs only when detect's plan selected it, and the plan is written
    only once the license wait passed: an unset `run_<lane>` is not 'true'."""
    return bool(re.fullmatch(r"needs\.detect\.outputs\.run_[a-z0-9_]+=='true'", _normalized(condition)))


def test_in_job_license_wait_gates_every_later_job() -> None:
    """In the workflows that wait inside their first job, every job after it either runs only on what
    that job decided after a passed wait, or is the required gate, which refuses one that did not
    pass (TASK-15735, TASK-15788). The transition jobs follow the gate's verdict."""
    workflows = _load_ordinary_workflows()
    for name, first in IN_JOB_LICENSE_WORKFLOWS.items():
        jobs = workflows[name][0]["jobs"]
        _assert_in_job_license_wait(name, jobs[first])
        plan = next(step for step in jobs[first]["steps"] if step.get("id") == "plan")
        assert _normalized(plan["if"]) == _normalized(LICENSE_PASSED_STEP), name
        for job_name, job in jobs.items():
            if job_name in {first, "queue-tick", "queue-kick"}:
                continue
            if (name, job_name) in LICENSE_RED_GATES:
                _assert_aggregate_refuses(name, job_name, job)
            elif job_name.startswith("legacy-"):
                assert _needs(job) == ["all-required"], (name, job_name)
            else:
                assert _needs(job) == [first], (name, job_name)
                assert _lane_gated_by_the_plan(job["if"]), (name, job_name)


def test_pre_commit_keeps_its_ten_minute_budget_for_the_hooks() -> None:
    """Since TASK-15788 pre-commit is a lane of the orchestrator, which holds the license wait. The
    hooks keep their own 10-minute cap; the job's 15 add the CI/backlog contract tests."""
    job = yaml.safe_load((REPO_ROOT / ".github/workflows/pre-commit.yml").read_text())["jobs"]["run-pre-commit"]
    assert job["timeout-minutes"] == 15
    timeouts = {step.get("name") or step.get("uses"): step.get("timeout-minutes") for step in job["steps"]}
    assert timeouts["Run pre-commit"] == 10
    assert "Wait for the license audit on this PR head" not in timeouts


def test_runner_roots_cannot_bypass_admission_and_checkouts_are_immutable() -> None:
    checkout_count = 0
    admission_clause = (
        """
        always() && !cancelled() &&
        (
          (
            github.event_name == 'workflow_run' &&
            needs.admission.result == 'success' &&
            needs.admission.outputs.should_run == 'true'
          ) ||
          (
            github.event_name != 'workflow_run' &&
            (
              needs.await_license.result == 'skipped' ||
              needs.await_license.outputs.license_passed == 'true'
            )
          )
        )
        """
    )
    event_ref = (
        "${{ github.event.workflow_run.pull_requests[0].head.sha || "
        "github.event.pull_request.head.sha || github.sha }}"
    )
    admission_ref = (
        "${{ needs.admission.outputs.head_sha || "
        "github.event.workflow_run.pull_requests[0].head.sha || "
        "github.event.pull_request.head.sha || github.sha }}"
    )
    classifier_ref = (
        "${{ needs.admission.outputs.head_sha || "
        "github.event.workflow_run.pull_requests[0].head.sha || github.sha }}"
    )
    release = "needs.changes.outputs.tier == 'release'"
    backend_changed = (
        "needs.changes.outputs.tier == 'nightly' || "
        "needs.changes.outputs.tier == 'release'"
    )
    frontend_conditions = {
        "critical": (
            "(github.event_name == 'pull_request' || "
            "github.event_name == 'workflow_run') || "
            "(github.event_name == 'workflow_dispatch' && "
            "(github.event.inputs.tier == 'critical' || github.event.inputs.tier == 'all-tiers'))"
        ),
        "features": (
            "github.event_name == 'workflow_dispatch' && "
            "contains(fromJSON('[\"features\",\"all-tiers\"]'), github.event.inputs.tier)"
        ),
        "admin": (
            "github.event_name == 'workflow_dispatch' && "
            "contains(fromJSON('[\"admin\",\"all-tiers\"]'), github.event.inputs.tier)"
        ),
        "changes": None,
        # Pull requests (path-scoped inside the job) and the all-tiers dispatch.
        "ux-regression": (
            "(github.event_name == 'pull_request' || "
            "github.event_name == 'workflow_run') || "
            "(github.event_name == 'workflow_dispatch' && "
            "github.event.inputs.tier == 'all-tiers')"
        ),
    }
    # Replaces the old pull_request `paths:` filter. A dispatch always runs; a `changes` that did
    # not succeed runs the tier too, and `critical`'s guard step then turns it red.
    frontend_relevance = (
        "github.event_name == 'workflow_dispatch' || "
        "needs.changes.result != 'success' || "
        "needs.changes.outputs.backend_changed == 'true' || "
        "needs.changes.outputs.e2e_changed == 'true'"
    )

    for name, (data, _) in _load_ordinary_workflows().items():
        jobs = data["jobs"]
        backend_direct = name == "backend-required.yml"
        # The license wait is a step of the first job (TASK-15735): no gate jobs remain.
        in_job = name in IN_JOB_LICENSE_WORKFLOWS
        additional = {
            "light-backend", "server-ci-verdict", "release-package", "release-qualified",
        } if name == "ci.yml" else set()
        assert set(jobs) == set(ORIGINAL_JOB_NAMES[name]) | additional | (
            set() if in_job else {"admission", "await_license"}
        ), name
        for job_name in ORIGINAL_JOB_NAMES[name]:
            job = jobs[job_name]
            needs = _needs(job)
            original_needs = ORIGINAL_DEPENDENCIES.get((name, job_name), ())
            assert tuple(
                dependency for dependency in needs if dependency not in {"admission", "await_license"}
            ) == original_needs
            # The two gates travel together: a job that honours admission must also
            # wait for the license verdict, or the pull_request path runs it unordered.
            if in_job:
                assert not {"admission", "await_license"} & set(needs), (name, job_name)
            else:
                assert ("admission" in needs) == ("await_license" in needs), (name, job_name)

            if job_name == "queue-tick":
                # Exempt from the admission and checkout rules below, and not counted among
                # the pull-request checkouts: pinned whole instead.
                _assert_exact_queue_tick(name, data)
                continue
            if job_name == "queue-kick":
                _assert_exact_queue_kick(name, data)
                continue
            if job_name == "queue-land":
                _assert_exact_queue_land(name, data)
                continue

            root = not original_needs
            directly_guarded = (name, job_name) in DIRECT_ADMISSION_JOBS
            non_admitted_root = (name, job_name) in NON_ADMITTED_ROOT_JOBS
            if in_job:
                condition = job.get("if")
                expected_in_job = IN_JOB_CONDITIONS[(name, job_name)]
                if expected_in_job is None:
                    assert condition is None, (name, job_name)
                else:
                    assert _normalized(condition) == _normalized(expected_in_job), (name, job_name)
                if job_name == IN_JOB_LICENSE_WORKFLOWS[name]:
                    _assert_in_job_license_wait(name, job)
                elif (name, job_name) in LICENSE_RED_GATES:
                    _assert_aggregate_refuses(name, job_name, job)
                elif not job_name.startswith("legacy-"):
                    assert _lane_gated_by_the_plan(condition), (name, job_name)
            elif root or directly_guarded:
                if non_admitted_root:
                    assert "admission" not in needs, (name, job_name)
                    assert "await_license" not in needs, (name, job_name)
                    assert job.get("if") is None, (name, job_name)
                    continue
                assert needs.count("admission") == 1, (name, job_name)
                assert needs.count("await_license") == 1, (name, job_name)
                extra_condition = None
                if name == "frontend-e2e-tiers.yml":
                    extra_condition = frontend_conditions[job_name]
                elif name == "ci.yml" and job_name in NON_PR_FULL_SUITE_JOBS:
                    extra_condition = release
                elif name == "ci.yml" and job_name in BACKEND_CHANGED_JOBS:
                    extra_condition = backend_changed
                elif (name, job_name) == ("backend-required.yml", "non-utc-tests"):
                    extra_condition = (
                        "needs.changes.result == 'success' && "
                        "needs.changes.outputs.backend_changed == 'true'"
                    )
                elif (name, job_name) == ("backend-required.yml", "chacha-owner-isolation"):
                    extra_condition = (
                        "needs.changes.result == 'success' && "
                        "needs.changes.outputs.backend_changed == 'true' && "
                        "needs.changes.outputs.chacha_owner_scope_changed == 'true'"
                    )
                elif (name, job_name) == ("backend-required.yml", "rag-pipeline"):
                    extra_condition = (
                        "needs.changes.result == 'success' && "
                        "needs.changes.outputs.backend_changed == 'true' && "
                        "needs.changes.outputs.rag_pipeline_changed == 'true'"
                    )
                elif (name, job_name) == ("backend-required.yml", "chat-executors"):
                    extra_condition = (
                        "needs.changes.result == 'success' && "
                        "needs.changes.outputs.backend_changed == 'true' && "
                        "needs.changes.outputs.chat_executors_changed == 'true'"
                    )
                elif name == "coverage-required.yml" and job_name in {"global-coverage", "authnz-coverage"}:
                    extra_condition = (
                        "needs.changes.result == 'success' && "
                        "needs.changes.outputs.coverage_required == 'true'"
                    )
                elif (name, job_name) == ("frontend-required.yml", "frontend-unit-tests"):
                    extra_condition = (
                        "needs.changes.result == 'success' && "
                        "needs.changes.outputs.tldw_frontend_changed == 'true'"
                    )
                elif job_name in {"outbound-backend", "outbound-browser"}:
                    flag = "backend_changed" if backend_direct else "outbound_browser_changed"
                    extra_condition = f"needs.changes.result == 'success' && needs.changes.outputs.{flag} == 'true'"
                # The gates with a `changes` job carry no `needs.changes.result == 'success'`
                # term (TASK-13462): they run whenever change detection was started and fail
                # in a guard step if it did not succeed, instead of being skipped.
                if (name, job_name) in LICENSE_RED_GATES and name != "container-build-check.yml":
                    _assert_fails_when_change_detection_did_not_succeed(name, job)
                expected_condition = admission_clause
                if (name, job_name) in LICENSE_RED_GATES:
                    # A required gate must report a license wait that did not pass as failure,
                    # even when the changes job was not admitted (TASK-13502).
                    expected_condition = """
                        always() && !cancelled() && (
                          (github.event_name == 'workflow_run' &&
                           needs.admission.result == 'success' &&
                           needs.admission.outputs.should_run == 'true') ||
                          (github.event_name != 'workflow_run' &&
                           (needs.await_license.result == 'skipped' ||
                            needs.await_license.outputs.license_passed == 'true')) ||
                          (github.event_name != 'workflow_run' &&
                           needs.await_license.result != 'skipped' &&
                           needs.await_license.outputs.license_passed != 'true')
                        )
                    """
                    refusal = job["steps"][0]
                    assert _normalized(refusal["if"]) == _normalized(
                        "github.event_name != 'workflow_run' && "
                        "needs.await_license.result != 'skipped' && "
                        "needs.await_license.outputs.license_passed != 'true'"
                    )
                    assert re.search(r"(?m)^\s*exit 1\s*$", refusal["run"])
                if extra_condition:
                    expected_condition += f" && ({extra_condition})"
                if (name, job_name) == ("coverage-required.yml", "coverage-required"):
                    expected_condition = expected_condition.replace("always() && !cancelled() &&", "always() &&", 1)
                if name == "frontend-e2e-tiers.yml" and job_name in {"critical", "features", "admin"}:
                    expected_condition += f" && ({frontend_relevance})"
                if name == "security-required.yml" and job_name in ("changes", "security-required"):
                    # A queue kick runs no gate job (spec 4.6 of the 2026-10-11 merge-queue redesign);
                    # every other event takes the condition unchanged.
                    expected_condition = expected_condition.replace(
                        "always() && !cancelled() &&",
                        "always() && !cancelled() && "
                        "(github.event.inputs.queue_kick != 'true' || github.ref != 'refs/heads/dev') &&",
                        1,
                    )
                if (
                    name in DEV_STATUS_ONLY
                    or (backend_direct and job_name in {
                        "non-utc-tests", "chacha-owner-isolation", "rag-pipeline", "chat-executors",
                    })
                    or (name, job_name) == ("frontend-required.yml", "frontend-unit-tests")
                ):
                    prefix = "always() &&" if (name, job_name) == (
                        "coverage-required.yml", "coverage-required",
                    ) else "always() && !cancelled() &&"
                    expected_condition = expected_condition.replace(
                        prefix, f"{prefix} {NON_DEV_PR} &&", 1,
                    )
                assert _normalized(job.get("if")) == _normalized(expected_condition), (name, job_name)
            else:
                assert "admission" not in needs, (name, job_name)
                assert "await_license" not in needs, (name, job_name)
                # admission is skipped outside workflow_run, and an implicit success()
                # skips a job with any skipped ancestor. Downstream jobs must opt out with
                # always() and check each direct dependency themselves, or they silently
                # never run on pull_request/push (the full-suite shards did exactly that).
                dependencies_succeeded = "always() && !cancelled() && " + " && ".join(
                    f"needs.{dependency}.result == 'success'" for dependency in needs
                )
                if name == "ci.yml" and (
                    job_name in NON_PR_FULL_SUITE_JOBS
                    or job_name in {
                        "full-suite-os-313-release-shards",
                        "full-suite-windows-313-release-shards",
                    }
                ):
                    assert _normalized(job.get("if")) == _normalized(
                        f"{dependencies_succeeded} && {release}"
                    ), (name, job_name)
                elif name == "ci.yml" and job_name in BACKEND_CHANGED_JOBS:
                    assert _normalized(job.get("if")) == _normalized(
                        f"{dependencies_succeeded} && ({backend_changed})"
                    ), (name, job_name)
                elif name == "frontend-required.yml" and job_name in {
                    "shared-ui-coverage", "shared-ui-coverage-report",
                }:
                    expected = dependencies_succeeded.replace(
                        "always() && !cancelled() &&", f"always() && !cancelled() && {NON_DEV_PR} &&",
                    )
                    if job_name == "shared-ui-coverage":
                        expected += " && needs.changes.outputs.tldw_frontend_changed == 'true'"
                    assert _normalized(job.get("if")) == _normalized(expected), (name, job_name)
                elif (name, job_name) == ("jobs-suite.yml", "jobs-postgres"):
                    assert _normalized(job.get("if")) == _normalized(dependencies_succeeded)
                elif (name, job_name) == ("jobs-suite.yml", "jobs-postgres-coverage"):
                    assert _normalized(job.get("if")) == _normalized(
                        "always() && !cancelled() && "
                        "(needs.jobs-postgres.outputs.tests_outcome == 'success' || "
                        "needs.jobs-postgres.outputs.tests_outcome == 'failure')"
                    )
                else:
                    assert job.get("if") is None, (name, job_name)

            for step in job.get("steps", []):
                if not str(step.get("uses", "")).startswith("actions/checkout@"):
                    continue
                checkout_count += 1
                checkout_inputs = step.get("with", {})
                assert checkout_inputs.get("persist-credentials") is False, (name, job_name)
                # pre-commit's first checkout holds only the license gate action, from the commit
                # the workflow came from; the pull request head it checks out next may predate it.
                gate_checkout = False
                # The orchestrator's detect job only diffs names, so it checks out blobless.
                detect_checkout = (name, job_name) == ("required-checks.yml", "detect")
                if backend_direct:
                    expected_ref = (
                        "${{ github.sha }}" if job_name == "changes"
                        else "${{ github.event.pull_request.head.sha || github.sha }}"
                    )
                elif detect_checkout or (name, job_name) == ("ci.yml", "changes"):
                    expected_ref = "${{ github.sha }}"
                elif (name, job_name) == ("ui-design-system-drift-report.yml", "drift-report"):
                    expected_ref = (
                        "${{ (github.event_name == 'pull_request' && github.event.pull_request.head.sha) || github.sha }}"
                    )
                elif (name, job_name) in CHANGE_CLASSIFIER_JOBS:
                    expected_ref = classifier_ref
                else:
                    expected_ref = admission_ref if "admission" in needs else event_ref
                if name == "ci.yml" and expected_ref != classifier_ref:
                    expected_ref = expected_ref.replace(
                        "github.event.pull_request.head.sha",
                        "(github.event.pull_request.base.ref == 'main' && github.sha) || "
                        "github.event.pull_request.head.sha",
                    )
                if name == "pypi-package.yml":
                    expected_ref = expected_ref.replace("${{ ", "${{ (inputs.qualification && github.sha) || ")
                if (name, job_name) in {
                    ("backend-required.yml", "backend-required"),
                    ("frontend-required.yml", "frontend-required"),
                }:
                    expected_ref = expected_ref.replace(
                        "github.event.pull_request.head.sha",
                        "(github.base_ref == 'dev' && github.sha) || github.event.pull_request.head.sha",
                    )
                assert checkout_inputs.get("ref") == expected_ref, (name, job_name)
                other_inputs = {
                    key: value
                    for key, value in checkout_inputs.items()
                    if key not in {"ref", "persist-credentials"}
                }
                expected_other_inputs = (
                    {"fetch-depth": 0} if (name, job_name) in FETCH_DEPTH_CHECKOUTS else {}
                )
                if detect_checkout:
                    expected_other_inputs = {"fetch-depth": 0, "filter": "blob:none"}
                if gate_checkout:
                    expected_other_inputs = {
                        "path": ".license-first-gate",
                        "sparse-checkout": ".github/actions/license-first-gate",
                    }
                if name == "ci.yml" and job_name in {
                    "full-suite-linux-312-shards",
                    "full-suite-linux-313-shards",
                }:
                    expected_other_inputs = {
                        "fetch-depth": "${{ contains(matrix.shard.paths, "
                        "'tldw_Server_API/tests/Docs') && '0' || '1' }}"
                    }
                assert other_inputs == expected_other_inputs, (name, job_name)

    # 25 fewer since TASK-15788: the lanes are no longer pull_request workflows (their checkouts are
    # pinned with them), and the orchestrator adds detect's.
    assert checkout_count == 42  # nosec B101


@pytest.mark.parametrize("mutation", [
    "missing-title", "duplicate-title", "quoted-duplicate", "different-title",
    "workflow-run", "job-base", "job-dev", "job-non-dev", "job-sha", "job-number",
])
def test_release_title_does_not_authorize_other_pr_context_reads(mutation: str) -> None:
    workflows = _load_ordinary_workflows()
    name = "required-checks.yml"
    data, text = workflows[name]
    title = f'run-name: "{data["run-name"]}"'
    assert text.splitlines().count(title) == 1
    if mutation == "missing-title":
        text = text.replace(title, "")
    elif mutation == "duplicate-title":
        text += "\n" + title + "\n"
    elif mutation == "quoted-duplicate":
        text = '"run-name": ignored\n' + text
    elif mutation == "different-title":
        text = text.replace(title, title.replace("github.event.pull_request.base.sha", "github.sha"))
    elif mutation == "workflow-run":
        text = text.replace("on:\n", "on:\n  workflow_run: {}\n", 1)
    else:
        field = {
            "job-base": "github.base_ref",
            "job-dev": "github.base_ref == 'dev'",
            "job-non-dev": NON_DEV_PR,
            "job-sha": "github.event.pull_request.base.sha",
            "job-number": "github.event.pull_request.number",
        }[mutation]
        text = text.replace("  detect:\n", "  detect:\n    env:\n      EXTRA: ${{ " + field + " }}\n", 1)
    assert text != workflows[name][1]
    workflows[name] = (yaml.safe_load(text), text)
    with pytest.raises(AssertionError):
        _assert_pr_context_references(workflows)


def _assert_pr_context_references(workflows: dict[str, tuple[dict[str, Any], str]]) -> None:
    # The group is scoped by event name as well as by pull request. Without that scope a
    # pull_request run and the workflow_run run that follows it resolve the suffix to the
    # same PR number, share one group, and cancel-in-progress kills the pull_request run
    # -- the only run that can report a status to the pull request, because these
    # workflows hold only `contents: read` and rely on GitHub's implicit check run, which
    # for a workflow_run event attaches to the default branch rather than the PR head.
    # See TASK-13355.
    concurrency_suffix = (
        "${{ github.event_name }}-"
        "${{ github.event.workflow_run.pull_requests[0].number || "
        "github.event.pull_request.number || github.ref || github.run_id }}"
    )
    assert "required-checks.yml" in workflows
    workflow_logic = []
    for name, (data, text) in workflows.items():
        if name == "required-checks.yml":
            # ADR-335 pins the reviewed PR and base SHA in the display title, even after
            # GitHub drops the branch. Account for exactly that metadata separately.
            evidence = (
                "Required checks for ${{ github.base_ref }} PR #${{ github.event.pull_request.number }} "
                "at ${{ github.event.pull_request.base.sha }}"
            )
            assert _trigger(data) == {"pull_request": {"branches": ["main", "dev"]}}
            assert data.get("run-name") == evidence
            # safe_load keeps the last duplicate, including differently quoted keys.
            document = yaml.compose(text)
            assert isinstance(document, yaml.MappingNode)
            assert sum(key.value == "run-name" for key, _ in document.value) == 1
            lines = text.splitlines(keepends=True)
            title = f'run-name: "{evidence}"\n'
            assert lines.count(title) == 1
            lines.remove(title)
            text = "".join(lines)
        workflow_logic.append(text)
        if name == "actionlint.yml":
            assert "concurrency" not in data
        else:
            prefix = "${{ github.workflow }}" if name == "jobs-suite.yml" else name.removesuffix(".yml")
            expected_group = f"{prefix}-{concurrency_suffix}"
            if name == "ci.yml":
                expected_group += "${{ inputs.nightly && '-nightly' || '' }}-${{ github.workflow }}"
            if name == "pypi-package.yml":
                expected_group += "${{ inputs.qualification && format('-qualification-{0}', github.workflow) || '' }}"
            assert data["concurrency"]["group"] == expected_group, name
            expected_cancel: object = True
            if name == "jobs-suite.yml":
                expected_cancel = (
                    "${{ github.event_name == 'pull_request' || "
                    "github.event_name == 'workflow_run' }}"
                )
            if name == "security-required.yml":
                # A kick must never cancel a running kick (spec 4.6 of the 2026-10-11 redesign).
                expected_cancel = "${{ github.event.inputs.queue_kick != 'true' }}"
            assert data["concurrency"]["cancel-in-progress"] == expected_cancel, name

        assert "github.head_ref" not in text
        # The base ref can select the dev lane using an exact comparison. The orchestrator hands it
        # to its plan, which makes the same exact comparison (TASK-15788).
        if name == "required-checks.yml":
            steps = data["jobs"]["detect"]["steps"]
            quickstart = "steps.license.outputs.license_passed == 'true' && github.base_ref == 'dev'"
            assert [s.get("if") for s in steps if s.get("run") == "make -n quickstart-install"] == [quickstart]
            assert [s["env"]["BASE_REF"] for s in steps if s.get("id") == "plan"] == ["${{ github.base_ref }}"]
            branch_neutral = text.replace(quickstart, "", 1).replace("BASE_REF: ${{ github.base_ref }}", "", 1)
        else:
            branch_neutral = text.replace("github.base_ref == 'dev'", "").replace(NON_DEV_PR, "")
        assert "github.base_ref" not in branch_neutral
        assert "GITHUB_HEAD_REF" not in text
        assert "GITHUB_BASE_REF" not in text
        assert "github.event.workflow_run.head_sha" not in text

    combined_text = "\n".join(workflow_logic)
    # Since TASK-15788 the former gate workflows are lanes of required-checks.yml and no longer
    # pull_request workflows themselves, so they leave these counts; the orchestrator joins them.
    assert combined_text.count("github.event.workflow_run.pull_requests[0].number") == 21  # nosec B101
    assert combined_text.count("github.event.pull_request.number") == 21  # nosec B101
    # CI classification and UI drift have no workflow_run trigger and use direct event commits.
    assert combined_text.count("github.event.workflow_run.pull_requests[0].head.sha") == 38  # nosec B101
    assert combined_text.count("github.event.pull_request.head.sha") == 40  # nosec B101
    assert combined_text.count("github.event.pull_request.base.sha") == 0
    assert combined_text.count("needs.admission.outputs.base_sha") == 1


def test_pr_context_and_base_diff_logic_are_workflow_run_safe() -> None:
    workflows = _load_ordinary_workflows()
    _assert_pr_context_references(workflows)
    for name, output_names in CHANGE_CLASSIFIER_OUTPUTS.items():
        changes_job = workflows[name][0]["jobs"]["changes"]
        outputs = dict(changes_job["outputs"])
        if name == "ci.yml":
            assert outputs.pop("tier") == "${{ steps.tier.outputs.tier }}"
        if name in IN_JOB_LICENSE_WORKFLOWS:
            assert outputs.pop("license_passed") == "${{ steps.license.outputs.license_passed }}"
        assert set(outputs) == output_names
        direct_step = next(step for step in changes_job["steps"] if step.get("id") == "detect")
        assert direct_step["uses"] == "./.github/actions/detect-required-gate-changes"
        if name in IN_JOB_LICENSE_WORKFLOWS:
            # Detection runs once the license wait before it has passed (TASK-15735).
            assert direct_step["if"] == LICENSE_PASSED_STEP
            assert all(step.get("id") != "detect_admitted" for step in changes_job["steps"])
            assert changes_job["outputs"] == {
                "license_passed": "${{ steps.license.outputs.license_passed }}",
                **{output: f"${{{{ steps.detect.outputs.{output} }}}}" for output in output_names},
            }
            continue
        for output_name in output_names:
            assert changes_job["outputs"][output_name] == (
                f"${{{{ steps.detect.outputs.{output_name} || "
                f"steps.detect_admitted.outputs.{output_name} }}}}"
            )
        admitted_step = next(
            step for step in changes_job["steps"] if step.get("id") == "detect_admitted"
        )
        assert direct_step["if"] == "github.event_name != 'workflow_run'"
        assert admitted_step["if"] == "github.event_name == 'workflow_run'"
        assert admitted_step["env"] == {
            "BASE_SHA": "${{ needs.admission.outputs.base_sha }}",
            "HEAD_SHA": "${{ needs.admission.outputs.head_sha }}",
        }
        admitted_script = admitted_step["run"]
        assert "< <(git diff" not in admitted_script
        assert 'git cat-file -e "${BASE_SHA}^{commit}"' in admitted_script
        assert 'git cat-file -e "${HEAD_SHA}^{commit}"' in admitted_script
        assert 'git fetch --no-tags --depth=1 origin "$BASE_SHA"' in admitted_script
        assert 'git fetch --no-tags --depth=1 origin "$HEAD_SHA"' in admitted_script
        assert (
            'git diff --name-only --no-renames "$BASE_SHA" "$HEAD_SHA" > "$CHANGED_FILES_PATH"'
            in admitted_script
        )
        assert 'mapfile -t CHANGED_FILES < "$CHANGED_FILES_PATH"' in admitted_script
        assert (
            'python -m Helper_Scripts.ci.emit_ci_gate_flags "${CHANGED_FILES[@]}"'
            in admitted_script
        )

    backend_text = (REPO_ROOT / ".github/workflows/backend-required.yml").read_text(encoding="utf-8")
    assert (
        'BASE_SHA="${{ github.event.pull_request.base.sha || github.event.before }}"'
    ) in backend_text
    assert (
        'HEAD_SHA="${{ github.event.pull_request.head.sha || github.sha }}"'
    ) in backend_text
    assert "< <(git diff" not in backend_text
    backend_steps = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text(encoding="utf-8"))["jobs"]["backend-required"]["steps"]
    backend_ruff_script = next(
        step["run"]
        for step in backend_steps
        if step.get("name") == "Lint changed backend modules (ruff ratchet)"
    )
    assert 'git cat-file -e "${BASE_SHA}^{commit}"' in backend_ruff_script
    assert 'git cat-file -e "${HEAD_SHA}^{commit}"' in backend_ruff_script
    assert 'git fetch --no-tags --depth=1 origin "$BASE_SHA"' in backend_ruff_script
    assert 'git fetch --no-tags --depth=1 origin "$HEAD_SHA"' in backend_ruff_script
    assert (
        'python Helper_Scripts/ci/check_python_static_ratchet.py --tool ruff --base "$BASE_SHA" --head "$HEAD_SHA"'
        in backend_ruff_script
    )
    backend_mypy_script = next(
        step["run"]
        for step in backend_steps
        if step.get("name") == "Type check changed backend modules"
    )
    assert 'git cat-file -e "${BASE_SHA}^{commit}"' in backend_mypy_script
    assert 'git cat-file -e "${HEAD_SHA}^{commit}"' in backend_mypy_script
    assert 'git fetch --no-tags --depth=1 origin "$BASE_SHA"' in backend_mypy_script
    assert 'git fetch --no-tags --depth=1 origin "$HEAD_SHA"' in backend_mypy_script
    assert (
        'python Helper_Scripts/ci/check_python_static_ratchet.py --tool mypy --base "$BASE_SHA" --head "$HEAD_SHA"'
        in backend_mypy_script
    )

    frontend_unit_job = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-required.yml").read_text(encoding="utf-8"))["jobs"]["frontend-unit-tests"]
    frontend_checkout = next(
        step
        for step in frontend_unit_job["steps"]
        if step.get("name") == "Checkout"
    )
    assert frontend_checkout["with"]["fetch-depth"] == 0
    frontend_unit_step = next(
        step
        for step in frontend_unit_job["steps"]
        if step.get("name") == "Run package-owned frontend unit tests"
    )
    expected_ratchet_base_env = {"RATCHET_BASE_SHA": "${{ github.event.pull_request.base.sha }}"}
    assert frontend_unit_step["env"] == expected_ratchet_base_env
    frontend_unit_script = frontend_unit_step["run"]
    assert 'BASE_SHA="$RATCHET_BASE_SHA"' in frontend_unit_script
    assert 'git cat-file -e "${BASE_SHA}^{commit}"' in frontend_unit_script
    assert 'git fetch --no-tags --depth=1 origin "$BASE_SHA"' in frontend_unit_script
    assert frontend_unit_script.index('git cat-file -e "${BASE_SHA}^{commit}"') < (
        frontend_unit_script.index('package_vitest_args=("--changed=${BASE_SHA}"')
    )

    frontend_required_job = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-required.yml").read_text(encoding="utf-8"))["jobs"]["frontend-required"]
    admin_unit_step = next(
        step
        for step in frontend_required_job["steps"]
        if step.get("name") == "Run admin-ui unit tests"
    )
    assert admin_unit_step["env"] == expected_ratchet_base_env
    assert 'BASE_SHA="$RATCHET_BASE_SHA"' in admin_unit_step["run"]

    pre_commit = yaml.safe_load((REPO_ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8"))
    pre_commit_script = next(
        step["run"]
        for step in pre_commit["jobs"]["run-pre-commit"]["steps"]
        if step.get("name") == "Run pre-commit"
    )
    # No workflow_run branch: pre-commit has no such trigger, and no admission job (TASK-15735).
    assert pre_commit_script.startswith('if [ "${{ github.event_name }}" = "pull_request" ]; then')
    assert "workflow_run" not in pre_commit_script and "needs.admission" not in pre_commit_script
    pull_request_start = 0
    push_start = pre_commit_script.index(
        'elif [ "${{ github.event_name }}" = "push" ]; then'
    )
    pull_request_branch = pre_commit_script[pull_request_start:push_start]
    assert 'FROM_REF="${{ github.event.pull_request.base.sha }}"' in pull_request_branch
    assert 'HEAD_SHA}^' not in pull_request_branch

    security_job = yaml.safe_load((REPO_ROOT / ".github/workflows/security-lane.yml").read_text(encoding="utf-8"))["jobs"]["security-required"]
    pull_request_only_steps = [
        step
        for step in security_job["steps"]
        if step.get("name") == "Dependency review (high/critical)"
    ]
    assert len(pull_request_only_steps) == 1
    # The orchestrator calls the lane only for pull requests (TASK-15788, review C1), so the review
    # needs no event guard; the plan decides when the lane runs.
    assert "if" not in pull_request_only_steps[0]
    assert pull_request_only_steps[0]["with"] == {
        "base-ref": "${{ github.event.pull_request.base.sha }}",
        "head-ref": "${{ github.event.pull_request.head.sha }}",
        "fail-on-severity": "high",
    }

    jobs_suite_text = workflows["jobs-suite.yml"][1]
    assert "ports[5432]" not in jobs_suite_text
    assert jobs_suite_text.count("ports['5432']") == 4


def test_shared_change_detector_fails_closed_on_diff_errors() -> None:
    script = yaml.safe_load(CHANGE_DETECTOR_PATH.read_text(encoding="utf-8"))["runs"][
        "steps"
    ][0]["run"]

    assert "< <(git diff" not in script
    assert (
        'git diff --name-only --no-renames "$BASE_SHA" "${{ github.sha }}" > "$CHANGED_FILES_PATH"'
        in script
    )
    assert 'mapfile -t CHANGED_FILES < "$CHANGED_FILES_PATH"' in script


def test_actionlint_scans_the_complete_workflow_directory() -> None:
    actionlint_job = _load_ordinary_workflows()["actionlint.yml"][0]["jobs"]["actionlint"]
    lint_step = next(
        step for step in actionlint_job["steps"] if step.get("name") == "Run actionlint"
    )
    assert lint_step["run"] == (
        "set -euo pipefail\n"
        "./actionlint -color -config-file .github/actionlint.yaml\n"
    )


def test_admitted_jobs_have_no_secrets_or_write_scoped_credentials() -> None:
    for name, (data, text) in _load_ordinary_workflows().items():
        assert "${{ secrets." not in _without_queue_land(name, data, text), name
        assert "secrets: inherit" not in text, name
        assert "write" not in data.get("permissions", {}).values(), name

        for job_name, job in data["jobs"].items():
            if job_name == "queue-tick":
                # The single exemption, valid only in the exact pinned shape.
                _assert_exact_queue_tick(name, data)
                continue
            if job_name == "queue-kick":
                _assert_exact_queue_kick(name, data)
                continue
            if job_name == "queue-land":
                _assert_exact_queue_land(name, data)
                continue
            permissions = job.get("permissions", {})
            assert "write" not in permissions.values(), (name, job_name, permissions)

            for step in job.get("steps", []):
                serialized_step = json.dumps(step, sort_keys=True)
                if "${{ github.token }}" in serialized_step:
                    token_condition = _normalized(step.get("if"))
                    assert token_condition == "github.event_name!='workflow_run'" or (
                        token_condition.startswith("github.event_name!='workflow_run'&&")
                    ), (name, job_name, step.get("name"))
                for value in step.get("env", {}).values():
                    value_text = str(value)
                    assert "${{ secrets." not in value_text, (name, job_name, step.get("name"))
                    assert "${{ github.token }}" not in value_text, (
                        name,
                        job_name,
                        step.get("name"),
                    )

    codeql = _load_ordinary_workflows()["codeql.yml"][0]["jobs"]["analyze"]
    assert codeql["permissions"] == {
        "actions": "read",
        "contents": "read",
        "security-events": "read",
    }
    analyze = next(
        step for step in codeql["steps"] if step.get("name") == "Perform CodeQL Analysis"
    )
    assert analyze["with"]["upload"] is False


def test_admitted_jobs_restore_but_cannot_save_shared_caches() -> None:
    setup_helper_count = 0
    setup_python_cache_count = 0
    cache_save_count = 0
    cache_restore_count = 0

    for name, (data, _) in _load_ordinary_workflows().items():
        for job_name, job in data["jobs"].items():
            steps = job.get("steps", [])
            for step in steps:
                uses = str(step.get("uses", ""))
                inputs = step.get("with", {})

                if uses == "./.github/actions/setup-python-deps":
                    setup_helper_count += 1
                    cache_condition = inputs.get("enable-pip-cache")
                    if name == "backend-required.yml":
                        assert set(_trigger(data)) == {"pull_request", "workflow_dispatch"}
                        assert cache_condition == "true", (name, job_name)
                        continue
                    assert cache_condition in {
                        "${{ github.event_name != 'workflow_run' }}",
                        (
                            "${{ github.event_name != 'workflow_run' && "
                            "runner.os != 'Windows' }}"
                        ),
                    }, (
                        name,
                        job_name,
                        step.get("name"),
                    )

                if uses.startswith("actions/setup-python@") and "cache" in inputs:
                    setup_python_cache_count += 1
                    assert inputs["cache"] == (
                        "${{ github.event_name != 'workflow_run' && 'pip' || '' }}"
                    ), (name, job_name, step.get("name"))

                if uses.startswith("actions/cache@"):
                    cache_save_count += 1
                    save_condition = _normalized(step.get("if"))
                    assert save_condition == "github.event_name!='workflow_run'" or (
                        save_condition.startswith("github.event_name!='workflow_run'&&")
                    ), (
                        name,
                        job_name,
                        step.get("name"),
                    )
                    matching_restores = [
                        candidate
                        for candidate in steps
                        if str(candidate.get("uses", "")).startswith("actions/cache/restore@")
                        and candidate.get("with", {}) == inputs
                    ]
                    assert len(matching_restores) == 1, (name, job_name, step.get("name"))
                    restore_condition = _normalized(matching_restores[0].get("if"))
                    assert restore_condition == "github.event_name=='workflow_run'" or (
                        restore_condition.startswith("github.event_name=='workflow_run'&&")
                    )

                if uses.startswith("actions/cache/restore@"):
                    cache_restore_count += 1

                if uses.startswith("actions/cache/save@"):
                    save_condition = _normalized(step.get("if"))
                    assert save_condition == "github.event_name!='workflow_run'" or (
                        save_condition.startswith("github.event_name!='workflow_run'&&")
                    )

    # 15 fewer since TASK-15788: the lanes left the pull_request workflows. Their setup-python-deps
    # saves its pip cache only on push (pinned below), so a lane run for a PR never saves one.
    assert setup_helper_count == 17
    assert setup_python_cache_count == 1
    assert cache_save_count == 7
    assert cache_restore_count == 7


def test_reusable_workflow_has_exact_interface_and_read_permissions() -> None:
    data, text = _load_workflow()
    trigger_key = "on" if "on" in data else True

    assert set(data) == {"name", trigger_key, "permissions", "jobs"}
    trigger = _trigger(data)
    assert set(trigger) == {"workflow_call"}
    call = trigger["workflow_call"]
    assert set(call) == {"inputs", "outputs"}
    assert call["inputs"] == {
        "workflow_file": {
            "description": "Caller workflow filename used for conservative path routing",
            "required": True,
            "type": "string",
        }
    }
    assert "secrets" not in call
    assert set(call["outputs"]) == set(OUTPUT_NAMES)
    assert call["outputs"] == {
        name: {
            "description": f"Validated {name.replace('_', ' ')}",
            "value": f"${{{{ jobs.admission.outputs.{name} }}}}",
        }
        for name in OUTPUT_NAMES
    }
    assert data["permissions"] == EXPECTED_PERMISSIONS
    assert not re.search(r"\b(?:write|secrets?)\b", text, re.IGNORECASE)


def test_admission_job_is_one_short_runner_with_only_validated_outputs() -> None:
    data, _ = _load_workflow()
    job = _admission_job(data)

    assert set(job) == {
        "runs-on",
        "timeout-minutes",
        "outputs",
        "steps",
    }
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 5
    assert job["outputs"] == {name: f"${{{{ steps.admit.outputs.{name} }}}}" for name in OUTPUT_NAMES}
    assert "strategy" not in job
    assert "environment" not in job
    assert "secrets" not in job
    assert "env" not in job

    steps = job["steps"]
    assert len(steps) == 2
    assert [(step.get("name"), step.get("id")) for step in steps] == [
        ("Checkout trusted admission source", None),
        ("Validate trusted run and route caller", "admit"),
    ]
    assert all("if" not in step for step in steps)
    assert all("continue-on-error" not in step for step in steps)


def test_checkout_is_pinned_to_trusted_workflow_source_without_credentials() -> None:
    data, text = _load_workflow()
    checkout, admission = _admission_job(data)["steps"]

    assert checkout == {
        "name": "Checkout trusted admission source",
        "uses": CHECKOUT_ACTION,
        "with": {
            "ref": "${{ github.workflow_sha }}",
            "persist-credentials": False,
        },
    }
    assert "uses" not in admission
    assert text.count("actions/checkout@") == 1
    assert "github.event.workflow_run.head_sha" not in checkout["with"]["ref"]
    assert "github.event.pull_request" not in text
    assert "actions/cache" not in text
    assert "cache:" not in text
    assert "save-always" not in text


def test_metadata_fetches_validate_api_path_components_and_fail_closed() -> None:
    data, _ = _load_workflow()
    step = _admission_job(data)["steps"][1]
    script = step["run"]

    assert step["shell"] == "bash"
    assert step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "WORKFLOW_FILE": "${{ inputs.workflow_file }}",
    }
    assert script.startswith("set -euo pipefail\n")
    assert '[[ "${GITHUB_EVENT_NAME}" == "workflow_run" ]]' in script

    pr_extract = script.index('pr_number="$(jq -er')
    pr_api = script.index('"repos/${GITHUB_REPOSITORY}/pulls/${pr_number}"')
    assert pr_extract < pr_api
    assert 'select(type == "array" and length == 1)' in script
    assert 'select(type == "number" and . > 0 and . == floor)' in script
    assert 'select(test("^[1-9][0-9]*$"))' in script

    head_extract = script.index('head_sha="$(jq -er')
    status_api = script.index('"repos/${GITHUB_REPOSITORY}/commits/${head_sha}/status?per_page=100"')
    assert pr_api < head_extract < status_api
    assert 'select(type == "string" and test("^[0-9a-f]{40}$"))' in script

    assert (
        'gh api "repos/${GITHUB_REPOSITORY}/actions/workflows/' 'frontend-license-gate.yml" > "${workflow_json}"'
    ) in script
    assert ('gh api "repos/${GITHUB_REPOSITORY}/pulls/${pr_number}" ' '> "${pull_json}"') in script
    assert (
        "gh api --paginate --slurp "
        '"repos/${GITHUB_REPOSITORY}/commits/${head_sha}/status?per_page=100" '
        '> "${combined_status_pages_json}"'
    ) in script

    files_api = (
        "gh api --paginate --slurp "
        '"repos/${GITHUB_REPOSITORY}/pulls/${pr_number}/files?per_page=100" '
        '> "${file_pages_json}"'
    )
    assert f"if {files_api}; then" in script
    assert "files_complete=true" in script
    assert "files_complete=false" in script
    assert "printf '[]\\n' > \"${file_pages_json}\"" in script
    assert script.index(files_api) > status_api
    assert script.count("if gh api") == 1


def test_combined_status_pages_are_validated_and_merged_before_admission() -> None:
    data, _ = _load_workflow()
    script = _admission_job(data)["steps"][1]["run"]
    head_sha = "a" * 40

    assert ('combined_status_pages_json="${RUNNER_TEMP}/' 'license-first-combined-status-pages.json"') in script
    assert (
        "gh api --paginate --slurp "
        '"repos/${GITHUB_REPOSITORY}/commits/${head_sha}/status?per_page=100" '
        '> "${combined_status_pages_json}"'
    ) in script

    filter_prefix = 'jq -e --arg head_sha "${head_sha}" \''
    filter_suffix = '\' "${combined_status_pages_json}" > "${combined_status_json}"'
    filter_start = script.index(filter_prefix) + len(filter_prefix)
    filter_end = script.index(filter_suffix, filter_start)
    merge_filter = script[filter_start:filter_end]
    helper_start = script.index("python3 Helper_Scripts/ci/license_first_admission.py")
    status_fetch = "gh api --paginate --slurp " '"repos/${GITHUB_REPOSITORY}/commits/${head_sha}/status?per_page=100"'
    assert script.index(status_fetch) < filter_start
    assert filter_end < helper_start

    pages = [
        {
            "sha": head_sha,
            "statuses": [
                {
                    "context": "unrelated/check",
                    "state": "success",
                }
            ],
        },
        {
            "sha": head_sha,
            "statuses": [
                {
                    "context": "frontend-license-policy/trusted/main",
                    "state": "success",
                }
            ],
        },
    ]
    merged = subprocess.run(
        ["jq", "-e", "--arg", "head_sha", head_sha, merge_filter],
        input=json.dumps(pages),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(merged.stdout) == {
        "sha": head_sha,
        "statuses": pages[0]["statuses"] + pages[1]["statuses"],
    }

    invalid_pages = (
        {},
        [],
        [pages[0], {"sha": "b" * 40, "statuses": []}],
        [{"sha": head_sha, "statuses": {}}],
    )
    for invalid in invalid_pages:
        rejected = subprocess.run(
            ["jq", "-e", "--arg", "head_sha", head_sha, merge_filter],
            input=json.dumps(invalid),
            text=True,
            capture_output=True,
            check=False,
        )
        assert rejected.returncode != 0


def test_helper_is_the_only_checked_out_program_and_owns_all_outputs() -> None:
    data, _ = _load_workflow()
    script = _admission_job(data)["steps"][1]["run"]

    response_files = (
        "workflow_json",
        "pull_json",
        "combined_status_pages_json",
        "combined_status_json",
        "file_pages_json",
    )
    for name in response_files:
        assert f'{name}="${{RUNNER_TEMP}}/license-first-{name.removesuffix("_json").replace("_", "-")}.json"' in script

    command = (
        "python3 Helper_Scripts/ci/license_first_admission.py "
        '--event "${GITHUB_EVENT_PATH}" '
        '--workflow "${workflow_json}" '
        '--pull "${pull_json}" '
        '--combined-status "${combined_status_json}" '
        '--file-pages "${file_pages_json}" '
        '--workflow-file "${WORKFLOW_FILE}" '
        '--routes ".github/license-first-paths.json" '
        '--files-complete "${files_complete}" '
        '--github-output "${GITHUB_OUTPUT}"'
    )
    assert command in " ".join(script.split())
    assert script.count("python3 ") == 1
    assert script.count('"${GITHUB_OUTPUT}"') == 1
    assert ">>" not in script
    assert _unquoted_shell_expansions(script) == []


_FULL_SUITE_SUMMARIES = sorted(name for name in BACKEND_CHANGED_JOBS if name.endswith("-summary"))


@pytest.mark.unit
def test_every_full_suite_platform_has_a_summary() -> None:
    """Linux 3.12/3.13, macOS and Windows each report through one summary job."""
    assert len(_FULL_SUITE_SUMMARIES) == 4


@pytest.mark.unit
@pytest.mark.parametrize("summary", _FULL_SUITE_SUMMARIES, ids=_FULL_SUITE_SUMMARIES)
def test_full_suite_summaries_fail_closed_on_skipped_shards(summary: str) -> None:
    """A summary fails unless its shard job succeeded; "skipped" is not a pass.

    A summary only runs when its shards were supposed to run, so a skipped shard
    job means the suite never executed. Accepting "skipped" hid exactly that for weeks.
    """
    jobs = _load_ordinary_workflows()["ci.yml"][0]["jobs"]
    script = "\n".join(step.get("run", "") for step in jobs[summary]["steps"])
    assert 'if [ "$r" != "success" ]; then' in script
    assert '"skipped"' not in script


@pytest.mark.unit
def test_backend_required_enforces_http_usage_guard() -> None:
    """TASK-13950.11: the HTTP usage guard runs in a required step that cannot soft-fail."""
    import shlex

    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    # Shell words, as bash reads them: a commented-out path is not an argument.
    words = shlex.split(gate["run"].replace("\\\n", " "), comments=True)
    assert "tldw_Server_API/tests/lint/test_http_usage_guard.py" in words  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    "ratchet",
    [
        "tldw_Server_API/tests/lint/test_function_size_ratchet.py",
        "tldw_Server_API/tests/lint/test_charactersragdb_surface_ratchet.py",
        "tldw_Server_API/tests/lint/test_charactersragdb_delegated_callers_ratchet.py",
        "tldw_Server_API/tests/lint/test_service_singleton_ratchet.py",
        "tldw_Server_API/tests/lint/test_endpoint_monkeypatch_ratchet.py",
    ],
)
def test_backend_required_enforces_size_ratchets(ratchet: str) -> None:
    """TASK-13950.8: the size ratchets run in a required step, with the PR base their reason check reads."""
    import shlex

    from tldw_Server_API.tests.lint._ceilings import BASE_ENV

    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    # Shell words, as bash reads them: a commented-out path is not an argument.
    assert ratchet in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101
    # A rename on either side would quietly drop the bump-with-reason check to its local fallback.
    assert "github.event.pull_request.base.sha" in str(gate.get("env", {}).get(BASE_ENV, ""))  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    "ratchet",
    [
        "tldw_Server_API/tests/lint/test_layering_contract.py",
        "tldw_Server_API/tests/lint/test_db_management_logic_imports.py",
        "tldw_Server_API/tests/lint/test_core_to_api_import_boundary.py",
        "tldw_Server_API/tests/lint/test_schemas_config_boundary.py",
    ],
)
def test_backend_required_enforces_layering_ratchets(ratchet: str) -> None:
    """TASK-13950.9 and .14: the layering contract, its core -> api view and the schemas guard run in a required step."""
    import shlex

    from tldw_Server_API.tests.lint.test_layering_contract import BASE_ENV

    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    # Shell words, as bash reads them: a commented-out path is not an argument.
    assert ratchet in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101
    # The layering baseline's bump-with-reason check reads the PR base from this variable.
    assert "github.event.pull_request.base.sha" in str(gate.get("env", {}).get(BASE_ENV, ""))  # nosec B101


@pytest.mark.unit
def test_backend_required_runs_all_workspaces_api_tests() -> None:
    """TASK-13950.85: keep coverage where the required job installs dependencies."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    job = workflow["jobs"]["backend-required"]
    gates = [step for step in job["steps"] if step.get("name") == "Workspaces API tests"]
    assert len(gates) == 1
    gate = gates[0]
    assert not job.get("continue-on-error", False)
    assert not gate.get("continue-on-error", False)
    setup = next(step for step in job["steps"] if step.get("name") == "Setup Python and dependencies")
    assert gate["if"] == setup["if"] == "github.base_ref != 'dev' && inputs.backend_changed == 'true'"
    assert gate["env"] == {
        "PYTHONPATH": ".",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "TEST_MODE": "true",
        "DISABLE_HEAVY_STARTUP": "1",
    }
    assert shlex.split(gate["run"].replace("\\\n", " "), comments=True) == [
        "pytest",
        "-q",
        "--disable-warnings",
        "-p",
        "pytest_asyncio.plugin",
        "tldw_Server_API/tests/Workspaces/test_workspaces_api.py",
    ]


@pytest.mark.unit
def test_backend_required_unit_smoke_runs_the_unit_tests() -> None:
    """TASK-13950.15: the core-owned schema re-export test lives in tests/unit; this step is its required gate."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Backend unit smoke")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    assert "tldw_Server_API/tests/unit" in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    "guard",
    [
        "tldw_Server_API/tests/lint/test_direct_llm_adapter_calls_ratchet.py",
        "tldw_Server_API/tests/lint/test_unmoderated_llm_calls_guard.py",
        "tldw_Server_API/tests/lint/test_llm_worker_hook_registration.py",
        "tldw_Server_API/tests/lint/test_llm_calls_import_isolation.py",
        "tldw_Server_API/tests/lint/test_no_inline_sse_frames.py",
    ],
)
def test_backend_required_enforces_llm_gateway_guards(guard: str) -> None:
    """TASK-13950.13: the gateway's guards run in a required step, with the PR base their reason check reads."""
    import shlex

    from tldw_Server_API.tests.lint._ceilings import BASE_ENV

    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    # Shell words, as bash reads them: a commented-out path is not an argument.
    assert guard in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101
    # A rename on either side would quietly drop the bump-with-reason check to its local fallback.
    assert "github.event.pull_request.base.sha" in str(gate.get("env", {}).get(BASE_ENV, ""))  # nosec B101


@pytest.mark.parametrize(
    "guard",
    [
        "tldw_Server_API/tests/lint/test_endpoint_auth_deps_import_boundary.py",
        "tldw_Server_API/tests/lint/test_no_raw_sql_in_endpoints.py",
        "tldw_Server_API/tests/AuthNZ/unit/test_require_admin_callsite_guardrail.py",
        "tldw_Server_API/tests/AuthNZ/unit/test_get_current_user_callsite_guardrail.py",
    ],
)
def test_backend_required_enforces_endpoint_scope_guards(guard: str) -> None:
    """TASK-13950.20: the guards scoped to the endpoints tree, widened to moved code, run in a required step."""
    import shlex

    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    assert guard in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    "ratchet",
    [
        "tldw_Server_API/tests/lint/test_env_read_ratchet.py",
        "tldw_Server_API/tests/lint/test_owner_scope_ratchet.py",
        "tldw_Server_API/tests/lint/test_env_vars_docs_ratchet.py",
        "tldw_Server_API/tests/Config/test_config_precedence_contract.py",
    ],
)
def test_backend_required_enforces_config_ratchets(ratchet: str) -> None:
    """TASK-13950.21: the config ratchets run in a required step, with the PR base their reason check reads."""
    import shlex

    from tldw_Server_API.tests.lint._ceilings import BASE_ENV

    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    # Shell words, as bash reads them: a commented-out path is not an argument.
    assert ratchet in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101
    # A rename on either side would quietly drop the bump-with-reason check to its local fallback.
    assert "github.event.pull_request.base.sha" in str(gate.get("env", {}).get(BASE_ENV, ""))  # nosec B101


def test_backend_required_enforces_isolation_ratchets():
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce tenant isolation ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    for suite in (
        "tldw_Server_API/tests/CI/test_rls_coverage_ratchet.py",
        "tldw_Server_API/tests/lint/test_route_auth_ratchet.py",
    ):
        assert suite in gate["run"]  # nosec B101 - regression assertion


@pytest.mark.unit
def test_ratchet_step_has_no_comment_inside_a_continued_command() -> None:
    """A `#` line right after a `\\` line ends the command in bash; every later path would run as its own command."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    problems = []
    for job_name, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            lines = str(step.get("run", "")).splitlines()
            problems += [
                f"{job_name} / {step.get('name')}: run line {n + 1}: {line.strip()}"
                for n, line in enumerate(lines)
                if n and line.lstrip().startswith("#") and lines[n - 1].rstrip().endswith("\\")
            ]
    assert problems == [], "\n".join(problems)  # nosec B101


# TASK-13950.6 and .19: the production-detector, test-seam and test-mode branch ratchets and the startup-guard /
# AuthNZ-refusal tests. The contract lives here, not in the files it guards, so dropping a
# file from the step cannot also drop its own assertion.
TEST_SEAM_GATE_SUITES = (
    "tldw_Server_API/tests/lint/test_production_detector_single_source.py",
    "tldw_Server_API/tests/lint/test_test_seam_env_reads_guarded.py",
    "tldw_Server_API/tests/lint/test_test_mode_branch_ratchet.py",
    "tldw_Server_API/tests/Services/test_startup_test_runtime_guard.py",
    "tldw_Server_API/tests/AuthNZ/unit/test_runtime_environment.py",
    "tldw_Server_API/tests/AuthNZ/unit/test_test_mode_runtime_guard.py",
    "tldw_Server_API/tests/lint/test_scope_predicate_ratchet.py",
    "tldw_Server_API/tests/lint/test_owner_scope_ratchet.py",
    "tldw_Server_API/tests/lint/test_charactersragdb_delegated_callers_ratchet.py",
    # The private-coercion ratchet (TASK-13950.26 moved code under it) must not leave the step unseen.
    "tldw_Server_API/tests/lint/test_private_coercion_ratchet.py",
    # The ChaCha split tool and structure pins (TASK-13950.22) guard each move PR.
    "tldw_Server_API/tests/Helper_Scripts/test_chacha_split.py",
    "tldw_Server_API/tests/DB_Management/test_chacha_structure_pins.py",
    # The RAG split tool and structure pins (TASK-13950.24) guard each move PR.
    "tldw_Server_API/tests/Helper_Scripts/test_rag_split.py",
    "tldw_Server_API/tests/lint/test_rag_pipeline_structure_pins.py",
    # The chat executor structure pins (TASK-13950.25) guard each chat move PR.
    "tldw_Server_API/tests/lint/test_chat_executor_structure_pins.py",
    # The embeddings structure pins (TASK-13950.28) guard each embeddings move PR.
    "tldw_Server_API/tests/lint/test_embeddings_structure_pins.py",
    "tldw_Server_API/tests/lint/test_live_network_baseline_ratchet.py",
    "tldw_Server_API/tests/lint/test_no_import_time_env_writes.py",
    "tldw_Server_API/tests/DB_Management/test_owner_isolation_skip_fails.py",
    "tldw_Server_API/tests/CI/test_path_classifier.py",
)


def _step_run_tokens(run: str) -> set[str]:
    """Whitespace tokens of a step's shell script, with comments and line continuations removed."""
    tokens: set[str] = set()
    for line in run.splitlines():
        tokens.update(line.split("#", 1)[0].replace("\\", " ").split())
    return tokens


def _test_seam_gate_problems(workflow: dict[str, Any]) -> list[str]:
    steps = workflow["jobs"]["backend-required"]["steps"]
    gates = [step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets"]
    if len(gates) != 1:
        return [f"expected one 'Enforce CI contracts and code ratchets' step, found {len(gates)}"]
    problems = ["step is continue-on-error"] if gates[0].get("continue-on-error", False) else []
    tokens = _step_run_tokens(gates[0].get("run", ""))
    return problems + [f"step does not run {suite}" for suite in TEST_SEAM_GATE_SUITES if suite not in tokens]


@pytest.mark.unit
def test_backend_required_runs_the_test_seam_ratchets_and_guard_tests():
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    assert _test_seam_gate_problems(workflow) == []  # nosec B101 - regression assertion


@pytest.mark.unit
@pytest.mark.parametrize("suite", TEST_SEAM_GATE_SUITES)
@pytest.mark.parametrize("mutation", ["dropped", "commented-out"])
def test_test_seam_gate_contract_fails_when_a_suite_leaves_the_step(suite: str, mutation: str):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    gate = next(
        step
        for step in workflow["jobs"]["backend-required"]["steps"]
        if step.get("name") == "Enforce CI contracts and code ratchets"
    )
    lines = gate["run"].splitlines()
    if mutation == "dropped":
        gate["run"] = "\n".join(line for line in lines if suite not in line)
    else:
        gate["run"] = "\n".join(line.replace(suite, f"# {suite}") for line in lines)

    assert _test_seam_gate_problems(workflow) == [f"step does not run {suite}"]  # nosec B101


@pytest.mark.unit
def test_test_seam_gate_contract_fails_when_the_step_is_continue_on_error():
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    gate = next(
        step
        for step in workflow["jobs"]["backend-required"]["steps"]
        if step.get("name") == "Enforce CI contracts and code ratchets"
    )
    gate["continue-on-error"] = True

    assert _test_seam_gate_problems(workflow) == ["step is continue-on-error"]  # nosec B101


TEST_MODE_UNSET_STEP = "Security suites with TEST_MODE unset"
TEST_MODE_UNSET_SENTINEL = "tldw_Server_API/tests/CI/test_unset_test_flags_run.py"
TEST_MODE_UNSET_SUITES = (
    "tldw_Server_API/tests/http_client",
    "tldw_Server_API/tests/AuthNZ/unit",
    "tldw_Server_API/tests/AuthNZ_Unit",
    "tldw_Server_API/tests/Security",
    TEST_MODE_UNSET_SENTINEL,
)
_TEST_MODE_FLAGS = ("TEST_MODE", "TESTING", "TLDW_TEST_MODE")
_NARROWING_ARGS = ("-k", "-m", "--deselect", "--ignore", "--lf", "--last-failed")
_NARROWING_EXACT = ("--co", "--collect-only")  # exact: --cov and --confcutdir do not narrow
_SHELL_SEPARATORS = {"||", "&&", "|", ";"}
# "|" too: the step has no pipefail, so `| tee log` would hide pytest's exit code.
_SWALLOWING_WORDS = {"||", "|", "+e", "exit"}


def _shell_words(script: str) -> list[str]:
    """shlex.split with comments dropped and operators split off, so an unspaced ``...|true`` is two tokens."""
    lexer = shlex.shlex(script, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    return list(lexer)


def _test_mode_unset_problems(workflow: dict[str, Any]) -> list[str]:
    job = workflow["jobs"]["security-required"]
    steps = [step for step in job["steps"] if step.get("name") == TEST_MODE_UNSET_STEP]
    if len(steps) != 1:
        return [f"expected one {TEST_MODE_UNSET_STEP!r} step, found {len(steps)}"]
    step, problems = steps[0], []
    if step.get("continue-on-error", False):
        problems.append("step is continue-on-error")
    if step.get("if") != f"{NON_DEV_PR} && inputs.backend_changed == 'true'":
        problems.append("step does not run on every backend change in the full lane")
    env = step.get("env", {})
    # TLDW_UNSET_TEST_FLAGS also un-skips the sentinel; PYTEST_DISABLE_PLUGIN_AUTOLOAD lets the
    # explicit -p flags load without "Plugin already registered".
    for name in ("TLDW_UNSET_TEST_FLAGS", "TLDW_TEST_NO_DOCKER", "PYTEST_DISABLE_PLUGIN_AUTOLOAD"):
        if str(env.get(name)) != "1":
            problems.append(f"step does not set {name}=1")
    scopes = {"workflow": workflow.get("env", {}), "job": job.get("env", {}), "step": env}
    problems += [f"{scope} env sets {flag}" for scope, values in scopes.items() for flag in (*_TEST_MODE_FLAGS, "PYTEST_ADDOPTS") if flag in values]
    words = _shell_words(step.get("run", "").replace("\\\n", " "))
    if "pytest" not in words:
        return problems + ["step does not invoke pytest"]
    args = words[words.index("pytest") + 1 :]
    args = args[: next((i for i, word in enumerate(args) if word in _SHELL_SEPARATORS), len(args))]
    problems += [f"step narrows the run with {arg}" for arg in args if arg.startswith(_NARROWING_ARGS) or arg in _NARROWING_EXACT]
    problems += [f"step can swallow a failure with {word}" for word in words if word in _SWALLOWING_WORDS]
    problems += [f"step does not run {suite}" for suite in TEST_MODE_UNSET_SUITES if suite not in args]
    if TEST_MODE_UNSET_SENTINEL in args and args[-1] != TEST_MODE_UNSET_SENTINEL:
        problems.append(f"step does not run {TEST_MODE_UNSET_SENTINEL} last")
    return problems


@pytest.mark.unit
def test_security_required_runs_the_test_mode_unset_suites():
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/security-lane.yml").read_text())
    assert _test_mode_unset_problems(workflow) == []  # nosec B101 - regression assertion


@pytest.mark.unit
def test_root_conftest_drops_the_test_flags_under_the_unset_switch():
    text = (REPO_ROOT / "tldw_Server_API/tests/conftest.py").read_text()
    assert 'if os.getenv("TLDW_UNSET_TEST_FLAGS") == "1":' in text  # nosec B101 - regression assertion
    assert 'for _flag in ("TEST_MODE", "TESTING", "TLDW_TEST_MODE"):' in text  # nosec B101 - regression assertion
    assert (REPO_ROOT / TEST_MODE_UNSET_SENTINEL).is_file()  # nosec B101 - regression assertion


@pytest.mark.unit
def test_test_mode_unset_contract_accepts_coverage_flags():
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/security-lane.yml").read_text())
    step = next(s for s in workflow["jobs"]["security-required"]["steps"] if s.get("name") == TEST_MODE_UNSET_STEP)
    step["run"] = step["run"].replace("pytest -q", "pytest --cov=tldw_Server_API --confcutdir=. -q")
    assert _test_mode_unset_problems(workflow) == []  # nosec B101 - regression assertion


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("drop-suite", "step does not run tldw_Server_API/tests/AuthNZ_Unit"),
        ("drop-sentinel", f"step does not run {TEST_MODE_UNSET_SENTINEL}"),
        ("narrow-k", "step narrows the run with -k"),
        ("narrow-m", "step narrows the run with -m"),
        ("deselect", "step narrows the run with --deselect=tldw_Server_API/tests/Security/test_csrf_binding.py"),
        ("ignore", "step narrows the run with --ignore=tldw_Server_API/tests/Security"),
        ("or-true", "step can swallow a failure with ||"),
        ("pipe-tee", "step can swallow a failure with |"),
        ("addopts-step", "step env sets PYTEST_ADDOPTS"),
        ("addopts-job", "job env sets PYTEST_ADDOPTS"),
        ("addopts-workflow", "workflow env sets PYTEST_ADDOPTS"),
        ("collect-only", "step narrows the run with --collect-only"),
        ("set-plus-e", "step can swallow a failure with +e"),
        ("no-pytest", "step does not invoke pytest"),
        ("set-test-mode", "step env sets TEST_MODE"),
        ("job-testing", "job env sets TESTING"),
        ("no-docker-dropped", "step does not set TLDW_TEST_NO_DOCKER=1"),
        ("unset-switch-dropped", "step does not set TLDW_UNSET_TEST_FLAGS=1"),
        ("autoload-dropped", "step does not set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"),
        ("continue-on-error", "step is continue-on-error"),
        ("narrow-if", "step does not run on every backend change in the full lane"),
    ],
)
def test_test_mode_unset_contract_fails_when_the_step_changes(mutation: str, expected: str):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/security-lane.yml").read_text())
    job = workflow["jobs"]["security-required"]
    step = next(s for s in job["steps"] if s.get("name") == TEST_MODE_UNSET_STEP)
    edits = {
        "drop-suite": lambda: step.update(run=step["run"].replace("tldw_Server_API/tests/AuthNZ_Unit", "")),
        "drop-sentinel": lambda: step.update(run=step["run"].replace(TEST_MODE_UNSET_SENTINEL, "")),
        "narrow-k": lambda: step.update(run=step["run"].replace("pytest -q", 'pytest -k "not csrf" -q')),
        "narrow-m": lambda: step.update(run=step["run"].replace("pytest -q", 'pytest -m "not slow" -q')),
        "deselect": lambda: step.update(run=step["run"].replace("pytest -q", "pytest --deselect=tldw_Server_API/tests/Security/test_csrf_binding.py -q")),
        "ignore": lambda: step.update(run=step["run"].replace("pytest -q", "pytest --ignore=tldw_Server_API/tests/Security -q")),
        "pipe-tee": lambda: step.update(run=step["run"].rstrip() + " | tee pytest.log\n"),
        "addopts-step": lambda: step["env"].update(PYTEST_ADDOPTS="--ignore=tldw_Server_API/tests/Security"),
        "addopts-job": lambda: job.setdefault("env", {}).update(PYTEST_ADDOPTS="-k x"),
        "addopts-workflow": lambda: workflow.setdefault("env", {}).update(PYTEST_ADDOPTS="-k x"),
        "collect-only": lambda: step.update(run=step["run"].replace("pytest -q", "pytest --collect-only -q")),
        "or-true": lambda: step.update(run=step["run"].rstrip() + " || true\n"),
        "set-plus-e": lambda: step.update(run="set +e\n" + step["run"]),
        "no-pytest": lambda: step.update(run="echo skipped\n"),
        "set-test-mode": lambda: step["env"].update(TEST_MODE="true"),
        "job-testing": lambda: job.setdefault("env", {}).update(TESTING="true"),
        "no-docker-dropped": lambda: step["env"].pop("TLDW_TEST_NO_DOCKER"),
        "unset-switch-dropped": lambda: step["env"].pop("TLDW_UNSET_TEST_FLAGS"),
        "autoload-dropped": lambda: step["env"].pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD"),
        "continue-on-error": lambda: step.update({"continue-on-error": True}),
        "narrow-if": lambda: step.update({"if": "needs.changes.outputs.security_relevant_changed == 'true'"}),
    }
    edits[mutation]()
    assert _test_mode_unset_problems(workflow) == [expected]  # nosec B101 - regression assertion


@pytest.mark.unit
@pytest.mark.parametrize("edit", ["mid-command", "end-of-command"])
def test_test_mode_unset_contract_splits_unspaced_operators(edit: str):
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/security-lane.yml").read_text())
    step = next(s for s in workflow["jobs"]["security-required"]["steps"] if s.get("name") == TEST_MODE_UNSET_STEP)
    assert "--timeout=300" in step["run"]  # nosec B101 - the mid-command edit needs it
    if edit == "mid-command":
        step["run"] = step["run"].replace("--timeout=300", "--timeout=300|true")
    else:
        step["run"] = step["run"].rstrip() + "|tee pytest.log\n"
    assert "step can swallow a failure with |" in _test_mode_unset_problems(workflow)  # nosec B101


# TASK-13950.10: packages/ui has no lint of its own, so these frontend-required steps are
# the only thing enforcing its lint, boundary, size and import-cycle ratchets.
SHARED_UI_RATCHETS = {
    "Run shared UI lint and hook enforcement": "node scripts/check-shared-hooks.mjs",
    "Run shared UI import-cycle ratchet": "bun scripts/check-ui-import-cycles.mjs",
}


def _step_commands(run: str) -> list[str]:
    """The lines a step's shell runs: blank lines and comments do not count."""
    lines = (line.strip() for line in run.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


@pytest.mark.unit
@pytest.mark.parametrize(("name", "command"), SHARED_UI_RATCHETS.items())
def test_frontend_required_runs_the_shared_ui_ratchets(name: str, command: str) -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-required.yml").read_text())
    steps = workflow["jobs"]["frontend-required"]["steps"]
    names = [step.get("name") for step in steps]
    assert names.count(name) == 1, f"frontend-required must run {name!r}"  # nosec B101 - regression assertion
    step = steps[names.index(name)]
    lint = steps[names.index("Run frontend lint")]
    assert _step_commands(step["run"]) == [command]  # nosec B101 - regression assertion
    assert step["working-directory"] == "apps/tldw-frontend"  # nosec B101 - regression assertion
    assert step["if"] == lint["if"], "runs whenever the WebUI lint does"  # nosec B101 - regression assertion
    assert not step.get("continue-on-error", False)  # nosec B101 - regression assertion
    assert names.index("Install frontend dependencies") < names.index(name)  # nosec B101 - regression assertion


def test_backend_required_enforces_code_ratchets():
    """This file runs in the same step, so dropping a ratchet from it fails the gate itself."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    assert "tldw_Server_API/tests/CI/test_license_first_workflow_contracts.py" in gate["run"]  # nosec B101
    assert "tldw_Server_API/tests/lint/test_keyword_identity_ratchet.py" in gate["run"]  # nosec B101


def _run_words(run: str) -> set[str]:
    """Shell words of a step's ``run`` text, with comments dropped.

    A commented-out suite path must not satisfy a contract that the gate runs it. As in
    bash, a comment ends at the physical newline, even after a line continuation.
    """
    return set(shlex.split(run, comments=True))


def test_run_words_ignore_commented_out_paths():
    run = "pytest -q \\\n  # tests/lint/test_disabled.py \\\n  tests/lint/test_enabled.py  # trailing note\n"
    words = _run_words(run)
    assert "tests/lint/test_enabled.py" in words  # nosec B101 - regression assertion
    assert "tests/lint/test_disabled.py" not in words  # nosec B101 - regression assertion


def test_backend_required_runs_the_websocket_auth_guards():
    """TASK-13950.7: the WebSocket auth ratchet and route matrix enforce nothing unless
    the required gate runs them. This file runs on the step's first line, so removing
    their line cannot remove this check too."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    steps = workflow["jobs"]["backend-required"]["steps"]
    gate = next(step for step in steps if step.get("name") == "Enforce CI contracts and code ratchets")
    assert not gate.get("continue-on-error", False)  # nosec B101 - regression assertion
    words = _run_words(gate["run"])
    for suite in (
        "tldw_Server_API/tests/lint/test_auth_token_parsing_ratchet.py",
        "tldw_Server_API/tests/AuthNZ/test_websocket_route_auth_matrix.py",
    ):
        assert suite in words, suite  # nosec B101 - regression assertion
    # Plugin autoload is off in this step, so the matrix is time-bounded only if it loads
    # pytest_timeout itself (pyproject sets the limit).
    assert "pytest_timeout" in words  # nosec B101 - regression assertion


def _without_license_wait(
    workflows: dict[str, tuple[dict[str, Any], str]], *, bypass: str
) -> dict[str, tuple[dict[str, Any], str]]:
    """Deep-copy the workflows and strip one part of required-checks.yml's license wait."""
    import copy

    mutated = copy.deepcopy(workflows)
    jobs = mutated["required-checks.yml"][0]["jobs"]
    if bypass == "wait-step-removed":
        jobs["detect"]["steps"] = [step for step in jobs["detect"]["steps"] if step.get("id") != "license"]
    elif bypass == "plan-skips-verdict":
        plan = next(step for step in jobs["detect"]["steps"] if step.get("id") == "plan")
        plan.pop("if")
    elif bypass == "lane-skips-plan":
        jobs["backend"]["if"] = "always()"
    else:
        raise AssertionError(bypass)
    return mutated


@pytest.mark.unit
@pytest.mark.parametrize("bypass", ["wait-step-removed", "plan-skips-verdict", "lane-skips-plan"])
def test_a_deliberate_license_bypass_fails_the_contract(monkeypatch: pytest.MonkeyPatch, bypass: str) -> None:
    """TASK-13386 AC2: a gate that stops waiting on the license verdict must fail, not pass.

    #3013 changed this contract and the tests went stale unnoticed, so the tests themselves are
    checked here: strip part of the orchestrator's license wait (TASK-15788) and the contracts must
    reject it. Each mutation must apply (no KeyError), or this would pass without testing anything.
    """
    import sys

    module = sys.modules[__name__]
    real = _load_ordinary_workflows()
    mutated = _without_license_wait(real, bypass=bypass)  # raises if the target is gone
    monkeypatch.setattr(module, "_load_ordinary_workflows", lambda: mutated)

    # The dependency-graph contract must catch every shape of bypass, and so must the in-job one.
    with pytest.raises(AssertionError):
        test_runner_roots_cannot_bypass_admission_and_checkouts_are_immutable()
    with pytest.raises(AssertionError):
        test_in_job_license_wait_gates_every_later_job()
    # Removing the wait itself, or the plan's wait for it, must also fail the exact-gate contract.
    if bypass != "lane-skips-plan":
        with pytest.raises(AssertionError):
            test_all_ordinary_workflows_keep_the_pr_license_wait()


def test_frontend_critical_journeys_start_real_application_with_declared_provider() -> None:
    """Critical journeys require a ready real backend and a controlled downstream provider."""
    data = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-e2e-tiers.yml").read_text(encoding="utf-8"))
    for name in ("critical", "features", "admin"):
        job = data["jobs"][name]
        assert "TEST_MODE" not in job["env"]
        start = next(step for step in job["steps"] if step.get("name") == "Start backend server")
        assert "exit 1" in start["run"], "Readiness exhaustion must fail before Playwright can skip unavailable APIs"
        assert '-H "X-API-KEY: $SINGLE_USER_API_KEY"' in start["run"], "Readiness must authenticate against the actual protected application health route"
    critical = data["jobs"]["critical"]
    assert critical["env"]["TLDW_LIVE_TIER_UAT"] == "1"
    assert critical["env"]["TLDW_E2E_ALLOW_OFFLINE"] == "0", "Notification journeys require a verified connection, not offline bypass"
    assert critical["env"]["TLDW_UAT390_MODE"] == "deterministic"
    assert critical["env"]["TLDW_UAT390_PROVIDER"] == critical["env"]["UAT_STUDY_PROVIDER"] == "openai"
    assert critical["env"]["TLDW_UAT390_MODEL"] == critical["env"]["UAT_STUDY_MODEL"]
    assert critical["env"]["OPENAI_API_BASE_URL"].startswith("http://127.0.0.1:")
    assert any(step.get("name") == "Start deterministic downstream provider" for step in critical["steps"])


def test_frontend_critical_serves_a_completed_build_instead_of_compiling_routes() -> None:
    """Browser timing must not include dev compilation or source watcher updates."""
    data = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-e2e-tiers.yml").read_text(encoding="utf-8"))
    critical = data["jobs"]["critical"]
    command = critical["env"].get("TLDW_WEB_CMD", "")
    assert "bun run start" in command
    assert ".tmp/frontend-e2e/frontend.log" in command
    steps = critical["steps"]
    build = next(step for step in steps if step.get("name") == "Build frontend for browser tests")
    execution = next(step for step in steps if step.get("name") == "Run critical E2E tests")
    assert steps.index(build) < steps.index(execution)
    assert "bun run build:dev" in build["run"]
    assert "frontend-build.log" in build["run"]
    assert build["shell"] == "bash", "GitHub explicit bash enables pipefail so tee cannot mask build failures"
    assert not build.get("continue-on-error", False)


def test_frontend_critical_keeps_first_attempt_evidence_within_job_deadline() -> None:
    """A failed first pass must report failure and upload its own retained evidence."""
    data = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-e2e-tiers.yml").read_text(encoding="utf-8"))
    steps = data["jobs"]["critical"]["steps"]
    executions = [step for step in steps if "bun run e2e:critical" in step.get("run", "")]
    assert len(executions) == 1, "A second full run overwrites results and exhausts the upload deadline"
    run = executions[0]
    assert not run.get("continue-on-error", False)
    assert run["timeout-minutes"] < data["jobs"]["critical"]["timeout-minutes"] - 5
    assert "--retries=0" in run["run"]
    assert "--trace=retain-on-failure" in run["run"]
    assert "--reporter=list,json" in run["run"]
    assert run["env"]["PLAYWRIGHT_JSON_OUTPUT_NAME"].endswith("/results.json")
    upload = next(step for step in steps if step.get("name") == "Upload test artifacts")
    # Uploads after any failure; not for a cancelled run. The orchestrator refuses a license wait or
    # change detection that did not pass before this lane starts (TASK-15788).
    assert upload["if"] == "always() && !cancelled()"
    assert "test-results/" in upload["with"]["path"]
    assert ".tmp/frontend-e2e/" in upload["with"]["path"]
    assert upload["with"]["include-hidden-files"] is True


MOVED_E2E_PATHS = [
    "tldw_Server_API/app/core/Provider_Credentials/byok_runtime.py",
    "tldw_Server_API/app/core/Provider_Credentials/repos/user_provider_secrets_repo.py",
    "tldw_Server_API/app/core/Usage/llm_budget_guard.py",
    "tldw_Server_API/app/core/Usage/llm_budget_middleware.py",
    "tldw_Server_API/app/services/authnz_scheduler.py",
]
AUTHNZ_FLOOR_TARGETS = {
    "tldw_Server_API/app/core/AuthNZ",
    "tldw_Server_API/app/core/Provider_Credentials",
    "tldw_Server_API.app.core.Usage.llm_budget_guard",
    "tldw_Server_API.app.core.Usage.llm_budget_middleware",
    "tldw_Server_API.app.services.authnz_scheduler",
}


@pytest.mark.unit
def test_moved_provider_credential_code_keeps_authnz_ci_posture() -> None:
    """TASK-13950.17: code moved out of core/AuthNZ keeps AuthNZ's e2e trigger and coverage floor."""
    from Helper_Scripts.ci.path_classifier import classify_paths

    assert [path for path in MOVED_E2E_PATHS if not classify_paths([path])["e2e_changed"]] == []  # nosec B101
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/coverage-required.yml").read_text())
    floor = next(
        step for step in workflow["jobs"]["authnz-coverage"]["steps"] if step.get("name") == "AuthNZ coverage floor"
    )
    words = shlex.split(floor["run"].replace("\\\n", " "), comments=True)
    assert {word.split("=", 1)[1] for word in words if word.startswith("--cov=")} >= AUTHNZ_FLOOR_TARGETS  # nosec B101
    assert "--cov-fail-under=35" in words  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    "guard",
    [
        "tldw_Server_API/tests/lint/test_authnz_alias_imports.py",
        "tldw_Server_API/tests/AuthNZ/unit/test_backend_detection_guardrail.py",
        "tldw_Server_API/tests/AuthNZ/unit/test_guardrail_sql_audit.py",
        "tldw_Server_API/tests/CI/test_license_first_workflow_contracts.py",
    ],
)
def test_backend_required_enforces_provider_credential_guards(guard: str) -> None:
    """TASK-13950.17: the alias gate, the widened AuthNZ guardrails and the CI-posture pins run in a required step."""
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    gate = next(
        step
        for step in workflow["jobs"]["backend-required"]["steps"]
        if step.get("name") == "Enforce CI contracts and code ratchets"
    )
    assert not gate.get("continue-on-error", False)  # nosec B101
    assert guard in shlex.split(gate["run"].replace("\\\n", " "), comments=True)  # nosec B101


def test_frontend_critical_always_reports_so_it_can_be_a_required_check() -> None:
    """A workflow that never triggers never reports its required check, blocking the PR forever.

    Since TASK-15788 the browser tiers are a lane of required-checks.yml, whose pull_request trigger
    has no `paths:` filter. Its plan is the path scope (backend_changed or e2e_changed, on main PRs and
    `run-e2e`-labelled dev PRs), and its aggregate never skips. Whenever the lane is called, `critical`
    runs. A direct dispatch (the nightly) names it differently, so its check is never the protected name.
    """
    orchestrator = yaml.safe_load((REPO_ROOT / ".github/workflows/required-checks.yml").read_text(encoding="utf-8"))
    assert "paths" not in _trigger(orchestrator)["pull_request"]
    assert orchestrator["jobs"]["e2e-critical"]["with"] == {"tier": "critical"}
    data = yaml.safe_load((REPO_ROOT / ".github/workflows/frontend-e2e-tiers.yml").read_text(encoding="utf-8"))
    critical = data["jobs"]["critical"]
    assert critical["name"] == (
        "${{ github.event_name == 'workflow_dispatch' && 'E2E Critical (dispatch)' || 'E2E Critical (Tier 1 + Journeys)' }}"
    )
    assert "needs" not in critical
    assert _normalized(critical["if"]) == _normalized("inputs.tier == 'critical' || inputs.tier == 'all-tiers'")
    assert _trigger(data)["workflow_call"]["outputs"]["verdict"]["value"] == "${{ jobs.critical.result }}"


# TASK-13950.23: the ChaCha owner-isolation files run on PostgreSQL in a required, path-gated job.
OWNER_ISOLATION_JOB = "chacha-owner-isolation"
OWNER_ISOLATION_CHECK_STEP = "Require ChaCha owner isolation to have passed"
_OWNER_ISOLATION_PATH_RE = re.compile(r"^tldw_Server_API/tests/\S+\.py$")


def _mentions_owner_isolation_mark(node: ast.AST) -> bool:
    return any(
        isinstance(sub, ast.Attribute) and sub.attr == "owner_isolation" and isinstance(sub.value, ast.Attribute)
        and sub.value.attr == "mark"
        for sub in ast.walk(node)
    )


def _owner_isolation_marked_files() -> set[str]:
    """Test files whose module-level ``pytestmark`` carries ``pytest.mark.owner_isolation`` (by AST)."""
    return set(_scan_owner_isolation_marked_files())


@functools.lru_cache(maxsize=1)
def _scan_owner_isolation_marked_files() -> frozenset[str]:
    marked: set[str] = set()
    for path in (REPO_ROOT / "tldw_Server_API" / "tests").rglob("test_*.py"):
        if "owner_isolation" not in path.read_text(encoding="utf-8", errors="ignore"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
            if (
                any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets)
                and node.value is not None
                and _mentions_owner_isolation_mark(node.value)
            ):
                marked.add(path.relative_to(REPO_ROOT).as_posix())
    return frozenset(marked)


# backend_changed:chacha_owner_scope_changed:result -- the only outcomes the required check may accept
# (owner decision 2026-11-21: the job runs only when ChaCha paths change).
OWNER_ISOLATION_ACCEPTED = "true:true:success|true:false:skipped|false:*:skipped) ;;"


def _owner_isolation_job_problems(workflow: dict[str, Any], marked_files: set[str]) -> list[str]:
    jobs = workflow["jobs"]
    if OWNER_ISOLATION_JOB not in jobs:
        return [f"no {OWNER_ISOLATION_JOB} job"]
    job = jobs[OWNER_ISOLATION_JOB]
    problems = ["job is continue-on-error"] if job.get("continue-on-error", False) else []
    steps = job.get("steps", [])
    if not any(str(step.get("env", {}).get("TLDW_TEST_POSTGRES_REQUIRED")) == "1" for step in steps):
        problems.append("job does not require PostgreSQL")
    pytest_steps = [step for step in steps if "pytest" in step.get("run", "")]
    listed: set[str] = set()
    checked: set[str] = set()
    has_check = False
    for step in pytest_steps:
        # The pytest command, then the junit check ("python - <report> <files> <<'PY'" and its body).
        command, sep, check = step["run"].partition("python - ")
        command_tokens = _step_run_tokens(command)
        listed |= {t for t in command_tokens if _OWNER_ISOLATION_PATH_RE.match(t)}
        for token in sorted(command_tokens):
            if token in ("-m", "-k") or token.startswith(("-m=", "-k=", "--deselect", "--ignore")):
                problems.append(f"pytest command selects a subset with {token}")
        if sep:
            has_check = True
            lines = [line.strip() for line in check.splitlines()]
            checked |= {t for t in _step_run_tokens(check.split("<<", 1)[0]) if _OWNER_ISOLATION_PATH_RE.match(t)}
            if "if skipped or missing:" not in lines or "sys.exit(1)" not in lines:
                problems.append("junit check does not exit non-zero on skipped or missing cases")
    if not has_check:
        problems.append("job has no junit skipped/missing check")
    problems += [f"job does not run {path}" for path in sorted(marked_files - listed)]
    if has_check:
        problems += [f"junit check does not cover {path}" for path in sorted(marked_files - checked)]
    problems += [f"job runs unmarked {path}" for path in sorted((listed | checked) - marked_files)]
    gate = jobs["backend-required"]
    if OWNER_ISOLATION_JOB not in gate.get("needs", []):
        problems.append(f"backend-required does not wait for {OWNER_ISOLATION_JOB}")
    checks = [s for s in gate["steps"] if s.get("name") == OWNER_ISOLATION_CHECK_STEP]
    if len(checks) != 1 or f"needs.{OWNER_ISOLATION_JOB}.result" not in str(checks[0].get("env", {})):
        problems.append(f"backend-required has no {OWNER_ISOLATION_CHECK_STEP!r} step reading the job result")
    elif OWNER_ISOLATION_ACCEPTED not in [line.strip() for line in checks[0].get("run", "").splitlines()]:
        problems.append("required check accepts outcomes other than the three approved ones")
    return problems


def _backend_required_workflow() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())


@pytest.mark.unit
def test_backend_required_runs_every_owner_isolation_file():
    marked = _owner_isolation_marked_files()
    assert len(marked) >= 8  # nosec B101 - the marker scan must find Task 3a's files
    assert "tldw_Server_API/tests/DB_Management/test_owner_isolation_skip_fails.py" not in marked  # nosec B101
    assert _owner_isolation_job_problems(_backend_required_workflow(), marked) == []  # nosec B101


def _owner_isolation_pytest_step(workflow: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in workflow["jobs"][OWNER_ISOLATION_JOB]["steps"] if "pytest" in s.get("run", ""))


@pytest.mark.unit
@pytest.mark.parametrize("mutation", ["dropped", "commented-out"])
def test_owner_isolation_contract_fails_when_a_file_leaves_the_job(mutation: str):
    workflow = _backend_required_workflow()
    marked = _owner_isolation_marked_files()
    path = sorted(marked)[0]
    step = _owner_isolation_pytest_step(workflow)
    # Only the pytest command: the junit check lists the files separately and is pinned on its own.
    command, sep, check = step["run"].partition("python - ")
    lines = command.splitlines()
    if mutation == "dropped":
        command = "\n".join(line for line in lines if path not in line)
    else:
        command = "\n".join(line.replace(path, f"# {path}") for line in lines)
    step["run"] = command + "\n" + sep + check
    assert _owner_isolation_job_problems(workflow, marked) == [f"job does not run {path}"]  # nosec B101


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_an_unmarked_file_is_listed():
    workflow = _backend_required_workflow()
    extra = "tldw_Server_API/tests/DB_Management/test_not_marked.py"
    step = _owner_isolation_pytest_step(workflow)
    step["run"] = step["run"].replace("pytest ", f"pytest {extra} ", 1)
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        f"job runs unmarked {extra}"
    ]


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_the_job_is_continue_on_error():
    workflow = _backend_required_workflow()
    workflow["jobs"][OWNER_ISOLATION_JOB]["continue-on-error"] = True
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        "job is continue-on-error"
    ]


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_postgres_is_not_required():
    workflow = _backend_required_workflow()
    for step in workflow["jobs"][OWNER_ISOLATION_JOB]["steps"]:
        step.get("env", {}).pop("TLDW_TEST_POSTGRES_REQUIRED", None)
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        "job does not require PostgreSQL"
    ]


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_the_gate_does_not_wait_for_the_job():
    workflow = _backend_required_workflow()
    workflow["jobs"]["backend-required"]["needs"].remove(OWNER_ISOLATION_JOB)
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        f"backend-required does not wait for {OWNER_ISOLATION_JOB}"
    ]


@pytest.mark.unit
def test_chacha_owner_scope_flag_lists_every_marked_file():
    from Helper_Scripts.ci.path_classifier import CHACHA_OWNER_SCOPE_GLOBS

    listed = {g for g in CHACHA_OWNER_SCOPE_GLOBS if g.startswith("tldw_Server_API/tests/") and g.endswith(".py")}
    listed.discard("tldw_Server_API/tests/_plugins/postgres.py")
    listed.discard("tldw_Server_API/tests/ChaChaNotesDB/conftest.py")
    assert listed == _owner_isolation_marked_files()  # nosec B101


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_the_required_check_accepts_more() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/backend-required.yml").read_text())
    check = next(
        s for s in workflow["jobs"]["backend-required"]["steps"] if s.get("name") == OWNER_ISOLATION_CHECK_STEP
    )
    check["run"] = check["run"].replace("true:true:success|", "true:true:success|true:true:failure|")
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        "required check accepts outcomes other than the three approved ones"
    ]


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["-m", "-k", "--deselect", "--ignore", "-m=", "--deselect="])
def test_owner_isolation_contract_fails_when_pytest_selects_a_subset(flag: str) -> None:
    workflow = _backend_required_workflow()
    step = _owner_isolation_pytest_step(workflow)
    step["run"] = step["run"].replace("--durations=15", f'--durations=15 {flag} "not postgres"', 1)
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        f"pytest command selects a subset with {flag}"
    ]


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_the_junit_check_misses_a_file() -> None:
    workflow = _backend_required_workflow()
    marked = _owner_isolation_marked_files()
    path = sorted(marked)[0]
    step = _owner_isolation_pytest_step(workflow)
    command, sep, check = step["run"].partition("python - ")
    step["run"] = command + sep + "\n".join(line for line in check.splitlines() if path not in line)
    assert _owner_isolation_job_problems(workflow, marked) == [f"junit check does not cover {path}"]  # nosec B101


@pytest.mark.unit
def test_owner_isolation_contract_fails_when_the_junit_check_is_deleted() -> None:
    workflow = _backend_required_workflow()
    step = _owner_isolation_pytest_step(workflow)
    step["run"] = step["run"].partition("python - ")[0]
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        "job has no junit skipped/missing check"
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("if skipped or missing:", "if skipped:"),
        ("sys.exit(1)", "sys.exit(0)"),
    ],
)
def test_owner_isolation_contract_fails_when_the_junit_check_stops_failing(old: str, new: str) -> None:
    workflow = _backend_required_workflow()
    step = _owner_isolation_pytest_step(workflow)
    assert old in step["run"]  # nosec B101
    step["run"] = step["run"].replace(old, new)
    assert _owner_isolation_job_problems(workflow, _owner_isolation_marked_files()) == [  # nosec B101
        "junit check does not exit non-zero on skipped or missing cases"
    ]


# TASK-13950.24: the RAG pipeline golden and pipeline tests run in a required, path-gated job.
RAG_GATE_JOB = "rag-pipeline"
RAG_GATE_CHECK_STEP = "Require the RAG pipeline gate to have passed"
_RAG_GATE_PATH_RE = re.compile(r"^tldw_Server_API/tests/\S+\.py$")
# backend_changed:rag_pipeline_changed:result -- the only outcomes the required check may accept.
RAG_GATE_ACCEPTED = "true:true:success|true:false:skipped|false:*:skipped) ;;"


def _rag_gate_tests() -> tuple[str, ...]:
    from Helper_Scripts.ci.path_classifier import RAG_PIPELINE_GATE_TESTS

    return RAG_PIPELINE_GATE_TESTS


def _rag_pipeline_job_problems(workflow: dict[str, Any]) -> list[str]:
    """Problems with the ``rag-pipeline`` job and its required check; the file list is the classifier's."""
    expected = set(_rag_gate_tests())
    jobs = workflow["jobs"]
    if RAG_GATE_JOB not in jobs:
        return [f"no {RAG_GATE_JOB} job"]
    job = jobs[RAG_GATE_JOB]
    problems = ["job is continue-on-error"] if job.get("continue-on-error", False) else []
    steps = job.get("steps", [])
    if not any(str(step.get("env", {}).get("TLDW_TEST_POSTGRES_REQUIRED")) == "1" for step in steps):
        problems.append("job does not require PostgreSQL")
    listed: set[str] = set()
    checked: set[str] = set()
    has_check = False
    for step in [step for step in steps if "pytest" in step.get("run", "")]:
        command, sep, check = step["run"].partition("python - ")
        command_tokens = _step_run_tokens(command)
        listed |= {t for t in command_tokens if _RAG_GATE_PATH_RE.match(t)}
        for token in sorted(command_tokens):
            if token in ("-m", "-k") or token.startswith(("-m=", "-k=", "--deselect", "--ignore")):
                problems.append(f"pytest command selects a subset with {token}")
        if sep:
            has_check = True
            lines = [line.strip() for line in check.splitlines()]
            checked |= {t for t in _step_run_tokens(check.split("<<", 1)[0]) if _RAG_GATE_PATH_RE.match(t)}
            if "if skipped or missing:" not in lines or "sys.exit(1)" not in lines:
                problems.append("junit check does not exit non-zero on skipped or missing cases")
    if not has_check:
        problems.append("job has no junit skipped/missing check")
    problems += [f"job does not run {path}" for path in sorted(expected - listed)]
    if has_check:
        problems += [f"junit check does not cover {path}" for path in sorted(expected - checked)]
    problems += [f"job runs unlisted {path}" for path in sorted((listed | checked) - expected)]
    gate = jobs["backend-required"]
    if RAG_GATE_JOB not in gate.get("needs", []):
        problems.append(f"backend-required does not wait for {RAG_GATE_JOB}")
    checks = [s for s in gate["steps"] if s.get("name") == RAG_GATE_CHECK_STEP]
    if len(checks) != 1 or f"needs.{RAG_GATE_JOB}.result" not in str(checks[0].get("env", {})):
        problems.append(f"backend-required has no {RAG_GATE_CHECK_STEP!r} step reading the job result")
    elif RAG_GATE_ACCEPTED not in [line.strip() for line in checks[0].get("run", "").splitlines()]:
        problems.append("required check accepts outcomes other than the three approved ones")
    return problems


def _rag_gate_pytest_step(workflow: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in workflow["jobs"][RAG_GATE_JOB]["steps"] if "pytest" in s.get("run", ""))


@pytest.mark.unit
def test_backend_required_runs_the_rag_pipeline_gate():
    assert len(_rag_gate_tests()) >= 50  # nosec B101
    assert _rag_pipeline_job_problems(_backend_required_workflow()) == []  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("mutation", ["dropped", "commented-out"])
def test_rag_gate_contract_fails_when_a_file_leaves_the_job(mutation: str):
    workflow = _backend_required_workflow()
    path = _rag_gate_tests()[0]
    step = _rag_gate_pytest_step(workflow)
    # Only the pytest command: the junit check lists the files separately and is pinned on its own.
    command, sep, check = step["run"].partition("python - ")
    lines = command.splitlines()
    if mutation == "dropped":
        command = "\n".join(line for line in lines if path not in line)
    else:
        command = "\n".join(line.replace(path, f"# {path}") for line in lines)
    step["run"] = command + "\n" + sep + check
    assert _rag_pipeline_job_problems(workflow) == [f"job does not run {path}"]  # nosec B101


@pytest.mark.unit
def test_rag_gate_contract_fails_when_an_unlisted_file_is_run():
    workflow = _backend_required_workflow()
    extra = "tldw_Server_API/tests/RAG_NEW/unit/test_not_listed.py"
    step = _rag_gate_pytest_step(workflow)
    step["run"] = step["run"].replace("pytest ", f"pytest {extra} ", 1)
    assert _rag_pipeline_job_problems(workflow) == [f"job runs unlisted {extra}"]  # nosec B101


@pytest.mark.unit
def test_rag_gate_contract_fails_when_the_job_is_continue_on_error():
    workflow = _backend_required_workflow()
    workflow["jobs"][RAG_GATE_JOB]["continue-on-error"] = True
    assert _rag_pipeline_job_problems(workflow) == ["job is continue-on-error"]  # nosec B101


@pytest.mark.unit
def test_rag_gate_contract_fails_when_postgres_is_not_required():
    workflow = _backend_required_workflow()
    for step in workflow["jobs"][RAG_GATE_JOB]["steps"]:
        step.get("env", {}).pop("TLDW_TEST_POSTGRES_REQUIRED", None)
    assert _rag_pipeline_job_problems(workflow) == ["job does not require PostgreSQL"]  # nosec B101


@pytest.mark.unit
def test_rag_gate_contract_fails_when_the_gate_does_not_wait_for_the_job():
    workflow = _backend_required_workflow()
    workflow["jobs"]["backend-required"]["needs"].remove(RAG_GATE_JOB)
    assert _rag_pipeline_job_problems(workflow) == [  # nosec B101
        f"backend-required does not wait for {RAG_GATE_JOB}"
    ]


@pytest.mark.unit
def test_rag_gate_contract_fails_when_the_required_check_is_missing():
    workflow = _backend_required_workflow()
    steps = workflow["jobs"]["backend-required"]["steps"]
    steps[:] = [s for s in steps if s.get("name") != RAG_GATE_CHECK_STEP]
    assert _rag_pipeline_job_problems(workflow) == [  # nosec B101
        f"backend-required has no {RAG_GATE_CHECK_STEP!r} step reading the job result"
    ]


@pytest.mark.unit
def test_rag_gate_contract_fails_when_the_accepted_outcomes_change() -> None:
    workflow = _backend_required_workflow()
    check = next(s for s in workflow["jobs"]["backend-required"]["steps"] if s.get("name") == RAG_GATE_CHECK_STEP)
    check["run"] = check["run"].replace("true:true:success|", "true:true:success|true:true:failure|")
    assert _rag_pipeline_job_problems(workflow) == [  # nosec B101
        "required check accepts outcomes other than the three approved ones"
    ]


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["-m", "-k", "--deselect", "--ignore", "-m=", "--deselect="])
def test_rag_gate_contract_fails_when_pytest_selects_a_subset(flag: str) -> None:
    workflow = _backend_required_workflow()
    step = _rag_gate_pytest_step(workflow)
    step["run"] = step["run"].replace("--durations=15", f'--durations=15 {flag} "not postgres"', 1)
    assert _rag_pipeline_job_problems(workflow) == [f"pytest command selects a subset with {flag}"]  # nosec B101


@pytest.mark.unit
def test_rag_gate_contract_fails_when_the_junit_check_misses_a_file() -> None:
    workflow = _backend_required_workflow()
    path = _rag_gate_tests()[0]
    step = _rag_gate_pytest_step(workflow)
    command, sep, check = step["run"].partition("python - ")
    step["run"] = command + sep + "\n".join(line for line in check.splitlines() if path not in line)
    assert _rag_pipeline_job_problems(workflow) == [f"junit check does not cover {path}"]  # nosec B101


@pytest.mark.unit
def test_rag_gate_contract_fails_when_the_junit_check_is_deleted() -> None:
    workflow = _backend_required_workflow()
    step = _rag_gate_pytest_step(workflow)
    step["run"] = step["run"].partition("python - ")[0]
    assert _rag_pipeline_job_problems(workflow) == ["job has no junit skipped/missing check"]  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("if skipped or missing:", "if skipped:"),
        ("sys.exit(1)", "sys.exit(0)"),
    ],
)
def test_rag_gate_contract_fails_when_the_junit_check_stops_failing(old: str, new: str) -> None:
    workflow = _backend_required_workflow()
    step = _rag_gate_pytest_step(workflow)
    assert old in step["run"]  # nosec B101
    step["run"] = step["run"].replace(old, new)
    assert _rag_pipeline_job_problems(workflow) == [  # nosec B101
        "junit check does not exit non-zero on skipped or missing cases"
    ]


@pytest.mark.unit
def test_rag_pipeline_globs_cover_every_gate_test():
    from fnmatch import fnmatch

    from Helper_Scripts.ci.path_classifier import RAG_PIPELINE_GLOBS

    uncovered = [t for t in _rag_gate_tests() if not any(fnmatch(t, g) for g in RAG_PIPELINE_GLOBS)]
    assert uncovered == []  # nosec B101


@pytest.mark.unit
def test_rag_pipeline_gate_lists_every_pipeline_test_file():
    from Helper_Scripts.ci.path_classifier import RAG_PIPELINE_GATE_EXCLUDED, RAG_PIPELINE_GATE_TESTS

    listed = set(RAG_PIPELINE_GATE_TESTS)
    excluded = set(RAG_PIPELINE_GATE_EXCLUDED)
    assert not (listed & excluded)  # nosec B101
    assert all(reason.strip() for reason in RAG_PIPELINE_GATE_EXCLUDED.values())  # nosec B101
    tests_root = REPO_ROOT / "tldw_Server_API" / "tests"
    found = {
        path.relative_to(REPO_ROOT).as_posix()
        for sub in ("RAG_NEW", "RAG")
        for path in (tests_root / sub).rglob("test_*.py")
        if "unified_pipeline" in path.read_text(encoding="utf-8", errors="ignore")
    }
    assert sorted(found - listed - excluded) == []  # nosec B101
    assert sorted((listed | excluded) - {p.relative_to(REPO_ROOT).as_posix() for p in tests_root.rglob("test_*.py")}) == []  # nosec B101


# TASK-13950.25: the chat executors golden and chat service tests run in a required, path-gated job.
CHAT_GATE_JOB = "chat-executors"
CHAT_GATE_CHECK_STEP = "Require chat-executors gate to have passed"
_CHAT_GATE_PATH_RE = re.compile(r"^tldw_Server_API/tests/\S+\.py$")
# backend_changed:chat_executors_changed:result -- the only outcomes the required check may accept.
CHAT_GATE_ACCEPTED = "true:true:success|true:false:skipped|false:*:skipped) ;;"


def _chat_gate_lists() -> tuple[tuple[str, ...], dict[str, str], dict[str, str]]:
    from Helper_Scripts.ci.path_classifier import (
        CHAT_EXECUTORS_GATE_DESELECT,
        CHAT_EXECUTORS_GATE_EXCLUDED,
        CHAT_EXECUTORS_GATE_TESTS,
    )

    return CHAT_EXECUTORS_GATE_TESTS, CHAT_EXECUTORS_GATE_DESELECT, CHAT_EXECUTORS_GATE_EXCLUDED


def _chat_executors_job_problems(workflow: dict[str, Any]) -> list[str]:
    """Problems with the ``chat-executors`` job and its required check; the lists are the classifier's.

    Unlike ``rag-pipeline``, the job may pass ``--deselect=<id>``, but only for the ids the classifier
    lists with a reason. ``-m``, ``-k`` and ``--ignore`` stay banned.
    """
    tests, deselect, _excluded = _chat_gate_lists()
    expected = set(tests)
    jobs = workflow["jobs"]
    if CHAT_GATE_JOB not in jobs:
        return [f"no {CHAT_GATE_JOB} job"]
    job = jobs[CHAT_GATE_JOB]
    problems = ["job is continue-on-error"] if job.get("continue-on-error", False) else []
    steps = job.get("steps", [])
    if not any(str(step.get("env", {}).get("TLDW_TEST_POSTGRES_REQUIRED")) == "1" for step in steps):
        problems.append("job does not require PostgreSQL")
    if not any(service.get("image") for service in job.get("services", {}).values()):
        problems.append("job has no postgres service")
    listed: set[str] = set()
    checked: set[str] = set()
    deselected: set[str] = set()
    has_check = False
    for step in [step for step in steps if "pytest" in step.get("run", "")]:
        command, sep, check = step["run"].partition("python - ")
        command_tokens = _step_run_tokens(command)
        listed |= {t for t in command_tokens if _CHAT_GATE_PATH_RE.match(t)}
        for token in sorted(t.strip("'\"") for t in command_tokens):  # the deselect ids are quoted in the YAML
            if token.startswith("--deselect="):
                deselected.add(token.removeprefix("--deselect="))
            elif token == "--deselect" or token.startswith(("-m", "-k", "--ignore")):
                problems.append(f"pytest command selects a subset with {token}")
        if sep:
            has_check = True
            lines = [line.strip() for line in check.splitlines()]
            checked |= {t for t in _step_run_tokens(check.split("<<", 1)[0]) if _CHAT_GATE_PATH_RE.match(t)}
            if "if skipped or missing:" not in lines or "sys.exit(1)" not in lines:
                problems.append("junit check does not exit non-zero on skipped or missing cases")
    if not has_check:
        problems.append("job has no junit skipped/missing check")
    problems += [f"job does not run {path}" for path in sorted(expected - listed)]
    if has_check:
        problems += [f"junit check does not cover {path}" for path in sorted(expected - checked)]
    problems += [f"job runs unlisted {path}" for path in sorted((listed | checked) - expected)]
    problems += [f"job does not deselect {item}" for item in sorted(set(deselect) - deselected)]
    problems += [f"job deselects unlisted {item}" for item in sorted(deselected - set(deselect))]
    gate = jobs["backend-required"]
    if CHAT_GATE_JOB not in gate.get("needs", []):
        problems.append(f"backend-required does not wait for {CHAT_GATE_JOB}")
    checks = [s for s in gate["steps"] if s.get("name") == CHAT_GATE_CHECK_STEP]
    if len(checks) != 1 or f"needs.{CHAT_GATE_JOB}.result" not in str(checks[0].get("env", {})):
        problems.append(f"backend-required has no {CHAT_GATE_CHECK_STEP!r} step reading the job result")
    elif CHAT_GATE_ACCEPTED not in [line.strip() for line in checks[0].get("run", "").splitlines()]:
        problems.append("required check accepts outcomes other than the three approved ones")
    return problems


def _chat_gate_pytest_step(workflow: dict[str, Any]) -> dict[str, Any]:
    return next(s for s in workflow["jobs"][CHAT_GATE_JOB]["steps"] if "pytest" in s.get("run", ""))


@pytest.mark.unit
def test_backend_required_runs_the_chat_executors_gate():
    assert len(_chat_gate_lists()[0]) >= 30  # nosec B101
    assert _chat_executors_job_problems(_backend_required_workflow()) == []  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("mutation", ["dropped", "commented-out"])
def test_chat_gate_contract_fails_when_a_file_leaves_the_job(mutation: str):
    workflow = _backend_required_workflow()
    path = _chat_gate_lists()[0][1]
    step = _chat_gate_pytest_step(workflow)
    command, sep, check = step["run"].partition("python - ")
    lines = command.splitlines()
    if mutation == "dropped":
        command = "\n".join(line for line in lines if path not in line)
    else:
        command = "\n".join(line.replace(path, f"# {path}") for line in lines)
    step["run"] = command + "\n" + sep + check
    assert _chat_executors_job_problems(workflow) == [f"job does not run {path}"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_an_unlisted_file_is_run():
    workflow = _backend_required_workflow()
    extra = "tldw_Server_API/tests/Chat/unit/test_not_listed.py"
    step = _chat_gate_pytest_step(workflow)
    step["run"] = step["run"].replace("pytest ", f"pytest {extra} ", 1)
    assert _chat_executors_job_problems(workflow) == [f"job runs unlisted {extra}"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_job_is_continue_on_error():
    workflow = _backend_required_workflow()
    workflow["jobs"][CHAT_GATE_JOB]["continue-on-error"] = True
    assert _chat_executors_job_problems(workflow) == ["job is continue-on-error"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_postgres_is_not_required():
    workflow = _backend_required_workflow()
    for step in workflow["jobs"][CHAT_GATE_JOB]["steps"]:
        step.get("env", {}).pop("TLDW_TEST_POSTGRES_REQUIRED", None)
    assert _chat_executors_job_problems(workflow) == ["job does not require PostgreSQL"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_postgres_service_is_removed():
    workflow = _backend_required_workflow()
    workflow["jobs"][CHAT_GATE_JOB]["services"] = {}
    assert _chat_executors_job_problems(workflow) == ["job has no postgres service"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_gate_does_not_wait_for_the_job():
    workflow = _backend_required_workflow()
    workflow["jobs"]["backend-required"]["needs"].remove(CHAT_GATE_JOB)
    assert _chat_executors_job_problems(workflow) == [  # nosec B101
        f"backend-required does not wait for {CHAT_GATE_JOB}"
    ]


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_required_check_is_missing():
    workflow = _backend_required_workflow()
    steps = workflow["jobs"]["backend-required"]["steps"]
    steps[:] = [s for s in steps if s.get("name") != CHAT_GATE_CHECK_STEP]
    assert _chat_executors_job_problems(workflow) == [  # nosec B101
        f"backend-required has no {CHAT_GATE_CHECK_STEP!r} step reading the job result"
    ]


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_accepted_outcomes_change() -> None:
    workflow = _backend_required_workflow()
    check = next(s for s in workflow["jobs"]["backend-required"]["steps"] if s.get("name") == CHAT_GATE_CHECK_STEP)
    check["run"] = check["run"].replace("true:true:success|", "true:true:success|true:true:failure|")
    assert _chat_executors_job_problems(workflow) == [  # nosec B101
        "required check accepts outcomes other than the three approved ones"
    ]


@pytest.mark.unit
@pytest.mark.parametrize("flag", ["-m", "-k", "--ignore", "-m=", "--deselect", "-kfoo", "-mslow", "--ignore=x"])
def test_chat_gate_contract_fails_when_pytest_selects_a_subset(flag: str) -> None:
    workflow = _backend_required_workflow()
    step = _chat_gate_pytest_step(workflow)
    step["run"] = step["run"].replace("--durations=15", f'--durations=15 {flag} "not postgres"', 1)
    assert _chat_executors_job_problems(workflow) == [f"pytest command selects a subset with {flag}"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_a_listed_deselect_is_dropped() -> None:
    workflow = _backend_required_workflow()
    item = next(iter(_chat_gate_lists()[1]))
    step = _chat_gate_pytest_step(workflow)
    step["run"] = "\n".join(line for line in step["run"].splitlines() if f"--deselect={item}" not in line)
    assert _chat_executors_job_problems(workflow) == [f"job does not deselect {item}"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_an_unlisted_deselect_is_added() -> None:
    workflow = _backend_required_workflow()
    extra = "tldw_Server_API/tests/Chat/unit/test_chat_executors_golden.py::test_golden_case_matches"
    step = _chat_gate_pytest_step(workflow)
    step["run"] = step["run"].replace("--durations=15", f"--durations=15 --deselect={extra}", 1)
    assert _chat_executors_job_problems(workflow) == [f"job deselects unlisted {extra}"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_junit_check_misses_a_file() -> None:
    workflow = _backend_required_workflow()
    path = _chat_gate_lists()[0][1]
    step = _chat_gate_pytest_step(workflow)
    command, sep, check = step["run"].partition("python - ")
    step["run"] = command + sep + "\n".join(line for line in check.splitlines() if path not in line)
    assert _chat_executors_job_problems(workflow) == [f"junit check does not cover {path}"]  # nosec B101


@pytest.mark.unit
def test_chat_gate_contract_fails_when_the_junit_check_is_deleted() -> None:
    workflow = _backend_required_workflow()
    step = _chat_gate_pytest_step(workflow)
    step["run"] = step["run"].partition("python - ")[0]
    assert _chat_executors_job_problems(workflow) == ["job has no junit skipped/missing check"]  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("if skipped or missing:", "if skipped:"),
        ("sys.exit(1)", "sys.exit(0)"),
    ],
)
def test_chat_gate_contract_fails_when_the_junit_check_stops_failing(old: str, new: str) -> None:
    workflow = _backend_required_workflow()
    step = _chat_gate_pytest_step(workflow)
    assert old in step["run"]  # nosec B101
    step["run"] = step["run"].replace(old, new)
    assert _chat_executors_job_problems(workflow) == [  # nosec B101
        "junit check does not exit non-zero on skipped or missing cases"
    ]


@pytest.mark.unit
def test_chat_executors_globs_cover_every_gate_test_and_the_golden_data():
    from fnmatch import fnmatch

    from Helper_Scripts.ci.path_classifier import CHAT_EXECUTORS_GLOBS

    tests = _chat_gate_lists()[0]
    golden_data = "tldw_Server_API/tests/Chat/unit/golden/chat_executors_golden.json"
    uncovered = [t for t in (*tests, golden_data) if not any(fnmatch(t, g) for g in CHAT_EXECUTORS_GLOBS)]
    assert uncovered == []  # nosec B101


@pytest.mark.unit
def test_chat_executors_gate_lists_are_consistent():
    tests, deselect, excluded = _chat_gate_lists()
    assert not (set(tests) & set(excluded))  # nosec B101
    assert all(reason.strip() for reason in (*deselect.values(), *excluded.values()))  # nosec B101
    on_disk = {p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tldw_Server_API" / "tests").rglob("test_*.py")}
    assert sorted((set(tests) | set(excluded)) - on_disk) == []  # nosec B101
    assert sorted({item.partition("::")[0] for item in deselect} - set(tests)) == []  # nosec B101


def test_the_python_deps_action_restores_on_every_event_and_saves_only_on_push() -> None:
    """TASK-15788: a PR-saved cache is scoped to that PR's merge ref, which no other PR can read, so it
    only evicts useful entries. setup-python's own `cache: pip` saved from every run; the action now
    restores on every event and saves only on push to dev or main."""
    action = yaml.safe_load((REPO_ROOT / ".github/actions/setup-python-deps/action.yml").read_text())
    steps = {step["name"]: step for step in action["runs"]["steps"]}
    assert all("cache" not in (step.get("with") or {}) for step in steps.values()
               if str(step.get("uses", "")).startswith("actions/setup-python@"))
    restore, save = steps["Restore the pip cache"], steps["Save the pip cache"]
    assert restore["uses"] == "actions/cache/restore@v5" and save["uses"] == "actions/cache/save@v5"
    assert restore["with"]["key"] == save["with"]["key"] == "${{ steps.pip-cache-key.outputs.key }}"
    assert _normalized(save["if"]) == _normalized(
        "inputs.enable-pip-cache == 'true' && github.event_name == 'push' && "
        "(github.ref == 'refs/heads/dev' || github.ref == 'refs/heads/main') && "
        "steps.pip-cache.outputs.cache-hit != 'true'"
    )
    names = list(steps)
    assert names.index("Restore the pip cache") < names.index("Install project (uv)") < names.index("Save the pip cache")
    # pre-commit's hook environments follow the same rule.
    hooks = yaml.safe_load((REPO_ROOT / ".github/workflows/pre-commit.yml").read_text())["jobs"]["run-pre-commit"]["steps"]
    by_name = {step.get("name"): step for step in hooks}
    assert by_name["Restore pre-commit hook environments"]["uses"] == "actions/cache/restore@v5"
    assert "if" not in by_name["Restore pre-commit hook environments"]
    assert by_name["Save pre-commit hook environments"]["uses"] == "actions/cache/save@v5"
    assert by_name["Restore pre-commit hook environments"]["id"] == "hook-cache"
    assert by_name["Save pre-commit hook environments"]["if"] == (
        "github.event_name == 'push' && steps.hook-cache.outputs.cache-hit != 'true'"
    )
