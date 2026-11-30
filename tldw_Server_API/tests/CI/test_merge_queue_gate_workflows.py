"""What the merge queue needs from the required workflows (spec sections 4.3, 4.6 and 4.9).

Spec: Docs/superpowers/specs/2026-10-04-merge-queue-design.md. Since TASK-15788 the former gate
workflows are lanes of required-checks.yml, whose aggregate is the one required check; that
workflow, its plan and its aggregate are pinned in test_required_checks_workflow.py. This file pins
the lanes' own contracts, the queue-tick and the queue kick. `frontend-required.yml` and
`frontend-license-gate.yml` have their own tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from fnmatch import fnmatchcase
from itertools import product
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

# The former gate workflows, each now a lane of required-checks.yml (TASK-15788), and the job whose
# result is its `verdict`. security-required.yml holds only the merge queue's kick now; its gate is
# security-lane.yml.
GATES = {
    "backend-required.yml": "backend-required",
    "security-lane.yml": "security-required",
    "e2e-required.yml": "e2e-required",
    "frontend-required.yml": "frontend-required",
    "frontend-e2e-tiers.yml": "critical",
    "pre-commit.yml": "run-pre-commit",
}
# Lanes whose verdict combines jobs: coverage's two floors, container-build-check's matrix.
LANES = (*GATES, "coverage-required.yml", "container-build-check.yml")
ORCHESTRATOR = "required-checks.yml"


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


def _value(expression: str, values: dict[str, str], cancelled: bool = False) -> object:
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
    return result


def _evaluate(expression: str, values: dict[str, str], cancelled: bool = False) -> bool:
    """Whether an `if:` condition holds (see `_value`)."""
    return bool(_value(expression, values, cancelled))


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
    # The orchestrator is the only required workflow a dev PR triggers; its lanes are called.
    assert eligible == {ORCHESTRATOR, "actionlint.yml", "merge-queue.yml"}  # nosec B101 -- Branch routing contract.


@pytest.mark.parametrize("name", LANES)
def test_every_former_gate_is_a_lane_called_once_by_the_orchestrator(name):
    """No lane triggers on pull_request (the orchestrator's aggregate is the required check), each
    reports a `verdict`, and none keeps the jobs the orchestrator now holds: change detection, the
    license wait, the queue-tick, or a concurrency group of its own (TASK-15788)."""
    triggers = _triggers(name)
    expected = {"workflow_call", "workflow_dispatch"} if name == "frontend-e2e-tiers.yml" else {"workflow_call"}
    assert set(triggers) == expected, name
    assert "verdict" in triggers["workflow_call"]["outputs"], name
    wf = _wf(name)
    assert "concurrency" not in wf, name
    assert not {"changes", "admission", "await_license", "queue-tick", "queue-kick"} & set(wf["jobs"]), name
    for job_id, job in wf["jobs"].items():
        assert "needs.changes" not in json.dumps(job), (name, job_id)
        assert "license-first" not in json.dumps(job), (name, job_id)
    callers = [job for job in _wf(ORCHESTRATOR)["jobs"].values() if job.get("uses") == f"./.github/workflows/{name}"]
    assert len(callers) == 1, name


def test_dev_rollups_run_without_their_full_suite_jobs():
    for workflow, heavy_jobs in (
        ("backend-required", ("non-utc-tests", "chacha-owner-isolation", "rag-pipeline", "chat-executors")),
        ("frontend-required", ("frontend-unit-tests", "shared-ui-coverage")),
    ):
        jobs = _wf(f"{workflow}.yml")["jobs"]
        for job_id in heavy_jobs:
            assert " ".join(jobs[job_id]["if"].split()).startswith("github.base_ref != 'dev' && "), job_id  # nosec B101
        assert "github.base_ref != 'dev'" not in jobs[workflow]["if"]  # nosec B101
    report = _wf("frontend-required.yml")["jobs"]["shared-ui-coverage-report"]
    assert "github.base_ref != 'dev'" in report["if"]  # nosec B101


def test_dev_backend_does_not_start_postgres():
    gate = _gate("backend-required.yml")
    image = gate["services"]["postgres"]["image"]
    predicate, _ = image.removeprefix("${{ ").split(" && 'mirror.gcr.io/", 1)
    values = {"inputs.backend_changed": "true"}
    assert not _evaluate(predicate, {**values, "github.base_ref": "dev"})  # nosec B101
    assert _evaluate(predicate, {**values, "github.base_ref": "main"})  # nosec B101


# --- 4.3: the comparison base on a dispatched run ---------------------------------------------


def test_a_dispatch_base_reaches_the_lanes_that_compare_against_it():
    """Without the input a dispatch compares against HEAD^ and can no-op with nothing tested. The
    orchestrator's dispatch takes it and passes it to the lanes that compare against a base."""
    inputs = _triggers(ORCHESTRATOR)["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"base_sha"}
    assert inputs["base_sha"]["type"] == "string" and inputs["base_sha"]["required"] is False
    jobs = _wf(ORCHESTRATOR)["jobs"]
    for name in ("backend-required.yml", "frontend-required.yml", "security-lane.yml"):
        declared = _triggers(name)["workflow_call"]["inputs"]["base_sha"]
        assert declared == {
            "description": "The comparison base of a diagnostic dispatch; empty on pull requests.",
            "type": "string",
            "default": "",
        }, name
        (caller,) = [job for job in jobs.values() if job.get("uses") == f"./.github/workflows/{name}"]
        assert caller["with"]["base_sha"] == "${{ inputs.base_sha }}", name


def test_container_build_check_declares_no_input():
    """It has no change detection to feed: the orchestrator decides when it runs."""
    assert "inputs" not in _triggers("container-build-check.yml")["workflow_call"]


@pytest.mark.parametrize("name", (*LANES, ORCHESTRATOR))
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


def test_dependency_review_runs_on_a_dispatch_with_a_base():
    """It used to admit only pull_request and workflow_run, so a dispatched gate passed without it."""
    step = _step(_gate("security-lane.yml"), "Dependency review (high/critical)")
    for event, base, runs in [
        ("pull_request", "", True),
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


# --- 4.6: waking the queue after a red required check -----------------------------------------


KICK_RUN = (
    'gh api -X POST "repos/${REPOSITORY}/actions/workflows/security-required.yml/dispatches" '
    '-f ref=dev -f "inputs[queue_kick]=true" -f "inputs[wait_run]=${RUN_ID}"'
)


def test_only_the_orchestrator_has_a_queue_tick():
    """One required check, one tick (TASK-15788). A lane could not hold one anyway: a called
    workflow cannot ask for more permissions than its caller grants."""
    holders = sorted(path.name for path in WORKFLOWS.glob("*.yml") if "queue-tick" in (_wf(path.name).get("jobs") or {}))
    assert holders == [ORCHESTRATOR]


def test_queue_tick_only_sends_a_kick():
    """Spec 4.6: the tick cannot re-run its own still-running run, so it asks a kick on dev to wait
    for it and run the queue. It needs nothing but `actions: write` and no checkout."""
    tick = dict(_wf(ORCHESTRATOR)["jobs"]["queue-tick"])
    tick.pop("if")
    assert tick == {
        "name": "Merge queue tick",
        "needs": ["all-required"],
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


def test_queue_tick_runs_only_after_a_failed_required_check_on_a_same_repo_pull_request():
    condition = _wf(ORCHESTRATOR)["jobs"]["queue-tick"]["if"]
    events = [("workflow_dispatch", ""), ("pull_request", "owner/repo"), ("pull_request", "fork/repo"),
              ("workflow_run", ""), ("push", "")]
    ran = 0
    for (event, head_repo), result, mode, cancelled in product(
        events, ("failure", "success", "skipped", "cancelled"), ("", "off", "dry", "on"), (False, True)
    ):
        values = {
            "needs.all-required.result": result,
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


def test_security_required_holds_only_the_kick():
    """Spec 4.6: a flagged dispatch on dev runs the kick. The security gate this file used to run is
    security-lane.yml; the kick stays here because GitHub dispatches only a workflow file that exists
    on main, and a called workflow could not hold its write permissions (TASK-15788)."""
    wf = _wf("security-required.yml")
    assert set(wf["jobs"]) == {"queue-kick"}
    assert set(_triggers("security-required.yml")) == {"workflow_dispatch"}
    assert set(_triggers("security-required.yml")["workflow_dispatch"]["inputs"]) == {"queue_kick", "wait_run"}


def test_a_kick_never_cancels_a_running_kick():
    concurrency = _wf("security-required.yml")["concurrency"]
    assert concurrency["cancel-in-progress"] == "${{ github.event.inputs.queue_kick != 'true' }}"


def test_queue_tick_cannot_turn_a_required_check_red():
    """Nothing waits on it, so the required job has reported before it starts."""
    for job_id, job in _wf(ORCHESTRATOR)["jobs"].items():
        needs = job.get("needs", [])
        assert "queue-tick" not in ([needs] if isinstance(needs, str) else needs), job_id


@pytest.mark.parametrize("name", (*LANES, ORCHESTRATOR))
def test_conditions_read_only_the_jobs_they_need(name):
    """`needs.<job>` is empty for a job that is not listed in `needs`, which reads as "not success"."""
    for job_id, job in _wf(name)["jobs"].items():
        conditions = [str(job.get("if", "")), *(str(step.get("if", "")) for step in job.get("steps", []))]
        read = {match for condition in conditions for match in re.findall(r"needs\.([\w-]+)\.", condition)}
        needs = job.get("needs", [])
        assert read <= set([needs] if isinstance(needs, str) else needs), (name, job_id, read)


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
    values = {"needs.non-utc-tests.result": result}
    assert _evaluate(gate["if"], values), "a negative child result skipped the protected gate"  # nosec B101
    assert guard["if"] == "github.base_ref != 'dev'"  # nosec B101 -- Only the full gate schedules the prerequisite.
    assert guard["env"] == {  # nosec B101
        "BACKEND_CHANGED": "${{ inputs.backend_changed }}",
        "TIMEZONE_RESULT": "${{ needs.non-utc-tests.result }}",
    }
    run = subprocess.run(  # nosec B603, B607 - execute the reviewed workflow guard with bounded literal cases
        ["bash", "-e", "-c", guard["run"]],
        env={**os.environ, "BACKEND_CHANGED": changed, "TIMEZONE_RESULT": result},
        capture_output=True, text=True, timeout=10, check=False,
    )
    allowed = (changed, result) in {("true", "success"), ("false", "skipped")}
    assert run.returncode == (0 if allowed else 1)  # nosec B101
    # The orchestrator's aggregate holds the license and change-detection refusals now (TASK-15788),
    # so this guard is the gate's first step.
    assert gate["steps"][0]["name"] == guard["name"]  # nosec B101
    assert not guard.get("continue-on-error") and not gate.get("continue-on-error")  # nosec B101


def test_timezone_prerequisite_only_runs_after_admitted_backend_change():
    """No timezone checkout or test may run on a dev PR or without a backend change. Licensing and
    change detection gate the whole lane in the orchestrator (TASK-15788)."""
    jobs = _wf("backend-required.yml")["jobs"]
    assert "non-utc-tests" in jobs, "timezone prerequisite is missing"  # nosec B101
    child = jobs["non-utc-tests"]
    assert "needs" not in child  # nosec B101
    for base, changed in product(("dev", "main", ""), ("true", "false", "")):
        expected = base != "dev" and changed == "true"
        values = {"github.base_ref": base, "inputs.backend_changed": changed}
        assert _evaluate(child["if"], values) is expected, (base, changed)  # nosec B101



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
        "github.base_ref != 'dev' && inputs.backend_changed == 'true'"
    )
    assert gate["services"]["postgres"]["image"] == (  # nosec B101
        "${{ github.base_ref != 'dev' && inputs.backend_changed == 'true' "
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
        # The digests changed with TASK-15788 only because each step lost its `if:
        # needs.changes.outputs.coverage_required == 'true'`: the lane runs only when coverage is
        # required. The command, its environment and its budget are unchanged.
        ("global-coverage", "Run global coverage floor",
         "a28ea3b31d7d8cdf18935e00be9407053657098c2531b3ea41141e2a9d2808d1", 30),
        # 45 since TASK-15679: tests/AuthNZ_SQLite took 26 to 28.5 of its 30 minutes before the
        # account-lock tests added about 10.5. The workload (the step's digest) is unchanged.
        ("authnz-coverage", "AuthNZ coverage floor",
         "d0d231eff5e571cb8284115843fb4d261b7c7119e5a9c2ac83472ff0a75c8ea5", 45),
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
    # Whenever the lane is called both floors run: the orchestrator calls it only when coverage is
    # required, on a main PR (TASK-15788).
    assert "needs" not in job and "if" not in job
    assert not job.get("continue-on-error", False)
    step = _step(job, step_name)
    assert hashlib.sha256(json.dumps(step, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    assert set(jobs) == {"global-coverage", "authnz-coverage"}


@pytest.mark.parametrize(
    ("global_result", "authnz_result"),
    product(("success", "failure", "cancelled", "skipped", ""), repeat=2),
)
def test_the_coverage_verdict_requires_both_actual_executions_to_succeed(global_result, authnz_result):
    """The former coverage-required job, folded into the lane's verdict (TASK-15788)."""
    value = _triggers("coverage-required.yml")["workflow_call"]["outputs"]["verdict"]["value"]
    values = {"jobs.global-coverage.result": global_result, "jobs.authnz-coverage.result": authnz_result}
    verdict = _value(value.removeprefix("${{").removesuffix("}}"), values)
    assert verdict == ("success" if global_result == authnz_result == "success" else "failure")


def test_the_container_verdict_is_the_build_matrix():
    """The former container-build-check job only checked the matrix's result (TASK-15788)."""
    assert _triggers("container-build-check.yml")["workflow_call"]["outputs"]["verdict"]["value"] == (
        "${{ jobs.build.result }}"
    )
    assert set(_wf("container-build-check.yml")["jobs"]) == {"build"}
