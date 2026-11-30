"""required-checks.yml: one detect job, the lanes it selects, and the one required check (TASK-15788).

Design: Docs/superpowers/specs/2026-11-30-single-required-check-design.md. The aggregate's own
script and the lane plan are executed here, not only read: they are the gate.
"""

from __future__ import annotations

import json
import os
import subprocess
from itertools import product
from pathlib import Path

import pytest
import yaml
from Helper_Scripts.ci import required_checks_plan as rp

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
ORCHESTRATOR = WORKFLOWS / "required-checks.yml"
CHECKOUT_ACTION = "actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd"
AGGREGATE = "All required checks pass (v1)"
# Lane job -> the child workflow it calls.
LANES = {
    "backend": "backend-required.yml",
    "frontend": "frontend-required.yml",
    "security": "security-lane.yml",
    "coverage": "coverage-required.yml",
    "e2e": "e2e-required.yml",
    "container": "container-build-check.yml",
    "e2e-critical": "frontend-e2e-tiers.yml",
    "pre-commit": "pre-commit.yml",
}
# The seven contexts dev required before TASK-15788 and the lane each one now reports.
LEGACY = {
    "backend-required": "backend",
    "security-required": "security",
    "coverage-required": "coverage",
    "frontend-required": "frontend",
    "e2e-required": "e2e",
    "container-build-check": "container",
    "E2E Critical (Tier 1 + Journeys)": "e2e-critical",
}
LICENSE_PASSED = "steps.license.outputs.license_passed == 'true'"


def _wf(path: Path = ORCHESTRATOR) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _jobs() -> dict:
    return _wf()["jobs"]


def _triggers(data: dict) -> dict:
    return data.get("on", data.get(True))


def _norm(expression: object) -> str:
    return " ".join(str(expression).split())


# --- the workflow --------------------------------------------------------------------------------


def test_triggers_permissions_and_concurrency():
    data = _wf()
    assert data["name"] == "Required Checks"
    # No `paths:` filter: a required check from a workflow that never triggers never reports.
    assert _triggers(data) == {
        "pull_request": {"branches": ["main", "dev"]},
        "push": {"branches": ["dev", "main"]},
        "workflow_dispatch": {"inputs": {"base_sha": {
            "description": "Exact base commit for change detection (manual diagnostic dispatches)",
            "required": False,
            "type": "string",
        }}},
    }
    assert data["permissions"] == {"contents": "read"}
    assert data["concurrency"] == {
        "group": (
            "required-checks-${{ github.event_name }}-${{ github.event.workflow_run.pull_requests[0].number || "
            "github.event.pull_request.number || github.ref || github.run_id }}"
        ),
        "cancel-in-progress": True,
    }
    text = ORCHESTRATOR.read_text(encoding="utf-8")
    assert "${{ secrets." not in text and "secrets: inherit" not in text


def test_the_job_graph_is_detect_then_lanes_then_the_aggregate():
    jobs = _jobs()
    assert set(jobs) == {
        "detect", *LANES, "all-required", "queue-tick", *(f"legacy-{name}" for name in (
            "backend-required", "security-required", "coverage-required", "frontend-required",
            "e2e-required", "container-build-check", "e2e-critical",
        )),
    }
    assert "needs" not in jobs["detect"]
    for lane in LANES:
        assert jobs[lane]["needs"] == ["detect"], lane
    assert jobs["all-required"]["needs"] == ["detect", *LANES]
    assert jobs["queue-tick"]["needs"] == ["all-required"]
    # Nothing waits on the tick or on the transition jobs, so neither can delay the required check.
    for name, job in jobs.items():
        needs = job.get("needs", [])
        assert not {"queue-tick", *(n for n in jobs if n.startswith("legacy-"))} & set(needs), name


def test_detect_waits_for_the_license_and_classifies_once():
    job = _jobs()["detect"]
    assert job["name"] == "Detect changes"
    assert job["permissions"] == {"contents": "read", "statuses": "read"}
    assert "if" not in job and "continue-on-error" not in job
    steps = job["steps"]
    assert steps[0] == {
        "name": "Checkout",
        "uses": CHECKOUT_ACTION,
        # Blobless: detect only diffs names.
        "with": {"fetch-depth": 0, "filter": "blob:none", "ref": "${{ github.sha }}", "persist-credentials": False},
    }
    assert steps[1] == {
        "id": "license",
        "name": "Wait for the license audit on this PR head",
        "timeout-minutes": 20,
        "uses": "./.github/actions/license-first-gate",
        "with": {"enforce": "${{ vars.LICENSE_FIRST_CI_ENABLED == 'true' && github.event_name == 'pull_request' }}"},
    }
    # Every later step runs only once the wait has passed, and none can run after a failure.
    for step in steps[2:]:
        condition = _norm(step.get("if", ""))
        assert condition == LICENSE_PASSED or condition.startswith(f"{LICENSE_PASSED} && "), step.get("name")
        assert "always()" not in condition and "failure()" not in condition, step.get("name")
    by_id = {step.get("id"): step for step in steps}
    # The classifier fails open: a diff it cannot compute runs every lane instead of none.
    assert by_id["detect"]["uses"] == "./.github/actions/detect-required-gate-changes"
    assert by_id["detect"]["continue-on-error"] is True
    assert [s for s in steps[2:] if s.get("continue-on-error")] == [by_id["detect"]]
    assert by_id["plan"]["run"] == "python3 -m Helper_Scripts.ci.required_checks_plan"
    assert by_id["plan"]["env"]["CLASSIFY_OUTCOME"] == "${{ steps.detect.outcome }}"
    assert by_id["plan"]["env"]["CHANGED_FILES"] == "${{ runner.temp }}/required-gate-changed-files.txt"
    assert {key.removeprefix("FLAG_") for key in by_id["plan"]["env"] if key.startswith("FLAG_")} == set(rp.FLAGS)
    names = [step.get("name") for step in steps]
    assert "Check backlog task ids are unique" in names and "Check dev quickstart target" in names
    # The lanes read the plan's flags (after failing open), never the classifier's raw ones.
    outputs = job["outputs"]
    assert outputs["license_passed"] == "${{ steps.license.outputs.license_passed }}"
    assert outputs["lanes"] == "${{ steps.plan.outputs.lanes }}"
    for lane in LANES:
        key = f"run_{lane.replace('-', '_')}"
        assert outputs[key] == f"${{{{ steps.plan.outputs.{key} }}}}", lane
    for flag in rp.FLAGS:
        assert outputs[flag] == f"${{{{ steps.plan.outputs.{flag} }}}}", flag


@pytest.mark.parametrize("lane", LANES)
def test_each_lane_runs_only_when_detect_selected_it_and_gets_its_inputs(lane):
    job = _jobs()[lane]
    assert job["if"] == f"needs.detect.outputs.run_{lane.replace('-', '_')} == 'true'"
    assert job["uses"] == f"./.github/workflows/{LANES[lane]}"
    child = _wf(WORKFLOWS / LANES[lane])
    call = _triggers(child)["workflow_call"]
    declared = call.get("inputs") or {}
    given = job.get("with") or {}
    assert set(given) == set(declared), lane
    for name, value in given.items():
        if name == "base_sha":
            assert value == "${{ inputs.base_sha }}"
        elif name == "tier":
            assert value == "critical"
        else:
            assert value == f"${{{{ needs.detect.outputs.{name} }}}}", (lane, name)
    # A called workflow cannot ask for more than its caller grants.
    grant = job.get("permissions", {"contents": "read"})
    rank = {"none": 0, "read": 1, "write": 2}
    asked = [child.get("permissions", {})] + [j["permissions"] for j in child["jobs"].values() if "permissions" in j]
    for permissions in asked:
        for scope, level in permissions.items():
            assert rank[level] <= rank.get(grant.get(scope, "none"), 0), (lane, scope)
    assert "${{ secrets." not in (WORKFLOWS / LANES[lane]).read_text(encoding="utf-8")


def test_the_aggregate_is_the_versioned_always_running_required_check():
    job = _jobs()["all-required"]
    assert job["name"] == AGGREGATE
    # Never skipped, a cancelled run included: GitHub counts a skipped required job as satisfied.
    assert job["if"] == "always()"
    assert "permissions" not in job and "continue-on-error" not in job
    assert [step.get("uses") for step in job["steps"]] == [None], "no checkout: it reads `needs` only"
    step = job["steps"][0]
    assert step["env"] == {"NEEDS": "${{ toJSON(needs) }}", "EVENT_NAME": "${{ github.event_name }}"}


def test_the_legacy_contexts_report_exactly_the_failure_of_their_lane():
    """Transition (design section 7): each is skipped when its lane passed the aggregate and fails
    otherwise; cancelled with a cancelled run, like the gates before it."""
    jobs = _jobs()
    legacy_jobs = {job["name"]: job for job_id, job in jobs.items() if job_id.startswith("legacy-")}
    assert set(legacy_jobs) == set(LEGACY)
    outputs = jobs["all-required"]["outputs"]
    for name, job in legacy_jobs.items():
        key = "legacy_" + ("e2e_critical" if name.startswith("E2E Critical") else name.replace("-", "_"))
        assert outputs[key] == f"${{{{ steps.verdict.outputs.{key} }}}}"
        assert job["needs"] == ["all-required"]
        assert job["if"] == (
            f"always() && !cancelled() && github.event_name == 'pull_request' && "
            f"needs.all-required.outputs.{key} != 'pass'"
        ), name
        assert "permissions" not in job
        (step,) = job["steps"]
        assert step["run"].rstrip().endswith("exit 1")


def test_the_queue_tick_is_the_only_job_with_write_permissions():
    jobs = _jobs()
    for name, job in jobs.items():
        if name != "queue-tick":
            assert "write" not in json.dumps(job.get("permissions", {})), name
    assert jobs["queue-tick"]["permissions"] == {"actions": "write"}


# --- the plan --------------------------------------------------------------------------------------

NOTHING = dict.fromkeys(rp.FLAGS, False)


def _plan(event="pull_request", base="dev", ref="refs/pull/1/merge", labels=(), files=("README.md",),
          classified=True, **flags):
    return rp.plan(event=event, base_ref=base, ref=ref, labels=labels, flags={**NOTHING, **flags},
                   changed_files=list(files), classified=classified)


def _selected(plan):
    return {lane for lane, on in plan.lanes.items() if on}


@pytest.mark.parametrize(("flags", "dev", "main"), [
    ({}, {"pre-commit"}, {"pre-commit", "container"}),
    ({"backend_changed": True, "security_relevant_changed": True},
     {"backend", "security", "pre-commit"}, {"backend", "security", "pre-commit", "container", "e2e-critical"}),
    ({"frontend_changed": True, "tldw_frontend_changed": True, "e2e_changed": True},
     {"frontend", "pre-commit"}, {"frontend", "pre-commit", "container", "e2e", "e2e-critical"}),
    ({"coverage_required": True}, {"pre-commit"}, {"pre-commit", "container", "coverage"}),
], ids=["docs", "backend", "frontend", "coverage"])
def test_the_lane_table_for_pull_requests(flags, dev, main):
    """Design section 2: dev PRs never start coverage, image builds or E2E (ADR-106); main PRs do."""
    assert _selected(_plan(base="dev", **flags)) == dev
    assert _selected(_plan(base="main", **flags)) == main


@pytest.mark.parametrize("ref", ["refs/heads/dev", "refs/heads/main"])
def test_a_push_runs_pre_commit_alone_and_never_e2e(ref):
    """Owner decision, 2026-11-30: heavy E2E on dev is nightly only, never on push, whatever changed."""
    assert _selected(_plan("push", "", ref)) == {"pre-commit"}
    assert _selected(_plan("push", "", ref, backend_changed=True, e2e_changed=True)) == {"pre-commit"}
    assert _selected(_plan("push", "", ref, classified=False)) == {"pre-commit"}, "failing open adds no E2E on push"


def test_a_dispatch_selects_like_a_main_pr():
    assert _plan("workflow_dispatch", "", "refs/heads/dev", backend_changed=True).lanes == _plan(
        base="main", backend_changed=True).lanes


def test_the_run_e2e_label_opts_a_dev_pr_into_both_e2e_lanes():
    assert _selected(_plan(labels=["run-e2e"])) == {"pre-commit", "e2e", "e2e-critical"}
    assert _selected(_plan(labels=["something-else"])) == {"pre-commit"}


@pytest.mark.parametrize("manifest", [
    "apps/bun.lock", "apps/tldw-frontend/package.json", "pyproject.toml", "requirements-dev.txt", "uv.lock",
])
def test_a_dependency_manifest_change_runs_the_security_lane(manifest):
    """Dependency review would find nothing without a manifest change, so only then does the lane
    run when no security-relevant path changed."""
    assert "security" in _selected(_plan(files=[manifest]))
    assert "security" not in _selected(_plan(files=["apps/tldw-frontend/pages/index.tsx"]))


@pytest.mark.parametrize(("files", "classified", "reason"), [
    ([".github/workflows/required-checks.yml"], True, "CI configuration changed"),
    ([], True, "the diff is empty"),
    (["README.md"], False, "the change classifier did not succeed"),
])
def test_it_fails_open(files, classified, reason):
    dev = _plan(files=files, classified=classified)
    assert dev.fail_open.startswith(reason)
    assert all(dev.flags.values())
    assert _selected(dev) == {"backend", "frontend", "security", "pre-commit"}, "every lane dev PRs run"
    main = _plan(base="main", files=files, classified=classified)
    assert _selected(main) == set(rp.LANES)


def test_an_event_it_does_not_trigger_on_is_refused():
    with pytest.raises(ValueError):
        _plan(base="release/1.0")
    with pytest.raises(ValueError):
        _plan("push", "", "refs/heads/feature")
    with pytest.raises(ValueError):
        _plan("schedule", "", "refs/heads/dev")


def test_the_plan_writes_every_lane_and_flag(tmp_path, monkeypatch):
    changed = tmp_path / "changed.txt"
    changed.write_text("tldw_Server_API/app/main.py\n", encoding="utf-8")
    output, summary = tmp_path / "out", tmp_path / "summary"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("BASE_REF", "dev")
    monkeypatch.setenv("REF", "refs/pull/1/merge")
    monkeypatch.setenv("LABELS", "null")
    monkeypatch.setenv("CLASSIFY_OUTCOME", "success")
    monkeypatch.setenv("CHANGED_FILES", str(changed))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    for flag in rp.FLAGS:
        monkeypatch.setenv(f"FLAG_{flag}", "true" if flag in ("backend_changed", "security_relevant_changed") else "false")
    assert rp.main() == 0
    written = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    assert json.loads(written["lanes"]) == {lane: lane in {"backend", "security", "pre-commit"} for lane in rp.LANES}
    for lane in rp.LANES:
        assert written[f"run_{lane.replace('-', '_')}"] in ("true", "false")
    assert written["backend_changed"] == "true" and written["frontend_changed"] == "false"
    assert written["fail_open"] == ""
    assert set(json.loads(written["lanes"])) == set(LANES), "the plan's lanes are the aggregate's needs"


# --- the aggregate ---------------------------------------------------------------------------------


def _verdict_script() -> str:
    return _jobs()["all-required"]["steps"][0]["run"]


def _aggregate(tmp_path, needs, event="pull_request"):
    output, summary = tmp_path / "out", tmp_path / "summary"
    output.write_text("", encoding="utf-8")
    done = subprocess.run(  # nosec B603 B607 - the workflow's own script, in a scratch shell
        ["bash", "-e", "-c", _verdict_script()],
        env={**os.environ, "NEEDS": json.dumps(needs), "EVENT_NAME": event,
             "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(summary)},
        capture_output=True, text=True, timeout=30, check=False,
    )
    legacy = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    return done.returncode, legacy, done.stdout


def _needs(selected, results=None, verdicts=None, detect="success", license_passed="true", lanes=None):
    """`needs` as the aggregate sees it: selected lanes succeed and others skip, unless overridden."""
    results = results or {}
    verdicts = verdicts or {}
    plan = {lane: lane in selected for lane in LANES} if lanes is None else lanes
    needs = {"detect": {"result": detect, "outputs": {} if detect != "success" else {
        "license_passed": license_passed, "lanes": json.dumps(plan)}}}
    for lane in LANES:
        result = results.get(lane, "success" if lane in selected else "skipped")
        verdict = verdicts.get(lane, result if lane in selected else None)
        needs[lane] = {"result": result, "outputs": {} if verdict is None else {"verdict": verdict}}
    return needs


def test_the_aggregate_passes_when_every_selected_lane_passed_and_the_rest_skipped(tmp_path):
    code, legacy, _ = _aggregate(tmp_path, _needs({"backend", "security", "pre-commit"}))
    assert code == 0
    assert legacy == {f"legacy_{key}": "pass" for key in (
        "backend_required", "security_required", "coverage_required", "frontend_required",
        "e2e_required", "container_build_check", "e2e_critical")}


@pytest.mark.parametrize(("result", "verdict"), [
    ("failure", "failure"), ("cancelled", "cancelled"), ("cancelled", None), ("skipped", None),
    ("failure", None), ("success", None), ("success", "skipped"),
])
def test_a_selected_lane_that_did_not_succeed_fails_it_and_its_legacy_context(tmp_path, result, verdict):
    code, legacy, out = _aggregate(tmp_path, _needs({"backend", "pre-commit"}, {"backend": result}, {"backend": verdict}))
    assert code == 1 and "::error::Lane 'backend' selected" in out
    assert legacy["legacy_backend_required"] == "fail"
    assert {key: value for key, value in legacy.items() if key != "legacy_backend_required"} == {
        key: "pass" for key in legacy if key != "legacy_backend_required"}


def test_an_advisory_job_failing_in_a_lane_does_not_fail_it(tmp_path):
    """frontend's shared-UI coverage shards fail the called workflow, not its verdict."""
    code, _, _ = _aggregate(tmp_path, _needs({"frontend", "pre-commit"}, {"frontend": "failure"}, {"frontend": "success"}))
    assert code == 0


@pytest.mark.parametrize("result", ["success", "failure", "cancelled"])
def test_an_unselected_lane_that_did_not_skip_fails_it(tmp_path, result):
    code, legacy, out = _aggregate(tmp_path, _needs({"pre-commit"}, {"coverage": result}))
    assert code == 1 and "Lane 'coverage' not selected" in out
    assert legacy["legacy_coverage_required"] == "fail"


@pytest.mark.parametrize("detect", ["failure", "cancelled", "skipped"])
def test_change_detection_that_did_not_succeed_fails_everything(tmp_path, detect):
    code, legacy, out = _aggregate(tmp_path, _needs({"pre-commit"}, detect=detect))
    assert code == 1 and f"ended as '{detect}'" in out and "licence policy" not in out
    assert set(legacy.values()) == {"fail"}


@pytest.mark.parametrize("license_passed", ["false", ""])
def test_a_license_wait_that_did_not_pass_fails_a_pull_request(tmp_path, license_passed):
    code, legacy, out = _aggregate(tmp_path, _needs(set(), license_passed=license_passed,
                                                    lanes=dict.fromkeys(LANES, False)))
    assert code == 1 and "License audit did not pass for this PR head" in out
    assert set(legacy.values()) == {"fail"}


def test_the_license_does_not_apply_to_a_push(tmp_path):
    code, _, _ = _aggregate(tmp_path, _needs({"pre-commit"}, license_passed=""), event="push")
    assert code == 0


@pytest.mark.parametrize("plan", [None, "not json", json.dumps(["backend"]), json.dumps({"backend": True})])
def test_a_missing_or_foreign_plan_fails_it(tmp_path, plan):
    needs = _needs({"pre-commit"})
    if plan is None:
        del needs["detect"]["outputs"]["lanes"]
    else:
        needs["detect"]["outputs"]["lanes"] = plan
    code, legacy, _ = _aggregate(tmp_path, needs)
    assert code == 1 and set(legacy.values()) == {"fail"}


def test_every_lane_state_has_one_verdict(tmp_path):
    """The whole table for one lane: pass only when selected-and-succeeded or unselected-and-skipped."""
    for selected, result in product((True, False), ("success", "failure", "cancelled", "skipped")):
        chosen = {"e2e", "pre-commit"} if selected else {"pre-commit"}
        verdict = result if selected and result != "skipped" else None
        code, _, _ = _aggregate(tmp_path, _needs(chosen, {"e2e": result}, {"e2e": verdict}))
        expected_pass = (selected and result == "success") or (not selected and result == "skipped")
        assert (code == 0) is expected_pass, (selected, result)


def test_the_legacy_mapping_in_the_script_matches_the_jobs():
    script = _verdict_script()
    for name, lane in LEGACY.items():
        key = "legacy_" + ("e2e_critical" if name.startswith("E2E Critical") else name.replace("-", "_"))
        assert f'"{key}": "{lane}"' in script, name
