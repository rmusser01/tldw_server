"""required-checks.yml: one detect job, the lanes it selects, and the one required check (TASK-15788).

Design: Docs/superpowers/specs/2026-11-30-single-required-check-design.md. The aggregate's own
script and the lane plan are executed here, not only read: they are the gate.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
from itertools import product
from pathlib import Path

import pytest
import yaml
from Helper_Scripts.ci import required_checks_plan as rp
from Helper_Scripts.release import LEGACY_REPORTERS, extract_required_check_names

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
# The seven contexts dev required before TASK-15788 and the lanes each one now reports.
# backend-required also reports pre-commit, which holds the contract tests that used to fail it.
LEGACY = {
    "backend-required": ("backend", "pre-commit"),
    "security-required": ("security",),
    "coverage-required": ("coverage",),
    "frontend-required": ("frontend",),
    "e2e-required": ("e2e",),
    "container-build-check": ("container",),
    "E2E Critical (Tier 1 + Journeys)": ("e2e-critical",),
}
# The job whose result is each lane's verdict: the job that used to be the required check.
VERDICT_JOBS = {
    "backend-required.yml": "${{ jobs.backend-required.result }}",
    "frontend-required.yml": "${{ jobs.frontend-required.result }}",
    "security-lane.yml": "${{ jobs.security-required.result }}",
    "e2e-required.yml": "${{ jobs.e2e-required.result }}",
    "container-build-check.yml": "${{ jobs.build.result }}",
    "frontend-e2e-tiers.yml": "${{ jobs.critical.result }}",
    "pre-commit.yml": "${{ jobs.run-pre-commit.result }}",
    "coverage-required.yml": (
        "${{ jobs.global-coverage.result == 'success' && jobs.authnz-coverage.result == 'success' "
        "&& 'success' || 'failure' }}"
    ),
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


def test_legacy_workflow_fits_github_actions_file_size_limit() -> None:
    # GitHub rejects oversized workflow files before creating any jobs.
    limit_bytes = 500 * 1024
    size_bytes = (WORKFLOWS / "ci.yml").stat().st_size
    assert size_bytes <= limit_bytes, (  # nosec B101
        f".github/workflows/ci.yml is {size_bytes:,} bytes; GitHub Actions allows {limit_bytes:,}"
    )


def test_triggers_permissions_and_concurrency():
    data = _wf()
    assert data["name"] == "Required Checks"
    # No `paths:` filter: a required check from a workflow that never triggers never reports. Pull
    # requests only (review C1): see test_no_run_outside_a_pull_request_reports_a_required_name.
    assert _triggers(data) == {"pull_request": {"branches": ["main", "dev"]}}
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
        if name == "tier":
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
    assert step["env"] == {"NEEDS": "${{ toJSON(needs) }}"}


@pytest.mark.parametrize("workflow", VERDICT_JOBS)
def test_each_lane_verdict_is_its_former_gate_job(workflow):
    """The aggregate judges `verdict`, so a lane whose verdict read another job (an advisory one, or
    one that skips) would pass the required check without its gate (review M9)."""
    outputs = _triggers(_wf(WORKFLOWS / workflow))["workflow_call"]["outputs"]
    assert set(outputs) == {"verdict"}, workflow
    assert _norm(outputs["verdict"]["value"]) == _norm(VERDICT_JOBS[workflow]), workflow
    jobs = _wf(WORKFLOWS / workflow)["jobs"]
    for job_id in re.findall(r"jobs\.([\w-]+)\.result", outputs["verdict"]["value"]):
        assert job_id in jobs, (workflow, job_id)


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
        assert job["if"] == f"always() && !cancelled() && needs.all-required.outputs.{key} != 'pass'", name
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


def _plan(event="pull_request", base="dev", labels=(), files=("README.md",), classified=True, **flags):
    return rp.plan(event=event, base_ref=base, labels=labels, flags={**NOTHING, **flags},
                   changed_files=list(files), classified=classified)


def _selected(plan):
    return {lane for lane, on in plan.lanes.items() if on}


@pytest.mark.parametrize(("flags", "dev", "main"), [
    ({}, {"pre-commit"}, {"pre-commit", "container"}),
    ({"backend_changed": True, "security_relevant_changed": True},
     {"backend", "security", "pre-commit"}, {"backend", "security", "pre-commit", "container", "e2e-critical"}),
    ({"frontend_changed": True, "tldw_frontend_changed": True, "e2e_changed": True},
     {"frontend", "pre-commit"}, {"frontend", "pre-commit", "container", "e2e", "e2e-critical"}),
    ({"outbound_browser_changed": True},
     {"pre-commit"}, {"frontend", "pre-commit", "container"}),
    ({"coverage_required": True}, {"pre-commit"}, {"pre-commit", "container", "coverage"}),
], ids=["docs", "backend", "frontend", "outbound-browser", "coverage"])
def test_the_lane_table_for_pull_requests(flags, dev, main):
    """Design section 2: dev PRs never start coverage, image builds or E2E (ADR-106); main PRs do."""
    assert _selected(_plan(base="dev", **flags)) == dev
    assert _selected(_plan(base="main", **flags)) == main


@pytest.mark.parametrize("event", ["push", "workflow_dispatch", "schedule"])
def test_only_a_pull_request_has_a_plan(event):
    """Review C1: the orchestrator runs only for pull requests. Push-time work (pre-commit, the cache
    saves) is post-merge.yml's; heavy E2E on dev is nightly only (owner decision, 2026-11-30)."""
    with pytest.raises(ValueError, match="only for pull requests"):
        _plan(event, "")


def test_the_run_e2e_label_opts_a_dev_pr_into_both_e2e_lanes():
    assert _selected(_plan(labels=["run-e2e"])) == {"pre-commit", "e2e", "e2e-critical"}
    assert _selected(_plan(labels=["something-else"])) == {"pre-commit"}


@pytest.mark.parametrize("manifest", [
    "apps/bun.lock", "apps/tldw-frontend/package.json", "pyproject.toml", "requirements-dev.txt", "uv.lock",
    "tools/tldw-agent/go.mod", "tools/tldw-agent/go.sum", "tools/macos-vz-helper/Package.swift",
    "tools/macos-vz-helper/Package.resolved", "x/Cargo.toml", "x/Cargo.lock", "x/Gemfile", "x/Gemfile.lock",
    "x/y.gemspec", "x/composer.json", "x/composer.lock", "x/pom.xml", "x/build.gradle", "x/build.gradle.kts",
    "x/settings.gradle", "x/App.csproj", "x/packages.config", "x/pubspec.yaml", "x/mix.lock", "x/action.yml",
])
def test_a_dependency_manifest_change_runs_the_security_lane(manifest):
    """Dependency review would find nothing without a manifest change, so only then does the lane
    run when no security-relevant path changed (review I3: go.mod, Package.swift and the other
    ecosystems GitHub's dependency graph reads used to be missing)."""
    assert "security" in _selected(_plan(files=[manifest]))
    assert "security" not in _selected(_plan(files=["apps/tldw-frontend/pages/index.tsx"]))


# The manifests GitHub's dependency graph, and so the dependency review, reads, per supported
# ecosystem, transcribed from GitHub's documentation independently of the plan's own list.
GITHUB_MANIFESTS = re.compile(
    r"(^|/)("
    r"package\.json|package-lock\.json|npm-shrinkwrap\.json|yarn\.lock|pnpm-lock\.yaml|bun\.lockb?"
    r"|[^/]*requirements[^/]*\.txt|Pipfile|Pipfile\.lock|setup\.py|pyproject\.toml|poetry\.lock|uv\.lock"
    r"|go\.mod|go\.sum|Cargo\.toml|Cargo\.lock|Package\.swift|Package\.resolved"
    r"|Gemfile|Gemfile\.lock|[^/]+\.gemspec|composer\.json|composer\.lock"
    r"|pom\.xml|[^/]+\.gradle|[^/]+\.gradle\.kts|gradle\.lockfile"
    r"|[^/]+\.csproj|[^/]+\.vbproj|[^/]+\.nuspec|[^/]+\.vcxproj|[^/]+\.fsproj|packages\.config"
    r"|Directory\.Packages\.props|packages\.lock\.json|paket\.lock"
    r"|pubspec\.yaml|pubspec\.lock|mix\.exs|mix\.lock|action\.ya?ml"
    r")$"
)


def test_every_tracked_dependency_manifest_runs_the_security_lane():
    """Walk the repository: a PR that changes only one of its manifests must run the dependency review."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git unavailable")
    listed = subprocess.run(  # nosec B603 - fixed arguments
        [git, "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=True,
    ).stdout.splitlines()
    manifests = [path for path in listed if GITHUB_MANIFESTS.search(path) and not path.startswith(".github/")]
    assert any(path.endswith("go.mod") for path in manifests), "the walk found the Go module"
    missed = [path for path in manifests if not rp.is_dependency_manifest(path)]
    assert missed == []
    for path in manifests:
        assert "security" in _selected(_plan(files=[path])), path


@pytest.mark.parametrize(("files", "classified", "reason"), [
    ([".github/workflows/required-checks.yml"], True, "CI configuration changed"),
    (["Helper_Scripts/ci/required_checks_plan.py"], True, "CI configuration changed"),
    (["Helper_Scripts/ci/path_classifier.py"], True, "CI configuration changed"),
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
        _plan("push", "")


def test_the_plan_writes_every_lane_and_flag(tmp_path, monkeypatch):
    changed = tmp_path / "changed.txt"
    changed.write_text("tldw_Server_API/app/main.py\n", encoding="utf-8")
    output, summary = tmp_path / "out", tmp_path / "summary"
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("BASE_REF", "dev")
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


def _aggregate(tmp_path, needs):
    output, summary = tmp_path / "out", tmp_path / "summary"
    output.write_text("", encoding="utf-8")
    done = subprocess.run(  # nosec B603 B607 - the workflow's own script, in a scratch shell
        ["bash", "-e", "-c", _verdict_script()],
        env={**os.environ, "NEEDS": json.dumps(needs),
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
    mapping = ast.literal_eval(re.search(r"legacy = (\{.*?\n *\})", script, re.S).group(1))
    assert mapping == {
        "legacy_" + ("e2e_critical" if name.startswith("E2E Critical") else name.replace("-", "_")): lanes
        for name, lanes in LEGACY.items()
    }
    assert {lane for lanes in LEGACY.values() for lane in lanes} == set(LANES), "every lane has a legacy name"


def test_a_pre_commit_failure_fails_backend_required_during_the_transition(tmp_path):
    """Review I2: the CI and backlog contract tests moved from backend-required's change detection
    into pre-commit. With only pre-commit failing, every legacy name used to pass, so today's ruleset
    was satisfied and auto-merge fired with the contracts unenforced."""
    code, legacy, out = _aggregate(tmp_path, _needs({"backend", "pre-commit"}, {"pre-commit": "failure"}))
    assert code == 1 and "Lane 'pre-commit' selected" in out
    assert legacy["legacy_backend_required"] == "fail"
    assert {key for key, value in legacy.items() if value == "fail"} == {"legacy_backend_required"}


def test_the_legacy_names_are_red_exactly_when_the_aggregate_is(tmp_path):
    """Every single-lane state, selected or not: the old ruleset never passes what the new one fails."""
    for lane, selected, result in product(LANES, (True, False), ("success", "failure", "cancelled", "skipped")):
        chosen = {lane, "pre-commit"} if selected else {"pre-commit"} - {lane}
        verdict = result if selected and result != "skipped" else None
        code, legacy, _ = _aggregate(tmp_path, _needs(chosen, {lane: result}, {lane: verdict}))
        assert (code == 1) is ("fail" in legacy.values()), (lane, selected, result, legacy)


# --- no run outside a pull request reports a protected name (review C1) -----------------------------


def _protected_check_names() -> set[str]:
    """The check-run contexts the dev and main rulesets require: dev's list as CI_REQUIRED_GATES.md
    keeps it (release.py reads the same list), main's release qualification, and every aggregate
    version. The license contexts are commit statuses the trusted audit posts, not job names."""
    documented = extract_required_check_names(REPO_ROOT / "Docs" / "Development" / "CI_REQUIRED_GATES.md")
    return {*documented, "Main PR release qualification", AGGREGATE}


class _Empty(dict):
    def __missing__(self, key):
        return ""


def _evaluated_name(name: str, event: str) -> str:
    """A job name as GitHub would show it for `event`, its `${{ }}` parts evaluated."""
    from tldw_Server_API.tests.CI.test_merge_queue_gate_workflows import _value

    def one(match: re.Match) -> str:
        expression = match.group(1)
        literals: list[str] = []

        def hide(literal: re.Match) -> str:
            # The evaluator reads no whitespace inside a literal, so such a literal (a job name) is
            # swapped for a placeholder; space-free ones, which are what names compare against, stay.
            if not re.search(r"\s", literal.group()):
                return literal.group()
            literals.append(literal.group()[1:-1])
            return f"'L{len(literals) - 1}'"

        hidden = re.sub(r"'[^']*'", hide, expression)
        try:
            value = _value(hidden, _Empty({"github.event_name": event}))
        except (AssertionError, KeyError, IndexError):
            # Syntax the evaluator does not read: fail if it could produce a protected name.
            assert not any(literal in _protected_check_names() for literal in literals), name
            return "<unevaluated>"
        text = str(value)
        found = re.fullmatch(r"L(\d+)", text)
        return literals[int(found.group(1))] if found else text

    return re.sub(r"\$\{\{(.*?)\}\}", one, name)


def test_no_run_outside_a_pull_request_reports_a_required_name():
    """A push, dispatch or schedule run's check lands on the commit it ran for, which is also the head
    of the next release or back-merge PR. A
    green or skipped (which counts as passing) check there would satisfy a ruleset without any PR
    run. Jobs of a called workflow are prefixed with the caller's job name, so only a workflow's own
    jobs, under each trigger other than pull_request, are checked."""
    protected = _protected_check_names()
    assert len(protected) == 9
    offenders = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        data = _wf(path)
        triggers = _triggers(data)
        events = [triggers] if isinstance(triggers, str) else list(triggers)
        for event in events:
            if event in ("pull_request", "workflow_call"):
                continue
            for job_id, job in (data.get("jobs") or {}).items():
                if "uses" in job:
                    continue
                shown = _evaluated_name(str(job.get("name", job_id)), event)
                if shown in protected:
                    offenders.append((path.name, event, job_id, shown))
    assert offenders == []


def test_the_e2e_dispatch_names_its_critical_job_differently():
    """The nightly dispatches frontend-e2e-tiers.yml on dev with every tier; called by the
    orchestrator for a pull request, the critical job keeps its name (prefixed by the caller)."""
    critical = _wf(WORKFLOWS / "frontend-e2e-tiers.yml")["jobs"]["critical"]["name"]
    assert _evaluated_name(critical, "workflow_dispatch") == "E2E Critical (dispatch)"
    assert _evaluated_name(critical, "pull_request") == "E2E Critical (Tier 1 + Journeys)"
    nightly = (WORKFLOWS / "server-regression-nightly.yml").read_text(encoding="utf-8")
    assert "gh workflow run frontend-e2e-tiers.yml --ref dev --field tier=all-tiers" in nightly
    assert "workflow_dispatch" in _triggers(_wf(WORKFLOWS / "frontend-e2e-tiers.yml"))


def test_post_merge_runs_the_push_time_work_under_unprotected_names():
    data = _wf(WORKFLOWS / "post-merge.yml")
    assert _triggers(data) == {"push": {"branches": ["dev", "main"]}}
    assert data["permissions"] == {"contents": "read"}
    assert data["concurrency"] == {"group": "post-merge-${{ github.ref }}", "cancel-in-progress": True}
    assert data["jobs"] == {"pre-commit": {"name": "Pre-commit (post-merge)", "uses": "./.github/workflows/pre-commit.yml"}}


# --- caches: pull requests restore and never save (review M8) --------------------------------------


@pytest.mark.parametrize("workflow", sorted(set(LANES.values())))
def test_no_lane_step_saves_a_cache_on_a_pull_request(workflow):
    """A PR-scoped cache is readable by no other PR and only evicts useful entries. Saves happen on
    push (post-merge.yml) and are skipped when the restore was exact."""
    for job_id, job in _wf(WORKFLOWS / workflow)["jobs"].items():
        for step in job.get("steps", []):
            uses = str(step.get("uses", ""))
            given = step.get("with") or {}
            where = (workflow, job_id, step.get("name") or uses)
            assert not uses.startswith("actions/cache@"), where  # restore and save in one: saves on PRs
            if uses.startswith("actions/cache/save@"):
                assert _norm(step["if"]).startswith("github.event_name == 'push' && steps."), where
                assert "cache-hit != 'true'" in step["if"], where
            if uses.startswith(("actions/setup-python@", "actions/setup-node@")):
                assert "cache" not in given, where
            if uses.startswith("oven-sh/setup-bun@"):
                assert given.get("no-cache") == "${{ github.event_name == 'pull_request' }}", where


def test_release_evidence_identifies_target_pull_and_exact_base():
    data = yaml.safe_load(ORCHESTRATOR.read_text(encoding="utf-8"))
    assert data["run-name"] == (
        "Required checks for ${{ github.base_ref }} PR #${{ github.event.pull_request.number }} "
        "at ${{ github.event.pull_request.base.sha }}"
    )


def test_release_validation_tracks_legacy_and_publication_job_names():
    assert set(LEGACY) == LEGACY_REPORTERS
    caller = _wf(WORKFLOWS / "publish-pypi.yml")["jobs"]["qualify"]
    assert caller["uses"] == "./.github/workflows/ci.yml"
    assert caller["name"] == "Qualify the publication commit"
    qualification = _wf(WORKFLOWS / "ci.yml")["jobs"]["release-qualified"]
    assert qualification["name"].endswith("|| 'Full release qualification' }}")
