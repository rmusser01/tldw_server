import json
import os
import re
import shutil
import subprocess  # nosec B404 - exercises the repository-owned CI guard in a scratch directory
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

from tldw_Server_API.tests.CI.test_required_workflow_contracts import (
    _assert_browser_runner_supports_locked_playwright,
)
from tldw_Server_API.tests.CI.test_admin_ui_vitest_ratchet_workflow import _evaluate_flat_expression


def test_frontend_required_enforces_strict_shared_security_boundaries() -> None:
    """The incremental strict project must execute as a failing merge gate."""
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    step = next(
        step
        for step in data["jobs"]["frontend-required"]["steps"]
        if step.get("name") == "Run strict shared-boundary typecheck"
    )
    assert step["if"] == "inputs.tldw_frontend_changed == 'true'"
    assert step["working-directory"] == "apps/tldw-frontend"
    assert step["run"] == "bunx tsc --project tsconfig.strict.json"
    assert not step.get("continue-on-error", False)
    strict_project = json.loads(Path("apps/tldw-frontend/tsconfig.strict.json").read_text())
    assert strict_project["compilerOptions"]["strict"] is True
    assert "../packages/ui/src/utils/absolute-url-guard.ts" in strict_project["include"]
    assert "../packages/ui/src/utils/api-key.ts" in strict_project["include"]


def test_frontend_required_enforces_strict_ts_ratchet_on_new_files() -> None:
    """Newly added frontend TS/TSX files must pass strict: true checks."""
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    step = next(
        step
        for step in data["jobs"]["frontend-required"]["steps"]
        if step.get("name") == "Run strict TypeScript ratchet on new frontend files"
    )
    assert step["if"] == "inputs.tldw_frontend_changed == 'true'"
    assert step["working-directory"] == "apps/tldw-frontend"
    assert not step.get("continue-on-error", False)
    assert 'node scripts/check-strict-ts-ratchet.mjs --base "$BASE_SHA" --head "$HEAD_SHA"' in step["run"]


def test_frontend_required_gates_webui_typecheck() -> None:
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    step = next(
        step for step in data["jobs"]["frontend-required"]["steps"] if step.get("name") == "Run WebUI typecheck"
    )
    assert step["if"] == "inputs.tldw_frontend_changed == 'true'"
    assert step["working-directory"] == "apps/tldw-frontend"
    assert step["run"] == "bun run typecheck --incremental false"
    assert not step.get("continue-on-error", False)


def test_frontend_required_checks_chat_and_notes_color_output() -> None:
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    steps = data["jobs"]["frontend-required"]["steps"]
    name = "Check Chat and Notes Tailwind color output"
    expected = {
        "if": "inputs.tldw_frontend_changed == 'true'",
        "working-directory": "apps/packages/ui",
        "run": "bunx vitest run chat-notes-color-classes.guard.test.ts",
        "continue-on-error": False,
    }
    step = next((item for item in steps if item.get("name") == name), None)
    if step is None:
        pytest.fail(f"Missing required step {name}")
    for key, value in expected.items():
        if step.get(key, False) != value:
            pytest.fail(f"{name} requires {key}={value!r}, got {step.get(key)!r}")


def test_frontend_required_lints_chat_and_notes_copy_for_changed_dev_prs() -> None:
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    step = next(
        step
        for step in data["jobs"]["frontend-required"]["steps"]
        if step.get("name") == "Lint new English Chat and Notes copy"
    )
    assert step["if"] == (
        "github.event_name == 'pull_request' && github.base_ref == 'dev' && "
        "inputs.tldw_frontend_changed == 'true'"
    )
    assert "node apps/packages/ui/scripts/check-chat-notes-copy.mjs HEAD^1" in step["run"]
    assert not step.get("continue-on-error", False)


@pytest.mark.unit
def test_frontend_required_budget_covers_broad_changed_suite() -> None:
    workflow_path = Path(".github/workflows/frontend-required.yml")
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

    assert data["jobs"]["frontend-required"]["timeout-minutes"] >= 120


@pytest.mark.unit
def test_frontend_required_handles_indirect_pathological_expansion() -> None:
    workflow_path = Path(".github/workflows/frontend-required.yml")
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = data["jobs"]["frontend-unit-tests"]["steps"]
    unit_step = next(step for step in steps if step.get("name") == "Run package-owned frontend unit tests")
    script = unit_step["run"]

    assert 'IMPACTED_TEST_LIMIT="500"' in script
    assert 'bunx vitest list --changed="${BASE_SHA}" --filesOnly' in script
    assert 'git diff --name-only --diff-filter=ACMR "$BASE_SHA" "$HEAD_SHA"' in script
    assert "USE_DIRECT_TESTS=1" in script
    assert 'package_vitest_args=("${direct_test_files[@]}" "${common_vitest_args[@]}")' in script
    assert '"${head_command[@]}"' in script
    assert "No directly changed frontend tests were found" not in script
    assert "retaining the sharded dependency-impact set" in script
    assert "USE_DIRECT_TESTS=0" in script


def test_frontend_required_runs_family_guardrails_e2e_for_targeted_changes() -> None:
    workflow_path = Path(".github/workflows/frontend-required.yml")
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = data["jobs"]["frontend-required"]["steps"]

    matching_steps = [step for step in steps if step.get("name") == "Run family guardrails e2e"]

    assert len(matching_steps) == 1
    step = matching_steps[0]
    assert "family_guardrails_changed" in step["if"]
    assert step["working-directory"] == "apps/tldw-frontend"
    assert step["run"] == "bun run e2e:family-guardrails"


def test_frontend_required_does_not_publish_or_enforce_license_policy() -> None:
    workflow_path = Path(".github/workflows/frontend-required.yml")
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = data["jobs"]["frontend-required"]["steps"]

    checkout = next(step for step in steps if step.get("name") == "Checkout")
    step_names = {step.get("name") for step in steps}
    workflow_text = workflow_path.read_text(encoding="utf-8")

    assert checkout["if"] == "inputs.frontend_changed == 'true'"
    assert checkout["with"]["fetch-depth"] == 0
    assert "Enforce temporary frontend licensing contribution freeze" not in step_names
    assert "check_frontend_license_gate.py" not in workflow_text
    assert "frontend-license-policy/trusted/" not in workflow_text


@pytest.mark.unit
def test_frontend_required_fails_closed_on_unit_shard_outcomes() -> None:
    workflow_path = Path(".github/workflows/frontend-required.yml")
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    jobs = data["jobs"]
    unit_job = jobs["frontend-unit-tests"]
    final_job = jobs["frontend-required"]

    # The orchestrator runs this lane only after its license wait passed and its change detection
    # succeeded (TASK-15788), so the shards need only the dev-PR exclusion and their path flag.
    assert " ".join(unit_job["if"].split()) == "github.base_ref != 'dev' && inputs.tldw_frontend_changed == 'true'"
    assert final_job["needs"] == ["frontend-unit-tests", "outbound-browser"]

    guard = next(step for step in final_job["steps"] if step.get("name") == "Require frontend unit shard success")
    assert guard["env"] == {
        "TLDW_FRONTEND_CHANGED": "${{ inputs.tldw_frontend_changed }}",
        "UNIT_SHARDS_RESULT": "${{ needs.frontend-unit-tests.result }}",
    }
    assert '"$TLDW_FRONTEND_CHANGED" == "false"' in guard["run"]
    assert '"$TLDW_FRONTEND_CHANGED" != "true"' not in guard["run"]
    assert '"$UNIT_SHARDS_RESULT" == "success"' in guard["run"]
    assert '"$UNIT_SHARDS_RESULT" == "skipped"' in guard["run"]
    assert "exit 1" in guard["run"]


@pytest.mark.unit
def test_frontend_coverage_report_cannot_starve_required_gates() -> None:
    workflow_path = Path(".github/workflows/frontend-required.yml")
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = data["jobs"]["frontend-required"]["steps"]

    coverage_step = next(step for step in steps if step.get("name") == "Run all WebUI-owned tests with coverage")

    assert not coverage_step.get("continue-on-error", False)
    assert coverage_step["timeout-minutes"] == 17
    assert "--maxWorkers=2" in coverage_step["run"]
    assert "timeout --kill-after=30s 15m bun run test:coverage" in coverage_step["run"]


@pytest.mark.unit
def test_frontend_coverage_reports_both_package_owned_suites() -> None:
    """Full shared coverage is bounded independently of the required gate."""
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    jobs = data["jobs"]
    webui = next(
        step
        for step in jobs["frontend-required"]["steps"]
        if step.get("name") == "Run all WebUI-owned tests with coverage"
    )
    assert webui["working-directory"] == "apps/tldw-frontend"
    assert not webui.get("continue-on-error", False)
    coverage = jobs["shared-ui-coverage"]
    shards = coverage["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, 33))
    assert coverage["strategy"]["max-parallel"] == 8
    assert coverage["timeout-minutes"] == 25
    run = next(
        step
        for step in coverage["steps"]
        if step.get("name") == "Run shared UI coverage shard"
    )
    assert run["working-directory"] == "apps/packages/ui"
    assert "--shard=${{ matrix.shard }}/32" in run["run"]
    assert run["timeout-minutes"] == 17
    assert coverage["name"] == "shared-ui-coverage (${{ matrix.shard }}/32)"
    upload = next(
        step
        for step in coverage["steps"]
        if step.get("name") == "Upload shared UI coverage blob"
    )
    assert (
        upload["with"]["path"]
        == "apps/packages/ui/.vitest-reports/blob-${{ matrix.shard }}-32.json"
    )
    assert "--exclude" not in run["run"]
    assert "timeout --kill-after=30s 15m" in run["run"]
    assert "shared-ui-coverage-report" not in jobs["frontend-required"]["needs"]
    report = jobs["shared-ui-coverage-report"]
    assert "shared-ui-coverage" in report["needs"]
    assert "needs.shared-ui-coverage.result == 'success'" in report["if"]
    download = next(
        step for step in report["steps"] if step.get("name") == "Download shared UI coverage blobs"
    )
    assert upload["if"] == "always() && !cancelled()"  # nosec B101
    for outcome, expected_name in (
        ("failure", "failed-shared-ui-coverage-blob-29"),
        ("success", "shared-ui-coverage-blob-29"),
    ):
        context = {f"steps.{run['id']}.outcome": outcome, "matrix.shard": "29"}
        name = upload["with"]["name"]
        for expression in re.findall(r"\$\{\{[^}]+\}\}", name):
            name = name.replace(expression, str(_evaluate_flat_expression(expression, context)))
        assert name == expected_name  # nosec B101
        assert fnmatchcase(name, download["with"]["pattern"]) == (outcome == "success")  # nosec B101
    guard = next(
        step
        for step in report["steps"]
        if step.get("name") == "Validate coverage shards"
    )
    assert int(guard["env"]["SHARD_COUNT"]) == len(shards)


@pytest.mark.unit
@pytest.mark.parametrize(
    "missing,empty",
    [
        (None, False),
        (1, False),
        (8, False),
        (16, False),
        (32, False),
        (1, True),
        (16, True),
        (32, True),
    ],
)
def test_shared_coverage_merge_rejects_missing_shards(
    tmp_path: Path, missing: int | None, empty: bool
) -> None:
    """Native Vitest accepts partial blob sets; our boundary must reject them."""
    data = yaml.safe_load(Path(".github/workflows/frontend-required.yml").read_text())
    report = data["jobs"]["shared-ui-coverage-report"]
    guard = next(
        step
        for step in report["steps"]
        if step.get("name") == "Validate coverage shards"
    )
    count = int(guard["env"]["SHARD_COUNT"])
    for shard in range(1, count + 1):
        if shard != missing or empty:
            (tmp_path / f"blob-{shard}-{count}.json").write_text(
                "" if shard == missing else "{}"
            )
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Workflow guard requires bash")
    result = subprocess.run(  # nosec B603 - trusted workflow guard with only temporary report files
        [bash, "-c", guard["run"]],
        cwd=tmp_path,
        env={**os.environ, **guard["env"], "REPORTS_DIR": str(tmp_path)},
        timeout=10,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) == (missing is None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    [
        ("frontend-required.yml", "frontend-required"),
        ("frontend-ux-gates.yml", "onboarding-gate"),
        ("frontend-ux-gates.yml", "smoke-gate"),
        ("frontend-e2e-tiers.yml", "critical"),
        ("frontend-e2e-tiers.yml", "features"),
        ("frontend-e2e-tiers.yml", "admin"),
        ("frontend-e2e-tiers.yml", "ux-regression"),
        ("ui-research-workspace-parity.yml", "webui-research-workspace-parity"),
        ("ui-research-workspace-parity.yml", "extension-research-workspace-parity"),
    ],
)
def test_ux_browser_jobs_select_a_host_supported_by_locked_playwright(
    workflow_name: str, job_name: str,
) -> None:
    """Keep every UX host compatible with the actual locked browser toolchain."""
    data = yaml.safe_load((Path(".github/workflows") / workflow_name).read_text())
    _assert_browser_runner_supports_locked_playwright(
        data["jobs"][job_name]["runs-on"], Path("apps/bun.lock").read_text(encoding="utf-8")
    )


@pytest.mark.unit
def test_ux_gates_use_explicit_playwright_browser_instead_of_puppeteer_download() -> None:
    data = yaml.safe_load(Path(".github/workflows/frontend-ux-gates.yml").read_text())
    for name in ("onboarding-gate", "smoke-gate"):
        steps = data["jobs"][name]["steps"]
        install = next(step for step in steps if step.get("name") == "Install frontend dependencies")
        assert install["env"]["PUPPETEER_SKIP_DOWNLOAD"] == "true"
        assert install["run"] == "bun install --frozen-lockfile"
        browser = next(step for step in steps if step.get("name") == "Install Playwright Chromium")
        assert "playwright install --with-deps chromium" in browser["run"]
        assert not browser.get("continue-on-error", False)
        assert steps.index(install) < steps.index(browser)
