"""Contract tests for required CI gates and complete, nonduplicated test shards."""

import ast
import fnmatch
import json
import math
import re
import shlex
from pathlib import Path

import pytest
import yaml


def _load(path: str) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_linux312_postgres_defaults_to_official_registry_and_keeps_overrides() -> None:
    job = _load(".github/workflows/ci.yml")["jobs"]["full-suite-linux-312-shards"]
    assert job["services"]["postgres"]["image"] == (
        "${{ matrix.shard.postgres_image || 'docker.io/library/postgres:18-bookworm' }}"
    )


def _get_step(steps: list[dict], name: str) -> dict:
    matching = [step for step in steps if step.get("name") == name]
    assert matching, f"{name} step missing"
    return matching[0]


def _python_test_function_names(path: str) -> set[str]:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
        and node.name.startswith("test")
        and not _is_pytest_fixture(node)
    }


def test_frontend_install_diagnostics_preserve_status_and_private_output(tmp_path: Path) -> None:
    import os
    import shutil
    import subprocess  # nosec B404 - execute repository shell against a synthetic Bun stub
    import sys

    bash = shutil.which("bash")
    assert bash is not None
    workflow = _load(".github/workflows/frontend-required.yml")
    scripts = []
    for job in ("frontend-unit-tests", "shared-ui-coverage"):
        step = _get_step(workflow["jobs"][job]["steps"], "Install frontend dependencies")
        assert step["working-directory"] == "apps"
        assert not step.get("continue-on-error", False)
        scripts.append(step["run"])
        cases = ((0, False, False), (1, False, False), (7, False, False),
                 (137, False, False), (7, True, False), (7, False, True))
        for status, helper_fails, cleanup_fails in cases:
            root = tmp_path / f"{job}-{status}-{helper_fails}-{cleanup_fails}"
            apps, runner, binaries = (root / name for name in ("apps", "runner", "bin"))
            for directory in (apps, runner, binaries):
                directory.mkdir(parents=True)
            (apps / "bun.lock").write_text('{"packages": {}}\n')
            (apps / "package.json").write_text('{"private": true}\n')
            calls_path = root / "calls.jsonl"
            stub = binaries / "bun"
            stub.write_text(
                f"#!{sys.executable}\n" + '''import json, os, pathlib, sys
mask = os.umask(0)
os.umask(mask)
private = list(pathlib.Path(os.environ["RUNNER_TEMP"]).glob("bun-install.*"))
record = {"args": sys.argv[1:], "cwd": os.getcwd(),
          "umask": mask,
          "skip": os.environ.get("SKIP_WXT_PREPARE"), "node": os.environ.get("NODE_OPTIONS"),
          "directory_modes": [p.stat().st_mode & 0o777 for p in private],
          "file_modes": [f.stat().st_mode & 0o777 for p in private for f in p.iterdir()],
          "snapshot": [(p / "bun.lock").read_text() for p in private]}
with open(os.environ["CALL_LOG"], "a") as f:
    f.write(json.dumps(record) + "\\n")
if sys.argv[1] == "install":
    print("> Authorization: private-install-marker")
    print("private-script-marker", file=sys.stderr)
    sys.exit(int(os.environ["INSTALL_STATUS"]))
if os.environ["HELPER_FAILS"] == "1":
    print("private-helper-marker", file=sys.stderr)
    sys.exit(95)
print('{"classification":"unidentified_install_failure"}')
'''
            )
            stub.chmod(0o755)
            if cleanup_fails:
                cleanup_stub = binaries / "rm"
                cleanup_stub.write_text("#!/bin/sh\nexit 33\n")
                cleanup_stub.chmod(0o755)
            result = subprocess.run(  # nosec B603 - fixed repository shell, isolated cwd and stubbed Bun
                [bash, "-eo", "pipefail", "-c", "umask 022\n" + step["run"]], cwd=apps,
                env={**os.environ, "PATH": f"{binaries}{os.pathsep}{os.environ['PATH']}",
                     "RUNNER_TEMP": str(runner), "GITHUB_WORKSPACE": str(Path.cwd()),
                     "CALL_LOG": str(calls_path), "INSTALL_STATUS": str(status),
                     "HELPER_FAILS": "1" if helper_fails else "0", "SKIP_WXT_PREPARE": "1",
                     "NODE_OPTIONS": "--max-old-space-size=4096"},
                capture_output=True, text=True, timeout=5, check=False,
            )
            assert result.returncode == status, (status, result.returncode, result.stderr)
            assert "private-" not in result.stdout + result.stderr
            calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
            assert len(calls) == (1 if status == 0 else 2)
            assert calls[0]["args"] == ["install", "--frozen-lockfile", "--verbose"]
            assert Path(calls[0]["cwd"]).resolve() == apps.resolve()
            assert calls[0]["skip"] == "1"
            assert calls[0]["node"] == "--max-old-space-size=4096"
            assert calls[0]["umask"] == 0o022
            assert calls[0]["directory_modes"] == [0o700]
            assert calls[0]["file_modes"] and set(calls[0]["file_modes"]) == {0o600}
            assert calls[0]["snapshot"] == ['{"packages": {}}\n']
            if status:
                assert calls[1]["args"][0] == "--no-install"
                assert calls[1]["args"][1].endswith("/Helper_Scripts/ci/summarize_bun_install.mjs")
                expected = "diagnostic-unavailable" if helper_fails else "unidentified_install_failure"
                assert expected in result.stdout
            if cleanup_fails:
                assert "Bun diagnostic cleanup failed" in result.stderr
                remaining = list(runner.iterdir())
                assert len(remaining) == 1
                shutil.rmtree(remaining[0])
            assert not list(runner.iterdir())
            assert (apps / "bun.lock").read_text() == '{"packages": {}}\n'
            assert (apps / "package.json").read_text() == '{"private": true}\n'
    assert scripts[0] == scripts[1]


def _is_pytest_fixture(node: ast.AsyncFunctionDef | ast.FunctionDef) -> bool:
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if isinstance(target, ast.Name) and target.id == "fixture":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "fixture":
            return True
    return False


def _python_test_node_ids(path: str) -> set[str]:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    node_ids: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            if node.name.startswith("test") and not _is_pytest_fixture(node):
                node_ids.add(node.name)
            continue
        if not isinstance(node, ast.ClassDef):
            continue
        for child in node.body:
            if (
                isinstance(child, (ast.AsyncFunctionDef, ast.FunctionDef))
                and child.name.startswith("test")
                and not _is_pytest_fixture(child)
            ):
                node_ids.add(f"{node.name}::{child.name}")
    return node_ids


def _assert_ffmpeg_portaudio_setup(path: str, job_name: str) -> None:
    workflow = _load(path)
    steps = workflow["jobs"][job_name]["steps"]
    install_step = _get_step(steps, "Install FFmpeg and PortAudio (Linux)")
    assert install_step["uses"] == "./.github/actions/setup-ffmpeg"
    assert install_step["with"]["install-portaudio"] == "true"


def _assert_portaudio_installed_before_python_setup(path: str, job_name: str) -> None:
    workflow = _load(path)
    steps = workflow["jobs"][job_name]["steps"]
    install_step = _get_step(steps, "Install FFmpeg and PortAudio (Linux)")
    setup_step = _get_step(steps, "Setup Python and backend")
    assert install_step["uses"] == "./.github/actions/setup-ffmpeg"
    assert install_step["with"]["install-portaudio"] == "true"
    assert steps.index(install_step) < steps.index(setup_step)


def _assert_setup_skips_ffmpeg_but_keeps_portaudio(
    path: str,
    job_name: str,
    step_name: str = "Install FFmpeg and PortAudio (Linux)",
) -> None:
    workflow = _load(path)
    install_step = _get_step(workflow["jobs"][job_name]["steps"], step_name)
    assert install_step["uses"] == "./.github/actions/setup-ffmpeg"
    assert install_step["with"]["install-ffmpeg"] == "false"
    assert install_step["with"]["install-portaudio"] == "true"


def test_ci_postgres_url_exports_are_masked_before_env_write() -> None:
    workflow = _load(".github/workflows/ci.yml")
    export_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == "Export PG env vars"
    ]
    assert export_steps, "Export PG env vars steps missing"
    for step in export_steps:
        run_script = step["run"]
        password_mask_index = run_script.index('echo "::add-mask::${DB_PASSWORD}"')
        url_mask_index = run_script.index('echo "::add-mask::${DB_URL}"')
        env_write_index = run_script.index('echo "TEST_DATABASE_URL=${DB_URL}"')
        assert password_mask_index < env_write_index
        assert url_mask_index < env_write_index


def test_backend_required_has_noop_and_execute_paths() -> None:
    workflow = _load(".github/workflows/backend-required.yml")
    jobs = workflow["jobs"]
    assert "backend-required" in jobs


def test_backend_required_installs_portaudio_for_pyaudio_builds() -> None:
    _assert_ffmpeg_portaudio_setup(".github/workflows/backend-required.yml", "backend-required")
    workflow = _load(".github/workflows/backend-required.yml")
    steps = workflow["jobs"]["backend-required"]["steps"]
    install_step = _get_step(steps, "Install FFmpeg and PortAudio (Linux)")
    assert install_step["with"]["install-ffmpeg"] == "false"


def test_backend_required_type_checks_only_changed_python_files() -> None:
    workflow = _load(".github/workflows/backend-required.yml")
    steps = workflow["jobs"]["backend-required"]["steps"]
    type_step = _get_step(steps, "Type check changed backend modules")
    assert "continue-on-error" not in type_step
    assert type_step["if"] == "inputs.backend_changed == 'true'"
    run_script = type_step["run"]
    command = "python Helper_Scripts/ci/check_python_static_ratchet.py --tool mypy"
    assert [line.strip() for line in run_script.splitlines() if command in line] == [
        f'{command} --base "$BASE_SHA" --head "$HEAD_SHA"',
        command,
    ]
    assert "mypy tldw_Server_API/" not in run_script


def test_backend_required_runs_the_embeddings_call_graph_scan() -> None:
    workflow = _load(".github/workflows/backend-required.yml")
    steps = workflow["jobs"]["backend-required"]["steps"]
    names = [step.get("name") for step in steps]
    scan = _get_step(steps, "Check sync embedding calls stay off the event loop")
    position = names.index(scan["name"])
    assert names[position - 1] == "Check HTTP client patching"
    assert names[position + 1] == "Compile backend modules"
    assert scan["if"] == "inputs.backend_changed == 'true'"
    assert "python -I Helper_Scripts/ci/embeddings_call_graph.py --selftest" in scan["run"]
    assert (
        'python -I Helper_Scripts/ci/embeddings_call_graph.py --worktree --enforce --only-if-changed "$BASE_SHA" "$HEAD_SHA"'
        in scan["run"]
    )


def test_coverage_required_is_path_conditional() -> None:
    """The orchestrator runs the coverage lane only on main PRs that change a coverage path
    (TASK-15788); both floors then run, and the lane's verdict needs both."""
    workflow = _load(".github/workflows/coverage-required.yml")
    assert set(workflow["jobs"]) == {"global-coverage", "authnz-coverage"}
    orchestrator = _load(".github/workflows/required-checks.yml")
    assert orchestrator["jobs"]["coverage"]["if"] == "needs.detect.outputs.run_coverage == 'true'"


def test_conditional_required_lanes_run_whenever_they_are_called() -> None:
    """A failed change detection, or a license wait that did not pass, used to skip the required
    job, which GitHub counts as satisfied (TASK-13462, TASK-13502). Since TASK-15788 the
    orchestrator's aggregate judges both, and never skips; a lane it calls runs in full."""
    for workflow_path, job_name in (
        (".github/workflows/coverage-required.yml", "global-coverage"),
        (".github/workflows/coverage-required.yml", "authnz-coverage"),
        (".github/workflows/e2e-required.yml", "e2e-required"),
    ):
        job = _load(workflow_path)["jobs"][job_name]
        assert "needs" not in job and "if" not in job, (workflow_path, job_name)
        names = [step.get("name") for step in job["steps"]]
        assert "Require the license audit to have passed" not in names
        assert "Require change detection to have succeeded" not in names


@pytest.mark.parametrize("job_id", ["global-coverage", "authnz-coverage"])
def test_coverage_required_installs_portaudio_for_pyaudio_builds(job_id: str) -> None:
    workflow = _load(".github/workflows/coverage-required.yml")
    steps = workflow["jobs"][job_id]["steps"]
    install_step = _get_step(steps, "Install FFmpeg and PortAudio (Linux)")
    assert install_step["uses"] == "./.github/actions/setup-ffmpeg"
    assert install_step["with"]["install-ffmpeg"] == "false"
    assert install_step["with"]["install-portaudio"] == "true"


def test_coverage_required_uses_documented_global_floor() -> None:
    workflow = _load(".github/workflows/coverage-required.yml")
    steps = workflow["jobs"]["global-coverage"]["steps"]
    coverage_step = _get_step(steps, "Run global coverage floor")
    assert "--cov-fail-under=12" in coverage_step["run"]


def test_global_coverage_floor_measures_only_application_code() -> None:
    """The floor is a percentage, so what is in the denominator decides it.

    ``--cov=tldw_Server_API`` also measured ``tldw_Server_API/tests`` -- 229k
    statements this selection never covers -- which quietly diluted the number.
    Widening the scope back would move the percentage without anything about the
    code changing, so the whole target set is checked rather than merely the
    presence of the app target: adding a second ``--cov`` would dilute it just
    as effectively.

    Returns:
        None.
    """
    workflow = _load(".github/workflows/coverage-required.yml")
    steps = workflow["jobs"]["global-coverage"]["steps"]
    run = _get_step(steps, "Run global coverage floor")["run"]

    tokens = run.split()
    targets = {
        token.split("=", 1)[1] if "=" in token else tokens[index + 1]
        for index, token in enumerate(tokens)
        if token == "--cov" or token.startswith("--cov=")
    }

    assert targets == {"tldw_Server_API/app"}, (
        f"the global coverage floor measures {sorted(targets)}, not application "
        "code alone. Any extra target pulls more statements into the "
        "denominator, which moves the reported percentage without any change in "
        "what is actually tested."
    )


def test_coverage_required_enforces_authnz_coverage_floor() -> None:
    workflow = _load(".github/workflows/coverage-required.yml")
    step = _get_step(workflow["jobs"]["authnz-coverage"]["steps"], "AuthNZ coverage floor")
    # A single pytest-cov invocation combines both workers before enforcing the floor.
    args = shlex.split(step["run"].replace("\\\n", " "))
    assert args == [
        "pytest", "-q", "--disable-warnings",
        "-p", "pytest_cov", "-p", "pytest_asyncio.plugin", "-p", "timeout", "--timeout=120",
        "-p", "xdist.plugin", "-n", "2", "--dist=loadfile", "--max-worker-restart=0",
        "tldw_Server_API/tests/AuthNZ_SQLite",
        "--cov=tldw_Server_API/app/core/AuthNZ",
        "--cov=tldw_Server_API/app/core/Provider_Credentials",
        "--cov=tldw_Server_API.app.core.Usage.llm_budget_guard",
        "--cov=tldw_Server_API.app.core.Usage.llm_budget_middleware",
        "--cov=tldw_Server_API.app.services.authnz_scheduler",
        "--cov-report=term", "--cov-fail-under=35",
    ]


def test_frontend_required_lane_exists() -> None:
    workflow = _load(".github/workflows/frontend-required.yml")
    jobs = workflow["jobs"]
    assert "frontend-required" in jobs


def test_frontend_required_uses_isolated_vitest_shards() -> None:
    workflow = _load(".github/workflows/frontend-required.yml")
    jobs = workflow["jobs"]
    unit_job = jobs["frontend-unit-tests"]
    steps = unit_job["steps"]

    # License-first: the orchestrator runs this lane only after its license wait passed (TASK-15788).
    assert "needs" not in unit_job
    assert unit_job["timeout-minutes"] == 60
    assert unit_job["strategy"] == {
        "fail-fast": False,
        "max-parallel": 8,
        "matrix": {"shard": list(range(1, 9))},
    }

    setup_node = _get_step(steps, "Setup Node.js")
    setup_with = setup_node.get("with") or {}
    cache_dependency_path = setup_with.get("cache-dependency-path")
    if cache_dependency_path and not Path(str(cache_dependency_path)).exists():
        raise AssertionError(
            f"frontend-unit-tests references missing cache dependency path: {cache_dependency_path}"
        )

    setup_bun = _get_step(steps, "Setup Bun")
    if setup_bun.get("uses") != "oven-sh/setup-bun@v2":
        raise AssertionError("frontend-unit-tests must configure Bun with oven-sh/setup-bun@v2")

    install_step = _get_step(steps, "Install frontend dependencies")
    if install_step.get("working-directory") != "apps":
        raise AssertionError("frontend-unit-tests must install workspace dependencies from apps/")
    run_script = str(install_step.get("run") or "")
    if "bun install" not in run_script:
        raise AssertionError("frontend-unit-tests must install dependencies with bun install")
    if "npm ci" in run_script:
        raise AssertionError("frontend-unit-tests should not use npm ci for Bun workspace dependencies")

    test_step = _get_step(steps, "Run package-owned frontend unit tests")
    assert test_step["working-directory"] == "apps"
    test_run_script = str(test_step.get("run") or "")
    assert 'local head_package_root="${GITHUB_WORKSPACE}/${package_repo_path}"' in test_run_script
    assert 'head_command+=("--exclude=${exclude_pattern}")' in test_run_script
    assert '"${head_command[@]}"' in test_run_script
    assert 'bunx vitest run "${failed_files[@]}"' in test_run_script
    assert 'frontend_status=$?' in test_run_script
    assert 'ui_status=$?' in test_run_script
    assert 'if (( frontend_status != 0 || ui_status != 0 )); then' in test_run_script
    assert (
        'git diff --name-only --diff-filter=ACMR "$BASE_SHA" "$HEAD_SHA"'
        in test_run_script
    )
    assert (
        'git worktree add --detach "$worktree_path" "$BASE_SHA"'
        in test_run_script
    )
    assert "bun install --frozen-lockfile" in test_run_script
    assert 'run_package "frontend" "apps/tldw-frontend" "../packages/ui/**"' in test_run_script
    assert 'run_package "ui" "apps/packages/ui" ""' in test_run_script
    assert '"--reporter=default"' in test_run_script
    assert '"--reporter=json"' in test_run_script
    assert '"--outputFile.json=${head_report}"' in test_run_script
    assert 'RATCHET_SCRIPT="${GITHUB_WORKSPACE}/Helper_Scripts/ci/vitest_base_ratchet.py"' in test_run_script
    assert 'python3 "$RATCHET_SCRIPT" validate-success' in test_run_script
    assert 'python3 "$RATCHET_SCRIPT" extract' in test_run_script
    assert 'python3 "$RATCHET_SCRIPT" compare' in test_run_script
    assert 'if (( head_status == 0 )); then' in test_run_script
    assert '--changed-files "$CHANGED_FILES_PATH"' in test_run_script
    assert '"--changed=${BASE_SHA}"' in test_run_script
    assert '"--shard=${{ matrix.shard }}/8"' in test_run_script
    assert '"--maxWorkers=1"' in test_run_script
    assert '"--passWithNoTests"' in test_run_script
    assert "bun run test:run" not in test_run_script

    frontend_config = Path("apps/tldw-frontend/vitest.config.ts").read_text(
        encoding="utf-8"
    )
    assert "../packages/ui/src/**/__tests__" in frontend_config

    apps_package = json.loads(Path("apps/package.json").read_text(encoding="utf-8"))
    frontend_package = json.loads(
        Path("apps/tldw-frontend/package.json").read_text(encoding="utf-8")
    )
    ui_package = json.loads(
        Path("apps/packages/ui/package.json").read_text(encoding="utf-8")
    )
    assert {
        apps_package["dependencies"]["jsdom"],
        frontend_package["devDependencies"]["jsdom"],
        ui_package["devDependencies"]["jsdom"],
    } == {"28.1.0"}
    assert apps_package["overrides"]["@asamuzakjp/dom-selector"] == "7.1.1"
    assert apps_package["patchedDependencies"]["jsdom@28.1.0"] == "patches/jsdom@28.1.0.patch"
    assert Path("apps/patches/jsdom@28.1.0.patch").is_file()

    final_job = jobs["frontend-required"]
    assert final_job["needs"] == ["frontend-unit-tests", "outbound-browser"]
    assert final_job["timeout-minutes"] == 120
    final_steps = final_job["steps"]
    assert not any(step.get("name") == "Run frontend unit tests" for step in final_steps)
    shard_guard = _get_step(final_steps, "Require frontend unit shard success")
    shard_guard_script = str(shard_guard.get("run") or "")
    assert shard_guard["env"] == {
        "TLDW_FRONTEND_CHANGED": "${{ inputs.tldw_frontend_changed }}",
        "UNIT_SHARDS_RESULT": "${{ needs.frontend-unit-tests.result }}",
    }
    assert "$TLDW_FRONTEND_CHANGED" in shard_guard_script
    assert "$UNIT_SHARDS_RESULT" in shard_guard_script
    assert '"$TLDW_FRONTEND_CHANGED" == "false"' in shard_guard_script
    assert '"$TLDW_FRONTEND_CHANGED" != "true"' not in shard_guard_script
    assert "exit 1" in shard_guard_script


def test_e2e_required_lane_exists_and_is_conditional() -> None:
    workflow = _load(".github/workflows/e2e-required.yml")
    jobs = workflow["jobs"]
    assert "e2e-required" in jobs


def test_e2e_required_installs_portaudio_for_pyaudio_builds() -> None:
    _assert_ffmpeg_portaudio_setup(".github/workflows/e2e-required.yml", "e2e-required")
    _assert_setup_skips_ffmpeg_but_keeps_portaudio(
        ".github/workflows/e2e-required.yml",
        "e2e-required",
    )


def test_e2e_required_explicitly_loads_pytest_asyncio_plugin() -> None:
    workflow = _load(".github/workflows/e2e-required.yml")
    steps = workflow["jobs"]["e2e-required"]["steps"]
    primary = _get_step(steps, "Run critical e2e suite (attempt 1)")
    retry = _get_step(steps, "Run critical e2e suite (retry)")
    assert "-p pytest_asyncio.plugin" in primary["run"]
    assert "-p pytest_asyncio.plugin" in retry["run"]


LINUX_NATIVE_SCRAPING_JOBS = ("full-suite-linux-312-shards", "full-suite-linux-313-shards")


# Checked-in frontend browser bundles predate ubuntu-latest's move to Ubuntu 26.
PLAYWRIGHT_BROWSER_JOBS = {
    "frontend-e2e-tiers.yml": [
        "critical",
        "features",
        "admin",
        "ux-regression"
    ],
    "frontend-required.yml": [
        "frontend-required"
    ],
    "frontend-ux-gates.yml": [
        "onboarding-gate",
        "smoke-gate"
    ],
    "ui-research-workspace-nightly.yml": [
        "webui-research-workspace-real-backend",
        "extension-research-workspace-real-backend"
    ],
    "ui-research-workspace-parity.yml": [
        "webui-research-workspace-parity",
        "extension-research-workspace-parity"
    ],
    "ui-watchlists-extension-e2e.yml": [
        "watchlists-extension-e2e"
    ],
    "ux-regression-nightly.yml": [
        "ux-regression"
    ]
}


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    [
        (workflow_name, job_name)
        for workflow_name, job_names in PLAYWRIGHT_BROWSER_JOBS.items()
        for job_name in job_names
    ],
)
def test_playwright_browser_jobs_use_supported_ubuntu_image(
    workflow_name: str, job_name: str
) -> None:
    job = _load(f".github/workflows/{workflow_name}")["jobs"][job_name]
    locked = re.search(
        r'"playwright": \["playwright@(\d+)\.(\d+)\.', Path("apps/bun.lock").read_text(encoding="utf-8"),
    )
    assert locked is not None
    supported = {"ubuntu-22.04", "ubuntu-24.04"}
    if tuple(map(int, locked.groups())) >= (1, 61):
        supported.update({"ubuntu-latest", "ubuntu-26.04"})
    assert job["runs-on"] in supported


def test_playwright_browser_job_inventory_is_complete() -> None:
    actual = set()
    for path in sorted(Path(".github/workflows").glob("*.y*ml")):
        for job_name, job in _load(str(path)).get("jobs", {}).items():
            if "ubuntu" not in str(job.get("runs-on", "")):
                continue
            if any(
                re.search(r"\bplaywright\s+install\b", step.get("run", ""))
                for step in job.get("steps", [])
            ):
                actual.add((path.name, job_name))
    expected = {
        (workflow_name, job_name)
        for workflow_name, job_names in PLAYWRIGHT_BROWSER_JOBS.items()
        for job_name in job_names
    }
    expected.update(("ci.yml", job_name) for job_name in LINUX_NATIVE_SCRAPING_JOBS)
    assert actual == expected


def test_watchlists_extension_e2e_uses_playwright_chromium() -> None:
    workflow = _load(".github/workflows/ui-watchlists-extension-e2e.yml")
    job = workflow["jobs"]["watchlists-extension-e2e"]
    env = job["env"]
    steps = job["steps"]

    assert "TLDW_E2E_PLAYWRIGHT_CHANNEL" not in env
    assert env["TLDW_E2E_EXTENSION_HEADLESS"] == "0"
    assert env["TLDW_E2E_EXTENSION_TARGET_WAIT_MS"] == "5000"
    assert env["TLDW_E2E_EXTENSION_MINIMAL_LOCALES"] == "1"
    assert not any(step.get("name") == "Verify system Chrome" for step in steps)

    install_step = _get_step(steps, "Install Playwright Chromium")
    assert install_step["working-directory"] == "apps/extension"
    assert install_step["timeout-minutes"] == 10
    assert install_step["run"] == "../node_modules/.bin/playwright install --with-deps chromium"


def test_watchlists_extension_spec_uses_built_extension_launcher() -> None:
    text = Path("apps/extension/tests/e2e/watchlists.spec.ts").read_text(
        encoding="utf-8"
    )

    assert "launchWithBuiltExtensionOrSkip" in text
    assert "launchWithExtensionOrSkip" not in text
    assert "allowOffline: true" in text


def test_frontend_e2e_tiers_install_portaudio_before_backend_dependency_setup() -> None:
    workflow = _load(".github/workflows/frontend-e2e-tiers.yml")
    for job_name in ("critical", "features", "admin", "ux-regression"):
        _assert_portaudio_installed_before_python_setup(
            ".github/workflows/frontend-e2e-tiers.yml",
            job_name,
        )
        install_step = _get_step(
            workflow["jobs"][job_name]["steps"],
            "Install FFmpeg and PortAudio (Linux)",
        )
        assert install_step["with"]["install-ffmpeg"] == "false"


def test_frontend_ux_gates_skip_ffmpeg_but_keep_portaudio() -> None:
    for job_name in ("onboarding-gate", "smoke-gate"):
        _assert_setup_skips_ffmpeg_but_keeps_portaudio(
            ".github/workflows/frontend-ux-gates.yml",
            job_name,
        )


def test_onboarding_docs_gate_skips_ffmpeg_but_keeps_portaudio() -> None:
    _assert_setup_skips_ffmpeg_but_keeps_portaudio(
        ".github/workflows/onboarding-docs-gate.yml",
        "onboarding-docs-gate",
    )


def test_e2e_smoke_skips_ffmpeg_but_keeps_portaudio() -> None:
    _assert_setup_skips_ffmpeg_but_keeps_portaudio(
        ".github/workflows/e2e-smoke.yml",
        "e2e-smoke",
        step_name="Install FFmpeg and PortAudio deps",
    )


def test_e2e_smoke_uses_minimal_test_dependencies() -> None:
    workflow = _load(".github/workflows/e2e-smoke.yml")
    install_step = _get_step(workflow["jobs"]["e2e-smoke"]["steps"], "Install dependencies")
    install_script = install_step["run"]
    install_commands = "\n".join(
        line for line in install_script.splitlines() if not line.strip().startswith("#")
    )

    assert "pip install -e .[dev]" not in install_commands
    assert "locust" not in install_commands
    for package in ("pytest", "pytest-asyncio", "pytest-xdist", "pytest-timeout"):
        assert package in install_commands


def test_security_required_lane_exists_and_uses_threshold_policy() -> None:
    # security-required.yml holds only the queue kick now; the gate is security-lane.yml (TASK-15788).
    workflow = _load(".github/workflows/security-lane.yml")
    jobs = workflow["jobs"]
    assert "security-required" in jobs


def test_required_gate_names_documented() -> None:
    text = Path("Docs/Development/CI_REQUIRED_GATES.md").read_text(encoding="utf-8")
    for check_name in [
        "backend-required",
        "security-required",
        "coverage-required",
        "frontend-required",
        "e2e-required",
    ]:
        assert check_name in text


def test_security_required_bandit_does_not_preempt_threshold_filter() -> None:
    workflow = _load(".github/workflows/security-lane.yml")
    steps = workflow["jobs"]["security-required"]["steps"]
    bandit_steps = [step for step in steps if step.get("name") == "Run Bandit scan"]
    assert bandit_steps, "Run Bandit scan step missing"
    assert "--exit-zero" in bandit_steps[0]["run"]


def test_security_required_includes_dependency_review_gate() -> None:
    workflow = _load(".github/workflows/security-lane.yml")
    steps = workflow["jobs"]["security-required"]["steps"]
    dep_review_steps = [step for step in steps if step.get("name") == "Dependency review (high/critical)"]
    assert dep_review_steps, "Dependency review step missing"
    assert re.match(r"^actions/dependency-review-action@[0-9a-f]{40}$", dep_review_steps[0]["uses"])


def test_legacy_ci_workflow_name_remains_stable_for_branch_protection() -> None:
    workflow = _load(".github/workflows/ci.yml")
    assert workflow["name"] == "CI"


def test_character_chat_rate_limits_installs_portaudio_before_python_deps() -> None:
    workflow = _load(".github/workflows/ci.yml")
    steps = workflow["jobs"]["character-chat-rate-limits"]["steps"]
    install_step = _get_step(steps, "Install FFmpeg and PortAudio (Linux)")
    setup_step = _get_step(steps, "Setup Python and deps (uv)")

    assert install_step["uses"] == "./.github/actions/setup-ffmpeg"
    assert install_step["with"]["install-ffmpeg"] == "false"
    assert install_step["with"]["install-portaudio"] == "true"
    assert steps.index(install_step) < steps.index(setup_step)


def test_character_chat_rate_limits_job_is_scoped_to_rate_limit_tests() -> None:
    workflow = _load(".github/workflows/ci.yml")
    steps = workflow["jobs"]["character-chat-rate-limits"]["steps"]
    legacy_run = _get_step(steps, "Run Character_Chat rate-limit tests with TEST_MODE=0")["run"]
    new_run = _get_step(steps, "Run Character_Chat_NEW rate-limit tests with TEST_MODE=0")["run"]

    assert "tldw_Server_API/tests/Character_Chat/test_rate_limits_specific.py" in legacy_run
    assert "tldw_Server_API/tests/Character_Chat -rs" not in legacy_run
    assert "-m rate_limit" in new_run
    assert "tldw_Server_API/tests/Character_Chat_NEW/integration/test_character_api.py" in new_run
    assert "tldw_Server_API/tests/Character_Chat_NEW -rs" not in new_run


def test_full_suite_pytest_steps_do_not_leak_shared_postgres_dsn() -> None:
    workflow = _load(".github/workflows/ci.yml")
    jobs = workflow["jobs"]
    step_names = {
        "Run shard tests",
        "Run OS shard tests",
        "Run release OS shard tests",
        "Run legacy-free media checks",
    }

    checked = 0
    for job in jobs.values():
        for step in job.get("steps", []):
            if step.get("name") not in step_names:
                continue
            run_script = str(step.get("run") or "")
            assert 'export DATABASE_URL="sqlite:///./Databases/users.db"' in run_script
            assert "unset TEST_DATABASE_URL POSTGRES_TEST_DB" in run_script
            checked += 1

    assert checked >= len(step_names)


def test_windows_research_shard_has_bounded_per_test_timeout() -> None:
    workflow = _load(".github/workflows/ci.yml")
    steps = workflow["jobs"]["full-suite-windows-312-shards"]["steps"]
    run_script = str(_get_step(steps, "Run OS shard tests")["run"])

    assert 'if [ "$SHARD_NAME" = "research-websearch" ]; then' in run_script
    assert (
        "EXTRA_PYTEST_ARGS=(-vv -p pytest_timeout --timeout=120 --timeout-method=thread)"
        in run_script
    )
    assert '"${EXTRA_PYTEST_ARGS[@]}"' in run_script


def test_one_linux_312_shard_runs_under_non_utc_timezone() -> None:
    """UTC CI hides host-offset timestamp bugs (the delta is zero), so one shard runs elsewhere."""
    job = _load(".github/workflows/ci.yml")["jobs"]["full-suite-linux-312-shards"]

    assert job["env"]["TZ"] == "${{ matrix.shard.tz || 'UTC' }}"
    tzs = {s["name"]: s.get("tz") for s in job["strategy"]["matrix"]["shard"]}
    assert tzs["product-evaluations-unit"] == "America/Los_Angeles"


def test_embedding_model_cache_restore_is_non_blocking() -> None:
    workflow = _load(".github/workflows/ci.yml")
    cache_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == "Cache embedding models"
    ]

    assert len(cache_steps) == 6
    for step in cache_steps:
        assert step.get("uses") == "actions/cache@v5"
        assert step.get("continue-on-error") is True
        assert "github.event_name != 'workflow_dispatch'" in str(step.get("if"))
        assert "rag-new-" not in str(step.get("if"))


def test_embedding_model_setup_skips_non_embedding_chunking_shard() -> None:
    workflow = _load(".github/workflows/ci.yml")
    embedding_setup_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") in {"Cache embedding models", "Pre-download embedding models"}
    ]

    assert len(embedding_setup_steps) == 12
    for step in embedding_setup_steps:
        condition = str(step.get("if"))
        assert "ai-chunking-code-json-xml" not in condition
        assert "ai-chunking-templates" not in condition


def test_embedding_model_predownload_skips_backpressure_shard() -> None:
    workflow = _load(".github/workflows/ci.yml")
    predownload_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == "Pre-download embedding models"
    ]

    assert len(predownload_steps) == 6
    for step in predownload_steps:
        condition = str(step.get("if"))
        run_script = str(step.get("run") or "")
        assert "matrix.shard.name != 'ai-embeddings-backpressure'" in condition
        assert "matrix.shard.name != 'ai-embeddings-dlq-config'" in condition
        assert "matrix.shard.name != 'ai-embeddings-media-validation'" in condition
        assert "matrix.shard.name != 'ai-embeddings-policy'" in condition
        assert "env.RUN_MODEL_TESTS == '1'" in condition
        assert "env.RUN_REAL_HF_EMBEDDING_TESTS == '1'" in condition
        assert "env.RUN_REAL_HF_EMBEDDING_TESTS == 'true'" in condition
        assert "startsWith(matrix.shard.name, 'rag-new-')" not in condition
        assert '[[ "$SHARD_NAME" == "ai-embeddings-v5-core" ]]' not in run_script
        assert run_script.count("download_embedding_models.py") == 1
        assert "--skip-defaults --model sentence-transformers/all-MiniLM-L6-v2" in run_script
        assert (
            "python Helper_Scripts/download_embedding_models.py --target models/embeddings\n"
            not in run_script
        )


def test_setup_ffmpeg_action_can_skip_ffmpeg_but_keep_portaudio() -> None:
    action = _load(".github/actions/setup-ffmpeg/action.yml")
    assert action["inputs"]["install-ffmpeg"]["default"] == "true"

    linux_step = _get_step(action["runs"]["steps"], "Install FFmpeg (Linux)")
    assert (
        "runner.os == 'Linux' && (inputs.install-ffmpeg == 'true' || inputs.install-portaudio == 'true')"
        in linux_step["if"]
    )
    linux_script = linux_step["run"]
    assert 'inputs.install-ffmpeg' in linux_script
    assert (
        "grep -rl 'packages.microsoft.com' /etc/apt/sources.list.d | xargs -r sudo rm -f || true"
        in linux_script
    )
    assert (
        "grep -rl 'azure.archive.ubuntu.com' /etc/apt/sources.list.d | xargs -r sudo sed -i"
        in linux_script
    )
    assert (
        "grep -rl 'azure.archive.ubuntu.com' /etc/apt/sources.list.d | xargs -r sudo sed -i "
        "'s|http://azure.archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' || true"
        in linux_script
    )
    assert 'source "${{ github.action_path }}/../apt-bounded.sh"' in linux_script
    assert 'apt_bounded update "${apt_opts[@]}"' in linux_script
    # PortAudio installs on its own when FFmpeg is skipped.
    assert 'if [ "${{ inputs.install-ffmpeg }}" = "true" ]; then\n  packages+=(ffmpeg)' in linux_script
    assert (
        'if [ "${{ inputs.install-portaudio }}" = "true" ]; then\n'
        "  packages+=(portaudio19-dev python3-all-dev)"
    ) in linux_script
    assert (
        'apt_bounded install -y --no-install-recommends "${apt_opts[@]}" "${packages[@]}"'
        in linux_script
    )

    windows_step = _get_step(action["runs"]["steps"], "Install FFmpeg (Windows)")
    assert "inputs.install-ffmpeg == 'true'" in windows_step["if"]


def test_wait_for_postgres_action_bounds_linux_client_install() -> None:
    action = _load(".github/actions/wait-for-postgres/action.yml")
    install_step = _get_step(action["runs"]["steps"], "Install client (Linux)")
    install_script = install_step["run"]
    assert "command -v pg_isready" in install_script
    assert (
        "grep -rl 'azure.archive.ubuntu.com' /etc/apt/sources.list.d | xargs -r sudo sed -i "
        "'s|http://azure.archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' || true"
        in install_script
    )
    assert 'source "${{ github.action_path }}/../apt-bounded.sh"' in install_script
    assert 'apt_bounded update "${apt_opts[@]}"' in install_script
    assert (
        'apt_bounded install -y --no-install-recommends "${apt_opts[@]}" postgresql-client'
        in install_script
    )


def test_apt_bounded_helper_sets_timeouts_and_wall_clock_bound() -> None:
    helper = Path(".github/actions/apt-bounded.sh").read_text(encoding="utf-8")
    assert "Acquire::http::Timeout=20" in helper
    assert "Acquire::https::Timeout=20" in helper
    assert 'apt_deadline=$((SECONDS + ${APT_TOTAL_SECONDS:-600}))' in helper
    assert 'sudo timeout --kill-after=15s "$limit" apt-get "$@"' in helper
    assert 'sudo timeout --kill-after=10s "$limit" dpkg --configure -a' in helper


def test_full_suite_ffmpeg_setup_scopes_heavy_install_to_media_runtime_shards() -> None:
    workflow = _load(".github/workflows/ci.yml")
    matrix_jobs = [
        "full-suite-linux-312-shards",
        "full-suite-linux-313-shards",
        "full-suite-macos-312-shards",
        "full-suite-windows-312-shards",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    ]
    expected_condition = (
        "${{ startsWith(matrix.shard.name, 'media-') || "
        "matrix.shard.name == 'ai-embeddings-media-validation' || "
        "matrix.shard.name == 'rag-new-unit-media-ingest' || "
        "matrix.shard.name == 'product-claims-service' || "
        "matrix.shard.name == 'auth-integration-single-user' || "
        "matrix.shard.name == 'auth-integration-s-z' || "
        "(matrix.shard.name == 'platform-services-core' || "
        "matrix.shard.name == 'platform-services-main-routing' || "
        "matrix.shard.name == 'platform-services-main-pollers') }}"
    )

    wizard_step = _get_step(workflow["jobs"]["wizard-tests"]["steps"], "Install FFmpeg and PortAudio (Linux)")
    assert wizard_step["with"]["install-ffmpeg"] == "true"

    for job_name in matrix_jobs:
        setup_steps = [
            step
            for step in workflow["jobs"][job_name]["steps"]
            if step.get("uses") == "./.github/actions/setup-ffmpeg"
        ]
        assert len(setup_steps) == 1
        setup_step = setup_steps[0]
        assert setup_step["with"]["install-portaudio"] == "true"
        assert setup_step["with"]["install-ffmpeg"] == expected_condition
        assert "product-watchlists" not in setup_step["with"]["install-ffmpeg"]
        assert "product-workflows" not in setup_step["with"]["install-ffmpeg"]


@pytest.mark.parametrize(
    ("job_name", "needs_system_deps"),
    [(job_name, True) for job_name in LINUX_NATIVE_SCRAPING_JOBS]
    + [
        ("full-suite-macos-312-shards", False),
        ("full-suite-windows-312-shards", False),
        ("full-suite-os-313-release-shards", False),
    ],
)
def test_full_suite_installs_chromium_for_native_scraping(job_name: str, needs_system_deps: bool) -> None:
    job = _load(".github/workflows/ci.yml")["jobs"][job_name]
    if needs_system_deps:
        assert job["runs-on"] == "${{ startsWith(matrix.shard.name, 'integrations') && 'ubuntu-24.04' || 'ubuntu-latest' }}"
    steps = job["steps"]
    setup = _get_step(steps, "Install Chromium for native scraping tests")
    assert setup["if"] == "startsWith(matrix.shard.name, 'integrations')"
    install = "python -m playwright install"
    expected = f"{install} --with-deps chromium" if needs_system_deps else f"{install} chromium"
    assert setup["run"] == expected
    assert steps.index(_get_step(steps, "Setup Python and deps (with uv)")) < steps.index(setup)


def test_full_suite_test_result_uploads_are_non_blocking() -> None:
    workflow = _load(".github/workflows/ci.yml")
    upload_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if str(step.get("name", "")).startswith("Upload test results")
    ]

    assert len(upload_steps) == 6
    for step in upload_steps:
        assert step.get("if") == "always()"
        assert step.get("continue-on-error") is True
        assert step.get("uses") == "actions/upload-artifact@v7"


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def test_full_suite_summaries_follow_the_selected_tier() -> None:
    workflow = _load(".github/workflows/ci.yml")
    expected_if = """always() && !cancelled() && (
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
) && (
  needs.changes.outputs.tier == 'nightly' ||
  needs.changes.outputs.tier == 'release'
)"""
    summary_to_shards = {
        "full-suite-linux-312-summary": "full-suite-linux-312-shards",
        "full-suite-linux-313-summary": "full-suite-linux-313-shards",
        "full-suite-macos-312-summary": "full-suite-macos-312-shards",
        "full-suite-windows-312-summary": "full-suite-windows-312-shards",
    }

    release_if = expected_if.rsplit(") && (", 1)[0] + ") && (needs.changes.outputs.tier == 'release')"

    for summary_job, shard_job in summary_to_shards.items():
        job = workflow["jobs"][summary_job]
        assert job["needs"] == [shard_job, "changes", "admission", "await_license"]
        wanted = expected_if if summary_job == "full-suite-linux-312-summary" else release_if
        assert _normalize_ws(job["if"]) == _normalize_ws(wanted), summary_job


def test_full_suite_regression_selectors_have_one_owner_per_matrix() -> None:
    expected = {
        "Chunking/test_code_source_spans.py": "ai-chunking-code-json-xml",
        "Chunking/test_sentence_fallback.py": "ai-chunking-semantic-security",
        "Chunking/test_stream_source_units.py": "ai-chunking-semantic-security",
        "Embeddings/test_dedup_banding.py": "ai-embeddings-core",
        "RAG_NEW/integration/test_rag_retrieval_owner.py": "rag-new-integration-core",
        "Character_Chat/test_alias_and_history_window.py": "chat-character-legacy-core",
        "Workflows/test_pause_wait_backoff.py": "product-workflows-engine",
        "Workflows/test_schedule_timezone_edits.py": "product-workflows-engine",
    }
    for name, job in _load(".github/workflows/ci.yml")["jobs"].items():
        if not name.startswith("full-suite-") or not name.endswith("-shards"):
            continue
        for path, owner in expected.items():
            owners = [
                shard["name"]
                for shard in job["strategy"]["matrix"]["shard"]
                for selector in shard["paths"].split()
                if selector == f"tldw_Server_API/tests/{path}"
            ]
            assert owners == [owner], (name, path, owners)


def test_full_suite_splits_slow_chat_and_retrieval_shards() -> None:
    """Require each feature's tests to be covered once by its designated shards."""
    workflow = _load(".github/workflows/ci.yml")
    matrix_jobs = [
        "full-suite-linux-312-shards",
        "full-suite-linux-313-shards",
        "full-suite-macos-312-shards",
        "full-suite-windows-312-shards",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    ]

    for job_name in matrix_jobs:
        shards = workflow["jobs"][job_name]["strategy"]["matrix"]["shard"]
        shard_names = {shard["name"] for shard in shards}
        rag_new_shards = {
            "rag-new-integration-agentic",
            "rag-new-integration-batch",
            "rag-new-integration-core",
            "rag-new-integration-research",
            "rag-new-property-core",
            "rag-new-unit-agentic",
            "rag-new-unit-cache-vector",
            "rag-new-unit-core-misc",
            "rag-new-unit-guardrails-source",
            "rag-new-unit-media-ingest",
            "rag-new-unit-pipeline",
            "rag-new-unit-rag-contracts",
            "rag-new-unit-unified-pipeline",
        }
        assert "ai-retrieval" not in shard_names
        assert "chat-llm" not in shard_names
        assert "product-modules" not in shard_names
        assert "chat-character-unit" not in shard_names
        assert "rag-research" not in shard_names
        assert "rag-new" not in shard_names
        assert "core-smoke" not in shard_names
        assert "admin-a-b" not in shard_names
        assert "admin-c-d" not in shard_names
        assert "admin-e-l" not in shard_names
        assert "admin-m-r" not in shard_names
        assert "admin-s-z" not in shard_names
        assert "admin-bundle" not in shard_names
        assert "admin-e2e" not in shard_names
        assert "ai-chromadb-chunking" not in shard_names
        assert "auth-db" not in shard_names
        assert "ai-embeddings" not in shard_names
        assert "ai-embeddings-policy-v5" not in shard_names
        assert "chat-character-legacy" not in shard_names
        assert "chat-character-integration" not in shard_names
        assert "chat-character-db" not in shard_names
        assert "product-claims" not in shard_names
        assert "product-evaluations" not in shard_names
        assert "product-prompts-workflows" not in shard_names
        assert "platform-mcp" not in shard_names
        assert "core-audit-security" not in shard_names
        assert {
            "core-audit-support",
            "core-audit-unified",
            "core-config",
            "core-security",
            "core-server-smoke",
            "core-setup-usage",
            "core-utils-tooling",
        }.issubset(shard_names)
        assert {
            "admin-a-api",
            "admin-backup-api",
            "admin-backup-core",
            "admin-budgets",
            "admin-bundle-ops",
            "admin-bundle-sanitizers",
            "admin-byok-core",
            "admin-byok-validation",
            "admin-conflicts-data-admin",
            "admin-data-ops",
            "admin-data-subject-api",
            "admin-data-subject-repo-dsr",
            "admin-e2e-access",
            "admin-e2e-reset-backups",
            "admin-e2e-seed",
            "admin-e2e-session-dsr",
            "admin-e2e-single-user",
            "admin-g-i",
            "admin-incidents",
            "admin-llm-providers",
            "admin-llm-usage",
            "admin-maintenance-misc",
            "admin-monitoring",
            "admin-ops-dependencies",
            "admin-ops-endpoints",
            "admin-ops-webhooks-orgs",
            "admin-pricing-retention-roles-router",
            "admin-profiles-rate-registration",
            "admin-s-sessions-settings",
            "admin-split-storage-tools",
            "admin-system-usage",
            "admin-users",
            "admin-watchlists-webhooks",
        }.issubset(shard_names)
        auth_db_shards = {
            "auth-core-root-property",
            "auth-core-unit-admin-api",
            "auth-core-unit-auth",
            "auth-core-unit-authnz",
            "auth-core-unit-b-d",
            "auth-core-unit-e-l",
            "auth-core-unit-m-z",
            "auth-integration-admin-auth",
            "auth-integration-authnz",
            "auth-integration-b-d",
            "auth-integration-e-o",
            "auth-integration-postgres-profiles",
            "auth-integration-prompts",
            "auth-integration-providers-r",
            "auth-integration-single-user",
            "auth-integration-s-z",
            "auth-postgres",
            "auth-sqlite-a-b",
            "auth-sqlite-c-z",
            "auth-unit-a-l",
            "auth-unit-m-z",
            "chacha-core-stores",
            "chacha-character-conversation",
            "chacha-content-persona",
            "chacha-workspaces",
            "db-management-a-c",
            "db-management-d-l",
            "db-management-m",
            "db-management-n-assets-notes",
            "db-management-n-forks-retention",
            "db-management-o-r",
            "db-management-s-z",
            "db-privileges",
        }
        assert auth_db_shards.issubset(shard_names)
        assert "auth-core" not in shard_names
        assert {
            "ai-chromadb",
            "ai-chunking-code-json-xml",
            "ai-chunking-core",
            "ai-chunking-semantic-security",
            "ai-chunking-templates",
            "ai-embeddings-async",
            "ai-embeddings-backpressure",
            "ai-embeddings-chromadb-core",
            "ai-embeddings-core",
            "ai-embeddings-dlq-config",
            "ai-embeddings-hyde-ledger",
            "ai-embeddings-jobs-runtime",
            "ai-embeddings-media-validation",
            "ai-embeddings-observability",
            "ai-embeddings-policy",
            "ai-embeddings-v5-core",
            "ai-embeddings-v5-integration",
            "vector-stores-api",
            "vector-stores-integration",
            "vector-stores-unit",
            "paper-search",
            "rag-legacy",
            "research-websearch",
        }.issubset(shard_names)
        assert rag_new_shards.issubset(shard_names)
        assert {
            "chat-character-legacy-core",
            "chat-character-legacy-files",
            "chat-character-legacy-worldbook",
            "chat-character-db-core",
            "chat-character-db-api",
            "chat-character-unit-core",
            "chat-character-unit-chat",
            "chat-character-unit-persona",
            "chat-character-unit-prd",
            "chat-character-property",
            "chat-character-integration-api",
            "chat-character-integration-chat",
            "chat-character-integration-context",
            "llm-adapters-unit",
            "llm-adapters-chat-endpoint",
            "llm-adapters-chat-errors-core",
            "llm-adapters-chat-errors-extra",
            "llm-adapters-orchestrator-core",
            "llm-adapters-orchestrator-extra",
            "llm-calls-core",
            "llm-calls-property",
            "llm-local-runtime",
            "llm-local-backends",
        }.issubset(shard_names)
        chat_core_shards = {
            "chat-integration-a-c",
            "chat-integration-chat-e",
            "chat-integration-d-z",
            "chat-unit-a-l",
            "chat-unit-m-z",
            "chat-new-integration-a-g",
            "chat-new-integration-h",
            "chat-new-integration-i-n",
            "chat-new-integration-o-z-property",
            "chat-new-unit-a-l",
            "chat-new-unit-m-z",
            "chatbooks-streaming",
        }
        assert chat_core_shards.issubset(shard_names)
        assert "chat-core" not in shard_names
        workflow_shards = {
            "product-workflows-adapters-core",
            "product-workflows-api",
            "product-workflows-engine",
            "product-workflows-runtime",
            "product-workflows-storage",
            "product-workflows-step-adapters",
            "product-workflows-step-capabilities",
            "product-workflows-step-registry",
        }
        product_shards = {
            "product-claims-core",
            "product-claims-engine",
            "product-claims-monitoring",
            "product-claims-service",
            "product-collections-a-o",
            "product-collections-p-z",
            "product-evaluations-abtest",
            "product-evaluations-core",
            "product-evaluations-integration",
            "product-evaluations-rag-runs",
            "product-evaluations-recipes-persona",
            "product-evaluations-unit",
            "product-flashcards",
            "product-notes-legacy",
            "product-notes-new-core",
            "product-notes-new-integration",
            "product-notes-new-integration-api",
            "product-persona",
            "product-persona-v-z",
            "product-personalization",
            "product-prompt-studio-integration-a",
            "product-prompt-studio-integration-b-z",
            "product-prompt-studio-unit",
            "product-prompts-legacy",
            "product-prompts-new",
            "product-watchlists-a-r",
            "product-watchlists-core",
            "product-watchlists-pipeline",
        } | workflow_shards
        assert product_shards.issubset(shard_names)
        assert "product-workflows" not in shard_names
        assert "product-workflows-adapters" not in shard_names
        assert "product-watchlists" not in shard_names
        platform_shards = {
            "platform-infrastructure-metrics",
            "platform-mcp-core",
            "platform-resource-governance",
            "platform-sandbox-admin-artifacts",
            "platform-sandbox-runtimes",
            "platform-sandbox-state-store",
            "platform-sandbox-ws-streams",
            "platform-services-core",
            "platform-services-main-pollers",
            "platform-services-main-routing",
            "platform-services-shutdown-lifespan",
            "platform-services-startup",
        }
        assert platform_shards.issubset(shard_names)
        shard_paths = {shard["name"]: shard["paths"] for shard in shards}
        shard_path_sets = {
            name: set(str(paths).split()) for name, paths in shard_paths.items()
        }
        media_ingestion_shards = {
            "media-core-documents",
            "media-core-api",
            "media-ingestion-new-ocr",
            "media-ingestion-new-integration",
            "media-ingestion-new-unit-core",
            "media-ingestion-new-unit-mediawiki",
            "media-ingestion-new-unit-persistence",
            "media-ingestion-new-unit-processing",
            "media-ingestion-modification",
        }
        assert ({
            "media-audio",
            "media-tts-integration",
            "media-tts-unit-adapters",
            "media-tts-unit-core",
            "media-legacy-free-core",
            "media-legacy-free-integration",
            "media-legacy-free-unit",
        } | media_ingestion_shards).issubset(
            shard_names
        )
        assert "media-ingestion" not in shard_names
        assert "media-ingestion-new-unit" not in shard_names
        assert shard_path_sets["media-audio"] == {
            "tldw_Server_API/tests/Audio",
            "tldw_Server_API/tests/AudioJobs",
            "tldw_Server_API/tests/Audio_Studio",
            "tldw_Server_API/tests/Benchmarks",
            "tldw_Server_API/tests/STT",
            "tldw_Server_API/tests/VLM",
        }
        assert shard_path_sets["media-core-documents"] == {
            "tldw_Server_API/tests/Media/test_document*.py",
            "tldw_Server_API/tests/Media/test_pdf_text_normalization.py",
        }
        assert shard_path_sets["media-core-api"] == {
            "tldw_Server_API/tests/Media/test_archive_member_cap.py",
            "tldw_Server_API/tests/Media/test_atomic_media_reprocess.py",
            "tldw_Server_API/tests/Media/test_audio_summary_service_prompt.py",
            "tldw_Server_API/tests/Media/test_auto_chunking_process_endpoints.py",
            "tldw_Server_API/tests/Media/test_cache_index.py",
            "tldw_Server_API/tests/Media/test_capture_version_deletion_current_material.py",
            "tldw_Server_API/tests/Media/test_ebook_summary_service_prompt.py",
            "tldw_Server_API/tests/Media/test_email_summary_service_prompt.py",
            "tldw_Server_API/tests/Media/test_ingest_web_content_endpoint_sanitization.py",
            "tldw_Server_API/tests/Media/test_json_*.py",
            "tldw_Server_API/tests/Media/test_media_*.py",
            "tldw_Server_API/tests/Media/test_navigation_policy_contract.py",
            "tldw_Server_API/tests/Media/test_navigation_snapshots.py",
            "tldw_Server_API/tests/Media/test_reader_pdf_and_visibility.py",
            "tldw_Server_API/tests/Media/test_pdf_summary_service_prompt.py",
            "tldw_Server_API/tests/Media/test_process_code_and_uploads.py",
            "tldw_Server_API/tests/Media/test_upload_sink_security.py",
            "tldw_Server_API/tests/Media/test_video_summary_service_prompt.py",
            "tldw_Server_API/tests/Media/test_web_summary_service_prompt.py",
            "tldw_Server_API/tests/Media/unit",
        }
        assert shard_path_sets["media-ingestion-new-ocr"] == {
            "tldw_Server_API/tests/MediaIngestion_NEW/test_*.py"
        }
        assert shard_path_sets["media-ingestion-new-integration"] == {
            "tldw_Server_API/tests/MediaIngestion_NEW/integration"
        }
        assert shard_path_sets["media-ingestion-new-unit-core"] == {
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_archive_and_sanitization.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_audio_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_auto_chunking_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_book_zip_safe_extract.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_book_processing_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_ebook_safe_paths.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_email_archive_worker.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_email_endpoint_error_mapping.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_email_logging_safety_13376_2.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_epub_reading_order.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_file_validation.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_filename_and_mime_and_archive.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_ingest_jobs_batch_lookup.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_media_add_deps_error_mapping.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_media_canonical_helpers.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_media_ingest*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_media_list_no_slash_redirect.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_media_upload_failures.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_original_file_replacement.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_research_discovery_handoff.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_reused_transcript_llm_quota_refusal.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_url_hint_for_display.py",
        }
        assert shard_path_sets["media-ingestion-new-unit-mediawiki"] == {
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_mediawiki_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_ms_g_eval_validation.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_pdf_analysis_regressions.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_pdf_safe_paths.py",
        }
        assert shard_path_sets["media-ingestion-new-unit-persistence"] == {
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_persistence_*.py",
        }
        assert shard_path_sets["media-ingestion-new-unit-processing"] == {
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_plaintext_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_playlist_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_process_batch_media_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_process_document_like_item_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_transcription_form_model.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_transcription_models_endpoint.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_utils_time_conversion.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_video_*.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_visual_ingestion.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_whisper_model_path_resolution.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_xml_ingestion.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_yt_dlp_support.py",
            "tldw_Server_API/tests/MediaIngestion_NEW/unit/test_youtube_audio_downloads.py",
        }
        assert shard_path_sets["media-ingestion-modification"] == {
            "tldw_Server_API/tests/Media_Ingestion_Modification"
        }
        media_ingestion_test_files = sorted(
            str(path)
            for dirname in (
                "Media",
                "MediaIngestion_NEW",
                "Media_Ingestion_Modification",
            )
            for path in Path("tldw_Server_API/tests", dirname).glob("**/test*.py")
        )
        covered_media_files: dict[str, str] = {}
        for shard_name in media_ingestion_shards:
            for pattern in shard_path_sets[shard_name]:
                if Path(pattern).is_dir():
                    matches: list[str] | set[str] = [
                        filename
                        for filename in media_ingestion_test_files
                        if filename.startswith(f"{pattern}/")
                    ]
                else:
                    matches = sorted(fnmatch.filter(media_ingestion_test_files, pattern))
                assert matches, f"{shard_name} pattern {pattern} did not match any media tests"
                for filename in matches:
                    assert filename not in covered_media_files, (
                        f"{filename} covered by both {covered_media_files[filename]} and {shard_name}"
                    )
                    covered_media_files[filename] = shard_name
        assert set(covered_media_files) == set(media_ingestion_test_files)
        assert "tldw_Server_API/tests/VectorStores" not in shard_path_sets["ai-embeddings-core"]
        assert "vector-stores" not in shard_names
        assert shard_path_sets["ai-chromadb"] == {"tldw_Server_API/tests/ChromaDB"}
        assert "tldw_Server_API/tests/Admin" not in shard_path_sets["core-server-smoke"]
        assert "tldw_Server_API/tests/RAG_NEW" not in shard_path_sets["rag-legacy"]
        for shard_name in rag_new_shards:
            assert "tldw_Server_API/tests/RAG" not in shard_path_sets[shard_name]
        assert "tldw_Server_API/tests/PaperSearch" not in shard_path_sets["research-websearch"]
        assert "tldw_Server_API/tests/WebSearch" not in shard_path_sets["paper-search"]
        assert "tldw_Server_API/tests/Characters" not in shard_path_sets["chat-character-legacy-core"]
        assert "tldw_Server_API/tests/Characters" not in shard_path_sets["chat-character-db-core"]
        assert "tldw_Server_API/tests/Characters" not in shard_path_sets["chat-character-db-api"]
        assert "tldw_Server_API/tests/Character_Chat_NEW/unit" not in shard_path_sets["chat-character-property"]
        assert shard_path_sets["chat-unit-a-l"] == {
            "tldw_Server_API/tests/Chat/unit/test_[a-l]*.py"
        }
        assert shard_path_sets["chat-unit-m-z"] == {
            "tldw_Server_API/tests/Chat/unit/test_[m-z]*.py"
        }
        assert shard_path_sets["chat-new-unit-a-l"] == {
            "tldw_Server_API/tests/Chat_NEW/unit/test_[a-l]*.py"
        }
        assert shard_path_sets["chat-new-unit-m-z"] == {
            "tldw_Server_API/tests/Chat_NEW/unit/test_[m-z]*.py"
        }
        assert shard_path_sets["chatbooks-streaming"] == {
            "tldw_Server_API/tests/Chatbooks",
            "tldw_Server_API/tests/Explainer",
            "tldw_Server_API/tests/Streaming",
        }
        chat_core_files = {
            str(path)
            for dirname in ("Chat", "Chat_NEW", "Chatbooks", "Explainer", "Streaming")
            for path in Path("tldw_Server_API/tests", dirname).glob("**/test*.py")
        }
        covered_chat_core_files: dict[str, str] = {}
        for shard_name in chat_core_shards:
            for pattern in shard_path_sets[shard_name]:
                if Path(pattern).is_dir():
                    prefix = f"{pattern.rstrip('/')}/"
                    matches = {
                        filename
                        for filename in chat_core_files
                        if filename.startswith(prefix)
                    }
                else:
                    matches = {
                        filename
                        for filename in chat_core_files
                        if fnmatch.fnmatch(filename, pattern)
                    }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_chat_core_files, (
                        f"{filename} matched both "
                        f"{covered_chat_core_files[filename]} and {shard_name}"
                    )
                    covered_chat_core_files[filename] = shard_name
        assert set(covered_chat_core_files) == chat_core_files
        for name in ("product-collections-a-o", "product-collections-p-z"):
            assert "tldw_Server_API/tests/Claims" not in shard_path_sets[name]
        assert "tldw_Server_API/tests/Evaluations" not in shard_path_sets["product-claims-core"]
        watchlist_shards = {
            "product-watchlists-a-r",
            "product-watchlists-core",
            "product-watchlists-pipeline",
        }
        watchlist_test_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Watchlists").glob("test*.py")
        }
        covered_watchlist_files: dict[str, str] = {}
        for shard_name in watchlist_shards:
            for pattern in shard_path_sets[shard_name]:
                matches = sorted(fnmatch.filter(watchlist_test_files, pattern))
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    if filename in covered_watchlist_files:
                        raise AssertionError(
                            f"{filename} is listed by multiple watchlist shards: "
                            f"{covered_watchlist_files[filename]} and {shard_name}"
                        )
                    covered_watchlist_files[filename] = shard_name
        assert set(covered_watchlist_files) == watchlist_test_files

        core_shards = {
            "core-audit-support",
            "core-audit-unified",
            "core-config",
            "core-security",
            "core-security-egress",
            "core-security-http-hop",
            "core-server-smoke",
            "core-setup-usage",
            "core-utils-tooling",
        }
        if not job_name.startswith("full-suite-linux-"):
            # The Windows 3.13 run reached only 71% with these scans in core-utils-tooling.
            # Keep two independent budgets for the lint scans on the shared native matrix.
            for group in ("a-l", "m-z"):
                name = f"core-lint-{group}"
                core_shards.add(name)
                expected = f"tldw_Server_API/tests/lint/test_[{group}]*.py"
                if shard_path_sets.get(name) != {expected}:
                    pytest.fail(f"{job_name} must assign {expected} exclusively to {name}")
        core_dirs = (
            "Audit",
            "Config",
            "Context_Integrity",
            "Health",
            "Helper_Scripts",
            "Logging",
            "Security",
            "Setup",
            "Usage",
            "Utils",
            "helpers",
            "http_client",
            "lint",
            "perf",
            "sanity_tests",
            "schemas",
            "unit",
        )
        core_files = {
            path.as_posix()
            for path in Path("tldw_Server_API/tests").glob("test*.py")
        }
        for dirname in core_dirs:
            core_files.update(
                path.as_posix()
                for path in Path("tldw_Server_API/tests", dirname).glob("**/test*.py")
            )
        # Pytest also collects suffix-named modules. Linux still selects the entire directory.
        core_files.update(path.as_posix() for path in Path("tldw_Server_API/tests/lint").rglob("*_test.py"))

        covered_core_files: dict[str, str] = {}
        for shard_name in core_shards:
            for pattern in shard_path_sets[shard_name]:
                if Path(pattern).is_dir():
                    prefix = f"{pattern.rstrip('/')}/"
                    matches = {
                        filename
                        for filename in core_files
                        if filename.startswith(prefix)
                    }
                else:
                    # Match shell path components: a star cannot reach into a subdirectory.
                    matches = {path.as_posix() for path in Path().glob(pattern)} & core_files
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_core_files, (
                        f"{filename} matched both "
                        f"{covered_core_files[filename]} and {shard_name}"
                    )
                    covered_core_files[filename] = shard_name

        assert set(covered_core_files) == core_files

        admin_shards = {
            "admin-a-api",
            "admin-backup-api",
            "admin-backup-core",
            "admin-budgets",
            "admin-bundle-ops",
            "admin-bundle-sanitizers",
            "admin-byok-core",
            "admin-byok-validation",
            "admin-conflicts-data-admin",
            "admin-data-ops",
            "admin-data-subject-api",
            "admin-data-subject-repo-dsr",
            "admin-e2e-access",
            "admin-e2e-reset-backups",
            "admin-e2e-seed",
            "admin-e2e-session-dsr",
            "admin-e2e-single-user",
            "admin-g-i",
            "admin-incidents",
            "admin-llm-providers",
            "admin-llm-usage",
            "admin-maintenance-misc",
            "admin-monitoring",
            "admin-ops-dependencies",
            "admin-ops-endpoints",
            "admin-ops-webhooks-orgs",
            "admin-pricing-retention-roles-router",
            "admin-profiles-rate-registration",
            "admin-s-sessions-settings",
            "admin-split-storage-tools",
            "admin-system-usage",
            "admin-users",
            "admin-watchlists-webhooks",
        }
        admin_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Admin").glob("test*.py")
        }
        admin_test_functions_by_file = {
            filename: _python_test_function_names(filename)
            for filename in admin_files
        }
        covered_admin_files: dict[str, str] = {}
        covered_admin_nodeids: set[str] = set()
        covered_admin_nodeids_by_file: dict[str, set[str]] = {}
        for shard_name in admin_shards:
            for pattern in shard_path_sets[shard_name]:
                file_pattern = pattern.split("::", 1)[0]
                assert file_pattern.startswith("tldw_Server_API/tests/Admin/")
                matches = {
                    filename
                    for filename in admin_files
                    if fnmatch.fnmatch(filename, file_pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                if "::" in pattern:
                    assert len(matches) == 1, (
                        f"{shard_name} node id must target one file: {pattern}"
                    )
                    test_name = pattern.rsplit("::", 1)[1]
                    filename = next(iter(matches))
                    assert test_name in admin_test_functions_by_file[filename], (
                        f"{shard_name} references missing test node id: {pattern}"
                    )
                    assert pattern not in covered_admin_nodeids, (
                        f"{pattern} is listed by multiple admin e2e shards"
                    )
                    covered_admin_nodeids.add(pattern)
                    covered_admin_nodeids_by_file.setdefault(filename, set()).add(
                        test_name
                    )
                for filename in matches:
                    if filename in covered_admin_files and "::" not in pattern:
                        raise AssertionError(
                            f"{filename} matched both "
                            f"{covered_admin_files[filename]} and {shard_name}"
                        )
                    covered_admin_files[filename] = shard_name

        assert set(covered_admin_files) == admin_files
        for filename, covered_nodeids in covered_admin_nodeids_by_file.items():
            assert covered_nodeids == admin_test_functions_by_file[filename], (
                f"{filename} admin node-id shard coverage mismatch"
            )

        auth_db_dirs = (
            "AuthNZ",
            "AuthNZ_Postgres",
            "AuthNZ_SQLite",
            "AuthNZ_Unit",
            "ChaChaNotesDB",
            "DB",
            "DB_Management",
            "MediaDB2",
            "PrivilegeCatalog",
            "Privileges",
        )
        auth_db_roots = {
            f"tldw_Server_API/tests/{dirname}/"
            for dirname in auth_db_dirs
        }
        # Individual files outside auth_db_dirs that are legitimately bundled
        # into an auth/db shard (e.g. persona-adjacent API tests living under
        # a feature directory rather than a DB-specific one).
        auth_db_extra_files = {
            "tldw_Server_API/tests/Media_DB/test_media_clone_snapshot_repository.py",
            "tldw_Server_API/tests/Workspaces/test_workspaces_api.py",
            "tldw_Server_API/tests/Workspaces/test_assistant_startup_projection.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_assistant_creation.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_assistant_defaults_api.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_assistant_provenance.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_assistant_startup.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_chat_startup_api.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_chat_startup_transport.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_artifact_validation.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_clone_target_lifecycle.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_clone_target_lifecycle_postgres.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_context_api.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_job_status.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_note_edits.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_migration_creation.py",
            "tldw_Server_API/tests/Workspaces/test_research_quick_note_links.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_research_runs.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_source_preview.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_source_saved_views_api.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_study_outputs.py",
            "tldw_Server_API/tests/Workspaces/test_scratch_diff_pty_worktree_horizon3.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_instructions_and_rls_horizon3.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_tool_preview.py",
            "tldw_Server_API/tests/Workspaces/test_workspace_upsert_owner_boundary.py",
        }
        auth_db_files = {
            str(path)
            for dirname in auth_db_dirs
            for path in Path("tldw_Server_API/tests", dirname).glob("**/test*.py")
        } | auth_db_extra_files
        covered_auth_db_files: dict[str, str] = {}
        for shard_name in auth_db_shards:
            for pattern in shard_path_sets[shard_name]:
                assert (
                    any(
                        pattern == root.rstrip("/") or pattern.startswith(root)
                        for root in auth_db_roots
                    )
                    or pattern in auth_db_extra_files
                )
                if Path(pattern).is_dir():
                    prefix = f"{pattern.rstrip('/')}/"
                    matches = {
                        filename
                        for filename in auth_db_files
                        if filename.startswith(prefix)
                    }
                else:
                    matches = {
                        filename
                        for filename in auth_db_files
                        if fnmatch.fnmatch(filename, pattern)
                    }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_auth_db_files, (
                        f"{filename} matched both "
                        f"{covered_auth_db_files[filename]} and {shard_name}"
                    )
                    covered_auth_db_files[filename] = shard_name

        assert set(covered_auth_db_files) == auth_db_files

        chunking_shards = {
            "ai-chunking-code-json-xml",
            "ai-chunking-core",
            "ai-chunking-semantic-security",
            "ai-chunking-templates",
            "ai-chunking-templates-api",
            "ai-chunking-templates-integration",
        }
        chunking_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Chunking").glob("**/test*.py")
        }
        chunking_test_nodeids_by_file = {
            filename: _python_test_node_ids(filename)
            for filename in chunking_files
        }
        covered_chunking_files: dict[str, str] = {}
        covered_chunking_nodeids_by_file: dict[str, set[str]] = {}
        for shard_name in chunking_shards:
            for pattern in shard_path_sets[shard_name]:
                file_pattern = pattern.split("::", 1)[0]
                assert pattern.startswith("tldw_Server_API/tests/Chunking/")
                matches = {
                    filename
                    for filename in chunking_files
                    if fnmatch.fnmatch(filename, file_pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                if "::" in pattern:
                    assert len(matches) == 1, (
                        f"{shard_name} node id must target one file: {pattern}"
                    )
                    node_id = pattern.split("::", 1)[1]
                    filename = next(iter(matches))
                    matched_nodeids = {
                        known_nodeid
                        for known_nodeid in chunking_test_nodeids_by_file[filename]
                        if known_nodeid == node_id or known_nodeid.startswith(f"{node_id}::")
                    }
                    assert matched_nodeids, (
                        f"{shard_name} references missing chunking test node id: {pattern}"
                    )
                    already_covered = (
                        covered_chunking_nodeids_by_file.setdefault(filename, set())
                        & matched_nodeids
                    )
                    assert not already_covered, (
                        f"{filename} node ids matched multiple chunking shards: "
                        f"{sorted(already_covered)}"
                    )
                    covered_chunking_nodeids_by_file[filename].update(matched_nodeids)
                for filename in matches:
                    if "::" not in pattern:
                        assert filename not in covered_chunking_files, (
                            f"{filename} matched both "
                            f"{covered_chunking_files[filename]} and {shard_name}"
                        )
                    covered_chunking_files.setdefault(filename, shard_name)

        assert set(covered_chunking_files) == chunking_files
        for filename, covered_nodeids in covered_chunking_nodeids_by_file.items():
            assert covered_nodeids == chunking_test_nodeids_by_file[filename], (
                f"{filename} chunking node-id shard coverage mismatch"
            )

        embedding_shards = {
            "ai-embeddings-async",
            "ai-embeddings-backpressure",
            "ai-embeddings-chromadb-core",
            "ai-embeddings-core",
            "ai-embeddings-dlq-config",
            "ai-embeddings-hyde-ledger",
            "ai-embeddings-jobs-runtime",
            "ai-embeddings-media-validation",
            "ai-embeddings-observability",
            "ai-embeddings-policy",
            "ai-embeddings-v5-core",
            "ai-embeddings-v5-integration",
        }
        embedding_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Embeddings").glob("test*.py")
        }
        covered_embedding_files: dict[str, str] = {}
        for shard_name in embedding_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/Embeddings/")
                matches = {
                    filename
                    for filename in embedding_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_embedding_files, (
                        f"{filename} matched both "
                        f"{covered_embedding_files[filename]} and {shard_name}"
                    )
                    covered_embedding_files[filename] = shard_name

        assert set(covered_embedding_files) == embedding_files

        vector_store_shards = {
            "vector-stores-api",
            "vector-stores-integration",
            "vector-stores-unit",
        }
        vector_store_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/VectorStores").glob("**/test*.py")
        }
        covered_vector_store_files: dict[str, str] = {}
        for shard_name in vector_store_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/VectorStores/")
                if Path(pattern).is_dir():
                    prefix = f"{pattern.rstrip('/')}/"
                    matches = {
                        filename
                        for filename in vector_store_files
                        if filename.startswith(prefix)
                    }
                else:
                    matches = {
                        filename
                        for filename in vector_store_files
                        if fnmatch.fnmatch(filename, pattern)
                    }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_vector_store_files, (
                        f"{filename} matched both "
                        f"{covered_vector_store_files[filename]} and {shard_name}"
                    )
                    covered_vector_store_files[filename] = shard_name

        assert set(covered_vector_store_files) == vector_store_files

        rag_new_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/RAG_NEW").glob("**/test*.py")
        }
        covered_rag_new_files: dict[str, str] = {}
        for shard_name in rag_new_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/RAG_NEW/")
                matches = {
                    filename
                    for filename in rag_new_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_rag_new_files, (
                        f"{filename} matched both "
                        f"{covered_rag_new_files[filename]} and {shard_name}"
                    )
                    covered_rag_new_files[filename] = shard_name

        assert set(covered_rag_new_files) == rag_new_files

        platform_dirs = (
            "Infrastructure",
            "MCP",
            "MCP_unified",
            "Metrics",
            "Monitoring",
            "Resource_Governance",
            "Services",
            "sandbox",
        )
        platform_roots = {
            f"tldw_Server_API/tests/{dirname}/"
            for dirname in platform_dirs
        }
        platform_files = {
            str(path)
            for dirname in platform_dirs
            for path in Path("tldw_Server_API/tests", dirname).glob("**/test*.py")
        }
        covered_platform_files: dict[str, str] = {}
        for shard_name in platform_shards:
            for pattern in shard_path_sets[shard_name]:
                assert any(
                    pattern == root.rstrip("/") or pattern.startswith(root)
                    for root in platform_roots
                )
                if Path(pattern).is_dir():
                    prefix = f"{pattern.rstrip('/')}/"
                    matches = {
                        filename
                        for filename in platform_files
                        if filename.startswith(prefix)
                    }
                else:
                    matches = {
                        filename
                        for filename in platform_files
                        if fnmatch.fnmatch(filename, pattern)
                    }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_platform_files, (
                        f"{filename} matched both "
                        f"{covered_platform_files[filename]} and {shard_name}"
                    )
                    covered_platform_files[filename] = shard_name

        assert set(covered_platform_files) == platform_files

        legacy_character_shards = {
            "chat-character-legacy-core",
            "chat-character-legacy-files",
            "chat-character-legacy-worldbook",
        }
        visual_identity_character_file = (
            "tldw_Server_API/tests/Character_Chat/test_visual_identity_expression_metadata.py"
        )
        assert shard_path_sets["visual-identities"] == {
            visual_identity_character_file,
            "tldw_Server_API/tests/Visual_Identities",
        }
        # test_character_rate_limiter_429.py lives outside Character_Chat but
        # is bundled with the legacy character rate-limit tests it mirrors.
        legacy_character_extra_files = {
            "tldw_Server_API/tests/RateLimiting/test_character_rate_limiter_429.py",
        }
        legacy_character_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Character_Chat").glob("**/test*.py")
        } | legacy_character_extra_files
        covered_legacy_character_files: dict[str, str] = {}
        for shard_name in legacy_character_shards | {"visual-identities"}:
            for pattern in shard_path_sets[shard_name]:
                if shard_name == "visual-identities" and pattern != visual_identity_character_file:
                    continue
                assert (
                    pattern.startswith("tldw_Server_API/tests/Character_Chat/")
                    or pattern in legacy_character_extra_files
                )
                matches = {
                    filename
                    for filename in legacy_character_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_legacy_character_files, (
                        f"{filename} matched both "
                        f"{covered_legacy_character_files[filename]} and {shard_name}"
                    )
                    covered_legacy_character_files[filename] = shard_name

        assert set(covered_legacy_character_files) == legacy_character_files

        character_db_shards = {
            "chat-character-db-core",
            "chat-character-db-api",
        }
        character_db_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Characters").glob("test*.py")
        }
        covered_character_db_files: dict[str, str] = {}
        for shard_name in character_db_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/Characters/")
                matches = {
                    filename
                    for filename in character_db_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_character_db_files, (
                        f"{filename} matched both "
                        f"{covered_character_db_files[filename]} and {shard_name}"
                    )
                    covered_character_db_files[filename] = shard_name

        assert set(covered_character_db_files) == character_db_files

        new_character_integration_shards = {
            "chat-character-integration-api",
            "chat-character-integration-chat",
            "chat-character-integration-context",
        }
        new_character_integration_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Character_Chat_NEW/integration").glob("test*.py")
        }
        covered_new_character_integration_files: dict[str, str] = {}
        for shard_name in new_character_integration_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/Character_Chat_NEW/integration/")
                matches = {
                    filename
                    for filename in new_character_integration_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_new_character_integration_files, (
                        f"{filename} matched both "
                        f"{covered_new_character_integration_files[filename]} and {shard_name}"
                    )
                    covered_new_character_integration_files[filename] = shard_name

        assert set(covered_new_character_integration_files) == new_character_integration_files

        claims_shards = {
            "product-claims-core",
            "product-claims-engine",
            "product-claims-monitoring",
            "product-claims-service",
        }
        claims_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Claims").glob("**/test*.py")
        }
        covered_claims_files: dict[str, str] = {}
        for shard_name in claims_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/Claims/")
                matches = {
                    filename
                    for filename in claims_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_claims_files, (
                        f"{filename} matched both "
                        f"{covered_claims_files[filename]} and {shard_name}"
                    )
                    covered_claims_files[filename] = shard_name

        assert set(covered_claims_files) == claims_files

        evaluation_shards = {
            "product-evaluations-abtest",
            "product-evaluations-core",
            "product-evaluations-integration",
            "product-evaluations-rag-runs",
            "product-evaluations-recipes-persona",
            "product-evaluations-unit",
        }
        evaluation_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Evaluations").glob("**/test*.py")
        }
        covered_evaluation_files: dict[str, str] = {}
        for shard_name in evaluation_shards:
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/Evaluations/")
                matches = {
                    filename
                    for filename in evaluation_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_evaluation_files, (
                        f"{filename} matched both "
                        f"{covered_evaluation_files[filename]} and {shard_name}"
                    )
                    covered_evaluation_files[filename] = shard_name

        assert set(covered_evaluation_files) == evaluation_files

        flashcard_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Flashcards").glob("test*.py")
        }
        covered_flashcard_files = {
            filename
            for pattern in shard_path_sets["product-flashcards"]
            for filename in flashcard_files
            if fnmatch.fnmatch(filename, pattern)
        }

        assert covered_flashcard_files == flashcard_files

        workflow_files = {
            str(path)
            for path in Path("tldw_Server_API/tests/Workflows").glob("**/test*.py")
        }
        covered_workflow_files: dict[str, str] = {}
        for shard_name in workflow_shards:
            assert "tldw_Server_API/tests/Workflows" not in shard_path_sets[shard_name]
            for pattern in shard_path_sets[shard_name]:
                assert pattern.startswith("tldw_Server_API/tests/Workflows/")
                matches = {
                    filename
                    for filename in workflow_files
                    if fnmatch.fnmatch(filename, pattern)
                }
                assert matches, f"{shard_name} pattern matched no files: {pattern}"
                for filename in matches:
                    assert filename not in covered_workflow_files, (
                        f"{filename} matched both "
                        f"{covered_workflow_files[filename]} and {shard_name}"
                    )
                    covered_workflow_files[filename] = shard_name

        assert set(covered_workflow_files) == workflow_files


def test_db_management_partitions_cover_each_file_once() -> None:
    """Bound the slow database shard without dropping or duplicating any test file."""
    workflow = _load(".github/workflows/ci.yml")
    root = Path("tldw_Server_API/tests/DB_Management")
    files = {path.as_posix() for path in root.glob("test_[a-z]*.py")}
    patterns = {
        "db-management-a-c": (
            "test_[a-b]*.py",
            "test_character_*.py",
            "test_chat_*.py",
            "test_claims_*.py",
            "test_claim_cluster_rebuild_*.py",
            "test_con*.py",
            "test_core_*.py",
        ),
        "db-management-d-l": ("test_[d-l]*.py",),
        "db-management-m": ("test_m*.py",),
        "db-management-n-assets-notes": ("test_native_[a-c]*.py", "test_note*.py"),
        "db-management-n-forks-retention": ("test_native_[d-z]*.py",),
        "db-management-o-r": ("test_[o-r]*.py",),
        "db-management-s-z": ("test_[s-z]*.py",),
    }
    jobs = (
        "full-suite-linux-312-shards",
        "full-suite-linux-313-shards",
        "full-suite-macos-312-shards",
        "full-suite-windows-312-shards",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    )
    for job in jobs:
        shards = {
            shard["name"]: set(str(shard["paths"]).split())
            for shard in workflow["jobs"][job]["strategy"]["matrix"]["shard"]
        }
        assert "db-management-a-l" not in shards
        assert "db-management-m-r" not in shards
        assert "db-management-n" not in shards
        assert (root / "test_chacha_*.py").as_posix() in shards["chacha-core-stores"]
        covered: list[str] = [
            filename for filename in files
            if any(fnmatch.fnmatch(filename, pattern) for pattern in shards["chacha-core-stores"])
        ]
        for name, globs in patterns.items():
            expected = {(root / pattern).as_posix() for pattern in globs}
            assert shards[name] == expected
            covered.extend(
                filename for filename in files
                if any(fnmatch.fnmatch(filename, pattern) for pattern in expected)
            )
        assert not any(
            "DB_Management/test_" in path for path in shards["db-privileges"]
        )
        assert len(covered) == len(set(covered))
        assert set(covered) == files



def test_writing_partitions_isolate_app_setup_and_preserve_every_module() -> None:
    """Keep repeated real-app setup within independent existing shard budgets."""
    from Helper_Scripts.ci.check_shard_coverage import is_covered

    workflow = _load(".github/workflows/ci.yml")
    root = Path("tldw_Server_API/tests/Writing")
    files = {path.as_posix() for path in root.glob("test*.py")}
    groups = {
        "writing-manuscript-api": {
            (root / "test_manuscript_endpoint_integration.py").as_posix(),
            (root / "test_manuscript_phase2_integration.py").as_posix(),
        },
        "writing-annotations-api": {
            (root / "test_manuscript_annotations_api.py").as_posix(),
        },
        "writing-session-analysis-api": {
            (root / "test_writing_endpoint_integration.py").as_posix(),
            (root / "test_manuscript_analysis_integration.py").as_posix(),
        },
    }
    groups["writing-db-services"] = files - set().union(*groups.values())
    for job in ("full-suite-linux-312-shards", "full-suite-linux-313-shards"):
        shards = workflow["jobs"][job]["strategy"]["matrix"]["shard"]
        assert all(shard["name"] != "gap-verified-10" for shard in shards)  # nosec B101 -- Old combined budget is retired.
        owners: dict[str, list[str]] = {path: [] for path in files}
        for shard in shards:
            paths = str(shard["paths"]).split()
            if shard["name"] in groups:
                assert set(paths) == groups[shard["name"]], (job, shard)  # nosec B101 -- Exact complete workload.
            for pattern in paths:
                for path in files:
                    if is_covered(path, [pattern]):
                        owners[path].append(shard["name"])
        assert files and all(len(names) == 1 for names in owners.values()), (  # nosec B101 -- No test loss or duplication.
            job,
            {path: names for path, names in owners.items() if len(names) != 1},
        )
        assert {names[0] for names in owners.values()} == set(groups), (  # nosec B101 -- Distinct app/DB budgets.
            job,
            owners,
        )

def test_auth_integration_separates_expensive_suites_and_preserves_every_file() -> None:
    """Keep expensive auth families and VN independent under existing job budgets."""
    workflow = _load(".github/workflows/ci.yml")
    root = Path("tldw_Server_API/tests/AuthNZ/integration")
    files = {path.as_posix() for path in root.glob("test_[b-z]*.py")}
    single_user = {path.as_posix() for path in root.glob("test_si*.py")}
    s_z = {path.as_posix() for path in root.glob("test_[s-z]*.py")} - single_user
    partitions = {
        "auth-integration-single-user": single_user,
        "auth-integration-s-z": s_z,
    }
    expensive = (
        "test_evaluations_cookie_session.py",
        "test_postgres_runtime_schema.py",
        "test_prompt_studio_cookie_session.py",
        "test_single_user_cookie_session.py",
    )
    jobs = (
        "full-suite-linux-312-shards",
        "full-suite-linux-313-shards",
        "full-suite-macos-312-shards",
        "full-suite-windows-312-shards",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    )
    for job in jobs:
        shards = workflow["jobs"][job]["strategy"]["matrix"]["shard"]
        owners: dict[str, list[str]] = {filename: [] for filename in files}
        for shard in shards:
            for pattern in str(shard["paths"]).split():
                for filename in files:
                    if fnmatch.fnmatch(filename, pattern):
                        owners[filename].append(shard["name"])
        assert files and all(
            len(names) == 1 for names in owners.values()
        ), (  # nosec B101 -- Preserve all original test paths exactly once.
            job,
            {path: names for path, names in owners.items() if len(names) != 1},
        )
        assigned_shards = {names[0] for names in owners.values()}
        for shard in shards:
            if shard["name"] in assigned_shards:
                for pattern in str(shard["paths"]).split():
                    assert any(
                        fnmatch.fnmatch(filename, pattern) for filename in files
                    ), (  # nosec B101 -- Unmatched shell globs would fail pytest collection.
                        job,
                        pattern,
                    )
        assignments = {
            owners[(root / filename).as_posix()][0] for filename in expensive
        }
        assert len(assignments) == len(expensive), (
            job,
            assignments,
        )  # nosec B101 -- Independent real-app/database workloads need separate job budgets.
        for shard, expected in partitions.items():
            assert {path for path, names in owners.items() if names == [shard]} == expected, (job, shard)


def test_auth_core_unit_partitions_cover_each_file_once() -> None:
    workflow = _load(".github/workflows/ci.yml")
    root = Path("tldw_Server_API/tests/AuthNZ/unit")
    files = {str(path) for path in root.glob("test_[a-l]*.py")}
    patterns = {
        "auth-core-unit-admin-api": ("test_admin*.py", "test_alerting.py", "test_api*.py"),
        "auth-core-unit-auth": ("test_auth_*.py",),
        "auth-core-unit-authnz": ("test_authnz_*.py",),
        "auth-core-unit-b-d": ("test_[b-d]*.py",),
        "auth-core-unit-e-l": ("test_[e-l]*.py",),
    }
    jobs = (
        "full-suite-linux-312-shards",
        "full-suite-linux-313-shards",
        "full-suite-macos-312-shards",
        "full-suite-windows-312-shards",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    )
    for job in jobs:
        shards = {
            shard["name"]: set(str(shard["paths"]).split())
            for shard in workflow["jobs"][job]["strategy"]["matrix"]["shard"]
        }
        assert "auth-core-unit-a-l" not in shards
        covered: list[str] = []
        for name, globs in patterns.items():
            expected = {str(root / pattern) for pattern in globs}
            assert shards[name] == expected
            covered.extend(
                filename for filename in files
                if any(fnmatch.fnmatch(filename, pattern) for pattern in expected)
            )
        assert len(covered) == len(set(covered))
        assert set(covered) == files


def test_legacy_free_media_checks_run_on_dedicated_shard() -> None:
    workflow = _load(".github/workflows/ci.yml")
    legacy_free_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == "Run legacy-free media checks"
    ]

    assert len(legacy_free_steps) == 6
    for step in legacy_free_steps:
        assert step.get("if") == "startsWith(matrix.shard.name, 'media-legacy-free')"
        assert "TLDW_DISABLE_LEGACY_MEDIA=1" in step["run"]
        assert "$TEST_PATHS" in step["run"]
        assert 'mkdir -p "$RESULTS_DIR"' in step["run"]


def test_regular_full_suite_steps_skip_dedicated_media_legacy_free_shard() -> None:
    workflow = _load(".github/workflows/ci.yml")
    regular_shard_steps = [
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name")
        in {
            "Run shard tests",
            "Run OS shard tests",
            "Run release OS shard tests",
        }
    ]

    assert len(regular_shard_steps) == 6
    for step in regular_shard_steps:
        assert step.get("if") == "${{ !startsWith(matrix.shard.name, 'media-legacy-free') }}"


def test_full_suite_shards_fail_a_hung_test_instead_of_the_shard() -> None:
    """Each shard loads pytest-timeout so one hung test fails alone.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 means pyproject's timeout settings never
    load unless the plugin is named. Without it a single hang burned the whole
    60-minute shard job (nine shards in one run). ``signal`` fails just the test;
    Windows has no SIGALRM, so the mixed-OS release job picks ``thread`` there.
    """
    jobs = _load(".github/workflows/ci.yml")["jobs"]
    for job_name in (
        "full-suite-linux-312-shards",
        "full-suite-linux-313-shards",
        "full-suite-macos-312-shards",
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    ):
        scripts = [step.get("run", "") for step in jobs[job_name]["steps"] if "$TEST_PATHS" in step.get("run", "")]
        assert scripts, job_name
        for script in scripts:
            assert "-p pytest_timeout" in script, job_name
            assert "timeout_method=" in script, job_name


def test_critical_e2e_installs_the_backend_playwright_browser(tmp_path) -> None:
    """Execute the install step: both runtimes need their own Chromium revision."""
    import os
    import shutil
    import subprocess  # nosec B404 - execute checked-in workflow steps in a temporary test directory

    workflow = _load(".github/workflows/frontend-e2e-tiers.yml")
    steps = workflow["jobs"]["critical"]["steps"]
    browser_step = _get_step(steps, "Install Playwright browsers")
    calls = tmp_path / "calls.txt"
    for tool in ("python", "bunx"):
        executable = tmp_path / tool
        executable.write_text('#!/bin/sh\nprintf "%s|%s\\n" "${0##*/}" "$*" >> "$CALL_LOG"\n')
        executable.chmod(0o700)
    bash = shutil.which("bash")
    assert bash is not None, "Workflow shell bash is required"
    result = subprocess.run(  # nosec B603 - trusted repository YAML, isolated cwd and stubbed installers
        [bash, "-e", "-c", browser_step["run"]],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "CALL_LOG": str(calls)},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    commands = calls.read_text().splitlines()
    assert "python|-m playwright install --with-deps chromium" in commands
    assert "bunx|playwright install --with-deps chromium" in commands
    assert steps.index(browser_step) < steps.index(_get_step(steps, "Run critical E2E tests"))


def test_critical_e2e_budget_preserves_other_policies_and_still_enforces_limits(tmp_path) -> None:
    """Parallel browser journeys share one principal; their fixture budget stays finite."""
    import asyncio
    import os
    import shutil
    import subprocess  # nosec B404 - execute checked-in workflow steps in a temporary test directory
    import sys

    from tldw_Server_API.app.core.Resource_Governance import MemoryResourceGovernor, RGRequest

    workflow = _load(".github/workflows/frontend-e2e-tiers.yml")["jobs"]["critical"]
    step = _get_step(workflow["steps"], "Configure shared browser-test request budget")
    source_path = Path("tldw_Server_API/Config_Files/resource_governor_policies.yaml")
    source = _load(str(source_path))
    copied = tmp_path / source_path
    copied.parent.mkdir(parents=True)
    copied.write_text(source_path.read_text())
    output = tmp_path / workflow["env"]["RG_POLICY_PATH"]
    bash = shutil.which("bash")
    assert bash is not None, "Workflow shell bash is required"
    subprocess.run(  # nosec B603 - trusted repository YAML writes only a temporary policy fixture
        [bash, "-e", "-c", step["run"]], cwd=tmp_path,
        # The step calls `python`, which a runner provides; a local run may only have python3.
        env={**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",
             "RG_POLICY_PATH": str(output)}, check=True,
        capture_output=True, text=True,
    )
    configured = _load(str(output))

    async def allowed_count(policies: dict, count: int) -> int:
        governor = MemoryResourceGovernor(policies=policies, time_source=lambda: 0.0)
        request = RGRequest(entity="user:1", categories={"requests": {"units": 1}}, tags={"policy_id": "character_chat.default"})
        allowed = 0
        for number in range(count):
            decision, _ = await governor.reserve(request, op_id=str(number))
            allowed += int(decision.allowed)
        return allowed

    assert asyncio.run(allowed_count(source["policies"], 601)) == 600
    assert asyncio.run(allowed_count(configured["policies"], 1201)) == 1200
    configured["policies"]["character_chat.default"]["requests"]["rpm"] = 300
    assert configured == source
    assert workflow["steps"].index(step) < workflow["steps"].index(_get_step(workflow["steps"], "Start backend server"))


def test_required_backend_jobs_override_skipped_ancestor_status() -> None:
    """An intentional admission skip must not suppress successful downstream gates."""
    targets = {
        ".github/workflows/ci.yml": (
            "full-suite-linux-312-shards",
            "full-suite-linux-313-shards", "full-suite-macos-312-shards",
            "full-suite-windows-312-shards", "full-suite-os-313-release-shards",
            "full-suite-windows-313-release-shards",
            "character-chat-rate-limits",
        ),
        ".github/workflows/jobs-suite.yml": ("jobs-postgres",),
    }
    for path, names in targets.items():
        jobs = _load(path)["jobs"]
        for name in names:
            job = jobs[name]
            condition = " ".join(str(job.get("if", "")).split())
            assert "!cancelled()" in condition, (path, name)
            dependencies = job["needs"]
            if isinstance(dependencies, str):
                dependencies = [dependencies]
            for dependency in dependencies:
                assert any(
                    f"{reference}.result == 'success'" in condition
                    for reference in (f"needs['{dependency}']", f"needs.{dependency}")
                ), (path, name, dependency)


def test_jobs_postgres_hands_recorded_coverage_to_bounded_report_job() -> None:
    """The job deadline covers tests and handoff, and neither job hides a failed test."""
    jobs = _load(".github/workflows/jobs-suite.yml")["jobs"]
    tests = jobs["jobs-postgres"]
    report = jobs["jobs-postgres-coverage"]
    assert tests["timeout-minutes"] == 60
    assert 0 < report["timeout-minutes"] <= 10
    assert report["needs"] == "jobs-postgres"
    assert "services" not in report
    run = _get_step(tests["steps"], "Run Jobs tests (PostgreSQL only)")
    assert run["id"] == "postgres-tests"
    assert ' -m "pg_jobs"' in run["run"]
    assert "--cov=tldw_Server_API --cov-report=" in run["run"]
    assert not any("cov.xml_report(" in step.get("run", "") for step in tests["steps"])

    upload = _get_step(tests["steps"], "Upload PostgreSQL coverage data")
    assert upload["if"] == (
        "${{ !cancelled() && (steps.postgres-tests.outcome == 'success' || "
        "steps.postgres-tests.outcome == 'failure') }}"
    )
    assert upload["with"] == {
        "name": "jobs-postgres-coverage-data-${{ github.run_attempt }}",
        "path": ".coverage",
        "include-hidden-files": True,
        "if-no-files-found": "error",
        "retention-days": 1,
    }
    download = _get_step(report["steps"], "Download PostgreSQL coverage data")
    assert download["with"]["name"] == upload["with"]["name"]
    assert download["with"]["path"] == "."
    assert _get_step(tests["steps"], "Checkout")["with"] == _get_step(report["steps"], "Checkout")["with"]
    assert tests["outputs"] == {
        "tests_outcome": "${{ steps.postgres-tests.outcome }}",
        "coverage_version": "${{ steps.postgres-coverage-runtime.outputs.version }}",
    }
    reporter = _get_step(report["steps"], "Install matching coverage.py")
    assert reporter["env"]["COVERAGE_VERSION"] == "${{ needs.jobs-postgres.outputs.coverage_version }}"
    assert '"coverage==$COVERAGE_VERSION"' in reporter["run"]
    assert _get_step(report["steps"], "Upload coverage (Postgres)")["with"] == {
        "name": "jobs-postgres-coverage", "path": "coverage.xml",
    }
    assert _get_step(tests["steps"], "Upload test results (Postgres)")["with"] == {
        "name": "jobs-postgres-results", "path": "test-results-jobs-postgres.xml",
    }


@pytest.mark.parametrize("same_checkout", [True, False], ids=["same-checkout", "foreign-checkout"])
def test_jobs_postgres_exports_recorded_coverage(
    tmp_path: Path, monkeypatch, capsys, same_checkout: bool,
) -> None:
    """Export the measured lines and the missing line in both existing report formats."""
    import runpy

    from coverage import CoverageData
    from defusedxml import ElementTree

    steps = _load(".github/workflows/jobs-suite.yml")["jobs"]["jobs-postgres-coverage"]["steps"]
    report = _get_step(steps, "Generate PostgreSQL coverage reports")
    source = tmp_path / "tldw_Server_API"
    source.mkdir()
    module = (source if same_checkout else tmp_path / "foreign-checkout") / "measured.py"
    module.parent.mkdir(exist_ok=True)
    module.write_text("present = True\nif not present:\n    missing = True\n", encoding="utf-8")
    artifact = tmp_path / "artifact" / ".coverage"
    artifact.parent.mkdir()
    data = CoverageData(basename=str(artifact))
    data.add_lines({str(module): {1, 2}})
    data.write()
    data_path = tmp_path / ".coverage"
    artifact.replace(data_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COVERAGE_FILE", str(data_path))
    script = tmp_path / "report.py"
    script.write_text(report["run"].split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0], encoding="utf-8")

    if not same_checkout:
        with pytest.raises(SystemExit, match="does not match this checkout"):
            runpy.run_path(str(script))
        assert not (tmp_path / "coverage.xml").exists()
        return

    runpy.run_path(str(script))

    lines = ElementTree.parse(tmp_path / "coverage.xml").findall(".//class/lines/line")
    assert [(line.attrib["number"], line.attrib["hits"]) for line in lines] == [
        ("1", "1"), ("2", "1"), ("3", "0")
    ]
    total = next(row.split() for row in capsys.readouterr().out.splitlines() if row.startswith("TOTAL"))
    assert total == ["TOTAL", "3", "1", "67%"]


def test_selected_full_suite_summaries_reject_unexecuted_shards(tmp_path: Path) -> None:
    """Execute the real summary shell with successful, skipped and failed results."""
    import shutil
    import subprocess  # nosec B404 - run checked-in summary commands in an isolated directory

    bash = shutil.which("bash")
    assert bash is not None
    jobs = _load(".github/workflows/ci.yml")["jobs"]
    for name, job in jobs.items():
        if not name.startswith("full-suite-") or not name.endswith("-summary"):
            continue
        shard = job["needs"][0]
        script = job["steps"][0]["run"]
        placeholder = "${{ needs['" + shard + "'].result }}"
        assert placeholder in script
        for result in ("success", "skipped", "failure", "cancelled"):
            process = subprocess.run(  # nosec B603 - trusted workflow shell with fixed result values
                [bash, "-c", script.replace(placeholder, result)],
                cwd=tmp_path, capture_output=True, text=True, timeout=5, check=False,
            )
            assert (process.returncode == 0) is (result == "success"), (name, result, process.stdout)


_UX_REGRESSION_WORKFLOW = ".github/workflows/frontend-e2e-tiers.yml"
_UX_REGRESSION_MERGE_SHA = "a" * 40


def _ux_regression_scope_step() -> dict:
    return _get_step(
        _load(_UX_REGRESSION_WORKFLOW)["jobs"]["ux-regression"]["steps"],
        "Detect notes/chat UX changes",
    )


def _run_ux_regression_scope(
    tmp_path: Path,
    *,
    event_name: str,
    changed_files: tuple[str, ...] = (),
    diff_fails: bool = False,
) -> tuple[str, list[str], str]:
    """Execute the ux-regression scope step with git stubbed.

    Returns the step's ``run`` output, the git invocations and the step stdout.
    """
    import os
    import shutil
    import subprocess  # nosec B404 - execute a checked-in workflow step against a stubbed git

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = bin_dir / "git"
    git.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$*" >> "$GIT_CALLS"\n'
        'case "$1" in\n'
        "  fetch) exit 0 ;;\n"
        '  diff) [ "$DIFF_FAILS" = 1 ] && exit 128; cat "$CHANGED_FIXTURE" ;;\n'
        "esac\n"
    )
    git.chmod(0o700)
    fixture = tmp_path / "changed.txt"
    fixture.write_text("".join(f"{name}\n" for name in changed_files))
    calls = tmp_path / "git-calls.txt"
    calls.touch()
    output = tmp_path / "github-output"
    bash = shutil.which("bash")
    assert bash is not None, "Workflow shell bash is required"
    result = subprocess.run(  # nosec B603 - trusted repository YAML with a stubbed git on PATH
        [bash, "-e", "-c", _ux_regression_scope_step()["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "EVENT_NAME": event_name,
            "MERGE_SHA": _UX_REGRESSION_MERGE_SHA if event_name == "pull_request" else "",
            "ADMITTED_BASE_SHA": "b" * 40 if event_name == "workflow_run" else "",
            "ADMITTED_HEAD_SHA": "c" * 40 if event_name == "workflow_run" else "",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "GIT_CALLS": str(calls),
            "CHANGED_FIXTURE": str(fixture),
            "DIFF_FAILS": "1" if diff_fails else "0",
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = output.read_text().splitlines()
    assert len(lines) == 1 and lines[0].startswith("run="), lines
    return lines[0].removeprefix("run="), calls.read_text().splitlines(), result.stdout


def test_ux_regression_scope_step_reads_only_event_scoped_shas() -> None:
    """The merge commit is read only on pull_request; no workflow_run path remains (TASK-15788)."""
    step = _ux_regression_scope_step()
    assert step["id"] == "scope"
    assert step["shell"] == "bash"
    assert step["env"] == {
        "EVENT_NAME": "${{ github.event_name }}",
        "MERGE_SHA": "${{ github.event_name == 'pull_request' && github.sha || '' }}",
    }


def test_ux_regression_runs_only_when_notes_or_chat_paths_change(tmp_path: Path) -> None:
    """Execute the scope step: relevant paths at any depth run it, near misses skip it."""
    cases = {
        "unrelated": ((
            "README.md",
            "apps/packages/ui/src/components/Option/Settings/GeneralSettings.tsx",
            "apps/packages/ui/src/components/NotesDock.tsx",
            "apps/packages/ui/src/entries/options/main.tsx",
            "apps/packages/ui/src/routes/option-settings.tsx",
            "apps/extension-docs/README.md",
            "tldw_Server_API/app/api/v1/endpoints/media.py",
            "tldw_Server_API/app/api/v1/endpoints/media/notes.py",
            ".github/workflows/frontend-required.yml",
        ), "false"),
        "empty diff": ((), "false"),
        "notes component": (("apps/packages/ui/src/components/Notes/NotesListPanel.tsx",), "true"),
        "nested common": (("apps/packages/ui/src/components/Common/NotesDock/NotesDockPanel.tsx",), "true"),
        "playground": (("apps/packages/ui/src/components/Option/Playground/PlaygroundForm.tsx",), "true"),
        "side-panel chat route": (("apps/packages/ui/src/routes/sidepanel-chat.tsx",), "true"),
        "side-panel entry": (("apps/packages/ui/src/entries/sidepanel/main.tsx",), "true"),
        "extension background": (("apps/packages/ui/src/entries/background.ts",), "true"),
        "nested extension": (("apps/extension/entrypoints/sidepanel/main.tsx",), "true"),
        "extension build config": (("apps/extension/wxt.config.ts",), "true"),
        "chat messages endpoint": (("tldw_Server_API/app/api/v1/endpoints/character_messages.py",), "true"),
        "shared service": (("apps/packages/ui/src/services/tldw/TldwApiClient.ts",), "true"),
        "harness spec": (("apps/tldw-frontend/e2e/ux-regression/notes-p0.spec.ts",), "true"),
        "live-tier runner": (("apps/tldw-frontend/scripts/live-tier-uat/run.mjs",), "true"),
        "notes endpoint": (("tldw_Server_API/app/api/v1/endpoints/notes_graph.py",), "true"),
        "chat endpoint": (("tldw_Server_API/app/api/v1/endpoints/chat.py",), "true"),
        "character chat endpoint": (("tldw_Server_API/app/api/v1/endpoints/character_chat_sessions.py",), "true"),
        "nested db management": (("tldw_Server_API/app/core/DB_Management/media_db/api.py",), "true"),
        "this job": ((".github/workflows/frontend-e2e-tiers.yml",), "true"),
    }
    for index, (case, (changed_files, expected)) in enumerate(cases.items()):
        case_dir = tmp_path / str(index)
        case_dir.mkdir()
        run, _, stdout = _run_ux_regression_scope(
            case_dir, event_name="pull_request", changed_files=changed_files
        )
        assert run == expected, (case, stdout)


def test_ux_regression_scope_diffs_the_pull_request_change_set(tmp_path: Path) -> None:
    """A pull_request diffs the test-merge commit against its first parent, not the base tip."""
    _, calls, _ = _run_ux_regression_scope(tmp_path, event_name="pull_request")
    merge = _UX_REGRESSION_MERGE_SHA
    assert calls == [
        f"fetch --no-tags --depth=2 origin {merge}",
        f"diff --name-only {merge}^1 {merge}",
    ]


def test_ux_regression_scope_runs_when_the_diff_is_unavailable(tmp_path: Path) -> None:
    """An unknown change set must run the suite, never silently skip it."""
    run, _, stdout = _run_ux_regression_scope(
        tmp_path, event_name="pull_request", diff_fails=True
    )
    assert run == "true"
    assert "::warning" in stdout


def test_ux_regression_dispatch_runs_without_a_path_check(tmp_path: Path) -> None:
    """Manual dispatch has no pull request to diff, so it always runs."""
    run, calls, _ = _run_ux_regression_scope(tmp_path, event_name="workflow_dispatch")
    assert run == "true"
    assert calls == []


def test_ux_regression_job_is_scoped_and_keeps_evidence_within_its_deadline() -> None:
    """Every step after the scope check honours it, and a failed run uploads its evidence."""
    job = _load(_UX_REGRESSION_WORKFLOW)["jobs"]["ux-regression"]
    assert not job.get("continue-on-error", False)
    assert "services" not in job, "the live-tier runner owns its backend, mock LLM and web UI"
    steps = job["steps"]
    scope = _get_step(steps, "Detect notes/chat UX changes")
    for step in steps[steps.index(scope) + 1:]:
        assert "steps.scope.outputs.run == 'true'" in step.get("if", ""), step.get("name")
        assert not step.get("continue-on-error", False), step.get("name")
    run = _get_step(steps, "Run UX regression reproductions")
    assert run["run"] == 'bun run e2e:ux-regression -- --run-id="$RUN_ID"'
    assert run["working-directory"] == "apps/tldw-frontend"
    assert run["timeout-minutes"] < job["timeout-minutes"] - 5
    upload = _get_step(steps, "Upload UX regression artifacts")
    assert upload["if"].startswith("failure()")
    assert steps.index(run) < steps.index(upload)
    assert upload["with"]["path"].rstrip("/") == "apps/tldw-frontend/test-results"


def test_full_suite_matrices_stay_within_github_job_limit() -> None:
    """Every platform's complete shard matrix must be executable by GitHub."""
    workflow = _load(".github/workflows/ci.yml")
    for name, job in workflow["jobs"].items():
        matrix = job.get("strategy", {}).get("matrix", {})
        if "shard" not in matrix:
            continue
        size = math.prod(
            len(axis)
            for key, axis in matrix.items()
            if key not in {"include", "exclude"}
        )
        assert size <= 256, (name, size)


def test_release_python313_platforms_keep_the_same_complete_suite() -> None:
    """Splitting the OS axis preserves both release platforms and their gates."""
    jobs = _load(".github/workflows/ci.yml")["jobs"]
    release = [job for name, job in jobs.items() if name.endswith("313-release-shards")]
    assert len(release) == 2
    reference = release[0]
    platforms = []
    for job in release:
        matrix = job["strategy"]["matrix"]
        assert len(matrix["os"]) == 1
        platforms.extend(matrix["os"])
        assert matrix["shard"] == reference["strategy"]["matrix"]["shard"]
        for key in (
            "name",
            "runs-on",
            "timeout-minutes",
            "needs",
            "if",
            "env",
            "steps",
        ):
            assert job[key] == reference[key], key
    assert sorted(platforms) == ["macos-latest", "windows-latest"]
    assert sum(job["strategy"]["max-parallel"] for job in release) == 20



def test_gap5_partitions_preserve_workload_pgvector_and_admission() -> None:
    """Give the large Notes/Slides workloads separate unchanged Linux budgets."""
    from Helper_Scripts.ci.check_shard_coverage import is_covered

    workflow = _load(".github/workflows/ci.yml")
    root = Path("tldw_Server_API/tests")
    groups = {
        "gap5-notes-graph": {(root / "Notes_Graph/integration/test_semantic_*.py").as_posix()},
        "gap5-notes-graph-endpoints": {(root / "Notes_Graph/integration/test_graph_*.py").as_posix()},
        "gap5-notes-graph-links": {
            (root / "Notes_Graph/integration/test_suggestion_*.py").as_posix(),
            (root / "Notes_Graph/integration/test_wikilink_*.py").as_posix(),
        },
        "gap5-notes-graph-core": {
            (root / "Notes_Graph" / directory).as_posix()
            for directory in ("evaluation", "property", "unit")
        },
        "gap5-slides": {(root / "Slides").as_posix()},
        "gap5-agent-chat-text-wizard": {
            (root / directory).as_posix()
            for directory in ("Agent_Orchestration", "Chat_Workflows", "Text2SQL", "wizard")
        },
    }
    files = {
        path.as_posix()
        # Enumerate the original directories independently of the new globs.
        for directory in ("Notes_Graph", "Slides", "Agent_Orchestration", "Chat_Workflows", "Text2SQL", "wizard")
        for path in (root / directory).rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    }
    for job in ("full-suite-linux-312-shards", "full-suite-linux-313-shards"):
        shards = workflow["jobs"][job]["strategy"]["matrix"]["shard"]
        assert len(shards) <= 256  # nosec B101 -- Preserve GitHub matrix admission.
        assert all(shard["name"] != "gap-verified-5" for shard in shards)  # nosec B101 -- Retire the combined budget.
        owners: dict[str, list[str]] = {path: [] for path in files}
        for shard in shards:
            paths = str(shard["paths"]).split()
            if shard["name"] in groups:
                assert sorted(paths) == sorted(groups[shard["name"]]), (job, shard)  # nosec B101 -- Exact workload.
                expected = (
                    {"postgres_image": "pgvector/pgvector:pg18", "pgvector_required": "1"}
                    if job == "full-suite-linux-312-shards" else {}
                )
                assert {key: value for key, value in shard.items() if key not in {"name", "paths"}} == expected  # nosec B101 -- Original per-matrix database requirements.
            for path in files:
                if is_covered(path, paths):
                    owners[path].append(shard["name"])
        assert files and all(len(names) == 1 for names in owners.values()), (job, owners)  # nosec B101 -- No omission or duplication.
        assert {names[0] for names in owners.values()} == set(groups)  # nosec B101 -- Every partition must own tests.

SPLIT_SHARD_GROUPS = {
    # One shard per family once hit the 35 or 60 minute job limit mid-run.
    ("AuthNZ_SQLite",): ("auth-sqlite-a-b", "auth-sqlite-c-z"),
    ("Audio", "Audio_Studio", "AudioJobs", "Benchmarks", "STT", "TTS", "TTS_NEW", "VLM"): (
        "media-audio",
        "media-tts-integration",
        "media-tts-unit-adapters",
        "media-tts-unit-core",
    ),
    ("Media", "MediaIngestion_NEW"): (
        "media-legacy-free-core",
        "media-legacy-free-integration",
        "media-legacy-free-unit",
    ),
    ("Chat/integration",): ("chat-integration-a-c", "chat-integration-chat-e", "chat-integration-d-z"),
    ("Chat_NEW/integration", "Chat_NEW/property"): (
        "chat-new-integration-a-g",
        "chat-new-integration-h",
        "chat-new-integration-i-n",
        "chat-new-integration-o-z-property",
    ),
    ("Collections",): ("product-collections-a-o", "product-collections-p-z"),
    ("Notes", "Notes_NEW", "Persona", "Personalization"): (
        "product-notes-legacy",
        "product-notes-new-core",
        "product-notes-new-integration",
        "product-notes-new-integration-api",
        "product-persona",
        "product-persona-v-z",
        "product-personalization",
    ),
    ("prompt_studio",): (
        "product-prompt-studio-integration-a",
        "product-prompt-studio-integration-b-z",
        "product-prompt-studio-unit",
    ),
    ("External_Sources", "Notifications", "Tools", "WebScraping", "Web_Scraping", "integration"): (
        "integrations",
        "integrations-web-scraping",
        "integrations-web-scraping-phases",
    ),
}


@pytest.mark.parametrize("directories", SPLIT_SHARD_GROUPS, ids=lambda dirs: dirs[0])
def test_split_shards_run_every_module_once(directories: tuple[str, ...]) -> None:
    """Every split family keeps each of its modules in exactly one of its shards."""
    from Helper_Scripts.ci.check_shard_coverage import is_covered

    names = SPLIT_SHARD_GROUPS[directories]
    root = Path("tldw_Server_API/tests")
    files = {
        path.as_posix()
        for directory in directories
        for path in (root / directory).rglob("*.py")
        if path.name.startswith("test_") or path.name.endswith("_test.py")
    }
    assert files
    matrices = [
        shards
        for job in _load(".github/workflows/ci.yml")["jobs"].values()
        if isinstance(shards := job.get("strategy", {}).get("matrix", {}).get("shard"), list)
    ]
    assert len(matrices) == 6
    for shards in matrices:
        assert len(shards) <= 256
        paths = {shard["name"]: str(shard["paths"]).split() for shard in shards}
        owners = {path: [name for name in names if is_covered(path, paths[name])] for path in files}
        assert {path: found for path, found in owners.items() if len(found) != 1} == {}
        assert {found[0] for found in owners.values()} == set(names)


def test_release_python313_provisions_compose_only_for_macos_monitoring_shard() -> None:
    """The shared release steps need Compose before rendering, but never brew on Windows."""
    jobs = _load(".github/workflows/ci.yml")["jobs"]
    for job_name in (
        "full-suite-os-313-release-shards",
        "full-suite-windows-313-release-shards",
    ):
        steps = jobs[job_name]["steps"]
        install = _get_step(steps, "Install Docker Compose CLI for monitoring render contract")
        assert install["if"] == "runner.os == 'macOS' && matrix.shard.name == 'core-utils-tooling'"
        assert install["shell"] == "bash"
        assert not install.get("continue-on-error", False)
        script = install["run"]
        for command in (
            "brew install docker docker-compose",
            'mkdir -p "$HOME/.docker/cli-plugins"',
            'ln -s "$(brew --prefix)/lib/docker/cli-plugins/docker-compose" '
            '"$HOME/.docker/cli-plugins/docker-compose"',
            "docker compose version",
        ):
            assert command in script
        assert steps.index(install) < steps.index(_get_step(steps, "Run release OS shard tests"))
