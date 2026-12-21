"""Contract tests for Helper_Scripts/ci/static_lint_suite.py."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from Helper_Scripts.ci import static_lint_suite

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_REQUIRED_WF = REPO_ROOT / ".github" / "workflows" / "backend-required.yml"

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {
        "aiohttp",
        "fastapi",
        "httpx",
        "loguru",
        "pydantic",
        "sqlalchemy",
        "starlette",
    }
)


def _ast_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def test_dev_static_lint_suite_is_nonempty_unique_and_exists() -> None:
    tests = static_lint_suite.DEV_STATIC_LINT_TESTS
    assert tests
    assert len(tests) == len(set(tests))
    for rel in tests:
        assert (REPO_ROOT / rel).is_file(), f"Missing test file: {rel}"


def test_dev_and_pending_lists_are_disjoint_and_unique() -> None:
    dev_set = set(static_lint_suite.DEV_STATIC_LINT_TESTS)
    pending = static_lint_suite.PENDING_DEV_PROMOTION_LINT_TESTS
    assert len(pending) == len(set(pending))
    assert dev_set.isdisjoint(pending)
    for rel in pending:
        assert (REPO_ROOT / rel).is_file(), f"Missing pending test file: {rel}"


_SUBPROCESS_EXEC_ATTRS = frozenset({"Popen", "call", "check_call", "check_output", "run"})


def _non_git_subprocess_calls(tree: ast.Module) -> list[str]:
    """Return descriptions of subprocess exec calls whose command is not a literal ``git`` list."""
    subprocess_aliases: set[str] = set()
    imported_callables: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    subprocess_aliases.add(alias.asname or "subprocess")
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                if alias.name in _SUBPROCESS_EXEC_ATTRS:
                    imported_callables.add(alias.asname or alias.name)
    bad: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_subproc_call = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in subprocess_aliases
            and node.func.attr in _SUBPROCESS_EXEC_ATTRS
        ) or (isinstance(node.func, ast.Name) and node.func.id in imported_callables)
        if not is_subproc_call:
            continue
        cmd = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "args"), None)
        first = cmd.elts[0] if isinstance(cmd, (ast.List, ast.Tuple)) and cmd.elts else None
        if not (isinstance(first, ast.Constant) and first.value == "git"):
            bad.append(f"line {node.lineno}")
    return bad


def test_dev_static_lint_tests_are_bare_python_safe() -> None:
    """Every dev-gated lint test must use only stdlib, pytest, git, and test/CI helpers."""
    for rel in static_lint_suite.DEV_STATIC_LINT_TESTS:
        path = REPO_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = _ast_imports(path)
        for mod in imports:
            top = mod.split(".", 1)[0]
            assert top not in FORBIDDEN_TOP_LEVEL_IMPORTS, (
                f"{rel} imports forbidden runtime package {mod!r}; move it out of DEV_STATIC_LINT_TESTS"
            )
            assert not mod.startswith("tldw_Server_API.app"), (
                f"{rel} imports runtime app module {mod!r}; dev PRs run bare Python without app deps"
            )
        bad_subproc = _non_git_subprocess_calls(tree)
        assert not bad_subproc, (
            f"{rel} executes non-git subprocess at {', '.join(bad_subproc)}; "
            "bare-Python dev lint tests must not spawn Python/app subprocesses"
        )


def test_non_git_subprocess_detector_allows_git_and_rejects_python() -> None:
    allowed = ast.parse("import subprocess\nsubprocess.run(['git', 'status'], check=True)\n")
    assert _non_git_subprocess_calls(allowed) == []
    disallowed = ast.parse("import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'pass'])\n")
    assert _non_git_subprocess_calls(disallowed) == ["line 2"]


def test_every_dev_static_lint_test_is_covered_by_main_backend_required() -> None:
    wf_text = BACKEND_REQUIRED_WF.read_text(encoding="utf-8")
    for rel in static_lint_suite.DEV_STATIC_LINT_TESTS:
        assert rel in wf_text, f"{rel} must remain in main's backend-required.yml superset"


def test_build_pytest_command_isolates_root_conftest(tmp_path: Path) -> None:
    cache_dir = str(tmp_path / "pytest-cache")
    cmd = static_lint_suite.build_pytest_command(sys.executable, cache_dir=cache_dir)
    assert cmd[:4] == [sys.executable, "-m", "pytest", "-q"]
    assert "-c" in cmd and "/dev/null" in cmd
    assert "--confcutdir=tldw_Server_API/tests/lint" in cmd
    assert f"cache_dir={cache_dir}" in cmd
    for rel in static_lint_suite.DEV_STATIC_LINT_TESTS:
        assert rel in cmd


def test_backend_required_wires_blocking_dev_static_ratchets() -> None:
    import yaml

    wf = yaml.safe_load(BACKEND_REQUIRED_WF.read_text(encoding="utf-8"))
    steps = {step["name"]: step for step in wf["jobs"]["backend-required"]["steps"] if "name" in step}

    ruff_step = steps["Lint changed backend modules (ruff ratchet)"]
    assert ruff_step["if"] == "inputs.backend_changed == 'true'"
    assert "continue-on-error" not in ruff_step
    assert "check_python_static_ratchet.py --tool ruff" in ruff_step["run"]

    mypy_step = steps["Type check changed backend modules"]
    assert mypy_step["if"] == "inputs.backend_changed == 'true'"
    assert "continue-on-error" not in mypy_step
    assert "check_python_static_ratchet.py --tool mypy" in mypy_step["run"]

    dev_lint_step = steps["Enforce dev static architecture ratchets"]
    assert dev_lint_step["if"] == "github.base_ref == 'dev' && inputs.backend_changed == 'true'"
    assert "continue-on-error" not in dev_lint_step
    assert dev_lint_step["env"]["BACKLOG_TASK_FORMAT_BASE"] == "${{ github.event.pull_request.base.sha || github.event.before }}"
    assert "static_lint_suite.py --run" in dev_lint_step["run"]
