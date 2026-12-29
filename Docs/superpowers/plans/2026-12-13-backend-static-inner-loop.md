# Track A: Backend Static Inner-Loop Enforcement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enforce blocking diff-gated `ruff` and `mypy` ratchets plus a canonical bare-Python pure-AST architectural lint suite across `dev` PR CI, `main` PR CI, `.pre-commit-config.yaml`, and `Helper_Scripts/ci/run_local_ci.py`.

**Architecture:** Extract two pure-stdlib modules under `Helper_Scripts/ci/`—`static_lint_suite.py` (canonical manifest and isolated pytest runner) and `check_python_static_ratchet.py` (diff-gated `ruff`/`mypy` comparator comparing `(file, code)` counts against merge-base)—then wire both into `.github/workflows/backend-required.yml`, `Helper_Scripts/ci/run_local_ci.py`, and `.pre-commit-config.yaml`.

**Tech Stack:** Python 3.11/3.12 stdlib, `pytest`, `ruff==0.15.10`, `mypy==1.20.1`, GitHub Actions, pre-commit.

**Spec:** `Docs/superpowers/specs/2026-12-13-backend-static-inner-loop-design.md`

## Global Constraints

- Bare-Python `dev` budget (ADR-106 / ADR-324): `dev` PRs in `backend-required.yml` must NOT start Postgres, install FFmpeg/PortAudio, run `setup-python-deps`, or write GitHub Actions caches.
- Pinned tool versions: `ruff==0.15.10`, `mypy==1.20.1`.
- Ratchet semantics: 0 findings on new Python files; no `(file, code)` count increase on modified/renamed files vs merge-base; fail-closed on unreachable base or tool errors.
- Preserve `"Type check changed backend modules"` step name and PR-base resolution contract tested by `test_merge_queue_gate_workflows.py`.
- Zero rubber-stamping of pre-existing `origin/dev` drift: only verified-green, bare-Python-safe tests belong in `DEV_STATIC_LINT_TESTS`.

---

### Task 1: Canonical Static Lint Suite (`Helper_Scripts/ci/static_lint_suite.py`)

**Files:**
- Create: `Helper_Scripts/ci/static_lint_suite.py`
- Create: `tldw_Server_API/tests/CI/test_static_lint_suite.py`

**Interfaces:**
- Produces:
  - `DEV_STATIC_LINT_TESTS: tuple[str, ...]`
  - `PENDING_DEV_PROMOTION_LINT_TESTS: tuple[str, ...]`
  - `build_pytest_command(python_executable: str, cache_dir: str | None = None) -> list[str]`
  - `run_suite(repo_root: Path, python_executable: str | None = None) -> int`
  - CLI: `python Helper_Scripts/ci/static_lint_suite.py [--print | --run]`

- [ ] **Step 1: Write failing contract tests (`tldw_Server_API/tests/CI/test_static_lint_suite.py`)** verifying manifest uniqueness, disjointness, bare-Python import safety (no third-party app runtime imports or app-importing subprocesses), existence of every path, and coverage in `backend-required.yml`.
- [ ] **Step 2: Run pytest on `test_static_lint_suite.py`** — verify FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `Helper_Scripts/ci/static_lint_suite.py`** with the 10 verified-green pure-AST tests in `DEV_STATIC_LINT_TESTS`, the 13 drifted tests in `PENDING_DEV_PROMOTION_LINT_TESTS`, `build_pytest_command`, `run_suite`, and CLI entrypoint.
- [ ] **Step 4: Run `test_static_lint_suite.py`** — verify PASS.

### Task 2: Python Static Diff-Ratchet CLI (`Helper_Scripts/ci/check_python_static_ratchet.py`)

**Files:**
- Create: `Helper_Scripts/ci/check_python_static_ratchet.py`
- Create: `tldw_Server_API/tests/CI/test_python_static_ratchet.py`

**Interfaces:**
- Produces:
  - `ChangedFile(status: str, old_path: str | None, new_path: str)`
  - `Finding(path: str, line: int, col: int, code: str, message: str)`
  - `compare_counts(changed: Sequence[ChangedFile], base_findings: Sequence[Finding], head_findings: Sequence[Finding]) -> list[Regression]`
  - `run_ratchet(tool: Literal["ruff", "mypy"], repo_root: Path, base_ref: str | None, head_ref: str | None = None, staged: bool = False, explicit_files: Sequence[str] | None = None, scope_prefixes: Sequence[str] = DEFAULT_SCOPE_PREFIXES) -> int`
  - CLI: `python Helper_Scripts/ci/check_python_static_ratchet.py --tool {ruff,mypy} [--base REF] [--head REF] [--staged] [--files ...]`

- [ ] **Step 1: Write failing unit tests (`tldw_Server_API/tests/CI/test_python_static_ratchet.py`)** exercising temp git repositories with real `ruff` and `mypy`:
  - new clean file passes; new file with error fails
  - modified legacy file with unchanged errors passes; adding +1 error fails; fixing an error passes
  - renamed legacy file carries base baseline without false positive, still blocks new errors
  - `pyproject.toml` `per-file-ignores` (`BLE001`) applies identically on base and head
  - `--staged` inspects staged index vs `HEAD` (ignoring unstaged working-tree edits)
  - unreachable `--base` or tool config crash fails closed (non-zero exit)
- [ ] **Step 2: Run pytest on `test_python_static_ratchet.py`** — verify FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `Helper_Scripts/ci/check_python_static_ratchet.py`** with clean stdlib git diff parsing, base temp-snapshot evaluation, ruff JSON parser, mypy error-code parser, fail-closed exit checks, and readable regression output.
- [ ] **Step 4: Run `test_python_static_ratchet.py`** — verify PASS.

### Task 3: Wire `backend-required.yml`, `run_local_ci.py`, `.pre-commit-config.yaml`, and Docs

**Files:**
- Modify: `.github/workflows/backend-required.yml`
- Modify: `Helper_Scripts/ci/run_local_ci.py`
- Modify: `.pre-commit-config.yaml`
- Modify: `Docs/Development/CI_REQUIRED_GATES.md`
- Modify (if needed for updated step assertions): `tldw_Server_API/tests/CI/test_merge_queue_gate_workflows.py`

**Interfaces:**
- Consumes: `Helper_Scripts/ci/static_lint_suite.py` and `Helper_Scripts/ci/check_python_static_ratchet.py`.

- [ ] **Step 1: Update `.github/workflows/backend-required.yml`**:
  - Add `Install lightweight backend static tools` (`pytest>=9.0.3,<9.1`, `ruff==0.15.10`, `mypy==1.20.1`) on `dev` backend PRs.
  - Add `Lint changed backend modules (ruff ratchet)` on `dev` and `main` backend PRs.
  - Update `Type check changed backend modules` (`mypy_changed`) to run on `dev` and `main`, remove `continue-on-error: true`, preserve `BASE_SHA` resolution, and call `check_python_static_ratchet.py --tool mypy --base "$BASE_SHA"`.
  - Add `Enforce dev static architecture ratchets` on `dev` backend PRs invoking `static_lint_suite.py --run` with `BACKLOG_TASK_FORMAT_BASE`.
- [ ] **Step 2: Update `Helper_Scripts/ci/run_local_ci.py`**:
  - Make `ruff` and `mypy` diff-ratchets blocking phases in `--fast` and `--full`.
  - Add blocking `static lint suite` phase calling `static_lint_suite.run_suite`.
- [ ] **Step 3: Update `.pre-commit-config.yaml`**:
  - Add fast `ruff-diff-ratchet` local hook (`stages: [pre-commit, pre-push]`) invoking `check_python_static_ratchet.py --tool ruff --staged`.
- [ ] **Step 4: Update `Docs/Development/CI_REQUIRED_GATES.md`** to document ADR-324's amended `dev` backend sanity tier.

### Task 4: Full Verification, Bandit, and Commit

- [ ] **Step 1: Run all CI contract & new unit tests** (`test_static_lint_suite.py`, `test_python_static_ratchet.py`, `test_required_checks_workflow.py`, `test_merge_queue_gate_workflows.py`, `test_license_first_workflow_contracts.py`, `test_backlog_task_format_ratchet.py`).
- [ ] **Step 2: Run the actual new gates on this branch** (`static_lint_suite.py --run`, `check_python_static_ratchet.py --tool ruff --base origin/dev`, `check_python_static_ratchet.py --tool mypy --base origin/dev`, `run_local_ci.py --fast --base origin/dev`).
- [ ] **Step 3: Run Bandit on all touched Python files** (`bandit -r ... -f json`).
- [ ] **Step 4: Update `TASK-16444` via `backlog-py` and commit all changes cleanly on `feat/track-a-backend-static-inner-loop`.**
