# Track A: Backend Static Inner-Loop Enforcement Design

**Status:** Approved
**Date:** 2026-12-13
**Task:** `TASK-16444`
**ADR check:** `ADR required: yes` — `Docs/ADR/324-dev-pr-backend-static-ratchets.md` amends `Docs/ADR/106-dev-pr-sanity-only.md` to add fast, bare-Python static diff-ratchets (`ruff`, `mypy`) and verified pure-AST architectural ratchets to `dev` PR backend sanity checks while preserving ADR-106's no-Postgres, no-FFmpeg, no-heavy-`uv` budget.

---

## 1. Problem & Goal

On `dev` PRs (where daily development and the merge queue run), `backend-required.yml` currently runs only `guard_http_client_patching.py`, `embeddings_call_graph.py`, and `compileall`. Meanwhile:
- `ruff` runs in `.pre-commit-config.yaml` only for `cli/wizard/` and `tests/wizard/`, is explicitly non-blocking in `Helper_Scripts/ci/run_local_ci.py`, and runs only on `main` in `ci.yml`.
- `mypy` runs only on `main` in `backend-required.yml` with `continue-on-error: true`.
- Almost all pure-AST architectural ratchets in `tldw_Server_API/tests/lint/` are gated by `github.base_ref != 'dev'`, which has already allowed 12+ baselines on `origin/dev` to drift red between `dev` and `main` releases.

**Goal:** Close the backend inner-loop gap with deterministic, fast, fail-closed static checks shared across `dev` PR CI, `main` PR CI, `.pre-commit-config.yaml`, and `Helper_Scripts/ci/run_local_ci.py`, without re-introducing heavy runtime dependencies (`uv`, Postgres, FFmpeg, Docker) onto `dev` PRs.

---

## 2. Global Constraints

- **Bare-Python `dev` budget (ADR-106 / ADR-324):** `dev` PRs in `backend-required.yml` must NOT start Postgres, install FFmpeg/PortAudio, run `setup-python-deps`, or write GitHub Actions caches (`test_no_lane_step_saves_a_cache_on_a_pull_request`). Only lightweight static tools (`pytest>=9.0.3,<9.1`, `ruff==0.15.10`, `mypy==1.20.1`) may be installed on `dev` backend PRs.
- **Pinned tool versions:** `ruff==0.15.10` and `mypy==1.20.1` (matching `pyproject.toml` and `ci.yml`).
- **Ratchet / diff-gated semantics:** New Python files must have **0** `ruff` and `mypy` errors. Modified or renamed Python files must not increase finding counts for any `(file, code)` pair relative to `merge-base(base, HEAD)`.
- **Fail-closed:** Unreachable base ref, unparseable tool output, or tool crashes must exit non-zero.
- **No rubber-stamping pre-existing `origin/dev` drift:** Only pure-AST ratchet tests verified green on `origin/dev` with zero third-party app imports belong in `DEV_STATIC_LINT_TESTS`. Drifted tests are recorded in `PENDING_DEV_PROMOTION_LINT_TESTS` for clean follow-up remediation and promotion.
- **Preserve workflow contracts:** Keep step name `"Type check changed backend modules"` and PR-base resolution pinned by `tldw_Server_API/tests/CI/test_merge_queue_gate_workflows.py`, and preserve all `required-checks.yml` / license-first contracts.

---

## 3. Architecture & Components

### 3.1 Canonical Static Lint Manifest (`Helper_Scripts/ci/static_lint_suite.py`)
Single source of truth imported by `run_local_ci.py` and invoked via CLI (`python -m Helper_Scripts.ci.static_lint_suite ...`) from `backend-required.yml`.

- `DEV_STATIC_LINT_TESTS: tuple[str, ...]` — The 10 verified-green, pure-AST/stdlib ratchet test files in `tldw_Server_API/tests/lint/` (zero app runtime imports, zero subprocess app imports, all passing on `origin/dev`):
  1. `tldw_Server_API/tests/lint/test_auth_token_parsing_ratchet.py`
  2. `tldw_Server_API/tests/lint/test_direct_llm_adapter_calls_ratchet.py`
  3. `tldw_Server_API/tests/lint/test_embeddings_structure_pins.py`
  4. `tldw_Server_API/tests/lint/test_endpoint_auth_deps_import_boundary.py`
  5. `tldw_Server_API/tests/lint/test_llm_worker_hook_registration.py`
  6. `tldw_Server_API/tests/lint/test_no_import_time_env_writes.py`
  7. `tldw_Server_API/tests/lint/test_no_inline_sse_frames.py`
  8. `tldw_Server_API/tests/lint/test_owner_scope_ratchet.py`
  9. `tldw_Server_API/tests/lint/test_schemas_config_boundary.py`
  10. `tldw_Server_API/tests/lint/test_scope_predicate_ratchet.py`
- `PENDING_DEV_PROMOTION_LINT_TESTS: tuple[str, ...]` — Pure-AST ratchets currently red on `origin/dev` (`test_core_to_api_import_boundary.py`, `test_db_management_logic_imports.py`, `test_endpoint_monkeypatch_ratchet.py`, `test_env_read_ratchet.py`, `test_function_size_ratchet.py`, `test_keyword_identity_ratchet.py`, `test_layering_contract.py`, `test_no_raw_sql_in_endpoints.py`, `test_private_coercion_ratchet.py`, `test_rag_pipeline_structure_pins.py`, `test_service_singleton_ratchet.py`, `test_test_mode_branch_ratchet.py`, `tldw_Server_API/tests/CI/test_rls_coverage_ratchet.py`), tracked explicitly so each promotes into `DEV_STATIC_LINT_TESTS` once its `dev` baseline is reconciled.
- CLI entrypoint `python Helper_Scripts/ci/static_lint_suite.py [--print | --run]`:
  - `--print`: prints one path per line.
  - `--run`: runs `pytest -q --disable-warnings -c /dev/null --confcutdir=tldw_Server_API/tests/lint -o cache_dir=<tmp> *DEV_STATIC_LINT_TESTS` with `PYTHONPATH=.` and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, forwarding exit status.

### 3.2 Python Static Diff-Ratchet CLI (`Helper_Scripts/ci/check_python_static_ratchet.py`)
Pure-stdlib CLI enforcing diff-gated `ruff` and `mypy` checks.

- **Arguments:**
  - `--tool {ruff,mypy}` (required)
  - `--base <git-ref>` (optional; defaults to `origin/dev` if present, else `HEAD`)
  - `--head <git-ref>` (optional; when omitted, checks current working tree / staged files vs merge-base; when set to a commit SHA in CI, diffs `<merge-base>..<head>` and reads worktree files)
  - `--staged` (for `pre-commit`: inspects only staged files in the git index against `HEAD`)
  - `--files PATH ...` (explicit file override; skips git discovery for file list, still compares each listed path against merge-base)
  - `--scope-prefix PREFIX ...` (defaults to `tldw_Server_API/` and `apps/mcp-unified/src/mcp_unified/`)
- **File discovery:**
  - Runs `git merge-base <base> HEAD` (or `<base> <head>`); fails closed if `--base` was explicitly provided and cannot be resolved.
  - Discovers changed/added/renamed `.py` files (`git diff --name-status -M --diff-filter=AMCR`) plus untracked `.py` files under scope (when checking working tree locally) to build `list[ChangedFile(status, old_path, new_path)]`.
  - Respects `pyproject.toml` excludes (`tests/` is excluded for `ruff` and `mypy` via `pyproject.toml` — wait: note `pyproject.toml` excludes `"tests"` for `mypy` and `"tests"` for `ruff`, EXCEPT `ruff check <explicit-file>` ignores `exclude` unless `--force-exclude` is passed! Therefore we pass `--force-exclude` to `ruff check` and filter `mypy` paths against `[tool.mypy] exclude` so explicit file arguments respect `pyproject.toml` config consistently!).
- **Finding extraction:**
  - **Ruff:** `python -m ruff check --force-exclude --output-format json --no-fix <paths>` (exit `0` = clean, `1` = findings, `>=2` = tool/config error → fail closed). Parses JSON array into `Finding(path, line, col, code, message)`.
  - **Mypy:** `python -m mypy --config-file <pyproject.toml> --follow-imports=silent --ignore-missing-imports --show-error-codes --no-error-summary --no-color-output <paths>` (exit `0` = clean, `1` = type errors, `>=2` = crash/config error → fail closed). Parses `path:line[:col]: error: msg [code]` lines into `Finding(path, line, col, code, message)`. Any non-zero exit with zero parsed error lines fails closed (prevents silent pass on mypy crash).
- **Base snapshot comparison:**
  - For modified/renamed files (`old_path` exists at `merge_base`), materializes a temp directory containing:
    - `<tmp>/pyproject.toml` (copied from repo root so `per-file-ignores`, `BLE001` grandfathering, and mypy flags match identically),
    - `<tmp>/<old_path>` (exact bytes from `git show <merge_base>:<old_path>`).
  - Runs the same tool from `<tmp>` on `<old_path>` and maps counts back to `new_path` (`Counter[(new_path, code)]`).
  - Compares `head_counts[(path, code)]` vs `base_counts[(path, code)]`:
    - New file (`old_path is None`): `base_counts` is empty → **any** finding fails.
    - Modified/renamed file: fails iff `head_counts[(path, code)] > base_counts[(path, code)]`.
    - Prints actionable diagnostics showing `(file, code, base_count -> head_count)` and the exact head findings for every regressed `(file, code)`.

### 3.3 CI, Pre-Commit, and Local CI Wiring
1. **`.github/workflows/backend-required.yml`:**
   - Under the `dev` bare-Python setup (`github.base_ref == 'dev' && inputs.backend_changed == 'true'`), add step `Install lightweight backend static tools` running:
     `python -m pip install "pytest>=9.0.3,<9.1" "ruff==0.15.10" "mypy==1.20.1"` (no cache save).
   - Add step `Lint changed backend modules (ruff ratchet)` (`if: inputs.backend_changed == 'true'`) running `check_python_static_ratchet.py --tool ruff --base "$BASE_SHA"` on **both `dev` and `main`**.
   - Update step `Type check changed backend modules` (`id: mypy_changed`):
     - Change `if:` from `github.base_ref != 'dev' && inputs.backend_changed == 'true'` to `inputs.backend_changed == 'true'`.
     - Remove `continue-on-error: true`.
     - Keep the exact `BASE_SHA` / `HEAD_SHA` resolution contract (pinned by `test_merge_queue_gate_workflows.py`) and invoke `python Helper_Scripts/ci/check_python_static_ratchet.py --tool mypy --base "$BASE_SHA"`.
   - Add step `Enforce dev static architecture ratchets` (`if: github.base_ref == 'dev' && inputs.backend_changed == 'true'`) setting `BACKLOG_TASK_FORMAT_BASE: ${{ github.event.pull_request.base.sha || github.event.before }}`, `PYTHONPATH: .`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1"` and running `python Helper_Scripts/ci/static_lint_suite.py --run`.
   - Keep `main`'s existing superset (`Enforce tenant isolation ratchets`, `Enforce CI contracts and code ratchets`, `Backend unit smoke`, `Minimal-env startup smoke`, `OpenAPI contract drift gate`) intact.
2. **`Helper_Scripts/ci/run_local_ci.py`:**
   - Replace non-blocking `phase_ruff` with blocking `phase_ruff_ratchet` calling `check_python_static_ratchet.py --tool ruff --base <base>` (fails if tool missing or ratchet regresses).
   - Upgrade `phase_mypy` to run by default in `--fast` and `--full` as a **blocking** `mypy` diff-ratchet (`check_python_static_ratchet.py --tool mypy --base <base>`), keeping `--mypy` as a backward-compatible flag.
   - Add blocking `phase_static_lint_suite` running `Helper_Scripts/ci/static_lint_suite.py --run` in `--fast` and `--full` (skipped only under `--lane` or `--no-pytest`).
3. **`.pre-commit-config.yaml`:**
   - Add a fast `ruff-diff-ratchet` local hook (`stages: [pre-commit, pre-push]`, `files: ^(?:tldw_Server_API|apps/mcp-unified/src/mcp_unified)/.*\.py$`, `pass_filenames: false`) running `python3 Helper_Scripts/ci/check_python_static_ratchet.py --tool ruff --staged` (skips cleanly if no staged scoped files; runs in `<1s`). Keep existing `wizard/` whole-file `ruff`/`black` hooks intact.

---

## 4. Verification & Testing Plan

- **Unit tests** (`tldw_Server_API/tests/CI/test_python_static_ratchet.py`):
  - Temp git repos testing both `ruff` and `mypy` ratchets: new clean file passes; new file with error fails; modified legacy file with unchanged errors passes; modified legacy file adding +1 error fails; renamed legacy file preserves baseline; reduced errors pass; `pyproject.toml` `per-file-ignores` (`BLE001`) respected on base & head; `--staged` mode checks index changes only; unreachable base or tool crash fails closed.
- **Suite contract tests** (`tldw_Server_API/tests/CI/test_static_lint_suite.py`):
  - Every file in `DEV_STATIC_LINT_TESTS` exists, imports zero third-party runtime packages (`fastapi`, `pydantic`, `sqlalchemy`, `loguru`, `httpx`, `aiohttp`, `tldw_Server_API.app`), spawns zero app-importing subprocesses, and is included in `backend-required.yml`'s `main` gate.
  - `DEV_STATIC_LINT_TESTS` and `PENDING_DEV_PROMOTION_LINT_TESTS` are disjoint and have no duplicates.
- **CI contract tests**: Run `test_required_checks_workflow.py`, `test_merge_queue_gate_workflows.py`, `test_license_first_workflow_contracts.py`, and `test_backlog_task_format_ratchet.py`.
- **End-to-end local check**: Run `python Helper_Scripts/ci/static_lint_suite.py --run`, `python Helper_Scripts/ci/check_python_static_ratchet.py --tool ruff --base origin/dev`, `python Helper_Scripts/ci/check_python_static_ratchet.py --tool mypy --base origin/dev`, and Bandit on all touched scripts.
