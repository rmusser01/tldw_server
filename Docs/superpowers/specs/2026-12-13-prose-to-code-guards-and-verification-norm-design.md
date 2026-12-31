# Track C: Prose-to-Code Consolidation, Python Suppression/TODO/Bandit Guards, and Verification Evidence Norm

**Status:** Approved
**Date:** 2026-12-13
**Task:** `TASK-16446`
**ADR check:** `ADR required: no` — deduplicating `CLAUDE.md`, tightening `AGENTS.md` and `.github/pull_request_template.md`, and adding diff-scoped local/pre-commit guards operationalize existing documented policies (`AGENTS.md`, `AI_GENERATED_PR_CHANGE_SUMMARY_POLICY_2026_04_17.md`, and `-- <reason>` suppression conventions) without altering required GitHub CI lane architecture.

---

## 1. Problem & Goal

1. **Prose duplication & bloat:** `AGENTS.md` (613 lines) and `CLAUDE.md` (528 lines) duplicate ~90% of the same instructions and have drifted out of sync. Several rules in `AGENTS.md` (such as *"No TODOs without issue numbers"* and *"Run Bandit on the touched scope"*) remain prose-only reminders rather than mechanical checks.
2. **Unreasoned Python suppressions:** While frontend `check-shared-hooks.mjs` enforces `-- <reason>` on inline `eslint-disable` comments, Python has no guard against newly added bare `# noqa`, `# type: ignore`, `# nosec`, or unreferenced `# TODO` / `# FIXME` comments.
3. **PR template alignment:** `.github/pull_request_template.md` lacks both the mandatory `## Change summary` section required by `Docs/superpowers/AI_GENERATED_PR_CHANGE_SUMMARY_POLICY_2026_04_17.md` and a concise `## Runtime Verification Evidence` section.

**Goal:** Consolidate `CLAUDE.md` → `AGENTS.md`, cut combined agent instruction prose by >70% while keeping every operational rule intact, enforce suppression/TODO rules mechanically on newly added Python comment lines, automate changed-file Bandit in `run_local_ci.py`, and align the PR template with `Change summary` + `Runtime Verification Evidence`.

---

## 2. Global Constraints

- `CLAUDE.md` must remain a regular file (cross-platform, no symlink) and must NOT mention `"Media_DB_v2"` (`test_claude_guide_no_longer_mentions_media_db_v2_in_source`).
- `AGENTS.md` must retain all operational rules: Backlog.md (`backlog-py` + ID collision rules), ADR assessment, Scheduler vs Jobs guide, AuthNZ Postgres fixture, Planning/3-attempt stop rule, AI-Generated PR Merge Gate, Merge Queue (`MERGE_QUEUE`, `MERGE_QUEUE_BATCH`), Security/Bandit, and `--no-verify` prohibition.
- `guard_python_suppressions_and_todos.py` must be pure Python stdlib, tokenize-aware (never false-positive on string literals), and strictly diff-scoped (never fail on untouched legacy lines).
- Fails closed on unreachable explicit `--base` refs or git errors.

---

## 3. Architecture & Components

### 3.1 Diff-Scoped Python Suppression & TODO Guard (`Helper_Scripts/checks/guard_python_suppressions_and_todos.py`)
Pure-stdlib CLI checking newly added Python comment lines under `tldw_Server_API/` and `Helper_Scripts/`:
- **Modes:**
  - `--staged`: compares staged index files (`git diff --cached -U0 HEAD` + `git show :<path>`) against `HEAD`.
  - `--base <ref>` (default auto-resolves `origin/dev` / `dev` / `HEAD`): compares working-tree + committed changes (`git diff -U0 <merge-base>`) plus untracked `.py` files under scope.
  - `--files <path...>`: explicit files (checks all lines if absent at merge-base, else only added lines).
- **Tokenize-aware comment extraction:** Parses each target Python file with Python's `tokenize.generate_tokens` to extract real `COMMENT` tokens and their line numbers, then intersects with added line numbers from unified diff hunks (`@@ -a,b +c,d @@`). String literals containing `"TODO"` or `"# noqa"` are never flagged. (Falls back to line-based `#` comment scan if a file has an intentional syntax-error fixture, though valid Python always uses `tokenize`.)
- **Rules enforced on newly added comment lines:**
  1. **`# noqa`**: Must specify explicit rule code(s) AND a reason after `--` or `-` (e.g., `# noqa: F401 -- re-exported for callers` or `# noqa: BLE001, TRY300 - boundary cleanup`). Rejects bare `# noqa` and `# noqa: F401` without reason.
  2. **`# type: ignore`**: Must specify explicit bracketed error code(s) AND a reason after a second `#` (e.g., `# type: ignore[arg-type]  # third-party stub mismatch`). Mypy rejects a dash separator here. Rejects bare `# type: ignore` and `# type: ignore[code]` without reason.
  3. **`# nosec`**: Must specify explicit Bandit ID(s) (`B\d{3}`, e.g. `# nosec B404` or `# nosec: B603 -- subprocess with fixed args`). Rejects bare `# nosec` without a rule ID.
  4. **`TODO` / `FIXME` / `XXX`**: Any added comment containing a standalone `TODO`, `FIXME`, or `XXX` marker must include a tracking reference matching `TASK-\d+`, `#\d+`, or `ADR-\d+` (e.g. `# TODO(TASK-16446): ...` or `# FIXME: ... (#1234)`).

### 3.2 Pre-Commit & Local CI Integration
- **`.pre-commit-config.yaml`**: Add local hook `guard-python-suppressions-and-todos` (`stages: [pre-commit, pre-push]`, `pass_filenames: false`, `files: ^(?:tldw_Server_API|Helper_Scripts)/.*\.py$`) running `python3 Helper_Scripts/checks/guard_python_suppressions_and_todos.py --staged`.
- **`Helper_Scripts/ci/run_local_ci.py`**:
  - Run `guard_python_suppressions_and_todos.py --base <base>` as part of `phase_guards`.
  - Add blocking `phase_bandit(ctx)` running `python -m bandit -q <changed_non_test_py>` when changed non-test Python files exist (and skipping cleanly if no non-test `.py` files changed; failing if Bandit finds new issues in touched code, matching `AGENTS.md`).

### 3.3 `CLAUDE.md`, `AGENTS.md`, and `.github/pull_request_template.md`
- **`CLAUDE.md`**: Replace with a concise ~15-line pointer to `AGENTS.md` (single source of truth).
- **`AGENTS.md`**: Streamline from 613 lines to ~270 crisp lines—removing duplicated/marketing overview sections, adding a **Mechanical Gates (Trust Pyramid)** summary table linking the real local/CI checks, and pairing the **AI-Generated PR Merge Gate** with the **Runtime Verification Evidence** norm.
- **`.github/pull_request_template.md`**: Add `## Change summary` (linking `AI_GENERATED_PR_CHANGE_SUMMARY_POLICY_2026_04_17.md`) and `## Runtime Verification Evidence` at the top while keeping the existing domain checklists intact.

---

## 4. Verification Plan

- Unit tests (`tldw_Server_API/tests/CI/test_guard_python_suppressions_and_todos.py`): all 4 rules (accept/reject), untouched legacy lines ignored, string literals ignored, `--staged` mode, untracked new files, unreachable `--base` fails closed.
- Doc guard test: `tldw_Server_API/tests/DB_Management/test_media_db_repo_reference_guards.py`.
- Backlog contracts: `test_backlog_task_format_ratchet.py`, `test_check_backlog_task_ids.py`.
- Dogfooding: `guard_python_suppressions_and_todos.py --base origin/dev`, `run_local_ci.py --fast --base origin/dev --no-pytest`, `ruff`, `mypy`, and `bandit`.
