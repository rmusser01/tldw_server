# Track C: Prose-to-Code Consolidation & Verification Norm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deduplicate `CLAUDE.md` into a concise pointer to `AGENTS.md`, trim `AGENTS.md` prose bloat by >50%, enforce Python suppression/TODO rules mechanically on newly added comment lines, automate changed-file Bandit in `run_local_ci.py`, and align `.github/pull_request_template.md` with `Change summary` + `Runtime Verification Evidence`.

**Architecture:** Add a pure-stdlib tokenize-aware diff guard (`Helper_Scripts/checks/guard_python_suppressions_and_todos.py`), wire it into `.pre-commit-config.yaml` and `Helper_Scripts/ci/run_local_ci.py` (alongside a changed-file Bandit phase), then consolidate `CLAUDE.md`, `AGENTS.md`, and `.github/pull_request_template.md`.

**Tech Stack:** Python 3.11/3.12 stdlib (`tokenize`, `subprocess`, `re`), `pytest`, `bandit`, `pre-commit`.

**Spec:** `Docs/superpowers/specs/2026-12-13-prose-to-code-guards-and-verification-norm-design.md`

## Global Constraints

- `CLAUDE.md` must remain a regular file and must NOT contain `"Media_DB_v2"`.
- `AGENTS.md` must retain all operational rules (Backlog.md, ADR, Scheduler vs Jobs, Merge Queue, AI PR policy, Postgres fixture, 3-attempt rule, Security/Bandit).
- `guard_python_suppressions_and_todos.py` must be pure stdlib, tokenize-aware, strictly diff-scoped, and fail-closed on unreachable `--base`.

---

### Task 1: Diff-Scoped Suppression & TODO Guard (`guard_python_suppressions_and_todos.py`)

**Files:**
- Create: `Helper_Scripts/checks/guard_python_suppressions_and_todos.py`
- Create: `tldw_Server_API/tests/CI/test_guard_python_suppressions_and_todos.py`

- [ ] **Step 1:** Write failing unit tests in `test_guard_python_suppressions_and_todos.py`.
- [ ] **Step 2:** Run pytest — verify FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** Implement `Helper_Scripts/checks/guard_python_suppressions_and_todos.py`.
- [ ] **Step 4:** Run pytest — verify PASS.

### Task 2: Consolidate `CLAUDE.md`, Trim `AGENTS.md`, and Update PR Template

**Files:**
- Modify: `CLAUDE.md`
- Modify: `AGENTS.md`
- Modify: `.github/pull_request_template.md`

- [ ] **Step 1:** Replace `CLAUDE.md` with a concise cross-platform pointer to `AGENTS.md` (zero `Media_DB_v2` strings).
- [ ] **Step 2:** Streamline `AGENTS.md` from 613 lines to ~270 lines, preserving every operational rule and adding the Mechanical Gates table and Runtime Verification Evidence norm.
- [ ] **Step 3:** Add `## Change summary` and `## Runtime Verification Evidence` to `.github/pull_request_template.md`.

### Task 3: Wire `.pre-commit-config.yaml` and `run_local_ci.py`, Verify, and Commit

**Files:**
- Modify: `.pre-commit-config.yaml`
- Modify: `Helper_Scripts/ci/run_local_ci.py`

- [ ] **Step 1:** Wire `guard-python-suppressions-and-todos` into `.pre-commit-config.yaml`.
- [ ] **Step 2:** Wire `guard_python_suppressions_and_todos.py` and blocking changed-file `phase_bandit` into `Helper_Scripts/ci/run_local_ci.py`.
- [ ] **Step 3:** Run unit tests, `test_media_db_repo_reference_guards.py`, backlog contract tests, `run_local_ci.py --fast --base origin/dev --no-pytest`, `ruff`, `mypy`, and Bandit.
- [ ] **Step 4:** Finalize `TASK-16446` via `backlog-py` and commit on `feat/track-c-prose-to-code-guards`.
