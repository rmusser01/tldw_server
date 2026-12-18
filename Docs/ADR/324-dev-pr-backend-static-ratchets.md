# ADR-324: Enforce backend static diff-ratchets and pure-AST lint suite on dev PRs

**Status:** Proposed
**Date:** 2026-12-13
**Backfilled from:** not backfilled
**Decision owner:** Repository maintainer
**Related task:** TASK-16444
**Related spec/plan:** `Docs/superpowers/specs/2026-12-13-backend-static-inner-loop-design.md`, `Docs/superpowers/plans/2026-12-13-backend-static-inner-loop.md`

## Decision

Amend [ADR-106](106-dev-pr-sanity-only.md)'s `dev` PR backend sanity scope to run blocking diff-gated `ruff` and `mypy` ratchets (0 errors on new files; no count regression per `(file, code)` on modified or renamed files) and a canonical pure-AST/stdlib lint ratchet suite (`Helper_Scripts/ci/static_lint_suite.py`) under bare Python 3.12, shared identically by `backend-required.yml` and `Helper_Scripts/ci/run_local_ci.py`.

## Context

Under [ADR-106](106-dev-pr-sanity-only.md), `dev` PRs in `backend-required.yml` ran only `guard_http_client_patching.py`, `embeddings_call_graph.py`, and `compileall`, while `ruff`, `mypy`, and all `tldw_Server_API/tests/lint/` architectural ratchets were skipped on `dev` (`github.base_ref != 'dev'`). Meanwhile, `mypy` ran with `continue-on-error: true` even on `main`, and `run_local_ci.py` treated `ruff` and `mypy` as informational only.

As a result, regressions accumulated on `dev` between releases (over a dozen static architectural ratchets drifted red on `origin/dev`), creating batch cleanup pain only when promoting `dev` to `main`. In contrast, `frontend-required.yml` already runs ESLint, TypeScript, and shared-UI boundary checks on every `dev` PR.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Local-only enforcement in `pre-commit` and `run_local_ci.py` | Uninstalled hooks or remote/agent pushes bypass local gates completely, leaving `dev` unprotected. |
| Install full backend runtime dependencies (`uv`, Postgres, FFmpeg) on `dev` PRs | Reverses ADR-106's runner-budget and merge-queue throughput wins. |
| Block on whole touched legacy files for `ruff` and `mypy` | Forces unrelated legacy cleanup churn on targeted bugfix PRs and encourages lint suppressions instead of clean ratcheting. |

## Consequences

- `backend-required.yml` on `dev` PRs remains lightweight: no Postgres, no FFmpeg/PortAudio, no `setup-python-deps` / `uv` install, and no PR cache writes—only `pip install` of `pytest`, `ruff==0.15.10`, and `mypy==1.20.1`.
- New backend Python files cannot land on `dev` with `ruff` or `mypy` errors, and edits to existing files cannot increase per-code error counts.
- `mypy` is promoted from advisory (`continue-on-error: true`) to a blocking diff-ratchet on both `dev` and `main`.
- Pre-existing `dev`-drifted pure-AST ratchets are tracked explicitly in `PENDING_DEV_PROMOTION_LINT_TESTS` in `Helper_Scripts/ci/static_lint_suite.py` and promoted into `DEV_STATIC_LINT_TESTS` as each baseline is reconciled, rather than rubber-stamped.

## Follow-up

- Update `Docs/Development/CI_REQUIRED_GATES.md` to reflect the amended `dev` backend sanity tier.
- Reconcile and promote each item in `PENDING_DEV_PROMOTION_LINT_TESTS` into `DEV_STATIC_LINT_TESTS` in follow-up tasks.
