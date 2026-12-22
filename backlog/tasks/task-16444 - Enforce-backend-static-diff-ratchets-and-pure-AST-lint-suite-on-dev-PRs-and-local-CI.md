---
id: TASK-16444
title: Enforce backend static diff-ratchets and pure-AST lint suite on dev PRs and
  local CI
status: Done
labels:
- ci
- backend
- lint
- ratchet
- adr
references:
- Docs/superpowers/specs/2026-12-13-backend-static-inner-loop-design.md
- Docs/superpowers/plans/2026-12-13-backend-static-inner-loop.md
- Docs/ADR/324-dev-pr-backend-static-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track A of inner-loop engineering guardrails: enforce diff-gated ruff and mypy ratchets on changed/new Python files, run the pure-AST/stdlib lint and tenant-isolation ratchets on dev PRs without heavy runtime installs (amending ADR-106), and unify dev CI, pre-commit, and run_local_ci.py around one canonical static suite.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Shared Helper_Scripts/ci/static_lint_suite.py defines the pure-AST/stdlib ratchet suite used by both dev CI and run_local_ci.py
- [x] #2 Helper_Scripts/ci/check_python_static_ratchet.py enforces 0 errors on new Python files and no count regression per (file, code) on modified/renamed files for ruff and mypy, failing closed on tool errors
- [x] #3 backend-required.yml runs blocking ruff ratchet, blocking mypy ratchet (no continue-on-error), and the pure-AST ratchet suite on dev PRs without Postgres/FFmpeg/heavy uv deps
- [x] #4 run_local_ci.py makes ruff and mypy diff-ratchets blocking and runs the static lint suite; .pre-commit-config.yaml adds fast ruff diff-ratchet on staged backend Python files
- [x] #5 ADR amending ADR-106 and Docs/Development/CI_REQUIRED_GATES.md updated; all unit, CI contract, and Bandit checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/319-dev-pr-backend-static-ratchets.md (amends ADR-106 dev PR backend sanity check scope while keeping bare-Python, no-Postgres/FFmpeg/heavy-uv budget).
Renumbered from TASK-16426 to TASK-16444 (and ADR-319 to ADR-324) to avoid collisions with open PRs.
PR #5125 review under ADR-324. Reproduced a false assignment regression on a comment-only edit because unchanged imports were absent from the base. Materialize Python imports, package markers and stubs for mypy at the base and staged revisions. A second real type error still fails in the index and working tree. Verified 15 ratchet and manifest tests, 444 workflow and task checks, 117 static checks and direct mypy, Ruff and Bandit on the fix. Only test assertions reported on the final edited pair.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented Track A backend static inner-loop guardrails (ADR-319, amending ADR-106): added Helper_Scripts/ci/static_lint_suite.py (10 verified-green bare-Python pure-AST ratchets + explicit PENDING_DEV_PROMOTION_LINT_TESTS ledger for 13 pre-existing origin/dev drifted ratchets), Helper_Scripts/ci/check_python_static_ratchet.py (fail-closed diff-gated ruff and mypy ratchets), wired blocking ruff/mypy diff-ratchets and dev pure-AST ratchets into .github/workflows/backend-required.yml (removing mypy continue-on-error), upgraded Helper_Scripts/ci/run_local_ci.py to run blocking ruff/mypy ratchets and static lint suite, added staged ruff diff-ratchet hook to .pre-commit-config.yaml, and updated Docs/Development/CI_REQUIRED_GATES.md. Verification: 458 passed (CI/workflow/backlog/unit contracts), 117 passed (static_lint_suite.py --run), run_local_ci.py --fast passed, ruff 0 errors, mypy 0 errors, Bandit 0 findings. Note: task ID allocated offline while gh/fetch were unavailable; verify ID uniqueness against open PRs before pushing.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
