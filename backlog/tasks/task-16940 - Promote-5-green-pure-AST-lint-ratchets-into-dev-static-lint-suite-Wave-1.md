---
id: TASK-16940
title: Promote 5 green pure-AST lint ratchets into dev static lint suite (Wave 1)
status: Done
labels:
- ci
- backend
- lint
- ratchet
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Promote the 5 already-green, bare-Python-safe pure-AST ratchets (core-to-api boundary, keyword-identity, no-raw-sql-in-endpoints, private-coercion, test-mode-branch) from PENDING_DEV_PROMOTION_LINT_TESTS into DEV_STATIC_LINT_TESTS per ADR-324, track the 2 app-importing subprocess lint tests (test_layering_contract.py, test_rag_pipeline_structure_pins.py) in MAIN_ONLY_SUBPROCESS_LINT_TESTS, and keep test_env_read_ratchet.py and test_service_singleton_ratchet.py in PENDING_DEV_PROMOTION_LINT_TESTS for Wave 2 baseline reconciliation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 7 green pure-AST ratchets moved into DEV_STATIC_LINT_TESTS in Helper_Scripts/ci/static_lint_suite.py
- [x] #2 test_layering_contract.py and test_rag_pipeline_structure_pins.py removed from PENDING_DEV_PROMOTION_LINT_TESTS with main-only rationale
- [x] #3 test_static_lint_suite.py, full static_lint_suite.py --run, ruff, mypy, Bandit, and backlog format/ID checks all pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-16565 to TASK-16940 after checking open PRs (highest open PR task ID: TASK-16937).
ADR check: ADR required: no (governed by Docs/ADR/324-dev-pr-backend-static-ratchets.md, which explicitly defines promoting verified bare-Python-safe ratchets from PENDING_DEV_PROMOTION_LINT_TESTS into DEV_STATIC_LINT_TESTS).
Verification on origin/dev (b4b891ee9fe):
- static_lint_suite.py --run --base origin/dev: 182 passed, 0 failed (all 17 DEV_STATIC_LINT_TESTS)
- test_static_lint_suite.py + test_backlog_task_format_ratchet.py + test_check_backlog_task_ids.py: 21 passed
- ruff check Helper_Scripts/ci/static_lint_suite.py: All checks passed
- mypy Helper_Scripts/ci/static_lint_suite.py: 0 issues
- bandit -q -ll Helper_Scripts/ci/static_lint_suite.py: 0 issues
- guard_python_suppressions_and_todos.py --base origin/dev: 0 issues
Review follow-up after merging origin/dev: kept test_env_read_ratchet.py and test_service_singleton_ratchet.py in PENDING_DEV_PROMOTION_LINT_TESTS (red on current origin/dev), added MAIN_ONLY_SUBPROCESS_LINT_TESTS tuple, switched build_pytest_command to --noconftest, and extended bare-Python import checks to transitive internal helpers.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Promoted 5 verified-green bare-Python pure-AST ratchets (core-to-api import boundary, keyword-identity, no-raw-sql-in-endpoints, private-coercion, test-mode-branch) from PENDING_DEV_PROMOTION_LINT_TESTS into DEV_STATIC_LINT_TESTS (10 -> 15 dev-gated ratchets) per ADR-324, tracked test_layering_contract.py and test_rag_pipeline_structure_pins.py in MAIN_ONLY_SUBPROCESS_LINT_TESTS, switched build_pytest_command to --noconftest, and extended test_static_lint_suite.py to scan transitive internal helper imports.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
