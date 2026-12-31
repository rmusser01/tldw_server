---
id: TASK-18747
title: 'Consolidate 5 PostgreSQL and ChaCha Error/Lock Resilience PRs (#6001, #6020,
  #6031, #6053, #5924)'
status: Done
labels:
- backend
- postgres
- db
- chacha
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 8 high-priority rollup consolidating 5 conflicting armed PostgreSQL/ChaCha resilience PRs (#6001/#6020 runtime grant diagnostics & job error sanitization, #6031/#6053 recognisable DatabaseError on pool checkout failure, idle connection replacement & HTTP 503 handler, #5924 PostgreSQL Notes migration lock-order verification) cleanly onto origin/dev. ADR required: no — hardens existing PostgreSQL error handling, pool recovery, and migration lock tests with no new architecture decisions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 5 PostgreSQL/ChaCha resilience PRs (#6001, #6020, #6031, #6053, #5924) cleanly consolidated onto origin/dev with all conflicts resolved
- [x] #2 All affected DB_Management, ChaCha, DataTables, Health, Workflows, Claims, Collections, Utils, and Sync tests pass
- [x] #3 Python static gates (guard, ruff, mypy, static_lint_suite, Bandit, Docs/Published parity, backlog ratchet) pass with zero new findings
- [x] #4 Pre-push adversarial code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Consolidated #6001+#6020 (c741002dcc5), #6031+#6053 (f7984b3d188), and #5924 (9438d83041a) onto origin/dev. Remediated all 3 pre-push adversarial code review findings plus baseline tenant_id stub mismatch in cee8d5efa39; re-audit signed off Ready to push: Yes. ADR required: no.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wave 8 rollup consolidates 5 PostgreSQL & ChaCha error/lock resilience PRs (#6001, #6020, #6031, #6053, #5924) cleanly onto origin/dev with zero ruff/mypy/Bandit/static-lint regressions, 6/6 Docs/Published & backlog format parity, 412+ targeted backend tests passing (62 passed, 0 failed post-fix), and adversarial re-audit approval.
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
