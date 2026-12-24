---
id: TASK-17813
title: Implement Claim Ledger owner storage and database migrations
status: Done
labels:
- backend
- database
dependencies:
- TASK-17812
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Accept ADR-359 and implement Phase 2A of TASK-16534 after TASK-17812. Keep review state private to the owner and exact native version. Worker and UI remain Phase 2B.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Accept and index ADR-359 and record implementation scope.
- [x] #2 Test first and migrate SQLite and PostgreSQL with owner policies, validation and deletion.
- [x] #3 Store pinned verification results and atomic versioned decisions with replay, isolation and stale checks. Verify both engines.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check. ADR required: yes. ADR path: Docs/ADR/359-workspace-claim-review-authority.md. Owner accepted the private persistence rule for reviews and rechecks. Follow Docs/Design/research-workspace-claim-review.md, stages 2A.1 and 2A.2.
Accepted and indexed ADR-359. Test-first baseline had six expected failures including the missing module, missing table and old schema version. Added SQLite 104 and PostgreSQL 110, six private tables, forced PostgreSQL owner policies and readiness checks. Upgrades, rollback and retry passed on both engines after fixing test pool lifetime. Existing verifier, Studio history, structure pins and selected upgrade regressions passed (73 tests). Owner transition and alignment tests passed (8 tests) with the original Hypothesis health checks enabled on rerun.
Reused Studio native owner checks, Research Study source locks, verifier table units and savepoint transactions. Added a structured table check after reproducing conflicting Markdown and viewer values on both engines. The Phase 2A installer accepts normalized internal runs. Actual Jobs validation, live Media resolution, targeted rechecks and UI are Phase 2B work. See Docs/Design/research-workspace-claim-review.md.
Final Python 3.12 verification passed 17 storage tests on SQLite and real PostgreSQL, 8 rule tests and 73 distinct regression tests (98 total, no skips, six warnings per invocation). Storage suite statement coverage for the three new production modules was 94%. Ruff lint, Ruff formatting for new files, compilation, Git whitespace and 66 Markdown link and anchor checks passed. Project-venv Bandit checked all 12 changed Python files against HEAD, excluding B101 only for pytest assertions. No errors or findings. No live user database upgraded.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Accepted ADR-359 and implemented Phase 2A. SQLite 104 and PostgreSQL 110 keep verification runs and append-only owner events private to each card lifetime. Receipt replay is idempotent and competing decisions, changed source inputs, edits and restored versions cannot silently inherit approval. The read-only UI remains in place pending the authenticated recheck workflow.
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
