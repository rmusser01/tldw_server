---
id: TASK-16945
title: Phase 14 reconcile ChromaDB legacy test outcomes
status: Done
labels:
- testing
- chromadb
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review all 19 Phase 13 legacy outcomes, repair confirmed defects and test current contracts. ADR required: no. ADR-095 proposed only, retain current Chroma storage boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account for every xfail, xpass and skip
- [x] #2 Fix demonstrated gaps with regression tests
- [x] #3 Rerun Phase 13 suites and document limitations
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
IMPLEMENTATION_PLAN_phase14_chroma.md. Reproduced 15 xfail, 2 xpass, 2 skipped on e9dee6f9fc8 with targeted pytest -rxXs. XPASS cases are a pass-only placeholder and a valid list proxy test.
Mapped all original outcomes in tldw_Server_API/tests/ChromaDB/TESTING.md. Current assertions against the original manager gave 19 failures and 48 passes. After fixes, both unit modules passed all 67 tests. Isolated real GuardedClient smoke persisted 5,462 rows at SDK limit 5,461, verified total and both boundary records. Phase 13 JWT and federation runs report 23 and 86 passes. Vector suite in progress.
Phase 13 selection rerun with the repository UAT Python 3.12 environment. ChromaDB, embedding settings, health, tenant isolation, delete filters and optimizer 205 passed (900s per-test timeout). Federation 86 passed, JWT 23 passed. Total 314 passed, no failures, skips, XFAIL or XPASS. Pytest counted 6,022 warnings across those selections. Ruff, compileall, git diff --check and Bandit clean on changed Python (B101 excluded for tests). All three plan stages complete. No deployment or live provider calls. Writes may partially persist on a subsequent backend failure. Inspection budgets and operational logs are documented separately from hypothetical quotas and durable audit events.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Reconciled all 19 historical outcomes with active tests. Reject ambiguous collection names and malformed or duplicate rows before writing, defer collection creation until embeddings are ready, respect SDK batch bounds, limit retries to the failed slice and omit sensitive inputs from operation errors. See tldw_Server_API/tests/ChromaDB/TESTING.md.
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
