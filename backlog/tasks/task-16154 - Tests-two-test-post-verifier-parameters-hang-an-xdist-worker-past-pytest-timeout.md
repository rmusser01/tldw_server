---
id: TASK-16154
title: 'Tests: two test_post_verifier parameters hang an xdist worker past pytest-timeout'
status: To Do
created_date: 2026-12-10 15:39
labels:
- rag
- tests
- bug
- follow-up
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while running TASK-13950.222 PR L2's suites (pre-existing at its base 3df93c90d1). tests/RAG_NEW/unit/test_post_verifier.py::test_runtime_bound_real_claims_engine_starts_direct_and_closes_after_exit[error-False-False] and [partial_error_stream-False-False] hang an xdist worker; pytest-timeout's thread method never fires. One run cost 17 minutes before the worker was killed; the other run's workers crashed on the same two ids.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Root cause found and fixed; both parameters finish in under 10 s under -n 2
- [ ] #2 A hang in this test fails by timeout instead of wedging the worker
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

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
