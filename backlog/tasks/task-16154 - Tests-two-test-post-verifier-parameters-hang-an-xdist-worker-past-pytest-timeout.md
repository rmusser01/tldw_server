---
id: TASK-16154
title: 'Tests: two test_post_verifier parameters hang an xdist worker past pytest-timeout'
status: Done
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
- [x] #1 Root cause found and fixed; both parameters finish in under 10 s under -n 2
- [x] #2 A hang in this test fails by timeout instead of wedging the worker
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev 79e089d05c (before #4407): [error-False-False] hangs serially; a task dump at 25 s shows the shielded claims worker parked in the test's controlled_usage_log on usage_release, and the test parked in asyncio.wait_for(task, timeout=1.0) at line 239. On timeout, Python 3.12 wait_for cancels and then waits for the task to finish; _drain_owned_task refuses until its worker exits; the release is in the test's finally, never reached. The engine already logged usage (status 500) on the error and partial-error paths, but the old parameters said those paths log nothing, so the test never released it. #4407 (05bef9bde0, 2026-12-12) aligned the expectations, so both ids pass on dev. Bandit: test-only change (the local bandit phase skips tests).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Root cause: a test-side deadlock. The two hanging parameters expected no usage log, but the claims engine logs usage on failed calls too, so the shielded worker waited on a release the test set only in its finally, while asyncio.wait_for(task) waited for a cancellation the owned-worker drain refuses until the worker exits. #4407 fixed the expectations (both ids now take about 0.1 s under -n 2; full file 31 passed three times). This change replaces wait_for(task) with asyncio.wait, which never cancels: with the release removed (a stuck worker), the test now fails 'assert task in done' in 1 s instead of wedging until pytest-timeout kills the xdist worker (78 s with the old line).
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
