---
id: TASK-16148
title: Evaluations SSE test leaks EVALUATIONS_TEST_DB_PATH into later tests
status: Done
created_date: 2026-12-10 07:25
labels:
- tests
- evaluations
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Evaluations/test_abtest_events_sse_stream.py sets EVALUATIONS_TEST_DB_PATH with os.environ.setdefault and never removes it. Ten tests in Evaluations/test_run_terminal_writes.py fail when they run after it on the same xdist worker; alone the file gives 17 passed. Found in TASK-13950.222 PR K.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The SSE test sets the variable with monkeypatch.setenv (or removes it on teardown)
- [x] #2 test_run_terminal_writes.py passes when run right after the SSE test on one worker
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced the tenant database failure on dev at 1409e7e8a79 and on PR #4986 with seed 4135647200. The smoke test leaves EVALUATIONS_TEST_DB_PATH at an unlinked temporary file, diverting subsequent writes from the tenant database. ADR assessment: no ADR required. This restores test isolation only. The A/B publication policy in ADR-131 stays unchanged.
The first isolated trial restored the tenant path but showed the 200 ms helper could finish before the request opened. Wait for a real heartbeat before writing completion. Pass through all frames, bound the wait at ten seconds and let write errors surface. All 20 checks passed in order in a single process (both streaming tests, the string tenant test and all 17 terminal-write cases). Ruff passed and Bandit reported only existing pytest assertions. No production, schema or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restore the temporary evaluations database override and test mode after the SSE smoke test. Tie the status change to the first observed heartbeat so slower requests still exercise heartbeat delivery and the final DONE frame.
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
