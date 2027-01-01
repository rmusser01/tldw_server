---
id: TASK-16148
title: Evaluations SSE test leaks EVALUATIONS_TEST_DB_PATH into later tests
status: To Do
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
- [ ] #1 The SSE test sets the variable with monkeypatch.setenv (or removes it on teardown)
- [ ] #2 test_run_terminal_writes.py passes when run right after the SSE test on one worker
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
