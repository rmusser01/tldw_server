---
id: TASK-17830
title: Stop two tests from failing at random on Windows CI
status: Done
labels:
- tests
- ci
- windows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 0.1.48 release run on Windows failed two tests at random. test_async_routing_does_not_open_creating_media_db failed because the shared claims rebuild worker, left running by an earlier test, saved its five-second health row into the directory the test expects to stay absent. test_failed_attempt_still_paces_the_next_start failed because Windows clocks advance in 15.6 ms steps, so a 0.15 s wait read as 0.13999 s against a 0.14 s floor. Both are test-only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each Claims test stops the shared rebuild worker it started
- [x] #2 The claims routing test passes when the worker saves on every loop after the parse-mode tests
- [x] #3 The arXiv pacing test tolerates coarse clocks and still fails when pacing is removed
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The release branch keeps the old tests; a failed shard there is rerun. ADR required: no. ADR path: N/A. Reason: test-only isolation and tolerance change.
Verification (macOS, Python 3.12): python -m pytest over tldw_Server_API/tests/Claims in four parts: 1799 passed, 35 skipped. tests/Research/test_arxiv_request_ingestion.py: 11 passed. Parse-mode tests plus the routing test with the worker saving on every loop: 1 failed before, 3 passed after. Same tests with each save slowed to 1.5 s: no worker alive when the next test starts. arXiv test with sleep removed: fails at about 0.0002 s. Bandit (B101 skipped for test asserts): clean.
Known limits: not run on Windows locally; the clock-step cause is read from the CI log. No documentation change is needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A Claims autouse fixture stops the shared rebuild worker after each test, waits for its thread to end, and drops it. The arXiv pacing floor is 0.1 s for a 0.15 s interval, which allows for coarse clocks and still catches missing pacing.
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
