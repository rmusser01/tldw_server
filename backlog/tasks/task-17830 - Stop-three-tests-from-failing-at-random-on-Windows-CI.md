---
id: TASK-17830
title: Stop three tests from failing at random on Windows CI
status: Done
labels:
- tests
- ci
- windows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 0.1.48 release run on Windows failed three tests at random. test_async_routing_does_not_open_creating_media_db failed because the shared claims rebuild worker, left running by an earlier test, saved its five-second health row into the directory the test expects to stay absent. test_failed_attempt_still_paces_the_next_start failed because Windows clocks advance in 15.6 ms steps, so a 0.15 s wait read as 0.13999 s against a 0.14 s floor. test_auto_commit_decodes_exact_boundary_and_retains_later_audio timed out because its first decode loads the whole app config from disk inside the test's two-second wait, and that load stalled. All three are test-only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each Claims test stops the shared rebuild worker it started
- [x] #2 The claims routing test passes when the worker saves on every loop after the parse-mode tests
- [x] #3 The arXiv pacing test tolerates coarse clocks and still fails when pacing is removed
- [x] #4 The persona transcriber tests load settings before their timed wait starts
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A Claims autouse fixture stops the shared rebuild worker after each test, waits for its thread to end, and drops it. The arXiv pacing floor is 0.1 s for a 0.15 s interval, which allows for coarse clocks and still catches missing pacing. The persona Parakeet tests load the app config before their timed waits start.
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
