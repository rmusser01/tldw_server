---
id: TASK-17845
title: Give timing-sensitive tests limits a slow or Windows runner can keep
status: Done
labels:
- tests
- ci
- windows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 0.1.48 release run on Windows failed several tests at random. Native browser tests allowed Chromium one to five seconds to close and the runner needed more, so pages were refetched or reported as failed. Preflight cleanup tests used budgets of 20 to 80 ms while Windows' clock moves in 15.6 ms steps. A seatbelt workspace test ran /bin/true, which Python 3.13 on Windows no longer treats as an absolute path. A personalization relay test allowed one second of real time for its work. All are test-only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Native browser tests tolerate a six-second Chromium close
- [x] #2 Preflight cleanup tests pass with a 15.6 ms event loop clock
- [x] #3 The seatbelt workspace test passes when /bin/true is not an absolute path
- [x] #4 The personalization relay test tolerates a stalled runner
- [x] #5 The head spill test ignores files opened by other threads
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR path: N/A. Reason: test-only limits and isolation. The same changes are in the 0.1.48 release branch (TASK-16558). The seven browser tests that failed on Windows 3.13 fail locally when Chromium's close is delayed by 1.5 to 6 seconds and pass with the shared 30 second fixture. test_phase3_preflight_browser.py: 159 passed with a 15.6 ms loop clock, where two to three failed before. Seatbelt workspace file: 6 passed with /bin/true treated as relative, 1 failed before. Personalization activation: 32 passed. Head spill test: with another thread opening its own file it counted 33 opens before and 1 after; run on the release branch, where the file and the code it tests are identical, because collecting MCP tests alone on dev hits an import-order problem already fixed on the release branch. Known limits: not run on Windows locally; some native Chromium tests time out on this overloaded Mac with and without the change.
Review follow-up: tests that cancel or stop early pass their own one second wait, and the fixture covers only the two files that failed. The process-group test waits for its marker file to have content.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Native browser tests share a fixture that gives Chromium 30 seconds to close instead of one or five. Preflight cleanup tests use half-second budgets and their hang guards are five seconds. The seatbelt workspace test runs the current Python instead of /bin/true. The personalization relay test allows five seconds of work. The head spill test watches only its own file. No production code changed.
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
