---
id: TASK-15872
title: Give evaluation and run rows independent select and copy buttons
status: Done
labels:
- webui
- evaluations
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding TASK-15723.229. The evaluation and run cards are activated by a click while their ID copy action bubbles to the same row. Keep details and clipboard actions independently accessible by keyboard and pointer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A keyboard user selects an evaluation or run by name and sees the matching details without changing the clipboard.
- [x] #2 Copy identifies its record, works with pointer or keyboard, preserves selection and announces the result; row pointer behavior and permission recovery continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Preserve existing catalog pagination and the detail store. This follows established button and clipboard contracts without a new architecture decision.
Published with the existing evaluation catalog follow-up https://github.com/rmusser01/tldw_server/pull/3783 because both changes touch the same definition row. Both mounted regression cases failed on dev; all 161 evaluation component and service cases on the combined PR passed. Chromium on /evaluations used controlled API responses and an actual clipboard grant. Enter selected Definition One and Run run-1. Space copied ev-2 and a pointer click copied run-2, with the original records still selected and no new details request from either copy. The existing two-run comparison prefetched its inputs before copying. TypeScript passed on the independent implementation. Scoped ESLint reported the same four existing component endpoint-path errors and 31 warnings on dev and the independent change; the changed controls introduced none. Bandit found no Python lines in the TypeScript scope. Existing pagination, detail, denial and recovery tests remain in the PR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Evaluation and run selectors are reachable by keyboard. Their named ID-copy buttons stop the event at the copy action and report the browser outcome without changing selection. The catalog pagination remains on the same review branch.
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
