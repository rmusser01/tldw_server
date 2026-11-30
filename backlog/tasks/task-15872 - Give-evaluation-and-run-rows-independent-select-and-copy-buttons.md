---
id: TASK-15872
title: Give evaluation and run rows independent select and copy buttons
status: In Progress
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
- [ ] #1 A keyboard user selects an evaluation or run by name and sees the matching details without changing the clipboard.
- [ ] #2 Copy identifies its record, works with pointer or keyboard, preserves selection and announces the result; row pointer behavior and permission recovery continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Preserve existing catalog pagination and the detail store. This follows established button and clipboard contracts without a new architecture decision.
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
