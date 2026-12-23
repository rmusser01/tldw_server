---
id: TASK-17734
title: Choose which missing scope details may block a conflict
status: To Do
created_date: 2026-12-23 00:16
labels:
- research-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two findings are a direct conflict only when all nine scope details are stated in both texts. Several of the ten true conflicts in the frozen evaluation never state some of them, so the release gate of nine out of ten cannot be met. Yes and no pairs already ignore unit and denominator. The owner decides whether other missing details should still block, be shown as a warning, or be fixed per question in the evaluation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Record the owner's choice and its reason in the design.
- [ ] #2 The pair rules and the frozen evaluation follow that choice, with no conflict label on the other 20 pairs.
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
