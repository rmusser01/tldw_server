---
id: TASK-16801
title: Use the shared keyboard menu for Notes Graph suggestion actions
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the Notes Graph suggestion menu part of #3132 N24, including keyboard opening, dismissal and disabled reset behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The shared menu opens from the keyboard and dismisses on Escape and Tab with focus returned to the trigger.
- [x] #2 Reset confirmation, permission visibility and offline protection remain intact.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing MenuButton owns keyboard navigation and portal focus. Reproduced missing Tab dismissal before the change. 70 Vitest checks passed in NotesGraphInspector and MenuButton. Scoped ESLint and TypeScript passed using workspace Node and API declarations. Chrome verified keyboard Escape, Tab and Enter in a 375px fixture with confirmation stubbed. Bandit found no Python lines. Existing usage documentation remains valid.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Suggestion actions use the shared menu. Escape restores focus, Tab exits from the trigger and offline reset stays unavailable. Permission and confirmation checks remain in place.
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
