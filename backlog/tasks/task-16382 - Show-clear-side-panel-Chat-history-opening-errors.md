---
id: TASK-16382
title: Show clear side-panel Chat history opening errors
status: Done
labels:
- frontend
- chat
- copy
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4202
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the existing localized recovery copy when a saved device or server chat cannot open in the side panel, as part of #3132 Q14.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each failed open displays one retry message appropriate to the chat source and preserves the active tab.
- [x] #2 Chat failures do not expose raw exception messages and retired requests remain quiet.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing localized messages and tab-opening flow cover this copy fix. Plan: reproduce raw notifications for both sources, use the translations already present, and verify error visibility and ownership.
Both regression cases reproduced the raw exception in the history notification. All 319 tests passed across side-panel tabs, ownership, and freshness, including late success and failure from a retired open. Scoped ESLint passed with existing warnings. Shared UI typecheck matched the 12 dev diagnostics. Bandit found no Python files in the modified route scope.
Rebased #4202 onto 4fc7b4b34d. Renumbered from TASK-15997 because dev uses that ID for another task. New ID TASK-16382. Checked retry instructions and verified that raw exceptions are not exposed by the local or server Chat error paths. 20 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Failed device and server chat opens use the existing localized retry messages. The active tab remains available and failures from retired requests are silent.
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
