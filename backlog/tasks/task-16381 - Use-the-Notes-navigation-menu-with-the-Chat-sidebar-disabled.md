---
id: TASK-16381
title: Use the Notes navigation menu with the Chat sidebar disabled
status: Done
labels:
- frontend
- accessibility
- notes
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4201
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Honor the first S6 layout slice from #3132 when the persistent Chat sidebar feature flag is off.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening the fallback on Notes presents the shared application menu labelled Menu and omits Chat history and New Chat.
- [x] #2 The fallback closes after navigation, preserves Quick Chat access, and still opens Chat history on Chat.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing responsive navigation drawer and route behavior. Plan: reproduce the legacy history drawer appearing on Notes, reuse the route-aware menu there, and verify the drawer, Chat history, and Quick Chat paths.
Regression tests identified the legacy drawer in both shells. All 95 shared UI and 61 WebUI shell tests passed, including continued legacy Chat and Quick Chat support. Chromium verified the Notes menu, no Chat history or New Chat controls, no horizontal overflow, and drawer dismissal on navigation at 320 and 1440 pixels. A separate real-browser Chat route check timed out during the Next.js cold compile. WebUI typecheck and extension compile passed. Shared UI typecheck matched 12 dev diagnostics. Scoped lint and pre-commit passed with existing test lint warnings, and Bandit found no Python in the modified UI scope.
Rebased #4201 onto 4fc7b4b34d. Renumbered from TASK-15996 because dev uses that ID for another task. New ID TASK-16381. Checked route normalization, drawer transitions and the Notes fallback in both shells. 94 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
With the persistent Chat sidebar disabled, both clients open the named Notes application menu using shared drawer logic. Navigation closes the menu, and the existing Chat history drawer and Quick Chat actions remain available.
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
