---
id: TASK-16393
title: 'GitHub #3132: Use shared keyboard menus for Notes and Chat actions'
status: Done
labels:
- frontend
- accessibility
- notes
- chat
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4444
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
N24 standardizes accessible menus in Notes and Chat. The Notes editor More actions and the side-panel conversation actions still open through individual dropdown triggers. Reuse the shared MenuButton focus and keyboard behavior for these two user-facing menus.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening Notes editor More actions moves focus to its first available action and Escape returns focus to the trigger.
- [x] #2 The side-panel conversation menu labels its popup, supports keyboard selection, and returns focus to its trigger.
- [x] #3 The existing Notes and Chat action eligibility, callbacks, and pointer behavior remain available.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The existing N24 MenuButton contract governs these consumers. The change uses the current shared primitive and adds no durable architecture decision.
All 63 tests in seven suites passed in the final serial run. Both regression cases reproduced missing initial menu focus on dev. Chromium verified native Enter, Escape, focus return, and pointer selection with both production components at 390 px. The full Notes WebUI page build timed out and the focused browser fixture exercised the production components. Scoped ESLint matched the two existing NotesEditorHeader warnings. The 32 shared UI TypeScript diagnostics match clean dev. Bandit applies to Python and this diff changes TypeScript and Backlog Markdown.
Rebased #4444 onto fefbdfe348. Renumbered from TASK-16153 because dev uses that ID for another task. New ID TASK-16393. Reviewed shared controls for the Notes editor and Chat conversation menu. 10 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the Notes editor overflow and side-panel conversation actions to the shared MenuButton. Both triggers expose their popup and support focus on open, selection, and dismissal.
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
