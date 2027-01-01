---
id: TASK-16366
title: Use shared typography in the Chat load-failure panel
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4183
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 in the existing failed saved-chat recovery panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The message, technical details, and recovery actions use shared typography and semantic colors.
- [x] #2 Localized actions and expanded request details fit at narrow widths with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing panel reuses shared typography and Button variants without introducing new design rules.
Verification. The regression assertion failed on the old classes. Chromium reproduced horizontal overflow in 16 of 96 baseline cases and found the old Retry foreground failed contrast in dark mode. The updated panel passed all 96 Chromium cases at 200, 240, 320, and 768 px in both client styles, light and dark themes, and standard and enlarged text. Text met 4.5:1 contrast, including Retry at rest and on hover. All 28 tests in the five focused Vitest files passed, including retry after message-list and history-selection recovery. Extension compile passed. Scoped ESLint matched the three existing warnings in the test file. The product-state guard matched the existing dev findings. Bandit found no Python files in the touched scope.
WebUI typecheck and scoped pre-commit passed. The shared UI typecheck reproduced exactly the 12 diagnostics on dev. No documentation changes were needed for the existing recovery flow.
Opened draft PR #4183 against dev. Publication verification repeated 28 focused Vitest tests and 96 Chromium layout and contrast cases successfully.
Renumbered because PRs #3763 and #4200 also list TASK-15979.
Renumbered from TASK-16003 during review of #4183 to avoid a task collision on dev under ADR-084.
Rebased #4183 onto a5128547dd. Preserved the shared button styles and verified Retry, Open another chat and technical details. 114 tests passed with a temporary single-React configuration. ESLint reported three existing warnings. No Python files changed. TASK-16003 became TASK-16366.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared body and caption roles, the danger palette, and shared Button variants to the failed-chat recovery panel. Long translated labels and monospaced request details wrap within the panel at narrow widths.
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
