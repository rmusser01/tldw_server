---
id: TASK-15966
title: Use shared typography in the Chat Tools popover
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4107
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying the shared type scale to Chat Tools popover content in the composer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Section labels, actions, descriptions, and voice settings guidance follow the shared type scale.
- [x] #2 The popover and its controls fit at narrow widths with enlarged text and long labels.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This change reuses the existing type roles in one popover. No new ADR is needed.
Verification on remote dev fe964be96f. The regression test failed on the original type roles, and local Chromium reproduced overflow from unbroken labels in the original popover. All 57 focused Vitest tests, 48 Chromium layout cases at 240, 320, and 768 px, WebUI typecheck, extension compile, and scoped ESLint passed. The composer integration fixture logged unconfigured-server messages while passing. Bandit found zero Python lines in the touched scope. Shared UI typechecking and the product-state guard match the 12 diagnostics and 27 findings on dev.
Rebased #4107 onto b517cdabd3. Kept the current scope labels, Open Model Playground link and icon, and trigger accessibility attributes. Applied wrapping to the labels and actions. All 37 tests in six suites passed, including voice availability, keyboard support and tool scope. Shared ESLint passed without warnings. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied shared body, caption, and label typography to the Chat Tools menu. The popover fits narrow viewports, and long action and switch labels wrap with space for their controls.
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
