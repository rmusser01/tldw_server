---
id: TASK-15968
title: Use shared typography in the Chat role-play setup drawer
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4116
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 by applying shared type roles to the role-play setup form, feedback, and before-and-after preview.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Drawer guidance, field labels, choices, preview headings, and values use shared typography.
- [x] #2 Long aspect, choice, and preview values fit in the drawer with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment. This change reuses shared type roles in the existing drawer and preview. No new ADR is needed.
Verification on remote dev cf7fd6027c. Three regression assertions failed against the original roles. Chromium reproduced horizontal overflow from the behavior button, long scene aspect names, and generation labels. All 92 focused Vitest tests and 48 Chromium layout cases at 240, 320, and 768 px passed. WebUI typecheck and extension compilation passed. Scoped ESLint matched the existing test warnings. Shared UI typechecking and the product-state guard matched the 12 diagnostics and 27 findings on dev. Bandit found zero Python lines in the touched scope.
Rebased #4116 onto the current Instructions flow. Kept the behavior summary and Edit in Instructions action, allowing both to wrap. All 95 tests in the five role-play setup suites passed, including scene ownership and saved setups. The four UI files passed scoped ESLint. Browser layout checks were not rerun on this revision.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared type scale to the role-play setup form, feedback, and before-and-after preview. The behavior button, option labels, and comparison rows wrap within narrow drawers.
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
