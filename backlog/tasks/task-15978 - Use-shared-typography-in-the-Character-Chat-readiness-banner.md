---
id: TASK-15978
title: Use shared typography in the Character Chat readiness banner
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4182
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 in the Character Chat readiness and route recovery notice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Readiness and recovery notices use shared body and caption roles with the warning color token.
- [x] #2 Long character identifiers and translated actions stay within the banner at narrow widths with enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing notice applies shared typography and warning tokens without changing behavior or shared styles.
Verification. The updated tests failed on the previous warning and typography classes. Chromium reproduced overflow or crowded actions in 56 of 96 baseline cases. The final banner passed all 96 cases at 200, 240, 320, and 768 px with default and enlarged text, in light and dark themes using both client styles. Banner text met 4.5:1 contrast in the rendered cases. The four focused Vitest files passed 154 tests. Scoped ESLint, WebUI typecheck, and extension compile passed. The shared UI typecheck and product-state guard matched the 12 existing diagnostics and the 27 existing baseline exceptions. Bandit found no Python files in the touched scope. No documentation changes were needed.
Opened draft PR #4182 against dev. Publication verification repeated 154 focused Vitest tests and 96 Chromium layout cases successfully.
Rebased #4182 onto 7acfc82bd9. Kept the current warning colors, shared typography and wrapping for the status message and recovery actions. 47 tests passed across readiness, session discovery and steering. ESLint passed. No Python files changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Applied the shared body and caption roles and the existing warning color token to the readiness and recovery banner. Long character names and identifiers wrap, and the recovery actions fit narrow widths with enlarged text.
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
