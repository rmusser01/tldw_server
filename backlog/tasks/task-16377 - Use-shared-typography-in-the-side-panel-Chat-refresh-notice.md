---
id: TASK-16377
title: Use shared typography in the side panel Chat refresh notice
status: Done
labels:
- frontend
- typography
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4184
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue N25 in GitHub #3132 in the side panel notice that indicates a saved chat changed elsewhere.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Chat update copy and the Refresh label use shared type roles.
- [x] #2 Refresh and Dismiss remain reachable as long translated copy wraps at narrow widths and enlarged text.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The existing notice reuses shared typography and small Button variants within the current side panel layout.
Verification. The updated route test failed on the previous notice typography. Chromium reproduced overflow on a long translated Refresh label and measured Dismiss below 28 px before the change. All 128 final cases passed at 200, 240, 320, and 420 px across both client styles, light and dark themes, and default and enlarged text. The extension keyboard check followed Refresh then Dismiss. The four focused Vitest files passed 30 tests. Extension compile, scoped ESLint, and code pre-commit passed. The shared UI typecheck and product-state guard matched the 12 existing diagnostics and 27 existing baseline exceptions. Bandit found no Python files in the touched scope.
The WebUI typecheck passed. No documentation changes were needed for the existing refresh flow.
Opened draft PR #4184 against dev. Publication verification repeated 30 focused Vitest tests and 128 Chromium layout cases successfully.
Give the refresh-notice task its own ID after the concurrent PR #4200 also assigned TASK-15980.
Rebased #4184 onto dd0e3bb636. Renumbered from TASK-16002 because dev uses that ID for another task. The rebase matched the clean three-way result. Reviewed wrapping, accessible labels and click behavior, passed 10 side panel freshness tests and scoped ESLint. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use the shared body and caption roles for the notice and Refresh label. The shared small buttons provide at least 28 px targets, and longer messages and translated actions fit the narrow side panel.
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
