---
id: TASK-16355
title: 'GitHub #3132: Use shared caption typography in Notes checklist badges'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4598
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 Notes checklist badge migration. The same preview renders in Notes and the compact Notes Dock. Apply the shared 12 px caption token to dates, priority, estimates, projection status, and details badges.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every checklist metadata badge uses the shared caption size in both preview layouts.
- [x] #2 The checklist badges remain readable within a narrow preview and task controls continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This uses the existing caption token in the shared Notes checklist preview within ADR-142 (Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md).

Based on remote dev at 084196722f. Before the change both typography regressions failed and Chromium measured 10 px. All 32 focused tests passed across seven suites after the migration. Chromium measured 12 px in both previews, checked that all five badge types fit, and verified keyboard toggling with both the WebUI and extension styles at 320 px and 900 px in light and dark themes. Scoped ESLint and whitespace checks passed. TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in scope.
PR #4598 previously shared TASK-16186 with #4595. Rechecked checklist badge wrapping and toggles as part of the 124-test combined UI run. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes checklist badges now use shared caption typography in both preview layouts. The combined UI run covered checklist controls and badge rendering.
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
