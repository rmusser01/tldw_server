---
id: TASK-16178
title: 'GitHub #3132: Announce Notes bulk selection through the shared live region'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4537
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement the N24 Notes bulk-selection slice in GitHub #3132 (https://github.com/rmusser01/tldw_server/issues/3132). The selected-count live region is mounted with the first selection and removed when selection is cleared. Publish selection changes through the app's persistent polite live region and use the visible matching summary for all-matching selection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The first selection and clearing the last selection each publish the localized count through the shared polite region.
- [x] #2 Selecting all matching notes publishes the full or capped matching summary once, with the selected count still visible.
- [x] #3 The count does not announce again when a bulk action starts or the surrounding bar rerenders.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The existing Notes library hierarchy follows ADR-142 (Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md). This change reuses the app-wide live region and requires no new ADR.

Based on remote dev at 3f285a9087a2. The new coverage failed before the migration. All 79 focused tests passed across six suites after the change. Local Chromium verified keyboard selection, the matching summary, and clearing through one stable region at 360 px and 900 px. Scoped ESLint and the whitespace check passed. Shared UI TypeScript reported the same 32 diagnostics as dev. The Bandit scan found no Python files in scope.
PR #4537 review on dev 121f3a9aaf. Confirmed the first and last selection changes, capped results, and no repeat on action start. Removed two redundant URL mock casts from the bulk test. The 80 cases in seven focused suites passed before and after cleanup. Scoped ESLint passed with no warnings after cleanup. The full shared UI typecheck reported the same 34 errors as dev and none in the three changed files. Bandit has no Python files to analyze here. The larger trial including the original revision passed 1,139 tests across 70 suites. No fresh screen-reader check. ADR-142 still applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Selection changes now reach the shared polite region even when the Notes bulk bar appears or disappears. Selecting all matches announces the full or capped summary once while the count stays visible. Starting a bulk action does not repeat the announcement.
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
