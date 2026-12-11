---
id: TASK-16185
title: 'GitHub #3132: Announce Notes task completion and reopening'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4593
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N24 status-announcement slice for the cross-note Tasks workspace. The current Open or Done filter can remove the task row after a status change. Give keyboard and screen reader users a persistent confirmation through the shared polite live region.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A confirmed completion and reopening each publish one localized polite announcement in the app-wide live region.
- [x] #2 An in-flight or rejected change never publishes a success announcement and a rejection still shows the existing inline error.
- [x] #3 The confirmation is available when the updated task leaves the current filter.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR is needed. The Notes task mutation contract follows ADR-039 (Docs/ADR/039-canonical-notes-task-sync-and-derived-checklist-projections.md) and the workspace follows ADR-142 (Docs/ADR/142-notes-workspace-ia-calm-writing-and-lifecycle-boundaries.md). This change publishes through the existing app-shell live region.

Based on remote dev at 084196722f. The regression failed before the change because the shared region had no completion notice. All 98 focused tests passed across 10 suites. Chromium verified keyboard completion and reopening, filtered rows, and rejected status changes at 360 px and 900 px. Scoped ESLint and whitespace checks passed. TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in scope.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
