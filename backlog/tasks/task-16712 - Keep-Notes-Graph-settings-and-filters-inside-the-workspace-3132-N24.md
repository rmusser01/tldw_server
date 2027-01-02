---
id: TASK-16712
title: Keep Notes Graph settings and filters inside the workspace (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent graph popovers from being clipped when the toolbar wraps or the Notes list changes width.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep settings and filters inside the graph at intermediate widths and with the Notes list open.
- [x] #2 Reposition an open popover on resize without losing focus or keyboard dismissal.
- [x] #3 Verify both popovers and edge visibility in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Constrain existing graph popovers within their shared toolbar. Chrome reproduced settings and filter clipping at 480 px and with a 300 px sidebar.
Before the fix Chrome measured the 480 px settings panel ending at 573 px and the 768 px filters panel at 965 px with a 300 px sidebar. After the fix all three panels fit at 320, 360, 390, 480, 768, 1024, 1280 and 1440 px, including simulated sidebar changes from 768 px up. In apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/workflows/notes-graph-suggestions.spec.ts --project=chromium --workers=1 --timeout=360000 --retries=0 -g 'keeps the graph toolbar' passed 1 test with fixture API including 320 to 480 to 320 px while Tag stays focused. In apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 NotesGraphCanvas.graph-view NotesGraphToolbar.i18n NotesGraphWorkspace.view-mode NotesManagerPage.stage22.accessibility-regression chat-notes-color-classes.guard.test.ts passed 83 tests in 5 files. Shared UI lint, strict TS, ratchet, scoped TS including Playwright and diff checks passed. No Python changes for Bandit. No native screen reader session.
Verify #5893 with #5824 (TASK-16453) and resolve the three graph-control conflicts. Preserve readable labels and shared desktop and touch target sizes. ADR-142 governs Notes. No new ADR is needed for the existing toolbar controls.
Resolved NotesGraphFilters, NotesGraphToolbar and NotesGraphSettingsPopover against #5824 (TASK-16453) using toolbar.field. The shared 20px line, 4px top and bottom padding, and borders leave 2px free at 32px and 14px at 44px. The isolated Chromium fixture verified all four dropdowns on #5824 at 1024 and 1440px and on the merged tree at 320, 480, 768, 1024 and 1440px, plus touch at 390 and 1024px. Verified keyboard dismissal, focus return, panel boundaries, and a single toolbar row at 1024px. 143 graph, Rich typing and conversion tests passed. Strict frontend TypeScript, diff and Bandit checks passed with no Python touched. ESLint had no errors and 11 existing NotesManagerPage hook warnings. https://github.com/rmusser01/tldw_server/pull/5893
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Limit graph popovers to the toolbar row and reposition them as the workspace resizes so keyboard users can keep their place.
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
