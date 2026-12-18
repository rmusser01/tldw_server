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
