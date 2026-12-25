---
id: TASK-16331
title: 'GitHub #3132: Keep the Chat transcript selection toolbar in view'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4647
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete a #3132 N25 slice for the floating transcript selection controls. Keep the toolbar within the viewport when actions wrap, including for selections near its edges.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Selection actions use the shared 12 px caption and compact 32 px minimum height.
- [x] #2 The toolbar fits a 320 px viewport and stays adjacent to selections near the screen edges, including after resize.
- [x] #3 Quote, Save to Note, Ask side-chat, optional Annotate and Escape work through the existing controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base 61000a9261070a513bccf6a62ec958573b752303. No new ADR required. ADR-151 governs Chat workbench placement. The transcript selection flow is described in Docs/Design/2026-12-04-chat-workbench-horizon-0-1-design.md, section 4.5.

The toolbar uses shared 12 px captions and 32 px minimum action heights. Actions wrap within the measured viewport. Placement uses the current selection range and rendered toolbar size, preferring above the text and using the space below near the top edge. A new placement assertion failed on dev, and Chromium reproduced clipping near both horizontal edges at 320 px.

After implementation, 10 focused Vitest tests and scoped ESLint passed. Chromium verified three and four action variants, viewport edge placement, resize, typography, contrast, and keyboard Quote, Save to Note, Ask side-chat, Annotate, and Escape. The four-action matrix covered 320 × 480 and 900 × 760 px in both themes. The independent assertions from PR #4606 still apply to the shared test file. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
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
