---
id: TASK-16332
title: 'GitHub #3132: Use shared typography in the Semantic traces panel'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4650
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply the N25 type and control scale to the capture settings, confirmation, and trace list in Chat’s Semantic traces panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The panel uses the shared 14 px title and 12 px captions for mode controls, warnings, and trace details.
- [x] #2 Confirmation actions and trace rows fit a narrow inspector, including long endpoints with mode badges.
- [x] #3 Full capture still requires confirmation and keyboard expand, export, and purge continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Remote dev base 61000a9261070a513bccf6a62ec958573b752303. No new ADR required. ADR-139 governs trace capture, confirmation, redaction, and storage. ADR-151 governs placement in the Chat workbench.

The panel uses the shared 14 px title and 12 px captions with 28 px mode and data controls and 32 px confirmation controls. Trace endpoints can wrap to two lines, and the transition badge can move below the endpoint on narrow screens. The Full capture warning and visible focus indicators are readable in both themes.

The focused typography assertion failed on dev. Chromium measured 9 px badges and 20 px mode buttons before implementation. After implementation, 8 focused Vitest tests and scoped ESLint passed. Chromium at 320 × 600 and 900 × 760 px verified wrapping, contrast, and keyboard expansion, Cancel, Full confirmation, export, and purge against synthetic traces in both themes. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in the touched frontend scope. Final summary waived by the requester.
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
