---
id: TASK-16808
title: Align Chat header, workspace search and navigation typography
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish #3132 N25 in Layouts and Playground, covering status chips, rail labels, notification counts, navigation and thread search.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared role sizes across the remaining page and sidebar chrome.
- [x] #2 Verify keyboard navigation, readable badges and search actions at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse existing scale and keyboard behavior. Retain ADR-098 advisory reporting.
Vitest 338 passed across 20 suites, then 2 passed using a real i18next test instance to fix the fixture type. Strict TypeScript, ratchet, scoped TypeScript, shared UI lint and diff checks passed. Chrome on extracted search and session markup at 320, 390 and 1280 px verified save, Enter and Shift+Enter, 12/13px sizes, minimum heights and no overflow. No Python for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Aligned Chat session badges, share information, navigation, rail and thread search. Wrapped narrow toolbar groups and kept touch targets usable.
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
