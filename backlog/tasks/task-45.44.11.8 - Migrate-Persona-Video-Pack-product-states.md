---
id: TASK-45.44.11.8
title: Migrate Persona Video Pack product states
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Clear the five Persona Video Pack design-system findings under https://github.com/rmusser01/tldw_server/issues/1668. Use shared Alert for the wizard request error, low-confidence warning, and inactive draft confirmation. Use the canonical unavailable fallback for missing review media, preserving the existing translations and workflow. Do not change the guard or baseline.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Alert for the three notices and the registry fallback for both review labels.
- [x] #2 Preserve confirmation, retry, draft opening, and raster fallback behavior with focused coverage.
- [x] #3 Verify all five findings are cleared without baseline or guard changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated three wizard alerts and two review labels. Preserved low-confidence confirmation, retry, inactive draft saving and opening, idle raster fallback, and the difference between missing and intentionally absent clips. All 72 focused tests passed, including three targeted editor integration tests. Four changed TSX files type-check with no new ESLint findings. The guard clears exactly five findings and leaves the baseline unchanged. Together with pending PR #4528, this covers all eleven findings in the area. Bandit not applicable: no Python code changed.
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
