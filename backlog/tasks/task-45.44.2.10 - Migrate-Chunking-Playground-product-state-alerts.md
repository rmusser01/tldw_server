---
id: TASK-45.44.2.10
title: Migrate Chunking Playground product-state alerts
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the remaining Chunking Playground Alert findings under https://github.com/rmusser01/tldw_server/issues/1659. Preserve localized copy, controls and dismissal behavior. Remove only the baseline rows owned by this surface after verifying the live and stale inventory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render the shared Alert for all current Chunking Playground product-state notices without changing request logic.
- [x] #2 Cover the OCR, templates, compare, media, capability, view fallback, and failed rerun notice paths.
- [x] #3 Verify the Chunking Playground scope has zero blocked findings, active exceptions, or stale rows, with no unrelated baseline changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated all 11 reported Chunking Playground product-state notices to the shared Alert. Preserved existing text, translation keys, warning details, dismiss handlers, and request logic. Informational capability and inline-view notices use the shared polite status behavior.

The new assertions failed on the original alerts. All 95 Chunking Playground and guard tests passed with the migration, including notice coverage, dismissal, export, and responsive layout. Focused TypeScript found no diagnostics in the 11 changed TSX files; ESLint found no errors and the same 32 existing warnings.

The full product-state guard confirmed the scope went from 3 blocked / 8 active / 3 stale to 0 / 0 / 0. Only the 8 migrated exception entries and 3 already-stale rows for these files were removed. Ingestion goes from 6 / 17 / 5 to 3 / 9 / 2 on this branch; repo-wide totals go from 62 / 21 / 16 to 59 / 13 / 13. Existing findings elsewhere still cause verifier exit 1.

Task normalization and git diff --check passed. Bandit skipped because no Python files changed.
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
