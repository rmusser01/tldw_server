---
id: TASK-45.44.13.24
title: Migrate the Highlights partial-load warning to design-system Alert
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the single Collections Highlights product-state warning under https://github.com/rmusser01/tldw_server/issues/1670. Keep the existing translation, visible results, and retry-only-failed-articles behavior. Track this small slice under the existing long-tail issue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared warning Alert with the existing localized message and Retry action.
- [x] #2 Verify Retry is busy during the request and still retries only failed articles.
- [x] #3 Remove the one Highlights finding without baseline changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved the legacy Highlights partial-load warning to the shared Alert. The warning text, alert role, localized Retry label, and existing retry-only-failed-articles behavior were preserved.

The existing recovery test failed on the original warning before migration. All 72 focused Highlights, Collections, and guard tests passed afterward. Coverage verifies the busy and disabled retry control and recovery without reloading successful articles.

ESLint reported no errors and the same three pre-existing warnings. Task normalization and git diff --check passed. The package-wide TypeScript check timed out; a focused check with the UI compiler settings reported no diagnostics in the two changed files.

The product-state verifier removed only the Highlights warning (62 to 61 blocked repo-wide and 5 to 4 in the long-tail area). The 21 active exceptions and 16 stale rows are unchanged. Bandit was skipped because no Python files changed.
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
