---
id: TASK-45.44.2.11
title: Migrate Audiobook content-input notices to design-system Alert
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the three Audiobook ContentInput Alert findings under https://github.com/rmusser01/tldw_server/issues/1659. Preserve localized copy, chapter controls, and import behavior. Retire the two importer rows now and track cleanup of the adjacent TextEditor row after #4472 to avoid a baseline merge conflict.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use shared Alert for the chapter notice and both import failures without changing conditions or actions.
- [x] #2 Cover the chapter count, library error, no-text warning, and successful import after a warning.
- [x] #3 Verify all three ContentInput exceptions are inactive and remove only the two nonconflicting import rows.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrated the existing-chapter notice and both Knowledge Base import failures to the shared Alert. The chapter hint uses a polite status with its original count. Import errors keep their original messages, details, and disabled/recovery behavior.

The three new tests failed against the former AntD notices. All 80 focused Audiobook and guard tests passed after the migration, including recovery by selecting another media item. Focused TypeScript had no diagnostics in the three changed files. ESLint found no errors or new warnings.

The verifier confirms ContentInput changed from 0 blocked / 3 active / 0 stale to 0 / 0 / 1. Two importer rows were retired. TextEditor's row is now stale and deferred until #4472 lands: removing it now conflicts with the adjacent GenerationPanel deletion. The two importer deletions were verified to merge cleanly with both pending #4472 and #4477.

The verifier still exits 1 for unrelated findings. Task normalization and git diff --check passed. Bandit skipped because no Python files changed.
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
