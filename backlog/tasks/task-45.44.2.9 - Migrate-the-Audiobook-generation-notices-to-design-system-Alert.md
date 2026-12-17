---
id: TASK-45.44.2.9
title: Migrate the Audiobook generation notices to design-system Alert
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Migrate the two GenerationPanel findings under https://github.com/rmusser01/tldw_server/issues/1659. Keep the translated copy and generation controls; reconcile the two stale rows for this same component.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the shared warning and success Alert while preserving browser generation gating and completion behavior.
- [x] #2 Cover the rendered warning, disabled Generate control, and polite completion status.
- [x] #3 Remove only the two blocked findings and two verified-stale GenerationPanel rows.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Replaced the browser TTS warning and all-chapters-complete notice with the shared design-system Alert. The translated text and generation controls are unchanged. The browser warning is an alert, and routine completion is a polite status.

Both new tests failed on the original AntD notices. All 79 focused Audiobook and guard tests passed after migration, including cancellation. Focused TypeScript found no diagnostics and ESLint reported the same two existing warnings in GenerationPanel, with no errors.

The full guard removed only the two GenerationPanel findings and the two stale rows for that component. Repo-wide blocked counts went from 62 to 60 and stale entries from 16 to 14; all 21 active exceptions remain. Ingestion goes from 6 blocked / 17 active / 5 stale to 4 / 17 / 3. Other findings still cause verifier exit 1.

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
