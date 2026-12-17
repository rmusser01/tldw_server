---
id: TASK-45.44.2.8
title: Use the shared Ready label in the Quick Ingest queue
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remove the Quick Ingest source row Ready finding under https://github.com/rmusser01/tldw_server/issues/1659. Preserve the translation key, pluralized count, and queue logic.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use the canonical Ready label as the existing source-row translation fallback.
- [x] #2 Verify the rendered eligible row uses the shared fallback without changing queue status counts.
- [x] #3 Remove only the Quick Ingest finding without baseline changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Quick Ingest source rows now take their Ready fallback from the shared state registry. The existing translation key, pluralized queue counts, source eligibility, and submission behavior are unchanged.

The strengthened mixed-status queue test failed on the previous literal and passed with the shared fallback. All 102 focused queue, registry, and guard tests passed. Changed-file ESLint, focused TypeScript with UI project settings, backlog normalization, and git diff --check passed.

The full verifier removed only the Quick Ingest finding (62 to 61 blocked repo-wide; 6 to 5 in Ingestion). Ingestion's 17 active exceptions and 5 stale rows are unchanged, as are the repo-wide 21 active exceptions and 16 stale rows. The verifier still exits 1 for other findings.

Bandit skipped because no Python files changed.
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
