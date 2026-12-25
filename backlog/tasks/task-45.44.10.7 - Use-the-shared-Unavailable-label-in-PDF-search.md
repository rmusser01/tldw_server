---
id: TASK-45.44.10.7
title: Use the shared Unavailable label in PDF search
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up on https://github.com/rmusser01/tldw_server/issues/1667. Use the design-system fallback for the PDF search index failure while keeping its translation key and retry hint.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Source the existing PDF search index-failure fallback from the shared state registry.
- [x] #2 Cover a real PDF indexing failure and preserve its retry hint.
- [x] #3 Verify that the last Document and Workspace guard finding is removed without baseline edits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
PDF search now uses the design-system Unavailable label as the fallback for its existing index-failure translation. The localized key, retry hint, and search behavior are unchanged.

The new test exercises the indexing failure and verifies the shared fallback and retry hint. It failed before the migration. All 73 focused PDF search, state registry, and guard tests passed afterward. Changed-file ESLint and git diff --check passed.

The full verifier still exits 1 for findings elsewhere. Only the Document and Workspace PdfSearch finding was removed (62 to 61 blocked). The 21 active exceptions and 16 stale rows are unchanged.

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
