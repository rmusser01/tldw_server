---
id: TASK-16387
title: Format highlighted Notes search excerpts
status: Done
labels:
- frontend
- notes
- search
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4224
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared plain-text Markdown formatter in Notes search rows while preserving the exact matches supplied by the server.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Markdown excerpt displays as plain text and keeps the exact highlighted occurrences in reading order.
- [x] #2 The original excerpt and highlights remain available when a match disappears or its position is ambiguous after formatting.
- [x] #3 Search rendering, accessibility and first-line fallback continue to work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The Notes row uses the existing Markdown formatter and the existing server search response. Plan: verify real highlight rendering with Markdown and repeated terms, project source positions, then validate fallbacks and compatibility with the in-flight preview PRs.
Verification: 116 focused tests passed. An exhaustive projection check covered 116,025 short input pairs. Chromium confirmed the repeated-word highlight and link-destination fallback. Scoped lint and typecheck matched dev. Bandit found no Python in the touched scope.
Rebased #4224 onto fefbdfe348. Renumbered from TASK-16010 because dev uses that ID for another task. New ID TASK-16387. Reviewed plain-text snippets and match boundaries when Markdown markers cross segments. 9 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes search rows format Markdown using the shared renderer utility and preserve the server-highlighted positions. An excerpt retains its original runs when a selected span cannot be projected exactly.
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
